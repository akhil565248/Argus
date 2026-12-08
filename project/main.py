"""
Auto-Find / ARGUS: Phase 1 — Core Detection & Tracking
=====================================================
Abandoned luggage / object detection using YOLOv8 + per-stream ByteTrack + FSM.

Architecture:
  1. YOLOv8m runs single-stream or multi-camera batched inference ([B, C, H, W]).
  2. Each camera stream owns an isolated BYTETracker instance and AutoFindFSM.
  3. Detections are split into people (class 0) and bags (classes 24, 26, 28).
  4. AutoFindFSM consumes the per-camera detection boxes, manages owner-locking,
     handles ID-merge fallback for dropped bags, and drives the state machine
     (UNVERIFIED → IN_TRANSIT → WARNING → ABANDONED).
  5. When an item hits ABANDONED, crops of the item and last-known owner plus
     atomic metadata JSON are saved to ./alerts/ under the camera_id namespace.

Usage:
  python main.py <path_to_video.mp4> [--camera-id cam_left] [--auto-camera-id] [--frame-stride 1] [--imgsz 640] [--resize-width 0]
  python main.py --source <path_to_video.mp4> [--camera-id cam_left]
  python main.py --sources cam1.mp4 cam2.mp4 --camera-ids cam_left cam_right [--max-batch-size 2] [--target-fps 15] [--dynamic-load-balance] [--headless]
"""

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import glob
import json
import math
import os
import re
import sys
import time
from alert_io import atomic_write_json
from typing import Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker, STrack
from ultralytics.utils import IterableSimpleNamespace, YAML, ops
from ultralytics.utils.checks import check_yaml


# ─────────────────────────────────────────────────────────────────────────────
#  Stationary ROI Persistence & Placement Recovery Helpers
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_STATIONARY_NCC_THRESH = 0.78
DEFAULT_STATIONARY_MAD_THRESH = 20.0
DEFAULT_OCCLUSION_COVER_THRESH = 0.25
DEFAULT_OCCLUSION_IOU_THRESH = 0.15


def _clip_roi_box(bounding_box, frame_width: int, frame_height: int) -> Optional[tuple[int, int, int, int]]:
    """Clip an xyxy box to frame bounds; return None if smaller than 2x2 px."""
    x1, y1, x2, y2 = [int(round(v)) for v in bounding_box]
    x1 = max(0, min(frame_width, x1))
    y1 = max(0, min(frame_height, y1))
    x2 = max(0, min(frame_width, x2))
    y2 = max(0, min(frame_height, y2))
    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None
    return (x1, y1, x2, y2)


def extract_roi_patch(
    frame: Optional[np.ndarray], bounding_box
) -> tuple[Optional[np.ndarray], Optional[tuple[int, int, int, int]]]:
    """Extract a copied image patch and clipped integer bbox from frame."""
    if frame is None or getattr(frame, "ndim", 0) < 2:
        return None, None
    h, w = frame.shape[:2]
    clipped = _clip_roi_box(bounding_box, w, h)
    if clipped is None:
        return None, None
    x1, y1, x2, y2 = clipped
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return None, None
    return patch.copy(), clipped


def compute_box_iou_and_cover(box_a, box_b) -> tuple[float, float]:
    """Return (IoU, intersection / area(box_a)) between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(1e-6, max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1))
    area_b = max(1e-6, max(0.0, bx2 - bx1) * max(0.0, by2 - by1))
    return inter / (area_a + area_b - inter), inter / area_a


def is_box_occluded_by_people(
    bag_box,
    detected_people,
    cover_thresh: float = DEFAULT_OCCLUSION_COVER_THRESH,
    iou_thresh: float = DEFAULT_OCCLUSION_IOU_THRESH,
) -> bool:
    """Return True if any tracked person box substantially overlaps bag_box."""
    for person in detected_people:
        pbox = person.xyxy[0].tolist()
        iou, cover = compute_box_iou_and_cover(bag_box, pbox)
        if cover >= cover_thresh or iou >= iou_thresh:
            return True
    return False


def is_roi_patch_stationary(
    frame: Optional[np.ndarray],
    roi_box: Optional[tuple[int, int, int, int]],
    ref_patch: Optional[np.ndarray],
    ncc_thresh: float = DEFAULT_STATIONARY_NCC_THRESH,
    mad_thresh: float = DEFAULT_STATIONARY_MAD_THRESH,
) -> bool:
    """
    Check whether the image patch at roi_box matches ref_patch using both
    mean absolute pixel difference (MAD) and zero-mean normalized cross-correlation (NCC).
    """
    if frame is None or roi_box is None or ref_patch is None:
        return False
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi_box
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return False
    cur = frame[y1:y2, x1:x2]
    if cur.shape != ref_patch.shape or cur.size == 0:
        return False

    cur_f = cur.astype(np.float32)
    ref_f = ref_patch.astype(np.float32)
    mad = float(np.mean(np.abs(cur_f - ref_f)))
    if mad > mad_thresh:
        return False

    cur_g = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float32) if cur.ndim == 3 else cur_f
    ref_g = (
        cv2.cvtColor(ref_patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if ref_patch.ndim == 3
        else ref_f
    )
    if float(cur_g.std()) < 3.0 and float(ref_g.std()) < 3.0:
        return True

    cur_zm = cur_g - float(cur_g.mean())
    ref_zm = ref_g - float(ref_g.mean())
    denom = float(np.linalg.norm(cur_zm) * np.linalg.norm(ref_zm))
    if denom <= 1e-6:
        return False
    ncc = float((cur_zm * ref_zm).sum() / denom)
    return ncc >= ncc_thresh


class _ScalarValue:
    """Minimal tensor-like scalar wrapper exposing .item()."""

    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class _RecoveredDetection:
    """Lightweight detection proxy for stationary low-confidence placed-bag candidates."""

    def __init__(self, track_id: int, cls_id: int, xyxy, conf: float):
        self.id = _ScalarValue(int(track_id))
        self.cls = _ScalarValue(int(cls_id))
        self.conf = _ScalarValue(float(conf))
        self.xyxy = np.array([list(xyxy)], dtype=float)


class StationaryCandidatePromoter:
    """
    Promotes stationary, newly-placed low-confidence YOLO bag detections near a person
    when ByteTrack's new_track_thresh blocks track initiation after placement.
    """

    def __init__(
        self,
        min_hits: int = 2,
        max_miss: int = 1,
        match_iou_thresh: float = 0.50,
        max_center_shift_px: float = 15.0,
        dedup_iou_thresh: float = 0.25,
        dedup_dist_px: float = 50.0,
        lost_owner_link_px: float = 100.0,
        bg_refresh_steps: int = 30,
        min_bg_steps: int = 3,
    ) -> None:
        self.min_hits = max(2, int(min_hits))
        self.max_miss = max(0, int(max_miss))
        self.match_iou_thresh = float(match_iou_thresh)
        self.max_center_shift_px = float(max_center_shift_px)
        self.dedup_iou_thresh = float(dedup_iou_thresh)
        self.dedup_dist_px = float(dedup_dist_px)
        self.lost_owner_link_px = float(lost_owner_link_px)
        self.bg_refresh_steps = max(5, int(bg_refresh_steps))
        self.min_bg_steps = max(1, int(min_bg_steps))
        self.candidates: list[dict] = []
        self.recent_owned_coords: list[tuple[float, float]] = []
        self.step_count = 0
        self._prev_bg_frame: Optional[np.ndarray] = None
        self._curr_bg_frame: Optional[np.ndarray] = None

    def _is_duplicate_of_existing(self, box, center, existing_boxes, existing_centers) -> bool:
        for eb, ec in zip(existing_boxes, existing_centers):
            iou, _ = compute_box_iou_and_cover(box, eb)
            if iou >= self.dedup_iou_thresh or math.dist(center, ec) < self.dedup_dist_px:
                return True
        return False

    def _record_owned_tracks(self, bag_memory: dict) -> None:
        for data in bag_memory.values():
            if data.get("owner_id") is not None:
                pt = tuple(data["coords"])
                if pt not in self.recent_owned_coords:
                    self.recent_owned_coords.append(pt)
                    if len(self.recent_owned_coords) > 12:
                        self.recent_owned_coords.pop(0)

    def _update_bg_snapshots(self, frame: np.ndarray) -> None:
        if self.step_count == 0:
            self._prev_bg_frame = frame.copy()
        elif self.step_count % self.bg_refresh_steps == 0:
            if self._curr_bg_frame is not None:
                self._prev_bg_frame = self._curr_bg_frame
            self._curr_bg_frame = frame.copy()
        self.step_count += 1

    def update(
        self,
        frame: Optional[np.ndarray],
        raw_boxes,
        detected_bags,
        detected_people,
        bag_memory: dict,
        distance_threshold: float,
        next_track_id_fn,
        bag_classes: tuple[int, ...] | list[int] = (24, 26, 28),
    ) -> list[_RecoveredDetection]:
        """Match stationary raw bag detections across frames and promote valid placed items."""
        if frame is None:
            return []

        self._record_owned_tracks(bag_memory)

        existing_boxes = [b.xyxy[0].tolist() for b in detected_bags]
        existing_centers = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in existing_boxes]
        for data in bag_memory.values():
            existing_boxes.append(list(data["bounding_box"]))
            existing_centers.append(tuple(data["coords"]))

        raw_bag_dets = []
        for box_obj in raw_boxes or ():
            cls_id = int(box_obj.cls.item())
            if cls_id in bag_classes:
                conf_val = float(box_obj.conf.item()) if getattr(box_obj, "conf", None) is not None else 0.0
                raw_bag_dets.append((cls_id, conf_val, box_obj.xyxy[0].tolist()))

        matched_cands: list[dict] = []
        for cls_id, conf_val, box in raw_bag_dets:
            center = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
            if self._is_duplicate_of_existing(box, center, existing_boxes, existing_centers):
                continue
            patch, roi_box = extract_roi_patch(frame, box)
            if patch is None or roi_box is None:
                continue

            matched = None
            for cand in self.candidates:
                iou, _ = compute_box_iou_and_cover(box, cand["box"])
                cc = cand["center"]
                if iou >= self.match_iou_thresh and math.dist(center, cc) <= self.max_center_shift_px:
                    if is_roi_patch_stationary(frame, cand["roi_box"], cand["ref_patch"]):
                        matched = cand
                        break
            if matched is not None:
                matched["hits"] += 1
                matched["box"] = box
                matched["center"] = center
                matched["cls_id"] = cls_id
                matched["conf"] = conf_val
                matched["miss"] = 0
                matched_cands.append(matched)
            else:
                matched_cands.append(
                    {
                        "box": box,
                        "center": center,
                        "roi_box": roi_box,
                        "ref_patch": patch,
                        "cls_id": cls_id,
                        "conf": conf_val,
                        "hits": 1,
                        "miss": 0,
                    }
                )

        for cand in self.candidates:
            if cand not in matched_cands:
                cand["miss"] += 1
                if cand["miss"] <= self.max_miss:
                    matched_cands.append(cand)

        promoted: list[_RecoveredDetection] = []
        remaining: list[dict] = []
        for cand in matched_cands:
            if cand["miss"] == 0 and cand["hits"] >= self.min_hits:
                if self._is_duplicate_of_existing(
                    cand["box"], cand["center"], existing_boxes, existing_centers
                ):
                    continue
                if is_box_occluded_by_people(cand["box"], detected_people):
                    remaining.append(cand)
                    continue
                near_person = any(
                    math.dist(
                        cand["center"],
                        (
                            (p.xyxy[0][0] + p.xyxy[0][2]) / 2.0,
                            (p.xyxy[0][1] + p.xyxy[0][3]) / 2.0,
                        ),
                    )
                    < distance_threshold
                    for p in detected_people
                )
                if near_person:
                    near_lost = any(
                        math.dist(cand["center"], lc) <= self.lost_owner_link_px
                        for lc in self.recent_owned_coords
                    )
                    novel_bg = (
                        self.step_count >= self.min_bg_steps
                        and self._prev_bg_frame is not None
                        and not is_roi_patch_stationary(
                            self._prev_bg_frame,
                            cand["roi_box"],
                            cand["ref_patch"],
                            ncc_thresh=0.75,
                            mad_thresh=15.0,
                        )
                    )
                    if near_lost or novel_bg:
                        tid = next_track_id_fn()
                        det = _RecoveredDetection(tid, cand["cls_id"], cand["box"], cand["conf"])
                        promoted.append(det)
                        existing_boxes.append(cand["box"])
                        existing_centers.append(cand["center"])
                        continue
            remaining.append(cand)

        self.candidates = remaining
        self._update_bg_snapshots(frame)
        return promoted


# ─────────────────────────────────────────────────────────────────────────────
#  AutoFindFSM — Finite State Machine with ID-merge and owner-lock
# ─────────────────────────────────────────────────────────────────────────────

class AutoFindFSM:
    """
    Manages the lifecycle of every tracked bag/item through four states:

        UNVERIFIED  →  IN_TRANSIT  →  WARNING  →  ABANDONED

    Key features:
      • Owner-lock: once an owner is assigned, only THAT person's return
        resets the timer — random passers-by are ignored.
      • ID-merge: when ByteTrack assigns a new ID to a bag that hasn't moved
        (common when a worn backpack is dropped), the FSM transplants the old
        memory entry to the new ID so timers and owner data survive.
      • Stationary ROI persistence: when a confirmed owner-bound bag drops out
        of YOLO detections while sitting motionless and unoccluded, its visual
        patch keeps the virtual track alive so abandonment timers continue.
    """

    def __init__(
        self,
        distance_threshold=150,
        abandoned_frame_limit=150,
        max_missing_frames=5,
        effective_fps=None,
        source_fps=None,
        abandoned_seconds=None,
        initial_owner_frames=5,
        stationary_ncc_threshold=DEFAULT_STATIONARY_NCC_THRESH,
        stationary_mad_threshold=DEFAULT_STATIONARY_MAD_THRESH,
        person_occlusion_cover_threshold=DEFAULT_OCCLUSION_COVER_THRESH,
        person_occlusion_iou_threshold=DEFAULT_OCCLUSION_IOU_THRESH,
    ):
        self.bag_memory = {}                        # bag_id → dict
        self.distance_threshold = distance_threshold
        self.initial_owner_frames = max(1, int(initial_owner_frames))
        self.stationary_ncc_threshold = float(stationary_ncc_threshold)
        self.stationary_mad_threshold = float(stationary_mad_threshold)
        self.person_occlusion_cover_threshold = float(person_occlusion_cover_threshold)
        self.person_occlusion_iou_threshold = float(person_occlusion_iou_threshold)
        self.source_fps = (
            float(source_fps) if source_fps is not None and source_fps > 0 else None
        )
        self.abandoned_seconds = (
            float(abandoned_seconds) if abandoned_seconds is not None else None
        )
        self._base_abandoned_frame_limit = max(1, int(abandoned_frame_limit))
        self._base_max_missing_frames = max(0, int(max_missing_frames))
        self._exact_frames_alone: dict[int, tuple[int, float]] = {}
        self._roi_state: dict[int, dict] = {}
        self.effective_fps: Optional[float] = None
        self.abandoned_frame_limit = self._base_abandoned_frame_limit
        self.max_missing_frames = self._base_max_missing_frames
        self.update_effective_fps(effective_fps)

    def update_effective_fps(self, effective_fps: Optional[float]) -> None:
        """Recalculate frame thresholds and rescale active timers when effective FPS changes."""
        old_effective_fps = self.effective_fps
        self.effective_fps = (
            float(effective_fps) if effective_fps is not None and effective_fps > 0 else None
        )

        if self.effective_fps is not None and self.abandoned_seconds is not None:
            self.abandoned_frame_limit = max(1, round(self.abandoned_seconds * self.effective_fps))
        elif self.effective_fps is not None and self.source_fps is not None and self.source_fps > 0:
            scale = self.effective_fps / float(self.source_fps)
            self.abandoned_frame_limit = max(1, round(self._base_abandoned_frame_limit * scale))
        else:
            self.abandoned_frame_limit = self._base_abandoned_frame_limit

        if self.effective_fps is not None and self.source_fps is not None and self.source_fps > 0:
            scale = self.effective_fps / float(self.source_fps)
            self.max_missing_frames = max(1, round(self._base_max_missing_frames * scale))
        else:
            self.max_missing_frames = self._base_max_missing_frames

        if (
            old_effective_fps is not None
            and self.effective_fps is not None
            and old_effective_fps > 0
            and old_effective_fps != self.effective_fps
        ):
            ratio = self.effective_fps / old_effective_fps
            for bag_id, data in self.bag_memory.items():
                if data.get("state") == "WARNING" and data.get("frames_alone", 0) > 0:
                    prev_int, prev_exact = self._exact_frames_alone.get(
                        bag_id, (data["frames_alone"], float(data["frames_alone"]))
                    )
                    base_exact = prev_exact if prev_int == data["frames_alone"] else float(data["frames_alone"])
                    new_exact = max(0.0, base_exact * ratio)
                    new_int = max(0, round(new_exact))
                    data["frames_alone"] = new_int
                    self._exact_frames_alone[bag_id] = (new_int, new_exact)
                if data.get("missing_frames", 0) > 0:
                    data["missing_frames"] = max(0, round(data["missing_frames"] * ratio))

    def _refresh_roi_reference(self, bag_id: int, bbox, center, detected_people, frame) -> None:
        """Capture or refresh the stationary ROI reference patch for a detected bag."""
        if frame is None:
            return
        patch, roi_box = extract_roi_patch(frame, bbox)
        if patch is None or roi_box is None:
            return
        prev = self._roi_state.get(bag_id)
        occluded = is_box_occluded_by_people(
            roi_box,
            detected_people,
            cover_thresh=self.person_occlusion_cover_threshold,
            iou_thresh=self.person_occlusion_iou_threshold,
        )
        if (
            not occluded
            or prev is None
            or math.dist(center, prev["center"]) > 20.0
        ):
            self._roi_state[bag_id] = {
                "patch": patch,
                "roi_box": roi_box,
                "center": center,
            }

    def _is_confirmed_roi_stationary(self, bag_id: int, data: dict, detected_people, frame) -> bool:
        """Return True if a missing confirmed owner-bound bag remains stationary & unoccluded."""
        if frame is None or data.get("owner_id") is None:
            return False
        roi_info = self._roi_state.get(bag_id)
        if roi_info is None:
            return False
        roi_box = roi_info["roi_box"]
        if is_box_occluded_by_people(
            roi_box,
            detected_people,
            cover_thresh=self.person_occlusion_cover_threshold,
            iou_thresh=self.person_occlusion_iou_threshold,
        ):
            return False
        return is_roi_patch_stationary(
            frame,
            roi_box,
            roi_info["patch"],
            ncc_thresh=self.stationary_ncc_threshold,
            mad_thresh=self.stationary_mad_threshold,
        )

    # ── public entry-point (called once per frame) ──────────────────────────
    def update(self, detected_bags, detected_people, frame=None):
        """
        Parameters
        ----------
        detected_bags  : list of per-detection box objects (from results[0].boxes)
                         that belong to bag classes.
        detected_people: list of per-detection box objects (from results[0].boxes)
                         that belong to class 0 (Person).
        frame          : optional BGR frame array in the same coordinate space as
                         detections, enabling stationary ROI persistence for
                         confirmed owner-bound bags across detector dropouts.

        Returns
        -------
        bag_memory : dict  — the full state dictionary keyed by bag track_id.
        """
        detected_bags = list(detected_bags)
        detected_people = list(detected_people)
        current_bag_ids = {int(bag.id.item()) for bag in detected_bags if bag.id is not None}

        # ── 1. Register / update every detected bag ────────────────────────
        for bag in detected_bags:
            bag_id = int(bag.id.item()) if bag.id is not None else None
            if bag_id is None:
                continue

            x1, y1, x2, y2 = bag.xyxy[0].tolist()
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            raw_cls = getattr(bag, "cls", None)

            if bag_id not in self.bag_memory:
                # ── ID-merge fallback ──────────────────────────────────────
                # If an old entry (now missing from the frame) sits within
                # 50 px of this "new" detection, assume it's the same bag
                # with a fresh tracker ID → transplant the old memory.
                merged = False
                for old_id, old_data in list(self.bag_memory.items()):
                    if old_id not in current_bag_ids:
                        old_cx, old_cy = old_data["coords"]
                        if math.dist((cx, cy), (old_cx, old_cy)) < 50:
                            self.bag_memory[bag_id] = self.bag_memory.pop(old_id)
                            if old_id in self._exact_frames_alone:
                                self._exact_frames_alone[bag_id] = self._exact_frames_alone.pop(old_id)
                            if old_id in self._roi_state:
                                self._roi_state[bag_id] = self._roi_state.pop(old_id)
                            self.bag_memory[bag_id]["coords"] = (cx, cy)
                            self.bag_memory[bag_id]["bounding_box"] = (x1, y1, x2, y2)
                            self.bag_memory[bag_id]["missing_frames"] = 0
                            self.bag_memory[bag_id]["roi_persisted"] = False
                            self.bag_memory[bag_id]["tracked_frames"] = (
                                self.bag_memory[bag_id].get("tracked_frames", 0) + 1
                            )
                            if raw_cls is not None:
                                self.bag_memory[bag_id]["cls_id"] = int(raw_cls.item())
                            merged = True
                            break

                if not merged:
                    # Brand-new bag — start as UNVERIFIED
                    self.bag_memory[bag_id] = {
                        "owner_id": None,
                        "state": "UNVERIFIED",
                        "frames_alone": 0,
                        "missing_frames": 0,
                        "tracked_frames": 1,
                        "roi_persisted": False,
                        "coords": (cx, cy),
                        "bounding_box": (x1, y1, x2, y2),
                    }
                    if raw_cls is not None:
                        self.bag_memory[bag_id]["cls_id"] = int(raw_cls.item())
            else:
                # Existing track — just refresh spatial data
                self.bag_memory[bag_id]["coords"] = (cx, cy)
                self.bag_memory[bag_id]["bounding_box"] = (x1, y1, x2, y2)
                self.bag_memory[bag_id]["missing_frames"] = 0
                self.bag_memory[bag_id]["roi_persisted"] = False
                self.bag_memory[bag_id]["tracked_frames"] = (
                    self.bag_memory[bag_id].get("tracked_frames", 0) + 1
                )
                if raw_cls is not None:
                    self.bag_memory[bag_id]["cls_id"] = int(raw_cls.item())

            self._refresh_roi_reference(bag_id, (x1, y1, x2, y2), (cx, cy), detected_people, frame)

        # ── 2. Run state transitions ───────────────────────────────────────
        current_bag_id_set = set(current_bag_ids)
        for bag_id, data in list(self.bag_memory.items()):
            if bag_id not in current_bag_id_set:
                owner_id = data.get("owner_id")
                owner_box = None
                owner_dist = float("inf")
                if owner_id is not None:
                    for person in detected_people:
                        if person.id is not None and int(person.id.item()) == owner_id:
                            px1, py1, px2, py2 = person.xyxy[0].tolist()
                            p_cx, p_cy = (px1 + px2) / 2, (py1 + py2) / 2
                            owner_dist = math.dist(data["coords"], (p_cx, p_cy))
                            owner_box = person
                            break

                # If the confirmed owner re-associates within proximity_thresh while
                # occluding or standing beside the ROI, reset IN_TRANSIT normally.
                roi_info = self._roi_state.get(bag_id)
                owner_reassociated = (
                    owner_box is not None
                    and owner_dist < self.distance_threshold
                    and roi_info is not None
                    and is_box_occluded_by_people(
                        roi_info["roi_box"],
                        [owner_box],
                        cover_thresh=self.person_occlusion_cover_threshold,
                        iou_thresh=self.person_occlusion_iou_threshold,
                    )
                )

                if owner_reassociated or self._is_confirmed_roi_stationary(bag_id, data, detected_people, frame):
                    # Keep confirmed stationary bag virtual track alive across YOLO dropouts.
                    data["missing_frames"] = 0
                    data["roi_persisted"] = True
                else:
                    # Hold state & frames_alone frozen for brief occlusions; purge stale/picked-up tracks.
                    data["roi_persisted"] = False
                    data["missing_frames"] = data.get("missing_frames", 0) + 1
                    if data["missing_frames"] > self.max_missing_frames:
                        del self.bag_memory[bag_id]
                        self._exact_frames_alone.pop(bag_id, None)
                        self._roi_state.pop(bag_id, None)
                    continue

            state = data["state"]

            # ── Assign an owner only while unverified or not yet assigned ──
            if state == "UNVERIFIED" or (state == "IN_TRANSIT" and data["owner_id"] is None):
                closest_person = None
                min_dist = float("inf")

                for person in detected_people:
                    if person.id is None:
                        continue
                    p_id = int(person.id.item())
                    px1, py1, px2, py2 = person.xyxy[0].tolist()
                    p_cx, p_cy = (px1 + px2) / 2, (py1 + py2) / 2

                    dist = math.dist(data["coords"], (p_cx, p_cy))
                    if dist < min_dist:
                        min_dist = dist
                        closest_person = p_id

                # Allow delayed track initialization near owner (1.5x radius) only
                # during the first few tracked frames; unowned objects beyond this
                # stay UNVERIFIED cleanly.
                tracked_frames = data.get("tracked_frames", 1)
                bind_threshold = (
                    1.5 * self.distance_threshold
                    if tracked_frames <= self.initial_owner_frames
                    else self.distance_threshold
                )
                if min_dist < bind_threshold:
                    data["owner_id"] = closest_person
                    data["state"] = "IN_TRANSIT"
                    data["frames_alone"] = 0
                    self._exact_frames_alone.pop(bag_id, None)
                elif state == "IN_TRANSIT":
                    # Owner moved away → enter WARNING
                    data["state"] = "WARNING"

            # ── Evaluate separation and return against the locked owner ───
            elif state in ("IN_TRANSIT", "WARNING"):
                owner_found = False
                owner_dist = float("inf")

                for person in detected_people:
                    if person.id is not None and int(person.id.item()) == data["owner_id"]:
                        owner_found = True
                        px1, py1, px2, py2 = person.xyxy[0].tolist()
                        p_cx, p_cy = (px1 + px2) / 2, (py1 + py2) / 2
                        owner_dist = math.dist(data["coords"], (p_cx, p_cy))
                        break

                if owner_found and owner_dist < self.distance_threshold:
                    data["state"] = "IN_TRANSIT"
                    data["frames_alone"] = 0
                    self._exact_frames_alone.pop(bag_id, None)
                elif state == "IN_TRANSIT":
                    data["state"] = "WARNING"
                else:
                    old_frames_alone = data["frames_alone"]
                    data["frames_alone"] += 1
                    if bag_id in self._exact_frames_alone:
                        prev_int, prev_exact = self._exact_frames_alone[bag_id]
                        if prev_int == old_frames_alone:
                            self._exact_frames_alone[bag_id] = (data["frames_alone"], prev_exact + 1.0)
                        else:
                            self._exact_frames_alone.pop(bag_id, None)
                    if data["frames_alone"] >= self.abandoned_frame_limit:
                        data["state"] = "ABANDONED"

        return self.bag_memory


# ─────────────────────────────────────────────────────────────────────────────
#  Camera ID & Alert helpers — crop and save item + owner on ABANDONED trigger
# ─────────────────────────────────────────────────────────────────────────────

def sanitize_camera_id(raw_camera_id: str) -> str:
    """Sanitize camera_id to filesystem-safe characters, defaulting to 'cam1'."""
    if not raw_camera_id:
        return "cam1"
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw_camera_id).strip()).strip("_")
    return cleaned or "cam1"


def derive_camera_id(video_source: str) -> str:
    """Derive a sanitized camera_id from a video file path or numeric source index."""
    source_str = str(video_source).strip()
    if source_str.isdigit():
        return f"cam{source_str}"
    stem = os.path.splitext(os.path.basename(source_str))[0]
    return sanitize_camera_id(stem)


def trigger_alert(frame, bag_id, bag_data, detected_people, alerts_dir=None, camera_id="cam1", video_timestamp_sec=None) -> bool:
    """Save crops of the abandoned item and the last-known owner to disk."""
    alerts_dir = os.path.abspath(alerts_dir or os.path.join(os.path.dirname(__file__), "alerts"))
    try:
        os.makedirs(alerts_dir, exist_ok=True)
    except OSError as exc:
        print(f"[WARN] Cannot create alerts directory: {exc}")
        return False
    safe_cam_id = sanitize_camera_id(camera_id)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    h, w = frame.shape[:2]

    # ── Item crop ──────────────────────────────────────────────────────────
    bx1, by1, bx2, by2 = [int(round(v)) for v in bag_data["bounding_box"]]
    bx1, by1 = min(w, max(0, bx1)), min(h, max(0, by1))
    bx2, by2 = min(w, max(0, bx2)), min(h, max(0, by2))
    item_crop = frame[by1:by2, bx1:bx2]

    item_crop_path = os.path.join(alerts_dir, f"alert_{safe_cam_id}_{timestamp}_item_{bag_id}.jpg")
    if item_crop.size == 0:
        return False
    try:
        if not cv2.imwrite(item_crop_path, item_crop):
            return False
    except (cv2.error, OSError):
        return False

    # ── Owner crop (scan current detections for the locked owner_id) ──────
    owner_id = bag_data.get("owner_id")
    owner_crop_path = None
    if owner_id is not None:
        for person in detected_people:
            if person.id is not None and int(person.id.item()) == owner_id:
                px1, py1, px2, py2 = [int(round(v)) for v in person.xyxy[0].tolist()]
                px1, py1 = min(w, max(0, px1)), min(h, max(0, py1))
                px2, py2 = min(w, max(0, px2)), min(h, max(0, py2))
                person_crop = frame[py1:py2, px1:px2]
                if person_crop.size > 0:
                    owner_crop_path = os.path.join(
                        alerts_dir, f"alert_{safe_cam_id}_{timestamp}_person_{owner_id}.jpg"
                    )
                    try:
                        if not cv2.imwrite(owner_crop_path, person_crop):
                            return False
                    except (cv2.error, OSError):
                        return False
                    print(f"[ALERT][{safe_cam_id}] Associated person crop saved → {owner_crop_path}")
                else:
                    return False
                break

    # ── Save Metadata for Phase 2 & 3 (atomic write) ───────────────────────
    event_id = f"{safe_cam_id}_{timestamp}_{bag_id}"
    metadata = {
        "event_id": event_id,
        "camera_id": safe_cam_id,
        "timestamp": timestamp,
        "bag_id": bag_id,
        "owner_id": owner_id,
        "item_crop_path": item_crop_path,
        "status": "pending_vlm_review",
    }
    if owner_crop_path is not None:
        metadata["owner_crop_path"] = owner_crop_path

    json_path = os.path.join(alerts_dir, f"alert_{safe_cam_id}_{timestamp}_metadata_{bag_id}.json")
    if video_timestamp_sec is not None and math.isfinite(video_timestamp_sec):
        metadata["video_timestamp_sec"] = float(video_timestamp_sec)
    try:
        atomic_write_json(json_path, metadata)
    except OSError as exc:
        print(f"[WARN] Alert publication failed: {exc}")
        return False
    return True



# ─────────────────────────────────────────────────────────────────────────────
#  Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────

# BGR colour map
STATE_COLOURS = {
    "UNVERIFIED": (128, 128, 128),   # Grey  — not yet claimed
    "IN_TRANSIT": (255, 0, 0),       # Blue  — guarded
    "WARNING":    (0, 255, 255),     # Yellow — separated, timer running
    "ABANDONED":  (0, 0, 255),       # Red   — alert fired
}

COCO_NAMES = {24: "Backpack", 26: "Handbag", 28: "Suitcase"}


def draw_overlays(frame, tracked_bags, detected_people, detected_bags, fps):
    """Draw bounding boxes, labels, tethers, and person boxes on the frame."""

    # ── Person boxes (green) ───────────────────────────────────────────────
    for person in detected_people:
        if person.id is None:
            continue
        p_id = int(person.id.item())
        px1, py1, px2, py2 = [int(v) for v in person.xyxy[0].tolist()]
        cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 0), 2)
        cv2.putText(frame, f"Person {p_id}", (px1, py1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # ── Bag boxes + state overlays ─────────────────────────────────────────
    for bag_id, data in tracked_bags.items():
        state = data["state"]

        # Skip unverified items (no owner provenance yet)
        if state == "UNVERIFIED":
            continue

        colour = STATE_COLOURS.get(state, (255, 255, 255))
        bx1, by1, bx2, by2 = [int(v) for v in data["bounding_box"]]
        cx, cy = int(data["coords"][0]), int(data["coords"][1])

        cv2.rectangle(frame, (bx1, by1), (bx2, by2), colour, 2)

        # Label: class name + state + timer
        # Try to resolve the COCO class name from the raw detections
        class_label = "Item"
        for bag in detected_bags:
            if bag.id is not None and int(bag.id.item()) == bag_id:
                cls_id = int(bag.cls.item())
                class_label = COCO_NAMES.get(cls_id, f"Cls{cls_id}")
                break
        if class_label == "Item" and data.get("cls_id") is not None:
            cls_id = int(data["cls_id"])
            class_label = COCO_NAMES.get(cls_id, f"Cls{cls_id}")

        label = f"{class_label} {bag_id} [{state}]"
        if state in ["WARNING", "ABANDONED"] and fps > 0:
            secs = int(data["frames_alone"] // fps)
            label += f" {secs}s"

        cv2.putText(frame, label, (bx1, by1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)

        # Tether line from item centroid → owner centroid while in WARNING
        if state == "WARNING" and data["owner_id"] is not None:
            for person in detected_people:
                if person.id is not None and int(person.id.item()) == data["owner_id"]:
                    px1, py1, px2, py2 = person.xyxy[0].tolist()
                    pcx, pcy = int((px1 + px2) / 2), int((py1 + py2) / 2)
                    cv2.line(frame, (cx, cy), (pcx, pcy), (0, 255, 255), 1)
                    break

    return frame


def draw_hud(
    frame,
    camera_id: str,
    actual_pos: int,
    total_frames: int,
    source_fps: float,
    frame_stride: int,
    imgsz: int,
    effective_fps: float,
    resize_width: int = 0,
):
    """Draw the status and active optimization parameters onto the HUD banner."""
    ts = actual_pos / source_fps if source_fps > 0 else 0.0
    status = f"[{camera_id}] Frame: {actual_pos}/{total_frames} | Time: {ts:.1f}s | PLAYING"
    opt_parts = [f"stride={frame_stride}", f"imgsz={imgsz}", f"eff_fps={effective_fps:.1f}"]
    if resize_width > 0:
        opt_parts.append(f"resize_w={resize_width}")
    opt_line = " | ".join(opt_parts)

    cv2.putText(frame, status, (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, opt_line, (20, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return frame


# ─────────────────────────────────────────────────────────────────────────────
#  Scaling & Optimization Helpers
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def _resolve_project_asset(filename: str) -> str:
    """Return filename if present in CWD, else resolve relative to PROJECT_ROOT."""
    if os.path.exists(filename):
        return filename
    candidate = os.path.join(PROJECT_ROOT, filename)
    return candidate if os.path.exists(candidate) else filename


def compute_effective_fps(source_fps: float, frame_stride: int) -> float:
    """Compute effective FSM processing FPS from source video FPS and frame stride."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be >= 1")
    safe_source_fps = float(source_fps) if source_fps > 0 else 30.0
    return safe_source_fps / float(frame_stride)


def resize_frame_for_inference(frame, resize_width: int):
    """
    Downscale incoming frame to resize_width (preserving aspect ratio) before inference.

    Returns (inference_frame, scale_x, scale_y) where multiplying inference coordinates
    by (scale_x, scale_y) maps bounding boxes back to original frame coordinates.
    """
    orig_h, orig_w = frame.shape[:2]
    if resize_width <= 0 or resize_width >= orig_w:
        return frame, 1.0, 1.0

    target_w = int(resize_width)
    target_h = max(1, round(orig_h * (target_w / orig_w)))
    resized = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
    scale_x = orig_w / float(target_w)
    scale_y = orig_h / float(target_h)
    return resized, scale_x, scale_y


class _ScaledDetection:
    """Lightweight detection box proxy scaling xyxy back to original frame coordinates."""

    def __init__(self, box, scale_x: float, scale_y: float):
        self.id = box.id
        self.cls = box.cls
        self.conf = getattr(box, "conf", None)
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        self.xyxy = np.array(
            [[x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]],
            dtype=float,
        )


def rescale_detections(boxes, scale_x: float, scale_y: float):
    """Map YOLO detection boxes from resized inference space back to original frame space."""
    if boxes is None:
        return []
    if scale_x == 1.0 and scale_y == 1.0:
        return list(boxes)
    return [_ScaledDetection(box, scale_x, scale_y) for box in boxes]


# ─────────────────────────────────────────────────────────────────────────────
#  Per-Camera Isolated State & Tracker Helpers
# ─────────────────────────────────────────────────────────────────────────────

PERSON_CLASS = 0
BAG_CLASSES = [24, 26, 28]                       # Backpack, Handbag, Suitcase
ALL_CLASSES = [PERSON_CLASS] + BAG_CLASSES        # Feed all to YOLO
DISTANCE_THRESHOLD = 150                          # px — owner proximity
ABANDONED_SECONDS = 5                             # nominal reference seconds
BASE_ABANDONED_FRAMES = 10                        # active 1x baseline frames
BASE_MAX_MISSING_FRAMES = 5                       # occlusion hold frames at 1x
DEFAULT_INITIAL_OWNER_FRAMES = 5                  # extended 1.5x owner-bind grace frames
DEFAULT_NEW_TRACK_THRESH = 0.42
DEFAULT_TRACK_HIGH_THRESH = 0.42
DEFAULT_TRACK_LOW_THRESH = 0.10
DEFAULT_TRACK_BUFFER = 45
DEFAULT_MIN_SCALED_TRACK_BUFFER = 12


def scale_track_buffer(
    base_track_buffer: int,
    frame_stride: int,
    min_buffer: int = DEFAULT_MIN_SCALED_TRACK_BUFFER,
) -> int:
    """Scale ByteTrack frame retention cleanly when frame_stride > 1."""
    base = max(1, int(base_track_buffer))
    stride = max(1, int(frame_stride))
    if stride == 1:
        return base
    return max(min(base, int(min_buffer)), round(base / stride))


def build_stream_tracker_config(
    base_cfg: IterableSimpleNamespace,
    frame_stride: int = 1,
    new_track_thresh: Optional[float] = None,
) -> IterableSimpleNamespace:
    """Return a per-stream tracker config with scaled track_buffer and threshold overrides."""
    cfg_dict = dict(vars(base_cfg))
    base_buffer = int(cfg_dict.get("_base_track_buffer", cfg_dict.get("track_buffer", DEFAULT_TRACK_BUFFER)))
    cfg_dict["_base_track_buffer"] = base_buffer
    cfg_dict["track_buffer"] = scale_track_buffer(base_buffer, frame_stride)
    cfg_dict["track_low_thresh"] = float(cfg_dict.get("track_low_thresh", DEFAULT_TRACK_LOW_THRESH))
    base_high = float(cfg_dict.get("track_high_thresh", DEFAULT_TRACK_HIGH_THRESH))
    if new_track_thresh is not None:
        thresh = float(new_track_thresh)
        cfg_dict["new_track_thresh"] = thresh
        cfg_dict["track_high_thresh"] = min(base_high, thresh)
    else:
        cfg_dict["track_high_thresh"] = base_high
    return IterableSimpleNamespace(**cfg_dict)


def load_tracker_config(tracker_path: str) -> IterableSimpleNamespace:
    """Load an Ultralytics tracker YAML configuration."""
    resolved = check_yaml(tracker_path)
    return IterableSimpleNamespace(**YAML.load(resolved))


def create_camera_tracker(tracker_cfg: IterableSimpleNamespace) -> BYTETracker:
    """
    Create an independent BYTETracker instance with an isolated track-ID counter.

    Ultralytics' stock STrack increments a shared class-level BaseTrack._count across
    all trackers; subclassing STrack per camera ensures concurrent camera streams never
    cross-contaminate or reset each other's track ID sequences.
    """

    class _IsolatedSTrack(STrack):
        _count = 0

        @classmethod
        def next_id(cls) -> int:
            cls._count += 1
            return cls._count

        @classmethod
        def reset_id(cls) -> None:
            cls._count = 0

    class _IsolatedBYTETracker(BYTETracker):
        track_class = _IsolatedSTrack

        def reset_id(self) -> None:
            super().reset_id()
            _IsolatedSTrack.reset_id()

    tracker = _IsolatedBYTETracker(args=tracker_cfg)
    tracker._base_track_buffer = int(
        getattr(tracker_cfg, "_base_track_buffer", getattr(tracker_cfg, "track_buffer", DEFAULT_TRACK_BUFFER))
    )
    return tracker


@dataclass
class CameraStreamState:
    """Isolated per-camera capture, ByteTrack, FSM, alert, and telemetry state."""

    camera_id: str
    source: str
    capture_source: int | str
    is_live_camera: bool
    cap: cv2.VideoCapture
    total_frames: int
    source_fps: float
    effective_fps: float
    tracker: BYTETracker
    fsm: AutoFindFSM
    window_name: str
    candidate_promoter: StationaryCandidatePromoter = field(default_factory=StationaryCandidatePromoter)
    alerted_ids: set[int] = field(default_factory=set)
    frames_read: int = 0
    frames_inferred: int = 0
    frames_skipped_cap: int = 0
    sample_index: int = 0
    active: bool = True
    eof: bool = False
    last_trackbar_pos: int = 0


def run_tracker_on_result(tracker: BYTETracker, result, infer_frame: np.ndarray) -> Optional[Boxes]:
    """Run a camera-isolated BYTETracker update on one YOLO prediction result."""
    raw_boxes = getattr(result, "boxes", None)
    if raw_boxes is None:
        det = Boxes(np.zeros((0, 6), dtype=np.float32), infer_frame.shape[:2])
    elif hasattr(raw_boxes, "cpu"):
        det = raw_boxes.cpu().numpy()
    else:
        det = raw_boxes

    tracks = tracker.update(det, infer_frame)
    if len(tracks) == 0:
        return None

    track_tensor = torch.as_tensor(tracks[:, :-1], dtype=torch.float32)
    clipped = ops.clip_boxes(track_tensor, infer_frame.shape[:2])
    return Boxes(clipped, infer_frame.shape[:2])


def split_tracked_detections(
    tracked_boxes: Optional[Boxes],
    scale_x: float,
    scale_y: float,
    person_class: int = PERSON_CLASS,
    bag_classes: tuple[int, ...] | list[int] = tuple(BAG_CLASSES),
):
    """Rescale tracked boxes to original frame space and split into people and bags."""
    detected_people = []
    detected_bags = []

    if tracked_boxes is not None and getattr(tracked_boxes, "id", None) is not None:
        scaled_boxes = rescale_detections(tracked_boxes, scale_x, scale_y)
        for box in scaled_boxes:
            cls_id = int(box.cls.item())
            if cls_id == person_class:
                detected_people.append(box)
            elif cls_id in bag_classes:
                detected_bags.append(box)

    return detected_people, detected_bags


def init_camera_stream(
    source: str,
    camera_id: str,
    tracker_cfg: IterableSimpleNamespace,
    frame_stride: int,
    start_frame: int,
    abandoned_seconds: Optional[float],
    new_track_thresh: Optional[float] = None,
) -> Optional[CameraStreamState]:
    """Open capture and initialize isolated tracker + FSM state for one camera stream."""
    safe_cam_id = sanitize_camera_id(camera_id)
    is_live_camera = str(source).strip().isdigit()
    capture_source: int | str = int(str(source).strip()) if is_live_camera else source

    cap = cv2.VideoCapture(capture_source)
    if not cap.isOpened():
        print(f"Error: Could not open video '{source}' for camera '{safe_cam_id}'")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
    source_fps = raw_fps if raw_fps > 0 else 30.0
    effective_fps = compute_effective_fps(source_fps, frame_stride)

    if start_frame > 0 and not is_live_camera:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    if abandoned_seconds is not None:
        fsm = AutoFindFSM(
            distance_threshold=DISTANCE_THRESHOLD,
            effective_fps=effective_fps,
            source_fps=source_fps,
            abandoned_seconds=abandoned_seconds,
            max_missing_frames=BASE_MAX_MISSING_FRAMES,
        )
    else:
        fsm = AutoFindFSM(
            distance_threshold=DISTANCE_THRESHOLD,
            abandoned_frame_limit=BASE_ABANDONED_FRAMES,
            max_missing_frames=BASE_MAX_MISSING_FRAMES,
            effective_fps=effective_fps,
            source_fps=source_fps,
        )

    stream_tracker_cfg = build_stream_tracker_config(
        tracker_cfg,
        frame_stride=frame_stride,
        new_track_thresh=new_track_thresh,
    )
    tracker = create_camera_tracker(stream_tracker_cfg)
    return CameraStreamState(
        camera_id=safe_cam_id,
        source=source,
        capture_source=capture_source,
        is_live_camera=is_live_camera,
        cap=cap,
        total_frames=total_frames,
        source_fps=source_fps,
        effective_fps=effective_fps,
        tracker=tracker,
        fsm=fsm,
        window_name=f"Auto-Find: Phase 1 [{safe_cam_id}]",
        last_trackbar_pos=start_frame,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 1 Static Load Balancing, Pacing & Queue-Pressure Helpers
# ─────────────────────────────────────────────────────────────────────────────

def count_pending_vlm_alerts(alerts_dir: str) -> int:
    """Count metadata JSON files in alerts_dir awaiting Phase 2 VLM review."""
    if not alerts_dir or not os.path.isdir(alerts_dir):
        return 0
    pending_count = 0
    pattern = os.path.join(glob.escape(alerts_dir), "alert_*_metadata_*.json")
    for json_path in glob.glob(pattern):
        if json_path.endswith(".tmp"):
            continue
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(metadata, dict) and metadata.get("status") == "pending_vlm_review":
            pending_count += 1
    return pending_count


def check_alert_queue_pressure(alerts_dir: str, threshold: int) -> tuple[int, bool]:
    """Warn without blocking when pending_vlm_review alerts exceed threshold."""
    if threshold <= 0:
        return 0, False
    pending_count = count_pending_vlm_alerts(alerts_dir)
    if pending_count > threshold:
        print(
            f"[WARN][QUEUE] Pending VLM review alerts in '{alerts_dir}' "
            f"({pending_count}) exceed threshold={threshold}; continuing without blocking."
        )
        return pending_count, True
    return pending_count, False


def compute_tick_sleep_seconds(
    work_sec: float,
    elapsed_sec: float,
    target_fps: Optional[float] = None,
    min_tick_ms: float = 0.0,
    compute_headroom: float = 0.0,
) -> tuple[float, float]:
    """
    Compute optional loop pacing sleep and fixed tick budget in seconds.

    Returns (sleep_sec, fixed_budget_sec) so the processing loop preserves
    compute headroom via target-fps / min-tick-ms floors or duty-cycle reserve.
    """
    if not math.isfinite(compute_headroom) or not (0.0 <= compute_headroom < 1.0):
        raise ValueError("compute_headroom must be finite and in [0.0, 1.0)")
    if not math.isfinite(min_tick_ms) or min_tick_ms < 0.0:
        raise ValueError("min_tick_ms must be finite and >= 0.0")
    if target_fps is not None and (not math.isfinite(target_fps) or target_fps <= 0.0):
        raise ValueError("target_fps must be finite and > 0.0")

    fixed_budget_sec = 0.0
    if min_tick_ms > 0:
        fixed_budget_sec = max(fixed_budget_sec, float(min_tick_ms) / 1000.0)
    if target_fps is not None and target_fps > 0:
        fixed_budget_sec = max(fixed_budget_sec, 1.0 / float(target_fps))

    headroom_budget_sec = 0.0
    if compute_headroom > 0 and work_sec > 0:
        headroom_budget_sec = work_sec / (1.0 - float(compute_headroom))

    required_budget_sec = max(fixed_budget_sec, headroom_budget_sec)
    if required_budget_sec <= 0.0:
        return 0.0, 0.0

    sleep_sec = max(0.0, required_budget_sec - max(0.0, elapsed_sec))
    return sleep_sec, fixed_budget_sec


# ─────────────────────────────────────────────────────────────────────────────
#  Stage 2 Dynamic Load Balancing Controller
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_STEP_BUDGET_MS = 100.0
DEFAULT_EMA_ALPHA = 0.30
DEFAULT_OVERLOAD_RATIO = 1.00
DEFAULT_UNDERLOAD_RATIO = 0.65
DEFAULT_CHECK_INTERVAL_STEPS = 2
DEFAULT_OVERLOAD_WINDOWS = 2
DEFAULT_UNDERLOAD_WINDOWS = 2
DEFAULT_QUEUE_CHECK_INTERVAL_STEPS = 2


def _format_batch_cap(cap: int) -> str:
    """Return a human-readable batch cap label ('unlimited' for 0)."""
    return str(cap) if cap > 0 else "unlimited"


def compute_percentile(values: list[float], percentile: float) -> float:
    """Compute linear-interpolated percentile from numeric samples (0.0 if empty)."""
    if not values:
        return 0.0
    if not math.isfinite(percentile) or not (0.0 <= percentile <= 100.0):
        raise ValueError("percentile must be finite and in [0.0, 100.0]")
    sorted_vals = sorted(float(v) for v in values)
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (percentile / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_vals[low]
    frac = rank - low
    return sorted_vals[low] * (1.0 - frac) + sorted_vals[high] * frac


def compute_step_budget_ms(
    target_fps: Optional[float] = None,
    min_tick_ms: float = 0.0,
    compute_headroom: float = 0.0,
    default_step_budget_ms: float = DEFAULT_STEP_BUDGET_MS,
) -> float:
    """
    Derive per-inference-step latency budget in ms from target_fps / min_tick_ms / headroom.

    Falls back to default_step_budget_ms when both target_fps and min_tick_ms are unset.
    """
    if not math.isfinite(compute_headroom) or not (0.0 <= compute_headroom < 1.0):
        raise ValueError("compute_headroom must be finite and in [0.0, 1.0)")
    if not math.isfinite(min_tick_ms) or min_tick_ms < 0.0:
        raise ValueError("min_tick_ms must be finite and >= 0.0")
    if target_fps is not None and (not math.isfinite(target_fps) or target_fps <= 0.0):
        raise ValueError("target_fps must be finite and > 0.0")
    if not math.isfinite(default_step_budget_ms) or default_step_budget_ms <= 0.0:
        raise ValueError("default_step_budget_ms must be finite and > 0.0")

    base_budget_ms = 0.0
    if target_fps is not None and target_fps > 0.0:
        base_budget_ms = max(base_budget_ms, 1000.0 / float(target_fps))
    if min_tick_ms > 0.0:
        base_budget_ms = max(base_budget_ms, float(min_tick_ms))
    if base_budget_ms <= 0.0:
        base_budget_ms = float(default_step_budget_ms)

    return base_budget_ms * (1.0 - float(compute_headroom))


class DynamicLoadBalancer:
    """
    Stage 2 dynamic load-balancing controller for multi-camera inference.

    Tracks EMA inference step latency to adapt active_stride within
    [base_frame_stride, max_frame_stride] with hysteresis, propagates updated
    effective_fps and FSM limits to active streams, and throttles effective batch
    cap (minimum 1) when pending_vlm_review alerts exceed alert_backlog_threshold.
    """

    def __init__(
        self,
        base_frame_stride: int,
        max_frame_stride: int,
        base_max_batch_size: int,
        alerts_dir: str,
        alert_backlog_threshold: int = 15,
        target_fps: Optional[float] = None,
        min_tick_ms: float = 0.0,
        compute_headroom: float = 0.0,
        default_step_budget_ms: float = DEFAULT_STEP_BUDGET_MS,
        ema_alpha: float = DEFAULT_EMA_ALPHA,
        overload_ratio: float = DEFAULT_OVERLOAD_RATIO,
        underload_ratio: float = DEFAULT_UNDERLOAD_RATIO,
        check_interval_steps: int = DEFAULT_CHECK_INTERVAL_STEPS,
        overload_windows: int = DEFAULT_OVERLOAD_WINDOWS,
        underload_windows: int = DEFAULT_UNDERLOAD_WINDOWS,
        queue_check_interval_steps: int = DEFAULT_QUEUE_CHECK_INTERVAL_STEPS,
    ) -> None:
        if base_frame_stride < 1:
            raise ValueError("base_frame_stride must be >= 1")
        if max_frame_stride < base_frame_stride:
            raise ValueError("max_frame_stride must be >= base_frame_stride")
        if base_max_batch_size < 0:
            raise ValueError("base_max_batch_size must be >= 0")
        if alert_backlog_threshold < 0:
            raise ValueError("alert_backlog_threshold must be >= 0")
        if not math.isfinite(ema_alpha) or not (0.0 < ema_alpha <= 1.0):
            raise ValueError("ema_alpha must be finite and in (0.0, 1.0]")
        if not math.isfinite(overload_ratio) or not math.isfinite(underload_ratio):
            raise ValueError("overload_ratio and underload_ratio must be finite")
        if underload_ratio <= 0.0 or underload_ratio >= overload_ratio:
            raise ValueError("must satisfy 0 < underload_ratio < overload_ratio")
        if check_interval_steps < 1 or overload_windows < 1 or underload_windows < 1:
            raise ValueError("check_interval_steps and hysteresis windows must be >= 1")
        if queue_check_interval_steps < 1:
            raise ValueError("queue_check_interval_steps must be >= 1")

        self.base_frame_stride = int(base_frame_stride)
        self.max_frame_stride = int(max_frame_stride)
        self.active_stride = self.base_frame_stride
        self.min_stride = self.base_frame_stride
        self.max_stride = self.base_frame_stride

        self.base_max_batch_size = int(base_max_batch_size)
        self.active_max_batch_size = self.base_max_batch_size
        self.alerts_dir = alerts_dir
        self.alert_backlog_threshold = int(alert_backlog_threshold)

        self.step_budget_ms = compute_step_budget_ms(
            target_fps=target_fps,
            min_tick_ms=min_tick_ms,
            compute_headroom=compute_headroom,
            default_step_budget_ms=default_step_budget_ms,
        )
        self.ema_alpha = float(ema_alpha)
        self.overload_threshold_ms = self.step_budget_ms * float(overload_ratio)
        self.underload_threshold_ms = self.step_budget_ms * float(underload_ratio)
        self.check_interval_steps = int(check_interval_steps)
        self.overload_windows = int(overload_windows)
        self.underload_windows = int(underload_windows)
        self.queue_check_interval_steps = int(queue_check_interval_steps)

        self.ema_step_ms: Optional[float] = None
        self.step_count = 0
        self._window_latencies_ms: list[float] = []
        self.overload_streak = 0
        self.underload_streak = 0
        self.step_latencies_ms: list[float] = []

        self.stride_adaptations = 0
        self.batch_adaptations = 0
        self.last_pending_alerts = 0
        self.max_pending_observed = 0

    @property
    def adaptation_events(self) -> int:
        """Total number of stride and batch-cap adaptation transitions."""
        return self.stride_adaptations + self.batch_adaptations

    def _apply_stride_to_streams(
        self,
        streams: list[CameraStreamState],
        old_stride: int,
        reason: str,
    ) -> None:
        """Propagate active_stride to active camera effective_fps and FSM limits."""
        updated_parts: list[str] = []
        for state in streams:
            if not state.active:
                continue
            new_effective_fps = compute_effective_fps(state.source_fps, self.active_stride)
            state.effective_fps = new_effective_fps
            state.fsm.update_effective_fps(new_effective_fps)
            base_buffer = getattr(state.tracker, "_base_track_buffer", DEFAULT_TRACK_BUFFER)
            state.tracker.max_frames_lost = scale_track_buffer(base_buffer, self.active_stride)
            updated_parts.append(
                f"{state.camera_id}={new_effective_fps:.2f}fps(limit={state.fsm.abandoned_frame_limit})"
            )
        cam_desc = ", ".join(updated_parts) if updated_parts else "no active streams"
        ema_val = self.ema_step_ms if self.ema_step_ms is not None else 0.0
        print(
            f"[DYN-LB] Stride adapted {old_stride} -> {self.active_stride} "
            f"(reason={reason}, ema_step_ms={ema_val:.2f}, "
            f"budget_ms={self.step_budget_ms:.2f}) | {cam_desc}"
        )

    def _evaluate_stride_window(
        self,
        window_avg_ms: float,
        streams: list[CameraStreamState],
    ) -> bool:
        """Apply hysteresis check for one completed latency window."""
        if self.ema_step_ms is None:
            return False

        if self.ema_step_ms > self.overload_threshold_ms and window_avg_ms > self.overload_threshold_ms:
            self.overload_streak += 1
            self.underload_streak = 0
            if self.overload_streak >= self.overload_windows and self.active_stride < self.max_frame_stride:
                old_stride = self.active_stride
                self.active_stride += 1
                self.max_stride = max(self.max_stride, self.active_stride)
                self.overload_streak = 0
                self.stride_adaptations += 1
                self._apply_stride_to_streams(streams, old_stride, reason="overload")
                return True
            return False

        if self.ema_step_ms < self.underload_threshold_ms and window_avg_ms < self.underload_threshold_ms:
            self.underload_streak += 1
            self.overload_streak = 0
            if self.underload_streak >= self.underload_windows and self.active_stride > self.base_frame_stride:
                old_stride = self.active_stride
                self.active_stride -= 1
                self.min_stride = min(self.min_stride, self.active_stride)
                self.underload_streak = 0
                self.stride_adaptations += 1
                self._apply_stride_to_streams(streams, old_stride, reason="underutilized")
                return True
            return False

        self.overload_streak = 0
        self.underload_streak = 0
        return False

    def sample_queue(self, active_stream_count: int) -> tuple[int, bool]:
        """
        Inspect pending VLM alert count and throttle or restore active_max_batch_size.

        Returns (pending_count, batch_cap_changed).
        """
        if self.alert_backlog_threshold <= 0:
            return self.last_pending_alerts, False

        pending = count_pending_vlm_alerts(self.alerts_dir)
        self.last_pending_alerts = pending
        self.max_pending_observed = max(self.max_pending_observed, pending)

        if pending > self.alert_backlog_threshold:
            stream_floor = max(1, int(active_stream_count))
            effective_current = (
                min(self.active_max_batch_size, stream_floor)
                if self.active_max_batch_size > 0
                else stream_floor
            )
            target_cap = max(1, effective_current // 2)
        else:
            target_cap = self.base_max_batch_size

        if target_cap == self.active_max_batch_size:
            return pending, False

        old_cap = self.active_max_batch_size
        self.active_max_batch_size = target_cap
        self.batch_adaptations += 1
        action = "throttled" if pending > self.alert_backlog_threshold else "restored"
        print(
            f"[DYN-LB] Batch cap {action} {_format_batch_cap(old_cap)} -> "
            f"{_format_batch_cap(target_cap)} "
            f"(pending_alerts={pending}, threshold={self.alert_backlog_threshold})"
        )
        return pending, True

    def record_step(
        self,
        step_ms: float,
        streams: list[CameraStreamState],
        alert_published: bool = False,
    ) -> tuple[bool, bool]:
        """
        Record one active inference step latency, adapt stride on window boundaries,
        and periodically sample alert queue pressure.

        Returns (stride_changed, batch_cap_changed).
        """
        safe_step_ms = max(0.0, float(step_ms))
        self.step_count += 1
        self.step_latencies_ms.append(safe_step_ms)

        if self.ema_step_ms is None:
            self.ema_step_ms = safe_step_ms
        else:
            self.ema_step_ms = (
                self.ema_alpha * safe_step_ms + (1.0 - self.ema_alpha) * self.ema_step_ms
            )

        stride_changed = False
        self._window_latencies_ms.append(safe_step_ms)
        if len(self._window_latencies_ms) >= self.check_interval_steps:
            window_avg_ms = sum(self._window_latencies_ms) / len(self._window_latencies_ms)
            self._window_latencies_ms.clear()
            stride_changed = self._evaluate_stride_window(window_avg_ms, streams)

        batch_changed = False
        if alert_published or (self.step_count % self.queue_check_interval_steps == 0):
            active_count = sum(1 for state in streams if state.active)
            _, batch_changed = self.sample_queue(active_stream_count=active_count)

        return stride_changed, batch_changed


def collect_tick_batch(
    streams: list[CameraStreamState],
    rr_cursor: int,
    max_batch_size: Optional[int],
    frame_stride: int,
    resize_width: int,
    end_frame: Optional[int],
) -> tuple[
    list[tuple[str, np.ndarray]],
    dict[str, tuple[np.ndarray, np.ndarray, float, float]],
    int,
    int,
]:
    """
    Collect up to max_batch_size due camera frames using fair round-robin selection.

    Non-due stride frames still advance via cap.grab(). Due cameras deferred by
    max_batch_size do not lose frames and move to the front on subsequent ticks.
    """
    num_streams = len(streams)
    if num_streams == 0:
        return [], {}, 0, 0

    cap = int(max_batch_size) if max_batch_size is not None else 0

    due_flags = [False] * num_streams
    for idx, state in enumerate(streams):
        if not state.active:
            continue

        if not state.cap.isOpened():
            state.active = False
            state.eof = True
            continue

        current_video_frame = int(state.cap.get(cv2.CAP_PROP_POS_FRAMES))
        if end_frame is not None and not state.is_live_camera and current_video_frame >= end_frame:
            print(f"[{state.camera_id}] Reached end_frame={end_frame}.")
            state.active = False
            state.eof = True
            continue

        if frame_stride > 1 and (state.sample_index % frame_stride) != 0:
            ret = state.cap.grab()
            if not ret:
                print(f"[{state.camera_id}] End of video reached.")
                state.active = False
                state.eof = True
                continue
            state.frames_read += 1
            state.sample_index += 1
            continue

        due_flags[idx] = True

    active_batch: list[tuple[str, np.ndarray]] = []
    batch_context: dict[str, tuple[np.ndarray, np.ndarray, float, float]] = {}
    tick_skipped_cap = 0
    last_selected_idx: Optional[int] = None

    start_idx = (rr_cursor % num_streams) if cap > 0 else 0
    ordered_indices = [(start_idx + offset) % num_streams for offset in range(num_streams)]

    for idx in ordered_indices:
        if not due_flags[idx]:
            continue

        state = streams[idx]
        if cap > 0 and len(active_batch) >= cap:
            state.frames_skipped_cap += 1
            tick_skipped_cap += 1
            continue

        ret, frame = state.cap.read()
        if not ret:
            print(f"[{state.camera_id}] End of video reached.")
            state.active = False
            state.eof = True
            continue

        state.frames_read += 1
        state.sample_index += 1
        state.frames_inferred += 1

        infer_frame, scale_x, scale_y = resize_frame_for_inference(frame, resize_width)
        active_batch.append((state.camera_id, infer_frame))
        batch_context[state.camera_id] = (frame, infer_frame, scale_x, scale_y)
        last_selected_idx = idx

    next_rr_cursor = rr_cursor
    if cap <= 0:
        next_rr_cursor = 0
    elif cap < num_streams and last_selected_idx is not None:
        next_rr_cursor = (last_selected_idx + 1) % num_streams

    return active_batch, batch_context, next_rr_cursor, tick_skipped_cap


# ─────────────────────────────────────────────────────────────────────────────
#  CLI & Main batched video loop
# ─────────────────────────────────────────────────────────────────────────────

def nothing(_):
    pass


def parse_args(argv=None):
    """Parse CLI arguments for single/multi-stream sources, camera IDs, and optimizations."""
    parser = argparse.ArgumentParser(
        description="Auto-Find Phase 1 — Abandoned Object Detection & Tracking"
    )
    parser.add_argument(
        "video_path",
        nargs="?",
        default=None,
        help="Path to single video file or numeric webcam index (default: input.mp4)",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Single video file path or numeric webcam index (backward-compatible flag)",
    )
    parser.add_argument(
        "--camera-id",
        default=None,
        help="Camera identifier for single-stream mode (default: cam1)",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="List of video file paths or stream indices for batched multi-camera inference",
    )
    parser.add_argument(
        "--camera-ids",
        nargs="+",
        default=None,
        help="Matching list of unique camera IDs corresponding to --sources",
    )
    parser.add_argument(
        "--auto-camera-id",
        action="store_true",
        help="Derive camera_id(s) from the video clip filename/source when omitted",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Sample and process every N-th frame while scaling FSM effective FPS (default: 1)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference image resolution (default: 640)",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=0,
        help="Optional target width to downscale frames prior to inference; 0 disables (default: 0)",
    )
    parser.add_argument(
        "--alerts-dir",
        default=os.environ.get("ARGUS_ALERTS_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "alerts"),
        help="Directory for alert crops and metadata (default: project/alerts or ARGUS_ALERTS_DIR)",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Optional 0-based start frame index for bounded file processing (default: 0)",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Optional exclusive stop frame index for bounded file processing (default: full video)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without OpenCV display window or waitKey delay (for servers/benchmarks)",
    )
    parser.add_argument(
        "--abandoned-seconds",
        type=float,
        default=None,
        help="Optional abandonment duration in seconds; defaults to the legacy 10-frame baseline scaled by effective FPS",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=0,
        help="Maximum frames per YOLO predict batch; 0 allows all due cameras (default: 0)",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=None,
        help="Optional target loop tick rate (ticks/sec) for compute headroom pacing (default: unthrottled)",
    )
    parser.add_argument(
        "--min-tick-ms",
        type=float,
        default=0.0,
        help="Optional minimum loop tick duration in milliseconds for compute headroom; 0 disables (default: 0.0)",
    )
    parser.add_argument(
        "--compute-headroom",
        type=float,
        default=0.0,
        help="Optional idle compute headroom fraction in [0.0, 1.0) reserved per active tick (default: 0.0)",
    )
    parser.add_argument(
        "--pending-alert-warn-threshold",
        type=int,
        default=0,
        help="Optional queue-pressure warning threshold for pending_vlm_review alerts in --alerts-dir; 0 disables (default: 0)",
    )
    parser.add_argument(
        "--dynamic-load-balance",
        action="store_true",
        help="Enable Stage 2 opt-in dynamic stride and batch-cap load balancing (default: False)",
    )
    parser.add_argument(
        "--max-frame-stride",
        type=int,
        default=6,
        help="Maximum adaptive frame stride for Stage 2 dynamic load balancing; must be >= --frame-stride (default: 6)",
    )
    parser.add_argument(
        "--alert-backlog-threshold",
        type=int,
        default=15,
        help="Pending pending_vlm_review alert threshold for Stage 2 batch throttling; 0 disables (default: 15)",
    )
    parser.add_argument(
        "--new-track-thresh",
        type=float,
        default=DEFAULT_NEW_TRACK_THRESH,
        help=f"ByteTrack confidence threshold for initiating new tracks (default: {DEFAULT_NEW_TRACK_THRESH:.2f})",
    )

    args = parser.parse_args(argv)
    if args.frame_stride < 1:
        parser.error("--frame-stride must be >= 1")
    if args.max_frame_stride < 1:
        parser.error("--max-frame-stride must be >= 1")
    if args.max_frame_stride < args.frame_stride:
        parser.error("--max-frame-stride must be >= --frame-stride")
    if args.alert_backlog_threshold < 0:
        parser.error("--alert-backlog-threshold must be >= 0")
    if not math.isfinite(args.new_track_thresh) or not (0.0 < args.new_track_thresh <= 1.0):
        parser.error("--new-track-thresh must be finite and in (0.0, 1.0]")
    if args.imgsz <= 0:
        parser.error("--imgsz must be > 0")
    if args.resize_width < 0:
        parser.error("--resize-width must be >= 0")
    if args.start_frame < 0:
        parser.error("--start-frame must be >= 0")
    if args.end_frame is not None and args.end_frame <= args.start_frame:
        parser.error("--end-frame must be greater than --start-frame")
    if args.abandoned_seconds is not None and (
        not math.isfinite(args.abandoned_seconds) or args.abandoned_seconds <= 0
    ):
        parser.error("--abandoned-seconds must be finite and > 0")
    if args.max_batch_size < 0:
        parser.error("--max-batch-size must be >= 0")
    if args.target_fps is not None and (
        not math.isfinite(args.target_fps) or args.target_fps <= 0
    ):
        parser.error("--target-fps must be finite and > 0")
    if not math.isfinite(args.min_tick_ms) or args.min_tick_ms < 0:
        parser.error("--min-tick-ms must be finite and >= 0")
    if not math.isfinite(args.compute_headroom) or not (0.0 <= args.compute_headroom < 1.0):
        parser.error("--compute-headroom must be finite and in [0.0, 1.0)")
    if args.pending_alert_warn_threshold < 0:
        parser.error("--pending-alert-warn-threshold must be >= 0")

    if args.sources is not None:
        if args.video_path is not None or args.source is not None:
            parser.error("Cannot combine --sources with positional video_path or --source.")
        if args.camera_id is not None:
            parser.error("Use --camera-ids (not --camera-id) together with --sources.")
        if any(not str(src).strip() for src in args.sources):
            parser.error("--sources entries must not be empty.")

        if args.camera_ids is not None:
            if len(args.camera_ids) != len(args.sources):
                parser.error("--camera-ids must have the exact same length as --sources.")
            resolved_ids = _validate_unique_camera_ids(args.camera_ids, parser)
            args.camera_ids = resolved_ids
        elif args.auto_camera_id:
            derived_ids = [derive_camera_id(src) for src in args.sources]
            args.camera_ids = _validate_unique_camera_ids(derived_ids, parser)
        else:
            parser.error("--camera-ids must be provided with --sources and match its length.")
    else:
        if args.camera_ids is not None:
            parser.error("--camera-ids can only be used together with --sources.")
        if args.video_path is not None and args.source is not None:
            parser.error("Cannot specify both positional video_path and --source.")
        effective_source = (
            args.source
            if args.source is not None
            else (args.video_path if args.video_path is not None else "input.mp4")
        )
        if not str(effective_source).strip():
            parser.error("Video source path must not be empty.")
        args.video_path = effective_source
        args.source = effective_source

    return args


def _validate_unique_camera_ids(raw_ids: list[str], parser: argparse.ArgumentParser) -> list[str]:
    """Validate that camera IDs are non-empty and unique before and after sanitization."""
    seen_raw: set[str] = set()
    seen_sanitized: set[str] = set()
    sanitized_ids: list[str] = []

    for raw_id in raw_ids:
        stripped = str(raw_id).strip()
        if not stripped:
            parser.error("--camera-ids entries must not be empty.")
        sanitized = sanitize_camera_id(stripped)
        if stripped in seen_raw or sanitized in seen_sanitized:
            parser.error(
                f"Duplicate camera_id '{raw_id}' (sanitized: '{sanitized}'); "
                "all --camera-ids must be unique."
            )
        seen_raw.add(stripped)
        seen_sanitized.add(sanitized)
        sanitized_ids.append(sanitized)

    return sanitized_ids


def resolve_camera_id(args) -> str:
    """Resolve the sanitized camera_id from parsed single-stream CLI arguments."""
    if args.camera_id is not None:
        return sanitize_camera_id(args.camera_id)
    if args.auto_camera_id:
        return derive_camera_id(args.video_path)
    return "cam1"


def resolve_stream_configs(args) -> list[tuple[str, str]]:
    """Return ordered list of (source, sanitized_camera_id) pairs for single or multi-stream mode."""
    if getattr(args, "sources", None) is not None:
        return list(zip(args.sources, args.camera_ids))
    return [(args.video_path, resolve_camera_id(args))]


def main(argv=None):
    args = parse_args(argv)
    stream_configs = resolve_stream_configs(args)

    frame_stride = args.frame_stride
    imgsz = args.imgsz
    resize_width = args.resize_width
    alerts_dir = args.alerts_dir
    start_frame = args.start_frame
    end_frame = args.end_frame
    headless = args.headless
    max_batch_size = args.max_batch_size
    target_fps = args.target_fps
    min_tick_ms = args.min_tick_ms
    compute_headroom = args.compute_headroom
    pending_alert_warn_threshold = args.pending_alert_warn_threshold
    dynamic_load_balance = args.dynamic_load_balance
    max_frame_stride = args.max_frame_stride
    alert_backlog_threshold = args.alert_backlog_threshold

    # ── Load YOLO model & ByteTrack config once ────────────────────────────
    print("Loading YOLOv8 medium model...")
    model_path = _resolve_project_asset("yolov8m.pt")
    tracker_path = _resolve_project_asset("custom_bytetrack.yaml")
    model = YOLO(model_path)
    tracker_cfg = load_tracker_config(tracker_path)

    # ── Initialize isolated per-camera states ──────────────────────────────
    streams: list[CameraStreamState] = []
    for source, camera_id in stream_configs:
        state = init_camera_stream(
            source=source,
            camera_id=camera_id,
            tracker_cfg=tracker_cfg,
            frame_stride=frame_stride,
            start_frame=start_frame,
            abandoned_seconds=args.abandoned_seconds,
            new_track_thresh=args.new_track_thresh,
        )
        if state is None:
            for opened in streams:
                opened.cap.release()
            print(
                "Usage: python main.py [<path_to_video.mp4> | --source <path>] "
                "[--camera-id cam_left] | --sources <v1> <v2> ... --camera-ids <c1> <c2> ..."
            )
            return
        streams.append(state)

    states_by_cam = {state.camera_id: state for state in streams}

    for state in streams:
        nominal_abandoned_frames = max(1, round(ABANDONED_SECONDS * state.effective_fps))
        print(
            f"Camera ID: {state.camera_id} | Video: {state.source} | "
            f"Source FPS: {state.source_fps:.2f} | Effective FPS: {state.effective_fps:.2f} | "
            f"Total frames: {state.total_frames}"
        )
        print(
            f"  [{state.camera_id}] Abandonment threshold: {state.fsm.abandoned_frame_limit} "
            f"processed frame(s) (~{state.fsm.abandoned_frame_limit / state.effective_fps:.2f}s "
            f"at {state.effective_fps:.2f} effective FPS; nominal {ABANDONED_SECONDS}s = "
            f"{nominal_abandoned_frames} frames)"
        )

    pacing_enabled = (
        (target_fps is not None and target_fps > 0)
        or min_tick_ms > 0
        or compute_headroom > 0
    )
    balancer: Optional[DynamicLoadBalancer] = None
    if dynamic_load_balance:
        balancer = DynamicLoadBalancer(
            base_frame_stride=frame_stride,
            max_frame_stride=max_frame_stride,
            base_max_batch_size=max_batch_size,
            alerts_dir=alerts_dir,
            alert_backlog_threshold=alert_backlog_threshold,
            target_fps=target_fps,
            min_tick_ms=min_tick_ms,
            compute_headroom=compute_headroom,
        )

    dyn_desc = (
        f"on(max_stride={max_frame_stride},backlog={alert_backlog_threshold},"
        f"budget={balancer.step_budget_ms:.1f}ms)"
        if balancer is not None
        else "off"
    )
    print(
        f"Optimization: streams={len(streams)} | frame_stride={frame_stride} | imgsz={imgsz} | "
        f"resize_width={resize_width if resize_width > 0 else 'off'} | "
        f"new_track_thresh={args.new_track_thresh:.2f} | "
        f"max_batch_size={max_batch_size if max_batch_size > 0 else 'unlimited'} | "
        f"target_fps={target_fps if target_fps is not None else 'off'} | "
        f"min_tick_ms={min_tick_ms:.1f} | "
        f"compute_headroom={compute_headroom:.2f} | "
        f"pending_warn={pending_alert_warn_threshold if pending_alert_warn_threshold > 0 else 'off'} | "
        f"dynamic_lb={dyn_desc} | "
        f"headless={headless}"
    )

    max_pending_observed = 0
    queue_pressure_warnings = 0
    if pending_alert_warn_threshold > 0:
        pending_count, warned = check_alert_queue_pressure(
            alerts_dir, pending_alert_warn_threshold
        )
        max_pending_observed = max(max_pending_observed, pending_count)
        if warned:
            queue_pressure_warnings += 1
    if balancer is not None:
        balancer.sample_queue(active_stream_count=len(streams))

    if not headless:
        for state in streams:
            cv2.namedWindow(state.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(state.window_name, 1024, 768)
            cv2.createTrackbar(
                "Timeline",
                state.window_name,
                start_frame,
                max(state.total_frames - 1, 1),
                nothing,
            )
        print("Controls: SPACEBAR to Pause/Play, Q to Quit. Drag any timeline trackbar to scrub.")

    paused = False
    rr_cursor = 0
    batch_sizes: list[int] = []
    step_latencies_ms: list[float] = []
    total_skipped_due_to_cap = 0
    capped_ticks = 0
    total_work_sec = 0.0
    pacing_sleep_sec = 0.0
    paced_ticks = 0
    overrun_ticks = 0
    wall_start = time.perf_counter()

    try:
        while any(state.active for state in streams):
            if not headless:
                window_closed = False
                for state in streams:
                    try:
                        if cv2.getWindowProperty(state.window_name, cv2.WND_PROP_VISIBLE) < 1:
                            window_closed = True
                            break
                        curr_trackbar_pos = cv2.getTrackbarPos("Timeline", state.window_name)
                    except (cv2.error, OSError):
                        window_closed = True
                        break

                    current_video_frame = int(state.cap.get(cv2.CAP_PROP_POS_FRAMES))
                    if not paused:
                        if (
                            state.active
                            and curr_trackbar_pos != state.last_trackbar_pos
                            and abs(current_video_frame - curr_trackbar_pos) > 1
                        ):
                            state.cap.set(cv2.CAP_PROP_POS_FRAMES, curr_trackbar_pos)
                            state.last_trackbar_pos = curr_trackbar_pos
                            state.sample_index = 0
                    elif state.active:
                        state.last_trackbar_pos = current_video_frame
                        cv2.setTrackbarPos("Timeline", state.window_name, current_video_frame)

                if window_closed:
                    break

            tick_start = time.perf_counter()
            work_sec = 0.0
            active_batch: list[tuple[str, np.ndarray]] = []

            if not paused:
                current_stride = balancer.active_stride if balancer is not None else frame_stride
                current_max_batch_size = (
                    balancer.active_max_batch_size if balancer is not None else max_batch_size
                )
                active_batch, batch_context, rr_cursor, tick_skipped_cap = collect_tick_batch(
                    streams=streams,
                    rr_cursor=rr_cursor,
                    max_batch_size=current_max_batch_size,
                    frame_stride=current_stride,
                    resize_width=resize_width,
                    end_frame=end_frame,
                )
                if tick_skipped_cap > 0:
                    total_skipped_due_to_cap += tick_skipped_cap
                    capped_ticks += 1

                if active_batch:
                    alert_published_this_tick = False
                    batch_sizes.append(len(active_batch))
                    raw_results = model.predict(
                        [infer_frame for _, infer_frame in active_batch],
                        classes=ALL_CLASSES,
                        imgsz=imgsz,
                        conf=0.15,
                        iou=0.50,
                        verbose=False,
                    )
                    if raw_results is None:
                        raise RuntimeError(
                            f"YOLO predict returned None for batch of size {len(active_batch)}"
                        )
                    results = list(raw_results)
                    if len(results) != len(active_batch):
                        raise RuntimeError(
                            f"YOLO predict batch length mismatch: expected {len(active_batch)} "
                            f"result(s), got {len(results)}"
                        )

                    for (cam_id, _), result in zip(active_batch, results, strict=True):
                        state = states_by_cam[cam_id]
                        orig_frame, infer_frame, scale_x, scale_y = batch_context[cam_id]

                        tracked_boxes = run_tracker_on_result(state.tracker, result, infer_frame)
                        detected_people, detected_bags = split_tracked_detections(
                            tracked_boxes,
                            scale_x=scale_x,
                            scale_y=scale_y,
                        )

                        raw_scaled_boxes = rescale_detections(
                            getattr(result, "boxes", None),
                            scale_x=scale_x,
                            scale_y=scale_y,
                        )
                        recovered_bags = state.candidate_promoter.update(
                            frame=orig_frame,
                            raw_boxes=raw_scaled_boxes,
                            detected_bags=detected_bags,
                            detected_people=detected_people,
                            bag_memory=state.fsm.bag_memory,
                            distance_threshold=state.fsm.distance_threshold,
                            next_track_id_fn=state.tracker.track_class.next_id,
                            bag_classes=BAG_CLASSES,
                        )
                        if recovered_bags:
                            detected_bags = detected_bags + recovered_bags

                        tracked_bags = state.fsm.update(
                            detected_bags,
                            detected_people,
                            frame=orig_frame,
                        )

                        for bag_id, data in tracked_bags.items():
                            if data["state"] == "ABANDONED" and bag_id not in state.alerted_ids:
                                published = trigger_alert(
                                    orig_frame,
                                    bag_id,
                                    data,
                                    detected_people,
                                    alerts_dir=alerts_dir,
                                    camera_id=state.camera_id,
                                    video_timestamp_sec=(
                                        max(0.0, state.cap.get(cv2.CAP_PROP_POS_FRAMES) - 1) / state.source_fps
                                        if not state.is_live_camera else None
                                    ),
                                )
                                if not published:
                                    continue
                                state.alerted_ids.add(bag_id)
                                alert_published_this_tick = True
                                if pending_alert_warn_threshold > 0:
                                    pending_count, warned = check_alert_queue_pressure(
                                        alerts_dir, pending_alert_warn_threshold
                                    )
                                    max_pending_observed = max(max_pending_observed, pending_count)
                                    if warned:
                                        queue_pressure_warnings += 1

                        if not headless:
                            annotated_frame = draw_overlays(
                                orig_frame,
                                tracked_bags,
                                detected_people,
                                detected_bags,
                                state.effective_fps,
                            )

                            actual_pos = int(state.cap.get(cv2.CAP_PROP_POS_FRAMES))
                            state.last_trackbar_pos = actual_pos
                            cv2.setTrackbarPos("Timeline", state.window_name, actual_pos)

                            draw_hud(
                                annotated_frame,
                                camera_id=state.camera_id,
                                actual_pos=actual_pos,
                                total_frames=state.total_frames,
                                source_fps=state.source_fps,
                                frame_stride=current_stride,
                                imgsz=imgsz,
                                effective_fps=state.effective_fps,
                                resize_width=resize_width,
                            )
                            cv2.imshow(state.window_name, annotated_frame)

                    step_work_sec = time.perf_counter() - tick_start
                    step_latencies_ms.append(step_work_sec * 1000.0)
                    if balancer is not None:
                        balancer.record_step(
                            step_work_sec * 1000.0,
                            streams,
                            alert_published=alert_published_this_tick,
                        )

                work_sec = time.perf_counter() - tick_start
                total_work_sec += work_sec

            if not headless:
                key = cv2.waitKey(25) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    paused = not paused
                    print("[PAUSED]" if paused else "[RESUMED]")

            if (
                pacing_enabled
                and not paused
                and active_batch
                and any(state.active for state in streams)
            ):
                elapsed_tick_sec = time.perf_counter() - tick_start
                sleep_sec, fixed_budget_sec = compute_tick_sleep_seconds(
                    work_sec=work_sec,
                    elapsed_sec=elapsed_tick_sec,
                    target_fps=target_fps,
                    min_tick_ms=min_tick_ms,
                    compute_headroom=compute_headroom,
                )
                if fixed_budget_sec > 0 and work_sec > fixed_budget_sec:
                    overrun_ticks += 1
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
                    pacing_sleep_sec += sleep_sec
                    paced_ticks += 1
    finally:
        for state in streams:
            state.cap.release()
        if not headless:
            cv2.destroyAllWindows()

    elapsed_sec = time.perf_counter() - wall_start
    total_read = sum(state.frames_read for state in streams)
    total_inferred = sum(state.frames_inferred for state in streams)
    total_alerts = sum(len(state.alerted_ids) for state in streams)
    num_batches = len(batch_sizes)
    avg_batch_size = (sum(batch_sizes) / num_batches) if num_batches > 0 else 0.0
    agg_read_fps = total_read / elapsed_sec if elapsed_sec > 0 else 0.0
    agg_infer_fps = total_inferred / elapsed_sec if elapsed_sec > 0 else 0.0
    cap_label = _format_batch_cap(max_batch_size)
    p95_step_ms = compute_percentile(step_latencies_ms, 95.0)
    avg_step_ms = (
        sum(step_latencies_ms) / len(step_latencies_ms) if step_latencies_ms else 0.0
    )

    print("\n" + "=" * 60)
    print("ARGUS Phase 1 Processing Summary")
    print(f"  Wall-clock time         : {elapsed_sec:.2f}s")
    print(f"  Total frames read       : {total_read}")
    print(f"  Total frames inferred   : {total_inferred} (across {num_batches} batch(es))")
    print(f"  Average batch size      : {avg_batch_size:.2f}")
    print(
        f"  Batch cap / skips       : cap={cap_label} | "
        f"skipped_due_to_cap={total_skipped_due_to_cap} turn(s) across {capped_ticks} capped tick(s)"
    )
    if pacing_enabled:
        fixed_budget_ms = max(
            min_tick_ms if min_tick_ms > 0 else 0.0,
            (1000.0 / target_fps) if (target_fps is not None and target_fps > 0) else 0.0,
        )
        total_accounted_sec = total_work_sec + pacing_sleep_sec
        headroom_pct = (
            (pacing_sleep_sec / total_accounted_sec) * 100.0 if total_accounted_sec > 0 else 0.0
        )
        budget_desc = f"budget>={fixed_budget_ms:.2f}ms" if fixed_budget_ms > 0 else "dynamic"
        if compute_headroom > 0:
            budget_desc += f" + {compute_headroom * 100:.0f}% headroom"
        print(
            f"  Pacing / headroom       : {budget_desc} | "
            f"slept={pacing_sleep_sec:.3f}s ({headroom_pct:.1f}% idle) | "
            f"paced_ticks={paced_ticks} | overruns={overrun_ticks}"
        )
    else:
        print("  Pacing / headroom       : off (unthrottled)")
    if pending_alert_warn_threshold > 0:
        print(
            f"  Alert queue pressure    : threshold={pending_alert_warn_threshold} | "
            f"max_pending={max_pending_observed} | warnings={queue_pressure_warnings}"
        )
    print(f"  Step latency (ms)       : p95={p95_step_ms:.2f} | avg={avg_step_ms:.2f}")
    if balancer is not None:
        ema_label = f"{balancer.ema_step_ms:.2f}ms" if balancer.ema_step_ms is not None else "n/a"
        print(
            f"  Dynamic load balance    : on (budget={balancer.step_budget_ms:.2f}ms, ema_final={ema_label}) | "
            f"stride(min/max/final)={balancer.min_stride}/{balancer.max_stride}/{balancer.active_stride} | "
            f"final_cap={_format_batch_cap(balancer.active_max_batch_size)} | "
            f"adaptations={balancer.adaptation_events} "
            f"(stride={balancer.stride_adaptations}, batch={balancer.batch_adaptations}) | "
            f"max_pending={balancer.max_pending_observed}"
        )
    else:
        print(
            f"  Dynamic load balance    : off | "
            f"stride(min/max/final)={frame_stride}/{frame_stride}/{frame_stride} | "
            f"adaptations=0"
        )
    print(
        f"  Effective aggregate FPS : {agg_read_fps:.2f} read FPS | "
        f"{agg_infer_fps:.2f} inference FPS"
    )
    print(f"  Total alerts triggered  : {total_alerts}")
    for state in streams:
        print(
            f"  - [{state.camera_id}] read={state.frames_read}, "
            f"inferred={state.frames_inferred}, "
            f"skipped_cap={state.frames_skipped_cap}, "
            f"source_fps={state.source_fps:.2f}, "
            f"effective_fps={state.effective_fps:.2f}, "
            f"alerts={len(state.alerted_ids)}"
        )
    print("=" * 60)


if __name__ == "__main__":
    main()

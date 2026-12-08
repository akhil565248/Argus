"""
ARGUS / Auto-Find: Reproducible Real-Footage Scientific Evaluation Suite
========================================================================
Discovers real surveillance videos on disk and runs end-to-end evaluation inside
`project/eval_results/real_runs/` while keeping `project/alerts/` and
`project/chroma_db/` completely untouched.

Generates capstone- and IEEE-ready CSV, JSON, and Markdown tables:
  - `real_video_manifest.json`              (discovered real clips + 9 sequence windows)
  - `exp1_real_detection.csv`               (real YOLOv8m + ByteTrack + FSM detection & failure breakdown)
  - `exp2_real_retrieval_correlation.csv`   (live Ollama Moondream + ChromaDB retrieval + multi-cam correlation)
  - `exp3_real_ablation.csv`                (R=5 real 3-stream heterogeneous Baseline vs Stage 1 vs Stage 2 stats)
  - `exp3c_stage2_detection_preservation.csv` (Stage 2 max_frame_stride=4 & 6 positive alert preservation on video1.mp4)
  - `exp0_controlled_verification.csv`      (strictly isolated synthetic FSM/tracker/balancer/correlator probes)
  - `raw_runs.csv`                          (all raw per-run rows across experiments)
  - `statistical_summary.json`              (complete structured telemetry)
  - `report_ready_results.md`               (IEEE / capstone Markdown tables & honest notes)

Usage:
    python project/run_ieee_evaluation.py
    python project/run_ieee_evaluation.py --replications 5 --exp3-start-frame 1080 --exp3-end-frame 1141
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
import glob
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import statistics
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Optional
from unittest import mock

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    scipy_stats = None

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import chromadb  # noqa: E402
import ollama  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

import main as phase1_main  # noqa: E402
import multi_cam_correlator as mcc  # noqa: E402
import phase2_vlm  # noqa: E402
import phase3_indexer  # noqa: E402


EVAL_DIR = os.path.join(PROJECT_ROOT, "eval_results")
RUNS_DIR = os.path.join(EVAL_DIR, "real_runs")
EXP0_DIR = os.path.join(RUNS_DIR, "exp0_controlled")
EXP1_DIR = os.path.join(RUNS_DIR, "exp1_real")
EXP2_DIR = os.path.join(RUNS_DIR, "exp2_real")
EXP3_DIR = os.path.join(RUNS_DIR, "exp3_real")
EXP3C_DIR = os.path.join(RUNS_DIR, "exp3c_preservation")

RAW_RUNS_COLUMNS = [
    "experiment",
    "condition",
    "replication",
    "case_id",
    "source_type",
    "expected_abandonment",
    "status_outcome",
    "root_cause",
    "tp",
    "fp",
    "fn",
    "tn",
    "detection_delay_sec",
    "recall_at_1",
    "recall_at_3",
    "hit_at_1",
    "hit_at_3",
    "mrr",
    "pair_precision",
    "pair_recall",
    "pair_f1",
    "wall_sec",
    "total_read",
    "total_inferred",
    "num_batches",
    "avg_batch_size",
    "skipped_cap",
    "read_fps",
    "infer_fps",
    "mean_step_ms",
    "sd_step_ms",
    "p95_step_ms",
    "min_stride",
    "max_stride",
    "final_stride",
    "stride_adaptations",
    "batch_adaptations",
    "total_adaptations",
    "headroom_idle_pct",
    "alerts_triggered",
    "alert_signature",
    "isolated_ids_verified",
    "alerts_dir",
    "chroma_dir",
]


# ─────────────────────────────────────────────────────────────────────────────
#  Environment & Non-Destructive Snapshot Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _file_sha256(path: str, prefix_len: int = 16) -> str:
    """Compute SHA-256 hex digest (or prefix) for a file on disk."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    full = digest.hexdigest()
    return full[:prefix_len] if prefix_len > 0 else full


def _get_cpu_model() -> str:
    """Return human-readable CPU model string across OSes."""
    if os.name == "nt":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            if str(value).strip():
                return str(value).strip()
        except OSError:
            pass
    proc = platform.processor().strip()
    return proc or platform.machine() or "Unknown CPU"


def _get_total_ram_gb() -> Optional[float]:
    """Return installed physical system memory in GiB."""
    if os.name == "nt":
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = _MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            return round(mem.ullTotalPhys / (1024 ** 3), 2)
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024 ** 3), 2)
    except (AttributeError, ValueError, OSError):
        return None


def _get_physical_cores() -> Optional[int]:
    """Best-effort physical CPU core count on Windows, returning None if unavailable."""
    if os.name == "nt":
        try:
            import subprocess

            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum",
                ],
                text=True,
                timeout=8,
            ).strip()
            if out.isdigit():
                return int(out)
        except Exception:
            pass
    return None


def collect_environment_metadata() -> dict[str, Any]:
    """Collect hardware, software, detector, tracker, VLM, and embedding metadata."""
    import sentence_transformers
    import ultralytics

    weights_path = os.path.abspath(phase1_main._resolve_project_asset("yolov8m.pt"))
    tracker_path = os.path.abspath(phase1_main._resolve_project_asset("custom_bytetrack.yaml"))
    tracker_cfg = phase1_main.load_tracker_config(tracker_path)
    cuda_available = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "None (CPU-only execution)"

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu_model": _get_cpu_model(),
        "physical_cores": _get_physical_cores(),
        "logical_cores": os.cpu_count(),
        "ram_gb": _get_total_ram_gb(),
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "os": platform.platform(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "opencv_version": cv2.__version__,
        "chromadb_version": chromadb.__version__,
        "sentence_transformers_version": sentence_transformers.__version__,
        "scipy_version": __import__("scipy").__version__ if scipy_stats else "not_installed",
        "yolo_weights_path": weights_path,
        "yolo_weights_size_mb": round(os.path.getsize(weights_path) / (1024 ** 2), 2)
        if os.path.isfile(weights_path)
        else None,
        "yolo_weights_sha256": _file_sha256(weights_path, prefix_len=64)
        if os.path.isfile(weights_path)
        else None,
        "tracker_config_path": tracker_path,
        "new_track_thresh": float(getattr(tracker_cfg, "new_track_thresh", phase1_main.DEFAULT_NEW_TRACK_THRESH)),
        "track_high_thresh": float(getattr(tracker_cfg, "track_high_thresh", phase1_main.DEFAULT_TRACK_HIGH_THRESH)),
        "track_low_thresh": float(getattr(tracker_cfg, "track_low_thresh", phase1_main.DEFAULT_TRACK_LOW_THRESH)),
        "track_buffer_base": int(getattr(tracker_cfg, "track_buffer", phase1_main.DEFAULT_TRACK_BUFFER)),
        "vlm_model": phase2_vlm.MODEL_NAME,
        "embedding_model": phase3_indexer.EMBEDDING_MODEL_NAME,
    }


def _snapshot_tree(root_dir: str) -> dict[str, tuple[int, int]]:
    """Capture relative paths -> (size, mtime_ns) so protected dirs stay verified untouched."""
    if not os.path.exists(root_dir):
        return {"__exists__": (0, 0)}
    snap: dict[str, tuple[int, int]] = {"__exists__": (1, 0)}
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames.sort()
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root_dir)
            st = os.stat(full)
            snap[rel] = (st.st_size, st.st_mtime_ns)
    return snap


# ─────────────────────────────────────────────────────────────────────────────
#  Recursive Video Discovery & Real-Footage Manifest
# ─────────────────────────────────────────────────────────────────────────────

def _probe_video(path: str) -> Optional[dict[str, Any]]:
    """Open a video file via OpenCV and verify frame count, FPS, resolution, and hash."""
    if not os.path.isfile(path):
        return None
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if total_frames <= 0 or width <= 0 or height <= 0:
        return None
    safe_fps = fps if fps > 0 else 30.0
    return {
        "path": os.path.abspath(path),
        "filename": os.path.basename(path),
        "size_bytes": os.path.getsize(path),
        "sha256_prefix": _file_sha256(path, prefix_len=16),
        "total_frames": total_frames,
        "fps": round(safe_fps, 4),
        "duration_sec": round(total_frames / safe_fps, 3),
        "resolution": f"{width}x{height}",
        "width": width,
        "height": height,
    }


def discover_real_videos_recursive() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """
    Recursively search workspace and user Downloads/Videos folders for real video files
    (.mp4, .avi, .mov, .mkv) and JPEG/PNG surveillance image-sequence folders (PETS 2006 style).
    """
    search_roots = [
        REPO_ROOT,
        os.path.expanduser("~/Downloads"),
        os.path.expanduser("~/Videos"),
    ]
    skip_dirs = {
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        "eval_results",
        "real_runs",
        "runs",
        "alerts",
        "chroma_db",
        ".gemini",
    }
    video_exts = {".mp4", ".avi", ".mov", ".mkv"}
    image_exts = {".jpg", ".jpeg", ".png"}

    all_videos: list[dict[str, Any]] = []
    seen_realpaths: set[str] = set()
    image_seq_dirs: list[dict[str, Any]] = []

    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d.lower() not in skip_dirs and not d.startswith("."))

            # Check for PETS 2006 / CAVIAR style JPEG image sequence directories.
            img_files = sorted(f for f in filenames if os.path.splitext(f)[1].lower() in image_exts)
            if len(img_files) >= 30 and any(
                tok in dirpath.lower() for tok in ("pets", "caviar", "frame", "seq", "cam", "view")
            ):
                image_seq_dirs.append(
                    {
                        "dir": os.path.abspath(dirpath),
                        "num_images": len(img_files),
                        "sample_file": img_files[0],
                    }
                )

            for fn in sorted(filenames):
                if os.path.splitext(fn)[1].lower() not in video_exts:
                    continue
                full = os.path.abspath(os.path.join(dirpath, fn))
                real = os.path.realpath(full)
                if real in seen_realpaths:
                    continue
                seen_realpaths.add(real)
                info = _probe_video(full)
                if info is None:
                    continue
                scope = "repo" if real.startswith(os.path.realpath(REPO_ROOT)) else "local_disk"
                # Surveillance clips are standard CCTV resolution; high-res personal phone/drone shots are flagged false.
                is_surv = (info["width"] <= 1280 and info["height"] <= 960)
                info["scope"] = scope
                info["is_surveillance_benchmark"] = is_surv
                all_videos.append(info)

    # Sort repo surveillance clips first, then top-level Downloads before deep copies.
    all_videos.sort(key=lambda v: (0 if v["scope"] == "repo" else 1, v["path"].count(os.sep), v["filename"].lower()))

    unique_surv: dict[str, dict[str, Any]] = {}
    seen_hashes: set[str] = set()
    # Register primary canonical filenames cleanly by shortest/repo path, keeping .avi cross-view aliases too.
    for v in all_videos:
        if not v["is_surveillance_benchmark"]:
            continue
        fn = v["filename"]
        if fn not in unique_surv and v["sha256_prefix"] not in seen_hashes:
            unique_surv[fn] = v
            seen_hashes.add(v["sha256_prefix"])
    # Ensure distinct container/path entries needed as cross-cam aliases remain accessible by basename if unique path.
    for v in all_videos:
        if not v["is_surveillance_benchmark"]:
            continue
        fn = v["filename"]
        if fn not in unique_surv:
            unique_surv[fn] = v

    return all_videos, unique_surv, image_seq_dirs


def _find_clip_by_basename(all_videos: list[dict[str, Any]], target_name: str) -> Optional[dict[str, Any]]:
    """Return best matching surveillance video entry for target filename."""
    matches = [v for v in all_videos if v["filename"].lower() == target_name.lower()]
    if not matches:
        return None
    matches.sort(key=lambda v: (0 if v["scope"] == "repo" else 1, v["path"].count(os.sep)))
    return matches[0]


def build_real_video_manifest(
    all_videos: list[dict[str, Any]],
    unique_surv: dict[str, dict[str, Any]],
    image_seq_dirs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the strictly real-footage manifest (9 benchmark sequences across real videos)."""
    sequences: list[dict[str, Any]] = []

    def _add_seq(
        seq_id: str,
        clip_info: dict[str, Any],
        start_frame: int,
        end_frame: int,
        frame_stride: int,
        imgsz: int,
        expected_ab: bool,
        gt_window: Optional[list[float]],
        expected_obj: str,
        category: str,
        notes: str,
    ) -> None:
        fps = float(clip_info["fps"])
        end_clamped = min(int(clip_info["total_frames"]), end_frame)
        t0 = round(start_frame / fps, 3)
        t1 = round(end_clamped / fps, 3)
        sequences.append(
            {
                "sequence_id": seq_id,
                "source_type": "real_video",
                "clip_path": clip_info["path"],
                "clip_filename": clip_info["filename"],
                "clip_sha256_prefix": clip_info["sha256_prefix"],
                "clip_resolution": clip_info["resolution"],
                "clip_fps": fps,
                "start_frame": start_frame,
                "end_frame": end_clamped,
                "frame_stride": frame_stride,
                "imgsz": imgsz,
                "abandoned_seconds": 5.0,
                "segment_window_sec": [t0, t1],
                "segment_duration_sec": round(t1 - t0, 3),
                "expected_abandonment": expected_ab,
                "ground_truth_event_window_sec": gt_window,
                "expected_object": expected_obj,
                "scenario_category": category,
                "notes": notes,
            }
        )

    s2 = _find_clip_by_basename(all_videos, "sample2.mp4")
    v1 = _find_clip_by_basename(all_videos, "video1.mp4")
    tb = _find_clip_by_basename(all_videos, "test_backpack.mp4")
    ta = _find_clip_by_basename(all_videos, "test_abandoned_bag.mp4")

    if s2:
        _add_seq(
            "real_neg_sample2_passersby", s2, 0, 750, 5, 640, False, None,
            "corridor pedestrians with no dropped bag", "negative_passersby_only",
            "0.0s-25.0s clean corridor pedestrian traffic in project/sample2.mp4.",
        )
        _add_seq(
            "real_neg_sample2_attended", s2, 1050, 1824, 5, 640, False, None,
            "black backpack with white/pink trim (attended & retrieved)", "negative_attended_short_dwell",
            "35.0s-60.86s owner places backpack briefly by feet (~42-51s), picks it back up at 53.4s, and walks off.",
        )

    if v1:
        _add_seq(
            "real_neg_video1_passersby", v1, 0, 750, 5, 640, False, None,
            "corridor pedestrians prior to backpack placement", "negative_passersby_only",
            "0.0s-25.0s clean corridor pedestrian traffic in video1.mp4.",
        )
        _add_seq(
            "real_pos_video1_abandonment", v1, 1140, 2040, 5, 640, True, [46.5, 68.07],
            "black backpack with white/pink trim", "positive_abandonment_with_passerby",
            "38.0s-68.1s owner places backpack (~42s) and exits (~46.5s); item remains unattended while passersby traverse.",
        )

    if tb:
        _add_seq(
            "real_neg_test_backpack_carry", tb, 900, 1500, 5, 640, False, None,
            "dark briefcase/handbag carried in transit by pedestrian", "negative_carried_in_transit",
            "30.0s-50.0s pedestrian walks along sidewalk carrying dark bag without leaving it.",
        )
        _add_seq(
            "real_pos_test_backpack_abandonment", tb, 1620, 2340, 5, 640, True, [62.0, 78.08],
            "small dark handbag/briefcase on patterned outdoor sidewalk", "positive_hard_small_outdoor",
            "54.0s-78.1s man deposits dark bag (~58s) and walks away (~62s); pink-umbrella passerby walks past (~76s).",
        )

    if ta:
        _add_seq(
            "real_pos_test_abandoned_bag_phase1", ta, 150, 750, 3, 640, True, [16.0, 50.0],
            "small red cylindrical bag on 320x240 courtyard tiles", "positive_hard_lowres_320x240",
            "10.0s-50.0s small red bag left unattended on courtyard pavement while pedestrian groups pass.",
        )
        _add_seq(
            "real_neg_test_abandoned_bag_retrieved", ta, 1140, 1590, 3, 640, False, None,
            "courtyard pedestrian traffic after bag retrieval", "negative_passersby_only",
            "76.0s-106.0s courtyard scene after red bag was picked up at 72s.",
        )
        _add_seq(
            "real_pos_test_abandoned_bag_phase2", ta, 1800, 2280, 3, 640, True, [126.0, 152.0],
            "small red cylindrical bag near lower courtyard edge", "positive_hard_lowres_320x240",
            "120.0s-152.0s person places red bag near lower edge (~126s) and departs.",
        )

    total_sec = sum(s["segment_duration_sec"] for s in sequences)
    multicam_note = (
        "Evaluated on paired PETS 2006 multi-angle camera sequences on disk."
        if image_seq_dirs
        else (
            "No dual-angle PETS 2006 camera-pair dataset exists on disk; cross-camera correlation "
            "is evaluated on real crops extracted across distinct real clips/streams on disk "
            "(video1.mp4 vs video1.avi/sample2.mp4 for indoor hallway, test_backpack.mp4 vs "
            "test_backpack.avi for sidewalk, and test_abandoned_bag.mp4 temporal/view pairs)."
        )
    )

    return {
        "schema_version": "2.0-real-only",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pets2006_image_sequences_found": len(image_seq_dirs),
        "image_sequence_dirs": image_seq_dirs,
        "all_discovered_videos": all_videos,
        "unique_surveillance_clips": unique_surv,
        "multicam_dataset_note": multicam_note,
        "summary": {
            "total_sequences": len(sequences),
            "positive_sequences": sum(1 for s in sequences if s["expected_abandonment"]),
            "negative_sequences": sum(1 for s in sequences if not s["expected_abandonment"]),
            "total_video_minutes": round(total_sec / 60.0, 3),
        },
        "sequences": sequences,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Phase 1 Execution & Telemetry Helpers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Phase1RunStats:
    condition: str
    replication: int
    case_id: str
    source_type: str
    wall_sec: float
    total_read: int
    total_inferred: int
    num_batches: int
    avg_batch_size: float
    skipped_cap: int
    read_fps: float
    infer_fps: float
    mean_step_ms: float
    sd_step_ms: float
    p95_step_ms: float
    min_stride: int
    max_stride: int
    final_stride: int
    stride_adaptations: int
    batch_adaptations: int
    total_adaptations: int
    headroom_idle_pct: float
    alerts_triggered: int
    alerts: list[dict[str, Any]]
    alert_signature: str
    isolated_ids_verified: bool
    alerts_dir: str


def _parse_phase1_stdout(output: str, fallback_wall: float) -> dict[str, Any]:
    """Parse ARGUS Phase 1 processing summary stdout lines."""
    def _m(pattern: str, default: str = "0") -> str:
        match = re.search(pattern, output)
        return match.group(1) if match else default

    wall_sec = float(_m(r"Wall-clock time\s*:\s*([0-9.]+)s", f"{fallback_wall:.3f}"))
    total_read = int(_m(r"Total frames read\s*:\s*(\d+)"))
    m_inf = re.search(r"Total frames inferred\s*:\s*(\d+)\s*\(across\s*(\d+)\s*batch", output)
    total_inferred = int(m_inf.group(1)) if m_inf else 0
    num_batches = int(m_inf.group(2)) if m_inf else 0
    avg_batch_size = float(_m(r"Average batch size\s*:\s*([0-9.]+)"))
    skipped_cap = int(_m(r"skipped_due_to_cap=(\d+)\s+turn"))
    p95_step_ms = float(_m(r"Step latency \(ms\)\s*:\s*p95=([0-9.]+)"))
    avg_step_ms = float(_m(r"Step latency \(ms\)\s*:\s*p95=[0-9.]+\s*\|\s*avg=([0-9.]+)"))
    m_stride = re.search(r"stride\(min/max/final\)=([0-9]+)/([0-9]+)/([0-9]+)", output)
    min_stride = int(m_stride.group(1)) if m_stride else 1
    max_stride = int(m_stride.group(2)) if m_stride else 1
    final_stride = int(m_stride.group(3)) if m_stride else 1
    m_adapt = re.search(r"adaptations=(\d+)\s*\(stride=(\d+),\s*batch=(\d+)\)", output)
    if m_adapt:
        total_adapt = int(m_adapt.group(1))
        stride_adapt = int(m_adapt.group(2))
        batch_adapt = int(m_adapt.group(3))
    else:
        total_adapt = int(_m(r"adaptations=(\d+)"))
        stride_adapt = total_adapt
        batch_adapt = 0
    m_fps = re.search(
        r"Effective aggregate FPS\s*:\s*([0-9.]+)\s*read FPS\s*\|\s*([0-9.]+)\s*inference FPS",
        output,
    )
    read_fps = float(m_fps.group(1)) if m_fps else (total_read / wall_sec if wall_sec > 0 else 0.0)
    infer_fps = float(m_fps.group(2)) if m_fps else (total_inferred / wall_sec if wall_sec > 0 else 0.0)
    headroom_idle_pct = float(_m(r"slept=[0-9.]+s\s*\(([0-9.]+)%\s*idle\)", "0.0"))
    alerts_triggered = int(_m(r"Total alerts triggered\s*:\s*(\d+)"))
    return {
        "wall_sec": wall_sec,
        "total_read": total_read,
        "total_inferred": total_inferred,
        "num_batches": num_batches,
        "avg_batch_size": avg_batch_size,
        "skipped_cap": skipped_cap,
        "p95_step_ms": p95_step_ms,
        "avg_step_ms": avg_step_ms,
        "min_stride": min_stride,
        "max_stride": max_stride,
        "final_stride": final_stride,
        "stride_adaptations": stride_adapt,
        "batch_adaptations": batch_adapt,
        "total_adaptations": total_adapt,
        "read_fps": read_fps,
        "infer_fps": infer_fps,
        "headroom_idle_pct": headroom_idle_pct,
        "alerts_triggered": alerts_triggered,
    }


def _load_emitted_alerts(alerts_dir: str, exclude_prefixes: tuple[str, ...] = ("alert_seed_",)) -> list[dict[str, Any]]:
    """Read metadata JSON alerts emitted during a run (excluding pre-seeded fixtures)."""
    alerts: list[dict[str, Any]] = []
    pattern = os.path.join(glob.escape(alerts_dir), "alert_*_metadata_*.json")
    for path in sorted(glob.glob(pattern)):
        name = os.path.basename(path)
        if any(name.startswith(pref) for pref in exclude_prefixes):
            continue
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        data["_json_path"] = path
        alerts.append(data)
    return alerts


def _verify_alert_namespace_isolation(alerts: list[dict[str, Any]]) -> bool:
    """Confirm every emitted alert has valid camera_id namespacing and distinct crop files."""
    if not alerts:
        return True
    seen_event_ids: set[str] = set()
    seen_crops: set[str] = set()
    for a in alerts:
        cam_id = str(a.get("camera_id", ""))
        event_id = str(a.get("event_id", ""))
        crop_path = str(a.get("item_crop_path", ""))
        if not cam_id or not event_id.startswith(f"{cam_id}_"):
            return False
        if event_id in seen_event_ids:
            return False
        seen_event_ids.add(event_id)
        if not crop_path or not os.path.isfile(crop_path) or crop_path in seen_crops:
            return False
        seen_crops.add(crop_path)
    return True


def _run_phase1_with_telemetry(
    argv: list[str],
    alerts_dir: str,
    condition: str,
    replication: int,
    case_id: str,
    source_type: str,
    yolo_patch: Any = None,
    clean_alerts_dir: bool = True,
) -> Phase1RunStats:
    """Execute phase1_main.main() in an isolated alerts_dir while spying on step latencies."""
    if clean_alerts_dir and os.path.exists(alerts_dir):
        shutil.rmtree(alerts_dir, ignore_errors=True)
    os.makedirs(alerts_dir, exist_ok=True)

    captured_latencies: list[float] = []
    orig_percentile = phase1_main.compute_percentile

    def _spy_percentile(values: list[float], percentile: float) -> float:
        captured_latencies.clear()
        captured_latencies.extend(float(v) for v in values)
        return orig_percentile(values, percentile)

    stdout_buf = io.StringIO()
    with mock.patch.object(phase1_main, "compute_percentile", side_effect=_spy_percentile):
        if yolo_patch is not None:
            with mock.patch.object(phase1_main, "YOLO", yolo_patch):
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(stdout_buf):
                    phase1_main.main(argv)
                wall_fallback = time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(stdout_buf):
                phase1_main.main(argv)
            wall_fallback = time.perf_counter() - t0

    parsed = _parse_phase1_stdout(stdout_buf.getvalue(), wall_fallback)
    alerts = _load_emitted_alerts(alerts_dir)
    mean_step = (
        statistics.fmean(captured_latencies)
        if captured_latencies
        else parsed["avg_step_ms"]
    )
    sd_step = (
        statistics.stdev(captured_latencies)
        if len(captured_latencies) >= 2
        else 0.0
    )

    sig_parts = []
    for a in sorted(
        alerts,
        key=lambda x: (
            str(x.get("camera_id", "")),
            round(float(x.get("video_timestamp_sec", -1.0)), 2),
            int(x.get("bag_id", -1)),
        ),
    ):
        vt = a.get("video_timestamp_sec")
        vt_str = f"{float(vt):.2f}s" if vt is not None else "na"
        sig_parts.append(
            f"{a.get('camera_id')}:bag{a.get('bag_id')}:own{a.get('owner_id')}@{vt_str}"
        )
    alert_sig = "|".join(sig_parts) if sig_parts else "NONE"

    return Phase1RunStats(
        condition=condition,
        replication=replication,
        case_id=case_id,
        source_type=source_type,
        wall_sec=round(parsed["wall_sec"], 4),
        total_read=parsed["total_read"],
        total_inferred=parsed["total_inferred"],
        num_batches=parsed["num_batches"],
        avg_batch_size=round(parsed["avg_batch_size"], 4),
        skipped_cap=parsed["skipped_cap"],
        read_fps=round(parsed["read_fps"], 4),
        infer_fps=round(parsed["infer_fps"], 4),
        mean_step_ms=round(mean_step, 4),
        sd_step_ms=round(sd_step, 4),
        p95_step_ms=round(parsed["p95_step_ms"], 4),
        min_stride=parsed["min_stride"],
        max_stride=parsed["max_stride"],
        final_stride=parsed["final_stride"],
        stride_adaptations=parsed["stride_adaptations"],
        batch_adaptations=parsed["batch_adaptations"],
        total_adaptations=parsed["total_adaptations"],
        headroom_idle_pct=round(parsed["headroom_idle_pct"], 2),
        alerts_triggered=parsed["alerts_triggered"],
        alerts=alerts,
        alert_signature=alert_sig,
        isolated_ids_verified=_verify_alert_namespace_isolation(alerts),
        alerts_dir=os.path.abspath(alerts_dir),
    )


def _score_event_level(entry: dict[str, Any], alerts: list[dict[str, Any]]) -> dict[str, Any]:
    """Match emitted alerts against ground-truth abandonment label and [t_start, t_end]."""
    expected = bool(entry["expected_abandonment"])
    window = entry.get("ground_truth_event_window_sec")
    tp = fp = fn = tn = 0
    delay_sec: Optional[float] = None

    if expected:
        assert window is not None and len(window) == 2
        t_start, t_end = float(window[0]), float(window[1])
        matched_tp = False
        for alert in alerts:
            vt = float(alert.get("video_timestamp_sec", -1.0))
            if not matched_tp and (t_start <= vt <= t_end):
                tp = 1
                matched_tp = True
                delay_sec = max(0.0, vt - t_start)
            else:
                fp += 1
        if not matched_tp:
            fn = 1
        outcome = "TP" if tp == 1 and fp == 0 else ("TP+FP" if tp == 1 else ("FN+FP" if fp > 0 else "FN"))
    else:
        if len(alerts) == 0:
            tn = 1
            outcome = "TN"
        else:
            fp = len(alerts)
            outcome = f"FP({fp})"

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "delay_sec": round(delay_sec, 4) if delay_sec is not None else None,
        "outcome": outcome,
    }


def _aggregate_real_detection(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate real-only event detection metrics across all real benchmark sequences."""
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    tn = sum(r["tn"] for r in rows)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    total_sec = sum(r["segment_duration_sec"] for r in rows)
    far_per_min = (fp / (total_sec / 60.0)) if total_sec > 0 else 0.0
    delays = [r["detection_delay_sec"] for r in rows if r["detection_delay_sec"] is not None]
    mean_delay = statistics.fmean(delays) if delays else None
    sd_delay = statistics.stdev(delays) if len(delays) >= 2 else (0.0 if len(delays) == 1 else None)
    return {
        "total_sequences": len(rows),
        "positive_sequences": sum(1 for r in rows if r["expected_abandonment"]),
        "negative_sequences": sum(1 for r in rows if not r["expected_abandonment"]),
        "total_video_minutes": round(total_sec / 60.0, 3),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "false_alarm_rate_event": round(fpr, 4),
        "false_alarms_per_min": round(far_per_min, 4),
        "mean_detect_delay_sec": round(mean_delay, 4) if mean_delay is not None else None,
        "sd_detect_delay_sec": round(sd_delay, 4) if sd_delay is not None else None,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Experiment 1: Real-Footage Event Detection & Root-Cause Breakdown
# ─────────────────────────────────────────────────────────────────────────────

def _classify_root_cause(
    score: dict[str, Any],
    raw_bag_frames: int,
    max_conf: float,
    tracked_bag_frames: int,
    unique_tids: int,
    max_alone: int,
    abandoned_limit: int,
    new_track_thresh: float,
) -> str:
    """Produce a measured, honest root-cause diagnosis for any FN or FP."""
    outcome = score["outcome"]
    if outcome in ("TP", "TN"):
        return "none"
    if score["fp"] > 0 and score["tp"] == 0:
        return "false_positive_alert"
    if raw_bag_frames == 0:
        return "detector_zero_recall (raw_bag_frames=0)"
    if tracked_bag_frames == 0:
        if max_conf < new_track_thresh:
            return (
                f"low_detector_confidence (raw_bag_frames={raw_bag_frames}, "
                f"max_conf={max_conf:.3f} < new_track_thresh={new_track_thresh:.3f})"
            )
        return (
            f"unconfirmed_sparse_detections (raw_bag_frames={raw_bag_frames}, "
            f"max_conf={max_conf:.3f}, tracked=0)"
        )
    return (
        f"track_fragmentation (raw={raw_bag_frames}, tracked={tracked_bag_frames}, "
        f"tids={unique_tids}, max_frames_alone={max_alone}/{abandoned_limit})"
    )


def _stats_to_raw_row(
    experiment: str,
    stats: Phase1RunStats,
    expected_abandonment: Any = "",
    status_outcome: str = "OK",
    root_cause: str = "none",
    tp: Any = "",
    fp: Any = "",
    fn: Any = "",
    tn: Any = "",
    detection_delay_sec: Any = "",
) -> dict[str, Any]:
    """Convert Phase1RunStats to a flat raw_runs.csv row dict."""
    return {
        "experiment": experiment,
        "condition": stats.condition,
        "replication": stats.replication,
        "case_id": stats.case_id,
        "source_type": stats.source_type,
        "expected_abandonment": expected_abandonment,
        "status_outcome": status_outcome,
        "root_cause": root_cause,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "detection_delay_sec": detection_delay_sec if detection_delay_sec is not None else "",
        "wall_sec": stats.wall_sec,
        "total_read": stats.total_read,
        "total_inferred": stats.total_inferred,
        "num_batches": stats.num_batches,
        "avg_batch_size": stats.avg_batch_size,
        "skipped_cap": stats.skipped_cap,
        "read_fps": stats.read_fps,
        "infer_fps": stats.infer_fps,
        "mean_step_ms": stats.mean_step_ms,
        "sd_step_ms": stats.sd_step_ms,
        "p95_step_ms": stats.p95_step_ms,
        "min_stride": stats.min_stride,
        "max_stride": stats.max_stride,
        "final_stride": stats.final_stride,
        "stride_adaptations": stats.stride_adaptations,
        "batch_adaptations": stats.batch_adaptations,
        "total_adaptations": stats.total_adaptations,
        "headroom_idle_pct": stats.headroom_idle_pct,
        "alerts_triggered": stats.alerts_triggered,
        "alert_signature": stats.alert_signature,
        "isolated_ids_verified": stats.isolated_ids_verified,
        "alerts_dir": stats.alerts_dir,
        "chroma_dir": "",
    }


def run_experiment_1_real(
    sequences: list[dict[str, Any]],
    new_track_thresh: float = phase1_main.DEFAULT_NEW_TRACK_THRESH,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[Phase1RunStats]]:
    """Run real YOLOv8m + ByteTrack + AutoFindFSM on every discovered real sequence."""
    print(
        f"\n[EXP 1] Running real-footage event detection (new_track_thresh={new_track_thresh:.2f}) ...",
        flush=True,
    )
    os.makedirs(EXP1_DIR, exist_ok=True)

    case_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    run_stats_list: list[Phase1RunStats] = []

    orig_yolo_cls = phase1_main.YOLO
    orig_split = phase1_main.split_tracked_detections
    orig_fsm_update = phase1_main.AutoFindFSM.update

    for seq in sequences:
        seq_id = seq["sequence_id"]
        alerts_dir = os.path.join(EXP1_DIR, seq_id, "alerts")
        argv = [
            seq["clip_path"],
            "--camera-id",
            seq_id,
            "--start-frame",
            str(seq["start_frame"]),
            "--end-frame",
            str(seq["end_frame"]),
            "--frame-stride",
            str(seq["frame_stride"]),
            "--imgsz",
            str(seq["imgsz"]),
            "--abandoned-seconds",
            str(seq["abandoned_seconds"]),
            "--new-track-thresh",
            str(new_track_thresh),
            "--alerts-dir",
            alerts_dir,
            "--headless",
        ]

        probe = {
            "raw_bag_frames": 0,
            "max_bag_conf": 0.0,
            "tracked_bag_frames": 0,
            "track_ids": set(),
            "max_frames_alone": 0,
            "abandoned_limit": 0,
        }

        class _InstrumentedYOLO:
            def __init__(self, *args, **kwargs):
                self._inner = orig_yolo_cls(*args, **kwargs)

            def predict(self, *args, **kwargs):
                res_list = self._inner.predict(*args, **kwargs)
                if res_list is not None:
                    for r in res_list:
                        boxes = getattr(r, "boxes", None)
                        if boxes is None or len(boxes) == 0:
                            continue
                        cls_ids = boxes.cls.cpu().tolist()
                        confs = boxes.conf.cpu().tolist()
                        bag_confs = [
                            float(cf)
                            for c, cf in zip(cls_ids, confs)
                            if int(c) in phase1_main.BAG_CLASSES
                        ]
                        if bag_confs:
                            probe["raw_bag_frames"] += 1
                            probe["max_bag_conf"] = max(probe["max_bag_conf"], max(bag_confs))
                return res_list

        def _spy_split(tracked_boxes, scale_x, scale_y, *args, **kwargs):
            ppl, bags = orig_split(tracked_boxes, scale_x, scale_y, *args, **kwargs)
            if bags:
                probe["tracked_bag_frames"] += 1
                for b in bags:
                    if b.id is not None:
                        probe["track_ids"].add(int(b.id.item()))
            return ppl, bags

        def _spy_fsm_update(self_fsm, detected_bags, detected_people, *args, **kwargs):
            mem = orig_fsm_update(self_fsm, detected_bags, detected_people, *args, **kwargs)
            probe["abandoned_limit"] = max(probe["abandoned_limit"], int(self_fsm.abandoned_frame_limit))
            for d in mem.values():
                probe["max_frames_alone"] = max(probe["max_frames_alone"], int(d.get("frames_alone", 0)))
            return mem

        with (
            mock.patch.object(phase1_main, "YOLO", _InstrumentedYOLO),
            mock.patch.object(phase1_main, "split_tracked_detections", side_effect=_spy_split),
            mock.patch.object(phase1_main.AutoFindFSM, "update", _spy_fsm_update),
        ):
            stats = _run_phase1_with_telemetry(
                argv=argv,
                alerts_dir=alerts_dir,
                condition="phase1_real_eval",
                replication=1,
                case_id=seq_id,
                source_type="real_video",
            )

        run_stats_list.append(stats)
        score = _score_event_level(seq, stats.alerts)
        root_cause = _classify_root_cause(
            score=score,
            raw_bag_frames=probe["raw_bag_frames"],
            max_conf=probe["max_bag_conf"],
            tracked_bag_frames=probe["tracked_bag_frames"],
            unique_tids=len(probe["track_ids"]),
            max_alone=probe["max_frames_alone"],
            abandoned_limit=probe["abandoned_limit"],
            new_track_thresh=new_track_thresh,
        )
        alert_ts = [round(float(a.get("video_timestamp_sec", -1.0)), 3) for a in stats.alerts]
        alert_ts_str = ";".join(f"{t:.3f}" for t in alert_ts)

        case_row = {
            "sequence_id": seq_id,
            "clip_filename": seq["clip_filename"],
            "clip_resolution": seq["clip_resolution"],
            "scenario_category": seq["scenario_category"],
            "expected_abandonment": seq["expected_abandonment"],
            "segment_duration_sec": seq["segment_duration_sec"],
            "alerts_emitted": stats.alerts_triggered,
            "alert_timestamps_sec": alert_ts_str,
            "outcome": score["outcome"],
            "tp": score["tp"],
            "fp": score["fp"],
            "fn": score["fn"],
            "tn": score["tn"],
            "detection_delay_sec": score["delay_sec"],
            "raw_bag_frames": probe["raw_bag_frames"],
            "max_bag_conf": round(probe["max_bag_conf"], 4),
            "tracked_bag_frames": probe["tracked_bag_frames"],
            "unique_bag_track_ids": len(probe["track_ids"]),
            "root_cause": root_cause,
        }
        case_rows.append(case_row)

        raw_rows.append(
            _stats_to_raw_row(
                experiment="exp1_real_detection",
                stats=stats,
                expected_abandonment=seq["expected_abandonment"],
                status_outcome=score["outcome"],
                root_cause=root_cause,
                tp=score["tp"],
                fp=score["fp"],
                fn=score["fn"],
                tn=score["tn"],
                detection_delay_sec=score["delay_sec"],
            )
        )
        print(
            f"  - {seq_id:36s}: {score['outcome']:3s} | alerts={stats.alerts_triggered} | "
            f"raw={probe['raw_bag_frames']:3d} (max={probe['max_bag_conf']:.2f}) | "
            f"tracked={probe['tracked_bag_frames']:3d} | cause={root_cause}",
            flush=True,
        )

    aggregate = _aggregate_real_detection(case_rows)
    return {"aggregate": aggregate, "cases": case_rows}, raw_rows, run_stats_list


# ─────────────────────────────────────────────────────────────────────────────
#  Experiment 2: Live VLM Captioning, Semantic Retrieval & Correlation
# ─────────────────────────────────────────────────────────────────────────────

def _load_embedder_offline_first() -> SentenceTransformer:
    """Load SentenceTransformer from cache if available without stalling offline."""
    try:
        return SentenceTransformer(phase3_indexer.EMBEDDING_MODEL_NAME, local_files_only=True)
    except Exception:
        return SentenceTransformer(phase3_indexer.EMBEDDING_MODEL_NAME)


def _check_ollama_online() -> tuple[bool, str]:
    """Check whether local Ollama is reachable and reports available models."""
    try:
        resp = ollama.list()
        models = [m.get("model") or m.get("name") for m in resp.get("models", [])]
        return True, f"online (models={models})"
    except Exception as exc:
        return False, f"offline ({exc})"


def _extract_crop_from_video(video_path: str, frame_idx: int, box: tuple[int, int, int, int]) -> np.ndarray:
    """Extract an exact BGR region crop from a verified real video frame on disk."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path} for crop extraction.")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError(f"Failed reading frame {frame_idx} from {video_path}.")
    finally:
        cap.release()
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, min(w, x1)), max(0, min(h, y1))
    x2, y2 = max(0, min(w, x2)), max(0, min(h, y2))
    return frame[y1:y2, x1:x2]


def run_experiment_2_real(
    all_videos: list[dict[str, Any]],
    exp1_run_stats: list[Phase1RunStats],
    skip_vlm: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run real Phase 2 Moondream + Phase 3 ChromaDB retrieval + multi-cam correlation."""
    print("\n[EXP 2] Running real VLM captioning, ChromaDB retrieval & cross-camera correlation ...", flush=True)
    alerts_dir = os.path.join(EXP2_DIR, "alerts")
    chroma_dir = os.path.join(EXP2_DIR, "chroma_db")
    if os.path.exists(EXP2_DIR):
        shutil.rmtree(EXP2_DIR, ignore_errors=True)
    os.makedirs(alerts_dir, exist_ok=True)
    os.makedirs(chroma_dir, exist_ok=True)

    path_by_name = {}
    for target in ("video1.mp4", "video1.avi", "sample2.mp4", "test_backpack.mp4", "test_backpack.avi", "test_abandoned_bag.mp4"):
        info = _find_clip_by_basename(all_videos, target)
        if info:
            path_by_name[target] = info["path"]

    # Locate the live Phase 1 emitted crop from real_pos_video1_abandonment (if emitted).
    exp1_v1_crop: Optional[str] = None
    exp1_v1_ts: float = 53.053
    for rs in exp1_run_stats:
        if rs.case_id == "real_pos_video1_abandonment" and rs.alerts:
            a0 = rs.alerts[0]
            if os.path.isfile(str(a0.get("item_crop_path", ""))):
                exp1_v1_crop = str(a0["item_crop_path"])
                exp1_v1_ts = round(float(a0.get("video_timestamp_sec", 53.053)), 2)
                break

    crop_specs = [
        # (camera_id, wall_ts, video_ts_sec, bag_id, owner_id, incident_id, true_object, video_name, frame_idx, box)
        ("cam_v1_phase1_raw", "20261207_100053", exp1_v1_ts, 3, 1, "inc_hallway_backpack_tight", "black backpack with white/pink trim (tight YOLO Phase 1 crop)", "video1.mp4", 1590, (125, 310, 180, 365)),
        ("cam_hallway_mp4", "20261207_100049", 49.38, 1, 1, "inc_hallway_bp", "black backpack with white/pink trim", "video1.mp4", 1480, (110, 295, 190, 390)),
        ("cam_hallway_avi", "20261207_100052", 52.72, 2, 1, "inc_hallway_bp", "black backpack with white/pink trim", "video1.avi", 1580, (115, 305, 195, 390)),
        ("cam_hallway_sample2", "20261207_100500", 48.38, 3, 2, "inc_sample2_bp", "black backpack near owner feet in sample2", "sample2.mp4", 1450, (160, 285, 215, 345)),
        ("cam_hallway_late", "20261207_100108", 68.07, 4, 1, "inc_hallway_bp_late", "black backpack with white/pink trim (late)", "video1.mp4", 2040, (115, 310, 200, 390)),
        ("cam_hallway_carry", "20261207_100600", 42.04, 5, 1, "inc_hallway_carry", "person holding black backpack", "video1.mp4", 1260, (130, 225, 205, 320)),
        ("cam_hallway_table", "20261207_100049", 49.38, 6, 1, "inc_hallway_table", "black metal wire mesh round table", "video1.mp4", 1480, (485, 190, 565, 275)),
        ("cam_sidewalk_mp4", "20261207_101008", 68.00, 7, 1, "inc_sidewalk_bag", "small black bag on patterned sidewalk", "test_backpack.mp4", 2038, (200, 210, 275, 270)),
        ("cam_sidewalk_avi", "20261207_101014", 73.97, 8, 1, "inc_sidewalk_bag", "small black bag on patterned sidewalk", "test_backpack.avi", 2217, (200, 210, 275, 270)),
        ("cam_sidewalk_umb", "20261207_101016", 76.01, 9, 2, "inc_sidewalk_umb", "pink open umbrella held by pedestrian", "test_backpack.mp4", 2278, (290, 290, 405, 430)),
        ("cam_courtyard_p1", "20261207_101542", 42.00, 10, 1, "inc_courtyard_p1", "small red cylindrical bag on courtyard tiles (phase 1)", "test_abandoned_bag.mp4", 630, (125, 80, 170, 120)),
        ("cam_courtyard_p2a", "20261207_101716", 136.00, 11, 2, "inc_courtyard_p2", "small red cylindrical bag on lower courtyard edge (phase 2)", "test_abandoned_bag.mp4", 2040, (152, 150, 198, 195)),
        ("cam_courtyard_p2b", "20261207_101720", 140.00, 12, 2, "inc_courtyard_p2", "small red cylindrical bag on lower courtyard edge (phase 2)", "test_abandoned_bag.mp4", 2100, (152, 150, 198, 195)),
    ]

    meta_paths: list[str] = []
    meta_by_event: dict[str, dict[str, Any]] = {}
    incident_by_id: dict[str, str] = {}

    for cam, ts, vts, bid, oid, inc_id, true_obj, vid_name, fidx, box in crop_specs:
        event_id = f"{cam}_{ts}_{bid}"
        crop_path = os.path.join(alerts_dir, f"alert_{cam}_{ts}_item_{bid}.jpg")
        if cam == "cam_v1_phase1_raw" and exp1_v1_crop is not None:
            shutil.copy2(exp1_v1_crop, crop_path)
        else:
            src_path = path_by_name[vid_name]
            crop_img = _extract_crop_from_video(src_path, fidx, box)
            if crop_img.size == 0 or not cv2.imwrite(crop_path, crop_img):
                raise RuntimeError(f"Failed writing crop {crop_path}")

        payload = {
            "event_id": event_id,
            "camera_id": cam,
            "timestamp": ts,
            "video_timestamp_sec": vts,
            "bag_id": bid,
            "owner_id": oid,
            "item_crop_path": os.path.abspath(crop_path),
            "status": "pending_vlm_review",
        }
        meta_path = os.path.join(alerts_dir, f"alert_{cam}_{ts}_metadata_{bid}.json")
        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        meta_paths.append(meta_path)
        incident_by_id[event_id] = inc_id
        meta_by_event[event_id] = {"true_object": true_obj, "incident_id": inc_id, "crop_path": os.path.abspath(crop_path)}

    ollama_online, ollama_status = _check_ollama_online()
    if skip_vlm:
        ollama_status = "skipped_by_cli_flag"
        print("[WARN] --skip-vlm specified; skipping live Moondream VLM captioning.", flush=True)
    elif not ollama_online:
        print(f"[WARN] Ollama is {ollama_status}; cannot run live Moondream VLM captioning (zero fake captions substituted).", flush=True)
    else:
        print(f"  Ollama status: {ollama_status}; captioning {len(meta_paths)} real crops via phase2_vlm ...", flush=True)
        with contextlib.redirect_stdout(io.StringIO()):
            phase2_vlm.process_pending_alerts(alerts_dir=alerts_dir, batch_size=4)

    captions_summary: list[dict[str, Any]] = []
    for mp in meta_paths:
        with open(mp, "r", encoding="utf-8") as handle:
            m = json.load(handle)
        eid = m["event_id"]
        extra = meta_by_event[eid]
        cap_txt = str(m.get("semantic_caption") or "").strip()
        captions_summary.append(
            {
                "event_id": eid,
                "camera_id": m["camera_id"],
                "video_timestamp_sec": m.get("video_timestamp_sec"),
                "incident_id": extra["incident_id"],
                "true_object": extra["true_object"],
                "vlm_status": m.get("status", "pending_vlm_review"),
                "semantic_caption": cap_txt,
                "crop_path": extra["crop_path"],
            }
        )
        print(f"    [{m.get('status')}] {eid}: {cap_txt[:110]}", flush=True)

    embedder = _load_embedder_offline_first()
    client = chromadb.PersistentClient(path=chroma_dir)
    collection = client.get_or_create_collection(
        name=phase3_indexer.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    with contextlib.redirect_stdout(io.StringIO()):
        indexed_count = phase3_indexer.index_pending_alerts(
            collection=collection,
            model=embedder,
            alerts_dir=alerts_dir,
            chroma_dir=chroma_dir,
            batch_size=8,
        )

    queries = [
        ("q01_black_backpack_floor", "black backpack lying on tiled floor", {
            "cam_v1_phase1_raw_20261207_100053_3",
            "cam_hallway_mp4_20261207_100049_1",
            "cam_hallway_avi_20261207_100052_2",
            "cam_hallway_sample2_20261207_100500_3",
            "cam_hallway_late_20261207_100108_4",
        }),
        ("q02_black_backpack_pink_trim", "black backpack with pink accents and zippers", {
            "cam_v1_phase1_raw_20261207_100053_3",
            "cam_hallway_mp4_20261207_100049_1",
            "cam_hallway_avi_20261207_100052_2",
            "cam_hallway_late_20261207_100108_4",
        }),
        ("q03_backpack_straps_corridor", "dark backpack with two shoulder straps in hallway", {
            "cam_v1_phase1_raw_20261207_100053_3",
            "cam_hallway_mp4_20261207_100049_1",
            "cam_hallway_avi_20261207_100052_2",
            "cam_hallway_sample2_20261207_100500_3",
            "cam_hallway_late_20261207_100108_4",
        }),
        ("q04_person_carrying_bag", "man wearing striped shirt carrying black shoulder bag", {"cam_hallway_carry_20261207_100600_5"}),
        ("q05_black_metal_table", "black metal wire mesh round table", {"cam_hallway_table_20261207_100049_6"}),
        ("q06_small_black_bag_sidewalk", "small black bag lying on gray sidewalk tiles", {
            "cam_sidewalk_mp4_20261207_101008_7",
            "cam_sidewalk_avi_20261207_101014_8",
        }),
        ("q07_pink_umbrella_sidewalk", "pink open umbrella outside building on sidewalk", {"cam_sidewalk_umb_20261207_101016_9"}),
        ("q08_red_bag_courtyard", "small red bag on courtyard pavement tiles", {
            "cam_courtyard_p1_20261207_101542_10",
            "cam_courtyard_p2a_20261207_101716_11",
            "cam_courtyard_p2b_20261207_101720_12",
        }),
        ("q09_red_fabric_bag_lower", "red and black fabric backpack on ground", {
            "cam_courtyard_p2a_20261207_101716_11",
            "cam_courtyard_p2b_20261207_101720_12",
        }),
        ("q10_ambiguous_dark_bag", "dark personal bag left unattended on pavement", {
            "cam_hallway_mp4_20261207_100049_1",
            "cam_hallway_avi_20261207_100052_2",
            "cam_sidewalk_mp4_20261207_101008_7",
            "cam_sidewalk_avi_20261207_101014_8",
        }),
    ]

    raw_rows: list[dict[str, Any]] = []
    query_metrics: list[dict[str, Any]] = []

    count = collection.count()
    for q_id, q_text, rel_ids in queries:
        if count > 0:
            q_emb = embedder.encode(q_text).tolist()
            res = collection.query(
                query_embeddings=[q_emb],
                n_results=count,
                include=["documents", "metadatas", "distances"],
            )
            ranked_ids = res["ids"][0]
            ranked_sims = [1.0 - float(d) for d in res["distances"][0]]
        else:
            ranked_ids = []
            ranked_sims = []

        top1 = set(ranked_ids[:1])
        top3 = set(ranked_ids[:3])
        r1 = len(top1 & rel_ids) / len(rel_ids)
        r3 = len(top3 & rel_ids) / len(rel_ids)
        h1 = 1.0 if (top1 & rel_ids) else 0.0
        h3 = 1.0 if (top3 & rel_ids) else 0.0
        first_rank = next((i + 1 for i, eid in enumerate(ranked_ids) if eid in rel_ids), None)
        rr = (1.0 / first_rank) if first_rank is not None else 0.0

        status_lbl = f"HIT@1" if h1 == 1.0 else (f"HIT@3" if h3 == 1.0 else (f"RANK@{first_rank}" if first_rank else "MISS"))
        qm = {
            "query_id": q_id,
            "query_text": q_text,
            "num_relevant": len(rel_ids),
            "top1_id": ranked_ids[0] if ranked_ids else "",
            "top1_sim": round(ranked_sims[0], 4) if ranked_sims else 0.0,
            "first_relevant_rank": first_rank,
            "recall_at_1": round(r1, 4),
            "recall_at_3": round(r3, 4),
            "hit_at_1": h1,
            "hit_at_3": h3,
            "mrr": round(rr, 4),
        }
        query_metrics.append(qm)
        raw_rows.append(
            {
                "experiment": "exp2_real_retrieval",
                "condition": "vlm_moondream_minilm",
                "replication": 1,
                "case_id": q_id,
                "source_type": "real_video_crop",
                "expected_abandonment": "",
                "status_outcome": status_lbl,
                "recall_at_1": qm["recall_at_1"],
                "recall_at_3": qm["recall_at_3"],
                "hit_at_1": h1,
                "hit_at_3": h3,
                "mrr": qm["mrr"],
                "alerts_dir": os.path.abspath(alerts_dir),
                "chroma_dir": os.path.abspath(chroma_dir),
            }
        )

    retrieval_summary = {
        "ollama_status": ollama_status,
        "indexed_records": indexed_count,
        "total_crops": len(crop_specs),
        "num_queries": len(queries),
        "mean_recall_at_1": round(statistics.fmean(q["recall_at_1"] for q in query_metrics), 4),
        "mean_recall_at_3": round(statistics.fmean(q["recall_at_3"] for q in query_metrics), 4),
        "mean_hit_at_1": round(statistics.fmean(q["hit_at_1"] for q in query_metrics), 4),
        "mean_hit_at_3": round(statistics.fmean(q["hit_at_3"] for q in query_metrics), 4),
        "mrr": round(statistics.fmean(q["mrr"] for q in query_metrics), 4),
    }

    # Cross-camera correlation across the 12 non-duplicate-stream real views
    # (excluding tight vs wide duplicate of same video1 frame, unless absent).
    raw_all = collection.get(include=["documents", "metadatas", "embeddings"])
    corr_ids = []
    all_items = []
    embeddings_by_id = {}
    for eid, doc, meta, emb in zip(raw_all["ids"], raw_all["documents"], raw_all["metadatas"], raw_all["embeddings"]):
        if eid.startswith("cam_v1_phase1_raw_"):
            continue
        corr_ids.append(eid)
        all_items.append({"id": eid, "document": doc, "metadata": meta, "similarity": 0.90})
        embeddings_by_id[eid] = emb

    true_pairs = {
        tuple(sorted((a, b)))
        for idx_a, a in enumerate(corr_ids)
        for b in corr_ids[idx_a + 1 :]
        if incident_by_id[a] == incident_by_id[b]
    }

    def _eval_corr(tw: float, sim_t: float) -> dict[str, Any]:
        if not all_items:
            return {
                "time_window_sec": tw, "min_cross_cam_sim": sim_t, "num_groups": 0, "multicam_groups": 0,
                "total_pairs": 0, "pair_tp": 0, "pair_fp": 0, "pair_fn": 0, "pair_tn": 0,
                "pair_precision": 0.0, "pair_recall": 0.0, "pair_f1": 0.0,
                "true_pairs": [], "predicted_pairs": [],
            }
        groups = mcc.group_multicam_results(all_items, embeddings_by_id, time_window_sec=tw, min_cross_cam_sim=sim_t)
        pred_pairs: set[tuple[str, str]] = set()
        for g in groups:
            eids = sorted(g["event_ids"])
            for i in range(len(eids)):
                for j in range(i + 1, len(eids)):
                    pred_pairs.add((eids[i], eids[j]))
        tp = len(true_pairs & pred_pairs)
        fp = len(pred_pairs - true_pairs)
        fn = len(true_pairs - pred_pairs)
        tot = len(corr_ids) * (len(corr_ids) - 1) // 2
        tn = tot - tp - fp - fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "time_window_sec": tw,
            "min_cross_cam_sim": sim_t,
            "num_groups": len(groups),
            "multicam_groups": sum(1 for g in groups if g["is_multicam"]),
            "total_pairs": tot,
            "pair_tp": tp,
            "pair_fp": fp,
            "pair_fn": fn,
            "pair_tn": tn,
            "pair_precision": round(prec, 4),
            "pair_recall": round(rec, 4),
            "pair_f1": round(f1, 4),
            "true_pairs": [list(p) for p in sorted(true_pairs)],
            "predicted_pairs": [list(p) for p in sorted(pred_pairs)],
        }

    corr_default = _eval_corr(15.0, 0.65)
    raw_rows.append(
        {
            "experiment": "exp2_real_correlation",
            "condition": "group_multicam_tw15_sim0.65",
            "replication": 1,
            "case_id": "real_crops_all_pairs",
            "source_type": "real_video_crop",
            "status_outcome": f"TP={corr_default['pair_tp']},FP={corr_default['pair_fp']},FN={corr_default['pair_fn']}",
            "tp": corr_default["pair_tp"],
            "fp": corr_default["pair_fp"],
            "fn": corr_default["pair_fn"],
            "tn": corr_default["pair_tn"],
            "pair_precision": corr_default["pair_precision"],
            "pair_recall": corr_default["pair_recall"],
            "pair_f1": corr_default["pair_f1"],
            "alerts_dir": os.path.abspath(alerts_dir),
            "chroma_dir": os.path.abspath(chroma_dir),
        }
    )

    print(
        f"  Retrieval: R@1={retrieval_summary['mean_recall_at_1']:.4f} R@3={retrieval_summary['mean_recall_at_3']:.4f} "
        f"H@1={retrieval_summary['mean_hit_at_1']:.4f} MRR={retrieval_summary['mrr']:.4f} | "
        f"Correlation: P={corr_default['pair_precision']:.4f} R={corr_default['pair_recall']:.4f} F1={corr_default['pair_f1']:.4f}",
        flush=True,
    )

    return {
        "captions": captions_summary,
        "retrieval_summary": retrieval_summary,
        "query_metrics": query_metrics,
        "correlation_result": corr_default,
        "correlation_sensitivity": [_eval_corr(15.0, t) for t in (0.55, 0.65, 0.75)],
    }, raw_rows


# ─────────────────────────────────────────────────────────────────────────────
#  Experiment 3A & 3C: Real Multi-Stream Systems Ablation & Detection Preservation
# ─────────────────────────────────────────────────────────────────────────────

def _build_exp3_conditions() -> list[tuple[str, list[str]]]:
    """Return Baseline, Stage 1, and Stage 2 condition specifications."""
    return [
        ("Baseline", []),
        ("Stage 1", ["--max-batch-size", "2", "--target-fps", "5", "--compute-headroom", "0.2"]),
        (
            "Stage 2",
            [
                "--dynamic-load-balance",
                "--frame-stride", "1",
                "--max-frame-stride", "6",
                "--target-fps", "5",
                "--compute-headroom", "0.2",
            ],
        ),
    ]


def _exact_t_two_tailed_p(t_abs: float, df: int) -> float:
    """Fallback two-tailed Student-t p-value via numerical integration if SciPy is absent."""
    if df <= 0 or not math.isfinite(t_abs):
        return 0.0 if math.isinf(t_abs) else 1.0
    if t_abs == 0.0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    a = df / 2.0
    b = 0.5
    steps = 1000
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

    def _f(u: float) -> float:
        if u <= 0.0:
            return 0.0 if a > 1.0 else 1.0
        if u >= 1.0:
            return 0.0
        return math.exp((a - 1.0) * math.log(u) + (b - 1.0) * math.log(1.0 - u) - log_beta)

    h = x / steps
    acc = _f(0.0) + _f(x)
    for k in range(1, steps):
        acc += (4.0 if k % 2 == 1 else 2.0) * _f(k * h)
    return min(1.0, max(0.0, acc * h / 3.0))


def _paired_comparison(
    vals_a: list[float],
    vals_b: list[float],
    name_a: str,
    name_b: str,
    metric: str,
) -> dict[str, Any]:
    """Compute paired t-test, 95% CI, Cohen's d, and Wilcoxon signed-rank p-value."""
    n = len(vals_a)
    assert n == len(vals_b) and n >= 2
    diffs = [b - a for a, b in zip(vals_a, vals_b)]
    mean_a = statistics.fmean(vals_a)
    sd_a = statistics.stdev(vals_a)
    mean_b = statistics.fmean(vals_b)
    sd_b = statistics.stdev(vals_b)
    mean_d = statistics.fmean(diffs)
    sd_d = statistics.stdev(diffs)
    df = n - 1
    se_d = sd_d / math.sqrt(n)

    if sd_d <= 1e-12:
        if abs(mean_d) <= 1e-12:
            t_stat, p_val, cohens_d = 0.0, 1.0, 0.0
            ci_low, ci_high = 0.0, 0.0
        else:
            t_stat = math.copysign(float("inf"), mean_d)
            p_val = 0.0
            cohens_d = math.copysign(float("inf"), mean_d)
            ci_low = mean_d
            ci_high = mean_d
    else:
        if scipy_stats is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                tres = scipy_stats.ttest_rel(vals_b, vals_a)
            t_stat = float(tres.statistic)
            p_val = float(tres.pvalue)
            t_crit = float(scipy_stats.t.ppf(0.975, df))
        else:  # pragma: no cover
            t_stat = mean_d / se_d
            p_val = _exact_t_two_tailed_p(abs(t_stat), df)
            t_crit = 2.7764451051977987 if df == 4 else 1.96
        ci_low = mean_d - t_crit * se_d
        ci_high = mean_d + t_crit * se_d
        cohens_d = mean_d / sd_d

    if all(abs(d) < 1e-12 for d in diffs):
        w_stat, w_p = 0.0, 1.0
    elif scipy_stats is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            wres = scipy_stats.wilcoxon(vals_b, vals_a, zero_method="wilcox", alternative="two-sided")
        w_stat = float(wres.statistic)
        w_p = float(wres.pvalue)
    else:  # pragma: no cover
        w_stat, w_p = 0.0, 1.0

    pct_change = ((mean_b - mean_a) / mean_a * 100.0) if abs(mean_a) > 1e-12 else None
    return {
        "comparison": f"{name_a} vs {name_b}",
        "diff_definition": f"{name_b} - {name_a}",
        "metric": metric,
        "n_pairs": n,
        "df": df,
        "mean_a": round(mean_a, 4),
        "sd_a": round(sd_a, 4),
        "mean_b": round(mean_b, 4),
        "sd_b": round(sd_b, 4),
        "mean_diff": round(mean_d, 4),
        "sd_diff": round(sd_d, 4),
        "pct_change": round(pct_change, 2) if pct_change is not None else None,
        "ci_95_low": round(ci_low, 4) if math.isfinite(ci_low) else str(ci_low),
        "ci_95_high": round(ci_high, 4) if math.isfinite(ci_high) else str(ci_high),
        "t_statistic": round(t_stat, 4) if math.isfinite(t_stat) else str(t_stat),
        "p_value_ttest": round(p_val, 6),
        "cohens_d": round(cohens_d, 4) if math.isfinite(cohens_d) else str(cohens_d),
        "wilcoxon_w": round(w_stat, 4),
        "p_value_wilcoxon": round(w_p, 6),
    }


def _summarize_exp3_arm(runs: list[Phase1RunStats]) -> dict[str, Any]:
    """Compute Mean +- SD, inferred-frame reduction %, and repeatability across replications."""
    n = len(runs)

    def _msd(vals: list[float]) -> tuple[float, float]:
        return (
            round(statistics.fmean(vals), 4),
            round(statistics.stdev(vals), 4) if len(vals) >= 2 else 0.0,
        )

    wall_m, wall_s = _msd([r.wall_sec for r in runs])
    rfps_m, rfps_s = _msd([r.read_fps for r in runs])
    ifps_m, ifps_s = _msd([r.infer_fps for r in runs])
    step_m, step_s = _msd([r.mean_step_ms for r in runs])
    p95_m, p95_s = _msd([r.p95_step_ms for r in runs])
    read_m, _ = _msd([float(r.total_read) for r in runs])
    inf_m, inf_s = _msd([float(r.total_inferred) for r in runs])
    adapt_m, adapt_s = _msd([float(r.total_adaptations) for r in runs])
    idle_m, idle_s = _msd([r.headroom_idle_pct for r in runs])
    alerts_m, alerts_s = _msd([float(r.alerts_triggered) for r in runs])

    red_pct = ((read_m - inf_m) / read_m * 100.0) if read_m > 0 else 0.0
    alert_sig_mode_pct = (Counter(r.alert_signature for r in runs).most_common(1)[0][1] / n) * 100.0
    stride_traj_mode_pct = (
        Counter((r.min_stride, r.max_stride, r.final_stride, r.total_inferred) for r in runs).most_common(1)[0][1] / n
    ) * 100.0

    return {
        "condition": runs[0].condition,
        "replications": n,
        "wall_sec_mean": wall_m,
        "wall_sec_sd": wall_s,
        "read_fps_mean": rfps_m,
        "read_fps_sd": rfps_s,
        "infer_fps_mean": ifps_m,
        "infer_fps_sd": ifps_s,
        "mean_step_ms_mean": step_m,
        "mean_step_ms_sd": step_s,
        "p95_step_ms_mean": p95_m,
        "p95_step_ms_sd": p95_s,
        "total_read_mean": read_m,
        "total_inferred_mean": inf_m,
        "total_inferred_sd": inf_s,
        "inferred_frame_reduction_pct": round(red_pct, 2),
        "adaptations_mean": adapt_m,
        "adaptations_sd": adapt_s,
        "headroom_idle_pct_mean": idle_m,
        "headroom_idle_pct_sd": idle_s,
        "alerts_triggered_mean": alerts_m,
        "alerts_triggered_sd": alerts_s,
        "alert_repeatability_pct": round(alert_sig_mode_pct, 2),
        "stride_repeatability_pct": round(stride_traj_mode_pct, 2),
        "isolated_ids_all_passed": all(r.isolated_ids_verified for r in runs),
    }


def run_experiment_3a_real_ablation(
    all_videos: list[dict[str, Any]],
    replications: int,
    start_frame: int,
    end_frame: int,
    imgsz: int,
) -> tuple[list[str], dict[str, Any], list[dict[str, Any]]]:
    """Run R=5 counterbalanced Baseline vs Stage 1 vs Stage 2 across 3 distinct local videos."""
    s2 = _find_clip_by_basename(all_videos, "sample2.mp4")
    v1 = _find_clip_by_basename(all_videos, "video1.mp4")
    tb = _find_clip_by_basename(all_videos, "test_backpack.mp4")
    chosen = [c for c in (s2, v1, tb) if c is not None]
    if len(chosen) < 3:
        raise RuntimeError(f"Expected 3 distinct videos (sample2.mp4, video1.mp4, test_backpack.mp4), found {[c['filename'] for c in chosen]}")

    stream_paths = [c["path"] for c in chosen]
    stream_names = [c["filename"] for c in chosen]
    cam_ids = ["cam_sample2", "cam_video1", "cam_backpack"]

    print(
        f"\n[EXP 3A] Real 3-stream ablation on {stream_names} (R={replications}, "
        f"frames={start_frame}..{end_frame}, imgsz={imgsz}) ...",
        flush=True,
    )

    # One-time CPU backend warmup across all 3 stream frames so Rep 1 has zero cold-start skew.
    warm_model = YOLO(phase1_main._resolve_project_asset("yolov8m.pt"))
    warm_frames = []
    for sp in stream_paths:
        cap = cv2.VideoCapture(sp)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        ret, fr = cap.read()
        cap.release()
        if ret and fr is not None:
            warm_frames.append(fr)
    if warm_frames:
        warm_model.predict(warm_frames, classes=phase1_main.ALL_CLASSES, imgsz=imgsz, verbose=False)

    conditions = _build_exp3_conditions()
    all_runs: list[Phase1RunStats] = []
    raw_rows: list[dict[str, Any]] = []
    os.makedirs(EXP3_DIR, exist_ok=True)

    for rep in range(1, replications + 1):
        shift = (rep - 1) % len(conditions)
        ordered = conditions[shift:] + conditions[:shift]
        for cond_name, extra_args in ordered:
            safe_cond = cond_name.lower().replace(" ", "_")
            alerts_dir = os.path.join(EXP3_DIR, f"{safe_cond}_rep{rep}", "alerts")
            argv = [
                "--sources",
                *stream_paths,
                "--camera-ids",
                *cam_ids,
                "--start-frame",
                str(start_frame),
                "--end-frame",
                str(end_frame),
                "--imgsz",
                str(imgsz),
                "--alerts-dir",
                alerts_dir,
                "--headless",
                *extra_args,
            ]
            stats = _run_phase1_with_telemetry(
                argv=argv,
                alerts_dir=alerts_dir,
                condition=cond_name,
                replication=rep,
                case_id=f"real_3cam_hetero_f{start_frame}_{end_frame}",
                source_type="real_video",
            )
            all_runs.append(stats)
            raw_rows.append(_stats_to_raw_row("exp3_real_ablation", stats))
            print(
                f"  [Rep {rep}/{replications} | {cond_name:<8}] wall={stats.wall_sec:.2f}s | "
                f"readFPS={stats.read_fps:.2f} | inferFPS={stats.infer_fps:.2f} | "
                f"step={stats.mean_step_ms:.1f}ms (p95={stats.p95_step_ms:.1f}) | "
                f"inf={stats.total_inferred}/{stats.total_read} | adapt={stats.total_adaptations}",
                flush=True,
            )

    by_cond = {
        cname: sorted([r for r in all_runs if r.condition == cname], key=lambda x: x.replication)
        for cname, _ in conditions
    }
    arm_summaries = {c: _summarize_exp3_arm(rlist) for c, rlist in by_cond.items()}
    metrics = [
        ("wall_sec", lambda r: r.wall_sec),
        ("read_fps", lambda r: r.read_fps),
        ("infer_fps", lambda r: r.infer_fps),
        ("mean_step_ms", lambda r: r.mean_step_ms),
        ("p95_step_ms", lambda r: r.p95_step_ms),
        ("total_inferred", lambda r: float(r.total_inferred)),
        ("total_adaptations", lambda r: float(r.total_adaptations)),
        ("headroom_idle_pct", lambda r: r.headroom_idle_pct),
    ]
    paired_tests = []
    for cond_a, cond_b in (("Baseline", "Stage 1"), ("Baseline", "Stage 2"), ("Stage 1", "Stage 2")):
        for mname, ext in metrics:
            paired_tests.append(
                _paired_comparison(
                    [ext(r) for r in by_cond[cond_a]],
                    [ext(r) for r in by_cond[cond_b]],
                    cond_a,
                    cond_b,
                    mname,
                )
            )

    return stream_names, {"arm_summaries": arm_summaries, "paired_comparisons": paired_tests}, raw_rows


def run_experiment_3c_detection_preservation(
    all_videos: list[dict[str, Any]],
    exp1_run_stats: list[Phase1RunStats],
    new_track_thresh: float = phase1_main.DEFAULT_NEW_TRACK_THRESH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Experiment 3C: Verify Stage 2 dynamic load balancing (max_frame_stride=4 and 6)
    preserves positive abandonment alert detection on the video1.mp4 abandonment window.
    """
    v1 = _find_clip_by_basename(all_videos, "video1.mp4")
    if v1 is None:
        raise RuntimeError("video1.mp4 not found for Experiment 3C.")
    print("\n[EXP 3C] Verifying Stage 2 detection preservation (max_frame_stride=4 & 6) on video1.mp4 ...", flush=True)
    os.makedirs(EXP3C_DIR, exist_ok=True)

    rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    gt_t0, gt_t1 = 46.5, 68.07
    v1_entry = {
        "expected_abandonment": True,
        "ground_truth_event_window_sec": [gt_t0, gt_t1],
    }

    # Include fixed-stride reference from Exp 1 (identical window 1140..2040 @ imgsz=640).
    exp1_v1 = next((rs for rs in exp1_run_stats if rs.case_id == "real_pos_video1_abandonment"), None)
    if exp1_v1 is not None:
        sc = _score_event_level(v1_entry, exp1_v1.alerts)
        red = ((exp1_v1.total_read - exp1_v1.total_inferred) / exp1_v1.total_read * 100.0) if exp1_v1.total_read > 0 else 0.0
        ats = round(float(exp1_v1.alerts[0]["video_timestamp_sec"]), 3) if exp1_v1.alerts else None
        rows.append(
            {
                "condition": "Fixed Stride Reference (stride=5)",
                "max_frame_stride_cfg": 5,
                "wall_sec": exp1_v1.wall_sec,
                "total_read": exp1_v1.total_read,
                "total_inferred": exp1_v1.total_inferred,
                "inferred_frame_reduction_pct": round(red, 2),
                "min_stride": exp1_v1.min_stride,
                "max_stride": exp1_v1.max_stride,
                "final_stride": exp1_v1.final_stride,
                "stride_adaptations": exp1_v1.stride_adaptations,
                "alerts_emitted": exp1_v1.alerts_triggered,
                "alert_timestamp_sec": ats,
                "detection_delay_sec": sc["delay_sec"],
                "outcome": sc["outcome"],
                "preserved_positive_detection": sc["outcome"] == "TP",
            }
        )

    for max_s in (4, 6):
        cond_label = f"Stage 2 (max_frame_stride={max_s})"
        alerts_dir = os.path.join(EXP3C_DIR, f"stage2_max{max_s}", "alerts")
        argv = [
            v1["path"],
            "--camera-id",
            f"exp3c_v1_max{max_s}",
            "--start-frame",
            "1140",
            "--end-frame",
            "2040",
            "--imgsz",
            "640",
            "--abandoned-seconds",
            "5.0",
            "--new-track-thresh",
            str(new_track_thresh),
            "--dynamic-load-balance",
            "--frame-stride",
            "1",
            "--max-frame-stride",
            str(max_s),
            "--target-fps",
            "5",
            "--compute-headroom",
            "0.2",
            "--alerts-dir",
            alerts_dir,
            "--headless",
        ]
        stats = _run_phase1_with_telemetry(
            argv=argv,
            alerts_dir=alerts_dir,
            condition=cond_label,
            replication=1,
            case_id=f"exp3c_video1_maxstride_{max_s}",
            source_type="real_video",
        )
        sc = _score_event_level(v1_entry, stats.alerts)
        red = ((stats.total_read - stats.total_inferred) / stats.total_read * 100.0) if stats.total_read > 0 else 0.0
        ats = round(float(stats.alerts[0]["video_timestamp_sec"]), 3) if stats.alerts else None
        preserved = sc["tp"] == 1 and sc["fp"] == 0

        rows.append(
            {
                "condition": cond_label,
                "max_frame_stride_cfg": max_s,
                "wall_sec": stats.wall_sec,
                "total_read": stats.total_read,
                "total_inferred": stats.total_inferred,
                "inferred_frame_reduction_pct": round(red, 2),
                "min_stride": stats.min_stride,
                "max_stride": stats.max_stride,
                "final_stride": stats.final_stride,
                "stride_adaptations": stats.stride_adaptations,
                "alerts_emitted": stats.alerts_triggered,
                "alert_timestamp_sec": ats,
                "detection_delay_sec": sc["delay_sec"],
                "outcome": sc["outcome"],
                "preserved_positive_detection": preserved,
            }
        )
        raw_rows.append(
            _stats_to_raw_row(
                experiment="exp3c_stage2_detection",
                stats=stats,
                expected_abandonment=True,
                status_outcome=sc["outcome"],
                root_cause="none" if preserved else "stage2_detection_loss",
                tp=sc["tp"],
                fp=sc["fp"],
                fn=sc["fn"],
                tn=sc["tn"],
                detection_delay_sec=sc["delay_sec"],
            )
        )
        print(
            f"  - {cond_label:30s}: {sc['outcome']} | ts={ats} | delay={sc['delay_sec']}s | "
            f"stride={stats.min_stride}->{stats.max_stride}->{stats.final_stride} | "
            f"inferred={stats.total_inferred}/{stats.total_read} (-{red:.1f}%) | wall={stats.wall_sec:.2f}s",
            flush=True,
        )

    return rows, raw_rows


# ─────────────────────────────────────────────────────────────────────────────
#  Experiment 0: Controlled Logic & Edge-Case Verification (Isolated)
# ─────────────────────────────────────────────────────────────────────────────

def _draw_controlled_box_scene(
    width: int,
    height: int,
    frame_idx: int,
    cam_tag: int,
    person_boxes: list[tuple[float, float, float, float, tuple[int, int, int]]],
    bag_boxes: list[tuple[float, float, float, float, tuple[int, int, int]]],
) -> np.ndarray:
    """Render synthetic scene with MJPG-resilient 8-bit frame index macroblocks."""
    frame = np.full((height, width, 3), 210, dtype=np.uint8)
    for px1, py1, px2, py2, col in person_boxes:
        cv2.rectangle(frame, (int(px1), int(py1)), (int(px2), int(py2)), col, -1)
    for bx1, by1, bx2, by2, col in bag_boxes:
        cv2.rectangle(frame, (int(bx1), int(by1)), (int(bx2), int(by2)), col, -1)
    for bit in range(8):
        x0 = bit * 8
        val = 255 if ((frame_idx >> bit) & 1) else 0
        frame[0:8, x0 : x0 + 8, :] = (int((cam_tag * 60) % 256), val, val)
    return frame


def _decode_controlled_frame_idx(frame: np.ndarray) -> int:
    """Decode lossless 8-bit frame index from top-border macroblocks."""
    frame_idx = 0
    for bit in range(8):
        x0 = bit * 8
        if float(frame[0:8, x0 : x0 + 8, 2].mean()) >= 128.0:
            frame_idx |= 1 << bit
    return frame_idx


def _make_controlled_yolo_cls(dets_by_frame: list[list[list[float]]]):
    """Build deterministic YOLO stand-in reading encoded frame_idx."""
    class _ControlledYOLO:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, frames, **kwargs):
            results = []
            for frame in frames:
                fidx = max(0, min(len(dets_by_frame) - 1, _decode_controlled_frame_idx(frame)))
                arr = np.array(dets_by_frame[fidx], dtype=np.float32)
                if arr.size == 0:
                    arr = np.zeros((0, 6), dtype=np.float32)
                results.append(SimpleNamespace(boxes=Boxes(arr, frame.shape[:2])))
            return results

    return _ControlledYOLO


def _verify_tracker_counter_isolation() -> dict[str, Any]:
    """Verify per-camera _IsolatedSTrack._count starts at 1 independently without global bleed."""
    tracker_cfg = phase1_main.load_tracker_config(phase1_main._resolve_project_asset("custom_bytetrack.yaml"))
    trackers = [phase1_main.create_camera_tracker(tracker_cfg) for _ in range(3)]
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    det = Boxes(
        np.array([[20.0, 30.0, 80.0, 170.0, 0.94, 0.0], [60.0, 100.0, 110.0, 160.0, 0.91, 24.0]], dtype=np.float32),
        (240, 320),
    )
    per_cam_ids = [sorted(int(t[4]) for t in tr.update(det, frame)) for tr in trackers]
    trackers[1].reset()
    det_new = Boxes(
        np.array(
            [[20.0, 30.0, 80.0, 170.0, 0.94, 0.0], [60.0, 100.0, 110.0, 160.0, 0.91, 24.0], [200.0, 40.0, 260.0, 180.0, 0.92, 0.0]],
            dtype=np.float32,
        ),
        (240, 320),
    )
    trackers[0].update(det_new, frame)
    cam0_after = sorted(int(t[4]) for t in trackers[0].update(det_new, frame))
    passed = (per_cam_ids == [[1, 2], [1, 2], [1, 2]]) and (cam0_after == [1, 2, 3])
    return {"initial_per_cam_track_ids": per_cam_ids, "cam0_after_cam1_reset": cam0_after, "passed": passed}


def run_experiment_0_controlled_verification() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run controlled logic, FSM grace-radius, backlog throttle/restore, and correlator edge checks."""
    print("\n[EXP 0] Running isolated controlled FSM, tracker, Stage 2, and correlator checks ...", flush=True)
    clips_dir = os.path.join(EXP0_DIR, "clips")
    os.makedirs(clips_dir, exist_ok=True)
    fps = 10.0
    width, height = 320, 240
    total_frames = 120

    def _write_clip(case_id: str, tl_fn) -> tuple[str, list[list[list[float]]]]:
        path = os.path.abspath(os.path.join(clips_dir, f"{case_id}.avi"))
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
        dets_all: list[list[list[float]]] = []
        try:
            for fidx in range(total_frames):
                dets = tl_fn(fidx)
                p_boxes = [(d[0], d[1], d[2], d[3], d[6]) for d in dets if int(d[5]) == 0]
                b_boxes = [(d[0], d[1], d[2], d[3], d[6]) for d in dets if int(d[5]) != 0]
                writer.write(_draw_controlled_box_scene(width, height, fidx, 1, p_boxes, b_boxes))
                dets_all.append([[d[0], d[1], d[2], d[3], d[4], d[5]] for d in dets])
        finally:
            writer.release()
        return path, dets_all

    def _tl_clean_drop(f: int):
        bag = (70.0, 120.0, 110.0, 170.0, 0.92, 24.0, (25, 25, 25))
        if f < 20:
            return [(35.0 + f * 0.5, 45.0, 85.0 + f * 0.5, 195.0, 0.95, 0.0, (40, 140, 40)), bag]
        ox = 60.0 + (f - 20) * 14.0
        if ox < 255.0:
            return [(ox, 45.0, ox + 50.0, 195.0, 0.95, 0.0, (40, 140, 40)), bag]
        return [bag]

    def _tl_passerby_interference(f: int):
        bag = (70.0, 120.0, 110.0, 170.0, 0.92, 24.0, (30, 30, 35))
        dets = [bag]
        if f < 20:
            dets.append((35.0, 45.0, 85.0, 195.0, 0.95, 0.0, (40, 140, 40)))
        elif f < 32:
            ox = 60.0 + (f - 20) * 18.0
            dets.append((ox, 45.0, ox + 50.0, 195.0, 0.95, 0.0, (40, 140, 40)))
        if 28 <= f <= 78:
            sx = 150.0 - min(60.0, abs(f - 52) * 2.5)
            dets.append((sx, 50.0, sx + 45.0, 190.0, 0.93, 0.0, (160, 60, 60)))
        return dets

    def _tl_occlusion_id_merge(f: int):
        dets = []
        if f < 20:
            dets.append((35.0, 45.0, 85.0, 195.0, 0.95, 0.0, (40, 140, 40)))
        if f not in (45, 46):
            shift = 12.0 if f >= 47 else 0.0
            dets.append((70.0 + shift, 120.0, 110.0 + shift, 170.0, 0.92, 24.0, (20, 20, 110)))
        return dets

    def _tl_delayed_owner_bind(f: int):
        # Bag appears at f=10 when owner is 181.7px away (between 1.0x=150px and 1.5x=225px), then leaves.
        bag = (40.0, 120.0, 80.0, 170.0, 0.48, 24.0, (35, 35, 40))
        if f < 10:
            return [(50.0, 45.0, 100.0, 195.0, 0.95, 0.0, (40, 140, 40))]
        if f < 16:
            return [(215.0, 45.0, 265.0, 195.0, 0.95, 0.0, (40, 140, 40)), bag]
        return [bag]

    def _tl_attended_dwell(f: int):
        bag = (90.0, 125.0, 130.0, 175.0, 0.92, 24.0, (30, 30, 30))
        jitter = 4.0 * math.sin(f * 0.3)
        return [(55.0 + jitter, 45.0, 105.0 + jitter, 195.0, 0.95, 0.0, (40, 140, 40)), bag]

    def _tl_owner_return_reset(f: int):
        bag = (70.0, 120.0, 110.0, 170.0, 0.92, 24.0, (30, 30, 30))
        owner_x = 40.0 if (f < 20 or f >= 50) else 255.0
        return [(owner_x, 45.0, owner_x + 50.0, 195.0, 0.95, 0.0, (40, 140, 40)), bag]

    def _tl_unowned_static_fp(f: int):
        # Permanent unowned object with distant passerby at 257.4px (> 1.5 * 150 = 225px) -> stays UNVERIFIED.
        bag = (15.0, 130.0, 55.0, 180.0, 0.90, 26.0, (90, 90, 90))
        passerby = (265.0, 45.0, 315.0, 195.0, 0.94, 0.0, (140, 80, 40))
        return [bag, passerby]

    def _tl_transient_noise(f: int):
        passerby = (120.0, 45.0, 170.0, 195.0, 0.94, 0.0, (40, 140, 40))
        if f in (30, 31):
            return [passerby, (140.0, 120.0, 180.0, 170.0, 0.85, 24.0, (60, 60, 60))]
        return [passerby]

    specs = [
        ("ctrl_pos_clean_drop", "controlled_fsm_edge_case", "FSM owner-loss -> ABANDONED", True, [2.0, 12.0], _tl_clean_drop),
        ("ctrl_pos_passerby_interference", "controlled_fsm_edge_case", "Owner-lock ignores passerby <40px", True, [2.0, 12.0], _tl_passerby_interference),
        ("ctrl_pos_occlusion_id_merge", "controlled_fsm_edge_case", "2-frame occlusion + <50px ID-merge", True, [2.0, 12.0], _tl_occlusion_id_merge),
        ("ctrl_pos_delayed_owner_bind_1_5x", "controlled_fsm_edge_case", "0.48 conf + 1.5x radius initial owner bind -> ABANDONED", True, [1.0, 12.0], _tl_delayed_owner_bind),
        ("ctrl_neg_attended_dwell", "controlled_fsm_edge_case", "Attended dwell keeps IN_TRANSIT", False, None, _tl_attended_dwell),
        ("ctrl_neg_owner_return_reset", "controlled_fsm_edge_case", "Owner return <5s resets WARNING", False, None, _tl_owner_return_reset),
        ("ctrl_neg_unowned_static_fp", "controlled_fsm_edge_case", "Unowned static object (>1.5x away) stays UNVERIFIED", False, None, _tl_unowned_static_fp),
        ("ctrl_neg_transient_noise", "controlled_fsm_edge_case", "2-frame noise purged cleanly", False, None, _tl_transient_noise),
    ]

    ctrl_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []

    for check_id, vtype, desc, expected_ab, gt_win, tl_fn in specs:
        clip_path, dets_by_frame = _write_clip(check_id, tl_fn)
        alerts_dir = os.path.join(EXP0_DIR, check_id, "alerts")
        stats = _run_phase1_with_telemetry(
            argv=[
                clip_path,
                "--camera-id", check_id,
                "--start-frame", "0",
                "--end-frame", str(total_frames),
                "--imgsz", "320",
                "--abandoned-seconds", "5.0",
                "--alerts-dir", alerts_dir,
                "--headless",
            ],
            alerts_dir=alerts_dir,
            condition="controlled_fsm_verification",
            replication=1,
            case_id=check_id,
            source_type="controlled_scenario",
            yolo_patch=_make_controlled_yolo_cls(dets_by_frame),
        )
        sc = _score_event_level({"expected_abandonment": expected_ab, "ground_truth_event_window_sec": gt_win}, stats.alerts)
        passed = sc["outcome"] == ("TP" if expected_ab else "TN")
        ctrl_rows.append(
            {
                "check_id": check_id,
                "verification_type": vtype,
                "verified_behavior": desc,
                "expected_abandonment": str(expected_ab),
                "outcome": sc["outcome"],
                "alerts_emitted": stats.alerts_triggered,
                "delay_sec": round(sc["delay_sec"], 2) if sc["delay_sec"] is not None else "",
                "passed": passed,
            }
        )
        raw_rows.append(
            _stats_to_raw_row(
                experiment="exp0_controlled_verification",
                stats=stats,
                expected_abandonment=expected_ab,
                status_outcome=sc["outcome"],
                tp=sc["tp"],
                fp=sc["fp"],
                fn=sc["fn"],
                tn=sc["tn"],
                detection_delay_sec=sc["delay_sec"],
            )
        )

    # Probe: Tracker ID counter isolation
    iso_probe = _verify_tracker_counter_isolation()
    ctrl_rows.append(
        {
            "check_id": "ctrl_tracker_counter_isolation",
            "verification_type": "controlled_unit_probe",
            "verified_behavior": "Per-camera _IsolatedSTrack._count starts at 1 independently",
            "expected_abandonment": "n/a",
            "outcome": f"ids={iso_probe['initial_per_cam_track_ids']}",
            "alerts_emitted": 0,
            "delay_sec": "",
            "passed": iso_probe["passed"],
        }
    )

    # Probe: Stage 2 backlog throttle -> restore + stride scaling
    mc_dir = os.path.join(clips_dir, "multicam_backlog")
    os.makedirs(mc_dir, exist_ok=True)
    mc_paths = []
    for cam_i in range(1, 4):
        p = os.path.abspath(os.path.join(mc_dir, f"mc_{cam_i}.avi"))
        wr = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
        try:
            for fi in range(70):
                pbox = [(40.0, 45.0, 90.0, 195.0, (40, 140, 40))] if fi < 10 else []
                bbox = [(75.0, 120.0, 115.0, 170.0, (25, 25, 30))]
                wr.write(_draw_controlled_box_scene(320, 240, fi, cam_i, pbox, bbox))
        finally:
            wr.release()
        mc_paths.append(p)

    mc_alerts = os.path.join(EXP0_DIR, "ctrl_stage2_backlog", "alerts")
    if os.path.exists(mc_alerts):
        shutil.rmtree(mc_alerts, ignore_errors=True)
    os.makedirs(mc_alerts, exist_ok=True)
    seeded = []
    for j in range(16):
        sp = os.path.join(mc_alerts, f"alert_seed_20261207_0000{j:02d}_metadata_{j}.json")
        with open(sp, "w", encoding="utf-8") as h:
            json.dump({"camera_id": "seed", "status": "pending_vlm_review"}, h)
        seeded.append(sp)

    step_n = {"n": 0}

    class _ContentionYOLO:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, frames, **kwargs):
            step_n["n"] += 1
            t_sec = 0.015 + (0.095 if step_n["n"] <= 18 else 0.020) * len(frames)
            dl = time.perf_counter() + t_sec
            while time.perf_counter() < dl:
                pass
            if step_n["n"] == 6:
                for sp in seeded:
                    with open(sp, "w", encoding="utf-8") as h:
                        json.dump({"camera_id": "seed", "status": "vlm_completed"}, h)
            out = []
            for fr in frames:
                fi = _decode_controlled_frame_idx(fr)
                arr = np.array(
                    [[40.0, 45.0, 90.0, 195.0, 0.95, 0.0], [75.0, 120.0, 115.0, 170.0, 0.92, 24.0]]
                    if fi < 10 else [[75.0, 120.0, 115.0, 170.0, 0.92, 24.0]],
                    dtype=np.float32,
                )
                out.append(SimpleNamespace(boxes=Boxes(arr, fr.shape[:2])))
            return out

    s2_stats = _run_phase1_with_telemetry(
        argv=[
            "--sources", *mc_paths,
            "--camera-ids", "cam_1", "cam_2", "cam_3",
            "--abandoned-seconds", "1.5",
            "--dynamic-load-balance", "--frame-stride", "1", "--max-frame-stride", "6",
            "--target-fps", "5", "--compute-headroom", "0.2",
            "--alerts-dir", mc_alerts,
            "--headless",
        ],
        alerts_dir=mc_alerts,
        condition="ctrl_stage2_backlog",
        replication=1,
        case_id="ctrl_stage2_backlog_throttle_restore",
        source_type="controlled_scenario",
        yolo_patch=_ContentionYOLO,
        clean_alerts_dir=False,
    )
    ctrl_rows.append(
        {
            "check_id": "ctrl_stage2_backlog_throttle_restore",
            "verification_type": "controlled_dynamic_lb_probe",
            "verified_behavior": "Stage 2 backlog throttle->restore + stride scaling preserves 3/3 alerts",
            "expected_abandonment": "True (3 cams)",
            "outcome": f"alerts={s2_stats.alerts_triggered},adapt=s{s2_stats.stride_adaptations}+b{s2_stats.batch_adaptations}",
            "alerts_emitted": s2_stats.alerts_triggered,
            "delay_sec": "",
            "passed": s2_stats.alerts_triggered == 3 and s2_stats.batch_adaptations >= 2 and s2_stats.stride_adaptations >= 1,
        }
    )

    # Probe: Multi-camera correlator rejects simultaneous unrelated bags
    embedder = _load_embedder_offline_first()
    sim_docs = {
        "a1": ("cam_a", "The image shows a black backpack laying on a white tiled floor."),
        "b1": ("cam_b", "The image shows a dark backpack laying on a white tiled floor."),
        "b2": ("cam_c", "The image shows a red backpack laying on a white tiled floor."),
        "b3": ("cam_d", "The image shows a black leather handbag laying on a white tiled floor."),
        "b4": ("cam_e", "The image shows a black backpack being carried by someone's legs."),
    }
    sim_items = [
        {"id": eid, "document": doc, "metadata": {"camera_id": cid, "video_timestamp_sec": 50.0, "resolution_status": "UNRESOLVED"}, "similarity": 0.85}
        for eid, (cid, doc) in sim_docs.items()
    ]
    sim_embs = {eid: embedder.encode(doc).tolist() for eid, (_, doc) in sim_docs.items()}
    sim_groups = mcc.group_multicam_results(sim_items, sim_embs, time_window_sec=15.0, min_cross_cam_sim=0.65)
    gsets = [set(g["event_ids"]) for g in sim_groups]
    corr_probe_ok = ({"a1", "b1"} in gsets and {"b2"} in gsets and {"b3"} in gsets and {"b4"} in gsets)
    ctrl_rows.append(
        {
            "check_id": "ctrl_correlator_type_color_guard",
            "verification_type": "controlled_correlator_probe",
            "verified_behavior": "group_multicam_results merges matching pair and rejects color/subtype/carried distractors",
            "expected_abandonment": "1 multicam pair, 3 singletons",
            "outcome": f"groups={len(sim_groups)},matched_pair={'a1+b1' if {'a1','b1'} in gsets else 'none'}",
            "alerts_emitted": 0,
            "delay_sec": "",
            "passed": corr_probe_ok,
        }
    )

    for row in ctrl_rows:
        print(f"  - {row['check_id']:38s}: passed={row['passed']} ({row['outcome']})", flush=True)

    return ctrl_rows, raw_rows


# ─────────────────────────────────────────────────────────────────────────────
#  CSV Writers & Report Generation
# ─────────────────────────────────────────────────────────────────────────────

def _write_csv(path: str, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Write flat CSV table with missing columns padded to empty string."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})


def _fmt_msd(mean_val: Any, sd_val: Any, dec: int = 2) -> str:
    if mean_val is None:
        return "N/A"
    if sd_val is None:
        return f"{mean_val:.{dec}f}"
    return f"{mean_val:.{dec}f} +- {sd_val:.{dec}f}"


def _render_report_ready_markdown(summary: dict[str, Any]) -> str:
    """Render IEEE / capstone report_ready_results.md directly from observed telemetry."""
    env = summary["environment"]
    manifest = summary["manifest"]
    exp1 = summary["exp1_real_detection"]
    exp2 = summary["exp2_real_retrieval_correlation"]
    exp3 = summary["exp3_real_ablation"]
    exp3c = summary["exp3c_stage2_detection_preservation"]
    exp0 = summary["exp0_controlled_verification"]
    streams = summary["exp3_stream_sources"]
    non_destr = summary["non_destructive_checks"]

    lines: list[str] = []
    lines.append("# ARGUS Real-Footage Evaluation Results (Capstone & IEEE Paper Ready)\n")
    lines.append(f"- **Evaluated (UTC):** `{env['evaluated_at_utc']}`")
    lines.append("- **Isolation Guarantee:** All runs executed inside `project/eval_results/real_runs/`; `project/alerts/` and `project/chroma_db/` verified untouched.")
    lines.append("- **Real-Footage Purity:** Tables 1–3C report **real video sequences and live Ollama/vector outputs only**; synthetic/controlled unit verifications are strictly separated in Table 4 (`exp0_controlled_verification.csv`).\n")

    lines.append("## Reproducibility Environment\n")
    lines.append("| Parameter | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| CPU | {env['cpu_model']} ({env['physical_cores']} cores / {env['logical_cores']} threads) |")
    lines.append(f"| RAM / CUDA | {env['ram_gb']} GiB / `CUDA={env['cuda_available']}` ({env['gpu_name']}) |")
    lines.append(f"| OS / Python | {env['os']} / Python {env['python_version']} |")
    lines.append(f"| Core Libraries | PyTorch `{env['torch_version']}`, Ultralytics `{env['ultralytics_version']}`, OpenCV `{env['opencv_version']}`, ChromaDB `{env['chromadb_version']}`, SentenceTransformers `{env['sentence_transformers_version']}`, SciPy `{env['scipy_version']}` |")
    lines.append(f"| Detector / Weights | `{os.path.basename(env['yolo_weights_path'])}` ({env['yolo_weights_size_mb']} MB, SHA-256: `{env['yolo_weights_sha256']}`) |")
    lines.append(f"| ByteTrack Config | `new_track_thresh={env['new_track_thresh']}`, `track_high_thresh={env['track_high_thresh']}`, `track_low_thresh={env['track_low_thresh']}`, `track_buffer={env['track_buffer_base']}` |")
    lines.append(f"| VLM / Embedding | Ollama `{env['vlm_model']}` / `{env['embedding_model']}` |")
    lines.append("")

    lines.append("## Discovered Real Videos on Disk\n")
    lines.append(
        f"- **Surveillance Sequences Evaluated:** {manifest['summary']['total_sequences']} real segments "
        f"({manifest['summary']['positive_sequences']} positive, {manifest['summary']['negative_sequences']} negative; "
        f"{manifest['summary']['total_video_minutes']} video-minutes)"
    )
    lines.append(f"- **PETS 2006 JPEG Sequence Directories Found:** {manifest['pets2006_image_sequences_found']}")
    lines.append(f"- **Multi-Camera Note:** {manifest['multicam_dataset_note']}\n")
    lines.append("| Filename | Scope | Resolution | FPS | Frames | Duration (s) | Path |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |")
    for v in manifest["all_discovered_videos"]:
        if not v["is_surveillance_benchmark"]:
            continue
        lines.append(
            f"| `{v['filename']}` | `{v['scope']}` | {v['resolution']} | {v['fps']} | "
            f"{v['total_frames']} | {v['duration_sec']} | `{v['path']}` |"
        )
    lines.append("")

    agg1 = exp1["aggregate"]
    delay_str = _fmt_msd(agg1["mean_detect_delay_sec"], agg1["sd_detect_delay_sec"], dec=3)
    lines.append("## Table 1 — Real-Footage Event Detection & Failure Breakdown (`exp1_real_detection.csv`)\n")
    lines.append(
        f"- **Aggregate Real-Footage Accuracy ({agg1['total_sequences']} sequences, {agg1['total_video_minutes']} min):** "
        f"TP={agg1['tp']}, FP={agg1['fp']}, FN={agg1['fn']}, TN={agg1['tn']} | "
        f"**Precision** = `{agg1['precision']:.4f}` | **Recall** = `{agg1['recall']:.4f}` | "
        f"**F1-Score** = `{agg1['f1_score']:.4f}` | **FAR (/min)** = `{agg1['false_alarms_per_min']:.4f}` | "
        f"**Event FPR** = `{agg1['false_alarm_rate_event']:.4f}` | **Detection Delay** = `{delay_str} s`\n"
    )
    lines.append("| Sequence ID | Clip (Res) | Category | Expected | Alerts | Alert ts (s) | Outcome | Delay (s) | Raw Bags (Max Conf) | Tracked Bags | Root Cause |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |")
    for c in exp1["cases"]:
        ts_disp = c["alert_timestamps_sec"].replace(";", ", ") if c["alert_timestamps_sec"] else "—"
        d_disp = f"{c['detection_delay_sec']:.3f}" if c["detection_delay_sec"] is not None else "—"
        lines.append(
            f"| `{c['sequence_id']}` | `{c['clip_filename']}` ({c['clip_resolution']}) | `{c['scenario_category']}` | "
            f"`{c['expected_abandonment']}` | {c['alerts_emitted']} | {ts_disp} | `{c['outcome']}` | "
            f"{d_disp} | {c['raw_bag_frames']} ({c['max_bag_conf']:.2f}) | {c['tracked_bag_frames']} | {c['root_cause']} |"
        )
    lines.append("")

    ret = exp2["retrieval_summary"]
    corr = exp2["correlation_result"]
    lines.append("## Table 2 — Real VLM Captioning, Semantic Retrieval & Cross-Camera Correlation (`exp2_real_retrieval_correlation.csv`)\n")
    lines.append(f"- **Ollama (`{env['vlm_model']}`):** `{ret['ollama_status']}` | **Captioned/Indexed:** `{ret['indexed_records']}/{ret['total_crops']}` real crops (`{ret['indexed_records']}` indexed in ChromaDB)")
    lines.append(
        f"- **Semantic Retrieval ({ret['num_queries']} queries):** **Recall@1** = `{ret['mean_recall_at_1']:.4f}` | "
        f"**Recall@3** = `{ret['mean_recall_at_3']:.4f}` | **Hit@1** = `{ret['mean_hit_at_1']:.4f}` | "
        f"**Hit@3** = `{ret['mean_hit_at_3']:.4f}` | **MRR** = `{ret['mrr']:.4f}`"
    )
    lines.append(
        f"- **Cross-Camera Correlation (`group_multicam_results`, tw=15s, sim>=0.65):** "
        f"**Pair Precision** = `{corr['pair_precision']:.4f}` | **Pair Recall** = `{corr['pair_recall']:.4f}` | "
        f"**Pair F1** = `{corr['pair_f1']:.4f}` (TP={corr['pair_tp']}, FP={corr['pair_fp']}, FN={corr['pair_fn']}, TN={corr['pair_tn']})\n"
    )
    lines.append("| Event ID | Video ts (s) | Ground-Truth Object | VLM Status | Real Moondream Caption |")
    lines.append("| :--- | :---: | :--- | :---: | :--- |")
    for cap in exp2["captions"]:
        lines.append(
            f"| `{cap['event_id']}` | {cap['video_timestamp_sec']:.2f} | {cap['true_object']} | `{cap['vlm_status']}` | {cap['semantic_caption'] or '—'} |"
        )
    lines.append("")
    lines.append("### Query-Level Retrieval Breakdown\n")
    lines.append("| Query ID | Query Text | Relevant | Top-1 ID (Sim) | First Rank | Recall@1 | Recall@3 | MRR |")
    lines.append("| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |")
    for q in exp2["query_metrics"]:
        rank_disp = str(q["first_relevant_rank"]) if q["first_relevant_rank"] is not None else "—"
        top1_disp = f"`{q['top1_id']}` ({q['top1_sim']:.3f})" if q["top1_id"] else "—"
        lines.append(
            f"| `{q['query_id']}` | {q['query_text']} | {q['num_relevant']} | {top1_disp} | {rank_disp} | "
            f"{q['recall_at_1']:.3f} | {q['recall_at_3']:.3f} | {q['mrr']:.3f} |"
        )
    lines.append("")

    lines.append(f"## Table 3 — Real-Video Systems Ablation & Paired Statistics (R = {next(iter(exp3['arm_summaries'].values()))['replications']}, `exp3_real_ablation.csv`)\n")
    lines.append(f"- **Concurrent Streams:** {', '.join(f'`{s}`' for s in streams)}\n")
    lines.append("| Condition | R | Wall (s) | Read FPS | Infer FPS | Mean Step (ms) | p95 Step (ms) | Inferred / Read | Frame Reduction (%) | Adaptations | Idle (%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cond_name, _ in _build_exp3_conditions():
        a = exp3["arm_summaries"][cond_name]
        lines.append(
            f"| `{cond_name}` | {a['replications']} | {_fmt_msd(a['wall_sec_mean'], a['wall_sec_sd'])} | "
            f"{_fmt_msd(a['read_fps_mean'], a['read_fps_sd'])} | {_fmt_msd(a['infer_fps_mean'], a['infer_fps_sd'])} | "
            f"{_fmt_msd(a['mean_step_ms_mean'], a['mean_step_ms_sd'], 1)} | {_fmt_msd(a['p95_step_ms_mean'], a['p95_step_ms_sd'], 1)} | "
            f"{int(round(a['total_inferred_mean']))} / {int(round(a['total_read_mean']))} | "
            f"{a['inferred_frame_reduction_pct']:.1f}% | {_fmt_msd(a['adaptations_mean'], a['adaptations_sd'], 2)} | "
            f"{_fmt_msd(a['headroom_idle_pct_mean'], a['headroom_idle_pct_sd'], 1)} |"
        )
    lines.append("")
    lines.append(f"### Paired Statistical Comparisons (`diff = B - A`, df = {exp3['paired_comparisons'][0]['df']})\n")
    lines.append("| Comparison | Metric | A Mean +- SD | B Mean +- SD | Mean Diff (`B-A`) | 95% CI | Paired $t$ (df) | Two-Tailed $p$ | Cohen's $d$ | Wilcoxon $p$ |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for p in exp3["paired_comparisons"]:
        lines.append(
            f"| {p['comparison']} | `{p['metric']}` | {p['mean_a']:.3f} +- {p['sd_a']:.3f} | "
            f"{p['mean_b']:.3f} +- {p['sd_b']:.3f} | {p['mean_diff']:+.3f} | [{p['ci_95_low']}, {p['ci_95_high']}] | "
            f"{p['t_statistic']} ({p['df']}) | {p['p_value_ttest']:.6f} | {p['cohens_d']} | {p['p_value_wilcoxon']:.4f} |"
        )
    lines.append("")

    lines.append("## Table 3C — Stage 2 Dynamic Load Balancing Positive Alert Preservation (`exp3c_stage2_detection_preservation.csv`)\n")
    lines.append("- **Evaluated Window:** `video1.mp4` (`frames 1140..2040`, ground-truth window `[46.50s, 68.07s]`, `abandoned_seconds=5.0`, `imgsz=640`)\n")
    lines.append("| Condition | Configured Max Stride | Wall (s) | Inferred / Read | Reduction (%) | Stride Trajectory (min/max/final) | Adaptations | Alerts | Alert ts (s) | Delay (s) | Outcome | Preserved TP |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in exp3c:
        ats = f"{r['alert_timestamp_sec']:.3f}" if r["alert_timestamp_sec"] is not None else "—"
        del_s = f"{r['detection_delay_sec']:.3f}" if r["detection_delay_sec"] is not None else "—"
        lines.append(
            f"| `{r['condition']}` | {r['max_frame_stride_cfg']} | {r['wall_sec']:.2f} | "
            f"{r['total_inferred']} / {r['total_read']} | {r['inferred_frame_reduction_pct']:.1f}% | "
            f"{r['min_stride']}/{r['max_stride']}/{r['final_stride']} | {r['stride_adaptations']} | "
            f"{r['alerts_emitted']} | {ats} | {del_s} | `{r['outcome']}` | `{r['preserved_positive_detection']}` |"
        )
    lines.append("")

    lines.append("## Table 4 — Controlled Logic & Edge-Case Verification (`exp0_controlled_verification.csv`)\n")
    lines.append("*Note: Controlled synthetic tests are strictly separated from Tables 1–3C and never averaged into real-world detection accuracy.*\n")
    lines.append("| Check ID | Type | Verified Behavior | Expected | Outcome | Delay (s) | Passed |")
    lines.append("| :--- | :--- | :--- | :---: | :--- | :---: | :---: |")
    for row in exp0:
        d_s = f"{row['delay_sec']:.2f}" if row["delay_sec"] != "" else "—"
        lines.append(
            f"| `{row['check_id']}` | `{row['verification_type']}` | {row['verified_behavior']} | "
            f"`{row['expected_abandonment']}` | `{row['outcome']}` | {d_s} | `{row['passed']}` |"
        )
    lines.append("")

    fn_clips = sorted({f"`{c['clip_filename']}` ({c['clip_resolution']})" for c in exp1["cases"] if c["fn"] > 0})
    fn_summary = (
        f"Remaining misses on {', '.join(fn_clips)} stem from zero-shot COCO-pretrained `yolov8m.pt` "
        "failing to emit confirmable stationary detections on tiny low-resolution (`320x240`) objects."
        if fn_clips
        else "All evaluated positive abandonment sequences were successfully detected."
    )
    lines.append("## Honest Methodological Notes & Observed Limitations\n")
    lines.append(
        "1. **ByteTrack, Stationary ROI Persistence & FSM Calibration:** Combining `new_track_thresh=0.42`, "
        "`track_high_thresh=0.42`, stride-scaled `track_buffer` (`base=45`), `1.5 * proximity_thresh` initial owner binding, "
        "stationary placed-bag candidate recovery (`>=2` stationary frames near a person), and stationary ROI patch "
        "persistence for confirmed owner-bound tracks keeps "
        f"`False Alarm Rate = {agg1['false_alarms_per_min']:.4f} /min` across all negative sequences. "
        f"{fn_summary}"
    )
    lines.append(
        f"2. **COCO Class Mapping:** `project/main.py` configures `BAG_CLASSES = {phase1_main.BAG_CLASSES}` "
        f"(`backpack`, `handbag`, `suitcase`) with `ALL_CLASSES = {phase1_main.ALL_CLASSES}` and "
        f"`COCO_NAMES = {phase1_main.COCO_NAMES}`."
    )
    lines.append(
        "3. **Multi-Camera Dataset Coverage:** No synchronized multi-angle PETS 2006 video directory was present on disk; "
        "cross-camera correlation in Table 2 therefore evaluates real video crops paired across distinct local streams/angles "
        "(`video1.mp4` vs `video1.avi`/`sample2.mp4`, `test_backpack.mp4` vs `test_backpack.avi`, `test_abandoned_bag.mp4` temporal views)."
    )
    lines.append(
        f"4. **Isolation Verification:** `project/alerts/` untouched = `{non_destr['project_alerts_untouched']}`; "
        f"`project/chroma_db/` untouched = `{non_destr['project_chroma_untouched']}`."
    )
    lines.append("")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  CLI & Main Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ARGUS Reproducible Real-Footage Scientific Evaluation Suite")
    parser.add_argument("--replications", type=int, default=5, help="Replications per condition in Experiment 3A (default: 5)")
    parser.add_argument("--exp3-start-frame", type=int, default=1080, help="Start frame for Experiment 3A real streams (default: 1080)")
    parser.add_argument("--exp3-end-frame", type=int, default=1141, help="End frame for Experiment 3A real streams (default: 1141)")
    parser.add_argument("--exp3-imgsz", type=int, default=320, help="YOLO imgsz for Experiment 3A real streams (default: 320)")
    parser.add_argument("--new-track-thresh", type=float, default=phase1_main.DEFAULT_NEW_TRACK_THRESH, help="ByteTrack new_track_thresh for Exp 1 & 3C (default: 0.42)")
    parser.add_argument("--skip-vlm", action="store_true", help="Opt-out flag for debugging without live Ollama VLM inference (default: False)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    os.makedirs(EVAL_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)

    protected_alerts = os.path.join(PROJECT_ROOT, "alerts")
    protected_chroma = os.path.join(PROJECT_ROOT, "chroma_db")
    snap_alerts_before = _snapshot_tree(protected_alerts)
    snap_chroma_before = _snapshot_tree(protected_chroma)

    env_meta = collect_environment_metadata()
    print("=" * 72, flush=True)
    print("ARGUS Reproducible Real-Footage Scientific Evaluation Suite", flush=True)
    print(f"  CPU        : {env_meta['cpu_model']} ({env_meta['physical_cores']} cores / {env_meta['logical_cores']} threads)", flush=True)
    print(f"  RAM / CUDA : {env_meta['ram_gb']} GiB / CUDA={env_meta['cuda_available']} ({env_meta['gpu_name']})", flush=True)
    print(f"  Weights    : {os.path.basename(env_meta['yolo_weights_path'])} ({env_meta['yolo_weights_size_mb']} MB)", flush=True)
    print(f"  Tracker    : new_track_thresh={args.new_track_thresh}, track_high={env_meta['track_high_thresh']}, track_buffer={env_meta['track_buffer_base']}", flush=True)
    print(f"  VLM / Emb  : Ollama {env_meta['vlm_model']} / {env_meta['embedding_model']}", flush=True)
    print("=" * 72, flush=True)

    all_videos, unique_surv, image_seq_dirs = discover_real_videos_recursive()
    manifest = build_real_video_manifest(all_videos, unique_surv, image_seq_dirs)
    manifest_path = os.path.join(EVAL_DIR, "real_video_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"[MANIFEST] Saved {manifest_path} ({manifest['summary']['total_sequences']} real sequences, {len(unique_surv)} unique clips)", flush=True)

    all_raw_rows: list[dict[str, Any]] = []

    exp1_res, exp1_rows, exp1_stats = run_experiment_1_real(
        manifest["sequences"],
        new_track_thresh=args.new_track_thresh,
    )
    all_raw_rows.extend(exp1_rows)

    exp2_res, exp2_rows = run_experiment_2_real(
        all_videos=all_videos,
        exp1_run_stats=exp1_stats,
        skip_vlm=args.skip_vlm,
    )
    all_raw_rows.extend(exp2_rows)

    exp3_sources, exp3_res, exp3_rows = run_experiment_3a_real_ablation(
        all_videos=all_videos,
        replications=args.replications,
        start_frame=args.exp3_start_frame,
        end_frame=args.exp3_end_frame,
        imgsz=args.exp3_imgsz,
    )
    all_raw_rows.extend(exp3_rows)

    exp3c_rows, exp3c_raw = run_experiment_3c_detection_preservation(
        all_videos=all_videos,
        exp1_run_stats=exp1_stats,
        new_track_thresh=args.new_track_thresh,
    )
    all_raw_rows.extend(exp3c_raw)

    exp0_rows, exp0_raw = run_experiment_0_controlled_verification()
    all_raw_rows.extend(exp0_raw)

    snap_alerts_after = _snapshot_tree(protected_alerts)
    snap_chroma_after = _snapshot_tree(protected_chroma)
    alerts_untouched = snap_alerts_before == snap_alerts_after
    chroma_untouched = snap_chroma_before == snap_chroma_after
    if not (alerts_untouched and chroma_untouched):
        raise RuntimeError("Isolation check failed: project/alerts or project/chroma_db was modified!")

    # Write CSV exports
    raw_csv_path = os.path.join(EVAL_DIR, "raw_runs.csv")
    _write_csv(raw_csv_path, RAW_RUNS_COLUMNS, all_raw_rows)

    exp0_csv_path = os.path.join(EVAL_DIR, "exp0_controlled_verification.csv")
    _write_csv(
        exp0_csv_path,
        ["check_id", "verification_type", "verified_behavior", "expected_abandonment", "outcome", "alerts_emitted", "delay_sec", "passed"],
        exp0_rows,
    )

    exp1_csv_fields = [
        "sequence_id", "clip_filename", "clip_resolution", "scenario_category", "expected_abandonment",
        "segment_duration_sec", "alerts_emitted", "alert_timestamps_sec", "outcome", "tp", "fp", "fn", "tn",
        "detection_delay_sec", "raw_bag_frames", "max_bag_conf", "tracked_bag_frames", "unique_bag_track_ids",
        "root_cause", "precision", "recall", "f1_score", "false_alarms_per_min", "mean_detect_delay_sec", "sd_detect_delay_sec",
    ]
    agg1 = exp1_res["aggregate"]
    exp1_csv_rows = list(exp1_res["cases"]) + [
        {
            "sequence_id": "AGGREGATE_REAL_ONLY",
            "clip_filename": "ALL_REAL_SEQUENCES",
            "clip_resolution": "mixed",
            "scenario_category": "aggregate",
            "expected_abandonment": f"{agg1['positive_sequences']}pos/{agg1['negative_sequences']}neg",
            "segment_duration_sec": round(agg1["total_video_minutes"] * 60.0, 2),
            "alerts_emitted": agg1["tp"] + agg1["fp"],
            "outcome": "AGGREGATE",
            "tp": agg1["tp"],
            "fp": agg1["fp"],
            "fn": agg1["fn"],
            "tn": agg1["tn"],
            "precision": agg1["precision"],
            "recall": agg1["recall"],
            "f1_score": agg1["f1_score"],
            "false_alarms_per_min": agg1["false_alarms_per_min"],
            "mean_detect_delay_sec": agg1["mean_detect_delay_sec"],
            "sd_detect_delay_sec": agg1["sd_detect_delay_sec"],
        }
    ]
    exp1_csv_path = os.path.join(EVAL_DIR, "exp1_real_detection.csv")
    _write_csv(exp1_csv_path, exp1_csv_fields, exp1_csv_rows)

    exp2_csv_fields = ["record_type", "id", "detail", "status", "value", "recall_at_1", "recall_at_3", "mrr", "pair_precision", "pair_recall", "pair_f1"]
    exp2_csv_rows: list[dict[str, Any]] = []
    for cap in exp2_res["captions"]:
        exp2_csv_rows.append(
            {
                "record_type": "vlm_caption",
                "id": cap["event_id"],
                "detail": cap["true_object"],
                "status": cap["vlm_status"],
                "value": cap["semantic_caption"],
            }
        )
    for q in exp2_res["query_metrics"]:
        exp2_csv_rows.append(
            {
                "record_type": "retrieval_query",
                "id": q["query_id"],
                "detail": q["query_text"],
                "status": f"top1={q['top1_id']} (rank={q['first_relevant_rank']})",
                "value": q["top1_sim"],
                "recall_at_1": q["recall_at_1"],
                "recall_at_3": q["recall_at_3"],
                "mrr": q["mrr"],
            }
        )
    rsum = exp2_res["retrieval_summary"]
    csum = exp2_res["correlation_result"]
    exp2_csv_rows.append(
        {
            "record_type": "AGGREGATE_EXP2",
            "id": "real_vlm_retrieval_and_correlation",
            "detail": f"ollama={rsum['ollama_status']}; indexed={rsum['indexed_records']}/{rsum['total_crops']}",
            "status": f"TP={csum['pair_tp']},FP={csum['pair_fp']},FN={csum['pair_fn']}",
            "value": rsum["num_queries"],
            "recall_at_1": rsum["mean_recall_at_1"],
            "recall_at_3": rsum["mean_recall_at_3"],
            "mrr": rsum["mrr"],
            "pair_precision": csum["pair_precision"],
            "pair_recall": csum["pair_recall"],
            "pair_f1": csum["pair_f1"],
        }
    )
    exp2_csv_path = os.path.join(EVAL_DIR, "exp2_real_retrieval_correlation.csv")
    _write_csv(exp2_csv_path, exp2_csv_fields, exp2_csv_rows)

    exp3_csv_fields = [
        "row_type", "condition", "replications", "wall_sec_mean", "wall_sec_sd", "read_fps_mean", "read_fps_sd",
        "infer_fps_mean", "infer_fps_sd", "mean_step_ms_mean", "mean_step_ms_sd", "p95_step_ms_mean", "p95_step_ms_sd",
        "total_read_mean", "total_inferred_mean", "total_inferred_sd", "inferred_frame_reduction_pct", "adaptations_mean",
        "adaptations_sd", "headroom_idle_pct_mean", "headroom_idle_pct_sd", "alerts_triggered_mean", "alerts_triggered_sd",
        "alert_repeatability_pct", "stride_repeatability_pct", "isolated_ids_all_passed",
        "comparison", "diff_definition", "metric", "n_pairs", "df", "mean_a", "sd_a", "mean_b", "sd_b",
        "mean_diff", "sd_diff", "pct_change", "ci_95_low", "ci_95_high", "t_statistic", "p_value_ttest", "cohens_d",
        "wilcoxon_w", "p_value_wilcoxon",
    ]
    exp3_csv_rows = [
        {"row_type": "condition_summary", **exp3_res["arm_summaries"][cond]}
        for cond, _ in _build_exp3_conditions()
    ] + [
        {"row_type": "paired_test", **pt}
        for pt in exp3_res["paired_comparisons"]
    ]
    exp3_csv_path = os.path.join(EVAL_DIR, "exp3_real_ablation.csv")
    _write_csv(exp3_csv_path, exp3_csv_fields, exp3_csv_rows)

    exp3c_csv_path = os.path.join(EVAL_DIR, "exp3c_stage2_detection_preservation.csv")
    _write_csv(
        exp3c_csv_path,
        [
            "condition", "max_frame_stride_cfg", "wall_sec", "total_read", "total_inferred",
            "inferred_frame_reduction_pct", "min_stride", "max_stride", "final_stride", "stride_adaptations",
            "alerts_emitted", "alert_timestamp_sec", "detection_delay_sec", "outcome", "preserved_positive_detection",
        ],
        exp3c_rows,
    )

    full_summary = {
        "environment": env_meta,
        "manifest": manifest,
        "exp1_real_detection": exp1_res,
        "exp2_real_retrieval_correlation": exp2_res,
        "exp3_stream_sources": exp3_sources,
        "exp3_real_ablation": exp3_res,
        "exp3c_stage2_detection_preservation": exp3c_rows,
        "exp0_controlled_verification": exp0_rows,
        "non_destructive_checks": {
            "project_alerts_untouched": alerts_untouched,
            "project_chroma_untouched": chroma_untouched,
        },
    }

    summary_json_path = os.path.join(EVAL_DIR, "statistical_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as handle:
        json.dump(full_summary, handle, indent=2)

    report_md_path = os.path.join(EVAL_DIR, "report_ready_results.md")
    with open(report_md_path, "w", encoding="utf-8") as handle:
        handle.write(_render_report_ready_markdown(full_summary))

    print("\n" + "=" * 72, flush=True)
    print("ARGUS Real-Footage Evaluation Complete — Generated Artifacts:", flush=True)
    for p in (
        manifest_path, exp0_csv_path, exp1_csv_path, exp2_csv_path, exp3_csv_path,
        exp3c_csv_path, raw_csv_path, summary_json_path, report_md_path,
    ):
        print(f"  - {p}", flush=True)
    print(
        f"  Isolation verified: alerts_untouched={alerts_untouched}, chroma_untouched={chroma_untouched}",
        flush=True,
    )
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()

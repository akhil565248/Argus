"""
Isolated verification suite for ARGUS multi-camera batched inference in main.py.
Uses temporary directories and mocked YOLO predictions where deterministic
frame-level batching / staggered-EOF / FSM isolation assertions are required,
leaving project/alerts and project/chroma_db untouched.
"""

import contextlib
import glob
import io
import json
import os
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
from ultralytics.engine.results import Boxes

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import main as phase1_main  # noqa: E402
import phase3_indexer  # noqa: E402


def _write_tagged_video(path: str, num_frames: int, cam_tag: int, fps: float = 10.0) -> None:
    """Create a synthetic BGR video whose color channels encode cam_tag and frame index."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(path, fourcc, fps, (320, 240))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {path}")
    blue_by_tag = {1: 200, 2: 40, 3: 120, 4: 40}
    red_by_tag = {4: 200}
    blue_val = blue_by_tag.get(cam_tag, (cam_tag * 60) % 256)
    red_val = red_by_tag.get(cam_tag, 0)
    try:
        for idx in range(num_frames):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            # Encode camera tag in blue/red channels (large margin against MJPG compression)
            frame[:, :, 0] = blue_val
            frame[:, :, 1] = min(255, idx * 10)
            frame[:, :, 2] = red_val
            writer.write(frame)
    finally:
        writer.release()


def _decode_cam_tag(frame: np.ndarray) -> int:
    """Decode synthetic cam_tag from frame blue/red channel intensities."""
    mean_red = float(frame[:, :, 2].mean())
    if mean_red >= 120.0:
        return 4
    mean_blue = float(frame[:, :, 0].mean())
    if mean_blue >= 160.0:
        return 1
    if mean_blue >= 80.0:
        return 3
    return 2


class MultiCamBatchingTests(unittest.TestCase):
    def test_cli_backward_compatibility_and_multistream_validation(self) -> None:
        # Legacy positional single-stream
        pos_args = phase1_main.parse_args(["sample2.mp4"])
        self.assertEqual(phase1_main.resolve_stream_configs(pos_args), [("sample2.mp4", "cam1")])

        # Legacy --source + --camera-id single-stream
        flag_args = phase1_main.parse_args(
            ["--source", "sample2.mp4", "--camera-id", "cam_left", "--frame-stride", "2", "--headless"]
        )
        self.assertEqual(phase1_main.resolve_stream_configs(flag_args), [("sample2.mp4", "cam_left")])
        self.assertEqual(flag_args.frame_stride, 2)
        self.assertTrue(flag_args.headless)

        # Multi-stream --sources + --camera-ids + optimization flags
        mc_args = phase1_main.parse_args(
            [
                "--sources",
                "view_a.mp4",
                "view_b.mp4",
                "--camera-ids",
                "cam_left",
                "cam_right",
                "--frame-stride",
                "3",
                "--imgsz",
                "416",
                "--resize-width",
                "480",
                "--headless",
            ]
        )
        self.assertEqual(
            phase1_main.resolve_stream_configs(mc_args),
            [("view_a.mp4", "cam_left"), ("view_b.mp4", "cam_right")],
        )
        self.assertEqual(mc_args.frame_stride, 3)
        self.assertEqual(mc_args.imgsz, 416)
        self.assertEqual(mc_args.resize_width, 480)
        self.assertTrue(mc_args.headless)

        # Multi-stream with --auto-camera-id when filenames are distinct
        auto_args = phase1_main.parse_args(
            ["--sources", "dir/cam_a.mp4", "dir/cam_b.mp4", "--auto-camera-id"]
        )
        self.assertEqual(
            phase1_main.resolve_stream_configs(auto_args),
            [("dir/cam_a.mp4", "cam_a"), ("dir/cam_b.mp4", "cam_b")],
        )

        invalid_invocations = [
            ["--sources", "a.mp4", "b.mp4", "--camera-ids", "cam_a"],
            ["--sources", "a.mp4", "b.mp4", "--camera-ids", "cam_a", "cam_a"],
            ["--sources", "a.mp4", "b.mp4", "--camera-ids", "cam/a", "cam_a"],
            ["--sources", "a.mp4", "b.mp4"],
            ["--camera-ids", "cam_a"],
            ["a.mp4", "--source", "b.mp4"],
            ["--sources", "a.mp4", "--source", "b.mp4", "--camera-ids", "cam_a"],
            ["--sources", "a.mp4", "--camera-ids", "cam_a", "--camera-id", "cam_a"],
        ]
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in invalid_invocations:
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit):
                        phase1_main.parse_args(argv)

    def test_camera_tracker_id_counters_are_isolated(self) -> None:
        tracker_cfg = phase1_main.load_tracker_config(
            phase1_main._resolve_project_asset("custom_bytetrack.yaml")
        )
        tracker_a = phase1_main.create_camera_tracker(tracker_cfg)
        tracker_b = phase1_main.create_camera_tracker(tracker_cfg)

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        det = Boxes(
            np.array(
                [
                    [20.0, 20.0, 80.0, 140.0, 0.92, 0.0],
                    [100.0, 80.0, 150.0, 140.0, 0.90, 24.0],
                ],
                dtype=np.float32,
            ),
            (240, 320),
        )

        # Frame 1 in tracker_a activates IDs 1 and 2.
        tracks_a = tracker_a.update(det, frame)
        self.assertEqual(sorted(int(t[4]) for t in tracks_a), [1, 2])

        # tracker_b must ALSO start at 1 and 2 (zero global BaseTrack._count leakage).
        tracks_b = tracker_b.update(det, frame)
        self.assertEqual(sorted(int(t[4]) for t in tracks_b), [1, 2])

        # Resetting tracker_b must not affect tracker_a's next ID assignment.
        tracker_b.reset()
        det_a_new = Boxes(
            np.array(
                [
                    [20.0, 20.0, 80.0, 140.0, 0.92, 0.0],
                    [100.0, 80.0, 150.0, 140.0, 0.90, 24.0],
                    [200.0, 50.0, 260.0, 180.0, 0.91, 0.0],
                ],
                dtype=np.float32,
            ),
            (240, 320),
        )
        # On non-frame-1, new tracks confirm on the following frame.
        tracker_a.update(det_a_new, frame)
        tracks_a_next = tracker_a.update(det_a_new, frame)
        self.assertEqual(sorted(int(t[4]) for t in tracks_a_next), [1, 2, 3])

    def test_batched_staggered_eof_isolated_fsm_and_atomic_alerts(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_short = os.path.join(tmp_dir, "short.avi")
            vid_long = os.path.join(tmp_dir, "long.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")
            # 10 fps -> with frame_stride=2, effective_fps=5.0.
            # abandoned_seconds=0.4 -> abandoned_frame_limit = 2 warning frames.
            _write_tagged_video(vid_short, num_frames=8, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_long, num_frames=18, cam_tag=2, fps=10.0)

            batch_sizes: list[int] = []
            cam_call_counts = {1: 0, 2: 0}

            class _FakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    batch_sizes.append(len(frames))
                    results = []
                    for frame in frames:
                        mean_blue = float(frame[:, :, 0].mean())
                        cam_tag = 1 if mean_blue > 120.0 else 2
                        step = cam_call_counts[cam_tag]
                        cam_call_counts[cam_tag] += 1

                        if cam_tag == 1:
                            # Short stream: frame 0 owner+bag nearby -> frames 1..3 owner gone -> ABANDONED on step 3.
                            if step == 0:
                                arr = np.array(
                                    [
                                        [40.0, 40.0, 100.0, 180.0, 0.95, 0.0],
                                        [80.0, 80.0, 130.0, 140.0, 0.92, 24.0],
                                    ],
                                    dtype=np.float32,
                                )
                            else:
                                arr = np.array(
                                    [[80.0, 80.0, 130.0, 140.0, 0.92, 24.0]],
                                    dtype=np.float32,
                                )
                        else:
                            # Long stream:
                            # step 0: owner+bag nearby -> IN_TRANSIT
                            # step 1: brief 1-frame bag occlusion (only person visible) -> missing_frames hold
                            # step 2..5: bag visible, owner far away -> WARNING -> ABANDONED on step 5
                            if step == 0:
                                arr = np.array(
                                    [
                                        [140.0, 40.0, 200.0, 180.0, 0.95, 0.0],
                                        [180.0, 80.0, 230.0, 140.0, 0.92, 24.0],
                                    ],
                                    dtype=np.float32,
                                )
                            elif step == 1:
                                arr = np.array(
                                    [[140.0, 40.0, 200.0, 180.0, 0.95, 0.0]],
                                    dtype=np.float32,
                                )
                            else:
                                arr = np.array(
                                    [[180.0, 80.0, 230.0, 140.0, 0.92, 24.0]],
                                    dtype=np.float32,
                                )

                        results.append(SimpleNamespace(boxes=Boxes(arr, frame.shape[:2])))
                    return results

            stdout_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _FakeYOLO):
                with contextlib.redirect_stdout(stdout_buf):
                    phase1_main.main(
                        [
                            "--sources",
                            vid_short,
                            vid_long,
                            "--camera-ids",
                            "cam_short",
                            "cam_long",
                            "--frame-stride",
                            "2",
                            "--abandoned-seconds",
                            "0.4",
                            "--alerts-dir",
                            alerts_dir,
                            "--headless",
                        ]
                    )

            output = stdout_buf.getvalue()
            # First 4 inferred ticks batch both cameras (bs=2); next 5 ticks run cam_long alone (bs=1).
            self.assertEqual(batch_sizes, [2, 2, 2, 2, 1, 1, 1, 1, 1])
            self.assertIn("Average batch size      : 1.44", output)
            self.assertIn("[cam_short] read=8, inferred=4", output)
            self.assertIn("[cam_long] read=18, inferred=9", output)
            self.assertIn("Effective aggregate FPS :", output)

            # Verify no .tmp files remain and both cameras emitted namespaced metadata JSON + crops.
            self.assertEqual(glob.glob(os.path.join(alerts_dir, "*.tmp")), [])
            meta_files = sorted(glob.glob(os.path.join(alerts_dir, "alert_*_metadata_*.json")))
            self.assertEqual(len(meta_files), 2)

            loaded_by_cam = {}
            for path in meta_files:
                with open(path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                loaded_by_cam[meta["camera_id"]] = meta
                self.assertEqual(meta["status"], "pending_vlm_review")
                self.assertTrue(meta["event_id"].startswith(f"{meta['camera_id']}_"))
                self.assertTrue(os.path.isfile(meta["item_crop_path"]))

                # Confirm Phase 3 indexing schema compatibility once VLM completes.
                meta["status"] = "vlm_completed"
                meta["semantic_caption"] = "black backpack"
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(meta, f)
                prepared = phase3_indexer._load_indexable_alert(path, alerts_dir)
                self.assertIsNotNone(prepared)
                self.assertEqual(prepared["event_id"], meta["event_id"])

            self.assertEqual(set(loaded_by_cam.keys()), {"cam_short", "cam_long"})
            self.assertNotEqual(
                loaded_by_cam["cam_short"]["event_id"],
                loaded_by_cam["cam_long"]["event_id"],
            )

    def test_stage1_cli_defaults_and_validation(self) -> None:
        defaults = phase1_main.parse_args(["sample2.mp4"])
        self.assertEqual(defaults.max_batch_size, 0)
        self.assertIsNone(defaults.target_fps)
        self.assertEqual(defaults.min_tick_ms, 0.0)
        self.assertEqual(defaults.compute_headroom, 0.0)
        self.assertEqual(defaults.pending_alert_warn_threshold, 0)

        configured = phase1_main.parse_args(
            [
                "--sources",
                "a.mp4",
                "b.mp4",
                "c.mp4",
                "--camera-ids",
                "cam_a",
                "cam_b",
                "cam_c",
                "--max-batch-size",
                "2",
                "--target-fps",
                "15",
                "--min-tick-ms",
                "20",
                "--compute-headroom",
                "0.25",
                "--pending-alert-warn-threshold",
                "10",
                "--headless",
            ]
        )
        self.assertEqual(configured.max_batch_size, 2)
        self.assertAlmostEqual(configured.target_fps, 15.0)
        self.assertAlmostEqual(configured.min_tick_ms, 20.0)
        self.assertAlmostEqual(configured.compute_headroom, 0.25)
        self.assertEqual(configured.pending_alert_warn_threshold, 10)

        invalid_invocations = [
            ["sample2.mp4", "--max-batch-size", "-1"],
            ["sample2.mp4", "--target-fps", "0"],
            ["sample2.mp4", "--target-fps", "-5"],
            ["sample2.mp4", "--min-tick-ms", "-0.5"],
            ["sample2.mp4", "--compute-headroom", "-0.1"],
            ["sample2.mp4", "--compute-headroom", "1.0"],
            ["sample2.mp4", "--pending-alert-warn-threshold", "-1"],
        ]
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in invalid_invocations:
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit):
                        phase1_main.parse_args(argv)

    def test_max_batch_size_round_robin_fairness_and_isolated_state(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_a = os.path.join(tmp_dir, "cam_a.avi")
            vid_b = os.path.join(tmp_dir, "cam_b.avi")
            vid_c = os.path.join(tmp_dir, "cam_c.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")

            _write_tagged_video(vid_a, num_frames=6, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_b, num_frames=6, cam_tag=3, fps=10.0)
            _write_tagged_video(vid_c, num_frames=6, cam_tag=2, fps=10.0)

            batch_sizes: list[int] = []
            batch_turn_history: list[list[int]] = []
            cam_steps = {1: 0, 2: 0, 3: 0}

            class _FakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    batch_sizes.append(len(frames))
                    turns: list[int] = []
                    results = []
                    for frame in frames:
                        cam_tag = _decode_cam_tag(frame)
                        turns.append(cam_tag)
                        step = cam_steps[cam_tag]
                        cam_steps[cam_tag] += 1

                        if cam_tag == 1:
                            # cam_a: owner present on step 0, absent on steps 1..5 -> ABANDONED
                            if step == 0:
                                arr = np.array(
                                    [
                                        [20.0, 40.0, 80.0, 180.0, 0.95, 0.0],
                                        [60.0, 80.0, 110.0, 140.0, 0.92, 24.0],
                                    ],
                                    dtype=np.float32,
                                )
                            else:
                                arr = np.array(
                                    [[60.0, 80.0, 110.0, 140.0, 0.92, 24.0]],
                                    dtype=np.float32,
                                )
                        elif cam_tag == 3:
                            # cam_b: owner returns on step 3 so warning timer resets -> NO alert
                            if step in (0, 3):
                                arr = np.array(
                                    [
                                        [110.0, 40.0, 170.0, 180.0, 0.95, 0.0],
                                        [150.0, 80.0, 200.0, 140.0, 0.92, 24.0],
                                    ],
                                    dtype=np.float32,
                                )
                            else:
                                arr = np.array(
                                    [[150.0, 80.0, 200.0, 140.0, 0.92, 24.0]],
                                    dtype=np.float32,
                                )
                        else:
                            # cam_c: owner present on step 0, absent on steps 1..5 -> ABANDONED
                            if step == 0:
                                arr = np.array(
                                    [
                                        [200.0, 40.0, 260.0, 180.0, 0.95, 0.0],
                                        [230.0, 80.0, 280.0, 140.0, 0.92, 26.0],
                                    ],
                                    dtype=np.float32,
                                )
                            else:
                                arr = np.array(
                                    [[230.0, 80.0, 280.0, 140.0, 0.92, 26.0]],
                                    dtype=np.float32,
                                )

                        results.append(SimpleNamespace(boxes=Boxes(arr, frame.shape[:2])))
                    batch_turn_history.append(turns)
                    return results

            stdout_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _FakeYOLO):
                with contextlib.redirect_stdout(stdout_buf):
                    phase1_main.main(
                        [
                            "--sources",
                            vid_a,
                            vid_b,
                            vid_c,
                            "--camera-ids",
                            "cam_a",
                            "cam_b",
                            "cam_c",
                            "--max-batch-size",
                            "2",
                            "--abandoned-seconds",
                            "0.3",
                            "--alerts-dir",
                            alerts_dir,
                            "--headless",
                        ]
                    )

            output = stdout_buf.getvalue()
            self.assertEqual(batch_sizes, [2] * 9)
            self.assertEqual(
                batch_turn_history,
                [[1, 3], [2, 1], [3, 2]] * 3,
            )
            self.assertEqual(cam_steps, {1: 6, 2: 6, 3: 6})
            self.assertIn("Average batch size      : 2.00", output)
            self.assertIn(
                "Batch cap / skips       : cap=2 | skipped_due_to_cap=9 turn(s) across 9 capped tick(s)",
                output,
            )
            self.assertIn("[cam_a] read=6, inferred=6, skipped_cap=3", output)
            self.assertIn("[cam_b] read=6, inferred=6, skipped_cap=3", output)
            self.assertIn("[cam_c] read=6, inferred=6, skipped_cap=3", output)

            # Only cam_a and cam_c should alert; cam_b stays guarded/reset.
            self.assertEqual(glob.glob(os.path.join(alerts_dir, "*.tmp")), [])
            meta_files = sorted(glob.glob(os.path.join(alerts_dir, "alert_*_metadata_*.json")))
            self.assertEqual(len(meta_files), 2)

            loaded_by_cam = {}
            for path in meta_files:
                with open(path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                loaded_by_cam[meta["camera_id"]] = meta
                self.assertTrue(meta["event_id"].startswith(f"{meta['camera_id']}_"))
                self.assertEqual(meta["status"], "pending_vlm_review")
                self.assertTrue(os.path.isfile(meta["item_crop_path"]))
                # Verify isolated BYTETracker started IDs identically on each stream (owner=1, bag=2).
                self.assertEqual(meta["owner_id"], 1)
                self.assertEqual(meta["bag_id"], 2)

            self.assertEqual(set(loaded_by_cam.keys()), {"cam_a", "cam_c"})

    def test_max_batch_size_one_stride_and_staggered_eof(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_short = os.path.join(tmp_dir, "short.avi")
            vid_long = os.path.join(tmp_dir, "long.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")

            _write_tagged_video(vid_short, num_frames=4, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_long, num_frames=8, cam_tag=2, fps=10.0)

            batch_sizes: list[int] = []
            turn_tags: list[int] = []

            class _FakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    batch_sizes.append(len(frames))
                    results = []
                    for frame in frames:
                        turn_tags.append(_decode_cam_tag(frame))
                        empty = np.zeros((0, 6), dtype=np.float32)
                        results.append(SimpleNamespace(boxes=Boxes(empty, frame.shape[:2])))
                    return results

            stdout_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _FakeYOLO):
                with contextlib.redirect_stdout(stdout_buf):
                    phase1_main.main(
                        [
                            "--sources",
                            vid_short,
                            vid_long,
                            "--camera-ids",
                            "cam_short",
                            "cam_long",
                            "--frame-stride",
                            "2",
                            "--max-batch-size",
                            "1",
                            "--alerts-dir",
                            alerts_dir,
                            "--headless",
                        ]
                    )

            output = stdout_buf.getvalue()
            self.assertEqual(batch_sizes, [1, 1, 1, 1, 1, 1])
            self.assertEqual(turn_tags, [1, 2, 1, 2, 2, 2])
            self.assertIn("Average batch size      : 1.00", output)
            self.assertIn(
                "Batch cap / skips       : cap=1 | skipped_due_to_cap=1 turn(s) across 1 capped tick(s)",
                output,
            )
            self.assertIn("[cam_short] read=4, inferred=2, skipped_cap=0", output)
            self.assertIn("[cam_long] read=8, inferred=4, skipped_cap=1", output)

    def test_pacing_headroom_and_queue_pressure_warning_non_blocking(self) -> None:
        # Unit checks on compute_tick_sleep_seconds helper.
        self.assertEqual(phase1_main.compute_tick_sleep_seconds(0.01, 0.01), (0.0, 0.0))
        sleep_fps, budget_fps = phase1_main.compute_tick_sleep_seconds(
            work_sec=0.02,
            elapsed_sec=0.02,
            target_fps=10.0,
        )
        self.assertAlmostEqual(budget_fps, 0.1)
        self.assertAlmostEqual(sleep_fps, 0.08)

        sleep_headroom, budget_headroom = phase1_main.compute_tick_sleep_seconds(
            work_sec=0.03,
            elapsed_sec=0.03,
            compute_headroom=0.25,
        )
        self.assertEqual(budget_headroom, 0.0)
        self.assertAlmostEqual(sleep_headroom, 0.01)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_a = os.path.join(tmp_dir, "cam_a.avi")
            vid_b = os.path.join(tmp_dir, "cam_b.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")
            os.makedirs(alerts_dir, exist_ok=True)

            # Seed 1 pre-existing pending alert so new alerts immediately push past threshold=1.
            seed_meta = os.path.join(alerts_dir, "alert_seed_20261206_000001_metadata_99.json")
            with open(seed_meta, "w", encoding="utf-8") as f:
                json.dump({"camera_id": "seed", "status": "pending_vlm_review"}, f)

            _write_tagged_video(vid_a, num_frames=4, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_b, num_frames=4, cam_tag=2, fps=10.0)

            cam_steps = {1: 0, 2: 0}

            class _FakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    results = []
                    for frame in frames:
                        cam_tag = _decode_cam_tag(frame)
                        step = cam_steps[cam_tag]
                        cam_steps[cam_tag] += 1
                        if step == 0:
                            arr = np.array(
                                [
                                    [30.0, 40.0, 90.0, 180.0, 0.95, 0.0],
                                    [70.0, 80.0, 120.0, 140.0, 0.92, 24.0],
                                ],
                                dtype=np.float32,
                            )
                        else:
                            arr = np.array(
                                [[70.0, 80.0, 120.0, 140.0, 0.92, 24.0]],
                                dtype=np.float32,
                            )
                        results.append(SimpleNamespace(boxes=Boxes(arr, frame.shape[:2])))
                    return results

            sleep_calls: list[float] = []
            stdout_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _FakeYOLO):
                with mock.patch.object(
                    phase1_main.time, "sleep", side_effect=lambda s: sleep_calls.append(s)
                ):
                    with contextlib.redirect_stdout(stdout_buf):
                        phase1_main.main(
                            [
                                "--sources",
                                vid_a,
                                vid_b,
                                "--camera-ids",
                                "cam_a",
                                "cam_b",
                                "--abandoned-seconds",
                                "0.2",
                                "--min-tick-ms",
                                "30",
                                "--compute-headroom",
                                "0.25",
                                "--pending-alert-warn-threshold",
                                "1",
                                "--alerts-dir",
                                alerts_dir,
                                "--headless",
                            ]
                        )

            output = stdout_buf.getvalue()
            self.assertEqual(len(sleep_calls), 4)
            for s in sleep_calls:
                self.assertGreater(s, 0.0)
            self.assertIn("Pacing / headroom       : budget>=30.00ms + 25% headroom", output)
            self.assertIn("paced_ticks=4", output)
            self.assertIn("[WARN][QUEUE] Pending VLM review alerts", output)
            self.assertIn(
                "Alert queue pressure    : threshold=1 | max_pending=3 | warnings=2",
                output,
            )

            # Both new alerts must still be written cleanly without blocking.
            self.assertEqual(glob.glob(os.path.join(alerts_dir, "*.tmp")), [])
            meta_files = sorted(glob.glob(os.path.join(alerts_dir, "alert_*_metadata_*.json")))
            self.assertEqual(len(meta_files), 3)

    def test_multistream_staggered_eof_four_streams_batch_cap_two(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_1 = os.path.join(tmp_dir, "cam_1.avi")
            vid_2 = os.path.join(tmp_dir, "cam_2.avi")
            vid_3 = os.path.join(tmp_dir, "cam_3.avi")
            vid_4 = os.path.join(tmp_dir, "cam_4.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")

            _write_tagged_video(vid_1, num_frames=2, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_2, num_frames=4, cam_tag=2, fps=10.0)
            _write_tagged_video(vid_3, num_frames=6, cam_tag=3, fps=10.0)
            _write_tagged_video(vid_4, num_frames=6, cam_tag=4, fps=10.0)

            batch_sizes: list[int] = []
            turn_history: list[list[int]] = []

            class _FakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    batch_sizes.append(len(frames))
                    turns = [_decode_cam_tag(frame) for frame in frames]
                    turn_history.append(turns)
                    empty = np.zeros((0, 6), dtype=np.float32)
                    return [
                        SimpleNamespace(boxes=Boxes(empty, frame.shape[:2])) for frame in frames
                    ]

            stdout_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _FakeYOLO):
                with contextlib.redirect_stdout(stdout_buf):
                    phase1_main.main(
                        [
                            "--sources",
                            vid_1,
                            vid_2,
                            vid_3,
                            vid_4,
                            "--camera-ids",
                            "cam_1",
                            "cam_2",
                            "cam_3",
                            "cam_4",
                            "--max-batch-size",
                            "2",
                            "--alerts-dir",
                            alerts_dir,
                            "--headless",
                        ]
                    )

            output = stdout_buf.getvalue()
            self.assertEqual(batch_sizes, [2] * 9)
            self.assertEqual(
                turn_history,
                [
                    [1, 2],
                    [3, 4],
                    [1, 2],
                    [3, 4],
                    [2, 3],
                    [4, 2],
                    [3, 4],
                    [3, 4],
                    [3, 4],
                ],
            )
            self.assertIn("Average batch size      : 2.00", output)
            self.assertIn("[cam_1] read=2, inferred=2,", output)
            self.assertIn("[cam_2] read=4, inferred=4,", output)
            self.assertIn("[cam_3] read=6, inferred=6,", output)
            self.assertIn("[cam_4] read=6, inferred=6,", output)

    def test_pacing_overrun_and_target_fps_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_a = os.path.join(tmp_dir, "cam_a.avi")
            vid_b = os.path.join(tmp_dir, "cam_b.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")
            _write_tagged_video(vid_a, num_frames=3, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_b, num_frames=3, cam_tag=2, fps=10.0)

            class _SlowFakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    # Exceed 10ms budget (100 FPS) deterministically without touching time.sleep.
                    deadline = time.perf_counter() + 0.025
                    while time.perf_counter() < deadline:
                        pass
                    empty = np.zeros((0, 6), dtype=np.float32)
                    return [
                        SimpleNamespace(boxes=Boxes(empty, frame.shape[:2])) for frame in frames
                    ]

            overrun_sleeps: list[float] = []
            overrun_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _SlowFakeYOLO):
                with mock.patch.object(
                    phase1_main.time, "sleep", side_effect=lambda s: overrun_sleeps.append(s)
                ):
                    with contextlib.redirect_stdout(overrun_buf):
                        phase1_main.main(
                            [
                                "--sources",
                                vid_a,
                                vid_b,
                                "--camera-ids",
                                "cam_a",
                                "cam_b",
                                "--target-fps",
                                "100",
                                "--alerts-dir",
                                alerts_dir,
                                "--headless",
                            ]
                        )

            overrun_output = overrun_buf.getvalue()
            self.assertEqual(overrun_sleeps, [])
            self.assertIn("budget>=10.00ms", overrun_output)
            self.assertIn("slept=0.000s (0.0% idle)", overrun_output)
            self.assertIn("paced_ticks=0 | overruns=3", overrun_output)

            # Fast predict with --target-fps 10 (100ms budget) should pace all 3 inference ticks.
            class _FastFakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    empty = np.zeros((0, 6), dtype=np.float32)
                    return [
                        SimpleNamespace(boxes=Boxes(empty, frame.shape[:2])) for frame in frames
                    ]

            paced_sleeps: list[float] = []
            paced_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _FastFakeYOLO):
                with mock.patch.object(
                    phase1_main.time, "sleep", side_effect=lambda s: paced_sleeps.append(s)
                ):
                    with contextlib.redirect_stdout(paced_buf):
                        phase1_main.main(
                            [
                                "--sources",
                                vid_a,
                                vid_b,
                                "--camera-ids",
                                "cam_a",
                                "cam_b",
                                "--target-fps",
                                "10",
                                "--alerts-dir",
                                alerts_dir,
                                "--headless",
                            ]
                        )

            paced_output = paced_buf.getvalue()
            self.assertEqual(len(paced_sleeps), 3)
            for s in paced_sleeps:
                self.assertGreater(s, 0.0)
                self.assertLessEqual(s, 0.1)
            self.assertIn("budget>=100.00ms", paced_output)
            self.assertIn("paced_ticks=3 | overruns=0", paced_output)

    def test_pacing_with_frame_stride_skips_sleep_on_empty_grab_ticks(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_a = os.path.join(tmp_dir, "cam_a.avi")
            vid_b = os.path.join(tmp_dir, "cam_b.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")
            _write_tagged_video(vid_a, num_frames=6, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_b, num_frames=6, cam_tag=2, fps=10.0)

            class _FakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    empty = np.zeros((0, 6), dtype=np.float32)
                    return [
                        SimpleNamespace(boxes=Boxes(empty, frame.shape[:2])) for frame in frames
                    ]

            sleep_calls: list[float] = []
            stdout_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _FakeYOLO):
                with mock.patch.object(
                    phase1_main.time, "sleep", side_effect=lambda s: sleep_calls.append(s)
                ):
                    with contextlib.redirect_stdout(stdout_buf):
                        phase1_main.main(
                            [
                                "--sources",
                                vid_a,
                                vid_b,
                                "--camera-ids",
                                "cam_a",
                                "cam_b",
                                "--frame-stride",
                                "3",
                                "--min-tick-ms",
                                "40",
                                "--alerts-dir",
                                alerts_dir,
                                "--headless",
                            ]
                        )

            output = stdout_buf.getvalue()
            # 6 frames at stride=3 -> 2 inference ticks (frames 0 and 3) and 4 grab-only ticks.
            self.assertEqual(len(sleep_calls), 2)
            self.assertIn("Total frames read       : 12", output)
            self.assertIn("Total frames inferred   : 4 (across 2 batch(es))", output)
            self.assertIn("paced_ticks=2 | overruns=0", output)

    def test_zero_frame_immediate_eof_telemetry_safe(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_a = os.path.join(tmp_dir, "cam_a.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")
            _write_tagged_video(vid_a, num_frames=4, cam_tag=1, fps=10.0)

            class _NeverCalledYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    raise AssertionError("predict must not be called when 0 frames are read")

            stdout_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _NeverCalledYOLO):
                with contextlib.redirect_stdout(stdout_buf):
                    phase1_main.main(
                        [
                            vid_a,
                            "--start-frame",
                            "4",
                            "--end-frame",
                            "6",
                            "--max-batch-size",
                            "2",
                            "--target-fps",
                            "10",
                            "--pending-alert-warn-threshold",
                            "1",
                            "--alerts-dir",
                            alerts_dir,
                            "--headless",
                        ]
                    )

            output = stdout_buf.getvalue()
            self.assertIn("Total frames read       : 0", output)
            self.assertIn("Total frames inferred   : 0 (across 0 batch(es))", output)
            self.assertIn("Average batch size      : 0.00", output)
            self.assertIn("paced_ticks=0 | overruns=0", output)

    def test_empty_detections_and_batch_length_mismatch_guard(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_a = os.path.join(tmp_dir, "cam_a.avi")
            vid_b = os.path.join(tmp_dir, "cam_b.avi")
            vid_c = os.path.join(tmp_dir, "cam_c.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")
            _write_tagged_video(vid_a, num_frames=3, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_b, num_frames=3, cam_tag=2, fps=10.0)
            _write_tagged_video(vid_c, num_frames=3, cam_tag=3, fps=10.0)

            class _EmptyDetectionsYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    out = []
                    for idx, frame in enumerate(frames):
                        if idx % 2 == 0:
                            out.append(SimpleNamespace(boxes=None))
                        else:
                            empty = np.zeros((0, 6), dtype=np.float32)
                            out.append(SimpleNamespace(boxes=Boxes(empty, frame.shape[:2])))
                    return out

            stdout_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _EmptyDetectionsYOLO):
                with contextlib.redirect_stdout(stdout_buf):
                    phase1_main.main(
                        [
                            "--sources",
                            vid_a,
                            vid_b,
                            vid_c,
                            "--camera-ids",
                            "cam_a",
                            "cam_b",
                            "cam_c",
                            "--max-batch-size",
                            "2",
                            "--alerts-dir",
                            alerts_dir,
                            "--headless",
                        ]
                    )

            self.assertIn("Total alerts triggered  : 0", stdout_buf.getvalue())

            class _ShortResultYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    empty = np.zeros((0, 6), dtype=np.float32)
                    # Intentionally drop one result when batch has >= 2 frames.
                    return [SimpleNamespace(boxes=Boxes(empty, frames[0].shape[:2]))]

            with mock.patch.object(phase1_main, "YOLO", _ShortResultYOLO):
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, "batch length mismatch"):
                        phase1_main.main(
                            [
                                "--sources",
                                vid_a,
                                vid_b,
                                "--camera-ids",
                                "cam_a",
                                "cam_b",
                                "--alerts-dir",
                                alerts_dir,
                                "--headless",
                            ]
                        )

    def test_queue_pressure_resilient_to_missing_dir_tmp_and_corrupted_files(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            missing_dir = os.path.join(tmp_dir, "does_not_exist")
            self.assertEqual(phase1_main.count_pending_vlm_alerts(missing_dir), 0)
            self.assertEqual(phase1_main.check_alert_queue_pressure(missing_dir, 1), (0, False))

            # Include glob special brackets in directory name to verify glob.escape handling.
            alerts_dir = os.path.join(tmp_dir, "alerts_[queue]")
            os.makedirs(alerts_dir, exist_ok=True)

            # 2 valid pending_vlm_review files
            for idx in (1, 2):
                with open(
                    os.path.join(alerts_dir, f"alert_cam1_20261206_00000{idx}_metadata_{idx}.json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump({"status": "pending_vlm_review"}, f)

            # 1 already completed file
            with open(
                os.path.join(alerts_dir, "alert_cam1_20261206_000003_metadata_3.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump({"status": "vlm_completed"}, f)

            # 1 partial .tmp file (must be ignored)
            with open(
                os.path.join(alerts_dir, "alert_cam1_20261206_000004_metadata_4.json.tmp"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump({"status": "pending_vlm_review"}, f)

            # 1 non-dict JSON list
            with open(
                os.path.join(alerts_dir, "alert_cam1_20261206_000005_metadata_5.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(["not", "a", "dict"], f)

            # 1 malformed JSON file
            with open(
                os.path.join(alerts_dir, "alert_cam1_20261206_000006_metadata_6.json"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write("{corrupted json")

            # 1 invalid UTF-8 binary file
            with open(
                os.path.join(alerts_dir, "alert_cam1_20261206_000007_metadata_7.json"),
                "wb",
            ) as f:
                f.write(b"\xff\xfe\x00\x80invalid_utf8")

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                pending_count, warned = phase1_main.check_alert_queue_pressure(alerts_dir, 1)

            self.assertEqual(pending_count, 2)
            self.assertTrue(warned)
            self.assertIn("[WARN][QUEUE]", stdout_buf.getvalue())

    def test_nan_inf_cli_validation_and_headroom_helper_bounds(self) -> None:
        invalid_float_invocations = [
            ["sample2.mp4", "--target-fps", "nan"],
            ["sample2.mp4", "--target-fps", "inf"],
            ["sample2.mp4", "--target-fps", "-inf"],
            ["sample2.mp4", "--min-tick-ms", "nan"],
            ["sample2.mp4", "--min-tick-ms", "inf"],
            ["sample2.mp4", "--compute-headroom", "nan"],
            ["sample2.mp4", "--compute-headroom", "inf"],
            ["sample2.mp4", "--abandoned-seconds", "nan"],
            ["sample2.mp4", "--abandoned-seconds", "inf"],
        ]
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in invalid_float_invocations:
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit):
                        phase1_main.parse_args(argv)

        for bad_headroom in (-0.1, 1.0, 1.5, float("nan"), float("inf")):
            with self.subTest(bad_headroom=bad_headroom):
                with self.assertRaises(ValueError):
                    phase1_main.compute_tick_sleep_seconds(
                        0.01, 0.01, compute_headroom=bad_headroom
                    )
        with self.assertRaises(ValueError):
            phase1_main.compute_tick_sleep_seconds(0.01, 0.01, min_tick_ms=-1.0)
        with self.assertRaises(ValueError):
            phase1_main.compute_tick_sleep_seconds(0.01, 0.01, target_fps=0.0)

    def test_backward_compatible_uncapped_single_and_large_cap_multistream(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_a = os.path.join(tmp_dir, "cam_a.avi")
            vid_b = os.path.join(tmp_dir, "cam_b.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")
            _write_tagged_video(vid_a, num_frames=4, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_b, num_frames=4, cam_tag=2, fps=10.0)

            batch_sizes: list[int] = []

            class _FakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    batch_sizes.append(len(frames))
                    empty = np.zeros((0, 6), dtype=np.float32)
                    return [
                        SimpleNamespace(boxes=Boxes(empty, frame.shape[:2])) for frame in frames
                    ]

            # Single-stream default invocation (no Stage 1 flags).
            single_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _FakeYOLO):
                with contextlib.redirect_stdout(single_buf):
                    phase1_main.main([vid_a, "--alerts-dir", alerts_dir, "--headless"])

            single_out = single_buf.getvalue()
            self.assertEqual(batch_sizes, [1, 1, 1, 1])
            self.assertIn("Average batch size      : 1.00", single_out)
            self.assertIn(
                "Batch cap / skips       : cap=unlimited | skipped_due_to_cap=0 turn(s) across 0 capped tick(s)",
                single_out,
            )
            self.assertIn("Pacing / headroom       : off (unthrottled)", single_out)

            # Multi-stream with --max-batch-size larger than stream count.
            batch_sizes.clear()
            multi_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _FakeYOLO):
                with contextlib.redirect_stdout(multi_buf):
                    phase1_main.main(
                        [
                            "--sources",
                            vid_a,
                            vid_b,
                            "--camera-ids",
                            "cam_a",
                            "cam_b",
                            "--max-batch-size",
                            "5",
                            "--alerts-dir",
                            alerts_dir,
                            "--headless",
                        ]
                    )

            multi_out = multi_buf.getvalue()
            self.assertEqual(batch_sizes, [2, 2, 2, 2])
            self.assertIn("Average batch size      : 2.00", multi_out)
            self.assertIn(
                "Batch cap / skips       : cap=5 | skipped_due_to_cap=0 turn(s) across 0 capped tick(s)",
                multi_out,
            )
            self.assertIn("Pacing / headroom       : off (unthrottled)", multi_out)

    def test_stage2_cli_defaults_and_validation(self) -> None:
        defaults = phase1_main.parse_args(["sample2.mp4"])
        self.assertFalse(defaults.dynamic_load_balance)
        self.assertEqual(defaults.max_frame_stride, 6)
        self.assertEqual(defaults.alert_backlog_threshold, 15)

        configured = phase1_main.parse_args(
            [
                "--sources",
                "a.mp4",
                "b.mp4",
                "--camera-ids",
                "cam_a",
                "cam_b",
                "--frame-stride",
                "2",
                "--max-frame-stride",
                "5",
                "--alert-backlog-threshold",
                "8",
                "--dynamic-load-balance",
                "--headless",
            ]
        )
        self.assertTrue(configured.dynamic_load_balance)
        self.assertEqual(configured.frame_stride, 2)
        self.assertEqual(configured.max_frame_stride, 5)
        self.assertEqual(configured.alert_backlog_threshold, 8)

        invalid_invocations = [
            ["sample2.mp4", "--max-frame-stride", "0"],
            ["sample2.mp4", "--frame-stride", "4", "--max-frame-stride", "3"],
            ["sample2.mp4", "--alert-backlog-threshold", "-1"],
        ]
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in invalid_invocations:
                with self.subTest(argv=argv):
                    with self.assertRaises(SystemExit):
                        phase1_main.parse_args(argv)

    def test_dynamic_load_balancer_latency_hysteresis_and_fsm_rescaling(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_a = os.path.join(tmp_dir, "cam_a.avi")
            _write_tagged_video(vid_a, num_frames=4, cam_tag=1, fps=30.0)
            tracker_cfg = phase1_main.load_tracker_config(
                phase1_main._resolve_project_asset("custom_bytetrack.yaml")
            )
            stream_a = phase1_main.init_camera_stream(
                source=vid_a,
                camera_id="cam_a",
                tracker_cfg=tracker_cfg,
                frame_stride=1,
                start_frame=0,
                abandoned_seconds=2.0,
            )
            self.assertIsNotNone(stream_a)
            try:
                # 30 fps * 2.0s = 60 frames initially at stride=1.
                self.assertEqual(stream_a.effective_fps, 30.0)
                self.assertEqual(stream_a.fsm.abandoned_frame_limit, 60)
                self.assertEqual(stream_a.tracker.max_frames_lost, 45)

                # Put a tracked bag halfway through WARNING (30 frames = 1.0s elapsed).
                bag = SimpleNamespace(
                    id=SimpleNamespace(item=lambda: 1),
                    xyxy=np.array([[10.0, 10.0, 50.0, 50.0]]),
                )
                owner = SimpleNamespace(
                    id=SimpleNamespace(item=lambda: 10),
                    xyxy=np.array([[15.0, 10.0, 55.0, 60.0]]),
                )
                far_owner = SimpleNamespace(
                    id=SimpleNamespace(item=lambda: 10),
                    xyxy=np.array([[250.0, 10.0, 290.0, 60.0]]),
                )
                stream_a.fsm.update([bag], [owner])
                stream_a.fsm.update([bag], [far_owner])
                for _ in range(30):
                    stream_a.fsm.update([bag], [far_owner])
                self.assertEqual(stream_a.fsm.bag_memory[1]["state"], "WARNING")
                self.assertEqual(stream_a.fsm.bag_memory[1]["frames_alone"], 30)

                balancer = phase1_main.DynamicLoadBalancer(
                    base_frame_stride=1,
                    max_frame_stride=3,
                    base_max_batch_size=0,
                    alerts_dir=tmp_dir,
                    alert_backlog_threshold=15,
                    target_fps=20.0,  # 50ms budget; underload < 32.5ms
                )
                self.assertAlmostEqual(balancer.step_budget_ms, 50.0)

                # Single overload spike followed by healthy latency must NOT trigger adaptation.
                with contextlib.redirect_stdout(io.StringIO()):
                    balancer.record_step(150.0, [stream_a])
                    balancer.record_step(40.0, [stream_a])
                    balancer.record_step(40.0, [stream_a])
                    balancer.record_step(40.0, [stream_a])
                self.assertEqual(balancer.active_stride, 1)
                self.assertEqual(balancer.stride_adaptations, 0)

                # Sustained high latency (80ms > 50ms) scales stride 1 -> 2 -> 3 (capped at 3).
                with contextlib.redirect_stdout(io.StringIO()):
                    for _ in range(12):
                        balancer.record_step(80.0, [stream_a])
                self.assertEqual(balancer.active_stride, 3)
                self.assertEqual(balancer.min_stride, 1)
                self.assertEqual(balancer.max_stride, 3)
                self.assertEqual(balancer.stride_adaptations, 2)
                self.assertAlmostEqual(stream_a.effective_fps, 10.0)
                self.assertEqual(stream_a.fsm.abandoned_frame_limit, 20)
                self.assertEqual(stream_a.tracker.max_frames_lost, 15)
                # 1.0s already elapsed (30 frames @ 30fps -> 10 frames @ 10fps); 10 more frames hits 2.0s.
                self.assertEqual(stream_a.fsm.bag_memory[1]["frames_alone"], 10)
                self.assertEqual(stream_a.fsm.bag_memory[1]["state"], "WARNING")
                for _ in range(9):
                    mem = stream_a.fsm.update([bag], [far_owner])
                    self.assertEqual(mem[1]["state"], "WARNING")
                mem = stream_a.fsm.update([bag], [far_owner])
                self.assertEqual(mem[1]["state"], "ABANDONED")
                self.assertEqual(mem[1]["frames_alone"], 20)

                # Sustained low latency (10ms < 32.5ms) scales stride back down 3 -> 2 -> 1.
                with contextlib.redirect_stdout(io.StringIO()):
                    for _ in range(16):
                        balancer.record_step(10.0, [stream_a])
                self.assertEqual(balancer.active_stride, 1)
                self.assertEqual(balancer.stride_adaptations, 4)
                self.assertAlmostEqual(stream_a.effective_fps, 30.0)
                self.assertEqual(stream_a.fsm.abandoned_frame_limit, 60)
                self.assertEqual(stream_a.tracker.max_frames_lost, 45)
            finally:
                stream_a.cap.release()

    def test_dynamic_load_balance_high_then_low_latency_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_a = os.path.join(tmp_dir, "cam_a.avi")
            vid_b = os.path.join(tmp_dir, "cam_b.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")
            _write_tagged_video(vid_a, num_frames=54, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_b, num_frames=54, cam_tag=2, fps=10.0)

            call_counter = {"n": 0}
            seen_strides: list[int] = []

            class _AdaptiveLatencyFakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    call_counter["n"] += 1
                    # First 10 inference steps exceed 10ms budget (20ms); remaining steps are fast (~0ms).
                    if call_counter["n"] <= 10:
                        deadline = time.perf_counter() + 0.020
                        while time.perf_counter() < deadline:
                            pass
                    empty = np.zeros((0, 6), dtype=np.float32)
                    return [
                        SimpleNamespace(boxes=Boxes(empty, frame.shape[:2])) for frame in frames
                    ]

            orig_collect = phase1_main.collect_tick_batch

            def _spy_collect(*args, **kwargs):
                seen_strides.append(kwargs["frame_stride"])
                return orig_collect(*args, **kwargs)

            stdout_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _AdaptiveLatencyFakeYOLO):
                with mock.patch.object(phase1_main, "collect_tick_batch", side_effect=_spy_collect):
                    with mock.patch.object(phase1_main.time, "sleep"):
                        with contextlib.redirect_stdout(stdout_buf):
                            phase1_main.main(
                                [
                                    "--sources",
                                    vid_a,
                                    vid_b,
                                    "--camera-ids",
                                    "cam_a",
                                    "cam_b",
                                    "--frame-stride",
                                    "1",
                                    "--max-frame-stride",
                                    "3",
                                    "--target-fps",
                                    "100",
                                    "--abandoned-seconds",
                                    "1.0",
                                    "--dynamic-load-balance",
                                    "--alerts-dir",
                                    alerts_dir,
                                    "--headless",
                                ]
                            )

            output = stdout_buf.getvalue()
            # Stride must climb from 1 up to max_frame_stride=3 during overload, then return to 1.
            self.assertEqual(seen_strides[0], 1)
            self.assertEqual(max(seen_strides), 3)
            self.assertEqual(seen_strides[-1], 1)
            self.assertIn("[DYN-LB] Stride adapted 1 -> 2 (reason=overload", output)
            self.assertIn("cam_a=5.00fps(limit=5), cam_b=5.00fps(limit=5)", output)
            self.assertIn("[DYN-LB] Stride adapted 2 -> 3 (reason=overload", output)
            self.assertIn("cam_a=3.33fps(limit=3), cam_b=3.33fps(limit=3)", output)
            self.assertIn("[DYN-LB] Stride adapted 3 -> 2 (reason=underutilized", output)
            self.assertIn("[DYN-LB] Stride adapted 2 -> 1 (reason=underutilized", output)
            self.assertIn("cam_a=10.00fps(limit=10), cam_b=10.00fps(limit=10)", output)
            self.assertIn("Step latency (ms)       : p95=", output)
            self.assertIn("stride(min/max/final)=1/3/1", output)
            self.assertIn("adaptations=4 (stride=4, batch=0)", output)
            self.assertIn("effective_fps=10.00", output)
            self.assertAlmostEqual(
                phase1_main.compute_step_budget_ms(),
                phase1_main.DEFAULT_STEP_BUDGET_MS,
            )

    def test_dynamic_load_balance_queue_backlog_throttles_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            vid_a = os.path.join(tmp_dir, "cam_a.avi")
            vid_b = os.path.join(tmp_dir, "cam_b.avi")
            vid_c = os.path.join(tmp_dir, "cam_c.avi")
            alerts_dir = os.path.join(tmp_dir, "alerts")
            os.makedirs(alerts_dir, exist_ok=True)

            _write_tagged_video(vid_a, num_frames=4, cam_tag=1, fps=10.0)
            _write_tagged_video(vid_b, num_frames=4, cam_tag=3, fps=10.0)
            _write_tagged_video(vid_c, num_frames=4, cam_tag=2, fps=10.0)

            # Pre-seed 4 pending VLM alerts exceeding threshold=2.
            seeded_paths: list[str] = []
            for idx in range(1, 5):
                p = os.path.join(alerts_dir, f"alert_seed_20261207_00000{idx}_metadata_{idx}.json")
                with open(p, "w", encoding="utf-8") as f:
                    json.dump({"camera_id": "seed", "status": "pending_vlm_review"}, f)
                seeded_paths.append(p)

            batch_sizes: list[int] = []
            turn_history: list[list[int]] = []
            call_count = {"n": 0}

            class _FakeYOLO:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, frames, **kwargs):
                    call_count["n"] += 1
                    batch_sizes.append(len(frames))
                    turns = [_decode_cam_tag(frame) for frame in frames]
                    turn_history.append(turns)

                    # Simulate VLM worker draining the alert queue after 3 throttled ticks.
                    if call_count["n"] == 3:
                        for p in seeded_paths:
                            with open(p, "w", encoding="utf-8") as f:
                                json.dump({"camera_id": "seed", "status": "vlm_completed"}, f)

                    empty = np.zeros((0, 6), dtype=np.float32)
                    return [
                        SimpleNamespace(boxes=Boxes(empty, frame.shape[:2])) for frame in frames
                    ]

            stdout_buf = io.StringIO()
            with mock.patch.object(phase1_main, "YOLO", _FakeYOLO):
                with contextlib.redirect_stdout(stdout_buf):
                    phase1_main.main(
                        [
                            "--sources",
                            vid_a,
                            vid_b,
                            vid_c,
                            "--camera-ids",
                            "cam_a",
                            "cam_b",
                            "cam_c",
                            "--max-batch-size",
                            "0",
                            "--alert-backlog-threshold",
                            "2",
                            "--dynamic-load-balance",
                            "--alerts-dir",
                            alerts_dir,
                            "--headless",
                        ]
                    )

            output = stdout_buf.getvalue()
            # Ticks 1..4 run throttled at cap=1 in fair round-robin order ([1], [3], [2], [1]);
            # at end of step 4, queue check observes drained backlog and restores unlimited batching.
            self.assertEqual(batch_sizes[:4], [1, 1, 1, 1])
            self.assertEqual(turn_history[:4], [[1], [3], [2], [1]])
            self.assertEqual(max(batch_sizes[4:]), 3)
            self.assertIn(
                "[DYN-LB] Batch cap throttled unlimited -> 1 (pending_alerts=4, threshold=2)",
                output,
            )
            self.assertIn(
                "[DYN-LB] Batch cap restored 1 -> unlimited (pending_alerts=0, threshold=2)",
                output,
            )
            self.assertIn("final_cap=unlimited", output)
            self.assertIn("adaptations=2 (stride=0, batch=2)", output)
            self.assertIn("max_pending=4", output)
            self.assertIn("[cam_a] read=4, inferred=4", output)
            self.assertIn("[cam_b] read=4, inferred=4", output)
            self.assertIn("[cam_c] read=4, inferred=4", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""
Isolated verification suite for ARGUS resource-optimization features across
main.py, phase2_vlm.py, and phase3_indexer.py. Uses temporary directories so
project/alerts and project/chroma_db remain completely untouched.
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import chromadb
import cv2
import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import main as phase1_main  # noqa: E402
import phase2_vlm  # noqa: E402
import phase3_indexer  # noqa: E402


class _ScalarValue:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class _DummyBox:
    def __init__(self, track_id, cls_id, xyxy):
        self.id = _ScalarValue(track_id) if track_id is not None else None
        self.cls = _ScalarValue(cls_id)
        self.xyxy = np.array([xyxy], dtype=float)


class ResourceOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.embedder = SentenceTransformer(phase3_indexer.EMBEDDING_MODEL_NAME)

    # ── Phase 1 tests ──────────────────────────────────────────────────────

    def test_main_cli_defaults_and_validation(self) -> None:
        defaults = phase1_main.parse_args(["sample2.mp4"])
        self.assertEqual(defaults.frame_stride, 1)
        self.assertEqual(defaults.imgsz, 640)
        self.assertEqual(defaults.resize_width, 0)
        self.assertAlmostEqual(defaults.new_track_thresh, 0.42)
        self.assertFalse(defaults.headless)
        self.assertEqual(defaults.alerts_dir, os.path.join(PROJECT_ROOT, "alerts"))

        custom = phase1_main.parse_args(
            ["clip.mp4", "--frame-stride", "3", "--imgsz", "416", "--resize-width", "480", "--new-track-thresh", "0.55", "--headless"]
        )
        self.assertEqual(custom.frame_stride, 3)
        self.assertEqual(custom.imgsz, 416)
        self.assertEqual(custom.resize_width, 480)
        self.assertAlmostEqual(custom.new_track_thresh, 0.55)
        self.assertTrue(custom.headless)

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                phase1_main.parse_args(["clip.mp4", "--frame-stride", "0"])
            with self.assertRaises(SystemExit):
                phase1_main.parse_args(["clip.mp4", "--imgsz", "0"])
            with self.assertRaises(SystemExit):
                phase1_main.parse_args(["clip.mp4", "--resize-width", "-10"])
            with self.assertRaises(SystemExit):
                phase1_main.parse_args(["clip.mp4", "--new-track-thresh", "0"])
            with self.assertRaises(SystemExit):
                phase1_main.parse_args(["clip.mp4", "--new-track-thresh", "1.2"])

    def test_tracker_config_thresholds_scaling_and_delayed_owner_grace(self) -> None:
        cfg = phase1_main.load_tracker_config(phase1_main._resolve_project_asset("custom_bytetrack.yaml"))
        self.assertAlmostEqual(cfg.new_track_thresh, 0.42)
        self.assertAlmostEqual(cfg.track_high_thresh, 0.42)
        self.assertAlmostEqual(cfg.track_low_thresh, 0.10)
        self.assertEqual(cfg.track_buffer, 45)

        cfg_s1 = phase1_main.build_stream_tracker_config(cfg, frame_stride=1)
        cfg_s3 = phase1_main.build_stream_tracker_config(cfg, frame_stride=3)
        cfg_s5 = phase1_main.build_stream_tracker_config(cfg, frame_stride=5, new_track_thresh=0.35)
        self.assertEqual(cfg_s1.track_buffer, 45)
        self.assertEqual(cfg_s3.track_buffer, 15)
        self.assertEqual(cfg_s5.track_buffer, 12)
        self.assertAlmostEqual(cfg_s5.new_track_thresh, 0.35)
        self.assertAlmostEqual(cfg_s5.track_high_thresh, 0.35)

        # Delayed initialization within 1.5x proximity_thresh binds owner during first few frames.
        fsm = phase1_main.AutoFindFSM(distance_threshold=100, abandoned_frame_limit=3, initial_owner_frames=3)
        bag = [_DummyBox(1, 24, [0, 0, 20, 20])]       # center (10, 10)
        owner_delayed = [_DummyBox(10, 0, [130, 0, 150, 20])]  # center (140, 10) -> dist 130 (< 150 = 1.5x)
        owner_gone = [_DummyBox(10, 0, [400, 0, 420, 20])]

        mem = fsm.update(bag, owner_delayed)
        self.assertEqual(mem[1]["owner_id"], 10)
        self.assertEqual(mem[1]["state"], "IN_TRANSIT")
        mem = fsm.update(bag, owner_gone)
        self.assertEqual(mem[1]["state"], "WARNING")
        for _ in range(3):
            mem = fsm.update(bag, owner_gone)
        self.assertEqual(mem[1]["state"], "ABANDONED")

        # Permanent unowned background object (> 1.5x away) stays UNVERIFIED with owner_id=None.
        fsm_unowned = phase1_main.AutoFindFSM(distance_threshold=100, abandoned_frame_limit=2, initial_owner_frames=3)
        far_stranger = [_DummyBox(20, 0, [200, 0, 220, 20])]  # center (210, 10) -> dist 200 (>= 150)
        for _ in range(6):
            umem = fsm_unowned.update([_DummyBox(2, 26, [0, 0, 20, 20])], far_stranger)
            self.assertIsNone(umem[2]["owner_id"])
            self.assertEqual(umem[2]["state"], "UNVERIFIED")

    def test_effective_fps_and_fsm_real_world_duration(self) -> None:
        self.assertAlmostEqual(phase1_main.compute_effective_fps(30.0, 3), 10.0)

        # Default signature remains 100% backward compatible.
        legacy_fsm = phase1_main.AutoFindFSM(distance_threshold=150, abandoned_frame_limit=10)
        self.assertEqual(legacy_fsm.abandoned_frame_limit, 10)
        self.assertEqual(legacy_fsm.max_missing_frames, 5)

        # With abandoned_seconds + effective_fps, 5s stays 5s regardless of stride.
        eff_fps_s3 = phase1_main.compute_effective_fps(30.0, 3)
        fsm_s3 = phase1_main.AutoFindFSM(
            distance_threshold=150,
            effective_fps=eff_fps_s3,
            source_fps=30.0,
            abandoned_seconds=5.0,
        )
        self.assertEqual(fsm_s3.abandoned_frame_limit, 50)
        self.assertAlmostEqual(fsm_s3.effective_fps, 10.0)

        # Simulate: bag with owner nearby (frame 0), then owner walks away (>150px) for 50 frames.
        bag = [_DummyBox(1, 24, [100, 100, 160, 160])]
        owner_near = [_DummyBox(10, 0, [110, 100, 170, 220])]
        owner_far = [_DummyBox(10, 0, [500, 100, 560, 220])]

        mem = fsm_s3.update(bag, owner_near)
        self.assertEqual(mem[1]["state"], "IN_TRANSIT")

        mem = fsm_s3.update(bag, owner_far)
        self.assertEqual(mem[1]["state"], "WARNING")
        self.assertEqual(mem[1]["frames_alone"], 0)

        for _ in range(49):
            mem = fsm_s3.update(bag, owner_far)
            self.assertEqual(mem[1]["state"], "WARNING")

        mem = fsm_s3.update(bag, owner_far)
        self.assertEqual(mem[1]["state"], "ABANDONED")
        self.assertEqual(mem[1]["frames_alone"], 50)

    def test_resize_width_keeps_crop_coordinates_aligned(self) -> None:
        # Build a 1280x720 frame with distinct blue bag region and green person region.
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[300:500, 800:1000] = (255, 0, 0)   # Bag at [800, 300, 1000, 500]
        frame[100:600, 100:300] = (0, 255, 0)    # Person at [100, 100, 300, 600]

        infer_frame, scale_x, scale_y = phase1_main.resize_frame_for_inference(frame, 640)
        self.assertEqual(infer_frame.shape, (360, 640, 3))
        self.assertAlmostEqual(scale_x, 2.0)
        self.assertAlmostEqual(scale_y, 2.0)

        # Detections produced in 640x360 inference space.
        raw_boxes = [
            _DummyBox(7, 24, [400.0, 150.0, 500.0, 250.0]),
            _DummyBox(2, 0, [50.0, 50.0, 150.0, 300.0]),
        ]
        rescaled = phase1_main.rescale_detections(raw_boxes, scale_x, scale_y)
        self.assertEqual(rescaled[0].xyxy[0].tolist(), [800.0, 300.0, 1000.0, 500.0])
        self.assertEqual(rescaled[1].xyxy[0].tolist(), [100.0, 100.0, 300.0, 600.0])

        bag_data = {"owner_id": 2, "bounding_box": tuple(rescaled[0].xyxy[0].tolist())}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            phase1_main.trigger_alert(
                frame,
                bag_id=7,
                bag_data=bag_data,
                detected_people=[rescaled[1]],
                alerts_dir=tmp_dir,
                camera_id="resize_test",
            )
            files = os.listdir(tmp_dir)
            meta_file = next(f for f in files if f.endswith("_metadata_7.json"))
            with open(os.path.join(tmp_dir, meta_file), "r", encoding="utf-8") as f:
                meta = json.load(f)

            item_crop = cv2.imread(meta["item_crop_path"])
            owner_crop = cv2.imread(meta["owner_crop_path"])
            self.assertEqual(item_crop.shape, (200, 200, 3))
            self.assertEqual(owner_crop.shape, (500, 200, 3))
            # Center pixel must reflect the original full-res painted regions.
            self.assertGreater(int(item_crop[100, 100, 0]), 240)
            self.assertGreater(int(owner_crop[250, 100, 1]), 240)

        # HUD renders optimization details cleanly.
        hud_frame = phase1_main.draw_hud(
            frame.copy(),
            camera_id="cam_test",
            actual_pos=30,
            total_frames=300,
            source_fps=30.0,
            frame_stride=3,
            imgsz=416,
            effective_fps=10.0,
            resize_width=640,
        )
        self.assertEqual(hud_frame.shape, frame.shape)

    # ── Phase 2 tests ──────────────────────────────────────────────────────

    def test_phase2_once_batching_and_atomic_writes(self) -> None:
        defaults = phase2_vlm.parse_args([])
        self.assertEqual(defaults.batch_size, 4)
        self.assertFalse(defaults.once)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            # Create 5 pending alerts + 1 already completed + 1 already indexed.
            pending_paths = []
            for idx in range(1, 6):
                crop_name = f"alert_cam1_20261206_12000{idx}_item_{idx}.jpg"
                crop_path = os.path.join(tmp_dir, crop_name)
                cv2.imwrite(crop_path, np.full((32, 32, 3), 120, dtype=np.uint8))

                meta_path = os.path.join(tmp_dir, f"alert_cam1_20261206_12000{idx}_metadata_{idx}.json")
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "camera_id": "cam1",
                            "timestamp": f"20261206_12000{idx}",
                            "bag_id": idx,
                            "owner_id": idx + 10,
                            "item_crop_path": crop_path,
                            "status": "pending_vlm_review",
                        },
                        f,
                    )
                pending_paths.append(meta_path)

            done_path = os.path.join(tmp_dir, "alert_cam1_20261206_120009_metadata_9.json")
            with open(done_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "camera_id": "cam1",
                        "timestamp": "20261206_120009",
                        "bag_id": 9,
                        "status": "vlm_completed",
                        "semantic_caption": "Already captioned bag.",
                    },
                    f,
                )

            call_counter = {"n": 0}

            def _fake_chat(**kwargs):
                call_counter["n"] += 1
                return {
                    "message": {
                        "content": f"Black backpack number {call_counter['n']} with straps. Visible on floor."
                    }
                }

            stdout_buf = io.StringIO()
            with mock.patch.object(phase2_vlm.ollama, "chat", side_effect=_fake_chat):
                with contextlib.redirect_stdout(stdout_buf):
                    phase2_vlm.main(["--once", "--batch-size", "2", "--alerts-dir", tmp_dir])

            output = stdout_buf.getvalue()
            self.assertEqual(call_counter["n"], 5)
            self.assertIn("[BATCH 1/3]", output)
            self.assertIn("[BATCH 2/3]", output)
            self.assertIn("[BATCH 3/3]", output)

            for meta_path in pending_paths:
                self.assertFalse(os.path.exists(meta_path + ".tmp"))
                with open(meta_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.assertEqual(data["status"], "vlm_completed")
                self.assertIn("semantic_caption", data)
                self.assertEqual(data["vlm_model"], phase2_vlm.MODEL_NAME)

            with open(done_path, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["semantic_caption"], "Already captioned bag.")

    def test_phase2_cli_subprocess_once_batch_size_2(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            alerts_dir = os.path.join(tmp_dir, "alerts")
            stub_dir = os.path.join(tmp_dir, "stubs")
            os.makedirs(alerts_dir, exist_ok=True)
            os.makedirs(stub_dir, exist_ok=True)

            # Stub ollama on PYTHONPATH so the real phase2_vlm.py CLI runs end-to-end offline.
            with open(os.path.join(stub_dir, "ollama.py"), "w", encoding="utf-8") as f:
                f.write(
                    "def chat(**kwargs):\n"
                    "    return {'message': {'content': 'Black backpack with two straps. Placed near bench.'}}\n"
                )

            for idx in range(1, 4):
                crop_path = os.path.join(alerts_dir, f"alert_cam1_20261206_13000{idx}_item_{idx}.jpg")
                cv2.imwrite(crop_path, np.full((24, 24, 3), 80, dtype=np.uint8))
                meta_path = os.path.join(alerts_dir, f"alert_cam1_20261206_13000{idx}_metadata_{idx}.json")
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "camera_id": "cam1",
                            "timestamp": f"20261206_13000{idx}",
                            "bag_id": idx,
                            "owner_id": 1,
                            "item_crop_path": crop_path,
                            "status": "pending_vlm_review",
                        },
                        f,
                    )

            env = os.environ.copy()
            env["PYTHONPATH"] = stub_dir + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(PROJECT_ROOT, "phase2_vlm.py"),
                    "--once",
                    "--batch-size",
                    "2",
                    "--alerts-dir",
                    alerts_dir,
                ],
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
                check=True,
            )
            self.assertIn("[BATCH 1/2]", proc.stdout)
            self.assertIn("[BATCH 2/2]", proc.stdout)
            self.assertIn("3 alert(s) processed", proc.stdout)

    # ── Phase 3 tests ──────────────────────────────────────────────────────

    def test_phase3_batched_encode_and_upsert_calls(self) -> None:
        defaults = phase3_indexer.parse_args([])
        self.assertEqual(defaults.batch_size, 16)
        self.assertFalse(defaults.once)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            alerts_dir = os.path.join(tmp_dir, "alerts")
            chroma_dir = os.path.join(tmp_dir, "chroma_db")
            os.makedirs(alerts_dir, exist_ok=True)

            captions = [
                "black backpack with white stripes",
                "blue duffle bag near bench",
                "red umbrella on floor",
                "grey handbag with silver clasp",
                "green canvas backpack with front pocket",
            ]
            meta_paths = []
            for idx, cap_text in enumerate(captions, start=1):
                meta_path = os.path.join(alerts_dir, f"alert_cam1_20261206_14000{idx}_metadata_{idx}.json")
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "camera_id": "cam1",
                            "timestamp": f"20261206_14000{idx}",
                            "bag_id": idx,
                            "owner_id": idx + 20,
                            "item_crop_path": f"alerts/item_{idx}.jpg",
                            "semantic_caption": cap_text,
                            "vlm_model": "moondream",
                            "status": "vlm_completed",
                        },
                        f,
                    )
                meta_paths.append(meta_path)

            # One pending_vlm_review record must NOT be indexed yet.
            pending_path = os.path.join(alerts_dir, "alert_cam1_20261206_140009_metadata_9.json")
            with open(pending_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "camera_id": "cam1",
                        "timestamp": "20261206_140009",
                        "bag_id": 9,
                        "status": "pending_vlm_review",
                    },
                    f,
                )

            client = chromadb.PersistentClient(path=chroma_dir)
            real_collection = client.get_or_create_collection(
                name=phase3_indexer.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )

            encode_calls = []
            upsert_calls = []

            class _SpyEmbedder:
                def encode(self, texts, **kwargs):
                    encode_calls.append(list(texts))
                    return self._real.encode(texts, **kwargs)

                def __init__(self, real):
                    self._real = real

            class _SpyCollection:
                def __init__(self, real):
                    self._real = real

                def get(self, **kwargs):
                    return self._real.get(**kwargs)

                def upsert(self, **kwargs):
                    upsert_calls.append(list(kwargs["ids"]))
                    return self._real.upsert(**kwargs)

            spy_model = _SpyEmbedder(self.embedder)
            spy_collection = _SpyCollection(real_collection)

            indexed = phase3_indexer.index_pending_alerts(
                collection=spy_collection,
                model=spy_model,
                alerts_dir=alerts_dir,
                batch_size=4,
            )

            self.assertEqual(indexed, 5)
            # 5 records with batch_size=4 -> exactly 2 batched encode() calls and 2 batched upsert() calls.
            self.assertEqual([len(c) for c in encode_calls], [4, 1])
            self.assertEqual([len(c) for c in upsert_calls], [4, 1])
            self.assertEqual(real_collection.count(), 5)

            for meta_path in meta_paths:
                self.assertFalse(os.path.exists(meta_path + ".tmp"))
                with open(meta_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.assertEqual(data["status"], "INDEXED")
                self.assertTrue(data["event_id"].startswith("cam1_20261206_14000"))

            with open(pending_path, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["status"], "pending_vlm_review")

    def test_phase3_cli_subprocess_once_batch_size_4(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            alerts_dir = os.path.join(tmp_dir, "alerts")
            chroma_dir = os.path.join(tmp_dir, "chroma_db")
            os.makedirs(alerts_dir, exist_ok=True)

            for idx in range(1, 6):
                meta_path = os.path.join(alerts_dir, f"alert_cam2_20261206_15000{idx}_metadata_{idx}.json")
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "camera_id": "cam2",
                            "timestamp": f"20261206_15000{idx}",
                            "bag_id": idx,
                            "owner_id": 2,
                            "item_crop_path": f"alerts/item_{idx}.jpg",
                            "semantic_caption": f"black backpack sample {idx} with zippers",
                            "vlm_model": "moondream",
                            "status": "vlm_completed",
                        },
                        f,
                    )

            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(PROJECT_ROOT, "phase3_indexer.py"),
                    "--once",
                    "--batch-size",
                    "4",
                    "--alerts-dir",
                    alerts_dir,
                    "--chroma-dir",
                    chroma_dir,
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=True,
            )
            self.assertIn("[BATCH 1/2]", proc.stdout)
            self.assertIn("[BATCH 2/2]", proc.stdout)
            self.assertIn("5 alert(s) indexed", proc.stdout)

            client = chromadb.PersistentClient(path=chroma_dir)
            collection = client.get_collection(name=phase3_indexer.COLLECTION_NAME)
            self.assertEqual(collection.count(), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)

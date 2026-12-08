"""Focused checkpoint regressions; all persisted fixtures use temporary directories."""
import concurrent.futures
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import chromadb
import cv2
import numpy as np
from ultralytics.engine.results import Boxes
import main
import phase2_vlm
import phase3_indexer
from alert_io import atomic_write_json
from multi_cam_correlator import group_multicam_results, mark_group_resolved
from test_resource_optimizations import _DummyBox
from test_multicam_batching import _write_tagged_video


class AuditRegressionTests(unittest.TestCase):
    def test_owner_lock_ignores_passerby(self):
        fsm = main.AutoFindFSM(abandoned_frame_limit=2)
        bag = _DummyBox(1, 24, [0, 0, 20, 20])
        owner = _DummyBox(10, 0, [0, 0, 20, 20])
        stranger = _DummyBox(20, 0, [0, 0, 20, 20])
        fsm.update([bag], [owner])
        for _ in range(3):
            fsm.update([bag], [stranger])
        self.assertEqual(fsm.bag_memory[1]['owner_id'], 10)
        self.assertEqual(fsm.bag_memory[1]['state'], 'ABANDONED')

    def test_visible_bag_cannot_be_merged(self):
        fsm = main.AutoFindFSM(abandoned_frame_limit=20)
        old = _DummyBox(1, 24, [0, 0, 20, 20])
        new = _DummyBox(2, 24, [10, 0, 30, 20])
        fsm.update([old], [_DummyBox(10, 0, [0, 0, 20, 20])])
        fsm.bag_memory[1].update(state='WARNING', frames_alone=8)
        fsm.update([new, old], [])
        self.assertEqual(fsm.bag_memory[1]['owner_id'], 10)
        self.assertEqual(fsm.bag_memory[1]['frames_alone'], 9)
        self.assertIsNone(fsm.bag_memory[2]['owner_id'])
        self.assertEqual(fsm.bag_memory[2]['state'], 'UNVERIFIED')

    def test_crop_failures_publish_no_metadata(self):
        frame = np.zeros((30, 30, 3), dtype=np.uint8)
        data = dict(bounding_box=(0, 0, 20, 20), owner_id=10)
        person = _DummyBox(10, 0, [0, 0, 20, 20])
        with tempfile.TemporaryDirectory() as directory:
            for responses in ([False], [True, False]):
                with mock.patch.object(main.cv2, 'imwrite', side_effect=responses):
                    self.assertFalse(main.trigger_alert(frame, 1, data, [person], directory))
                self.assertEqual(list(Path(directory).glob('*.json')), [])
            data['bounding_box'] = (0, 0, 0, 0)
            self.assertFalse(main.trigger_alert(frame, 1, data, [], directory))

    def test_failed_publication_retries_same_bag(self):
        with tempfile.TemporaryDirectory() as directory:
            video = os.path.join(directory, 'clip.avi')
            alerts = os.path.join(directory, 'alerts')
            _write_tagged_video(video, 3, 1)
            data = {1: dict(state='ABANDONED', bounding_box=(0, 0, 20, 20), owner_id=None)}
            real_write = main.cv2.imwrite
            attempts = []
            def write(path, image):
                attempts.append(path)
                return False if len(attempts) == 1 else real_write(path, image)
            with mock.patch.object(main, 'YOLO') as yolo, mock.patch.object(main.AutoFindFSM, 'update', return_value=data), mock.patch.object(main.cv2, 'imwrite', side_effect=write):
                yolo.return_value.predict.side_effect = lambda frames, **kw: [SimpleNamespace(boxes=None) for _ in frames]
                main.main([video, '--headless', '--alerts-dir', alerts])
            self.assertEqual(len(attempts), 2)
            files = list(Path(alerts).glob('*.json'))
            self.assertEqual(len(files), 1)
            metadata = json.loads(files[0].read_text())
            self.assertAlmostEqual(metadata['video_timestamp_sec'], 0.1)
            self.assertTrue(os.path.isabs(metadata['item_crop_path']))
            self.assertTrue(os.path.isfile(metadata['item_crop_path']))

    def test_invalid_utf8_is_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / 'alert_cam1_metadata_1.json'
            bad.write_bytes(b'\xff')
            self.assertFalse(phase2_vlm.process_alert(str(bad)))
            self.assertEqual(phase2_vlm.process_pending_alerts(directory), 0)
            self.assertEqual(phase3_indexer.index_pending_alerts(alerts_dir=directory), 0)

    def test_crop_paths_survive_vlm_and_index_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            frame = np.zeros((30, 30, 3), dtype=np.uint8)
            self.assertTrue(main.trigger_alert(frame, 1,
                dict(bounding_box=(0, 0, 20, 20), owner_id=None), [],
                directory, video_timestamp_sec=12.5))
            path = next(Path(directory).glob('*.json'))
            with mock.patch.object(phase2_vlm.ollama, 'chat', return_value={'message': {'content': 'A black bag.'}}):
                self.assertTrue(phase2_vlm.process_alert(str(path), directory))
            prepared = phase3_indexer._load_indexable_alert(str(path), directory)
            crop = prepared['chroma_metadata']['item_crop_path']
            self.assertTrue(os.path.isabs(crop))
            self.assertTrue(os.path.isfile(phase3_indexer.resolve_project_path(crop)))
            self.assertEqual(prepared['chroma_metadata']['video_timestamp_sec'], 12.5)

    def test_atomic_failure_preserves_original_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'alert.json')
            atomic_write_json(path, {'original': True})
            with mock.patch('alert_io.os.replace', side_effect=OSError('disk failure')):
                with self.assertRaises(OSError):
                    atomic_write_json(path, {'original': False})
            self.assertEqual(json.loads(Path(path).read_text()), {'original': True})
            self.assertEqual(list(Path(directory).glob('*.tmp')), [])

    def test_reindex_preserves_resolution_and_video_time(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            collection = chromadb.PersistentClient(path=os.path.join(directory, 'db')).get_or_create_collection('regressions')
            event = 'cam1_20261207_120000_1'
            collection.upsert(ids=[event], embeddings=[[1., 0.]], metadatas=[{'resolution_status': 'UNRESOLVED'}])
            path = Path(directory) / 'alert_cam1_metadata_1.json'
            payload = dict(camera_id='cam1', timestamp='20261207_120000', bag_id=1,
                           semantic_caption='bag', status='vlm_completed', video_timestamp_sec=30.)
            class Embedder:
                def encode(self, captions):
                    # Resolution happens after the indexer captured its stale candidate.
                    mark_group_resolved(collection, [{'id': event, 'metadata': {}}])
                    return [[1., 0.] for _ in captions]
            for single in (False, True):
                atomic_write_json(str(path), payload)
                if single:
                    self.assertTrue(phase3_indexer._process_alert_file(str(path), collection, Embedder()))
                else:
                    self.assertEqual(phase3_indexer.index_pending_alerts(collection, Embedder(), directory), 1)
                result = collection.get(ids=[event])
                self.assertEqual(result['ids'], [event])
                self.assertEqual(result['metadatas'][0]['resolution_status'], 'RESOLVED')
                self.assertEqual(result['metadatas'][0]['video_timestamp_sec'], 30.)

    def test_video_time_precedes_wall_clock_with_legacy_fallback(self):
        items = [dict(id='a', metadata=dict(camera_id='a', timestamp='20261207_120000', video_timestamp_sec=30.)),
                 dict(id='b', metadata=dict(camera_id='b', timestamp='20261207_120000', video_timestamp_sec=60.))]
        vectors = [[1., 0.], [1., 0.]]
        self.assertEqual(len(group_multicam_results(items, vectors)), 2)
        items[1]['metadata'].update(video_timestamp_sec=31., timestamp='20261207_130000')
        self.assertEqual(len(group_multicam_results(items, vectors)), 1)
        del items[1]['metadata']['video_timestamp_sec']
        self.assertEqual(len(group_multicam_results(items, vectors)), 2)
        items[1]['metadata']['timestamp'] = '20261207_120001'
        self.assertEqual(len(group_multicam_results(items, vectors)), 1)

    def test_concurrent_json_publication_has_unique_temps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'alert.json')
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                list(executor.map(lambda i: atomic_write_json(path, {'value': i}), range(20)))
            self.assertIn(json.loads(Path(path).read_text())['value'], range(20))
            self.assertEqual(list(Path(directory).glob('*.tmp')), [])

    def test_default_alert_directory_is_cwd_independent(self):
        before = main.parse_args([]).alerts_dir
        with tempfile.TemporaryDirectory() as directory, mock.patch('os.getcwd', return_value=directory):
            self.assertEqual(main.parse_args([]).alerts_dir, before)
        self.assertEqual(before, phase2_vlm.ALERTS_DIR)

    def test_tracker_reset_calls_superclass(self):
        # Simulate the newer upstream reset contract while using the pinned tracker.
        def reset(tracker):
            tracker._ids = iter(range(1, 100))
        config = main.load_tracker_config(main._resolve_project_asset('custom_bytetrack.yaml'))
        with mock.patch.object(main.BYTETracker, 'reset_id', reset):
            tracker = main.create_camera_tracker(config)
            self.assertEqual(next(tracker._ids), 1)
            self.assertEqual(tracker.track_class.next_id(), 1)
            tracker.reset_id()
            self.assertEqual(next(tracker._ids), 1)
            self.assertEqual(tracker.track_class.next_id(), 1)

    def test_coco_class_filter_includes_suitcase_and_excludes_tie(self):
        self.assertEqual(main.PERSON_CLASS, 0)
        self.assertEqual(main.BAG_CLASSES, [24, 26, 28])
        self.assertEqual(main.ALL_CLASSES, [0, 24, 26, 28])
        self.assertEqual(main.COCO_NAMES, {24: 'Backpack', 26: 'Handbag', 28: 'Suitcase'})

        tracked = Boxes(
            np.array(
                [
                    [10.0, 10.0, 60.0, 120.0, 1.0, 0.95, 0.0],   # person
                    [20.0, 40.0, 50.0, 90.0, 2.0, 0.90, 28.0],   # suitcase
                    [25.0, 45.0, 35.0, 75.0, 3.0, 0.90, 27.0],   # tie (excluded)
                ],
                dtype=np.float32,
            ),
            (200, 200),
        )
        people, bags = main.split_tracked_detections(tracked, 1.0, 1.0)
        self.assertEqual([int(p.id.item()) for p in people], [1])
        self.assertEqual([(int(b.id.item()), int(b.cls.item())) for b in bags], [(2, 28)])

    @staticmethod
    def _make_textured_scene(with_bag: bool = True, noise_offset: int = 0) -> np.ndarray:
        frame = np.full((240, 320, 3), 185, dtype=np.uint8)
        for x in range(0, 320, 24):
            cv2.line(frame, (x, 0), (x, 239), (165, 165, 165), 1)
        if with_bag:
            # Textured dark suitcase/bag patch at [100, 120, 150, 170]
            frame[120:170, 100:150] = (35, 35, 45)
            frame[128:142, 108:142] = (70, 70, 90)
            cv2.rectangle(frame, (118, 122), (132, 168), (25, 25, 30), 2)
        if noise_offset:
            frame = np.clip(frame.astype(np.int16) + noise_offset, 0, 255).astype(np.uint8)
        return frame

    def test_stationary_confirmed_bag_persists_through_dropouts_to_abandoned(self):
        frame_bag = self._make_textured_scene(with_bag=True)
        frame_bag_noisy = self._make_textured_scene(with_bag=True, noise_offset=2)
        bag_box = [100, 120, 150, 170]
        owner_near = _DummyBox(10, 0, [110, 50, 160, 180])
        bag = _DummyBox(1, 28, bag_box)

        # (a) Survives YOLO dropouts well past max_missing_frames=2 and reaches ABANDONED.
        fsm = main.AutoFindFSM(distance_threshold=150, abandoned_frame_limit=6, max_missing_frames=2)
        mem = fsm.update([bag], [owner_near], frame=frame_bag)
        self.assertEqual(mem[1]['owner_id'], 10)
        self.assertEqual(mem[1]['state'], 'IN_TRANSIT')

        # Frame 1: owner departed and YOLO misses bag -> persisted via stationary ROI -> WARNING.
        mem = fsm.update([], [], frame=frame_bag_noisy)
        self.assertIn(1, mem)
        self.assertTrue(mem[1]['roi_persisted'])
        self.assertEqual(mem[1]['missing_frames'], 0)
        self.assertEqual(mem[1]['state'], 'WARNING')
        self.assertEqual(mem[1]['frames_alone'], 0)

        # Frames 2..7: 6 more frames without any YOLO bag detection -> ABANDONED at frames_alone=6.
        for step in range(1, 7):
            mem = fsm.update([], [], frame=frame_bag_noisy if step % 2 else frame_bag)
            self.assertIn(1, mem)
            self.assertEqual(mem[1]['frames_alone'], step)
            if step < 6:
                self.assertEqual(mem[1]['state'], 'WARNING')
        self.assertEqual(mem[1]['state'], 'ABANDONED')

        # (b) Owner re-associates within distance_threshold while ROI-persisted -> resets cleanly.
        fsm_ret = main.AutoFindFSM(distance_threshold=150, abandoned_frame_limit=6, max_missing_frames=2)
        fsm_ret.update([bag], [owner_near], frame=frame_bag)
        for _ in range(4):
            mem_ret = fsm_ret.update([], [], frame=frame_bag)
        self.assertEqual(mem_ret[1]['state'], 'WARNING')
        self.assertEqual(mem_ret[1]['frames_alone'], 3)
        mem_ret = fsm_ret.update([], [owner_near], frame=frame_bag)
        self.assertEqual(mem_ret[1]['state'], 'IN_TRANSIT')
        self.assertEqual(mem_ret[1]['frames_alone'], 0)

    def test_unowned_patch_and_picked_up_bag_do_not_trigger_false_alarms(self):
        frame_bag = self._make_textured_scene(with_bag=True)
        frame_empty = self._make_textured_scene(with_bag=False)
        bag_box = [100, 120, 150, 170]
        owner_near = _DummyBox(10, 0, [110, 50, 160, 180])

        # (a) Unowned static background patch must NOT persist after YOLO stops detecting it.
        fsm_unowned = main.AutoFindFSM(distance_threshold=150, abandoned_frame_limit=4, max_missing_frames=2)
        mem_u = fsm_unowned.update([_DummyBox(2, 26, bag_box)], [], frame=frame_bag)
        self.assertIsNone(mem_u[2]['owner_id'])
        self.assertEqual(mem_u[2]['state'], 'UNVERIFIED')
        for _ in range(3):
            mem_u = fsm_unowned.update([], [], frame=frame_bag)
        self.assertNotIn(2, mem_u)

        # (b) Confirmed bag that is picked up (patch changes to empty background) must clear cleanly.
        fsm_pickup = main.AutoFindFSM(distance_threshold=150, abandoned_frame_limit=5, max_missing_frames=2)
        fsm_pickup.update([_DummyBox(3, 24, bag_box)], [owner_near], frame=frame_bag)
        for _ in range(3):
            mem_p = fsm_pickup.update([], [], frame=frame_bag)
        self.assertEqual(mem_p[3]['state'], 'WARNING')
        self.assertEqual(mem_p[3]['frames_alone'], 2)
        for _ in range(3):
            mem_p = fsm_pickup.update([], [], frame=frame_empty)
            if 3 in mem_p:
                self.assertNotEqual(mem_p[3]['state'], 'ABANDONED')
                self.assertEqual(mem_p[3]['frames_alone'], 2)
        self.assertNotIn(3, fsm_pickup.bag_memory)

        # (c) Passing person occlusion over a removed bag must not trigger ABANDONED.
        fsm_occ = main.AutoFindFSM(distance_threshold=150, abandoned_frame_limit=4, max_missing_frames=2)
        fsm_occ.update([_DummyBox(4, 24, bag_box)], [owner_near], frame=frame_bag)
        fsm_occ.update([], [], frame=frame_bag)  # WARNING, frames_alone=0
        passerby_over_roi = _DummyBox(99, 0, [90, 50, 160, 190])
        for _ in range(5):
            mem_o = fsm_occ.update([], [passerby_over_roi], frame=frame_empty)
            if 4 in mem_o:
                self.assertNotEqual(mem_o[4]['state'], 'ABANDONED')
        self.assertNotIn(4, fsm_occ.bag_memory)

    def test_end_to_end_main_persists_stationary_bag_and_rejects_pickup(self):
        def _write_roi_video(path: str, pick_up_at: int | None):
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 10.0, (320, 240))
            try:
                for idx in range(15):
                    has_bag = pick_up_at is None or idx < pick_up_at
                    frame = self._make_textured_scene(with_bag=has_bag)
                    if idx < 2:
                        cv2.rectangle(frame, (160, 50), (210, 180), (40, 140, 40), -1)
                    writer.write(frame)
            finally:
                writer.release()

        class _DropoutYOLO:
            def __init__(self, *args, **kwargs):
                self.calls = 0

            def predict(self, frames, **kwargs):
                results = []
                for frame in frames:
                    if self.calls < 2:
                        arr = np.array(
                            [
                                [160.0, 50.0, 210.0, 180.0, 0.95, 0.0],
                                [100.0, 120.0, 150.0, 170.0, 0.92, 28.0],
                            ],
                            dtype=np.float32,
                        )
                    else:
                        arr = np.zeros((0, 6), dtype=np.float32)
                    self.calls += 1
                    results.append(SimpleNamespace(boxes=Boxes(arr, frame.shape[:2])))
                return results

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            vid_abandoned = os.path.join(directory, 'abandoned.avi')
            vid_picked = os.path.join(directory, 'picked.avi')
            alerts_ab = os.path.join(directory, 'alerts_ab')
            alerts_pk = os.path.join(directory, 'alerts_pk')
            _write_roi_video(vid_abandoned, pick_up_at=None)
            _write_roi_video(vid_picked, pick_up_at=4)

            with mock.patch.object(main, 'YOLO', _DropoutYOLO):
                main.main([vid_abandoned, '--camera-id', 'cam_ab', '--abandoned-seconds', '0.5', '--alerts-dir', alerts_ab, '--headless'])
                main.main([vid_picked, '--camera-id', 'cam_pk', '--abandoned-seconds', '0.5', '--alerts-dir', alerts_pk, '--headless'])

            ab_meta = list(Path(alerts_ab).glob('alert_*_metadata_*.json'))
            self.assertEqual(len(ab_meta), 1)
            payload = json.loads(ab_meta[0].read_text())
            self.assertEqual(payload['owner_id'], 1)
            self.assertTrue(os.path.isfile(payload['item_crop_path']))
            self.assertEqual(list(Path(alerts_pk).glob('alert_*_metadata_*.json')), [])

    def test_stationary_candidate_promoter_recovers_placed_bag_and_rejects_clutter(self):
        frame_empty = self._make_textured_scene(with_bag=False)
        frame_placed = self._make_textured_scene(with_bag=True)
        owner = _DummyBox(1, 0, [160, 50, 210, 180])

        # (a) Newly placed stationary low-conf bag near owner promotes on 2nd frame.
        promoter = main.StationaryCandidatePromoter(min_hits=2, min_bg_steps=2)
        next_id = iter(range(10, 20)).__next__
        for _ in range(3):
            self.assertEqual(promoter.update(frame_empty, [], [], [owner], {}, 150, next_id), [])
        low_det = SimpleNamespace(
            cls=SimpleNamespace(item=lambda: 26),
            conf=SimpleNamespace(item=lambda: 0.17),
            xyxy=np.array([[100.0, 120.0, 150.0, 170.0]]),
        )
        self.assertEqual(promoter.update(frame_placed, [low_det], [], [owner], {}, 150, next_id), [])
        promoted = promoter.update(frame_placed, [low_det], [], [owner], {}, 150, next_id)
        self.assertEqual(len(promoted), 1)
        self.assertEqual(int(promoted[0].id.item()), 10)
        self.assertEqual(int(promoted[0].cls.item()), 26)

        # (b) Pre-existing static background object present since step 0 is NOT promoted.
        static_promoter = main.StationaryCandidatePromoter(min_hits=2, min_bg_steps=2)
        for _ in range(5):
            self.assertEqual(
                static_promoter.update(frame_placed, [low_det], [], [owner], {}, 150, next_id),
                [],
            )

        # (c) Moving carried low-conf detections are NOT promoted.
        moving_promoter = main.StationaryCandidatePromoter(min_hits=2, min_bg_steps=2)
        for _ in range(3):
            moving_promoter.update(frame_empty, [], [], [owner], {}, 150, next_id)
        for dx in (0, 25, 50):
            moved_det = SimpleNamespace(
                cls=SimpleNamespace(item=lambda: 24),
                conf=SimpleNamespace(item=lambda: 0.22),
                xyxy=np.array([[80.0 + dx, 120.0, 130.0 + dx, 170.0]]),
            )
            self.assertEqual(
                moving_promoter.update(frame_placed, [moved_det], [], [owner], {}, 150, next_id),
                [],
            )

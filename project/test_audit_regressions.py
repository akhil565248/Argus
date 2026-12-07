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
import numpy as np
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

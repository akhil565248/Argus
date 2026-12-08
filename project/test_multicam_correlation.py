"""
Isolated verification suite for Step 2 multi-camera alert correlation and
Streamlit AppTest integration. Uses temporary ChromaDB directories so
project/chroma_db remains completely untouched.
"""

import os
import sys
import tempfile
import unittest

import chromadb
from sentence_transformers import SentenceTransformer
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from multi_cam_correlator import (  # noqa: E402
    cosine_similarity,
    group_multicam_results,
    mark_group_resolved,
)
from phase3_indexer import COLLECTION_NAME, EMBEDDING_MODEL_NAME  # noqa: E402


class MultiCamCorrelationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)

    def _seed_temp_collection(self, temp_dir: str):
        client = chromadb.PersistentClient(path=temp_dir)
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        records = [
            {
                "id": "cam_left_20261128_120000_1",
                "document": "black backpack with white stripes",
                "metadata": {
                    "camera_id": "cam_left",
                    "timestamp": "20261128_120000",
                    "bag_id": 1,
                    "owner_id": 10,
                    "item_crop_path": "",
                    "owner_crop_path": "",
                    "vlm_model": "moondream",
                    "resolution_status": "UNRESOLVED",
                },
            },
            {
                "id": "cam_right_20261128_120008_7",
                "document": "dark backpack with white side stripes",
                "metadata": {
                    "camera_id": "cam_right",
                    "timestamp": "20261128_120008",
                    "bag_id": 7,
                    "owner_id": 22,
                    "item_crop_path": "",
                    "owner_crop_path": "",
                    "vlm_model": "moondream",
                    "resolution_status": "UNRESOLVED",
                },
            },
            {
                "id": "cam_left_20261128_120004_2",
                "document": "black backpack with white stripes on bench",
                "metadata": {
                    "camera_id": "cam_left",
                    "timestamp": "20261128_120004",
                    "bag_id": 2,
                    "owner_id": 11,
                    "item_crop_path": "",
                    "owner_crop_path": "",
                    "vlm_model": "moondream",
                    "resolution_status": "UNRESOLVED",
                },
            },
            {
                "id": "cam_right_20261128_120500_9",
                "document": "dark backpack with white side stripes",
                "metadata": {
                    "camera_id": "cam_right",
                    "timestamp": "20261128_120500",
                    "bag_id": 9,
                    "owner_id": 31,
                    "item_crop_path": "",
                    "owner_crop_path": "",
                    "vlm_model": "moondream",
                    "resolution_status": "UNRESOLVED",
                },
            },
            {
                "id": "cam_right_20261128_120005_12",
                "document": "black cordless phone lying on the ground",
                "metadata": {
                    "camera_id": "cam_right",
                    "timestamp": "20261128_120005",
                    "bag_id": 12,
                    "owner_id": 15,
                    "item_crop_path": "",
                    "owner_crop_path": "",
                    "vlm_model": "moondream",
                    "resolution_status": "UNRESOLVED",
                },
            },
        ]

        embeddings = [self.embedder.encode(r["document"]).tolist() for r in records]
        collection.upsert(
            ids=[r["id"] for r in records],
            documents=[r["document"] for r in records],
            embeddings=embeddings,
            metadatas=[r["metadata"] for r in records],
        )
        return collection

    def test_cross_camera_merge_and_non_merge_rules(self) -> None:
        # Check semantic similarity assumptions with the real embedder.
        emb_left = self.embedder.encode("black backpack with white stripes").tolist()
        emb_right_bag = self.embedder.encode("dark backpack with white side stripes").tolist()
        emb_phone = self.embedder.encode("black cordless phone lying on the ground").tolist()

        bag_sim = cosine_similarity(emb_left, emb_right_bag)
        phone_sim = cosine_similarity(emb_left, emb_phone)
        self.assertGreaterEqual(bag_sim, 0.65)
        self.assertLess(phone_sim, 0.65)

        results = [
            {
                "id": "cam_left_20261128_120000_1",
                "document": "black backpack with white stripes",
                "metadata": {"camera_id": "cam_left", "timestamp": "20261128_120000", "bag_id": 1, "resolution_status": "UNRESOLVED"},
                "similarity": 0.91,
            },
            {
                "id": "cam_right_20261128_120008_7",
                "document": "dark backpack with white side stripes",
                "metadata": {"camera_id": "cam_right", "timestamp": "20261128_120008", "bag_id": 7, "resolution_status": "UNRESOLVED"},
                "similarity": 0.84,
            },
            # Same camera (cam_left) within time window and high similarity -> must NOT merge with cam_left
            {
                "id": "cam_left_20261128_120004_2",
                "document": "black backpack with white stripes on bench",
                "metadata": {"camera_id": "cam_left", "timestamp": "20261128_120004", "bag_id": 2, "resolution_status": "UNRESOLVED"},
                "similarity": 0.80,
            },
            # Outside time window (300s later) -> must NOT merge
            {
                "id": "cam_right_20261128_120500_9",
                "document": "dark backpack with white side stripes",
                "metadata": {"camera_id": "cam_right", "timestamp": "20261128_120500", "bag_id": 9, "resolution_status": "UNRESOLVED"},
                "similarity": 0.78,
            },
            # Different item within time window -> must NOT merge
            {
                "id": "cam_right_20261128_120005_12",
                "document": "black cordless phone lying on the ground",
                "metadata": {"camera_id": "cam_right", "timestamp": "20261128_120005", "bag_id": 12, "resolution_status": "UNRESOLVED"},
                "similarity": 0.45,
            },
        ]
        embeddings = {
            "cam_left_20261128_120000_1": emb_left,
            "cam_right_20261128_120008_7": emb_right_bag,
            "cam_left_20261128_120004_2": self.embedder.encode("black backpack with white stripes on bench").tolist(),
            "cam_right_20261128_120500_9": emb_right_bag,
            "cam_right_20261128_120005_12": emb_phone,
        }

        groups = group_multicam_results(results, embeddings, time_window_sec=15, min_cross_cam_sim=0.65)
        self.assertEqual(len(groups), 4)

        top_group = groups[0]
        self.assertTrue(top_group["is_multicam"])
        self.assertEqual(top_group["cameras"], ["cam_left", "cam_right"])
        self.assertEqual(
            set(top_group["event_ids"]),
            {"cam_left_20261128_120000_1", "cam_right_20261128_120008_7"},
        )
        self.assertAlmostEqual(top_group["best_similarity"], 0.91)

        # Verify ranking by highest query similarity score in each cluster.
        sims = [g["best_similarity"] for g in groups]
        self.assertEqual(sims, sorted(sims, reverse=True))

        # Verify none of the remaining groups merged same-camera, out-of-window, or distinct-item records.
        for g in groups[1:]:
            self.assertFalse(g["is_multicam"])
            self.assertEqual(len(g["items"]), 1)

    def test_attribute_and_type_filters_reject_unrelated_simultaneous_bags(self) -> None:
        captions = {
            "cam_a_bp": ("cam_a", "The image shows a black backpack laying on its side on a white tiled floor."),
            "cam_b_hb": ("cam_b", "The image shows a black handbag laying on its side on a white tiled floor."),
            "cam_c_red_bp": ("cam_c", "The image shows a red backpack laying on its side on a white tiled floor."),
            "cam_d_carried_bp": ("cam_d", "In the image, there is a black backpack being carried by someone's legs."),
            "cam_e_bp": ("cam_e", "The image shows a dark backpack laying on its side on a white tiled floor."),
        }
        results = [
            {
                "id": eid,
                "document": doc,
                "metadata": {"camera_id": cam, "video_timestamp_sec": 50.0, "resolution_status": "UNRESOLVED"},
                "similarity": 0.90 - idx * 0.02,
            }
            for idx, (eid, (cam, doc)) in enumerate(captions.items())
        ]
        embeddings = {eid: self.embedder.encode(doc).tolist() for eid, (_, doc) in captions.items()}
        groups = group_multicam_results(results, embeddings, time_window_sec=15, min_cross_cam_sim=0.65)
        grouped_sets = [set(g["event_ids"]) for g in groups]
        # Only cam_a_bp (black backpack) and cam_e_bp (dark backpack) may merge.
        self.assertIn({"cam_a_bp", "cam_e_bp"}, grouped_sets)
        self.assertIn({"cam_b_hb"}, grouped_sets)
        self.assertIn({"cam_c_red_bp"}, grouped_sets)
        self.assertIn({"cam_d_carried_bp"}, grouped_sets)

    def test_group_resolution_updates_all_members_in_chromadb(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            collection = self._seed_temp_collection(tmp_dir)
            self.assertEqual(collection.count(), 5)

            raw = collection.get(
                ids=["cam_left_20261128_120000_1", "cam_right_20261128_120008_7"],
                include=["metadatas", "documents"],
            )
            items = [
                {"id": eid, "document": doc, "metadata": meta}
                for eid, doc, meta in zip(raw["ids"], raw["documents"], raw["metadatas"])
            ]
            updated_ids = mark_group_resolved(collection, items)
            self.assertEqual(
                set(updated_ids),
                {"cam_left_20261128_120000_1", "cam_right_20261128_120008_7"},
            )

            # All 5 raw records must remain intact in ChromaDB.
            self.assertEqual(collection.count(), 5)

            after = collection.get(
                ids=[
                    "cam_left_20261128_120000_1",
                    "cam_right_20261128_120008_7",
                    "cam_right_20261128_120005_12",
                ],
                include=["metadatas"],
            )
            status_by_id = {
                eid: meta["resolution_status"]
                for eid, meta in zip(after["ids"], after["metadatas"])
            }
            self.assertEqual(status_by_id["cam_left_20261128_120000_1"], "RESOLVED")
            self.assertEqual(status_by_id["cam_right_20261128_120008_7"], "RESOLVED")
            self.assertEqual(status_by_id["cam_right_20261128_120005_12"], "UNRESOLVED")

    def test_streamlit_apptest_grouped_and_ungrouped(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            collection = self._seed_temp_collection(tmp_dir)
            prev_env = os.environ.get("ARGUS_CHROMA_DIR")
            os.environ["ARGUS_CHROMA_DIR"] = tmp_dir
            try:
                app_path = os.path.join(PROJECT_ROOT, "search_app.py")
                at = AppTest.from_file(app_path, default_timeout=30)
                at.run()
                self.assertFalse(at.exception, msg=f"Initial run failed: {at.exception}")

                # Verify sidebar controls exist with expected defaults.
                toggle_labels = [t.label for t in at.toggle]
                self.assertIn("Group multi-camera alerts", toggle_labels)
                group_toggle = next(t for t in at.toggle if t.label == "Group multi-camera alerts")
                self.assertTrue(group_toggle.value)

                slider_map = {s.label: s for s in at.sidebar.slider}
                self.assertIn("Cross-camera time window (sec)", slider_map)
                self.assertEqual(slider_map["Cross-camera time window (sec)"].value, 15)
                self.assertIn("Cross-camera match similarity", slider_map)
                self.assertAlmostEqual(slider_map["Cross-camera match similarity"].value, 0.65)

                # Search for the backpack with grouping enabled.
                query_input = at.text_input[0]
                query_input.set_value("black backpack with white stripes").run()
                self.assertFalse(at.exception, msg=f"Grouped search failed: {at.exception}")

                markdown_text = "\n".join(m.value for m in at.markdown)
                self.assertIn("Multi-Camera Match", markdown_text)
                self.assertIn("cam_left", markdown_text)
                self.assertIn("cam_right", markdown_text)

                # Toggle grouping OFF -> individual cards should render without Multi-Camera Match.
                group_toggle = next(t for t in at.toggle if t.label == "Group multi-camera alerts")
                group_toggle.set_value(False).run()
                self.assertFalse(at.exception, msg=f"Ungrouped search failed: {at.exception}")

                ungrouped_markdown = "\n".join(m.value for m in at.markdown)
                self.assertNotIn("Multi-Camera Match", ungrouped_markdown)

                # Toggle grouping back ON and click Mark Resolved on the multi-camera group.
                group_toggle = next(t for t in at.toggle if t.label == "Group multi-camera alerts")
                group_toggle.set_value(True).run()
                self.assertFalse(at.exception)

                resolve_buttons = [b for b in at.main.button if b.label == "Mark Resolved"]
                self.assertGreater(len(resolve_buttons), 0)
                resolve_buttons[0].click().run()
                self.assertFalse(at.exception, msg=f"Group resolve click failed: {at.exception}")

                # Confirm ChromaDB updated both member event_ids while keeping all 5 records intact.
                self.assertEqual(collection.count(), 5)
                updated = collection.get(
                    ids=["cam_left_20261128_120000_1", "cam_right_20261128_120008_7"],
                    include=["metadatas"],
                )
                for meta in updated["metadatas"]:
                    self.assertEqual(meta["resolution_status"], "RESOLVED")
            finally:
                if prev_env is None:
                    os.environ.pop("ARGUS_CHROMA_DIR", None)
                else:
                    os.environ["ARGUS_CHROMA_DIR"] = prev_env


if __name__ == "__main__":
    unittest.main(verbosity=2)

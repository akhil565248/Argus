"""
ARGUS / Auto-Find: Phase 3 — Lost & Found Semantic Search Dashboard
===================================================================
Streamlit UI for natural-language search over indexed abandoned-item alerts,
visual verification of item and owner crops, and case resolution tracking.

Usage:
    streamlit run search_app.py
"""

import os
import sys

import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer

# Anchor all paths to PROJECT_ROOT so the app runs from any working directory.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from multi_cam_correlator import (  # noqa: E402
    get_camera_id,
    group_multicam_results,
    mark_group_resolved,
)
from phase3_indexer import (  # noqa: E402
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    index_pending_alerts,
    resolve_project_path,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Cached Resources
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def load_embedder() -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource
def load_collection(chroma_dir: str = ""):
    """Load and cache the persistent ChromaDB client and collection."""
    target_dir = chroma_dir or os.environ.get("ARGUS_CHROMA_DIR") or CHROMA_DIR
    os.makedirs(target_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=target_dir)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _mark_case_resolved(collection, event_id: str, metadata: dict) -> None:
    """Update resolution_status to RESOLVED in ChromaDB while keeping the record indexed."""
    mark_group_resolved(collection, [{"id": event_id, "metadata": metadata}])


def _get_camera_id(metadata: dict) -> str:
    """Return camera_id from ChromaDB metadata, defaulting to 'cam1' for legacy records."""
    return get_camera_id(metadata)


def _get_available_cameras(collection) -> list[str]:
    """Return sorted distinct camera_id values present in the collection."""
    if collection.count() == 0:
        return []
    raw_records = collection.get(include=["metadatas"])
    cameras = {_get_camera_id(meta) for meta in raw_records.get("metadatas", [])}
    return sorted(cameras)


def _matches_filters(metadata: dict, status_filter: str, camera_filter: str) -> bool:
    """Return True if a record's metadata satisfies the active sidebar filters."""
    meta = metadata or {}
    item_status = meta.get("resolution_status", "UNRESOLVED")
    if status_filter != "All" and item_status != status_filter:
        return False
    if camera_filter != "All" and _get_camera_id(meta) != camera_filter:
        return False
    return True


def _render_item_crops(
    meta: dict,
    bag_id,
    owner_id,
    width: int = 260,
    side_by_side: bool = True,
) -> None:
    """Resolve and render item and optional owner crop images."""
    raw_item_path = meta.get("item_crop_path", "")
    raw_owner_path = meta.get("owner_crop_path", "")

    item_img_path = resolve_project_path(raw_item_path) if raw_item_path else ""
    owner_img_path = resolve_project_path(raw_owner_path) if raw_owner_path else ""

    has_item_img = bool(item_img_path and os.path.isfile(item_img_path))
    has_owner_img = bool(owner_img_path and os.path.isfile(owner_img_path))

    if side_by_side:
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            if has_item_img:
                st.image(item_img_path, caption=f"Abandoned Item (Bag {bag_id})", width=width)
            else:
                st.info("Item crop image not found on disk.")
        with img_col2:
            if has_owner_img:
                st.image(owner_img_path, caption=f"Associated Person (Owner {owner_id})", width=width)
    else:
        if has_item_img:
            st.image(item_img_path, caption=f"Abandoned Item (Bag {bag_id})", width=width)
        else:
            st.info("Item crop image not found on disk.")
        if has_owner_img:
            st.image(owner_img_path, caption=f"Associated Person (Owner {owner_id})", width=width)


def _render_result_card(collection, item: dict) -> None:
    """Render a single lost-item match card with crops and resolution controls."""
    event_id = item["id"]
    caption = item["document"]
    meta = item["metadata"]
    similarity = item.get("similarity")

    camera_id = _get_camera_id(meta)
    resolution_status = meta.get("resolution_status", "UNRESOLVED")
    timestamp = meta.get("timestamp", "")
    bag_id = meta.get("bag_id", -1)
    owner_id = meta.get("owner_id", -1)
    vlm_model = meta.get("vlm_model", "")

    with st.container(border=True):
        header_cols = st.columns([3, 1])
        with header_cols[0]:
            score_text = f"Similarity: **{similarity:.3f}**" if similarity is not None else "Indexed Record"
            st.markdown(f"### Event `{event_id}` — {score_text}")
        with header_cols[1]:
            if resolution_status == "RESOLVED":
                st.success("RESOLVED")
            else:
                st.warning("UNRESOLVED")

        st.markdown(f"**Camera:** `{camera_id}` | **Description:** {caption}")
        st.caption(
            f"Camera: `{camera_id}` | Timestamp: `{timestamp}` | Bag ID: `{bag_id}` | "
            f"Owner ID: `{owner_id}` | VLM: `{vlm_model}` | Status: `{resolution_status}`"
        )

        _render_item_crops(meta, bag_id, owner_id, width=260, side_by_side=True)

        if resolution_status != "RESOLVED":
            if st.button("Mark Resolved", key=f"resolve_{event_id}", type="primary"):
                _mark_case_resolved(collection, event_id, meta)
                st.rerun()


def _render_multicam_group_card(collection, group: dict) -> None:
    """Render a unified multi-camera incident card with side-by-side angle views."""
    items = group["items"]
    cameras = group["cameras"]
    best_similarity = group.get("best_similarity")
    resolution_status = group.get("resolution_status", "UNRESOLVED")

    with st.container(border=True):
        header_cols = st.columns([3, 1])
        with header_cols[0]:
            score_text = (
                f"Best Similarity: **{best_similarity:.3f}**"
                if best_similarity is not None
                else "Indexed Multi-Camera Incident"
            )
            cameras_label = ", ".join(f"`{cam}`" for cam in cameras)
            st.markdown(f"### Multi-Camera Match ({len(cameras)} views) — {score_text}")
            st.markdown(f"**Matched Cameras:** {cameras_label}")
        with header_cols[1]:
            if resolution_status == "RESOLVED":
                st.success("RESOLVED")
            else:
                st.warning("UNRESOLVED")

        angle_cols = st.columns(len(items))
        for col, item in zip(angle_cols, items):
            meta = item["metadata"]
            event_id = item["id"]
            caption = item["document"]
            sim = item.get("similarity")
            cam_id = _get_camera_id(meta)
            timestamp = meta.get("timestamp", "")
            bag_id = meta.get("bag_id", -1)
            owner_id = meta.get("owner_id", -1)
            item_status = meta.get("resolution_status", "UNRESOLVED")

            with col:
                st.markdown(f"**Camera:** `{cam_id}` | **Bag ID:** `{bag_id}`")
                st.markdown(f"**Description:** {caption}")
                sim_text = f" | Similarity: `{sim:.3f}`" if sim is not None else ""
                st.caption(
                    f"Event: `{event_id}` | Timestamp: `{timestamp}` | "
                    f"Owner ID: `{owner_id}` | Status: `{item_status}`{sim_text}"
                )
                _render_item_crops(meta, bag_id, owner_id, width=240, side_by_side=False)

        if resolution_status != "RESOLVED":
            if st.button("Mark Resolved", key=f"resolve_group_{group['group_id']}", type="primary"):
                mark_group_resolved(collection, items)
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
#  Streamlit App
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="ARGUS · Lost & Found Semantic Search",
        page_icon="🔍",
        layout="wide",
    )

    st.title("ARGUS — Lost & Found Semantic Search")
    st.caption("Phase 3: Cosine-similarity retrieval over VLM-captioned abandoned items.")

    embedder = load_embedder()
    chroma_dir = os.environ.get("ARGUS_CHROMA_DIR") or CHROMA_DIR
    collection = load_collection(chroma_dir)

    # ── Sidebar Controls ────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Search & Sync Controls")

        top_n = st.number_input(
            "Top N Results",
            min_value=1,
            max_value=50,
            value=5,
            step=1,
        )
        min_similarity = st.slider(
            "Minimum Cosine Similarity",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.05,
        )
        status_filter = st.selectbox(
            "Resolution Status",
            options=["All", "UNRESOLVED", "RESOLVED"],
            index=0,
        )
        available_cameras = _get_available_cameras(collection)
        camera_filter = st.selectbox(
            "Camera",
            options=["All"] + available_cameras,
            index=0,
        )

        st.divider()
        st.subheader("Multi-Camera Correlation")
        group_multicam = st.toggle(
            "Group multi-camera alerts",
            value=True,
        )
        time_window_sec = st.slider(
            "Cross-camera time window (sec)",
            min_value=5,
            max_value=120,
            value=15,
            step=1,
            disabled=not group_multicam,
        )
        min_cross_cam_sim = st.slider(
            "Cross-camera match similarity",
            min_value=0.40,
            max_value=0.95,
            value=0.65,
            step=0.05,
            disabled=not group_multicam,
        )

        st.divider()
        if st.button("Sync / Index Alerts Now", use_container_width=True):
            with st.spinner("Indexing pending VLM alerts..."):
                newly_indexed = index_pending_alerts(collection=collection, model=embedder)
            st.session_state["sync_notice"] = (
                f"Indexed {newly_indexed} new alert(s)."
                if newly_indexed > 0
                else "No pending vlm_completed alerts found."
            )
            st.rerun()

        if "sync_notice" in st.session_state:
            st.info(st.session_state.pop("sync_notice"))

        st.metric("Total Indexed Items", collection.count())

    # ── Main Search Bar ─────────────────────────────────────────────────────
    query = st.text_input(
        "Describe the lost item",
        placeholder="e.g., black backpack with white stripes",
    )

    total_count = collection.count()
    if total_count == 0:
        st.info(
            "No items are indexed in ChromaDB yet. "
            "Run Phase 2 and click **Sync / Index Alerts Now** in the sidebar."
        )
        return

    query_text = query.strip()
    matches = []
    embeddings_by_id = {}

    if query_text:
        query_embedding = embedder.encode(query_text).tolist()
        raw_results = collection.query(
            query_embeddings=[query_embedding],
            n_results=total_count,
            include=["documents", "metadatas", "distances", "embeddings"],
        )

        ids = raw_results.get("ids", [[]])[0]
        docs = raw_results.get("documents", [[]])[0]
        metas = raw_results.get("metadatas", [[]])[0]
        dists = raw_results.get("distances", [[]])[0]
        raw_embs = raw_results.get("embeddings")
        embs = raw_embs[0] if raw_embs is not None and len(raw_embs) > 0 else [None] * len(ids)

        for event_id, doc, meta, dist, emb in zip(ids, docs, metas, dists, embs):
            similarity = 1.0 - float(dist)
            if similarity < min_similarity:
                continue
            if not _matches_filters(meta, status_filter, camera_filter):
                continue
            matches.append(
                {
                    "id": event_id,
                    "document": doc or "",
                    "metadata": meta or {},
                    "similarity": similarity,
                }
            )
            embeddings_by_id[event_id] = emb
    else:
        raw_records = collection.get(include=["documents", "metadatas", "embeddings"])
        ids = raw_records.get("ids", [])
        docs = raw_records.get("documents", [])
        metas = raw_records.get("metadatas", [])
        raw_embs = raw_records.get("embeddings")
        embs = raw_embs if raw_embs is not None and len(raw_embs) > 0 else [None] * len(ids)

        for event_id, doc, meta, emb in zip(ids, docs, metas, embs):
            if not _matches_filters(meta, status_filter, camera_filter):
                continue
            matches.append(
                {
                    "id": event_id,
                    "document": doc or "",
                    "metadata": meta or {},
                    "similarity": None,
                }
            )
            embeddings_by_id[event_id] = emb

    # ── Results Display ─────────────────────────────────────────────────────
    if not matches:
        st.warning("No matching items found for the current filters.")
        return

    if group_multicam:
        groups = group_multicam_results(
            matches,
            embeddings_by_id,
            time_window_sec=time_window_sec,
            min_cross_cam_sim=min_cross_cam_sim,
        )
        groups = groups[: int(top_n)]
        alert_total = sum(len(g["items"]) for g in groups)
        st.subheader(f"Showing {len(groups)} incident(s) ({alert_total} alert(s))")
        for group in groups:
            if group["is_multicam"]:
                _render_multicam_group_card(collection, group)
            else:
                _render_result_card(collection, group["items"][0])
    else:
        if query_text:
            matches.sort(key=lambda r: r["similarity"], reverse=True)
        else:
            matches.sort(key=lambda r: r["metadata"].get("timestamp", ""), reverse=True)
        matches = matches[: int(top_n)]

        st.subheader(f"Showing {len(matches)} match(es)")
        for item in matches:
            _render_result_card(collection, item)


if __name__ == "__main__":
    main()

"""
ARGUS / Auto-Find: Phase 3 — Vector Indexer (Background Watcher & Sync)
=======================================================================
Polls ./alerts/ for metadata JSON files with status == "vlm_completed",
embeds their semantic captions using sentence-transformers (all-MiniLM-L6-v2),
upserts the records into a persistent ChromaDB cosine-distance collection,
and atomically updates each metadata JSON to status == "INDEXED".

Usage:
    python phase3_indexer.py
    python phase3_indexer.py --once --batch-size 4
    Ctrl+C to stop gracefully.
"""

import argparse
import glob
import json
import math
import os
import sys
import time
from alert_io import atomic_write_json, resolve_crop_path, resolution_lock
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────────────────────────────────────
#  Configuration (anchored to PROJECT_ROOT for CWD-independent execution)
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ALERTS_DIR = os.path.join(PROJECT_ROOT, "alerts")
CHROMA_DIR = os.path.join(PROJECT_ROOT, "chroma_db")
COLLECTION_NAME = "argus_lost_items"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
POLL_INTERVAL = 2.0
DEFAULT_BATCH_SIZE = 16

_chroma_client: Optional[chromadb.PersistentClient] = None
_collection = None
_chroma_dir_in_use: Optional[str] = None
_embedder: Optional[SentenceTransformer] = None


# ─────────────────────────────────────────────────────────────────────────────
#  Resource & Path Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_alerts_dir(alerts_dir: Optional[str] = None) -> str:
    """Resolve alerts directory from argument, ARGUS_ALERTS_DIR, or ALERTS_DIR."""
    if alerts_dir:
        return os.path.abspath(alerts_dir)
    env_dir = os.environ.get("ARGUS_ALERTS_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    return ALERTS_DIR


def _resolve_chroma_dir(chroma_dir: Optional[str] = None) -> str:
    """Resolve ChromaDB directory from argument, ARGUS_CHROMA_DIR, or CHROMA_DIR."""
    if chroma_dir:
        return os.path.abspath(chroma_dir)
    env_dir = os.environ.get("ARGUS_CHROMA_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    return CHROMA_DIR


def get_collection(chroma_dir: Optional[str] = None):
    """Return the persistent ChromaDB collection configured for cosine space."""
    global _chroma_client, _collection, _chroma_dir_in_use
    target_dir = _resolve_chroma_dir(chroma_dir)
    if _collection is None or _chroma_dir_in_use != target_dir:
        os.makedirs(target_dir, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=target_dir)
        _collection = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        _chroma_dir_in_use = target_dir
    return _collection


def get_embedder() -> SentenceTransformer:
    """Return the cached SentenceTransformer model instance."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedder


def resolve_project_path(raw_path: str) -> str:
    """Resolve a path relative to PROJECT_ROOT if it is not absolute."""
    normalized = os.path.normpath(raw_path.replace("\\", os.sep).replace("/", os.sep))
    if os.path.isabs(normalized):
        return normalized
    return os.path.normpath(os.path.join(PROJECT_ROOT, normalized))


def _sanitize_str(value) -> str:
    """Convert None to empty string and other values to str for ChromaDB."""
    return "" if value is None else str(value)


def _sanitize_int(value) -> int:
    """Convert None or non-numeric values to -1 for ChromaDB metadata."""
    if value is None:
        return -1
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def _resolve_camera_id(metadata: dict) -> str:
    """Extract camera_id from metadata, falling back to 'cam1' for legacy alerts."""
    raw_camera_id = metadata.get("camera_id")
    cleaned = _sanitize_str(raw_camera_id).strip()
    return cleaned or "cam1"


def _resolve_owner_crop_path(
    metadata: dict,
    timestamp: str,
    owner_id,
    camera_id: str = "cam1",
    alerts_dir: Optional[str] = None,
) -> str:
    """Return relative owner crop path if specified or present on disk, else ''."""
    existing = metadata.get("owner_crop_path")
    if isinstance(existing, str) and existing.strip():
        return resolve_crop_path(existing.strip(), alerts_dir)

    if "owner_crop_path" not in metadata and owner_id is not None:
        filenames = [
            f"alert_{camera_id}_{timestamp}_person_{owner_id}.jpg",
            f"alert_{timestamp}_person_{owner_id}.jpg",
        ]
        for filename in filenames:
            rel_path = os.path.join("alerts", filename)
            if os.path.isfile(os.path.join(PROJECT_ROOT, rel_path)):
                return os.path.abspath(os.path.join(PROJECT_ROOT, rel_path))
            if alerts_dir and os.path.isfile(os.path.join(os.path.abspath(alerts_dir), filename)):
                return os.path.join(os.path.abspath(alerts_dir), filename)

    return ""


def _atomic_write_json(json_path: str, payload: dict) -> None:
    """Write JSON atomically via a sibling .tmp file and os.replace()."""
    atomic_write_json(json_path, payload)


def _embeddings_to_list(raw_embeddings) -> list[list[float]]:
    """Convert batched embedder outputs into a list of float vectors."""
    if hasattr(raw_embeddings, "tolist"):
        converted = raw_embeddings.tolist()
        if converted and isinstance(converted[0], (int, float)):
            return [converted]
        return converted
    return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in raw_embeddings]


# ─────────────────────────────────────────────────────────────────────────────
#  Core Indexing Logic
# ─────────────────────────────────────────────────────────────────────────────

def _load_indexable_alert(json_path: str, alerts_dir: str) -> Optional[dict]:
    """Load one alert JSON and prepare its ChromaDB payload if status == 'vlm_completed'."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        print(f"[WARN] Cannot read {json_path}: {exc}")
        # Phase 2 may still be writing or rotating the file — skip silently, retry later.
        return None

    if not isinstance(metadata, dict) or metadata.get("status") != "vlm_completed":
        return None

    semantic_caption = metadata.get("semantic_caption")
    if not isinstance(semantic_caption, str) or not semantic_caption.strip():
        print(f"[WARN] Missing semantic_caption in {os.path.basename(json_path)}, skipping.")
        return None

    camera_id = _resolve_camera_id(metadata)
    timestamp = _sanitize_str(metadata.get("timestamp"))
    raw_bag_id = metadata.get("bag_id")
    raw_owner_id = metadata.get("owner_id")
    event_id = f"{camera_id}_{timestamp}_{raw_bag_id}"

    owner_crop_path = _resolve_owner_crop_path(
        metadata,
        timestamp,
        raw_owner_id,
        camera_id=camera_id,
        alerts_dir=alerts_dir,
    )
    chroma_metadata = {
        "camera_id": camera_id,
        "timestamp": timestamp,
        "bag_id": _sanitize_int(raw_bag_id),
        "owner_id": _sanitize_int(raw_owner_id),
        "item_crop_path": resolve_crop_path(_sanitize_str(metadata.get("item_crop_path")), alerts_dir) if metadata.get("item_crop_path") else "",
        "owner_crop_path": _sanitize_str(owner_crop_path),
        "vlm_model": _sanitize_str(metadata.get("vlm_model")),
        "resolution_status": "UNRESOLVED",
    }

    video_time = metadata.get("video_timestamp_sec")
    if isinstance(video_time, (int, float)) and math.isfinite(video_time) and video_time >= 0:
        chroma_metadata["video_timestamp_sec"] = float(video_time)

    return {
        "json_path": json_path,
        "metadata": metadata,
        "event_id": event_id,
        "caption": semantic_caption,
        "chroma_metadata": chroma_metadata,
    }


def _upsert_preserving_resolution(collection, **payload):
    # Share the lock with dashboard resolution to close the read/upsert race.
    with resolution_lock():
        existing = collection.get(ids=payload["ids"], include=["metadatas"])
        states = dict(zip(existing["ids"], existing["metadatas"]))
        for event_id, metadata in zip(payload["ids"], payload["metadatas"]):
            if (states.get(event_id) or {}).get("resolution_status") == "RESOLVED":
                metadata["resolution_status"] = "RESOLVED"
        collection.upsert(**payload)


def _process_alert_file(json_path: str, collection, model: SentenceTransformer) -> bool:
    """Index a single alert JSON if status == 'vlm_completed'. Returns True if indexed."""
    item = _load_indexable_alert(json_path, os.path.dirname(os.path.abspath(json_path)))
    if item is None:
        return False

    embeddings = _embeddings_to_list(model.encode([item["caption"]]))
    _upsert_preserving_resolution(collection,
        ids=[item["event_id"]],
        documents=[item["caption"]],
        embeddings=embeddings,
        metadatas=[item["chroma_metadata"]],
    )

    metadata = item["metadata"]
    metadata["event_id"] = item["event_id"]
    metadata["status"] = "INDEXED"
    _atomic_write_json(json_path, metadata)

    print(f"[INDEXED] {os.path.basename(json_path)} -> event_id={item['event_id']}")
    return True


def index_pending_alerts(
    collection=None,
    model: Optional[SentenceTransformer] = None,
    alerts_dir: Optional[str] = None,
    chroma_dir: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """
    Scan alerts_dir for 'alert_*_metadata_*.json' with status == 'vlm_completed',
    embed captions and upsert into ChromaDB in bounded batches, and atomically
    mark each metadata JSON as 'INDEXED'. Returns the number of newly indexed alerts.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    target_alerts_dir = _resolve_alerts_dir(alerts_dir)
    pattern = os.path.join(target_alerts_dir, "alert_*_metadata_*.json")
    json_files = sorted(glob.glob(pattern))
    if not json_files:
        return 0

    candidates = []
    for json_path in json_files:
        prepared = _load_indexable_alert(json_path, target_alerts_dir)
        if prepared is not None:
            candidates.append(prepared)

    if not candidates:
        return 0

    active_collection = collection if collection is not None else get_collection(chroma_dir=chroma_dir)
    active_model = model if model is not None else get_embedder()

    total_candidates = len(candidates)
    total_batches = (total_candidates + batch_size - 1) // batch_size
    indexed_count = 0

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        batch = candidates[start : start + batch_size]
        print(
            f"[BATCH {batch_idx + 1}/{total_batches}] "
            f"Embedding & upserting {len(batch)} alert(s) (batch_size={batch_size}) ..."
        )

        captions = [item["caption"] for item in batch]
        embeddings = _embeddings_to_list(active_model.encode(captions))
        if len(embeddings) != len(batch):
            raise ValueError(
                f"Expected {len(batch)} embedding(s) from embedder.encode(), got {len(embeddings)}"
            )

        ids = [item["event_id"] for item in batch]
        metadatas = [item["chroma_metadata"] for item in batch]

        if len(set(ids)) == len(ids):
            _upsert_preserving_resolution(active_collection,
                ids=ids,
                documents=captions,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        else:
            # Rare fallback if multiple files resolve to the same event_id in one batch.
            for item, vec in zip(batch, embeddings):
                _upsert_preserving_resolution(active_collection,
                    ids=[item["event_id"]],
                    documents=[item["caption"]],
                    embeddings=[vec],
                    metadatas=[item["chroma_metadata"]],
                )

        for item in batch:
            metadata = item["metadata"]
            metadata["event_id"] = item["event_id"]
            metadata["status"] = "INDEXED"
            _atomic_write_json(item["json_path"], metadata)
            print(f"[INDEXED] {os.path.basename(item['json_path'])} -> event_id={item['event_id']}")
            indexed_count += 1

        print(
            f"[BATCH {batch_idx + 1}/{total_batches}] "
            f"Indexed {len(batch)} alert(s)."
        )

    return indexed_count


# ─────────────────────────────────────────────────────────────────────────────
#  CLI & Main Loop
# ─────────────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    """Parse CLI arguments for Phase 3 vector indexer."""
    parser = argparse.ArgumentParser(
        description="ARGUS Phase 3 — Vector Indexer"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Maximum vlm_completed alerts per embedding/upsert batch (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Index all currently vlm_completed alerts in batches and exit",
    )
    parser.add_argument(
        "--alerts-dir",
        default=None,
        help="Optional alerts directory override (default: ./alerts or ARGUS_ALERTS_DIR)",
    )
    parser.add_argument(
        "--chroma-dir",
        default=None,
        help="Optional ChromaDB directory override (default: ./chroma_db or ARGUS_CHROMA_DIR)",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    target_alerts_dir = _resolve_alerts_dir(args.alerts_dir)
    target_chroma_dir = _resolve_chroma_dir(args.chroma_dir)

    print("=" * 60)
    print("ARGUS · Phase 3 — Vector Indexer")
    print(f"  Model      : {EMBEDDING_MODEL_NAME}")
    print(f"  Watch Dir  : {os.path.abspath(target_alerts_dir)}")
    print(f"  ChromaDB   : {os.path.abspath(target_chroma_dir)}")
    print(f"  Collection : {COLLECTION_NAME}")
    print(f"  Batch Size : {args.batch_size}")
    print(f"  Mode       : {'single-pass (--once)' if args.once else f'watch (poll every {POLL_INTERVAL}s)'}")
    print("=" * 60)

    if args.once:
        indexed = index_pending_alerts(
            alerts_dir=target_alerts_dir,
            chroma_dir=target_chroma_dir,
            batch_size=args.batch_size,
        )
        if indexed == 0:
            print("[BATCH] No vlm_completed alerts found.")
        print(f"[EXIT] Phase 3 --once complete ({indexed} alert(s) indexed).")
        return

    print("Waiting for vlm_completed alerts …  (Ctrl+C to stop)\n")

    # Warm up ChromaDB and embedding model before entering the poll loop.
    collection = get_collection(chroma_dir=target_chroma_dir)
    embedder = get_embedder()

    try:
        while True:
            index_pending_alerts(
                collection=collection,
                model=embedder,
                alerts_dir=target_alerts_dir,
                chroma_dir=target_chroma_dir,
                batch_size=args.batch_size,
            )
            time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        print("\n[EXIT] Phase 3 indexer stopped gracefully.")
        sys.exit(0)


if __name__ == "__main__":
    main()

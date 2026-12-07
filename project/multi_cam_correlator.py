"""
ARGUS / Auto-Find: Multi-Camera Alert Correlation Helpers
=========================================================
Deterministic cross-camera grouping and batch resolution helpers for
retrieved abandoned-item alerts. Individual ChromaDB records are always
preserved; correlation happens dynamically at query/display time.
"""

from datetime import datetime
from typing import Any, Mapping, Optional, Sequence

import math
from alert_io import resolution_lock
import numpy as np


TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"


def get_camera_id(metadata: Optional[Mapping[str, Any]]) -> str:
    """Return camera_id from ChromaDB metadata, defaulting to 'cam1' for legacy records."""
    raw = (metadata or {}).get("camera_id")
    cleaned = str(raw).strip() if raw is not None else ""
    return cleaned or "cam1"


def parse_event_timestamp(timestamp: Any) -> Optional[datetime]:
    """Parse a 'YYYYMMDD_HHMMSS' timestamp string into a datetime, or None if invalid."""
    if not isinstance(timestamp, str):
        return None
    cleaned = timestamp.strip()
    if not cleaned:
        return None
    try:
        return datetime.strptime(cleaned, TIMESTAMP_FORMAT)
    except ValueError:
        return None


def cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    """Compute cosine similarity between two embedding vectors, returning 0.0 if invalid."""
    if vec_a is None or vec_b is None:
        return 0.0
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape[0] == 0 or a.shape[0] != b.shape[0]:
        return 0.0
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _resolve_embedding(
    embeddings: Any,
    index: int,
    event_id: str,
) -> Optional[np.ndarray]:
    """Look up an item's embedding from either an id->vector mapping or an aligned sequence."""
    if embeddings is None:
        return None
    if isinstance(embeddings, Mapping):
        vec = embeddings.get(event_id)
        return None if vec is None else np.asarray(vec, dtype=np.float64)
    if index < len(embeddings):
        vec = embeddings[index]
        return None if vec is None else np.asarray(vec, dtype=np.float64)
    return None


def group_multicam_results(
    results: Sequence[dict[str, Any]],
    embeddings: Any,
    time_window_sec: float = 15,
    min_cross_cam_sim: float = 0.65,
) -> list[dict[str, Any]]:
    """
    Cluster retrieved alert matches across distinct camera_id values.

    Two records are eligible to belong to the same multi-camera group when:
      1. Their camera_id values differ (cam_a != cam_b),
      2. Footage seconds differ by <= time_window_sec when both are present;
         otherwise use wall-clock timestamps (YYYYMMDD_HHMMSS), AND
      3. Cosine similarity between their caption embeddings is >= min_cross_cam_sim.

    Enforces distinct camera_ids per cluster and clique-level consistency across
    all cross-camera member pairs, then ranks groups by highest query similarity.
    """
    if not results:
        return []

    n = len(results)
    cameras: list[str] = []
    timestamps: list[Optional[datetime]] = []
    video_times = []
    vectors: list[Optional[np.ndarray]] = []
    event_ids: list[str] = []

    for idx, item in enumerate(results):
        meta = item.get("metadata") or {}
        event_id = str(item.get("id", f"item_{idx}"))
        event_ids.append(event_id)
        cameras.append(get_camera_id(meta))
        timestamps.append(parse_event_timestamp(meta.get("timestamp", "")))
        value = meta.get("video_timestamp_sec")
        video_times.append(float(value) if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 else None)
        vectors.append(_resolve_embedding(embeddings, idx, event_id))

    # Precompute valid cross-camera pairwise edges.
    valid_pairs: dict[tuple[int, int], tuple[float, float]] = {}
    candidate_edges: list[tuple[float, float, str, str, int, int]] = []

    for i in range(n):
        if vectors[i] is None:
            continue
        for j in range(i + 1, n):
            if cameras[i] == cameras[j]:
                continue
            if vectors[j] is None:
                continue

            if video_times[i] is not None and video_times[j] is not None:
                dt_sec = abs(video_times[i] - video_times[j])
            elif timestamps[i] is not None and timestamps[j] is not None:
                dt_sec = abs((timestamps[i] - timestamps[j]).total_seconds())
            else:
                continue
            if dt_sec > time_window_sec:
                continue

            emb_sim = cosine_similarity(vectors[i], vectors[j])
            if emb_sim < min_cross_cam_sim:
                continue

            valid_pairs[(i, j)] = (emb_sim, dt_sec)
            id_lo, id_hi = sorted((event_ids[i], event_ids[j]))
            candidate_edges.append((-emb_sim, dt_sec, id_lo, id_hi, i, j))

    # Merge strongest cross-camera pairs first while keeping camera_ids unique per cluster.
    candidate_edges.sort()
    parent = list(range(n))
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    cluster_cameras: dict[int, set[str]] = {i: {cameras[i]} for i in range(n)}

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for _, _, _, _, i, j in candidate_edges:
        root_a = find(i)
        root_b = find(j)
        if root_a == root_b:
            continue
        if not cluster_cameras[root_a].isdisjoint(cluster_cameras[root_b]):
            continue

        # Require every pair across the two clusters to satisfy all cross-camera criteria.
        all_compatible = all(
            (min(u, v), max(u, v)) in valid_pairs
            for u in clusters[root_a]
            for v in clusters[root_b]
        )
        if not all_compatible:
            continue

        if len(clusters[root_a]) < len(clusters[root_b]):
            root_a, root_b = root_b, root_a

        parent[root_b] = root_a
        clusters[root_a].extend(clusters[root_b])
        cluster_cameras[root_a].update(cluster_cameras[root_b])
        del clusters[root_b]
        del cluster_cameras[root_b]

    grouped_incidents: list[dict[str, Any]] = []
    for member_indices in clusters.values():
        member_items = [results[idx] for idx in member_indices]
        member_items.sort(
            key=lambda item: (
                -(item["similarity"] if item.get("similarity") is not None else -1.0),
                get_camera_id(item.get("metadata")),
                str((item.get("metadata") or {}).get("timestamp", "")),
                str(item.get("id", "")),
            )
        )

        member_cameras = [get_camera_id(item.get("metadata")) for item in member_items]
        member_ids = [str(item.get("id", "")) for item in member_items]
        sim_values = [item["similarity"] for item in member_items if item.get("similarity") is not None]
        best_similarity = max(sim_values) if sim_values else None
        latest_timestamp = max(
            (str((item.get("metadata") or {}).get("timestamp", "")) for item in member_items),
            default="",
        )
        all_resolved = all(
            (item.get("metadata") or {}).get("resolution_status", "UNRESOLVED") == "RESOLVED"
            for item in member_items
        )

        grouped_incidents.append(
            {
                "group_id": "__".join(sorted(member_ids)),
                "items": member_items,
                "cameras": sorted(set(member_cameras)),
                "event_ids": member_ids,
                "is_multicam": len(set(member_cameras)) >= 2,
                "best_similarity": best_similarity,
                "latest_timestamp": latest_timestamp,
                "resolution_status": "RESOLVED" if all_resolved else "UNRESOLVED",
            }
        )

    # Sort deterministically: primary by best_similarity desc, secondary by latest_timestamp desc, tertiary by group_id asc.
    grouped_incidents.sort(key=lambda group: group["group_id"])
    grouped_incidents.sort(key=lambda group: group["latest_timestamp"], reverse=True)
    grouped_incidents.sort(
        key=lambda group: (
            1 if group["best_similarity"] is not None else 0,
            group["best_similarity"] if group["best_similarity"] is not None else 0.0,
        ),
        reverse=True,
    )

    return grouped_incidents


def mark_group_resolved(collection, items: Sequence[dict[str, Any]]) -> list[str]:
    """Update resolution_status to RESOLVED in ChromaDB for all items in a cluster."""
    if not items:
        return []

    ids: list[str] = []
    updated_metadatas: list[dict[str, Any]] = []
    for item in items:
        event_id = str(item["id"])
        updated_meta = dict(item.get("metadata") or {})
        updated_meta["resolution_status"] = "RESOLVED"
        ids.append(event_id)
        updated_metadatas.append(updated_meta)

    with resolution_lock():
        collection.update(ids=ids, metadatas=updated_metadatas)
    return ids

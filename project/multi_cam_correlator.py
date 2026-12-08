"""
ARGUS / Auto-Find: Multi-Camera Alert Correlation Helpers
=========================================================
Deterministic cross-camera grouping and batch resolution helpers for
retrieved abandoned-item alerts. Individual ChromaDB records are always
preserved; correlation happens dynamically at query/display time.
"""

from datetime import datetime
import re
from typing import Any, Mapping, Optional, Sequence

import math
from alert_io import resolution_lock
import numpy as np


TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"

_BAG_SUBTYPE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "backpack": ("backpack", "rucksack", "knapsack", "daypack", "bookbag"),
    "handbag": ("handbag", "purse", "tote", "satchel", "clutch", "pocketbook"),
    "suitcase": ("suitcase", "luggage", "carry-on", "carryon", "valise", "trolley"),
    "duffel": ("duffel", "duffle", "gym bag", "sport bag", "weekender"),
    "briefcase": ("briefcase", "messenger bag", "laptop bag", "laptop sleeve", "folio"),
}
_GENERIC_BAG_TERMS = ("bag", "baggage")
_SPECIFIC_NON_BAG_TERMS: dict[str, tuple[str, ...]] = {
    "umbrella": ("umbrella", "parasol"),
    "table": ("table", "desk"),
    "chair": ("chair", "stool"),
    "bench": ("bench",),
    "phone": ("telephone", "cellphone", "cell phone", "handset", "phone"),
    "shoe": ("shoe", "sneaker", "boot"),
    "keychain": ("keychain", "keyring"),
    "bottle": ("bottle", "canister", "urn"),
}
_PERSON_TERMS = ("person", "man", "woman", "pedestrian", "individual")

# Surface/background clauses whose colors describe the environment rather than the item itself.
_BACKGROUND_CLAUSE_RE = re.compile(
    r"\b(?:on|onto|upon|over|beside|against|above|across|in front of)\s+"
    r"(?:top of\s+)?(?:a|an|the|some)?\s*"
    r"[^.!?;]*(?:floor|tiles?|tiling|pavement|sidewalk|ground|concrete|asphalt|wall|background|backdrop|chair|bench|seat|steps?)",
    re.IGNORECASE,
)

# Color tokens normalized into coarse visual families for cross-camera consistency.
_COLOR_CANONICAL: dict[str, str] = {
    "black": "black",
    "charcoal": "black",
    "grey": "gray",
    "gray": "gray",
    "silver": "white",
    "white": "white",
    "cream": "white",
    "beige": "tan",
    "tan": "tan",
    "khaki": "tan",
    "brown": "brown",
    "crimson": "red",
    "maroon": "red",
    "red": "red",
    "purple": "purple",
    "violet": "purple",
    "pink": "pink",
    "orange": "orange",
    "yellow": "yellow",
    "gold": "yellow",
    "navy": "blue",
    "blue": "blue",
    "green": "green",
    "olive": "green",
}
_DARK_SHADE_COMPATIBLE = {"black", "gray", "blue", "brown", "purple"}
_COLOR_ADJACENT_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"black", "gray"}),
    frozenset({"tan", "brown"}),
    frozenset({"red", "purple", "pink"}),
)
_FEATURE_TOKENS = (
    "strap",
    "straps",
    "stripe",
    "stripes",
    "handle",
    "handles",
    "buckle",
    "buckles",
    "zipper",
    "zippered",
    "pocket",
    "pockets",
    "wheel",
    "wheels",
    "wheeled",
    "leather",
    "canvas",
    "hard-shell",
    "hardshell",
    "lettering",
    "logo",
)
_CARRIED_MARKERS = ("being carried", "slung over", "in their hand", "carrying ", "holding ")
_STATIONARY_MARKERS = ("laying ", "lying ", "resting ", "left ", "sitting ", "propped ", "leaning ")


def _strip_background_surface_phrases(text: str) -> str:
    """Remove trailing floor/wall/sidewalk context so environment colors do not mask item colors."""
    return _BACKGROUND_CLAUSE_RE.sub(" ", text)


def _extract_object_type(caption: str) -> Optional[str]:
    """Extract canonical item category from a caption, or None when absent."""
    low = caption.lower().strip()
    if not low:
        return None

    # Check specific bag subtypes first.
    best_match: Optional[tuple[int, str]] = None
    for canon, terms in _BAG_SUBTYPE_SYNONYMS.items():
        for term in terms:
            m = re.search(rf"\b{re.escape(term)}\b", low)
            if m and (best_match is None or m.start() < best_match[0]):
                best_match = (m.start(), canon)
    if best_match is not None:
        return best_match[1]

    # Check explicit non-bag objects (e.g., umbrella, table, phone, shoe).
    for canon, terms in _SPECIFIC_NON_BAG_TERMS.items():
        for term in terms:
            if re.search(rf"\b{re.escape(term)}\b", low):
                return canon

    if any(re.search(rf"\b{re.escape(term)}\b", low) for term in _GENERIC_BAG_TERMS):
        return "bag"

    lead = low.split(".")[0][:45]
    if any(re.search(rf"\b{re.escape(term)}\b", lead) for term in _PERSON_TERMS):
        return "person"
    return None


def _are_object_types_compatible(type_a: Optional[str], type_b: Optional[str]) -> bool:
    """Ensure distinct specific bag types or non-bag objects never falsely merge."""
    if type_a is None or type_b is None:
        return True
    if type_a == type_b:
        return True
    bag_subtypes = set(_BAG_SUBTYPE_SYNONYMS.keys())
    if type_a == "bag" and type_b in bag_subtypes:
        return True
    if type_b == "bag" and type_a in bag_subtypes:
        return True
    return False


def _extract_item_colors(caption: str) -> tuple[set[str], bool]:
    """Return (canonical_colors, saw_standalone_dark) from the foreground item description."""
    fg = _strip_background_surface_phrases(caption).lower()
    # Ignore person clothing phrases like 'gray striped shirt and khaki pants'.
    fg = re.sub(r"\bwearing\s+[^.,;]+", " ", fg)
    colors: set[str] = set()
    for word, canon in _COLOR_CANONICAL.items():
        if re.search(rf"\b{re.escape(word)}\b", fg):
            colors.add(canon)
    has_dark = bool(re.search(r"\bdark(?:er|-colored)?\b", fg)) and not any(
        re.search(rf"\bdark\s+{hue}\b", fg) for hue in _COLOR_CANONICAL
    )
    return colors, has_dark


def _are_colors_compatible(
    colors_a: set[str],
    dark_a: bool,
    colors_b: set[str],
    dark_b: bool,
) -> bool:
    """Return False when both captions specify clearly conflicting foreground item colors."""
    if not colors_a and not colors_b:
        return True
    if not colors_a:
        return (not dark_a) or bool(colors_b & _DARK_SHADE_COMPATIBLE)
    if not colors_b:
        return (not dark_b) or bool(colors_a & _DARK_SHADE_COMPATIBLE)
    if colors_a & colors_b:
        return True
    for group in _COLOR_ADJACENT_GROUPS:
        if (colors_a & group) and (colors_b & group):
            return True
    if dark_a and (colors_b & _DARK_SHADE_COMPATIBLE):
        return True
    if dark_b and (colors_a & _DARK_SHADE_COMPATIBLE):
        return True
    return False


def _extract_caption_profile(caption: str) -> dict[str, Any]:
    """Build lightweight structured attribute signature from a caption."""
    cleaned = str(caption or "").strip()
    if not cleaned:
        return {"has_text": False, "obj_type": None, "colors": set(), "has_dark": False, "tokens": set(), "pose": None}
    low = cleaned.lower()
    obj_type = _extract_object_type(cleaned)
    colors, has_dark = _extract_item_colors(cleaned)

    tokens: set[str] = set()
    if obj_type:
        tokens.add(f"type:{'bag' if obj_type in _BAG_SUBTYPE_SYNONYMS else obj_type}")
        if obj_type != "bag":
            tokens.add(f"sub:{obj_type}")
    for c in colors:
        tokens.add(f"col:{c}")
    for feat in _FEATURE_TOKENS:
        if re.search(rf"\b{re.escape(feat)}\b", low):
            tokens.add(f"feat:{feat.rstrip('s')}")

    carried = any(m in low for m in _CARRIED_MARKERS)
    stationary = any(m in low for m in _STATIONARY_MARKERS)
    pose = "carried" if (carried and not stationary) else ("stationary" if stationary else None)

    return {
        "has_text": True,
        "obj_type": obj_type,
        "colors": colors,
        "has_dark": has_dark,
        "tokens": tokens,
        "pose": pose,
    }


def _compute_attribute_similarity(prof_a: dict[str, Any], prof_b: dict[str, Any]) -> float:
    """
    Compute structured [0, 1] attribute similarity combining object-type agreement,
    foreground color Jaccard (with adjacent warm/dark shade credit), pose match,
    and physical feature overlap.
    """
    type_a, type_b = prof_a["obj_type"], prof_b["obj_type"]
    if type_a and type_b:
        type_score = 1.0 if type_a == type_b else 0.75
    else:
        type_score = 0.5

    col_a, col_b = prof_a["colors"], prof_b["colors"]
    if col_a and col_b:
        inter = float(len(col_a & col_b))
        if inter == 0.0:
            for group in _COLOR_ADJACENT_GROUPS:
                if (col_a & group) and (col_b & group):
                    inter = 0.5
                    break
        color_score = min(1.0, inter / float(len(col_a | col_b)))
    elif not col_a and not col_b:
        color_score = 0.5
    else:
        has_dark_match = (prof_a["has_dark"] and bool(col_b & _DARK_SHADE_COMPATIBLE)) or (
            prof_b["has_dark"] and bool(col_a & _DARK_SHADE_COMPATIBLE)
        )
        color_score = 0.75 if has_dark_match else 0.35

    pose_a, pose_b = prof_a["pose"], prof_b["pose"]
    if pose_a and pose_b:
        pose_score = 1.0 if pose_a == pose_b else 0.0
    elif not pose_a and not pose_b:
        pose_score = 0.65
    else:
        pose_score = 0.5

    feat_a = {t for t in prof_a["tokens"] if t.startswith("feat:")}
    feat_b = {t for t in prof_b["tokens"] if t.startswith("feat:")}
    if feat_a and feat_b:
        feat_score = len(feat_a & feat_b) / len(feat_a | feat_b)
    elif not feat_a and not feat_b:
        feat_score = 0.5
    else:
        feat_score = 0.25

    return 0.40 * type_score + 0.35 * color_score + 0.15 * pose_score + 0.10 * feat_score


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
         otherwise use wall-clock timestamps (YYYYMMDD_HHMMSS),
      3. Cosine similarity between their caption embeddings is >= min_cross_cam_sim, AND
      4. When caption text is available, object types and foreground colors are
         consistent and the combined embedding + attribute + temporal score clears
         min_cross_cam_sim.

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
    profiles: list[dict[str, Any]] = []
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
        profiles.append(_extract_caption_profile(str(item.get("document") or "")))

    # Precompute valid cross-camera pairwise edges.
    valid_pairs: dict[tuple[int, int], tuple[float, float]] = {}
    candidate_edges: list[tuple[float, float, str, str, int, int]] = []
    safe_window = max(1e-6, float(time_window_sec))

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
            prof_i = profiles[i]
            prof_j = profiles[j]
            pair_score = emb_sim
            if prof_i["has_text"] and prof_j["has_text"]:
                # Allow a narrow 0.03 synonym tolerance only when attributes + temporal proximity clear min_cross_cam_sim.
                if emb_sim < max(0.0, min_cross_cam_sim - 0.03):
                    continue
                if not _are_object_types_compatible(prof_i["obj_type"], prof_j["obj_type"]):
                    continue
                if not _are_colors_compatible(
                    prof_i["colors"], prof_i["has_dark"],
                    prof_j["colors"], prof_j["has_dark"],
                ):
                    continue
                if prof_i["pose"] and prof_j["pose"] and prof_i["pose"] != prof_j["pose"]:
                    continue

                attr_sim = _compute_attribute_similarity(prof_i, prof_j)
                temporal_sim = max(0.0, 1.0 - (dt_sec / safe_window))
                # Combined correlation confidence blends semantics, attributes, and synchrony.
                pair_score = 0.72 * emb_sim + 0.16 * attr_sim + 0.12 * temporal_sim
                if pair_score < min_cross_cam_sim:
                    continue
            elif emb_sim < min_cross_cam_sim:
                continue

            valid_pairs[(i, j)] = (pair_score, dt_sec)
            id_lo, id_hi = sorted((event_ids[i], event_ids[j]))
            candidate_edges.append((-pair_score, dt_sec, id_lo, id_hi, i, j))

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

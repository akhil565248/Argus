"""
Auto-Find: Phase 2 — VLM Semantic Captioning (Background Watcher)
=================================================================
Polls ./alerts/ for metadata JSON files left by Phase 1 and sends each
abandoned-item crop to a local Ollama vision-language model for a concise,
visual-only description.  The result is written back atomically so Phase 3
never reads a partial file.

Usage:
    python phase2_vlm.py                                 # watches ./alerts/ (batch_size=4)
    python phase2_vlm.py --once --batch-size 2           # process pending alerts once in batches
    Ctrl+C to stop gracefully.
"""

import argparse
import glob
import json
import os
import re
import sys
import time
from alert_io import atomic_write_json, resolve_crop_path
from datetime import datetime
from typing import Optional

import ollama

# ─────────────────────────────────────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "moondream"                       # swap to "llava" if needed
ALERTS_DIR = os.path.join(PROJECT_ROOT, "alerts")
POLL_INTERVAL = 2.0                            # seconds between scans
DEFAULT_BATCH_SIZE = 4

VLM_PROMPT = (
    "Describe the bag or object in this image, including its type, "
    "dominant color, size or style, straps, and the immediate floor, "
    "pavement, or seat surface around it."
)


# ─────────────────────────────────────────────────────────────────────────────
#  Core logic
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_alerts_dir(alerts_dir: Optional[str] = None) -> str:
    """Resolve target alerts directory from argument, env override, or default ALERTS_DIR."""
    if alerts_dir:
        return os.path.abspath(alerts_dir)
    env_dir = os.environ.get("ARGUS_ALERTS_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    return ALERTS_DIR


def _resolve_crop_path(raw_path: str, alerts_dir: Optional[str] = None) -> str:
    """Resolve item_crop_path relative to PROJECT_ROOT or alerts_dir if not absolute."""
    return resolve_crop_path(raw_path, alerts_dir)


def _atomic_write_json(json_path: str, payload: dict) -> None:
    """Write JSON atomically via a sibling .tmp file and os.replace()."""
    atomic_write_json(json_path, payload)


def _trim_to_sentences(text: str, max_sentences: int = 2) -> str:
    """Keep at most max_sentences complete sentences from the model output."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return ""
    sentences = re.findall(r"[^.!?]+[.!?]", cleaned)
    if sentences:
        return " ".join(s.strip() for s in sentences[:max_sentences])
    return cleaned


def process_alert(json_path: str, alerts_dir: Optional[str] = None) -> bool:
    """Read one metadata JSON, run VLM inference, and write back atomically."""

    # ── 1. Load metadata ────────────────────────────────────────────────────
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        print(f"[WARN] Cannot read {json_path}: {exc}")
        # Phase 1 may still be writing the file — skip silently, retry later.
        return False

    if not isinstance(metadata, dict) or metadata.get("status") != "pending_vlm_review":
        return False

    # ── 2. Validate the item crop ────────────────────────────────────────────
    raw_crop_path = metadata.get("item_crop_path")
    if not isinstance(raw_crop_path, str) or not raw_crop_path.strip():
        print(f"[WARN] Crop missing for {os.path.basename(json_path)}, skipping.")
        return False

    resolved_alerts_dir = alerts_dir if alerts_dir is not None else os.path.dirname(os.path.abspath(json_path))
    crop_path = _resolve_crop_path(raw_crop_path, alerts_dir=resolved_alerts_dir)
    if not os.path.isfile(crop_path):
        print(f"[WARN] Crop missing for {os.path.basename(json_path)}, skipping.")
        return False

    # ── 3. VLM inference via local Ollama ────────────────────────────────────
    print(f"[VLM]  Processing {os.path.basename(json_path)} ...")
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": VLM_PROMPT,
                    "images": [crop_path],
                }
            ],
            options={"temperature": 0.1, "num_predict": 100, "repeat_penalty": 1.1},
        )
        caption = _trim_to_sentences(response["message"]["content"].strip(), max_sentences=2)
        if not caption:
            raise ValueError("Empty caption returned by VLM.")
    except Exception as exc:
        print(f"[ERROR] Ollama inference failed for {os.path.basename(json_path)}: {exc}")
        return False

    # ── 4. Atomic JSON update ────────────────────────────────────────────────
    metadata["semantic_caption"] = caption
    metadata["vlm_model"] = MODEL_NAME
    metadata["vlm_processed_at"] = datetime.now().strftime("%Y%m%d_%H%M%S")
    metadata["status"] = "vlm_completed"

    _atomic_write_json(json_path, metadata)

    print(f"[DONE] {os.path.basename(json_path)} -> \"{caption}\"")
    return True


def find_pending_alerts(alerts_dir: Optional[str] = None) -> list[str]:
    """Return sorted alert metadata paths currently in 'pending_vlm_review' status."""
    target_dir = _resolve_alerts_dir(alerts_dir)
    pattern = os.path.join(target_dir, "alert_*_metadata_*.json")
    pending_paths: list[str] = []

    for json_path in sorted(glob.glob(pattern)):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            print(f"[WARN] Cannot read {json_path}: {exc}")
            continue
        if isinstance(metadata, dict) and metadata.get("status") == "pending_vlm_review":
            pending_paths.append(json_path)

    return pending_paths


def process_pending_alerts(
    alerts_dir: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """
    Process pending 'pending_vlm_review' alerts in bounded batches of batch_size.
    Returns the total number of alerts successfully updated to 'vlm_completed'.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    target_dir = _resolve_alerts_dir(alerts_dir)
    pending_paths = find_pending_alerts(alerts_dir=target_dir)
    if not pending_paths:
        return 0

    total_pending = len(pending_paths)
    total_batches = (total_pending + batch_size - 1) // batch_size
    processed_count = 0

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        batch = pending_paths[start : start + batch_size]
        print(
            f"[BATCH {batch_idx + 1}/{total_batches}] "
            f"Processing {len(batch)} pending alert(s) (batch_size={batch_size}) ..."
        )
        batch_done = 0
        for json_path in batch:
            if process_alert(json_path, alerts_dir=target_dir):
                batch_done += 1
                processed_count += 1
        print(
            f"[BATCH {batch_idx + 1}/{total_batches}] "
            f"Completed {batch_done}/{len(batch)} alert(s)."
        )

    return processed_count


# ─────────────────────────────────────────────────────────────────────────────
#  CLI & Main loop
# ─────────────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    """Parse CLI arguments for Phase 2 VLM captioning."""
    parser = argparse.ArgumentParser(
        description="Auto-Find Phase 2 — VLM Semantic Captioning"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Maximum pending alerts per bounded batch (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process all currently pending alerts in batches and exit",
    )
    parser.add_argument(
        "--alerts-dir",
        default=None,
        help="Optional alerts directory override (default: ./alerts or ARGUS_ALERTS_DIR)",
    )
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    target_dir = _resolve_alerts_dir(args.alerts_dir)

    print("=" * 60)
    print("Auto-Find · Phase 2 — VLM Semantic Captioning")
    print(f"  Model      : {MODEL_NAME}")
    print(f"  Watch      : {os.path.abspath(target_dir)}")
    print(f"  Batch Size : {args.batch_size}")
    print(f"  Mode       : {'single-pass (--once)' if args.once else f'watch (poll every {POLL_INTERVAL}s)'}")
    print("=" * 60)

    if args.once:
        processed = process_pending_alerts(
            alerts_dir=target_dir,
            batch_size=args.batch_size,
        )
        if processed == 0:
            print("[BATCH] No pending_vlm_review alerts found.")
        print(f"[EXIT] Phase 2 --once complete ({processed} alert(s) processed).")
        return

    print("Waiting for alerts …  (Ctrl+C to stop)\n")

    try:
        while True:
            process_pending_alerts(
                alerts_dir=target_dir,
                batch_size=args.batch_size,
            )
            time.sleep(POLL_INTERVAL)
    except KeyboardInterrupt:
        print("\n[EXIT] Phase 2 watcher stopped gracefully.")
        sys.exit(0)


if __name__ == "__main__":
    main()

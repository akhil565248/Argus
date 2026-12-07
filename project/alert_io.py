"""Shared alert publication, legacy crop resolution, and local DB coordination."""

import json
import os
import tempfile
import time
from filelock import FileLock

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def atomic_write_json(path, payload):
    fd, temporary = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp",
                                     dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=4)
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                # Windows can briefly deny replacement while a reader or
                # another replacement holds the destination. Retry the same
                # complete temp file; never expose partially written JSON.
                if os.name != "nt" or attempt == 5:
                    raise
                time.sleep(0.01 * (2 ** attempt))
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def resolve_crop_path(raw_path, alerts_dir=None):
    normalized = os.path.normpath(raw_path.replace("\\", os.sep).replace("/", os.sep))
    if os.path.isabs(normalized):
        return normalized
    candidates = []
    if alerts_dir:
        directory = os.path.abspath(alerts_dir)
        candidates.extend([os.path.join(directory, os.path.basename(normalized)),
                           os.path.join(directory, normalized),
                           os.path.join(os.path.dirname(directory), normalized)])
    candidates.append(os.path.join(PROJECT_ROOT, normalized))
    return next((os.path.abspath(p) for p in candidates if os.path.isfile(p)),
                os.path.abspath(candidates[-1]))


def resolution_lock():
    # All local indexer and UI processes use the same OS-backed lock, including
    # processes launched from different working directories or with DB aliases.
    return FileLock(os.path.join(tempfile.gettempdir(), "autofind-resolution.lock"))

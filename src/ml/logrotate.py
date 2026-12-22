"""Size-bounded rotation for append-only JSONL logs (#2374).

Per-agent transcripts and run samples used to grow without a cap, so one
long soak could fill the disk. This is the same best-effort shift the
conductor's metrics log does: path -> path.1 -> ... up to `keep` segments.
"""

import os


def rotate(path, max_bytes, keep):
    """Shift `path` to `path.1` when it holds at least `max_bytes`.

    Best effort: a file another process holds open, or a full disk, stays
    where it is and the caller keeps appending. Returns True when it moved.
    """
    if max_bytes <= 0:
        return False
    try:
        if os.path.getsize(path) < max_bytes:
            return False
    except OSError:
        return False
    keep = max(1, keep)
    for index in range(keep - 1, 0, -1):
        source = f"{path}.{index}"
        if not os.path.exists(source):
            continue
        try:
            os.replace(source, f"{path}.{index + 1}")
        except OSError:
            # The segments below did not move, so shifting one of them here
            # would overwrite this one.
            return False
    try:
        os.replace(path, f"{path}.1")
    except OSError:
        return False
    try:
        os.remove(f"{path}.{keep + 1}")
    except OSError:
        pass
    return True

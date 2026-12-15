"""Stat-based checkpoint change detection for the conductor (#75).

Stdlib only. os.stat metadata (mtime_ns, size) decides whether a file moved;
hashlib.sha256 is computed only for those files, in bounded chunks. No plugin
or torch import happens at module load.
"""

import hashlib
import os
import time

_CHUNK = 1 << 20
_SUFFIXES = (".pt", ".json")


def canonical_path(path):
    """One spelling for a path, whatever root spelling the caller used.

    The watcher builds keys with os.path.join from the raw watch root, so a
    root of ``C:/...`` or ``./...`` produced mixed keys that never matched
    the normalized checkpoint paths from pathlib (#1976).

    A junction root or a differently cased spelling names the same file,
    so the path is resolved to its real target and case-folded too: two
    spellings must never become two keys (#2031).
    """
    return os.path.normcase(os.path.realpath(str(path)))


def _hash_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CheckpointWatcher:
    """Report checkpoint files added or changed since the last scan.

    The first poll records a baseline and reports nothing. Later polls are
    gated by ``interval`` seconds measured with time.monotonic().
    """

    def __init__(self, directory, interval=5.0):
        self.directory = str(directory)
        self.interval = float(interval)
        self._baseline = None
        self._last_scan = None

    def _snapshot(self):
        found = {}
        for root, dirs, names in os.walk(self.directory):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in names:
                if name.startswith(".") or name.endswith(".tmp"):
                    continue
                if not name.endswith(_SUFFIXES):
                    continue
                path = canonical_path(os.path.join(root, name))
                try:
                    st = os.stat(path)
                    if not os.path.isfile(path):
                        continue
                except OSError:
                    continue
                found[path] = (st.st_mtime_ns, st.st_size)
        return found

    def note_write(self, path):
        """Record a file this process just wrote as the new baseline.

        A self-written checkpoint is not an external change: without this
        the next poll reports it and the conductor restarts the agent that
        wrote it (#1350).
        """
        if self._baseline is None:
            return
        path = canonical_path(path)
        try:
            st = os.stat(path)
        except OSError:
            self._baseline.pop(path, None)
            return
        self._baseline[path] = (st.st_mtime_ns, st.st_size)

    def requeue(self, path):
        """Forget a reported change so the next poll reports it again.

        poll() commits the new metadata before the caller knows whether it
        could apply the change. A failed reload calls this so the file stays
        visible instead of waiting for another write (#1353).
        """
        if self._baseline is not None:
            self._baseline.pop(canonical_path(path), None)

    def poll(self):
        now = time.monotonic()
        if self._baseline is not None and now - self._last_scan < self.interval:
            return []
        current = self._snapshot()
        previous = self._baseline
        if previous is None:
            self._baseline = current
            self._last_scan = now
            return []
        changed = [
            (path, _hash_file(path))
            for path, meta in current.items()
            if previous.get(path) != meta
        ]
        # Hash before committing: a transient read error must leave the change
        # visible to the next poll instead of silencing it forever.
        self._baseline = current
        self._last_scan = now
        return changed

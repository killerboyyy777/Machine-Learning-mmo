"""Default-safe retention for a conductor base dir (#2242).

A reusable base dir keeps state from every finished run: lineage dirs with
a checkpoint copy each, per-agent checkpoint dirs and a registry snapshot
that grows with history. Retention keeps what a resume could need (every
live row) plus a bounded tail of finished lineages.

A run marker is a plain file naming a live pid, so a caller can delete the
directory it lives in; a crashed run's marker is cleared once the pid is
gone. An OS advisory lock is held only for the prune itself, so two
starters cannot prune at the same time and a live run is never touched.
"""

import os
import uuid
from pathlib import Path

RUN_LOCK_NAME = "run.lock"
RUN_MARKER_GLOB = "run.*.marker"
# Finished rows and lineages kept across runs. Live rows are always kept
# on top of this, so a resume never loses state it may restart.
KEEP_FINISHED = 128
# Ceiling for the lineage tree. Oldest finished lineages go first; live
# rows stay even when they alone exceed it.
MAX_LINEAGE_BYTES = 512 * 1024 * 1024
# An append-only run log rotates once it passes this, keeping two older
# segments, so soak.log cannot grow without bound.
LOG_ROTATE_BYTES = 64 * 1024 * 1024
LOG_KEEP = 2


def _lock_file(fh):
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(fh):
    if os.name == "nt":
        import msvcrt

        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class RunLock:
    """Exclusive advisory lock for one conductor base dir.

    A second conductor on the same dir gets ``False`` from acquire() and
    skips retention, so the first one keeps every file it may still be
    writing. The lock file itself is harmless: without a holder it blocks
    nothing.
    """

    def __init__(self, base_dir):
        self.path = Path(base_dir) / RUN_LOCK_NAME
        self._fh = None

    def acquire(self):
        """Take the lock without waiting; True when this object holds it."""
        if self._fh is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+b")
        try:
            if fh.seek(0, os.SEEK_END) == 0:
                # msvcrt locks a byte range, and an empty file has none.
                fh.write(b"\0")
                fh.flush()
            _lock_file(fh)
        except OSError:
            fh.close()
            return False
        self._fh = fh
        return True

    def release(self):
        """Drop the lock; the OS would do it at exit anyway."""
        if self._fh is None:
            return
        try:
            _unlock_file(self._fh)
        finally:
            self._fh.close()
            self._fh = None


def _pid_alive(pid):
    """True when the process exists (or its state cannot be read).

    Only a definite "no such process" is False: access denied and every
    unknown case count as alive, which at worst delays pruning.
    """
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return True
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            # 5 is ERROR_ACCESS_DENIED: it exists but is not ours.
            return ctypes.get_last_error() == 5
        try:
            code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
                return code.value == 259  # STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


class RunMarker:
    """A file that says one conductor is alive in a base dir.

    Unlike the lock it holds no open handle, so a test or a caller can
    delete the directory it lives in. A crashed run leaves the file, and
    the next check clears it once the pid is gone.
    """

    def __init__(self, base_dir):
        self.path = Path(base_dir) / (f"run.{os.getpid()}.{uuid.uuid4().hex}.marker")

    def claim(self):
        """Write this conductor's marker atomically."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(str(os.getpid()), encoding="ascii")
        os.replace(tmp, self.path)

    def release(self):
        """Remove this conductor's marker; a missing one is already fine."""
        try:
            self.path.unlink()
        except OSError:
            pass


def other_run_active(base_dir, own_marker):
    """True while a live conductor other than this one owns base_dir.

    Stale markers are removed as they are found. An unreadable marker
    counts as active: pruning history is cheap to delay and expensive to
    get wrong.
    """
    base = Path(base_dir)
    try:
        markers = list(base.glob(RUN_MARKER_GLOB))
    except OSError:
        return True
    own = Path(own_marker)
    for path in markers:
        if path == own:
            continue
        try:
            pid = int(path.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            return True
        if _pid_alive(pid):
            return True
        try:
            path.unlink()
        except OSError:
            return True
    return False


def rotate_log(path, max_bytes=LOG_ROTATE_BYTES, keep=LOG_KEEP):
    """Shift an oversized append-only log to .1 before a run opens it.

    Best effort: a file another process holds open, or a full disk, stays
    where it is and the run keeps appending. Returns True when it moved.
    """
    try:
        if os.path.getsize(path) < max_bytes:
            return False
    except OSError:
        return False
    for index in range(keep - 1, 0, -1):
        source = f"{path}.{index}"
        if os.path.exists(source):
            try:
                os.replace(source, f"{path}.{index + 1}")
            except OSError:
                return False
    try:
        os.replace(path, f"{path}.1")
    except OSError:
        return False
    return True

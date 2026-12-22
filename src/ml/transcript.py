"""Durable action-level transcripts for agent episodes (#624).

runlog records run identity and scalar metric samples, but every per-step
detail - the observation vector, the action chosen, the reward, the elapsed
time - is collapsed into a single episode event and discarded. That makes a
reported exploit impossible to replay. A transcript is the missing piece:
one JSON line per step, written as it happens, so a finding can be shipped
with the exact trajectory that produced it.

Writing is opt-in and additive: nothing is recorded unless a writer is
handed to the agent, and a transcript failure never disturbs the run.
"""

import json
import math
import os
import time

from .logrotate import rotate

# Fields a recorded step can carry. Every row the writer emits has at least
# incarnation and elapsed_s, so any payload it accepts is still a row; a
# parsed object with none of these is not one. The shape has to be checked
# after the parse because some interpreters turn a deeply nested corrupt
# line into a dict instead of raising RecursionError (#2333).
STEP_FIELDS = frozenset(
    {
        "agent_id",
        "episode",
        "step",
        "prev_obs",
        "action",
        "reward",
        "obs",
        "done",
        "info",
        "incarnation",
        "elapsed_s",
    }
)


def _is_step_row(row):
    """Whether a parsed JSON line has the shape of a transcript row."""
    return isinstance(row, dict) and not STEP_FIELDS.isdisjoint(row)


# A transcript is one line per step (about 2.4 KB with a 228-float
# observation), so an unbounded file reached tens of GB in a day of soak.
# Rotate at 64 MB and keep two older segments: at most 192 MB per agent.
TRANSCRIPT_MAX_BYTES = 64 * 1024 * 1024
TRANSCRIPT_KEEP = 2


def _json_line(obj):
    return json.dumps(obj, sort_keys=True, default=str) + "\n"


def _rotated_segments(path):
    """Rotated segments of a JSONL log, oldest first.

    The writer shifts path -> path.1 -> ..., so the highest existing suffix
    holds the oldest data.
    """
    directory = os.path.dirname(path) or "."
    base = os.path.basename(path)
    found = []
    try:
        names = os.listdir(directory)
    except (OSError, ValueError):
        return []
    for name in names:
        if not name.startswith(base + "."):
            continue
        suffix = name[len(base) + 1 :]
        if suffix.isdigit():
            found.append((int(suffix), os.path.join(directory, name)))
    return [segment for _index, segment in sorted(found, reverse=True)]


def _last_row(path, chunk=65536):
    """Last readable JSON object in a JSONL file, or None.

    Reads backwards in chunks so a large transcript costs one tail read,
    not a full parse just to learn its clock.
    """
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            tail = b""
            while size > 0:
                step = min(chunk, size)
                size -= step
                fh.seek(size)
                tail = fh.read(step) + tail
                lines = tail.split(b"\n")
                # The first line of a chunk can start mid-row; only a chunk
                # that begins at the file start has all lines complete.
                for line in reversed(lines if size == 0 else lines[1:]):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line.decode("utf-8"))
                    except (ValueError, UnicodeDecodeError, RecursionError):
                        # A deeply nested row is as unreadable as a torn one:
                        # the writer only needs the clock, not the row (#2333).
                        continue
                    if _is_step_row(row):
                        return row
    except OSError:
        return None
    return None


class TranscriptWriter:
    """Append one JSON line per step to a transcript file.

    Never raises: a full disk or a bad value must not kill an episode that
    was otherwise healthy. The parent directory is created on first write.
    """

    def __init__(
        self,
        path,
        incarnation=None,
        started=None,
        max_bytes=TRANSCRIPT_MAX_BYTES,
        keep=TRANSCRIPT_KEEP,
    ):
        self.path = os.path.abspath(path)
        self.max_bytes = max_bytes
        self.keep = keep
        try:
            self._bytes = os.path.getsize(self.path)
        except (OSError, ValueError):
            self._bytes = 0
        # A PBT restart reuses the agent's file. The incarnation marks each
        # generation and the carried start keeps elapsed_s monotonic, so a
        # consumer can key on (incarnation, episode, step) and read one
        # timeline instead of two overlapping ones (#703 review). A process
        # that resumes a run has neither value at hand, so it continues the
        # last row's instead of restarting both at zero (#1737). A fresh run
        # pointed at a reused directory inherits too: pass explicit values
        # when the new run must start its own timeline.
        last = _last_row(self.path) if os.path.exists(self.path) else None
        if last is None:
            # A crash between the rotation rename and the next append leaves
            # path.1 as the newest data. Inherit from it, or a restart would
            # reset incarnation and started and split the timeline (#1737).
            for segment in reversed(_rotated_segments(self.path)):
                last = _last_row(segment)
                if last is not None:
                    break
        if last is not None:
            if incarnation is None:
                inherited = last.get("incarnation")
                if isinstance(inherited, int) and not isinstance(inherited, bool):
                    incarnation = inherited
            if started is None:
                elapsed = last.get("elapsed_s")
                if (
                    isinstance(elapsed, (int, float))
                    and not isinstance(elapsed, bool)
                    and math.isfinite(elapsed)
                ):
                    started = time.time() - elapsed
        self.incarnation = 0 if incarnation is None else incarnation
        self.started = time.time() if started is None else started

    def record(self, **fields):
        try:
            parent = os.path.dirname(self.path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            row = dict(fields)
            row["incarnation"] = self.incarnation
            row["elapsed_s"] = round(time.time() - self.started, 6)
            line = _json_line(row)
            size = len(line.encode("utf-8"))
            if self._bytes and self._bytes + size > self.max_bytes:
                if rotate(self.path, self.max_bytes, self.keep):
                    self._bytes = 0
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line)
            self._bytes += size
        except Exception:
            pass


def read_transcript(path):
    """Read a transcript back into a list of step dicts (empty if absent).

    Rotated segments are read oldest first, so the whole retained timeline
    comes back instead of only the current file (#2374 review).
    """
    rows = []
    for name in [*_rotated_segments(path), path]:
        if not os.path.exists(name):
            continue
        try:
            with open(name, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except (ValueError, RecursionError):
                        continue
                    # Every row from every segment keeps the shape check
                    # #2333 added.
                    if _is_step_row(row):
                        rows.append(row)
        except OSError:
            # A rotation can remove a segment between the listing and the
            # open; the rest is still readable.
            continue
    return rows

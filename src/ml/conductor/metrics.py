"""JSONL metrics logger for conductor runs.

Writes one JSON object per line, suitable for offline analysis with
jq, pandas, or custom tools. Events include agent spawn/death,
episode completions, promotions, and rebalance moves.
"""

import json
import os
import threading
import time


class MetricsLogger:
    """Append-only JSONL metrics writer with size-based rotation.

    Rotation keeps total disk bounded: ``path`` plus ``keep_files``
    numbered siblings (``path.1`` ...) never exceed
    ``(keep_files + 1) * rotate_mb``. Plain (uncompressed) files stay
    directly readable by jq/pandas; gzip-on-rotate is a later option if
    a run ever rotates twice (none has).
    """

    def __init__(
        self, path, buffer_size=50, flush_every=60.0, rotate_mb=50, keep_files=5
    ):
        self.path = path
        self.buffer_size = buffer_size
        self.flush_every = flush_every
        self.rotate_bytes = rotate_mb * 1024 * 1024
        self.keep_files = max(1, keep_files)
        self._buffer = []
        self._lock = threading.RLock()
        self._last_flush = time.time()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def _write_line(self, event):
        event["_ts"] = time.time()
        line = json.dumps(event, default=str) + "\n"
        start = os.path.getsize(self.path) if os.path.exists(self.path) else 0
        try:
            with open(self.path, "a") as f:
                f.write(line)
        except OSError:
            # A half-written line would glue the retry to it, losing both
            # events for JSONL readers; cut back to the last full line (#1955).
            try:
                with open(self.path, "r+b") as f:
                    f.truncate(start)
            except OSError:
                pass
            raise

    def log(self, event_type, **kwargs):
        """Log a metric event (auto-flushes on size or every flush_every)."""
        event = {"event": event_type, **kwargs}
        with self._lock:
            self._buffer.append(event)
            if (
                len(self._buffer) >= self.buffer_size
                or time.time() - self._last_flush >= self.flush_every
            ):
                self.flush()

    def _maybe_rotate(self):
        """Shift path -> path.1 -> ... when over budget (call with lock)."""
        if self.rotate_bytes <= 0:
            return
        try:
            if os.path.getsize(self.path) < self.rotate_bytes:
                return
        except OSError:
            return
        for i in range(self.keep_files - 1, 0, -1):
            src = f"{self.path}.{i}"
            if os.path.exists(src):
                # Best effort like the final rename below: a reader holding
                # an old segment open must not end the run (#1883).
                try:
                    os.replace(src, f"{self.path}.{i + 1}")
                except OSError:
                    # The segments below did not move, so shifting one of
                    # them here would overwrite this one (#1930).
                    return
        try:
            os.replace(self.path, f"{self.path}.1")
        except OSError:
            return
        extra = f"{self.path}.{self.keep_files + 1}"
        if os.path.exists(extra):
            try:
                os.remove(extra)
            except OSError:
                pass

    def flush(self):
        with self._lock:
            # Drop only the events that reached the file: a write that raises
            # midway must not leave the earlier ones buffered, or the retry
            # appends them twice (#1882).
            written = 0
            try:
                for event in self._buffer:
                    self._write_line(event)
                    written += 1
            finally:
                del self._buffer[:written]
            self._last_flush = time.time()
            self._maybe_rotate()

    def log_agent_spawn(self, agent_id, agent_type, branch):
        self.log("agent_spawn", agent_id=agent_id, agent_type=agent_type, branch=branch)

    def log_agent_death(self, agent_id, episodes, total_reward, error=None):
        kw = {}
        if error:
            kw["error"] = str(error)[-500:]
        self.log(
            "agent_death",
            agent_id=agent_id,
            episodes=episodes,
            total_reward=round(total_reward, 4),
            **kw,
        )

    def log_episode(self, agent_id, episode, reward, steps, goal=None):
        kw = {}
        if goal:
            kw["goal"] = dict(goal)
        self.log(
            "episode",
            agent_id=agent_id,
            episode=episode,
            reward=round(reward, 4),
            steps=steps,
            **kw,
        )

    def log_promotion(self, agent_id, from_branch, to_branch):
        self.log(
            "promotion", agent_id=agent_id, from_branch=from_branch, to_branch=to_branch
        )

    def log_rebalance(self, moves):
        self.log(
            "rebalance", moves=[{"agent": a, "from": f, "to": t} for a, f, t in moves]
        )

    def log_wave(self, wave_num, agents_added, total_alive):
        self.log(
            "wave", wave=wave_num, agents_added=agents_added, total_alive=total_alive
        )

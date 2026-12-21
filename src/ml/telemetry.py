"""Telemetry export for the conductor/soak path (#73).

OpenTelemetry-shaped JSONL samples plus an aggregate JSON report, written
with the standard library only. Off by default: no directory, no file and
no WebSocket ping when the collector is not enabled.
"""

import argparse
import json
import math
import os
import time
from itertools import chain
from datetime import datetime, timezone

SCHEMA_VERSION = 1
METRIC_NAMES = ("agent_step_ms", "env_reset_ms", "ws_rtt_ms")
# Rows kept in memory. The JSONL file is the complete record, so a long
# soak must not hold every sample it ever wrote (#1534).
SAMPLE_BUFFER = 1000
# The JSONL is the run's record, but nothing bounded it: 60 agents write
# about 2.2 GB per day (#2389). Rotate at this size and keep this many older
# segments, so one run's telemetry stays near (backups + 1) * cap. The
# aggregate report reads every retained segment.
JSONL_MAX_BYTES = 256 * 1024 * 1024
JSONL_BACKUPS = 1


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def rtt_ms(seconds):
    return round(float(seconds) * 1000.0, 3)


def _percentile(sorted_values, q):
    if not sorted_values:
        return 0.0
    index = min(
        len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1))))
    )
    return sorted_values[index]


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def summarize(samples, enabled=True):
    collected = {name: [] for name in METRIC_NAMES}
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        name = sample.get("event")
        if not isinstance(name, str) or name not in collected:
            continue
        value = sample.get("value_ms")
        if _finite_number(value):
            collected[name].append(float(value))
    metrics = {}
    for name in METRIC_NAMES:
        values = sorted(collected[name])
        if not values:
            continue
        count = len(values)
        metrics[name] = {
            "count": count,
            "mean_ms": round(sum(values) / count, 3),
            "p50_ms": round(_percentile(values, 0.50), 3),
            "p95_ms": round(_percentile(values, 0.95), 3),
            "max_ms": round(values[-1], 3),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "generated": _utc_now(),
        "enabled": bool(enabled),
        "metrics": metrics,
    }


def _write_json(path, obj):
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    tmp = os.path.abspath(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, sort_keys=True, indent=2)
        handle.write("\n")
    os.replace(tmp, path)
    return os.path.abspath(path)


def _read_samples(path):
    """Yield every row a telemetry JSONL file holds, skipping torn lines.

    A generator: the report keeps the values it summarizes, not the dicts.
    """
    try:
        # A torn write can leave a byte that is not UTF-8; the per-line JSON
        # handler then skips that line instead of the reader dying (#2222).
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    # A torn line or one nested too deeply to decode (#2125).
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError:
        pass


class Telemetry:
    """Write timing samples to JSONL and emit a shareable aggregate report.

    Each row goes to the file as it arrives, and memory keeps only a
    bounded prefix of them. The report reads the file back, so it still
    covers every retained row; rotation drops the oldest segments to bound
    disk (see write_report).
    """

    def __init__(self, enabled, path=None):
        self.enabled = bool(enabled)
        self.path = path
        self.samples = []
        # Size cap and retained segments for the JSONL (#2389); a caller that
        # needs a different bound sets them before the first record.
        self.max_bytes = JSONL_MAX_BYTES
        self.backups = JSONL_BACKUPS
        self._size = 0
        self._persisted = 0
        # Buffered rows whose append did not reach the file. The report sums
        # the file and exactly these, so a transient failure between two
        # successful appends is neither dropped nor counted twice (#2123).
        self._unwritten = []
        if self.enabled and path is not None:
            # The JSONL is this run's record. Start it fresh so a directory
            # shared with an earlier run cannot leak old rows into the report.
            try:
                folder = os.path.dirname(os.path.abspath(path))
                if folder:
                    os.makedirs(folder, exist_ok=True)
                with open(path, "w", encoding="utf-8"):
                    pass
            except OSError:
                pass

    def _segments(self):
        """Rotated JSONL segments, oldest first, then the live file."""
        if self.path is None:
            return []
        return [self.path + f".{index}" for index in range(self.backups, 0, -1)]

    def _rotate(self):
        """Shift the JSONL to .1 (dropping the oldest) and start a fresh file.

        The aggregate report still reads the retained segments, so rotation
        bounds disk without silently shrinking the report to the newest rows.
        """
        if self.path is None or self.max_bytes <= 0:
            return
        if self.backups <= 0:
            try:
                with open(self.path, "w", encoding="utf-8"):
                    pass
            except OSError:
                pass
            self._size = 0
            return
        try:
            for index in range(self.backups, 0, -1):
                older = self.path + f".{index}"
                newer = self.path if index == 1 else self.path + f".{index - 1}"
                if index == self.backups and os.path.exists(older):
                    os.remove(older)
                if os.path.exists(newer):
                    os.replace(newer, older)
        except OSError:
            # A failed rotation leaves the file over the cap. Clearing the
            # size anyway avoids retrying the same rename on every record.
            pass
        self._size = 0

    def record(self, metric, value_ms, agent_id=None, episode=None, step=None):
        if not self.enabled:
            return
        try:
            value_ms = float(value_ms)
            if not math.isfinite(value_ms):
                return
            row = {
                "schema_version": SCHEMA_VERSION,
                "event": metric,
                "value_ms": round(value_ms, 3),
                "_ts": time.time(),
            }
            if agent_id is not None:
                row["agent_id"] = agent_id
            if episode is not None:
                row["episode"] = episode
            if step is not None:
                row["step"] = step
            if len(self.samples) < SAMPLE_BUFFER:
                self.samples.append(row)
            if self.path is not None:
                try:
                    line = json.dumps(row, sort_keys=True) + "\n"
                    with open(self.path, "a", encoding="utf-8") as handle:
                        handle.write(line)
                    self._size += len(line.encode("utf-8"))
                    self._persisted += 1
                    if self.max_bytes > 0 and self._size >= self.max_bytes:
                        self._rotate()
                except OSError:
                    if len(self._unwritten) < SAMPLE_BUFFER:
                        self._unwritten.append(row)
        except Exception:
            pass

    def write_jsonl(self):
        """Return the JSONL path; every row is already on disk.

        Rewriting the file from memory is what made a long run hold every
        sample. The buffer is written only when the file holds nothing, so
        an append that failed cannot erase the record either.
        """
        if self.path is None:
            return None
        try:
            folder = os.path.dirname(os.path.abspath(self.path))
            if folder:
                os.makedirs(folder, exist_ok=True)
            if (
                not os.path.exists(self.path) or os.path.getsize(self.path) == 0
            ) and self._persisted == 0:
                with open(self.path, "w", encoding="utf-8") as handle:
                    for row in self.samples:
                        handle.write(json.dumps(row, sort_keys=True) + "\n")
                # The buffer is on disk now; the report must not add it again.
                self._unwritten.clear()
        except OSError:
            pass
        return os.path.abspath(self.path)

    def flush(self):
        return self.write_jsonl()

    def write_report(self, path):
        """The aggregate report over every retained row.

        When rotation has run, the oldest segments were dropped to bound
        disk, so the report covers the live file, the retained backups and
        the unwritten tail, not the whole history of the run (#2389).
        """
        if self.path is None:
            rows = self.samples
        else:
            # Stream every retained segment, then the live file, then the rows
            # it never received, so nothing is lost, nothing is counted twice
            # and no file is loaded whole (#2123, #2389).
            rows = chain(
                chain.from_iterable(_read_samples(seg) for seg in self._segments()),
                _read_samples(self.path),
                iter(self._unwritten),
            )
        return _write_json(path, summarize(rows, enabled=self.enabled))


async def record_ws_rtt(telemetry, ws, agent_id=None):
    if telemetry is None:
        return
    try:
        rtt = await (await ws.ping())
        telemetry.record("ws_rtt_ms", rtt_ms(rtt), agent_id=agent_id)
    except Exception:
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description="Telemetry aggregate report.")
    parser.add_argument("--input", required=True, help="raw telemetry.jsonl samples")
    parser.add_argument("--out", required=True, help="aggregate telemetry.json path")
    args = parser.parse_args(argv)
    samples = _read_samples(args.input)
    print(_write_json(args.out, summarize(samples)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
    covers the whole run.
    """

    def __init__(self, enabled, path=None):
        self.enabled = bool(enabled)
        self.path = path
        self.samples = []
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
                    with open(self.path, "a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, sort_keys=True) + "\n")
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
            if not os.path.exists(self.path) or os.path.getsize(self.path) == 0:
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
        if self.path is None:
            rows = self.samples
        else:
            # Stream the file, then the rows it never received, so nothing is
            # lost, nothing is counted twice and the file is never loaded
            # whole (#2123).
            rows = chain(_read_samples(self.path), iter(self._unwritten))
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

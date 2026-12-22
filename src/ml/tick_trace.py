"""Tick-indexed event traces for deterministic replay (#1561).

A trace is the input a replay needs to be exact: every client command with
the world tick it was dispatched on, plus the conductor events (spawns and
completed episodes) that the population timeline needs. Recording is opt-in;
the default server and conductor never build one.

On disk a trace is JSONL so a live run can append and flush one event at a
time: the first line is the header (schema, seed, tick size, start time) and
every later line is one event. Everything here is stdlib-only, so the
server, the conductor and the balance harness all import it without a
cycle.
"""

import hashlib
import json
import math
import os

SCHEMA_VERSION = 1
EVENT_KINDS = ("connect", "command", "disconnect", "spawn", "episode", "auth")
# Kinds whose session is a player id: replayed as a dict key and a Player id.
SESSION_KINDS = ("connect", "command", "disconnect", "auth")


class TraceError(ValueError):
    """A trace file that cannot be replayed."""


def new_trace(seed=0, tick_seconds=3.0, start_time=0.0):
    """An empty trace with the clock the replay will run on."""
    return {
        "schema": SCHEMA_VERSION,
        "seed": seed,
        "tick_seconds": float(tick_seconds),
        "start_time": float(start_time),
        "events": [],
    }


def append_event(trace, tick, kind, **fields):
    """Append one event at a tick. Returns the event."""
    if isinstance(tick, bool) or not isinstance(tick, int):
        raise TraceError(f"tick must be an integer, got {tick!r}")
    if tick < 0:
        raise TraceError(f"tick must be non-negative, got {tick}")
    if not isinstance(kind, str) or not kind:
        raise TraceError(f"kind must be a non-empty string, got {kind!r}")
    event = {"tick": tick, "kind": kind}
    event.update(fields)
    trace.setdefault("events", []).append(event)
    return event


def _events(trace):
    events = trace.get("events") if isinstance(trace, dict) else None
    if not isinstance(events, list):
        raise TraceError("trace has no events list")
    return events


def _check_event(event):
    if not isinstance(event, dict):
        raise TraceError(f"event is not an object: {event!r}")
    tick = event.get("tick")
    if isinstance(tick, bool) or not isinstance(tick, int) or tick < 0:
        raise TraceError(f"event has a bad tick: {event!r}")
    kind = event.get("kind")
    if kind not in EVENT_KINDS:
        # Replay silently skips an unknown kind, so a misspelled command
        # would vanish from a determinism run (#2334).
        raise TraceError(f"event has an unknown kind: {event!r}")
    if kind in SESSION_KINDS:
        session = event.get("session")
        if isinstance(session, bool) or not isinstance(session, int):
            # A list session is unhashable and crashed replay with TypeError.
            raise TraceError(f"event has a bad session: {event!r}")
    return event


def events_by_tick(trace):
    """Events grouped per tick, each tick in recorded order."""
    grouped = {}
    for event in _events(trace):
        grouped.setdefault(_check_event(event)["tick"], []).append(event)
    return grouped


def events_of_kind(trace, kind):
    """Every event of one kind, in recorded order."""
    return [event for event in _events(trace) if event.get("kind") == kind]


def last_tick(trace):
    """The highest recorded tick, or -1 for an empty trace."""
    return max((_check_event(event)["tick"] for event in _events(trace)), default=-1)


def _header(trace):
    return {
        "schema": SCHEMA_VERSION,
        "seed": trace.get("seed"),
        "tick_seconds": trace.get("tick_seconds", 3.0),
        "start_time": trace.get("start_time", 0.0),
    }


def _header_number(header, key, default, path, positive=False):
    """One numeric header field, finite (and positive when required)."""
    value = header.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceError(f"trace {path} has a non-numeric {key}: {value!r}")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise TraceError(f"trace {path} has a bad {key}: {value!r}") from exc
    if not math.isfinite(number):
        raise TraceError(f"trace {path} has a non-finite {key}: {value!r}")
    if positive and number <= 0:
        raise TraceError(f"trace {path} needs a positive {key}: {value!r}")
    return value


def load_trace(path):
    """Read and structurally validate a JSONL trace file."""
    header = None
    events = []
    try:
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError) as exc:
                    # A deeply nested line exhausts the parser's stack, and
                    # RecursionError is not a ValueError (#2470).
                    raise TraceError(f"{path}:{number} is not JSON: {exc}") from exc
                if not isinstance(row, dict):
                    raise TraceError(f"{path}:{number} is not an object")
                if header is None:
                    header = row
                    continue
                events.append(_check_event(row))
    except UnicodeDecodeError as exc:
        raise TraceError(f"trace {path} is not valid UTF-8: {exc}") from exc
    except OSError as exc:
        raise TraceError(f"cannot read trace {path}: {exc}") from exc
    if header is None:
        raise TraceError(f"trace {path} is empty")
    schema = header.get("schema", header.get("schema_version"))
    if (
        isinstance(schema, bool)
        or not isinstance(schema, int)
        or schema != SCHEMA_VERSION
    ):
        raise TraceError(
            f"trace {path} has schema {schema!r}, expected {SCHEMA_VERSION}"
        )
    trace = new_trace(
        seed=_header_number(header, "seed", 0, path),
        tick_seconds=_header_number(header, "tick_seconds", 3.0, path, positive=True),
        start_time=_header_number(header, "start_time", 0.0, path),
    )
    trace["events"] = events
    return trace


def _lines(trace):
    yield json.dumps(_header(trace), sort_keys=True)
    for event in _events(trace):
        yield json.dumps(_check_event(event), sort_keys=True)


def save_trace(trace, path):
    """Write a whole trace atomically, creating its parent directory."""
    destination = os.path.abspath(path)
    parent = os.path.dirname(destination)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temporary = destination + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        for line in _lines(trace):
            handle.write(line + "\n")
    os.replace(temporary, destination)
    return destination


class TraceWriter:
    """Append-only JSONL writer for a live run.

    The header lands immediately, and every event is flushed so a crash
    keeps the prefix.
    """

    def __init__(self, path, seed=0, tick_seconds=3.0, start_time=0.0):
        self.path = os.path.abspath(path)
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        header = _header(
            new_trace(seed=seed, tick_seconds=tick_seconds, start_time=start_time)
        )
        self._handle = open(self.path, "w", encoding="utf-8")
        self._handle.write(json.dumps(header, sort_keys=True) + "\n")
        self._handle.flush()

    def append(self, event):
        """Write one event line and flush it."""
        self._handle.write(json.dumps(_check_event(event), sort_keys=True) + "\n")
        self._handle.flush()
        return event

    def close(self):
        self._handle.close()


def trace_digest(trace):
    """Stable digest of a trace's recorded events, for provenance."""
    payload = json.dumps(
        {
            "seed": trace.get("seed"),
            "tick_seconds": trace.get("tick_seconds"),
            "start_time": trace.get("start_time"),
            "events": _events(trace),
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class LogicalClock:
    """The replay clock: wall time is a pure function of the tick index."""

    def __init__(self, start_time=0.0, tick_seconds=3.0):
        self.start_time = float(start_time)
        self.tick_seconds = float(tick_seconds)
        self._tick = 0

    @property
    def tick(self):
        return self._tick

    def now(self):
        return self.start_time + self._tick * self.tick_seconds

    def at(self, tick):
        """Set the tick and return its time."""
        self._tick = int(tick)
        return self.now()

    def advance(self):
        """Move one tick forward and return the new time."""
        self._tick += 1
        return self.now()

"""Deterministic playback of recorded action-level transcripts (#28).

The transcript writer records one JSON line per step during a run. Replay reads
those rows back and emits the same trajectory in timeline order, waiting the
wall clock recorded in ``elapsed_s`` between steps. It is an offline report. No
server is contacted, no orders are placed, and the output never becomes a
ranking signal. Fast mode skips the waits for tests and batch comparison.

A replay artifact carries a full-trace fingerprint for comparing two runs and
the repro fingerprint from :mod:`ml.repro` for the action/reward sequence. Both
artifact kinds share the same atomic writer.
"""

import argparse
import hashlib
import json
import os
import sys
import time

from ml.repro import repro_fingerprint, write_repro
from ml.transcript import read_transcript

SCHEMA_VERSION = 1


def _finite(value):
    """Return a finite float, or None for anything else (never raises)."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def normalize_step(row):
    """Keep the canonical trace fields, coercing timing and reward to floats."""
    return {
        "agent_id": row.get("agent_id"),
        "episode": row.get("episode"),
        "step": row.get("step"),
        "incarnation": row.get("incarnation"),
        "elapsed_s": _finite(row.get("elapsed_s")),
        "action": row.get("action"),
        "reward": _finite(row.get("reward")),
        "done": bool(row.get("done")),
        "prev_obs": _as_dict(row.get("prev_obs")),
        "obs": _as_dict(row.get("obs")),
        "info": _as_dict(row.get("info")),
    }


def ordered_steps(rows, agent_id=None, episode=None, incarnation=None):
    """Sort transcript rows into one deterministic timeline.

    Rows are selected by value, never inferred. The key matches repro's
    (incarnation, episode, step) order, with elapsed time as a stable tie
    break, so two consumers reading the same file agree on the trajectory.
    """
    selected = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if agent_id is not None and row.get("agent_id") != agent_id:
            continue
        if episode is not None and row.get("episode") != episode:
            continue
        if incarnation is not None and row.get("incarnation") != incarnation:
            continue
        selected.append(normalize_step(row))
    selected.sort(
        key=lambda step: (
            _finite(step["incarnation"]) or 0,
            _finite(step["episode"]) or 0,
            _finite(step["step"]) or 0,
            _finite(step["elapsed_s"]) or 0,
        )
    )
    return selected


def load_transcript(path, agent_id=None, episode=None, incarnation=None):
    """Read a transcript file into an ordered list of step dicts.

    A missing file is an error. An existing empty file replays as zero steps.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return ordered_steps(
        read_transcript(path),
        agent_id=agent_id,
        episode=episode,
        incarnation=incarnation,
    )


def _playback_waits(steps):
    """Chronological waits, attached to the step that advances the clock.

    Playback order is trajectory order, and an overlapping transcript (two
    agents, or a resumed agent from a pre-#1737 file) is not in elapsed
    order, so consecutive values are not a clock. Walking the sorted
    timestamps keeps the total wait equal to the trace span (#1907).
    """
    times = []
    for index, step in enumerate(steps):
        value = _finite(step.get("elapsed_s"))
        if value is not None:
            times.append((value, index))
    times.sort()
    waits = {}
    for (earlier, _), (later, index) in zip(times, times[1:], strict=False):
        if later > earlier:
            waits[index] = later - earlier
    return waits


def play(steps, realtime=True, sleep=time.sleep, on_step=None):
    """Yield steps in order, waiting the recorded wall clock between them.

    Playback order is trajectory order, so the waits come from the sorted
    timestamps rather than consecutive values (#1907): the total wait is the
    trace span even when two timelines overlap. ``steps`` is materialized
    once to compute that timeline. Non-positive gaps are skipped, and
    ``realtime=False`` skips every wait. ``sleep`` is injectable for tests.

    ``on_step`` sees each step after its wait. It cannot change the step or
    the world, which keeps playback informational.
    """
    steps = list(steps)
    waits = _playback_waits(steps) if realtime else {}
    for index, step in enumerate(steps):
        delay = waits.get(index, 0.0)
        if delay > 0:
            sleep(delay)
        if on_step is not None:
            on_step(step)
        yield step


def replay_fingerprint(steps):
    """Stable digest of the full recorded trace, for comparing two runs."""
    payload = [
        [
            step.get("agent_id"),
            step.get("incarnation"),
            step.get("episode"),
            step.get("step"),
            step.get("elapsed_s"),
            step.get("action"),
            step.get("reward"),
            step.get("done"),
            step.get("prev_obs"),
            step.get("obs"),
            step.get("info"),
        ]
        for step in steps
    ]
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def replay_artifact(steps, source=None):
    """Build a JSON-serializable artifact that identifies one playback.

    ``repro_fingerprint`` covers only actions and rewards, matching the dedup
    key in :mod:`ml.repro`. ``fingerprint`` also covers observations and
    timing, so two runs with the same actions but different traces differ.
    """
    times = [_finite(step.get("elapsed_s")) for step in steps]
    times = [value for value in times if value is not None]
    # The span covers the whole trace: playback order is not elapsed order
    # when two timelines overlap, so first and last are not the extremes
    # (#1907).
    span = round(max(times) - min(times), 6) if len(times) >= 2 else 0.0
    return {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "n_steps": len(steps),
        "elapsed_s": span,
        "fingerprint": replay_fingerprint(steps),
        "repro_fingerprint": repro_fingerprint(steps),
        "steps": list(steps),
    }


def write_artifact(artifact, path):
    """Write an artifact atomically, using the repro artifact writer."""
    return write_repro(artifact, path)


def _format_step(step):
    return (
        f"step={step['step']} episode={step['episode']} "
        f"incarnation={step['incarnation']} action={step['action']} "
        f"reward={step['reward']} done={step['done']} "
        f"elapsed_s={step['elapsed_s']}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Play back a recorded action-level transcript (#28)."
    )
    parser.add_argument("path", help="transcript JSONL file")
    parser.add_argument("--agent", default=None, help="select one agent id")
    parser.add_argument("--episode", type=int, default=None, help="select one episode")
    parser.add_argument(
        "--incarnation", type=int, default=None, help="select one incarnation"
    )
    parser.add_argument("--fast", action="store_true", help="skip the recorded waits")
    parser.add_argument("--quiet", action="store_true", help="omit the per-step lines")
    parser.add_argument(
        "--out", default=None, help="write the comparison artifact as JSON"
    )
    args = parser.parse_args(argv)
    try:
        steps = load_transcript(
            args.path,
            agent_id=args.agent,
            episode=args.episode,
            incarnation=args.incarnation,
        )
    except (OSError, UnicodeError) as exc:
        print(f"replay: cannot read transcript: {exc}", file=sys.stderr)
        return 1
    emitted = []
    for step in play(steps, realtime=not args.fast):
        emitted.append(step)
        if not args.quiet:
            print(_format_step(step))
    artifact = replay_artifact(emitted, source=args.path)
    if args.out is not None:
        try:
            write_artifact(artifact, args.out)
        except OSError as exc:
            print(f"replay: cannot write artifact: {exc}", file=sys.stderr)
            return 1
    print(
        f"REPLAY_OK n_steps={artifact['n_steps']} "
        f"elapsed_s={artifact['elapsed_s']} "
        f"fingerprint={artifact['fingerprint']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

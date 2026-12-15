"""Deterministic transcript playback tests (#28).

Run from the repo root:  python tests/test_replay.py

Replay reads the action-level rows written by ml.transcript and emits them in
timeline order at their recorded wall clock. These cases pin ordering, pacing,
fingerprints, the artifact, and the CLI. Nothing here starts a server or opens
a world: playback is an offline report, never a ranking signal.
"""

import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

from ml.replay import (  # noqa: E402
    SCHEMA_VERSION,
    load_transcript,
    ordered_steps,
    play,
    replay_artifact,
    replay_fingerprint,
    write_artifact,
)
from ml.repro import compact_repro, read_repro, repro_fingerprint  # noqa: E402


def make_rows():
    """Four unsorted transcript rows across two agents and incarnations."""

    def row(agent_id, episode, step, incarnation, elapsed, action, reward, done=False):
        return {
            "agent_id": agent_id,
            "episode": episode,
            "step": step,
            "incarnation": incarnation,
            "elapsed_s": elapsed,
            "action": action,
            "reward": reward,
            "done": done,
            "prev_obs": {"hp": 10, "gold": 5},
            "obs": {"hp": 10 - step, "gold": 5 + action},
            "info": {"reward_mode": "score"},
        }

    return [
        row("a1", 1, 1, 0, 2.0, 3, -1.0),
        row("a1", 1, 0, 0, 0.5, 1, 0.0),
        row("b2", 2, 0, 0, 2.5, 0, 0.0, done=True),
        row("a1", 1, 0, 1, 3.0, 2, 4.5),
    ]


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def test_ordering_filters_and_normalization():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "trace.jsonl")
        write_rows(path, make_rows())
        steps = load_transcript(path)
        assert [
            (s["agent_id"], s["incarnation"], s["episode"], s["step"]) for s in steps
        ] == [
            ("a1", 0, 1, 0),
            ("a1", 0, 1, 1),
            ("b2", 0, 2, 0),
            ("a1", 1, 1, 0),
        ]
        first = steps[0]
        assert first["elapsed_s"] == 0.5 and first["reward"] == 0.0
        assert first["prev_obs"] == {"hp": 10, "gold": 5}
        assert first["obs"] == {"hp": 10, "gold": 6}
        assert first["info"] == {"reward_mode": "score"}
        assert first["done"] is False
        assert [s["agent_id"] for s in load_transcript(path, agent_id="a1")] == [
            "a1",
            "a1",
            "a1",
        ]
        assert [s["incarnation"] for s in load_transcript(path, incarnation=1)] == [1]
        assert [s["agent_id"] for s in load_transcript(path, episode=2)] == ["b2"]
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("not-json\n[1, 2]\n")
        assert load_transcript(path) == steps
        try:
            load_transcript(os.path.join(tmp, "absent.jsonl"))
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing transcript must raise")
    print("REPLAY_ORDER_OK")


def test_pacing_preserves_recorded_wall_clock():
    steps = [
        {"elapsed_s": 0.0, "step": 0},
        {"elapsed_s": 0.4, "step": 1},
        {"elapsed_s": 1.0, "step": 2},
        {"elapsed_s": 1.0, "step": 3},
        {"elapsed_s": 2.5, "step": 4},
    ]
    delays = []

    def fake_sleep(seconds):
        delays.append(seconds)

    emitted = list(play(steps, sleep=fake_sleep))
    assert emitted == steps, "playback must emit the recorded rows unchanged"
    assert delays == [0.4, 0.6, 1.5], delays
    assert sum(delays) == steps[-1]["elapsed_s"] - steps[0]["elapsed_s"]

    backward = [{"elapsed_s": 0.0}, {"elapsed_s": 1.0}, {"elapsed_s": 0.5}]
    delays.clear()
    list(play(backward, sleep=fake_sleep))
    # Waits follow the chronological timeline, so a backward row neither
    # waits nor resets the clock: the total is still the span (#1907).
    assert delays == [0.5, 0.5], delays
    assert sum(delays) == 1.0

    # An overlapping transcript (two incarnations) plays back in trajectory
    # order, and its waits still add up to the span of the trace.
    overlap = [
        {"elapsed_s": 10.0, "step": 10},
        {"elapsed_s": 12.0, "step": 11},
        {"elapsed_s": 1.0, "step": 0},
        {"elapsed_s": 2.0, "step": 1},
    ]
    delays.clear()
    emitted = list(play(overlap, sleep=fake_sleep))
    assert emitted == overlap, "playback must emit the recorded rows unchanged"
    assert round(sum(delays), 6) == 11.0, delays
    assert replay_artifact(overlap)["elapsed_s"] == 11.0

    delays.clear()
    fast = list(play(steps, realtime=False, sleep=fake_sleep))
    assert fast == steps and delays == [], "fast mode must skip every wait"

    seen = []
    list(play(steps, realtime=False, sleep=fake_sleep, on_step=seen.append))
    assert seen == steps, "the step callback is informational only"
    print("REPLAY_PACING_OK")


def test_fingerprint_compares_runs():
    rows = make_rows()
    steps = ordered_steps(rows)
    artifact = replay_artifact(steps, source="trace.jsonl")
    assert artifact["schema_version"] == SCHEMA_VERSION
    assert artifact["n_steps"] == len(steps)
    assert artifact["elapsed_s"] == 2.5
    assert artifact["fingerprint"] == replay_fingerprint(steps)
    assert artifact["repro_fingerprint"] == repro_fingerprint(steps)
    assert artifact["repro_fingerprint"] == compact_repro(rows)["fingerprint"]

    shuffled = list(reversed(rows))
    assert replay_fingerprint(ordered_steps(shuffled)) == artifact["fingerprint"]

    for field, value in (
        ("action", 9),
        ("obs", {"hp": 1}),
        ("info", {"reward_mode": "gold"}),
        ("elapsed_s", 9.0),
    ):
        changed = [dict(row) for row in rows]
        changed[2][field] = value
        assert (
            replay_fingerprint(ordered_steps(changed)) != artifact["fingerprint"]
        ), field
    print("REPLAY_FINGERPRINT_OK")


def test_artifact_write_read_leaves_source_untouched():
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, "trace.jsonl")
        write_rows(source, make_rows())
        before = open(source, "rb").read()
        artifact = replay_artifact(load_transcript(source), source=source)
        out = os.path.join(tmp, "nested", "artifact.json")
        written = write_artifact(artifact, out)
        assert written == os.path.abspath(out)
        assert open(source, "rb").read() == before
        assert read_repro(written) == artifact
    print("REPLAY_ARTIFACT_OK")


def test_cli_fast_reports_fingerprint():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "slow.jsonl")
        rows = [
            {
                "agent_id": "a1",
                "episode": 1,
                "step": 0,
                "incarnation": 0,
                "elapsed_s": 0.0,
                "action": 1,
                "reward": 0.0,
                "done": False,
                "prev_obs": {},
                "obs": {"hp": 10},
                "info": {},
            },
            {
                "agent_id": "a1",
                "episode": 1,
                "step": 1,
                "incarnation": 0,
                "elapsed_s": 30.0,
                "action": 2,
                "reward": 1.0,
                "done": True,
                "prev_obs": {"hp": 10},
                "obs": {"hp": 9},
                "info": {},
            },
        ]
        write_rows(path, rows)
        env = dict(os.environ)
        env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        out = os.path.join(tmp, "artifact.json")
        started = time.monotonic()
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.replay",
                path,
                "--fast",
                "--quiet",
                "--out",
                out,
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        wall = time.monotonic() - started
        assert proc.returncode == 0, proc.stderr
        assert wall < 5.0, "fast mode must not wait the recorded 30s: " + str(wall)
        expected = replay_artifact(load_transcript(path), source=path)
        assert "REPLAY_OK n_steps=2" in proc.stdout, proc.stdout
        assert expected["fingerprint"] in proc.stdout, proc.stdout
        assert read_repro(out) == expected

        absent = subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.replay",
                os.path.join(tmp, "absent.jsonl"),
                "--fast",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert absent.returncode == 1, absent.stdout
        assert "cannot read transcript" in absent.stderr, absent.stderr

        bad = os.path.join(tmp, "bad.jsonl")
        with open(bad, "wb") as fh:
            fh.write(b"{}\n\xff\n")
        corrupt = subprocess.run(
            [sys.executable, "-m", "ml.replay", bad, "--fast"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert corrupt.returncode == 1, corrupt.stdout
        assert "cannot read transcript" in corrupt.stderr, corrupt.stderr
        assert "Traceback" not in corrupt.stderr, corrupt.stderr
    print("REPLAY_CLI_OK")


def main():
    test_ordering_filters_and_normalization()
    test_pacing_preserves_recorded_wall_clock()
    test_fingerprint_compares_runs()
    test_artifact_write_read_leaves_source_untouched()
    test_cli_fast_reports_fingerprint()
    print("ALL_REPLAY_OK")


if __name__ == "__main__":
    main()

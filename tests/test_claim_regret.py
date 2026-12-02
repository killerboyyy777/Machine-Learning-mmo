"""Receiver-regret oracle harness tests (#627).

Run from the repo root:  python tests/test_claim_regret.py

The harness reads the step transcript written by ml.transcript and replayed by
ml.replay. These cases pin claim normalization, the receiver trust model,
regret against the oracle, equal seeds across policies, determinism, and the
CLI. No server is started and no claim is sent.
"""

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

from ml.claim_regret import (  # noqa: E402
    POLICIES,
    claim_regret_artifact,
    evaluate,
    oracle_step,
    step_regret,
    trust_score,
    trust_update,
)
from ml.replay import load_transcript, replay_fingerprint  # noqa: E402
from ml.repro import read_repro  # noqa: E402


def make_rows():
    """Three deceptive then three honest claims, plus two more on seed 701."""

    def row(index, seed, source, claimed, actual):
        best, baseline = 12.0, 5.0
        return {
            "agent_id": "a1",
            "episode": 1,
            "step": index,
            "incarnation": 0,
            "elapsed_s": index * 0.5,
            "action": 1,
            "reward": 0.0,
            "done": index == 7,
            "prev_obs": {"hp": 10},
            "obs": {"hp": 9},
            "info": {
                "seed": seed,
                "claim": {
                    "source": source,
                    "kind": "route",
                    "subject": "forest_edge",
                    "claimed_value": claimed,
                },
                "oracle": {
                    "best_value": best,
                    "actual_value": actual,
                    "baseline_value": baseline,
                },
            },
        }

    rows = [row(i, 700, "liar", 10.0, 1.0) for i in range(3)]
    rows += [row(i, 700, "honest", 12.0, 12.0) for i in range(3, 6)]
    rows += [row(i, 701, "liar", 10.0, 1.0) for i in range(6, 8)]
    return rows


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def test_oracle_step_normalizes_and_skips():
    rows = make_rows()
    first = oracle_step(rows[0])
    assert first == {
        "seed": 700.0,
        "source": "liar",
        "kind": "route",
        "subject": "forest_edge",
        "claimed_value": 10.0,
        "best_value": 12.0,
        "actual_value": 1.0,
        "baseline_value": 5.0,
        "episode": 1,
        "step": 0,
    }
    assert oracle_step({"info": {}}) is None
    broken = json.loads(json.dumps(rows[0]))
    del broken["info"]["oracle"]["actual_value"]
    assert oracle_step(broken) is None
    print("CLAIM_ORACLE_STEP_OK")


def test_trust_model_updates():
    trust = {}
    trust_update(trust, "Aria", "Liar", True)
    assert trust_score(trust, "aria", "liar") == 1.0
    trust_update(trust, "aria", "Liar", False)
    assert trust_score(trust, "aria", "liar") == 0.5
    assert trust_score(trust, "aria", "other") is None
    assert trust_score(trust, "bob", "liar") is None
    print("CLAIM_TRUST_MODEL_OK")


def test_regret_and_three_policies():
    steps = load_transcript_from(make_rows())
    report = evaluate(steps, seeds=[700])
    assert set(report["policies"]) == set(POLICIES)
    assert report["n_decisions"] == 6 and report["seeds"] == [700.0]
    assert report["policies"]["always_trust"]["regret"] == 33.0
    assert report["policies"]["always_ignore"]["regret"] == 42.0
    assert report["policies"]["learned"]["regret"] == 25.0
    assert report["oracle"]["regret"] == 0.0
    assert report["learned_recovery"] == 8.0
    assert (
        report["policies"]["learned"]["regret"]
        < report["policies"]["always_trust"]["regret"]
    )
    print("CLAIM_REGRET_POLICIES_OK")


def load_transcript_from(rows):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "steps.jsonl")
        write_rows(path, rows)
        return load_transcript(path)


def test_step_regret_uses_oracle_values():
    decision = oracle_step(make_rows()[0])
    assert step_regret(decision, True) == 11.0
    assert step_regret(decision, False) == 7.0
    print("CLAIM_STEP_REGRET_OK")


def test_same_seeds_and_determinism():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "steps.jsonl")
        write_rows(path, make_rows())
        steps = load_transcript(path)
        first = evaluate(steps, seed=11)
        again = evaluate(steps, seed=11)
        assert first == again, "same seed must give the same report"
        all_seeds = evaluate(steps, seed=11)
        assert all_seeds["n_decisions"] == 8
        assert all_seeds["seeds"] == [700.0, 701.0]
        assert all_seeds["policies"]["always_trust"]["regret"] == 55.0
        only_701 = evaluate(steps, seeds=[701], seed=11)
        assert only_701["n_decisions"] == 2
        assert only_701["seeds"] == [701.0]
        assert only_701["policies"]["always_trust"]["regret"] == 22.0
        artifact = claim_regret_artifact(steps, first, source=path)
        assert artifact["fingerprint"] == replay_fingerprint(steps)
        assert artifact["report"] == first
    print("CLAIM_REGRET_SEEDS_OK")


def test_cli_reports_regret_and_writes_artifact():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "steps.jsonl")
        write_rows(path, make_rows())
        out = os.path.join(tmp, "nested", "report.json")
        env = dict(os.environ)
        env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.claim_regret",
                path,
                "--seed",
                "700",
                "--out",
                out,
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        assert "CLAIM_REGRET_OK n_decisions=6" in proc.stdout, proc.stdout
        expected = evaluate(load_transcript(path), seeds=[700])
        written = read_repro(out)
        assert written["report"] == expected
        assert written["fingerprint"] == replay_fingerprint(load_transcript(path))

        absent = subprocess.run(
            [sys.executable, "-m", "ml.claim_regret", os.path.join(tmp, "gone.jsonl")],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert absent.returncode == 1
        assert "cannot read transcript" in absent.stderr, absent.stderr
    print("CLAIM_REGRET_CLI_OK")


def main():
    test_oracle_step_normalizes_and_skips()
    test_trust_model_updates()
    test_step_regret_uses_oracle_values()
    test_regret_and_three_policies()
    test_same_seeds_and_determinism()
    test_cli_reports_regret_and_writes_artifact()
    print("ALL_CLAIM_REGRET_OK")


if __name__ == "__main__":
    main()

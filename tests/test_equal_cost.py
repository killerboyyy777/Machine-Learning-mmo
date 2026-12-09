"""Equal-cost transcript replay tests (#629).

Run from the repo root:  python tests/test_equal_cost.py

The comparison is offline and informational: one recorded trace, several
candidate action files, one recorded wall-clock budget. These cases pin the
cost manifest, step alignment, the equal-cost window, deterministic report
bytes, the recording bounds and the committed fixture. Nothing here starts a
server or calls a model.
"""

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

from ml.equal_cost import (  # noqa: E402
    DEFAULT_BUDGET_S,
    MANIFEST_SCHEMA,
    MAX_FIXTURE_STEPS,
    REPORT_SCHEMA,
    SIDECAR_SCHEMA,
    budget_prefix,
    compare,
    index_actions,
    load_manifest,
    load_rows,
    load_trace,
    normalize_manifest,
    order_rows,
    record,
    step_cost,
    step_key,
    trace_fingerprint,
    trace_step,
    usage_tokens,
)

FIXTURE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tests",
    "fixtures",
    "equal_cost",
)


def manifest(**overrides):
    data = {
        "schema": MANIFEST_SCHEMA,
        "provider": "test",
        "model": "tiny",
        "currency": "USD",
        "unit_prices": {
            "input_per_mtok_usd": 3.0,
            "output_per_mtok_usd": 6.0,
        },
        "max_cost_usd": 1.0,
    }
    data.update(overrides)
    return normalize_manifest(data)


def row(
    step,
    action,
    reward=0.0,
    elapsed=1.0,
    incarnation=0,
    episode=1,
    agent_id="a1",
    usage=None,
):
    info = {"action": action}
    if usage is not None:
        info["usage"] = usage
    return {
        "agent_id": agent_id,
        "incarnation": incarnation,
        "episode": episode,
        "step": step,
        "elapsed_s": elapsed,
        "action": action,
        "reward": reward,
        "done": False,
        "prev_obs": {"room_id": "town_square", "hp_frac": 1.0},
        "info": info,
    }


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for item in rows:
            handle.write(json.dumps(item, sort_keys=True) + "\n")


def test_manifest_validation_and_cost():
    good = manifest()
    assert good["schema"] == MANIFEST_SCHEMA
    assert good["unit_prices"]["input_per_mtok_usd"] == 3.0
    # A million input tokens at 3 USD, half a million output at 6 USD.
    assert step_cost(good, 1_000_000, 0) == 3.0
    assert step_cost(good, 0, 500_000) == 3.0
    assert step_cost(good, 0, 0) == 0.0
    for bad in (
        {"provider": ""},
        {"model": 7},
        {"currency": "EUR"},
        {"unit_prices": {"input_per_mtok_usd": -1, "output_per_mtok_usd": 0}},
        {"unit_prices": {"input_per_mtok_usd": "x", "output_per_mtok_usd": 0}},
        {"max_cost_usd": -0.5},
        {"max_cost_usd": "lots"},
        {"schema": "other/v9"},
    ):
        try:
            normalize_manifest(manifest(**bad))
        except ValueError:
            pass
        else:
            raise AssertionError(f"manifest must reject {bad!r}")
    try:
        normalize_manifest([])
    except ValueError:
        pass
    else:
        raise AssertionError("manifest must reject a non-object")

    assert usage_tokens(
        {"info": {"usage": {"input_tokens": 4, "output_tokens": 2}}}
    ) == (
        4,
        2,
    )
    assert usage_tokens(
        {"info": {"usage": {"prompt_tokens": 5, "completion_tokens": 1}}}
    ) == (5, 1)
    assert usage_tokens({"info": {"usage": {"input_tokens": -1}}}) == (None, None)
    assert usage_tokens({"info": {}}) == (None, None)
    assert usage_tokens({}) == (None, None)
    print("EQUAL_COST_MANIFEST_OK")


def test_ordering_keys_and_duplicates():
    rows = [
        row(2, 4, elapsed=3.0),
        row(0, 1, elapsed=1.0),
        row(1, 2, elapsed=2.0, incarnation=1),
        row(2, 9, elapsed=0.5),
        row(0, 7, elapsed=1.5, agent_id="b2"),
    ]
    ordered = order_rows(rows)
    assert [(r["incarnation"], r["step"], r["action"]) for r in ordered] == [
        (0, 0, 1),
        (0, 0, 7),
        (0, 2, 9),
        (0, 2, 4),
        (1, 1, 2),
    ], ordered
    assert [r["agent_id"] for r in order_rows(rows, agent_id="b2")] == ["b2"]
    assert order_rows(rows) == order_rows(list(reversed(rows)))

    assert step_key(row(3, 0)) == step_key(row(3, 0, elapsed=9.0))
    assert step_key({"action": 1}) is None
    assert step_key(row("3", 0)) != step_key(row(3, 0)), "types are preserved"

    actions, stats = index_actions([row(0, 5), row(0, 6), {"action": 7}, row(1, 8)])
    assert actions[step_key(row(0, 0))]["action"] == 5, "first winning row is kept"
    assert stats == {"rows": 4, "duplicates": 1, "unkeyed": 1}, stats
    print("EQUAL_COST_ALIGNMENT_OK")


def test_budget_prefix_is_equal_cost():
    steps = [
        {"step": index, "elapsed_s": elapsed}
        for index, elapsed in enumerate([0.0, 1.0, 2.0, 59.0, 60.0, 61.0])
    ]
    prefix, span = budget_prefix(steps, 60.0)
    assert [step["step"] for step in prefix] == [0, 1, 2, 3, 4], prefix
    assert span == 60.0, span
    assert DEFAULT_BUDGET_S == 60.0

    prefix, span = budget_prefix(steps, 1.5)
    assert [step["step"] for step in prefix] == [0, 1], prefix
    assert span == 1.0

    # A row without a readable time continues the previous clock.
    mixed = [
        {"step": 0, "elapsed_s": 0.0},
        {"step": 1, "elapsed_s": "?"},
        {"step": 2, "elapsed_s": 2.0},
        {"step": 3, "elapsed_s": 9.0},
    ]
    prefix, span = budget_prefix(mixed, 2.0)
    assert [step["step"] for step in prefix] == [0, 1, 2] and span == 2.0
    assert budget_prefix([], 60.0) == ([], 0.0)
    for bad in (0, -1, None, "x"):
        try:
            budget_prefix(steps, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"budget {bad!r} must be refused")
    print("EQUAL_COST_BUDGET_OK")


def test_compare_is_deterministic_and_informational():
    trace = [
        row(index, index % 3, reward=float(index), elapsed=index * 2.0)
        for index in range(10)
    ]
    same = [row(index, index % 3) for index in range(10)]
    other = [
        row(index, (index + 1) % 3, usage={"input_tokens": 100, "output_tokens": 50})
        for index in range(10)
    ]
    candidates = {
        "same": index_actions(same),
        "other": index_actions(other),
    }
    report = compare(trace, candidates, manifest(), budget_s=60.0)
    assert report["schema"] == REPORT_SCHEMA
    assert report["informational"] is True and report["gating"] is False
    assert "verdict" not in report
    assert report["basis"] == "recorded_wall_clock"
    assert [item["name"] for item in report["candidates"]] == ["other", "same"]
    by_name = {item["name"]: item for item in report["candidates"]}
    assert by_name["same"]["agreement"] == 1.0
    assert by_name["same"]["matched"] == 10
    assert by_name["same"]["matched_reward"] == sum(range(10))
    assert by_name["other"]["agreement"] == 0.0
    assert by_name["other"]["matched_reward"] == 0.0
    # 10 steps x (100 input at 3/Mtok + 50 output at 6/Mtok).
    assert by_name["other"]["cost_usd"] == 0.006
    assert by_name["other"]["cost_per_matched_step"] is None
    assert by_name["other"]["over_cap"] is False

    tight = compare(trace, candidates, manifest(max_cost_usd=0.001))
    assert {item["name"]: item["over_cap"] for item in tight["candidates"]} == {
        "other": True,
        "same": False,
    }
    assert any("over its" in note for note in tight["notes"])

    shuffled = [trace_step(item) for item in order_rows(list(reversed(trace)))]
    assert compare(shuffled, candidates, manifest(), budget_s=60.0) == report

    encoded = json.dumps(report, sort_keys=True)
    assert encoded == json.dumps(
        compare(trace, candidates, manifest(), budget_s=60.0), sort_keys=True
    )
    assert "trace.jsonl" not in encoded and "C:" not in encoded

    short = compare(trace, candidates, manifest(), budget_s=5.0)
    assert short["trace"]["steps"] < 10 and short["trace"]["truncated"] is True
    assert short["trace"]["fingerprint"] != short["trace"]["source_fingerprint"]
    assert any("cut the trace" in note for note in short["notes"])
    print("EQUAL_COST_REPORT_OK")


def test_cli_compare_never_fails_on_disagreement():
    with tempfile.TemporaryDirectory() as tmp:
        trace = os.path.join(tmp, "trace.jsonl")
        candidate = os.path.join(tmp, "candidate.jsonl")
        manifest_path = os.path.join(tmp, "manifest.json")
        out = os.path.join(tmp, "nested", "report.json")
        write_jsonl(
            trace, [row(index, index % 2, elapsed=float(index)) for index in range(6)]
        )
        write_jsonl(candidate, [row(index, 0) for index in range(6)])
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "provider": "test",
                    "model": "tiny",
                    "unit_prices": {
                        "input_per_mtok_usd": 1.0,
                        "output_per_mtok_usd": 1.0,
                    },
                    "max_cost_usd": 0.01,
                },
                handle,
            )
        env = dict(os.environ)
        env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        command = [
            sys.executable,
            "-m",
            "ml.equal_cost",
            "compare",
            "--trace",
            trace,
            "--candidate",
            "bad=" + candidate,
            "--manifest",
            manifest_path,
            "--out",
            out,
        ]
        first = subprocess.run(
            command, cwd=ROOT, env=env, capture_output=True, text=True
        )
        assert first.returncode == 0, first.stderr
        assert "EQUAL_COST_INFO" in first.stdout, first.stdout
        before = open(out, "rb").read()
        second = subprocess.run(
            command, cwd=ROOT, env=env, capture_output=True, text=True
        )
        assert second.returncode == 0, second.stderr
        assert open(out, "rb").read() == before, "same inputs must produce same bytes"
        report = json.loads(before)
        assert report["candidates"][0]["agreement"] < 1.0
        assert report["gating"] is False

        absent = subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.equal_cost",
                "compare",
                "--trace",
                os.path.join(tmp, "absent.jsonl"),
                "--candidate",
                "bad=" + candidate,
                "--manifest",
                manifest_path,
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert absent.returncode == 1, absent.stdout
        assert "equal_cost" in absent.stderr, absent.stderr
    print("EQUAL_COST_CLI_OK")


def test_record_bounds_and_cost_cap():
    priced = manifest(
        unit_prices={"input_per_mtok_usd": 1.0, "output_per_mtok_usd": 0.0},
        max_cost_usd=0.0000015,
    )
    rows = [
        row(index, index, elapsed=float(index), usage={"input_tokens": 1})
        for index in range(5)
    ]
    fixture, sidecar = record(rows, priced)
    assert len(fixture) == 1, fixture
    assert sidecar["cost_capped"] is True and sidecar["stopped_reason"] == "cost_cap"
    assert sidecar["cost_usd"] == 0.000001
    assert sidecar["input_tokens"] == 1 and sidecar["usage_missing"] == 0

    unbounded = manifest(max_cost_usd=10.0)
    fixture, sidecar = record(rows, unbounded, max_steps=3)
    assert len(fixture) == 3 and sidecar["stopped_reason"] == "max_steps"
    assert sidecar["bounded"] is True and sidecar["cost_capped"] is False

    fixture, sidecar = record(rows, unbounded, budget_s=2.0)
    assert [step["step"] for step in fixture] == [0, 1, 2]
    assert sidecar["stopped_reason"] == "budget"

    fixture, sidecar = record([], unbounded)
    assert fixture == [] and sidecar["steps"] == 0 and sidecar["elapsed_s"] == 0.0

    for bad in (0, -1, MAX_FIXTURE_STEPS + 1):
        try:
            record(rows, unbounded, max_steps=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"max_steps {bad!r} must be refused")
    print("EQUAL_COST_RECORD_OK")


def test_committed_fixture_replays_deterministically():
    trace_path = os.path.join(FIXTURE, "trace.jsonl")
    trace = load_trace(trace_path)
    assert 1 <= len(trace) <= MAX_FIXTURE_STEPS, len(trace)
    cost_manifest = load_manifest(os.path.join(FIXTURE, "cost_manifest.json"))
    candidates = {
        "recorded": index_actions(
            load_rows(os.path.join(FIXTURE, "trace_source.jsonl"))
        ),
        "peer": index_actions(load_rows(os.path.join(FIXTURE, "second_slot.jsonl"))),
    }
    first = compare(trace, candidates, cost_manifest)
    second = compare(trace, candidates, cost_manifest)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    by_name = {item["name"]: item for item in first["candidates"]}
    assert by_name["recorded"]["agreement"] == 1.0
    assert by_name["peer"]["agreement"] < 1.0
    assert first["trace"]["fingerprint"] == trace_fingerprint(trace)

    with open(os.path.join(FIXTURE, "cost_sidecar.json"), encoding="utf-8") as handle:
        sidecar = json.load(handle)
    assert sidecar["schema"] == SIDECAR_SCHEMA
    _, rebuilt = record(
        load_rows(trace_path), cost_manifest, max_steps=MAX_FIXTURE_STEPS
    )
    assert rebuilt == sidecar, "the committed sidecar must match a fresh record"
    print("EQUAL_COST_FIXTURE_OK")


def test_replay_stays_out_of_soak():
    # The comparison is a standalone report: importing it must not pull in the
    # soak, and no soak field reads it, so the liveness verdict cannot move.
    assert "ml.conductor.soak" not in sys.modules
    soak = os.path.join(ROOT, "ml", "conductor", "soak.py")
    with open(soak, encoding="utf-8") as handle:
        assert "equal_cost" not in handle.read()
    print("EQUAL_COST_NO_SOAK_COUPLING_OK")


def main():
    test_manifest_validation_and_cost()
    test_ordering_keys_and_duplicates()
    test_budget_prefix_is_equal_cost()
    test_compare_is_deterministic_and_informational()
    test_cli_compare_never_fails_on_disagreement()
    test_record_bounds_and_cost_cap()
    test_committed_fixture_replays_deterministically()
    test_replay_stays_out_of_soak()
    print("ALL_EQUAL_COST_OK")


if __name__ == "__main__":
    main()

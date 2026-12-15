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

    # Exact ties resolve by content, never by file order.
    tied = [row(0, 5, elapsed=2.0), row(0, 6, elapsed=2.0)]
    forward, _ = index_actions(tied)
    backward, _ = index_actions(list(reversed(tied)))
    assert forward == backward, (forward, backward)

    try:
        index_actions([row(0, 5, agent_id="a1"), row(0, 6, agent_id="b2")])
    except ValueError as exc:
        assert "several agents" in str(exc), exc
    else:
        raise AssertionError("a multi-agent candidate file must be refused")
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
    assert by_name["other"]["cost_is_lower_bound"] is False
    # Missing usage counts as zero in the sum, so the figure is a floor and
    # the report says so instead of presenting it as exact (#1646).
    assert by_name["same"]["cost_is_lower_bound"] is True
    assert by_name["same"]["usage_missing"] == 10
    assert any("lower bound" in note for note in report["notes"])

    # A partial count still costs the known side: the floor is not zero.
    partial_usage = [
        row(index, index % 3, usage={"input_tokens": 100}) for index in range(10)
    ]
    partial_report = compare(
        trace,
        {"partial": index_actions(partial_usage)},
        manifest(),
        budget_s=60.0,
    )
    partial_cost = partial_report["candidates"][0]
    assert partial_cost["cost_is_lower_bound"] is True
    assert partial_cost["usage_missing"] == 10
    # 10 steps x 100 input at 3/Mtok, with the output side unknown.
    assert partial_cost["cost_usd"] == 0.003, partial_cost

    # A zero price makes a missing count exact: no lower-bound note.
    free_manifest = manifest(
        unit_prices={"input_per_mtok_usd": 0.0, "output_per_mtok_usd": 0.0}
    )
    free_report = compare(
        trace, {"same": index_actions(same)}, free_manifest, budget_s=60.0
    )
    assert free_report["candidates"][0]["cost_is_lower_bound"] is False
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

    # A candidate that covers only part of the window says so, and a row with
    # no action never agrees with a trace row that also has none.
    missing = [row(index, index % 3) for index in range(4)]
    partial = [row(index, index % 3) for index in range(5)]
    partial.append({**row(5, 0), "action": None})
    no_action_trace = trace[:5] + [{**trace[5], "action": None}]
    report = compare(
        no_action_trace,
        {"missing": index_actions(missing), "partial": index_actions(partial)},
        manifest(),
        budget_s=60.0,
    )
    by_name = {item["name"]: item for item in report["candidates"]}
    assert by_name["missing"]["covered"] == 4 and by_name["missing"]["steps"] == 6
    assert by_name["missing"]["coverage"] == round(4 / 6, 6)
    assert by_name["partial"]["covered"] == 6
    assert (
        by_name["partial"]["matched"] == 5
    ), "a None action must not match a None trace action"
    assert any("has no action for 2 step(s)" in note for note in report["notes"])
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
        row(
            index,
            index,
            elapsed=float(index),
            usage={"input_tokens": 1, "output_tokens": 0},
        )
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
    assert sidecar["budget_s"] == 2.0 and sidecar["max_steps"] == MAX_FIXTURE_STEPS
    # A numeric string is validated and then compared as the number it names.
    assert record(rows, unbounded, budget_s="2")[1] == sidecar

    # A nonzero price with no token count stops the run instead of pricing
    # the step as free; zero prices make missing usage harmless.
    fixture, sidecar = record([row(index, index) for index in range(3)], unbounded)
    assert fixture == [] and sidecar["stopped_reason"] == "usage_missing"
    assert sidecar["cost_usd"] == 0.0 and sidecar["usage_missing"] == 1
    free = manifest(
        unit_prices={"input_per_mtok_usd": 0.0, "output_per_mtok_usd": 0.0},
        max_cost_usd=10.0,
    )
    fixture, sidecar = record([row(index, index) for index in range(3)], free)
    assert len(fixture) == 3 and sidecar["stopped_reason"] == "end"
    assert sidecar["usage_missing"] == 3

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


def test_cli_record_writes_fixture_and_sidecar():
    with tempfile.TemporaryDirectory() as tmp:
        transcript = os.path.join(tmp, "raw.jsonl")
        manifest_path = os.path.join(tmp, "manifest.json")
        out = os.path.join(tmp, "fixture.jsonl")
        cost_out = os.path.join(tmp, "sidecar.json")
        write_jsonl(
            transcript,
            [
                row(index, index, elapsed=float(index), usage={"input_tokens": 10})
                for index in range(5)
            ],
        )
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "provider": "test",
                    "model": "tiny",
                    "unit_prices": {
                        "input_per_mtok_usd": 1.0,
                        "output_per_mtok_usd": 0.0,
                    },
                    "max_cost_usd": 0.01,
                },
                handle,
            )
        env = dict(os.environ)
        env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ml.equal_cost",
                "record",
                "--transcript",
                transcript,
                "--manifest",
                manifest_path,
                "--out",
                out,
                "--cost-out",
                cost_out,
                "--max-steps",
                "3",
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        assert "EQUAL_COST_RECORDED steps=3" in proc.stdout, proc.stdout
        assert len(load_rows(out)) == 3
        sidecar = json.load(open(cost_out, encoding="utf-8"))
        assert sidecar["steps"] == 3 and sidecar["max_steps"] == 3
        assert sidecar["input_tokens"] == 30
    print("EQUAL_COST_RECORD_CLI_OK")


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

    # --agent narrows the trace only: a peer candidate from another agent
    # still covers every step.
    agent = trace[0]["agent_id"]
    assert len(load_trace(trace_path, agent_id=agent)) == len(trace)
    scoped = compare(load_trace(trace_path, agent_id=agent), candidates, cost_manifest)
    assert all(item["covered"] == item["steps"] for item in scoped["candidates"])

    with open(os.path.join(FIXTURE, "cost_sidecar.json"), encoding="utf-8") as handle:
        sidecar = json.load(handle)
    assert sidecar["schema"] == SIDECAR_SCHEMA
    assert 0 < sidecar["max_steps"] <= MAX_FIXTURE_STEPS
    assert sidecar["budget_s"] == 60.0
    _, rebuilt = record(
        load_rows(trace_path),
        cost_manifest,
        max_steps=sidecar["max_steps"],
        budget_s=sidecar["budget_s"],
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


def test_fingerprint_covers_final_obs_and_info():
    # #1738: the digest is documented to cover observations but dropped the
    # final obs and the whole info block before hashing.
    base = row(0, 1, elapsed=1.0)
    base["obs"] = {"hp": 19}
    changed_obs = dict(base, obs={"hp": 1, "room_id": "dungeon"})
    changed_info = dict(base, info={"reward_vector": {"score": 1.0}})
    prints = {
        trace_fingerprint([trace_step(item)])
        for item in (base, changed_obs, changed_info)
    }
    assert len(prints) == 3, prints
    assert trace_fingerprint([trace_step(base)]) == trace_fingerprint(
        [trace_step(dict(base))]
    )
    print("EQUAL_COST_FINGERPRINT_OK")


def main():
    test_manifest_validation_and_cost()
    test_ordering_keys_and_duplicates()
    test_fingerprint_covers_final_obs_and_info()
    test_budget_prefix_is_equal_cost()
    test_compare_is_deterministic_and_informational()
    test_cli_compare_never_fails_on_disagreement()
    test_cli_record_writes_fixture_and_sidecar()
    test_record_bounds_and_cost_cap()
    test_committed_fixture_replays_deterministically()
    test_replay_stays_out_of_soak()
    print("ALL_EQUAL_COST_OK")


if __name__ == "__main__":
    main()

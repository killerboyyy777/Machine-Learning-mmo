"""Offline tests for the v0.44.0 agent comparison gate.

The eval provider and checkpoint loader are fakes, so no server, no torch
checkpoint and no 600 second sleep is needed.
"""

import asyncio
import json
import math
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from ml import agent_compare as ac  # noqa: E402
from ml import runlog  # noqa: E402
from ml import transcript  # noqa: E402


def _healthy():
    return {
        "provenance": {"ok": True, "detail": "version hashes match current build"},
        "finite_weights": {"bad": 0, "detail": "all recorded weights finite"},
        "loss_finite": {"bad": 0, "detail": "2 loss reading(s) finite"},
    }


def _entry(
    seed,
    champ_actions,
    base_actions,
    calls,
    reward_c=100.0,
    reward_b=100.0,
    skew=0.0,
    over_cap=False,
    incomplete=None,
):
    return {
        "seed": seed,
        "champion": {
            "reward": reward_c,
            "score": reward_c,
            "calls": calls,
            "actions": list(champ_actions),
            "elapsed_raw": 1.0,
            "elapsed": 1.0,
        },
        "baseline": {
            "reward": reward_b,
            "score": reward_b,
            "calls": calls,
            "actions": list(base_actions),
            "elapsed_raw": 1.0,
            "elapsed": 1.0,
        },
        "skew": skew,
        "over_cap": over_cap,
        "incomplete": over_cap if incomplete is None else incomplete,
    }


def _measurement(
    n=10,
    steps=500,
    champ_reward=100.0,
    base_reward=100.0,
    champ_actions=None,
    base_actions=None,
    calls=None,
    skew=0.0,
    over_cap=False,
):
    spread = [index % 10 for index in range(100)]
    champ = spread if champ_actions is None else champ_actions
    base = spread if base_actions is None else base_actions
    full = steps if calls is None else calls
    return {
        "meta": {
            "evaluation_id": "probe",
            "seeds": list(range(n)),
            "steps": steps,
            "wall_clock_cap_s": 600.0,
            "policy": "torch",
            "isolated": True,
            "checkpoint": "champ.pt",
            "baseline": "base.pt",
        },
        "seeds": [
            _entry(
                seed,
                champ,
                base,
                full,
                reward_c=champ_reward,
                reward_b=base_reward,
                skew=skew,
                over_cap=over_cap,
            )
            for seed in range(n)
        ],
        "health": _healthy(),
    }


def _rows(report):
    return {row["id"]: row for row in report["checks"]}


def _provider(clock, durations, rewards, calls):
    state = {"index": 0, "seen": []}

    async def provider(
        act_fn,
        url,
        seed,
        steps,
        reward_mode,
        tag="",
        reward_formula=None,
        run_id=None,
    ):
        index = state["index"]
        state["index"] += 1
        seen = {"fn": act_fn, "tag": tag, "seed": seed, "calls": 0}
        state["seen"].append(seen)
        clock.tick(durations[index])
        for _ in range(calls[index]):
            act_fn([0.0], [True])
        seen["calls"] = calls[index]
        return {"score": float(seed), "reward": rewards[index]}

    provider.state = state
    return provider


def test_collect_wraps_actions_and_pads_clock():
    clock = ac.WallClock(fast=True)

    def raw(feats, mask):
        return 3

    def load(policy, checkpoint):
        return raw

    provider = _provider(
        clock,
        durations=[2.0, 5.0],
        rewards=[105.0, 100.0],
        calls=[5, 5],
    )
    started = time.monotonic()
    measurement = asyncio.run(
        ac.collect(
            "champ.pt",
            "base.pt",
            "torch",
            [0],
            5,
            "score",
            evaluation_id="fixed-id",
            clock=clock,
            provider=provider,
            load=load,
        )
    )
    assert time.monotonic() - started < 1.0

    entry = measurement["seeds"][0]
    champ, base = entry["champion"], entry["baseline"]
    assert champ["calls"] == base["calls"] == 5
    assert champ["actions"] == base["actions"] == [3] * 5
    assert champ["reward"] == 105.0 and base["reward"] == 100.0
    assert champ["elapsed_raw"] == 2.0 and base["elapsed_raw"] == 5.0
    assert champ["elapsed"] == base["elapsed"] == 5.0
    assert entry["skew"] == 3.0 and entry["incomplete"] is False
    assert measurement["meta"]["evaluation_id"] == "fixed-id"

    seen = provider.state["seen"]
    assert len(seen) == 2 and seen[0]["fn"] is not raw
    assert seen[0]["tag"] != seen[1]["tag"]
    assert seen[0]["seed"] == seen[1]["seed"] == 0
    print("COLLECT_WRAP_PAD_OK")


def test_collect_marks_incomplete_and_over_cap_seeds():
    clock = ac.WallClock(fast=True)
    provider = _provider(
        clock,
        durations=[2.0, 1.0],
        rewards=[1.0, 1.0],
        calls=[499, 500],
    )
    measurement = asyncio.run(
        ac.collect(
            "champ.pt",
            "base.pt",
            "torch",
            [0],
            500,
            "score",
            wall_clock_cap_s=1.5,
            clock=clock,
            provider=provider,
            load=lambda policy, checkpoint: lambda feats, mask: 0,
        )
    )
    entry = measurement["seeds"][0]
    assert entry["incomplete"] is True
    assert entry["over_cap"] is True
    assert entry["champion"]["calls"] == 499
    print("COLLECT_INCOMPLETE_OK")


def test_reward_band_and_coverage():
    passing = ac.evaluate(_measurement(champ_reward=91.0, base_reward=100.0))
    row = _rows(passing)["reward.non_regression"]
    assert row["value"] == -9.0 and row["limit"] == -10.0
    assert row["status"] == "pass" and row["provisional"] is True
    assert passing["verdict"] == "PASS", passing["summary"]

    failing = ac.evaluate(_measurement(champ_reward=89.0, base_reward=100.0))
    assert _rows(failing)["reward.non_regression"]["status"] == "fail"
    assert failing["verdict"] == "FAIL"

    thin = ac.evaluate(_measurement(n=9, champ_reward=91.0, base_reward=100.0))
    assert _rows(thin)["reward.non_regression"]["status"] == "skip"
    assert _rows(thin)["coverage.reward"]["status"] == "fail"
    assert thin["verdict"] == "FAIL"
    print("REWARD_BAND_OK")


def test_partial_reward_pair_cannot_change_reward_verdict():
    for champ_reward, partial, expected_diff, expected in (
        (91.0, 1.0, -9.0, "pass"),
        (85.0, 1000.0, -15.0, "fail"),
    ):
        measurement = _measurement(n=11, champ_reward=champ_reward, base_reward=100.0)
        entry = measurement["seeds"][0]
        entry["champion"]["reward"] = partial
        entry["champion"]["calls"] = 1
        entry["baseline"]["calls"] = 1
        entry["incomplete"] = True
        report = ac.evaluate(measurement)
        row = _rows(report)["reward.non_regression"]
        assert row["value"] == expected_diff, row
        assert row["status"] == expected, row
        assert _rows(report)["survival.completion"]["value"] == round(10 / 11, 6)
        assert report["verdict"] == ("PASS" if expected == "pass" else "FAIL")
    print("COMPLETE_PAIRS_OK")


def test_survival_completion_thresholds():
    measurement = _measurement()
    for entry in measurement["seeds"][8:]:
        entry["champion"]["calls"] = 499
        entry["baseline"]["calls"] = 499
    passing = ac.evaluate(measurement)
    row = _rows(passing)["survival.completion"]
    assert row["value"] == 0.8 and row["status"] == "pass"
    assert _rows(passing)["survival.completion_delta"]["value"] == 0.0

    for entry in measurement["seeds"][7:9]:
        entry["champion"]["calls"] = 499
    low = ac.evaluate(measurement)
    assert _rows(low)["survival.completion"]["status"] == "fail"

    delta_case = _measurement()
    for entry in delta_case["seeds"][8:]:
        entry["champion"]["calls"] = 499
    delta_case["seeds"][9]["baseline"]["calls"] = 499
    delta = ac.evaluate(delta_case)
    row = _rows(delta)["survival.completion_delta"]
    assert row["value"] == -0.1 and row["status"] == "fail"
    print("SURVIVAL_COMPLETION_OK")


def test_diversity_collapse_and_deltas():
    spread = [index % 10 for index in range(100)]
    flat = [0] * 100
    report = ac.evaluate(_measurement(champ_actions=flat, base_actions=spread))
    assert _rows(report)["diversity.mode_collapse"]["value"] is True
    assert _rows(report)["diversity.mode_collapse"]["status"] == "fail"
    assert _rows(report)["diversity.top_action_share"]["status"] == "fail"
    assert _rows(report)["diversity.entropy_norm"]["status"] == "fail"
    assert report["verdict"] == "FAIL"

    even = ac.evaluate(_measurement(champ_actions=spread, base_actions=spread))
    assert _rows(even)["diversity.mode_collapse"]["value"] is False
    assert _rows(even)["diversity.mode_collapse"]["status"] == "pass"
    assert _rows(even)["diversity.top_action_share"]["value"] == 0.0
    assert _rows(even)["diversity.entropy_norm"]["value"] == 0.0
    print("DIVERSITY_COLLAPSE_OK")


def _linear_ckpt(version, weights=None):
    return {
        "weights": [[0.1, -0.2], [0.3, 0.4]] if weights is None else weights,
        "bias": [0.0, 0.1],
        "training_steps": 500,
        "obs_size": 2,
        "n_actions": 2,
        "version": dict(version),
    }


def _fixed_version_fn(expected):
    def version_fn(obs_size, n_actions, root=None):
        return dict(expected)

    return version_fn


def test_provenance_matches_mismatch_and_linear_health():
    version = {"config_hash": "a" * 16, "world_hash": "b" * 16}
    ckpt = {
        "version": dict(version),
        "obs_size": 4,
        "n_actions": 2,
        "q_state_dict": {},
        "target_state_dict": {},
        "rnd_mean": 0.0,
        "rnd_var": 1.0,
    }
    version_fn = _fixed_version_fn(version)

    good = _measurement()
    ac.add_policy_health(
        good, "champ.pt", checkpoint_loader=lambda path: ckpt, version_fn=version_fn
    )
    assert _rows(ac.evaluate(good))["policy_health.provenance"]["status"] == "pass"

    bad = _measurement()
    drifted = {**ckpt, "version": {**version, "config_hash": "c" * 16}}
    ac.add_policy_health(
        bad, "champ.pt", checkpoint_loader=lambda path: drifted, version_fn=version_fn
    )
    row = _rows(ac.evaluate(bad))["policy_health.provenance"]
    assert row["status"] == "fail" and "differs" in row["detail"]

    missing = _measurement()
    ac.add_policy_health(
        missing,
        "champ.pt",
        checkpoint_loader=lambda path: {"q_state_dict": {}},
        version_fn=version_fn,
    )
    row = _rows(ac.evaluate(missing))["policy_health.provenance"]
    assert row["status"] == "fail" and "no version dict" in row["detail"]

    # #2121: a checkpoint saved before world_hash existed carries no field
    # and is assumed compatible (versioning.version_notes).
    legacy = _measurement()
    old = {**ckpt, "version": {"config_hash": version["config_hash"]}}
    ac.add_policy_health(
        legacy, "champ.pt", checkpoint_loader=lambda path: old, version_fn=version_fn
    )
    assert _rows(ac.evaluate(legacy))["policy_health.provenance"]["status"] == "pass"

    linear = _measurement()
    linear["meta"]["policy"] = "linear"
    ac.add_policy_health(
        linear,
        "champ.json",
        checkpoint_loader=lambda path: _linear_ckpt(version),
        version_fn=version_fn,
    )
    rows = _rows(ac.evaluate(linear))
    assert rows["policy_health.provenance"]["status"] == "pass"
    assert rows["policy_health.finite_weights"]["status"] == "pass"
    assert rows["policy_health.loss_finite"]["status"] == "skip"

    linear_bad = _measurement()
    linear_bad["meta"]["policy"] = "linear"
    ac.add_policy_health(
        linear_bad,
        "champ.json",
        checkpoint_loader=lambda path: _linear_ckpt(
            version, weights=[[float("nan"), -0.2], [0.3, 0.4]]
        ),
        version_fn=version_fn,
    )
    row = _rows(ac.evaluate(linear_bad))["policy_health.finite_weights"]
    assert row["status"] == "fail" and "weights[0][0]" in row["detail"]

    linear_drift = _measurement()
    linear_drift["meta"]["policy"] = "linear"
    drifted_linear = _linear_ckpt(version)
    drifted_linear["version"] = {**version, "world_hash": "c" * 16}
    ac.add_policy_health(
        linear_drift,
        "champ.json",
        checkpoint_loader=lambda path: drifted_linear,
        version_fn=version_fn,
    )
    row = _rows(ac.evaluate(linear_drift))["policy_health.provenance"]
    assert row["status"] == "fail" and "differs" in row["detail"]
    print("PROVENANCE_OK")


def test_linear_policy_gate_passes_with_ml_client_run_log():
    version = {"config_hash": "a" * 16, "world_hash": "b" * 16}
    run_id = "20261128-120001"
    samples = [
        {
            "steps": 50 * index,
            "total_steps": 50 * index,
            "score": float(index),
            "avg_reward": 0.25,
            "epsilon": 0.5,
        }
        for index in (1, 2)
    ]
    with tempfile.TemporaryDirectory() as root:
        _write_run(root, run_id, samples)
        measurement = _measurement(champ_reward=91.0, base_reward=100.0)
        measurement["meta"]["policy"] = "linear"
        ac.add_policy_health(
            measurement,
            "champ.json",
            checkpoint_loader=lambda path: _linear_ckpt(version),
            version_fn=_fixed_version_fn(version),
            run_id=run_id,
            run_root=root,
        )
        report = ac.evaluate(measurement)
        rows = _rows(report)
        assert rows["policy_health.provenance"]["status"] == "pass"
        assert rows["policy_health.finite_weights"]["status"] == "pass"
        assert rows["policy_health.loss_finite"]["status"] == "skip"
        assert "no loss samples" in rows["policy_health.loss_finite"]["detail"]
        assert "coverage.policy_health" not in rows
        assert report["verdict"] == "PASS", report["summary"]
    print("LINEAR_GATE_OK")


def test_non_finite_reward_fails_closed():
    # #1166: an infinite baseline must never make an infinite regression pass.
    report = ac.evaluate(_measurement(champ_reward=0.0, base_reward=float("inf")))
    row = _rows(report)["reward.non_regression"]
    assert row["status"] == "fail", row
    assert "non-finite" in row["detail"], row
    assert report["verdict"] == "FAIL", report["summary"]
    assert report["summary"]["blocking_fail"] >= 1
    print("NON_FINITE_REWARD_FAIL_OK")


def test_finite_rejects_scalar_nonfinite_tensor():
    # #1984: a 0-dim tensor is a scalar after tolist(), not a container.
    try:
        import torch
    except ImportError:
        print("FINITE_SCALAR_TENSOR_SKIP")
        return
    assert ac._finite(torch.tensor(float("inf"))) is False
    assert ac._finite(torch.tensor(float("nan"))) is False
    assert ac._finite(torch.tensor(1.0)) is True
    assert ac._finite(torch.tensor([1.0, float("inf")])) is False
    print("FINITE_SCALAR_TENSOR_OK")


def test_finite_rejects_oversized_int():
    # #1167: a large checkpoint int must count as bad, not raise.
    assert ac._finite(10**400) is False
    m = _measurement()
    ck = {
        "version": {},
        "q_state_dict": {},
        "target_state_dict": {},
        "optimizer_state_dict": {"state": {0: {"step": 10**400}}},
    }
    ac.add_policy_health(
        m,
        "c.pt",
        checkpoint_loader=lambda path: ck,
        version_fn=lambda *a, **k: {},
    )
    row = _rows(ac.evaluate(m))["policy_health.finite_weights"]
    assert row["status"] == "fail" and row["value"] >= 1, row
    print("FINITE_OVERSIZED_OK")


def test_unhashable_archetype_label_skips():
    # #1168: a malformed label must not abort the report.
    m = _measurement()
    m["ladder"] = {"entries": [{"archetype": ["fighter"]}] * 12}
    rows = _rows(ac.evaluate(m))
    assert rows["archetype.dominance"]["status"] == "skip"
    print("UNHASHABLE_ARCHETYPE_SKIP_OK")


def test_finite_weights():
    valid = {
        "q_state_dict": {"w": [0.1, -0.2]},
        "target_state_dict": {"w": [0.1, -0.2]},
        "rnd_mean": 0.0,
        "rnd_var": 1.0,
    }
    good = _measurement()
    ac.add_policy_health(
        good,
        "champ.pt",
        checkpoint_loader=lambda path: valid,
        version_fn=lambda *a, **k: {},
    )
    assert _rows(ac.evaluate(good))["policy_health.finite_weights"]["status"] == "pass"

    broken = {
        **valid,
        "q_state_dict": {"w": [0.1, float("nan")]},
        "rnd_var": float("inf"),
    }
    bad = _measurement()
    ac.add_policy_health(
        bad,
        "champ.pt",
        checkpoint_loader=lambda path: broken,
        version_fn=lambda *a, **k: {},
    )
    row = _rows(ac.evaluate(bad))["policy_health.finite_weights"]
    assert row["value"] == 2 and row["status"] == "fail"
    assert "q_state_dict.w" in row["detail"] and "rnd_var" in row["detail"]

    def unreadable(path):
        raise OSError("checkpoint missing")

    missing_file = _measurement()
    ac.add_policy_health(missing_file, "champ.pt", checkpoint_loader=unreadable)
    row = _rows(ac.evaluate(missing_file))["policy_health.finite_weights"]
    assert row["status"] == "fail"
    print("FINITE_WEIGHTS_OK")


def test_finite_weights_covers_rnd_and_optimizer_sections():
    def ckpt_for(section, value):
        ckpt = {
            "q_state_dict": {"w": [0.1]},
            "target_state_dict": {"w": [0.1]},
            "rnd_mean": 0.0,
            "rnd_var": 1.0,
            "rnd_pred_state_dict": {"p": [0.2]},
            "optimizer_state_dict": {
                "state": {0: {"exp_avg": [0.3]}},
                "param_groups": [{"lr": 0.1}],
            },
            "rnd_opt_state_dict": {
                "state": {0: {"exp_avg": [0.4]}},
                "param_groups": [{"lr": 0.1}],
            },
        }
        if section == "rnd_pred_state_dict":
            ckpt[section]["p"] = [value]
        else:
            ckpt[section]["state"][0]["exp_avg"] = [value]
        return ckpt

    for section, value in (
        ("rnd_pred_state_dict", float("nan")),
        ("optimizer_state_dict", float("inf")),
        ("rnd_opt_state_dict", float("nan")),
    ):
        measurement = _measurement()
        ac.add_policy_health(
            measurement,
            "champ.pt",
            checkpoint_loader=lambda path, section=section, value=value: ckpt_for(
                section, value
            ),
            version_fn=lambda *a, **k: {},
        )
        row = _rows(ac.evaluate(measurement))["policy_health.finite_weights"]
        assert row["value"] == 1 and row["status"] == "fail", (section, row)
        assert section in row["detail"], row
        if section == "rnd_pred_state_dict":
            assert "rnd_pred_state_dict.p" in row["detail"], row
        else:
            assert "exp_avg" in row["detail"], row

    clean = _measurement()
    ac.add_policy_health(
        clean,
        "champ.pt",
        checkpoint_loader=lambda path: ckpt_for("rnd_pred_state_dict", 0.2),
        version_fn=lambda *a, **k: {},
    )
    assert _rows(ac.evaluate(clean))["policy_health.finite_weights"]["status"] == "pass"
    print("FINITE_RND_OPT_OK")


def test_finite_weights_requires_core_torch_sections():
    # #1396: a checkpoint that loads but has no q/target weights is not
    # healthy, and a non-finite RND target must be reported.
    bare = _measurement()
    ac.add_policy_health(
        bare,
        "champ.pt",
        checkpoint_loader=lambda path: {"version": {}},
        version_fn=lambda *a, **k: {},
    )
    row = _rows(ac.evaluate(bare))["policy_health.finite_weights"]
    assert row["status"] == "fail", row
    assert "q_state_dict" in row["detail"] and "target_state_dict" in row["detail"], row

    rnd_bad = _measurement()
    ac.add_policy_health(
        rnd_bad,
        "champ.pt",
        checkpoint_loader=lambda path: {
            "q_state_dict": {"w": [0.1]},
            "target_state_dict": {"w": [0.1]},
            "rnd_target_state_dict": {"w": [float("nan")]},
        },
        version_fn=lambda *a, **k: {},
    )
    row = _rows(ac.evaluate(rnd_bad))["policy_health.finite_weights"]
    assert row["status"] == "fail", row
    assert "rnd_target_state_dict.w" in row["detail"], row
    print("FINITE_CORE_SECTIONS_OK")


def test_non_dict_checkpoint_root_fails_closed():
    for root in ([], "not a checkpoint", 7, None):
        measurement = _measurement()
        ac.add_policy_health(
            measurement,
            "champ.pt",
            checkpoint_loader=lambda path, root=root: root,
            version_fn=lambda *a, **k: {},
        )
        provenance = measurement["health"]["provenance"]
        weights = measurement["health"]["finite_weights"]
        assert provenance["ok"] is False, root
        assert "not a dict" in provenance["detail"], provenance
        assert weights["bad"] >= 1, weights
        rows = _rows(ac.evaluate(measurement))
        assert rows["policy_health.provenance"]["status"] == "fail"
        assert rows["policy_health.finite_weights"]["status"] == "fail"
    print("CHECKPOINT_ROOT_OK")


def _write_run(root, run_id, samples):
    folder = os.path.join(root, run_id)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, runlog.SAMPLES_NAME), "w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample) + "\n")


def test_loss_finite_reads_runlog():
    run_id = "20261128-120000"
    with tempfile.TemporaryDirectory() as root:
        _write_run(
            root,
            run_id,
            [
                {"td_loss": 1.0, "rnd_loss": 0.5},
                {"td_loss": float("inf"), "rnd_loss": 0.5},
            ],
        )
        samples = runlog.read_samples(root, run_id)
        assert len(samples) == 2 and not math.isfinite(samples[1]["td_loss"])

        measurement = _measurement()
        measurement["meta"]["policy"] = "linear"
        ac.add_policy_health(measurement, "champ.json", run_id=run_id, run_root=root)
        row = _rows(ac.evaluate(measurement))["policy_health.loss_finite"]
        assert row["value"] == 1 and row["status"] == "fail"

        _write_run(
            root,
            run_id,
            [
                {"td_loss": 1.0, "rnd_loss": None},
                {"td_loss": 0.2, "rnd_loss": 0.5},
            ],
        )
        clean = _measurement()
        clean["meta"]["policy"] = "linear"
        ac.add_policy_health(clean, "champ.json", run_id=run_id, run_root=root)
        row = _rows(ac.evaluate(clean))["policy_health.loss_finite"]
        assert row["value"] == 0 and row["status"] == "pass"

        empty = _measurement()
        empty["meta"]["policy"] = "linear"
        ac.add_policy_health(
            empty, "champ.json", run_id="20261128-120001", run_root=root
        )
        row = _rows(ac.evaluate(empty))["policy_health.loss_finite"]
        assert row["status"] == "skip" and "no loss samples" in row["detail"]
    print("LOSS_FINITE_OK")


def test_loss_finite_skips_non_object_samples():
    run_id = "20261128-120005"
    with tempfile.TemporaryDirectory() as root:
        _write_run(root, run_id, [["td_loss"], "td_loss", {"td_loss": 0.5}])
        measurement = _measurement()
        measurement["meta"]["policy"] = "linear"
        ac.add_policy_health(measurement, "champ.json", run_id=run_id, run_root=root)
        row = _rows(ac.evaluate(measurement))["policy_health.loss_finite"]
        assert row["value"] == 0 and row["status"] == "pass", row
    print("LOSS_FINITE_SKIPS_BAD_LINES_OK")


def test_timing_skew_and_cap():
    skewed = ac.evaluate(_measurement(skew=40.0, over_cap=True))
    assert _rows(skewed)["timing.clock_skew"]["status"] == "fail"
    assert _rows(skewed)["timing.wall_clock_cap"]["value"] == 10
    assert _rows(skewed)["timing.wall_clock_cap"]["status"] == "fail"

    steady = ac.evaluate(_measurement(skew=10.0, over_cap=False))
    assert _rows(steady)["timing.clock_skew"]["status"] == "pass"
    assert _rows(steady)["timing.wall_clock_cap"]["status"] == "pass"
    print("TIMING_OK")


def test_report_shape_and_score_command():
    measurement = _measurement(champ_reward=91.0, base_reward=100.0)
    report = ac.evaluate(measurement)
    assert report["schema"] == "agent_compare_report/v1"
    assert report["evaluation_id"] == "probe"
    assert report["seeds"] == list(range(10))
    assert report["steps"] == 500 and report["wall_clock_cap_s"] == 600.0
    assert len(report["rewards"]["champion"]) == 10
    assert len(report["elapsed"]["baseline"]) == 10
    assert set(report["summary"]) == {
        "pass",
        "fail",
        "skip",
        "blocking_fail",
        "failing",
        "skipped",
    }
    for row in report["checks"]:
        assert set(row) == {
            "id",
            "scenario",
            "metric",
            "op",
            "value",
            "limit",
            "blocking",
            "provisional",
            "status",
            "detail",
        }

    with tempfile.TemporaryDirectory() as folder:
        source = os.path.join(folder, "captures.json")
        target = os.path.join(folder, "report.json")
        with open(source, "w", encoding="utf-8") as fh:
            json.dump(measurement, fh)
        code = ac.main(["score", "--measurements", source, "--out", target])
        assert code == 0
        with open(target, encoding="utf-8") as fh:
            saved = json.load(fh)
        assert saved == report
    print("REPORT_SHAPE_OK")


def _fake_dqn_module():
    import types

    fake = types.ModuleType("torch_agents.dqn_agent")

    class FakeDQN:
        created = []
        load_result = False

        def __init__(self, her=False):
            self.her = her
            self.goal = []
            FakeDQN.created.append(self)

        def load_weights(self, checkpoint):
            return FakeDQN.load_result

        def set_goal(self, goal):
            self.goal = list(goal.values()) if goal else []

        def act(self, feats, epsilon, mask):
            return 0

    fake.TorchDQNAgent = FakeDQN
    saved = sys.modules.get("torch_agents.dqn_agent")
    sys.modules["torch_agents.dqn_agent"] = fake
    return saved, FakeDQN


def _restore_dqn_module(saved):
    if saved is None:
        sys.modules.pop("torch_agents.dqn_agent", None)
    else:
        sys.modules["torch_agents.dqn_agent"] = saved


def test_default_loader_refuses_unloaded_and_honors_her():
    saved, fake = _fake_dqn_module()
    try:
        loader = ac._load_eval_agent(her=True)
        try:
            loader("torch", "champ.pt")
        except ValueError as exc:
            assert "did not load" in str(exc)
            assert "her=True" in str(exc)
        else:
            raise AssertionError("unloaded checkpoint must be refused")
        assert fake.created[-1].her is True

        fake.load_result = True
        act = loader("torch", "champ.pt")
        assert callable(act) and fake.created[-1].her is True
    finally:
        _restore_dqn_module(saved)
    print("LOADER_GUARD_OK")


def test_collect_fails_closed_on_unloaded_weights():
    saved, _fake = _fake_dqn_module()
    clock = ac.WallClock(fast=True)
    provider = _provider(clock, durations=[1.0], rewards=[100.0], calls=[5])
    try:
        try:
            asyncio.run(
                ac.collect(
                    "champ.pt",
                    "base.pt",
                    "torch",
                    [0],
                    5,
                    "score",
                    clock=clock,
                    provider=provider,
                    her=True,
                )
            )
        except ValueError as exc:
            assert "did not load" in str(exc)
        else:
            raise AssertionError("collect must fail when weights did not load")
        assert provider.state["seen"] == []
    finally:
        _restore_dqn_module(saved)
    print("COLLECT_GUARD_OK")


def _world_provider(worlds, seen):
    async def provider(act_fn, url, seed, steps, reward_mode, **kwargs):
        before = dict(worlds[url])
        seen.append((url, before))
        worlds[url]["npc_alive"] = False
        for _ in range(steps):
            act_fn([0.0], [True])
        return {"score": 1.0, "reward": 1.0}

    return provider


def test_isolated_pair_starts_from_the_same_world_state():
    worlds = {"ws://champ": {"npc_alive": True}, "ws://base": {"npc_alive": True}}
    seen = []
    measurement = asyncio.run(
        ac.collect(
            "champ.pt",
            "base.pt",
            "torch",
            [0],
            2,
            "score",
            url="ws://champ",
            baseline_url="ws://base",
            clock=ac.WallClock(fast=True),
            provider=_world_provider(worlds, seen),
            load=lambda policy, checkpoint: lambda feats, mask: 0,
        )
    )
    assert measurement["meta"]["isolated"] is True
    assert [url for url, _ in seen] == ["ws://champ", "ws://base"]
    assert seen[0][1]["npc_alive"] is seen[1][1]["npc_alive"] is True
    assert worlds["ws://champ"]["npc_alive"] is False
    print("ISOLATED_WORLD_OK")


def test_collect_without_baseline_url_stays_non_isolated():
    seen = []
    measurement = asyncio.run(
        ac.collect(
            "champ.pt",
            "base.pt",
            "torch",
            [0],
            2,
            "score",
            url="ws://shared",
            clock=ac.WallClock(fast=True),
            provider=_world_provider({"ws://shared": {"npc_alive": True}}, seen),
            load=lambda policy, checkpoint: lambda feats, mask: 0,
        )
    )
    assert measurement["meta"]["isolated"] is False
    assert measurement["meta"]["baseline_url"] == "ws://shared"
    assert [url for url, _ in seen] == ["ws://shared", "ws://shared"]
    assert seen[1][1]["npc_alive"] is False
    print("SHARED_WORLD_OK")


def test_non_isolated_report_marks_reward_and_survival_non_blocking():
    measurement = _measurement(n=13, champ_reward=50.0, base_reward=100.0)
    measurement["meta"]["isolated"] = False
    for entry in measurement["seeds"][10:]:
        entry["champion"]["calls"] = 1
        entry["incomplete"] = True
    rows = _rows(ac.evaluate(measurement))
    for check_id in (
        "reward.non_regression",
        "survival.completion",
        "survival.completion_delta",
    ):
        assert rows[check_id]["status"] == "fail", check_id
        assert rows[check_id]["blocking"] is False, check_id
        assert "non-isolated" in rows[check_id]["detail"], check_id
    assert ac.evaluate(measurement)["verdict"] == "PASS"

    measurement["meta"]["isolated"] = True
    blocking = ac.evaluate(measurement)
    assert blocking["isolated"] is True
    assert _rows(blocking)["reward.non_regression"]["blocking"] is True
    assert blocking["verdict"] == "FAIL"
    print("NON_ISOLATED_NON_BLOCKING_OK")


def test_collect_timeout_bounds_hung_provider():
    calls = {"n": 0}

    async def provider(act_fn, url, seed, steps, reward_mode, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            await asyncio.sleep(3600)
        for _ in range(steps):
            act_fn([0.0], [True])
        return {"score": 1.0, "reward": 1.0}

    started = time.monotonic()
    measurement = asyncio.run(
        ac.collect(
            "champ.pt",
            "base.pt",
            "torch",
            [0],
            2,
            "score",
            wall_clock_cap_s=0.05,
            provider=provider,
            load=lambda policy, checkpoint: lambda feats, mask: 0,
        )
    )
    assert time.monotonic() - started < 1.0
    entry = measurement["seeds"][0]
    assert entry["timeout"] is True
    assert entry["over_cap"] is True and entry["incomplete"] is True
    assert entry["champion"]["calls"] == 0
    assert entry["baseline"]["calls"] == 2
    print("TIMEOUT_OK")


def test_collect_shares_goal_pair_and_repeats():
    saved, fake = _fake_dqn_module()
    fake.load_result = True

    def provider_factory(seen):
        async def provider(act_fn, url, seed, steps, reward_mode, **kwargs):
            seen.append((seed, url, list(act_fn.act_fn.goal)))
            for _ in range(steps):
                act_fn([0.0], [True])
            return {"score": 1.0, "reward": 1.0}

        return provider

    def run():
        seen = []
        fake.created.clear()
        measurement = asyncio.run(
            ac.collect(
                "champ.pt",
                "base.pt",
                "torch",
                [0, 1],
                2,
                "score",
                her=True,
                clock=ac.WallClock(fast=True),
                provider=provider_factory(seen),
                load=ac._load_eval_agent(her=True),
            )
        )
        return seen, measurement

    try:
        seen, measurement = run()
        again, repeated = run()
    finally:
        _restore_dqn_module(saved)

    assert len(seen) == 4
    assert seen[0][2] == seen[1][2] and seen[0][2]
    assert seen[2][2] == seen[3][2] and seen[2][2]
    assert seen == again
    assert measurement["seeds"][0]["goal"] == seen[0][2]
    assert repeated["seeds"][0]["goal"] == seen[0][2]
    print("COLLECT_GOAL_PAIR_OK")


def _incarnation_rows(
    incarnations, actions_per=100, spread=10, collapse_from=None, spreads=None
):
    rows = []
    for index, incarnation in enumerate(incarnations):
        width = spreads[index] if spreads is not None else spread
        for step in range(actions_per):
            action = (
                0
                if collapse_from is not None and index >= collapse_from
                else step % width
            )
            rows.append({"incarnation": incarnation, "action": action, "step": step})
    return rows


def _ladder_entries(counts):
    return [
        {"name": f"agent-{index}", "archetype": name}
        for name, number in counts.items()
        for index in range(number)
    ]


def test_churn_diversity_pass_fail_and_skip():
    steady = _measurement()
    ac.add_churn_diversity(steady, rows=_incarnation_rows([0, 1]))
    row = _rows(ac.evaluate(steady))["diversity.churn_collapse"]
    assert row["value"] == 0.0 and row["status"] == "pass"
    assert row["limit"] == ac.MAX_CHURN_ENTROPY_DROP
    assert row["blocking"] is True and row["provisional"] is True
    assert "incarnation 0" in row["detail"] and "incarnation 1" in row["detail"]
    assert "entropy=" in row["detail"]

    collapsed = _measurement()
    ac.add_churn_diversity(collapsed, rows=_incarnation_rows([0, 1], collapse_from=1))
    report = ac.evaluate(collapsed)
    row = _rows(report)["diversity.churn_collapse"]
    assert row["value"] > ac.MAX_CHURN_ENTROPY_DROP and row["status"] == "fail"
    assert report["verdict"] == "FAIL"

    assert (
        _rows(ac.evaluate(_measurement()))["diversity.churn_collapse"]["status"]
        == "skip"
    )
    unlabelled = _measurement()
    ac.add_churn_diversity(unlabelled, rows=[{"action": 0} for _ in range(100)])
    assert (
        _rows(ac.evaluate(unlabelled))["diversity.churn_collapse"]["status"] == "skip"
    )
    one_generation = _measurement()
    ac.add_churn_diversity(one_generation, rows=_incarnation_rows([0]))
    assert (
        _rows(ac.evaluate(one_generation))["diversity.churn_collapse"]["status"]
        == "skip"
    )
    print("CHURN_DIVERSITY_OK")


def test_churn_reads_transcript_in_score_path():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "actions.jsonl")
        for incarnation, actions in ((0, [0, 1] * 50), (2, [3] * 100)):
            writer = transcript.TranscriptWriter(path, incarnation=incarnation)
            for action in actions:
                writer.record(action=action)
        assert len(transcript.read_transcript(path)) == 200

        measurement = _measurement()
        measurement["churn"] = {"transcript": path, "window": 100}
        source = os.path.join(folder, "captures.json")
        target = os.path.join(folder, "report.json")
        with open(source, "w", encoding="utf-8") as fh:
            json.dump(measurement, fh)
        code = ac.main(["score", "--measurements", source, "--out", target])
        assert code == 1
        with open(target, encoding="utf-8") as fh:
            report = json.load(fh)
        row = _rows(report)["diversity.churn_collapse"]
        assert row["value"] > ac.MAX_CHURN_ENTROPY_DROP and row["status"] == "fail"
        assert row["limit"] == ac.MAX_CHURN_ENTROPY_DROP
    print("CHURN_SCORE_TRANSCRIPT_OK")


def test_churn_sort_numeric_incarnations():
    two_digits = _measurement()
    ac.add_churn_diversity(two_digits, rows=_incarnation_rows([2, 10], collapse_from=1))
    row = _rows(ac.evaluate(two_digits))["diversity.churn_collapse"]
    assert row["status"] == "fail", row
    assert "incarnation 2 window" in row["detail"], row
    assert "incarnation 10 window" in row["detail"], row

    through_ten = _measurement()
    ac.add_churn_diversity(
        through_ten, rows=_incarnation_rows(list(range(11)), collapse_from=10)
    )
    row = _rows(ac.evaluate(through_ten))["diversity.churn_collapse"]
    assert row["status"] == "fail", row
    assert "incarnation 10 window" in row["detail"], row

    mixed = _measurement()
    ac.add_churn_diversity(
        mixed,
        rows=[
            {"incarnation": label, "action": step % 10}
            for label in (0, "gen-1")
            for step in range(100)
        ],
    )
    first = _rows(ac.evaluate(mixed))["diversity.churn_collapse"]
    second = _rows(ac.evaluate(mixed))["diversity.churn_collapse"]
    assert first == second, (first, second)
    print("CHURN_NUMERIC_INCARNATIONS_OK")


def test_churn_uses_raw_entropy_for_partial_variety_loss():
    measurement = _measurement()
    ac.add_churn_diversity(measurement, rows=_incarnation_rows([0, 1], spreads=[10, 2]))
    row = _rows(ac.evaluate(measurement))["diversity.churn_collapse"]
    assert row["limit"] == ac.MAX_CHURN_ENTROPY_DROP
    assert row["value"] > ac.MAX_CHURN_ENTROPY_DROP, row
    assert row["status"] == "fail", row
    assert "entropy=" in row["detail"] and "entropy_norm" not in row["detail"]
    print("CHURN_RAW_ENTROPY_OK")


def test_churn_skips_malformed_window():
    for bad in ("oops", 0, -1):
        measurement = _measurement()
        ac.add_churn_diversity(
            measurement,
            rows=_incarnation_rows([0, 1], collapse_from=1),
            window=bad,
        )
        row = _rows(ac.evaluate(measurement))["diversity.churn_collapse"]
        assert row["status"] == "skip", (bad, row)
        assert "positive integer" in row["detail"], row

    stored = _measurement()
    stored["churn"] = {
        "rows": _incarnation_rows([0, 1], collapse_from=1),
        "window": "oops",
    }
    assert _rows(ac.evaluate(stored))["diversity.churn_collapse"]["status"] == "skip"
    print("CHURN_WINDOW_GUARD_OK")


def test_churn_score_skips_unreadable_transcript():
    with tempfile.TemporaryDirectory() as folder:
        measurement = _measurement()
        measurement["churn"] = {"transcript": folder, "window": 100}
        source = os.path.join(folder, "captures.json")
        target = os.path.join(folder, "report.json")
        with open(source, "w", encoding="utf-8") as fh:
            json.dump(measurement, fh)
        code = ac.main(["score", "--measurements", source, "--out", target])
        assert code == 0
        with open(target, encoding="utf-8") as fh:
            report = json.load(fh)
        row = _rows(report)["diversity.churn_collapse"]
        assert row["status"] == "skip", row
        assert "cannot read churn transcript" in row["detail"], row
    print("CHURN_SCORE_GUARD_OK")


def test_churn_run_guard_rejects_unreadable_transcript():
    original_collect = ac.collect
    original_health = ac.add_policy_health

    async def fake_collect(*args, **kwargs):
        return _measurement()

    ac.collect = fake_collect
    ac.add_policy_health = lambda *args, **kwargs: None
    try:
        with tempfile.TemporaryDirectory() as folder:
            try:
                ac.main(
                    [
                        "run",
                        "--checkpoint",
                        "champ.pt",
                        "--baseline",
                        "base.pt",
                        "--churn-transcript",
                        folder,
                        "--out",
                        os.path.join(folder, "report.json"),
                    ]
                )
            except SystemExit as exc:
                assert exc.code == 2, exc.code
            else:
                raise AssertionError("run must reject an unreadable transcript")
    finally:
        ac.collect = original_collect
        ac.add_policy_health = original_health
    print("CHURN_RUN_GUARD_OK")


def test_churn_data_does_not_cover_diversity_scenario():
    measurement = _measurement(champ_actions=[], base_actions=[])
    ac.add_churn_diversity(measurement, rows=_incarnation_rows([0, 1]))
    report = ac.evaluate(measurement)
    rows = _rows(report)
    assert rows["diversity.churn_collapse"]["status"] == "pass"
    assert rows["diversity.mode_collapse"]["status"] == "skip"
    assert rows["coverage.diversity"]["status"] == "fail"
    assert "coverage.churn" not in rows
    assert report["verdict"] == "FAIL"
    print("CHURN_SCENARIO_COVERAGE_OK")


def test_churn_run_guard_rejects_missing_transcript():
    original_collect = ac.collect
    original_health = ac.add_policy_health

    async def fake_collect(*args, **kwargs):
        return _measurement()

    ac.collect = fake_collect
    ac.add_policy_health = lambda *args, **kwargs: None
    try:
        with tempfile.TemporaryDirectory() as folder:
            missing = os.path.join(folder, "missing.jsonl")
            try:
                ac.main(
                    [
                        "run",
                        "--checkpoint",
                        "champ.pt",
                        "--baseline",
                        "base.pt",
                        "--churn-transcript",
                        missing,
                        "--out",
                        os.path.join(folder, "report.json"),
                    ]
                )
            except SystemExit as exc:
                assert exc.code == 2, exc.code
            else:
                raise AssertionError("run must reject a missing transcript")
    finally:
        ac.collect = original_collect
        ac.add_policy_health = original_health
    print("CHURN_MISSING_PATH_OK")


def test_churn_score_prefers_inline_rows_over_error():
    with tempfile.TemporaryDirectory() as folder:
        measurement = _measurement()
        measurement["churn"] = {
            "rows": _incarnation_rows([0, 1], collapse_from=1),
            "window": 100,
            "transcript": folder,
        }
        source = os.path.join(folder, "captures.json")
        target = os.path.join(folder, "report.json")
        with open(source, "w", encoding="utf-8") as fh:
            json.dump(measurement, fh)
        code = ac.main(["score", "--measurements", source, "--out", target])
        assert code == 1
        with open(target, encoding="utf-8") as fh:
            report = json.load(fh)
        assert _rows(report)["diversity.churn_collapse"]["status"] == "fail"

    direct = _measurement()
    direct["churn"] = {
        "rows": _incarnation_rows([0, 1], collapse_from=1),
        "error": "cannot read churn transcript",
    }
    assert _rows(ac.evaluate(direct))["diversity.churn_collapse"]["status"] == "fail"
    print("CHURN_INLINE_ROWS_OK")


def test_churn_stray_high_incarnation_cannot_hide_collapse():
    rows = _incarnation_rows([0, 1], collapse_from=1)
    rows.append({"incarnation": 999, "action": 7})
    measurement = _measurement()
    ac.add_churn_diversity(measurement, rows=rows)
    row = _rows(ac.evaluate(measurement))["diversity.churn_collapse"]
    assert row["status"] == "fail", row
    assert "incarnation 1 window" in row["detail"], row
    print("CHURN_OUTLIER_OK")


def test_churn_compares_equal_sized_windows():
    def rows_for(incarnation, counts):
        return [
            {"incarnation": incarnation, "action": action}
            for action, number in enumerate(counts)
            for _ in range(number)
        ]

    # The late tail repeats the extra 30 rows so equal slices match, while the
    # old 30-row final window still read as a collapse.
    early = rows_for(0, [70, 10, 10, 10])
    late = (
        rows_for(1, [24, 2, 2, 2])
        + rows_for(1, [46, 8, 8, 8])
        + rows_for(1, [24, 2, 2, 2])
    )
    measurement = _measurement()
    ac.add_churn_diversity(measurement, rows=early + late)
    row = _rows(ac.evaluate(measurement))["diversity.churn_collapse"]
    assert row["value"] == 0.0, row
    assert row["status"] == "pass", row
    print("CHURN_EQUAL_WINDOWS_OK")


def test_archetype_dominance_pass_fail_and_skip():
    balanced = _measurement()
    ac.add_archetype_ladder(
        balanced,
        _ladder_entries({"fighter": 3, "trader": 3, "explorer": 2, "social": 2}),
    )
    row = _rows(ac.evaluate(balanced))["archetype.dominance"]
    assert row["value"] == 0.3 and row["status"] == "pass"
    assert row["limit"] == ac.MAX_ARCHETYPE_SHARE
    assert row["blocking"] is True and row["provisional"] is True

    counts = {"fighter": 7, "trader": 1, "explorer": 1, "social": 1}
    dominated = _measurement()
    ac.add_archetype_ladder(dominated, _ladder_entries(counts))
    report = ac.evaluate(dominated)
    row = _rows(report)["archetype.dominance"]
    assert row["value"] == 0.7 and row["status"] == "fail"
    assert "fighter holds 7 of 10" in row["detail"]
    assert report["verdict"] == "FAIL"

    labelled = _ladder_entries(counts) + [{"archetype": "wizard"}] * 5
    only_named = _measurement()
    ac.add_archetype_ladder(only_named, labelled)
    assert _rows(ac.evaluate(only_named))["archetype.dominance"]["value"] == 0.7

    absent = ac.evaluate(_measurement())
    assert _rows(absent)["archetype.dominance"]["status"] == "skip"
    assert "coverage.archetype" not in _rows(absent)

    unlabelled = _measurement()
    ac.add_archetype_ladder(unlabelled, [{"name": "agent-0"}] * 12)
    assert _rows(ac.evaluate(unlabelled))["archetype.dominance"]["status"] == "skip"
    boundary_entries = _ladder_entries({"fighter": ac.MIN_LADDER_ENTRIES})
    at_boundary = _measurement()
    ac.add_archetype_ladder(at_boundary, boundary_entries)
    assert (
        _rows(ac.evaluate(at_boundary))["archetype.dominance"]["status"] == "fail"
    ), ac.MIN_LADDER_ENTRIES
    below_boundary = _measurement()
    ac.add_archetype_ladder(below_boundary, boundary_entries[:-1])
    assert len(boundary_entries[:-1]) == ac.MIN_LADDER_ENTRIES - 1
    assert _rows(ac.evaluate(below_boundary))["archetype.dominance"]["status"] == "skip"
    print("ARCHETYPE_DOMINANCE_OK")


def test_default_checkpoint_loader_maps_to_cpu():
    # #1422: a CUDA-saved checkpoint must load on a CPU-only host, so the
    # default loader maps every storage onto the CPU.
    try:
        import torch
    except ImportError:
        print("CHECKPOINT_MAP_LOCATION_SKIP")
        return
    seen = {}
    real_load = torch.load

    def _spy(path, *args, **kwargs):
        seen.update(kwargs)
        return {"path": path}

    torch.load = _spy
    try:
        assert ac._load_checkpoint("champ.pt") == {"path": "champ.pt"}
    finally:
        torch.load = real_load
    assert seen.get("map_location") == "cpu", seen
    print("CHECKPOINT_MAP_LOCATION_OK")


def test_ladder_file_loading():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "ladder.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"entries": [{"archetype": "fighter"}]}, fh)
        assert ac._read_ladder_entries(path) == [{"archetype": "fighter"}]
    print("LADDER_FILE_OK")


if __name__ == "__main__":
    test_collect_wraps_actions_and_pads_clock()
    test_collect_marks_incomplete_and_over_cap_seeds()
    test_reward_band_and_coverage()
    test_partial_reward_pair_cannot_change_reward_verdict()
    test_survival_completion_thresholds()
    test_diversity_collapse_and_deltas()
    test_provenance_matches_mismatch_and_linear_health()
    test_linear_policy_gate_passes_with_ml_client_run_log()
    test_finite_weights()
    test_finite_weights_covers_rnd_and_optimizer_sections()
    test_finite_weights_requires_core_torch_sections()
    test_non_dict_checkpoint_root_fails_closed()
    test_loss_finite_reads_runlog()
    test_loss_finite_skips_non_object_samples()
    test_timing_skew_and_cap()
    test_report_shape_and_score_command()
    test_default_loader_refuses_unloaded_and_honors_her()
    test_collect_fails_closed_on_unloaded_weights()
    test_isolated_pair_starts_from_the_same_world_state()
    test_collect_without_baseline_url_stays_non_isolated()
    test_non_isolated_report_marks_reward_and_survival_non_blocking()
    test_collect_timeout_bounds_hung_provider()
    test_collect_shares_goal_pair_and_repeats()
    test_churn_diversity_pass_fail_and_skip()
    test_churn_reads_transcript_in_score_path()
    test_churn_sort_numeric_incarnations()
    test_churn_uses_raw_entropy_for_partial_variety_loss()
    test_churn_skips_malformed_window()
    test_churn_score_skips_unreadable_transcript()
    test_churn_run_guard_rejects_unreadable_transcript()
    test_churn_data_does_not_cover_diversity_scenario()
    test_churn_run_guard_rejects_missing_transcript()
    test_churn_score_prefers_inline_rows_over_error()
    test_churn_stray_high_incarnation_cannot_hide_collapse()
    test_churn_compares_equal_sized_windows()
    test_archetype_dominance_pass_fail_and_skip()
    test_unhashable_archetype_label_skips()
    test_non_finite_reward_fails_closed()
    test_finite_rejects_oversized_int()
    test_finite_rejects_scalar_nonfinite_tensor()
    test_default_checkpoint_loader_maps_to_cpu()
    test_ladder_file_loading()
    print("ALL_AGENT_COMPARE_OK")

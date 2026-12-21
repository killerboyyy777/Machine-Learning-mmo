"""Agent comparison gate for v0.44.0 (PR #1104).

Runs a champion and a baseline over identical seeds with the deterministic
eval harness, then scores reward, survival, diversity and policy health
against explicit limits. The harness is the only live component: every check
reads records that already exist on disk or captures made during evaluation.
Pass --baseline-url for a second server with the same world seed; without it
the reward and survival checks are comparative only and never block.

Two provisional checks read data the harness does not capture on its own. The
churn check reads action rows labelled by PBT incarnation from a transcript
supplied with --churn-transcript, or from "rows" in the "churn" capture field.
The archetype check reads ladder entries with an explicit "archetype" field
from --ladder or the "ladder" capture field. The arena ladder in this build
has no archetype field, so there is no automatic source for that check and a
caller must supply the labels. Both checks skip when their data is absent, so
older captures still score.

Usage::

    python src/ml/agent_compare.py run --checkpoint ml_best.json \
        --baseline ml_weights.json --run-id 20261128-120000 --out report.json
    python src/ml/agent_compare.py score --measurements captures.json \
        --out report.json

A failing blocking check exits nonzero. The fast clock is for offline tests
with a mocked eval provider; it advances virtual time instead of sleeping.
"""

import argparse
import asyncio
import hashlib
import inspect
import json
import math
import os
import statistics
import sys
import time
import uuid

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ml import (  # noqa: E402
    balance,
    diversity,
    generalist,
    runlog,
    transcript,
    versioning,
)

REPORT_SCHEMA = "agent_compare_report/v1"

MIN_PAIRED_SEEDS = 10
MIN_STEPS = 500
MIN_DIVERSITY_STEPS = 100
DEFAULT_WALL_CLOCK_CAP_S = 600.0
MAX_CLOCK_SKEW_S = 30.0
MIN_COMPLETION = 0.8
MAX_COMPLETION_DROP = -0.05
REWARD_FLOOR = 0.10
REWARD_FLOOR_FRACTION = 0.10
COLLAPSE_TOP_SHARE = 0.8
MAX_TOP_SHARE_RISE = 0.05
MAX_ENTROPY_DROP = -0.05
CHURN_WINDOW_STEPS = 100
CHURN_MIN_INCARNATIONS = 2
CHURN_MIN_WINDOW_STEPS = 20
MAX_CHURN_ENTROPY_DROP = 0.05
MIN_LADDER_ENTRIES = 10
MAX_ARCHETYPE_SHARE = 0.6

SCENARIOS = (
    "reward",
    "survival",
    "diversity",
    "churn",
    "timing",
    "policy_health",
    "archetype",
)
# The arena ladder carries no archetype label in this build, so no ladder data
# is the normal case. A transcript is also opt-in. Coverage must not turn
# either absence into a failure.
OPTIONAL_SCENARIOS = frozenset(("archetype", "churn"))

# (id, scenario, metric, op, default limit, blocking, provisional)
CHECKS = (
    (
        "reward.non_regression",
        "reward",
        "reward.mean_diff",
        ">=",
        -REWARD_FLOOR,
        True,
        True,
    ),
    (
        "survival.completion",
        "survival",
        "survival.completion",
        ">=",
        MIN_COMPLETION,
        True,
        True,
    ),
    (
        "survival.completion_delta",
        "survival",
        "survival.completion_delta",
        ">=",
        MAX_COMPLETION_DROP,
        True,
        True,
    ),
    (
        "diversity.mode_collapse",
        "diversity",
        "diversity.mode_collapse",
        "is",
        False,
        True,
        True,
    ),
    (
        "diversity.top_action_share",
        "diversity",
        "diversity.top_action_share_delta",
        "<=",
        MAX_TOP_SHARE_RISE,
        True,
        True,
    ),
    (
        "diversity.entropy_norm",
        "diversity",
        "diversity.entropy_norm_delta",
        ">=",
        MAX_ENTROPY_DROP,
        True,
        True,
    ),
    (
        "diversity.churn_collapse",
        "churn",
        "diversity.churn_entropy_drop",
        "<=",
        MAX_CHURN_ENTROPY_DROP,
        True,
        True,
    ),
    (
        "timing.clock_skew",
        "timing",
        "timing.clock_skew",
        "<=",
        MAX_CLOCK_SKEW_S,
        True,
        False,
    ),
    (
        "timing.wall_clock_cap",
        "timing",
        "timing.over_cap",
        "<=",
        0,
        True,
        False,
    ),
    (
        "policy_health.provenance",
        "policy_health",
        "policy_health.provenance",
        "is",
        True,
        True,
        False,
    ),
    (
        "policy_health.finite_weights",
        "policy_health",
        "policy_health.finite_weights",
        "<=",
        0,
        True,
        False,
    ),
    (
        "policy_health.loss_finite",
        "policy_health",
        "policy_health.loss_finite",
        "<=",
        0,
        True,
        False,
    ),
    (
        "archetype.dominance",
        "archetype",
        "archetype.top_share",
        "<=",
        MAX_ARCHETYPE_SHARE,
        True,
        True,
    ),
)

_EVAL = None


def _paired_goal(seed):
    """Goal dict and vector derived only from the seed."""
    from torch_agents.gcrl import goal_for_seed, goal_vector

    goal = goal_for_seed(seed)
    return goal, goal_vector(goal)


class _EvalAct:
    """Act callback that carries the paired goal into the agent."""

    def __init__(self, agent, her):
        self.agent = agent
        self.her = her
        self.goal = list(getattr(agent, "goal", []))

    def __call__(self, feats, mask):
        return self.agent.act(feats, 0.0, mask)

    def set_goal(self, goal):
        if self.her and hasattr(self.agent, "set_goal"):
            self.agent.set_goal(goal)
            self.goal = list(self.agent.goal)
        return self.goal


def _non_finite_keys(value, prefix):
    """Yield dotted paths to non-finite leaves in a checkpoint section."""
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            yield from _non_finite_keys(item, child)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _non_finite_keys(item, f"{prefix}[{index}]")
    elif not _finite(value):
        yield prefix


def _tag(path, role):
    """Stable run-scoped role tag so paired accounts never collide."""
    material = f"{role}:{os.path.abspath(str(path))}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:6]
    return role + digest


def _eval_module():
    global _EVAL
    if _EVAL is None:
        try:
            from torch_agents import eval as ev
        except ImportError:
            path = os.path.join(_SRC, "torch_agents")
            if path not in sys.path:
                sys.path.insert(0, path)
            import eval as ev

        _EVAL = ev
    return _EVAL


def _load_eval_agent(her=False):
    """Return a checkpoint loader that refuses to score unloaded weights.

    A refused checkpoint leaves a freshly initialized policy behind. Scoring
    that policy as a champion would certify an agent that was never trained,
    so a failed load stops the gate instead of producing a passing report.
    """

    def load(policy, checkpoint):
        if policy == "linear":
            from ml.ml_client import LinearQAgent
            from ml.ml_env import N_ACTIONS, OBS_SIZE

            agent = LinearQAgent(OBS_SIZE, N_ACTIONS)
            loaded = agent.load(checkpoint)
        else:
            from torch_agents.dqn_agent import TorchDQNAgent

            agent = TorchDQNAgent(her=her)
            loaded = agent.load_weights(checkpoint)
        if not loaded:
            raise ValueError(
                f"checkpoint {checkpoint} did not load for policy={policy} "
                f"her={her}; refusing to evaluate random weights"
            )
        return _EvalAct(agent, her and policy == "torch")

    return load


class WallClock:
    """Monotonic clock, or a stepped clock when `fast` is set."""

    def __init__(self, fast=False):
        self.fast = bool(fast)
        self._now = 0.0

    def now(self):
        return self._now if self.fast else time.monotonic()

    def tick(self, seconds):
        if self.fast:
            self._now += float(seconds)

    def sleep(self, seconds):
        seconds = max(0.0, float(seconds))
        if self.fast:
            self._now += seconds
        elif seconds:
            time.sleep(seconds)


class _Recorder:
    """Forward an act_fn while recording action ids and call count."""

    def __init__(self, act_fn):
        self.act_fn = act_fn
        self.actions = []
        self.calls = 0

    def __call__(self, feats, mask):
        action = self.act_fn(feats, mask)
        try:
            action_id = int(action)
        except (TypeError, ValueError):
            action_id = -1
        self.actions.append(action_id)
        self.calls += 1
        return action


def _finite(value):
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(float(value))
        except (OverflowError, TypeError, ValueError):
            return False
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except (RuntimeError, TypeError, ValueError):
            return False
        if not isinstance(value, (list, tuple)):
            # A 0-dim tensor becomes a plain scalar, which must still go
            # through the numeric check (#1984).
            return _finite(value)
    if isinstance(value, (list, tuple)):
        return all(_finite(item) for item in value)
    return True


async def _one_seed(
    provider,
    load,
    policy,
    checkpoint,
    url,
    seed,
    steps,
    reward_mode,
    tag,
    run_id,
    clock,
    reward_formula=None,
    goal=None,
):
    recorder = None
    started = clock.now()
    try:
        recorder = _Recorder(load(policy, checkpoint))
        if goal is not None:
            setter = getattr(recorder.act_fn, "set_goal", None)
            if setter is not None:
                setter(goal)
        result = await provider(
            recorder,
            url,
            seed,
            steps,
            reward_mode,
            tag=tag,
            reward_formula=reward_formula,
            run_id=run_id,
        )
        elapsed = round(clock.now() - started, 3)
        return {
            "reward": float(result["reward"]),
            "score": float(result["score"]),
            "calls": recorder.calls,
            "actions": recorder.actions,
            "elapsed_raw": elapsed,
            "elapsed": elapsed,
        }
    finally:
        cleanup = getattr(getattr(recorder, "act_fn", None), "close", None)
        if cleanup is not None:
            try:
                outcome = cleanup()
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception:  # noqa: BLE001 - cleanup cannot mask the result
                pass


async def _timed_one_seed(*args, timeout=None, **kwargs):
    """Bound one evaluation, returning a timed-out record on cancellation."""
    try:
        return await asyncio.wait_for(_one_seed(*args, **kwargs), timeout=timeout)
    except asyncio.TimeoutError:
        return {
            "reward": 0.0,
            "score": 0.0,
            "calls": 0,
            "actions": [],
            "elapsed_raw": float(timeout),
            "elapsed": float(timeout),
            "timeout": True,
        }


async def collect(
    checkpoint,
    baseline,
    policy,
    seeds,
    steps,
    reward_mode,
    url="ws://localhost:8765",
    baseline_url=None,
    reward_formula=None,
    wall_clock_cap_s=DEFAULT_WALL_CLOCK_CAP_S,
    evaluation_id=None,
    clock=None,
    provider=None,
    load=None,
    her=False,
):
    """Evaluate both policies on the same seeds and capture per-step actions."""
    if provider is None:
        provider = _eval_module().eval_seed
    clock = clock or WallClock()
    load = load or _load_eval_agent(her)
    evaluation_id = evaluation_id or uuid.uuid4().hex[:12]
    champ_tag = _tag(checkpoint, "champ")
    base_tag = _tag(baseline, "base")
    baseline_url = baseline_url or url
    isolated = baseline_url != url
    entries = []
    for seed in seeds:
        goal, vector = _paired_goal(seed) if her else (None, [])
        champ = await _timed_one_seed(
            provider,
            load,
            policy,
            checkpoint,
            url,
            seed,
            steps,
            reward_mode,
            champ_tag,
            evaluation_id,
            clock,
            reward_formula=reward_formula,
            goal=goal,
            timeout=wall_clock_cap_s,
        )
        base = await _timed_one_seed(
            provider,
            load,
            policy,
            baseline,
            baseline_url,
            seed,
            steps,
            reward_mode,
            base_tag,
            evaluation_id,
            clock,
            reward_formula=reward_formula,
            goal=goal,
            timeout=wall_clock_cap_s,
        )
        skew = abs(champ["elapsed_raw"] - base["elapsed_raw"])
        clock.sleep(skew)
        padded = max(champ["elapsed_raw"], base["elapsed_raw"])
        champ["elapsed"] = padded
        base["elapsed"] = padded
        timed_out = bool(champ.get("timeout") or base.get("timeout"))
        over_cap = (
            timed_out
            or champ["elapsed_raw"] > wall_clock_cap_s
            or base["elapsed_raw"] > wall_clock_cap_s
        )
        entries.append(
            {
                "seed": seed,
                "champion": champ,
                "baseline": base,
                "goal": vector,
                "skew": round(skew, 3),
                "over_cap": over_cap,
                "timeout": timed_out,
                "incomplete": (
                    over_cap or champ["calls"] != steps or base["calls"] != steps
                ),
            }
        )
    return {
        "meta": {
            "evaluation_id": evaluation_id,
            "seeds": list(seeds),
            "steps": steps,
            "reward_mode": reward_mode,
            "reward_formula": reward_formula,
            "wall_clock_cap_s": wall_clock_cap_s,
            "policy": policy,
            "her": her,
            "checkpoint": checkpoint,
            "baseline": baseline,
            "url": url,
            "baseline_url": baseline_url,
            "isolated": isolated,
        },
        "seeds": entries,
    }


def _load_checkpoint(path, loader=None):
    if loader is not None:
        return loader(path)
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def _load_linear_checkpoint(path, loader=None):
    if loader is not None:
        return loader(path)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _provenance(ckpt, load_error, version_fn, root):
    saved = ckpt.get("version")
    try:
        current = (version_fn or versioning.checkpoint_version)(
            int(ckpt.get("obs_size") or 0),
            int(ckpt.get("n_actions") or 0),
            root=root,
        )
        ok = (
            isinstance(saved, dict)
            and saved.get("config_hash") == current.get("config_hash")
            # A checkpoint saved before world_hash existed carries no field
            # and is assumed compatible (versioning.version_notes, #2121).
            and (
                not saved.get("world_hash")
                or saved.get("world_hash") == current.get("world_hash")
            )
        )
        if load_error:
            detail = f"checkpoint load failed: {load_error}"
        elif not isinstance(saved, dict):
            detail = "checkpoint has no version dict"
        elif not ok:
            detail = "config_hash or world_hash differs from current build"
        else:
            detail = "version hashes match current build"
    except Exception as exc:  # noqa: BLE001 - provenance must not crash the gate
        ok = False
        detail = f"provenance lookup failed: {exc}"
    return {"ok": bool(ok), "detail": detail}


_REQUIRED_WEIGHT_SECTIONS = ("weights", "bias", "q_state_dict", "target_state_dict")


def _weight_health(ckpt, load_error, sections):
    bad, fields = 0, []
    for section in sections:
        state = ckpt.get(section)
        if state is None:
            if section in _REQUIRED_WEIGHT_SECTIONS:
                bad += 1
                fields.append(f"{section}: missing")
            continue
        if not isinstance(state, (dict, list, tuple)):
            bad += 1
            fields.append(section)
            continue
        for path in _non_finite_keys(state, section):
            bad += 1
            fields.append(path)
    for field in ("rnd_mean", "rnd_var"):
        if field in ckpt and not _finite(ckpt[field]):
            bad += 1
            fields.append(field)
    if load_error:
        bad += 1
        fields.append("checkpoint")
    detail = (
        f"{bad} non-finite value(s): {', '.join(fields)}"
        if bad
        else "all recorded weights finite"
    )
    return {"bad": bad, "detail": detail}


def add_policy_health(
    measurement,
    checkpoint,
    run_id=None,
    run_root=None,
    checkpoint_loader=None,
    version_fn=None,
    root=None,
):
    """Read champion checkpoint provenance, weights and run losses."""
    meta = measurement.get("meta") or {}
    policy = meta.get("policy")
    health = {}
    if policy in ("torch", "linear"):
        loader = _load_checkpoint if policy == "torch" else _load_linear_checkpoint
        try:
            ckpt = loader(checkpoint, checkpoint_loader)
        except Exception as exc:  # noqa: BLE001 - a bad checkpoint must fail the gate
            ckpt = {}
            load_error = str(exc)
        else:
            load_error = ""
        if not isinstance(ckpt, dict):
            root_type = type(ckpt).__name__
            ckpt = {}
            load_error = load_error or f"checkpoint root is {root_type}, not a dict"
        health["provenance"] = _provenance(ckpt, load_error, version_fn, root)
        if policy == "torch":
            sections = (
                "q_state_dict",
                "target_state_dict",
                "rnd_pred_state_dict",
                "rnd_target_state_dict",
                "optimizer_state_dict",
                "rnd_opt_state_dict",
            )
        else:
            sections = ("weights", "bias")
        health["finite_weights"] = _weight_health(ckpt, load_error, sections)
    else:
        health["provenance"] = {
            "detail": f"{policy} policy has no checkpoint provenance"
        }
        health["finite_weights"] = {"detail": f"{policy} policy has no weights"}

    if run_id:
        samples = runlog.read_samples(run_root or runlog.default_root(), run_id)
        bad, count = 0, 0
        for sample in samples:
            if not isinstance(sample, dict):
                continue
            for field in ("td_loss", "rnd_loss"):
                if field not in sample or sample[field] is None:
                    continue
                count += 1
                if not _finite(sample[field]):
                    bad += 1
        if not count:
            if policy == "linear":
                health["loss_finite"] = {
                    "detail": "linear trainer emits no loss samples; check skipped"
                }
            else:
                bad = 1
                detail = f"no td_loss or rnd_loss sample in champion run {run_id}"
                health["loss_finite"] = {"bad": bad, "detail": detail}
        else:
            detail = (
                f"{bad} non-finite sample(s) in {count} loss reading(s)"
                if bad
                else f"{count} loss reading(s) finite"
            )
            health["loss_finite"] = {"bad": bad, "detail": detail}
    else:
        health["loss_finite"] = {"detail": "no champion run id supplied"}

    measurement["health"] = health
    return measurement


def add_churn_diversity(measurement, rows=None, transcript_path=None, window=None):
    """Attach incarnation-labelled action rows for the churn check.

    A transcript path is read with transcript.read_transcript, so a real gate
    run can reuse the PBT action log without a new capture protocol.
    """
    block = measurement.get("churn") or {}
    if transcript_path is not None:
        if not os.path.isfile(transcript_path):
            raise FileNotFoundError(
                f"churn transcript is not a file: {transcript_path}"
            )
        rows = transcript.read_transcript(transcript_path)
    elif rows is None:
        rows = block.get("rows")
    if rows is None:
        return measurement
    if window is not None:
        width = window
    elif "window" in block:
        width = block["window"]
    else:
        width = CHURN_WINDOW_STEPS
    measurement["churn"] = {"rows": list(rows), "window": width}
    if transcript_path is not None:
        measurement["churn"]["source"] = transcript_path
    return measurement


def _positive_window(value):
    """Return a positive integer window, or None for an unusable value."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        try:
            number = int(value)
        except ValueError:
            return None
        return number if number > 0 else None
    return None


def _sorted_incarnations(values):
    """Order numeric incarnations by value, then mixed labels by type and text.

    Supervisor incarnations are integers and reach two digits, so text order
    puts generation 10 before 2 and picks the wrong final generation.
    """

    def number(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return None
        return None

    parsed = [
        (number(value), type(value).__name__, str(value), value) for value in values
    ]
    if all(item[0] is not None for item in parsed):
        return [item[3] for item in sorted(parsed, key=lambda item: item[:3])]
    return [item[3] for item in sorted(parsed, key=lambda item: item[1:3])]


def _churn_measurement(rows, window):
    """Compare equal-sized first and last windows of eligible incarnations."""
    width = _positive_window(window)
    if width is None:
        return {
            "value": None,
            "detail": "churn window is not a positive integer; check skipped",
        }
    labelled = [
        row
        for row in rows
        if isinstance(row, dict)
        and isinstance(row.get("incarnation"), (int, str))
        and isinstance(row.get("action"), (int, str))
    ]
    counts = {}
    for row in labelled:
        incarnation = row["incarnation"]
        counts[incarnation] = counts.get(incarnation, 0) + 1
    eligible = [
        incarnation
        for incarnation, number in counts.items()
        if number >= CHURN_MIN_WINDOW_STEPS
    ]
    if len(eligible) < CHURN_MIN_INCARNATIONS:
        return {
            "value": None,
            "detail": "fewer than two eligible incarnation generations; skipped",
        }
    ordered = _sorted_incarnations(eligible)
    early, late = ordered[0], ordered[-1]
    size = min(width, counts[early], counts[late])
    if size < CHURN_MIN_WINDOW_STEPS:
        return {
            "value": None,
            "detail": "equal-sized churn window is too short; check skipped",
        }
    early_rows = [row for row in labelled if row["incarnation"] == early][:size]
    late_rows = [row for row in labelled if row["incarnation"] == late][-size:]
    early_windows = diversity.diversity_timeline(
        early_rows, window=size, incarnation=early
    )
    late_windows = diversity.diversity_timeline(
        late_rows, window=size, incarnation=late
    )
    first, last = early_windows[0], late_windows[-1]
    return {
        "value": round(first["entropy"] - last["entropy"], 6),
        "detail": (
            f"incarnation {early} window entropy={first['entropy']} ({size} step(s)) "
            f"vs incarnation {late} window entropy={last['entropy']} ({size} step(s))"
        ),
    }


def add_archetype_ladder(measurement, entries):
    """Attach ladder entries carrying an explicit trainer-side archetype."""
    measurement["ladder"] = {"entries": list(entries)}
    return measurement


def _top_archetype_share(entries):
    """Share of labelled ladder entries held by the most common archetype."""
    allowed = set(generalist.ARCHETYPES)
    labels = [
        entry["archetype"]
        for entry in entries
        if isinstance(entry, dict)
        and isinstance(entry.get("archetype"), str)
        and entry["archetype"] in allowed
    ]
    if len(labels) < MIN_LADDER_ENTRIES:
        return None
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    top, number = max(counts.items(), key=lambda pair: (pair[1], pair[0]))
    return {
        "value": round(number / len(labels), 6),
        "detail": f"{top} holds {number} of {len(labels)} labelled ladder entries",
    }


def _derive(measurement):
    meta = measurement.get("meta") or {}
    steps = meta.get("steps") or 0
    entries = [
        entry for entry in (measurement.get("seeds") or []) if isinstance(entry, dict)
    ]
    pairs = [
        (entry, entry.get("champion") or {}, entry.get("baseline") or {})
        for entry in entries
    ]
    pairs = [
        p
        for p in pairs
        if p[1].get("reward") is not None and p[2].get("reward") is not None
    ]
    complete_pairs = [
        p
        for p in pairs
        if not p[0].get("incomplete")
        and not p[0].get("over_cap")
        and p[1].get("calls") == steps
        and p[2].get("calls") == steps
    ]

    values, limits, notes = {}, {}, {}

    if len(complete_pairs) >= MIN_PAIRED_SEEDS and steps >= MIN_STEPS:
        rewards = [
            (float(p[1]["reward"]), float(p[2]["reward"])) for p in complete_pairs
        ]
        finite_base = [base for _, base in rewards if _finite(base)]
        base_mean = statistics.fmean(finite_base) if finite_base else 0.0
        mean_diff = statistics.fmean(champ - base for champ, base in rewards)
        floor = -max(REWARD_FLOOR, REWARD_FLOOR_FRACTION * abs(base_mean))
        values["reward.mean_diff"] = round(mean_diff, 6)
        limits["reward.mean_diff"] = round(floor, 6)

    if pairs:
        champ_done = sum(1 for _, c, _ in pairs if c.get("calls") == steps)
        base_done = sum(1 for _, _, b in pairs if b.get("calls") == steps)
        rate = champ_done / len(pairs)
        values["survival.completion"] = round(rate, 6)
        values["survival.completion_delta"] = round(rate - base_done / len(pairs), 6)

    champ_rows = [
        {"action": action}
        for entry in entries
        for action in (entry.get("champion") or {}).get("actions") or []
    ]
    base_rows = [
        {"action": action}
        for entry in entries
        for action in (entry.get("baseline") or {}).get("actions") or []
    ]
    if len(champ_rows) >= MIN_DIVERSITY_STEPS and len(base_rows) >= MIN_DIVERSITY_STEPS:
        champ_sum = diversity.summarize(
            champ_rows, collapse_top_share=COLLAPSE_TOP_SHARE
        )
        base_sum = diversity.summarize(base_rows, collapse_top_share=COLLAPSE_TOP_SHARE)
        values["diversity.mode_collapse"] = champ_sum["mode_collapse"]
        values["diversity.top_action_share_delta"] = round(
            champ_sum["top_action_share"] - base_sum["top_action_share"], 6
        )
        values["diversity.entropy_norm_delta"] = round(
            champ_sum["entropy_norm"] - base_sum["entropy_norm"], 6
        )

    if entries:
        values["timing.clock_skew"] = max(
            float(entry.get("skew") or 0.0) for entry in entries
        )
        values["timing.over_cap"] = sum(1 for entry in entries if entry.get("over_cap"))

    health = measurement.get("health") or {}
    for field in ("provenance", "finite_weights", "loss_finite"):
        block = health.get(field) or {}
        key = f"policy_health.{field}"
        if "ok" in block:
            values[key] = block["ok"]
        elif "bad" in block:
            values[key] = block["bad"]
        if block.get("detail"):
            notes[key] = block["detail"]

    churn = measurement.get("churn") or {}
    if churn.get("rows"):
        width = churn["window"] if "window" in churn else CHURN_WINDOW_STEPS
        outcome = _churn_measurement(churn["rows"], width)
        notes["diversity.churn_entropy_drop"] = outcome["detail"]
        if outcome["value"] is not None:
            values["diversity.churn_entropy_drop"] = outcome["value"]
    elif churn.get("error"):
        notes["diversity.churn_entropy_drop"] = churn["error"]

    ladder = measurement.get("ladder") or {}
    share = _top_archetype_share(ladder.get("entries") or [])
    if share is not None:
        values["archetype.top_share"] = share["value"]
        notes["archetype.top_share"] = share["detail"]

    return {"values": values, "limits": limits, "notes": notes}


def _row(check, derived):
    check_id, scenario, metric, op, default_limit, blocking, provisional = check
    value = derived["values"].get(metric)
    limit = derived["limits"].get(metric, default_limit)
    row = {
        "id": check_id,
        "scenario": scenario,
        "metric": metric,
        "op": op,
        "value": value,
        "limit": limit,
        "blocking": blocking,
        "provisional": provisional,
        "status": "skip",
        "detail": derived["notes"].get(metric) or f"no measurement for {metric}",
    }
    if value is not None and (not _finite(value) or not _finite(limit)):
        row["status"] = "fail"
        row["detail"] = f"non-finite measurement for {metric}"
    elif value is not None:
        try:
            ok = balance._passes(value, op, limit)
        except (TypeError, ValueError) as exc:
            row["status"] = "fail"
            row["detail"] = f"cannot evaluate {metric}: {exc}"
        else:
            row["status"] = "pass" if ok else "fail"
            detail = (
                f"{metric}={value!r} "
                f"{'satisfies' if ok else 'violates'} {op} {limit!r}"
            )
            note = derived["notes"].get(metric)
            row["detail"] = f"{detail}; {note}" if note else detail
    return row


def evaluate(measurement):
    """Score captures and health records without touching the network."""
    derived = _derive(measurement)
    rows = [_row(check, derived) for check in CHECKS]
    evaluated = {row["scenario"] for row in rows if row["status"] in ("pass", "fail")}
    for scenario in SCENARIOS:
        if scenario in evaluated or scenario in OPTIONAL_SCENARIOS:
            continue
        rows.append(
            {
                "id": f"coverage.{scenario}",
                "scenario": scenario,
                "metric": scenario,
                "op": "coverage",
                "value": None,
                "limit": "evaluable measurement",
                "blocking": True,
                "provisional": False,
                "status": "fail",
                "detail": (
                    f"scenario {scenario} produced no evaluable measurement; "
                    "the gate cannot pass on absence of evidence"
                ),
            }
        )
    meta = measurement.get("meta") or {}
    isolated = bool(meta.get("isolated", False))
    if not isolated:
        note = (
            "non-isolated: both sides share the server world; "
            "comparison only, not a blocking regression gate"
        )
        for row in rows:
            if row["scenario"] in ("reward", "survival") and row["blocking"]:
                row["blocking"] = False
                row["detail"] = f"{row['detail']}; {note}"
    summary = balance._summarize(rows)
    entries = measurement.get("seeds") or []
    return {
        "schema": REPORT_SCHEMA,
        "evaluation_id": meta.get("evaluation_id"),
        "seeds": meta.get("seeds") or [],
        "steps": meta.get("steps"),
        "wall_clock_cap_s": meta.get("wall_clock_cap_s"),
        "policy": meta.get("policy"),
        "her": meta.get("her", False),
        "checkpoint": meta.get("checkpoint"),
        "baseline": meta.get("baseline"),
        "isolated": isolated,
        "isolation_detail": (
            "separate baseline server URL; reward and survival checks are blocking"
            if isolated
            else "shared server URL; reward and survival checks are non-blocking"
        ),
        "goals": [
            (entry.get("goal") if isinstance(entry, dict) else None)
            for entry in entries
        ],
        "rewards": {
            "champion": [
                (entry.get("champion") or {}).get("reward") for entry in entries
            ],
            "baseline": [
                (entry.get("baseline") or {}).get("reward") for entry in entries
            ],
        },
        "elapsed": {
            "champion": [
                (entry.get("champion") or {}).get("elapsed") for entry in entries
            ],
            "baseline": [
                (entry.get("baseline") or {}).get("elapsed") for entry in entries
            ],
        },
        "checks": rows,
        "summary": summary,
        "verdict": "FAIL" if summary["blocking_fail"] else "PASS",
    }


def _write_json(path, obj):
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    tmp = os.path.abspath(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def _read_ladder_entries(path):
    """Read explicit archetype-labelled ladder entries from a JSON file."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("entries") or []
    if not isinstance(data, list):
        return []
    return [entry for entry in data if isinstance(entry, dict)]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Agent comparison gate.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="evaluate both policies and score the gate")
    run_p.add_argument("--checkpoint", required=True, help="champion weights")
    run_p.add_argument("--baseline", required=True, help="baseline weights")
    run_p.add_argument("--policy", default="torch", choices=("torch", "linear"))
    run_p.add_argument(
        "--her", action="store_true", help="checkpoint uses goal-conditioned input"
    )
    run_p.add_argument("--url", default="ws://localhost:8765")
    run_p.add_argument(
        "--baseline-url",
        default=None,
        help="separate server for the baseline; enables blocking comparisons",
    )
    run_p.add_argument("--seeds", type=int, default=10)
    run_p.add_argument("--steps", type=int, default=500)
    run_p.add_argument("--reward-mode", default="score")
    run_p.add_argument("--reward-formula", default=None)
    run_p.add_argument("--wall-clock-cap", type=float, default=DEFAULT_WALL_CLOCK_CAP_S)
    run_p.add_argument("--run-id", default=None, help="champion run id for loss checks")
    run_p.add_argument("--run-root", default=None)
    run_p.add_argument(
        "--churn-transcript",
        default=None,
        help="PBT transcript with incarnation-labelled action rows",
    )
    run_p.add_argument(
        "--ladder",
        default=None,
        help="JSON file with ladder entries carrying an explicit archetype",
    )
    run_p.add_argument(
        "--fast-clock", action="store_true", help="virtual clock for tests"
    )
    run_p.add_argument("--out", default="agent_compare/report.json")
    score_p = sub.add_parser("score", help="re-score stored captures")
    score_p.add_argument("--measurements", required=True)
    score_p.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    if args.command == "score":
        with open(args.measurements, encoding="utf-8") as handle:
            measurement = json.load(handle)
        churn = measurement.get("churn") or {}
        if churn.get("transcript"):
            try:
                add_churn_diversity(
                    measurement,
                    transcript_path=churn["transcript"],
                    window=churn.get("window"),
                )
            except (OSError, ValueError) as exc:
                detail = f"cannot read churn transcript: {exc}"
                measurement.setdefault("churn", {})["error"] = detail
        report = evaluate(measurement)
        if args.out:
            _write_json(args.out, report)
    else:
        if args.seeds < 1:
            parser.error("--seeds must be >= 1")
        measurement = asyncio.run(
            collect(
                args.checkpoint,
                args.baseline,
                args.policy,
                list(range(args.seeds)),
                args.steps,
                args.reward_mode,
                url=args.url,
                baseline_url=args.baseline_url,
                reward_formula=args.reward_formula,
                wall_clock_cap_s=args.wall_clock_cap,
                clock=WallClock(fast=args.fast_clock),
                her=args.her,
            )
        )
        add_policy_health(
            measurement, args.checkpoint, run_id=args.run_id, run_root=args.run_root
        )
        if args.churn_transcript:
            try:
                add_churn_diversity(measurement, transcript_path=args.churn_transcript)
            except (OSError, ValueError) as exc:
                parser.error(f"cannot read churn transcript: {exc}")
        if args.ladder:
            try:
                entries = _read_ladder_entries(args.ladder)
            except (OSError, ValueError) as exc:
                parser.error(f"cannot read ladder file: {exc}")
            add_archetype_ladder(measurement, entries)
        report = evaluate(measurement)
        _write_json(args.out, report)
    print(
        f"agent_compare {report['verdict']}: "
        f"{report['summary']['blocking_fail']} blocking failure(s), "
        f"{report['summary']['skip']} skip(s)"
    )
    return 1 if report["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ConnectionError) as exc:
        print(f"Could not reach the server: {exc}")
        print("Start the engine first: python src/server.py")
        sys.exit(2)

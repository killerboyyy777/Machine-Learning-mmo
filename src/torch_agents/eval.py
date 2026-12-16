"""Deterministic evaluation harness (#54): fixed seeds, no exploration,
mean/std reports over N seeds. Answers "is agent A better than B?" by
running both checkpoints on identical seeds.

Live (needs the server), from the repo root::

    python src/server.py                                  # terminal 1
    python src/torch_agents/eval.py --checkpoint ml_torch_best.pt --seeds 10
    python src/torch_agents/eval.py --checkpoint A.pt --baseline B.pt --seeds 10
    python src/torch_agents/eval.py --checkpoint goal.pt --her --seeds 10

Seeds control agent-side RNG only (action sampling is off at epsilon=0,
but torch/linear tie-breaks and env timing still vary); the world itself
is the shared persistent server, so treat scores as comparative, not
absolute. Each invocation gets a unique evaluation id; its checkpoint/seed
characters are fresh and stable within that invocation. The live CLI
therefore reports comparative-only results (no SIGNIFICANT verdict); the
paired t-test in compare() is reserved for isolated per-seed server resets
(see compare() docstring, #378).
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import statistics
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from ml.ml_env import TextMMOEnv, flatten_obs

try:
    import checkpoint
except ImportError:  # imported as torch_agents.eval
    from . import checkpoint


def _paired_goal(seed):
    """Goal dict and vector derived only from the seed."""
    try:
        from torch_agents.gcrl import goal_for_seed, goal_vector
    except ImportError:
        from gcrl import goal_for_seed, goal_vector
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


def _load_agent(policy, checkpoint, her=False):
    """Build an agent from a checkpoint, or raise if the weights refuse.

    A refused load leaves a freshly initialized policy behind. Reporting its
    scores as the checkpoint's would describe an agent that was never trained,
    so the caller stops instead of evaluating random weights.
    """
    if policy == "linear":
        if her:
            raise ValueError("--her needs --policy torch")
        from ml.ml_client import LinearQAgent
        from ml.ml_env import N_ACTIONS, OBS_SIZE

        agent = LinearQAgent(OBS_SIZE, N_ACTIONS)
        loaded = agent.load(checkpoint)
        if not loaded:
            raise ValueError(f"checkpoint {checkpoint} did not load")
        return _EvalAct(agent, False)
    from torch_agents.dqn_agent import TorchDQNAgent

    agent = TorchDQNAgent(her=her)
    loaded = agent.load_weights(checkpoint)
    if not loaded:
        raise ValueError(f"checkpoint {checkpoint} did not load with her={her}")
    return _EvalAct(agent, her)


def _eval_character_name(tag, run_id, seed):
    """A bounded, run-scoped account name for one checkpoint/seed pair.

    Server characters persist in scores.json. A new evaluation id prevents a
    later invocation from inheriting the previous run's score and progression.
    """
    material = f"{tag}:{run_id}:{seed}"
    return "Eval" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]


async def eval_seed(
    act_fn,
    url,
    seed,
    steps,
    reward_mode,
    tag="",
    reward_formula=None,
    run_id=None,
    goal=None,
):
    """Run one fresh, run-scoped character and report score plus paid reward.

    #469: the old code bound the step reward to `_reward` and returned
    `obs["score_raw"]`, so --reward-mode (and a custom formula) changed the
    signal the agent learned from but never the number the harness reported.
    Both are returned now and kept separate: the score stays comparable to
    old records, while `reward` is the value the selected reward mode actually
    produced. Callers that want a plain number still use result["score"].
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if goal is not None:
        setter = getattr(act_fn, "set_goal", None)
        if setter is not None:
            setter(goal)
    run_id = run_id or uuid.uuid4().hex[:12]
    env = TextMMOEnv(
        _eval_character_name(tag, run_id, seed),
        url=url,
        max_steps=steps,
        reward_mode=reward_mode,
        reward_formula=reward_formula,
    )
    try:
        obs = await env.reset()
        feats = flatten_obs(obs)
        done = False
        episode_reward = 0.0
        while not done:
            action = act_fn(feats, env.valid_action_mask())
            obs, reward, done, _info = await env.step(action)
            episode_reward += float(reward)
            feats = flatten_obs(obs)
        score = float(obs["score_raw"])
        return {"score": score, "reward": episode_reward}
    finally:
        await env.close()


def _run_tag(checkpoint):
    """Short alphanumeric run tag so rival evaluations don't share
    character names (persisted score entries would contaminate the
    paired comparison, #233)."""
    stem = os.path.splitext(os.path.basename(str(checkpoint)))[0]
    safe_stem = "".join(c for c in stem if c.isalnum())[:6] or "run"
    path_id = hashlib.sha256(
        os.path.abspath(str(checkpoint)).encode("utf-8")
    ).hexdigest()[:6]
    return safe_stem + path_id


async def evaluate(
    checkpoint,
    policy,
    url,
    seeds,
    steps,
    reward_mode,
    tag="",
    reward_formula=None,
    run_id=None,
    her=False,
):
    """Evaluate a checkpoint on fixed seeds.

    Returns parallel `scores`, `rewards` and `goals` lists plus the
    evaluation id. The id is shared by all seeds in this invocation;
    character names also include the checkpoint tag so challenger and
    baseline accounts stay apart. report() and compare() keep consuming
    `scores`.
    """
    run_id = run_id or uuid.uuid4().hex[:12]
    act_fn = _load_agent(policy, checkpoint, her)
    scores = []
    rewards = []
    goals = []
    for s in seeds:
        goal, vector = _paired_goal(s) if her else (None, [])
        goals.append(vector)
        result = await eval_seed(
            act_fn,
            url,
            s,
            steps,
            reward_mode,
            tag,
            reward_formula,
            run_id,
            goal=goal,
        )
        scores.append(result["score"])
        rewards.append(result["reward"])
        print(
            f"  seed {s}: score={result['score']:.2f} " f"reward={result['reward']:.2f}"
        )
    return {
        "scores": scores,
        "rewards": rewards,
        "goals": goals,
        "evaluation_id": run_id,
    }


def report(name, scores):
    mean = statistics.fmean(scores)
    std = statistics.stdev(scores) if len(scores) > 1 else 0.0
    print(
        f"{name}: n={len(scores)} mean={mean:.2f} std={std:.2f} "
        f"min={min(scores):.2f} max={max(scores):.2f}"
    )
    return mean, std


def _fmt_num(value, spec):
    """Format a statistic that is null when undefined (JSON-safe, #1425)."""
    return "n/a" if value is None else format(value, spec)


# Paired comparison statistics (#69). Same seeds => paired differences, so
# a one-sample t-test on challenger-minus-baseline is the right tool.
# Implemented exactly (regularized incomplete beta + bisection for the
# critical value) so no scipy dependency is needed.


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delt = d * c
        h *= delt
        if abs(delt - 1.0) < 1e-12:
            break
    return h


def _beta_reg(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) + lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _t_sf(t, df):
    """Two-sided Student-t survival: P(|T| >= |t|) with df degrees."""
    if df <= 0:
        return 1.0
    x = df / (df + t * t)
    return _beta_reg(df / 2.0, 0.5, x)


def _t_crit(alpha_two_sided, df):
    """Two-sided critical value via bisection (monotone in t)."""
    lo, hi = 0.0, 1.0
    while _t_sf(hi, df) > alpha_two_sided:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if _t_sf(mid, df) > alpha_two_sided:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def compare(champ_scores, base_scores, alpha=0.05, min_n=5, isolated=True):
    """Paired challenger-vs-baseline comparison on identical seeds.

    The paired t-test (t, p_value, 95% CI) assumes independent paired
    differences, which requires an ISOLATED world per seed: a fresh
    server reset so rival characters, market listings, and spawn state
    cannot leak across seeds. Seeds do NOT isolate the shared
    persistent live server, so the t-test is invalid there (#378):
    pass isolated=False for live eval to get a comparative-only report
    (mean_diff plus a COMPARATIVE verdict, no significance claim).

    Returns a JSON-serializable dict with mean_diff, paired t statistic,
    two-sided p-value, Cohen's d (paired), 95% CI on the mean diff, and a
    SIGNIFICANT/INCONCLUSIVE verdict. A zero paired spread makes t and d
    undefined, and those are stored as null so the record stays strict
    JSON (#1425); a nonzero identical shift is labelled `consistent`
    instead of significant (#1610). Fewer than min_n seeds (or a
    length mismatch) yields INCONCLUSIVE without statistics. The
    comparative-only path (isolated=False) keeps the same schema with
    t/p_value/ci95 set to null, so consumers never KeyError on a
    missing significance claim."""
    n = len(champ_scores)
    out = {"n": n, "verdict": "INCONCLUSIVE", "reason": None}
    if n != len(base_scores):
        out["reason"] = "seed count mismatch"
        return out
    if n < min_n:
        out["reason"] = f"n too small (need >={min_n})"
        return out
    diffs = [c - b for c, b in zip(champ_scores, base_scores, strict=False)]
    mean_d = statistics.fmean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    out["mean_diff"] = mean_d
    if not isolated:
        # Shared persistent server: seeds don't isolate the world, so
        # the paired t-test is invalid. Descriptive stats only, no
        # p-value/CI and no SIGNIFICANT verdict.
        # JSON has no Infinity: a zero spread leaves d undefined, so store
        # null the way runlog does for a -inf best score (#1425). Identical
        # scores keep the conventional 0.0, matching the isolated path.
        if mean_d == 0.0:
            out["cohen_d"] = 0.0
        else:
            out["cohen_d"] = None if sd == 0.0 else mean_d / sd
        out["verdict"] = "COMPARATIVE"
        out["reason"] = (
            "shared persistent server without per-seed reset: "
            "descriptive only, no significance claim"
        )
        # Schema parity with the isolated path: significance fields are
        # present but null, never absent.
        out.update(t=None, p_value=None, ci95=None)
        return out
    if sd == 0.0:
        # A zero spread makes t and d undefined; store null for them so the
        # record stays strict JSON (#1425). Every pair moved by the same
        # amount is a consistent shift, not a significance claim: t is
        # undefined, so there is no p-value and no SIGNIFICANT verdict
        # (#1610). mean_diff still carries the direction.
        if mean_d == 0.0:
            out.update(t=0.0, p_value=1.0, cohen_d=0.0, ci95=[0.0, 0.0])
        else:
            out.update(t=None, p_value=None, cohen_d=None, ci95=[mean_d, mean_d])
            out["consistent"] = True
            out["reason"] = "zero paired variance: every pair moved by the same amount"
        return out
    se = sd / math.sqrt(n)
    t = mean_d / se
    p = _t_sf(t, n - 1)
    crit = _t_crit(alpha, n - 1)
    out.update(
        t=t,
        p_value=p,
        cohen_d=mean_d / sd,
        ci95=[mean_d - crit * se, mean_d + crit * se],
    )
    out["verdict"] = "SIGNIFICANT" if p < alpha else "INCONCLUSIVE"
    return out


def main():
    p = argparse.ArgumentParser(description="Deterministic agent evaluation.")
    p.add_argument("--checkpoint", required=True, help="weights to evaluate")
    p.add_argument("--baseline", default=None, help="second weights, same seeds")
    p.add_argument("--policy", default="torch", choices=("torch", "linear"))
    p.add_argument(
        "--her", action="store_true", help="checkpoint uses goal-conditioned input"
    )
    p.add_argument("--url", default="ws://localhost:8765")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=500, help="env steps per seed")
    p.add_argument("--reward-mode", default="score", choices=("score", "xp", "econ"))
    p.add_argument(
        "--reward-formula",
        default=None,
        help="custom reward formula (overrides --reward-mode, #469)",
    )
    p.add_argument(
        "--test",
        default="ttest",
        choices=("none", "ttest"),
        help="paired significance test (isolated worlds only; "
        "live eval reports comparative-only)",
    )
    p.add_argument(
        "--out",
        default=None,
        help="write run record JSON (scores + comparison for #65)",
    )
    args = p.parse_args()
    if args.seeds < 1:
        p.error("--seeds must be >= 1")
    if args.her and args.policy != "torch":
        # The linear policy has no goal input; a record saying her: true
        # would describe conditioning that never happened (#1791).
        p.error("--her needs --policy torch")

    seeds = list(range(args.seeds))
    print(
        f"[eval] {args.policy} {args.checkpoint} seeds={args.seeds} steps={args.steps}"
    )
    evaluation_id = uuid.uuid4().hex[:12]
    champ_res = asyncio.run(
        evaluate(
            args.checkpoint,
            args.policy,
            args.url,
            seeds,
            args.steps,
            args.reward_mode,
            _run_tag(args.checkpoint) + "-champ",
            reward_formula=args.reward_formula,
            run_id=evaluation_id,
            her=args.her,
        )
    )
    champ = champ_res["scores"]
    champ_rewards = champ_res["rewards"]
    m, _s = report("challenger", champ)
    report("challenger reward", champ_rewards)
    record = {
        "evaluation_id": evaluation_id,
        "checkpoint": args.checkpoint,
        "baseline": args.baseline,
        "policy": args.policy,
        "her": args.her,
        "seeds": seeds,
        "steps": args.steps,
        "reward_mode": args.reward_mode,
        "reward_formula": args.reward_formula,
        "challenger": champ,
        "challenger_rewards": champ_rewards,
        "goals": champ_res.get("goals", []),
        "comparison": None,
    }
    if args.baseline:
        print(f"[eval] baseline {args.baseline}")
        base_res = asyncio.run(
            evaluate(
                args.baseline,
                args.policy,
                args.url,
                seeds,
                args.steps,
                args.reward_mode,
                _run_tag(args.baseline) + "-base",
                reward_formula=args.reward_formula,
                run_id=evaluation_id,
                her=args.her,
            )
        )
        base = base_res["scores"]
        base_rewards = base_res["rewards"]
        mb, _sb = report("baseline  ", base)
        report("baseline reward", base_rewards)
        print(f"delta (challenger - baseline): {m - mb:+.2f}")
        record["baseline_scores"] = base
        record["baseline_rewards"] = base_rewards
        record["baseline_goals"] = base_res.get("goals", [])
        if args.test == "ttest":
            # Live eval runs on the shared persistent server, where seeds
            # don't isolate the world: comparative-only, no SIGNIFICANT
            # verdict (#378). Pass isolated=True only with a per-seed
            # server reset.
            comp = compare(champ, base, isolated=False)
            record["comparison"] = comp
            if comp["verdict"] == "COMPARATIVE":
                print(
                    f"comparative (shared server, no significance claim): "
                    f"mean_diff={comp['mean_diff']:+.2f} "
                    f"d={_fmt_num(comp['cohen_d'], '.3f')}"
                )
            elif comp.get("reason"):
                print(f"test: INCONCLUSIVE ({comp['reason']})")
            else:
                lo, hi = comp["ci95"]
                print(
                    f"test: {comp['verdict']} "
                    f"(paired t={_fmt_num(comp['t'], '.3f')}, "
                    f"p={comp['p_value']:.4f}, "
                    f"d={_fmt_num(comp['cohen_d'], '.3f')}, "
                    f"95% CI [{lo:+.2f}, {hi:+.2f}])"
                )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(record, f, indent=2)
        print(f"[eval] run record -> {args.out}")


def cli():
    """Entry point: an unreachable server is a named exit, not a success."""
    try:
        main()
    except OSError as exc:
        # A local file failure keeps its traceback and its own exit code;
        # only an unreachable server gets the friendly message (#2132).
        if checkpoint.is_local_io_error(exc):
            raise
        print(f"Could not reach the server: {exc}")
        print("Start the engine first: python src/server.py")
        raise SystemExit(2) from None


if __name__ == "__main__":
    cli()

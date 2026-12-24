"""Deterministic baseline comparison arm and reward probe (#2261).

Opt-in report, never a gate: runs ``det_baseline`` against the current
scripted baselines (and optional learned checkpoints) on identical seeds with
``TextMMOEnv``, then writes a JSON report with per-seed scores, env rewards
and action/reward fingerprints. No gate bands or thresholds are read or
calibrated here.

Usage::

    python src/ml/det_baseline_compare.py --url ws://localhost:18765 \
        --seeds 3 --steps 120 --out balance/det-baseline-report.json
"""

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ml import agent_compare as ac  # noqa: E402

from ml.ml_env import ACTIONS, TextMMOEnv, flatten_obs  # noqa: E402
from ml.plugins import instantiate  # noqa: E402
from ml.repro import repro_fingerprint  # noqa: E402

REPORT_SCHEMA = "det_baseline_compare/v1"
DEFAULT_ARMS = ("det_baseline", "gather", "dungeon", "hunter", "market")


def arm_name(arm, run_id, seed):
    """Stable, cwd-independent character name for one arm and seed."""
    material = f"det_baseline_compare:{arm}:{run_id}:{seed}"
    return "Det" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]


def load_arm(spec, checkpoint=None, policy="torch"):
    """Return (kind, callable) for a scripted arm name or learned checkpoint."""
    if checkpoint is not None:
        return "learned", ac._load_eval_agent(her=False)(policy, checkpoint)
    if spec in DEFAULT_ARMS or spec == "det_baseline":
        return "scripted", instantiate(spec).make_policy()
    raise ValueError(f"unknown arm {spec!r} (known: {', '.join(DEFAULT_ARMS)})")


async def run_seed(
    arm, kind, policy_fn, url, seed, steps, reward_mode, run_id, step_delay=0.0
):
    """One fresh character on one seed, using the same env API as RL evals."""
    random.seed(seed)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)
    name = arm_name(arm, run_id, seed)
    env = TextMMOEnv(
        name,
        url=url,
        step_delay=step_delay,
        max_steps=steps,
        reward_mode=reward_mode,
    )
    try:
        obs = await env.reset()
        actions, rewards = [], []
        done = False
        while not done:
            mask = env.valid_action_mask()
            if kind == "scripted":
                action = int(policy_fn(obs, name, mask, env))
            else:
                action = int(policy_fn(flatten_obs(obs), mask))
            actions.append(action)
            obs, reward, done, _info = await env.step(action)
            rewards.append(round(float(reward), 6))
        rows = [
            {"step": index, "action": action, "reward": reward}
            for index, (action, reward) in enumerate(zip(actions, rewards, strict=True))
        ]
        counts = {}
        for action in actions:
            action_name = ACTIONS[action]
            counts[action_name] = counts.get(action_name, 0) + 1
        return {
            "seed": seed,
            "score": round(float(obs["score_raw"]), 6),
            "reward": round(float(sum(rewards)), 6),
            "steps": len(actions),
            "fingerprint": repro_fingerprint(rows),
            "action_counts": counts,
        }
    finally:
        await env.close()


def summarize(arms, seeds, steps):
    """Fold per-arm seed records into comparable summary statistics."""
    summary = {}
    for arm, records in arms.items():
        totals = [record["score"] for record in records]
        rewards = [record["reward"] for record in records]
        total_steps = sum(record["steps"] for record in records)
        counts = {}
        for record in records:
            for name, count in record["action_counts"].items():
                counts[name] = counts.get(name, 0) + count
        top_share = (max(counts.values()) / total_steps) if total_steps else 0.0
        summary[arm] = {
            "mean_score": round(sum(totals) / len(totals), 6) if totals else 0.0,
            "mean_reward": round(sum(rewards) / len(rewards), 6) if rewards else 0.0,
            "completion": (
                round(total_steps / (len(seeds) * steps), 6) if steps else 0.0
            ),
            "distinct_actions": len(counts),
            "top_action_share": round(top_share, 6),
            "fingerprint": hashlib.sha256(
                json.dumps(records, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            ).hexdigest()[:16],
        }
    return summary


async def collect(arms, url, seeds, steps, reward_mode, run_id, step_delay=0.0):
    """Run every arm over the same seeds in arm order, seed order."""
    results = {}
    for arm, (kind, policy_fn) in arms.items():
        results[arm] = []
        for seed in seeds:
            results[arm].append(
                await run_seed(
                    arm,
                    kind,
                    policy_fn,
                    url,
                    seed,
                    steps,
                    reward_mode,
                    run_id,
                    step_delay=step_delay,
                )
            )
    return results


def write_report(path, report):
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://localhost:8765")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--reward-mode", default="score")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--policy", default="torch", choices=("torch", "linear"))
    parser.add_argument("--label", default="checkpoint")
    parser.add_argument("--run-id", default="det-baseline")
    parser.add_argument(
        "--step-delay",
        type=float,
        default=0.0,
        help="env step delay; 0.15 matches torch_agents.eval.eval_seed",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.seeds < 1 or args.steps < 1:
        parser.error("--seeds and --steps must be >= 1")
    if args.step_delay < 0:
        parser.error("--step-delay must be >= 0")
    if args.checkpoint and args.label in DEFAULT_ARMS:
        parser.error("--label must name a learned arm, not a scripted default")

    names = [part.strip() for part in args.arms.split(",") if part.strip()]
    if "det_baseline" not in names:
        names.insert(0, "det_baseline")
    arms = {}
    for name in names:
        if name == args.label and args.checkpoint:
            arms[name] = load_arm(name, args.checkpoint, args.policy)
        else:
            arms[name] = load_arm(name)
    if args.checkpoint and args.label not in arms:
        arms[args.label] = load_arm(args.label, args.checkpoint, args.policy)

    seeds = list(range(args.seeds))
    results = asyncio.run(
        collect(
            arms,
            args.url,
            seeds,
            args.steps,
            args.reward_mode,
            args.run_id,
            step_delay=args.step_delay,
        )
    )
    summary = summarize(results, seeds, args.steps)
    report = {
        "schema": REPORT_SCHEMA,
        "meta": {
            "url": args.url,
            "seeds": seeds,
            "steps": args.steps,
            "reward_mode": args.reward_mode,
            "run_id": args.run_id,
            "arms": list(arms),
            "checkpoint": args.checkpoint,
        },
        "summary": summary,
        "seeds": results,
    }
    write_report(args.out, report)
    for arm, stats in summary.items():
        print(
            f"{arm}: mean_score={stats['mean_score']:.2f} "
            f"mean_reward={stats['mean_reward']:.2f} "
            f"completion={stats['completion']:.3f} "
            f"fingerprint={stats['fingerprint']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

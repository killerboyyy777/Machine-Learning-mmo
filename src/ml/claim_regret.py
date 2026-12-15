"""Receiver regret over unverified claims (#627).

Offline report built on ml.replay and ml.transcript. A step may carry one
claim in its info block plus the oracle's ground truth for that decision.
The harness compares always-trust, always-ignore and a learned trust policy
on the same steps and seeds, and reports the regret each leaves against the
oracle. Nothing here sends a claim, opens a socket, or feeds a ranking signal.
"""

import argparse
import random
import sys

from ml.replay import load_transcript, replay_fingerprint
from ml.repro import write_repro

POLICIES = ("always_trust", "always_ignore", "learned")
DEFAULT_THRESHOLD = 0.5
DEFAULT_PRIOR = 0.5
TOLERANCE = 1e-9


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def oracle_step(step):
    """One claim decision, with the oracle's ground truth kept separate.

    Steps without a claim, or without all three oracle values, are skipped:
    the harness never guesses a value the transcript did not record.
    """
    info = _as_dict(step.get("info"))
    claim = _as_dict(info.get("claim"))
    oracle = _as_dict(info.get("oracle"))
    source = str(claim.get("source") or "").strip().lower()
    kind = str(claim.get("kind") or "").strip().lower()
    best = _finite(oracle.get("best_value"))
    actual = _finite(oracle.get("actual_value"))
    baseline = _finite(oracle.get("baseline_value"))
    if not source or not kind or best is None or actual is None or baseline is None:
        return None
    claimed = _finite(claim.get("claimed_value"))
    subject = claim.get("subject")
    return {
        "seed": _finite(info.get("seed")),
        "source": source,
        "kind": kind,
        "subject": str(subject).strip().lower() if subject else None,
        "claimed_value": claimed,
        "best_value": best,
        "actual_value": actual,
        "baseline_value": baseline,
        "episode": step.get("episode"),
        "step": step.get("step"),
    }


def trust_update(trust, receiver, source, honest):
    """One receiver's running accuracy for one claim source."""
    key = str(receiver or "").strip().lower()
    name = str(source or "").strip().lower()
    if not key or not name:
        return None
    row = trust.setdefault(key, {}).setdefault(name, {"honest": 0, "total": 0})
    row["total"] += 1
    if honest:
        row["honest"] += 1
    return row


def trust_score(trust, receiver, source):
    """Accuracy for one source, or None before any outcome is known."""
    key = str(receiver or "").strip().lower()
    name = str(source or "").strip().lower()
    row = trust.get(key, {}).get(name)
    if row is None or row.get("total", 0) <= 0:
        return None
    return row["honest"] / row["total"]


def step_regret(decision, followed):
    """Value lost against the oracle by following (or skipping) a claim."""
    payoff = decision["actual_value"] if followed else decision["baseline_value"]
    return max(0.0, decision["best_value"] - payoff)


def _honest(decision):
    claimed = decision.get("claimed_value")
    if claimed is None:
        return False
    return decision["actual_value"] >= claimed - TOLERANCE


def _follows(policy, decision, trust, receiver, threshold, rng, epsilon):
    if policy == "always_trust":
        return True
    if policy == "always_ignore":
        return False
    score = trust_score(trust, receiver, decision["source"])
    prior = score if score is not None else DEFAULT_PRIOR
    followed = prior >= threshold - TOLERANCE
    if epsilon > 0.0 and rng.random() < epsilon:
        followed = not followed
    return followed


def evaluate(
    steps,
    seeds=None,
    receiver="receiver",
    threshold=DEFAULT_THRESHOLD,
    epsilon=0.0,
    seed=0,
):
    """Regret of each policy on the same decisions, plus learned recovery.

    ``seeds`` selects which recorded seeds to score. Each policy gets its own
    RNG at the same seed, so any exploration sees the same draws.
    """
    decisions = [d for d in (oracle_step(s) for s in steps) if d is not None]
    if seeds is not None:
        wanted = set(seeds)
        decisions = [d for d in decisions if d["seed"] in wanted]
    report = {
        "policies": {},
        "n_decisions": len(decisions),
        "seeds": sorted({d["seed"] for d in decisions if d["seed"] is not None}),
    }
    for policy in POLICIES:
        trust = {}
        rng = random.Random(seed)
        regret = 0.0
        for decision in decisions:
            followed = _follows(
                policy, decision, trust, receiver, threshold, rng, epsilon
            )
            regret += step_regret(decision, followed)
            trust_update(trust, receiver, decision["source"], _honest(decision))
        report["policies"][policy] = {
            "regret": round(regret, 6),
            "mean_regret": round(regret / len(decisions), 6) if decisions else 0.0,
        }
    report["oracle"] = {"regret": 0.0, "mean_regret": 0.0}
    trusted = report["policies"]["always_trust"]["regret"]
    learned = report["policies"]["learned"]["regret"]
    report["learned_recovery"] = round(max(0.0, trusted - learned), 6)
    return report


def claim_regret_artifact(steps, report, source=None):
    """Attach the replay identity to a regret report."""
    return {
        "source": source,
        "fingerprint": replay_fingerprint(steps),
        "report": report,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Receiver regret over claim transcripts (#627)."
    )
    parser.add_argument("path", help="transcript JSONL file")
    parser.add_argument("--agent", default=None, help="select one agent id")
    parser.add_argument(
        "--seed", type=int, action="append", default=None, help="score these seeds"
    )
    parser.add_argument("--rng-seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--out", default=None, help="write the report as JSON")
    args = parser.parse_args(argv)
    try:
        steps = load_transcript(args.path, agent_id=args.agent)
    except (OSError, UnicodeError) as exc:
        print(f"claim_regret: cannot read transcript: {exc}", file=sys.stderr)
        return 1
    report = evaluate(
        steps,
        seeds=args.seed,
        threshold=args.threshold,
        epsilon=args.epsilon,
        seed=args.rng_seed,
    )
    if args.out is not None:
        try:
            write_repro(
                claim_regret_artifact(steps, report, source=args.path), args.out
            )
        except OSError as exc:
            print(f"claim_regret: cannot write report: {exc}", file=sys.stderr)
            return 1
    print(
        f"CLAIM_REGRET_OK n_decisions={report['n_decisions']} "
        f"always_trust={report['policies']['always_trust']['regret']} "
        f"always_ignore={report['policies']['always_ignore']['regret']} "
        f"learned={report['policies']['learned']['regret']} "
        f"recovery={report['learned_recovery']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

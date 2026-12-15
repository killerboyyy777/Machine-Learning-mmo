"""Equal-cost transcript replay for LLM versus RL comparison (#629).

One recorded trajectory is the fixed benchmark. Each candidate agent replays
it offline: for every recorded step the candidate supplies an action, and the
step's recorded reward counts only when that action matches the one the trace
recorded. Every candidate sees the same prefix, cut at one recorded wall-clock
budget, so the comparison is equal-cost by construction and no candidate can
see further than another.

Recording a live agent stays outside CI. ``record`` turns a raw transcript
into a bounded fixture plus a cost sidecar, enforcing the step bound, the
recorded-time budget and the manifest's cost cap. ``compare`` reads only
committed files: no server, no model, no order. The report is informational,
never fails a run and never feeds the soak liveness verdict.

Usage::

    python -m ml.equal_cost record --transcript raw.jsonl \
        --manifest cost.json --out fixture.jsonl
    python -m ml.equal_cost compare --trace fixture.jsonl \
        --candidate rl=rl.jsonl --candidate llm=llm.jsonl \
        --manifest cost.json --out report.json
"""

import argparse
import hashlib
import json
import os
import sys

from ml.transcript import read_transcript

REPORT_SCHEMA = "equal_cost_report/v1"
MANIFEST_SCHEMA = "equal_cost_manifest/v1"
SIDECAR_SCHEMA = "equal_cost_sidecar/v1"

DEFAULT_BUDGET_S = 60.0
MAX_FIXTURE_STEPS = 200
ROUND_DIGITS = 6


def _finite(value):
    """Return a finite float, or None for anything else (never raises)."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _round(value):
    number = _finite(value)
    return None if number is None else round(number, ROUND_DIGITS)


def _digest(payload):
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _key_part(value):
    """Canonical, type-preserving text for one identity field."""
    return None if value is None else json.dumps(value, sort_keys=True, default=str)


def step_key(row):
    """Identity of one recorded step, or None when the row has no step number.

    The key is the same (incarnation, episode, step) tuple the transcript and
    repro consumers already order by, so a candidate action lands on the trace
    step that produced the same observation.
    """
    if not isinstance(row, dict) or row.get("step") is None:
        return None
    return (
        _key_part(row.get("incarnation")),
        _key_part(row.get("episode")),
        _key_part(row.get("step")),
    )


def order_rows(rows, agent_id=None):
    """One deterministic timeline: incarnation, episode, step, elapsed, content.

    Ties are broken by the row's canonical JSON, not by file position, so a
    shuffled copy of the same rows orders identically. Only byte-identical
    duplicates keep file order, and they carry the same action anyway.
    """
    selected = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        if agent_id is not None and row.get("agent_id") != agent_id:
            continue
        selected.append((index, row))
    selected.sort(
        key=lambda pair: (
            _finite(pair[1].get("incarnation")) or 0,
            _finite(pair[1].get("episode")) or 0,
            _finite(pair[1].get("step")) or 0,
            _finite(pair[1].get("elapsed_s")) or 0,
            json.dumps(pair[1], sort_keys=True, default=str),
            pair[0],
        )
    )
    return [row for _, row in selected]


def load_rows(path):
    """Read a transcript JSONL file; a missing file is an error."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return read_transcript(path)


def trace_step(row):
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
        "prev_obs": row.get("prev_obs"),
        "obs": row.get("obs"),
        "info": row.get("info"),
    }


def load_trace(path, agent_id=None):
    """Read a trace into ordered canonical steps."""
    return [trace_step(row) for row in order_rows(load_rows(path), agent_id)]


def trace_fingerprint(steps):
    """Stable digest of a trace, covering observations, actions and timing."""
    payload = [
        [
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
    return _digest(payload)


def budget_prefix(steps, budget_s=DEFAULT_BUDGET_S):
    """The equal-cost window: steps inside one recorded wall-clock budget.

    The budget is measured from the first step's recorded time, so both
    candidates are scored on exactly the same rows. A step with no readable
    time continues the previous clock instead of ending the window.
    """
    budget = _finite(budget_s)
    if budget is None or budget <= 0:
        raise ValueError("budget_s must be a positive number")
    if not steps:
        return [], 0.0
    start = _finite(steps[0].get("elapsed_s"))
    start = 0.0 if start is None else start
    last = start
    prefix = []
    for step in steps:
        elapsed = _finite(step.get("elapsed_s"))
        if elapsed is None:
            elapsed = last
        if elapsed - start > budget:
            break
        prefix.append(step)
        last = elapsed
    return prefix, _round(max(0.0, last - start))


def load_manifest(path):
    """Read and validate a cost manifest."""
    with open(path, encoding="utf-8") as handle:
        return normalize_manifest(json.load(handle))


def normalize_manifest(data):
    """Validate a cost manifest and return it in canonical form.

    The manifest fixes who is paid, for what, and at which prices before a
    recording spends anything: provider, model, USD unit prices per million
    tokens, and the hard cost cap.
    """
    if not isinstance(data, dict):
        raise ValueError("manifest must be a JSON object")
    schema = data.get("schema", MANIFEST_SCHEMA)
    if schema != MANIFEST_SCHEMA:
        raise ValueError(f"unsupported manifest schema: {schema!r}")
    provider = data.get("provider")
    model = data.get("model")
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("manifest provider must be a non-empty string")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("manifest model must be a non-empty string")
    currency = data.get("currency", "USD")
    if currency != "USD":
        raise ValueError(f"manifest currency must be USD, got {currency!r}")
    prices = data.get("unit_prices")
    if not isinstance(prices, dict):
        raise ValueError("manifest unit_prices must be an object")
    normalized_prices = {}
    for side in ("input", "output"):
        key = f"{side}_per_mtok_usd"
        price = _finite(prices.get(key))
        if price is None or price < 0:
            raise ValueError(f"manifest unit_prices.{key} must be >= 0")
        normalized_prices[key] = price
    cap = _finite(data.get("max_cost_usd"))
    if cap is None or cap < 0:
        raise ValueError("manifest max_cost_usd must be >= 0")
    return {
        "schema": MANIFEST_SCHEMA,
        "provider": provider,
        "model": model,
        "currency": currency,
        "unit_prices": normalized_prices,
        "max_cost_usd": cap,
    }


def usage_tokens(row):
    """(input, output) token counts from a row's info.usage, None when absent."""
    info = row.get("info") if isinstance(row.get("info"), dict) else {}
    usage = info.get("usage") if isinstance(info.get("usage"), dict) else {}

    def pick(*keys):
        for key in keys:
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
        return None

    return pick("input_tokens", "prompt_tokens"), pick(
        "output_tokens", "completion_tokens"
    )


def step_cost(manifest, input_tokens, output_tokens):
    """USD cost of one step at the manifest's fixed unit prices."""
    prices = manifest["unit_prices"]
    tokens = (input_tokens or 0) * prices["input_per_mtok_usd"] + (
        output_tokens or 0
    ) * prices["output_per_mtok_usd"]
    return tokens / 1_000_000


def step_cost_known(manifest, input_tokens, output_tokens):
    """(cost, priced): priced is False when a nonzero price has no token count.

    A missing count cannot be treated as free: the spend would be unknown and
    the cap unenforceable, so a recording must stop instead. The cost still
    includes whatever side is known, so an unpriced step is a floor, not zero.
    """
    prices = manifest["unit_prices"]
    priced = not (
        (prices["input_per_mtok_usd"] > 0 and input_tokens is None)
        or (prices["output_per_mtok_usd"] > 0 and output_tokens is None)
    )
    return step_cost(manifest, input_tokens, output_tokens), priced


def _same_action(left, right):
    if left is None or right is None:
        return False
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return float(left) == float(right)
    return left == right


def index_actions(rows, agent_id=None):
    """Map step keys to candidate action rows, keeping the first of a duplicate.

    A step key that two different agents claim is an error: silently keeping
    one of them would attribute another agent's action to the trace. Use one
    agent per candidate file, or filter the file first.
    """
    actions = {}
    ordered = order_rows(rows, agent_id)
    duplicates = 0
    unkeyed = 0
    for row in ordered:
        key = step_key(row)
        if key is None:
            unkeyed += 1
            continue
        if key in actions:
            if actions[key].get("agent_id") != row.get("agent_id"):
                raise ValueError(
                    f"candidate file holds several agents for step {key}: "
                    f"{actions[key].get('agent_id')!r} and {row.get('agent_id')!r}; "
                    "use one agent per candidate file"
                )
            duplicates += 1
            continue
        actions[key] = row
    return actions, {"rows": len(ordered), "duplicates": duplicates, "unkeyed": unkeyed}


def _candidate_report(name, actions, stats, prefix, manifest):
    covered = 0
    matched = 0
    matched_reward = 0.0
    input_tokens = 0
    output_tokens = 0
    usage_missing = 0
    cost = 0.0
    for step in prefix:
        row = actions.get(step_key(step))
        if row is None:
            continue
        covered += 1
        if _same_action(step.get("action"), row.get("action")):
            matched += 1
            matched_reward += step.get("reward") or 0.0
        used_in, used_out = usage_tokens(row)
        step_usd, priced = step_cost_known(manifest, used_in, used_out)
        if not priced:
            usage_missing += 1
        input_tokens += used_in or 0
        output_tokens += used_out or 0
        cost += step_usd
    steps = len(prefix)
    return {
        "name": name,
        "steps": steps,
        "covered": covered,
        "coverage": _round(covered / steps) if steps else None,
        "matched": matched,
        "agreement": _round(matched / covered) if covered else None,
        "matched_reward": _round(matched_reward),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "usage_missing": usage_missing,
        "cost_usd": _round(cost),
        # Missing usage counts as zero in the sum, so the figure is a floor
        # when any step could not be priced, never an exact cost.
        "cost_is_lower_bound": usage_missing > 0,
        "cost_cap_usd": manifest["max_cost_usd"],
        "over_cap": cost > manifest["max_cost_usd"],
        "cost_per_matched_step": _round(cost / matched) if matched else None,
        "fingerprint": _digest(
            [
                [step_key(step), actions[step_key(step)].get("action")]
                for step in prefix
                if step_key(step) in actions
            ]
        ),
        "source": stats,
    }


def compare(trace_steps, candidates, manifest, budget_s=DEFAULT_BUDGET_S):
    """Score named candidate action maps on one equal-cost trace prefix.

    ``candidates`` maps a display name to ``(actions, stats)`` as returned by
    :func:`index_actions`. The result is a plain JSON-serializable report with
    no paths, timestamps or unrounded floats, so identical inputs produce
    byte-identical output. It is informational: no field is a pass/fail gate.
    """
    prefix, span = budget_prefix(trace_steps, budget_s)
    reports = [
        _candidate_report(name, actions, stats, prefix, manifest)
        for name, (actions, stats) in sorted(candidates.items())
    ]
    notes = [
        "informational only: never fails CI and never changes the soak "
        "liveness verdict",
    ]
    if len(prefix) < len(trace_steps):
        notes.append(
            f"budget {budget_s:g}s cut the trace to {len(prefix)} of "
            f"{len(trace_steps)} step(s)"
        )
    for report in reports:
        if report["over_cap"]:
            notes.append(
                f"candidate {report['name']} spent {report['cost_usd']} USD, "
                f"over its {report['cost_cap_usd']} USD cap"
            )
        if report["covered"] < report["steps"]:
            notes.append(
                f"candidate {report['name']} has no action for "
                f"{report['steps'] - report['covered']} step(s)"
            )
        if report["cost_is_lower_bound"]:
            notes.append(
                f"candidate {report['name']} cost is a lower bound: "
                f"{report['usage_missing']} step(s) have no token usage"
            )
    return {
        "schema": REPORT_SCHEMA,
        "basis": "recorded_wall_clock",
        "budget_s": _round(budget_s),
        "informational": True,
        "gating": False,
        "manifest": manifest,
        "trace": {
            "total_steps": len(trace_steps),
            "steps": len(prefix),
            "elapsed_s": span,
            "truncated": len(prefix) < len(trace_steps),
            "fingerprint": trace_fingerprint(prefix),
            "source_fingerprint": trace_fingerprint(trace_steps),
        },
        "candidates": reports,
        "notes": notes,
    }


def record(
    rows,
    manifest,
    budget_s=DEFAULT_BUDGET_S,
    max_steps=MAX_FIXTURE_STEPS,
    agent_id=None,
):
    """Cut a raw transcript into a bounded fixture and its cost sidecar.

    The run stops at the first limit it reaches: the step bound, the recorded
    wall-clock budget, or the manifest's cost cap. A step that would push the
    spend over the cap is not recorded, so the sidecar's cost never exceeds it.
    A step whose tokens a nonzero price cannot price stops the run as
    ``usage_missing`` instead of counting as free.
    """
    budget = _finite(budget_s)
    if budget is None or budget <= 0:
        raise ValueError("budget_s must be a positive number")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    if max_steps > MAX_FIXTURE_STEPS:
        raise ValueError(f"max_steps must be <= {MAX_FIXTURE_STEPS}")
    ordered = order_rows(rows, agent_id)
    fixture = []
    start = None
    last = None
    cost = 0.0
    input_tokens = 0
    output_tokens = 0
    usage_missing = 0
    reason = "end"
    for row in ordered:
        if len(fixture) >= max_steps:
            reason = "max_steps"
            break
        elapsed = _finite(row.get("elapsed_s"))
        if start is None:
            start = 0.0 if elapsed is None else elapsed
            last = start
        if elapsed is None:
            elapsed = last
        if elapsed - start > budget:
            reason = "budget"
            break
        used_in, used_out = usage_tokens(row)
        if used_in is None and used_out is None:
            usage_missing += 1
        price, priced = step_cost_known(manifest, used_in, used_out)
        if not priced:
            reason = "usage_missing"
            break
        if cost + price > manifest["max_cost_usd"]:
            reason = "cost_cap"
            break
        fixture.append(dict(row))
        cost += price
        input_tokens += used_in or 0
        output_tokens += used_out or 0
        last = elapsed
    span = 0.0 if start is None else max(0.0, last - start)
    sidecar = {
        "schema": SIDECAR_SCHEMA,
        "manifest": manifest,
        "budget_s": _round(budget),
        "max_steps": max_steps,
        "steps": len(fixture),
        "source_steps": len(ordered),
        "elapsed_s": _round(span),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": _round(cost),
        "cost_capped": reason == "cost_cap",
        "bounded": reason != "end",
        "stopped_reason": reason,
        "usage_missing": usage_missing,
        "trace_fingerprint": trace_fingerprint(fixture),
    }
    return fixture, sidecar


def _write_json(path, obj):
    destination = os.path.abspath(path)
    parent = os.path.dirname(destination)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temporary = destination + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    os.replace(temporary, destination)
    return destination


def _write_rows(path, rows):
    destination = os.path.abspath(path)
    parent = os.path.dirname(destination)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temporary = destination + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    os.replace(temporary, destination)
    return destination


def _candidate_arg(text):
    name, separator, path = text.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("candidate must be NAME=PATH")
    return name, path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Equal-cost transcript replay (#629): compare agents on one "
            "recorded trajectory at equal recorded wall clock. Informational."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    compare_p = sub.add_parser("compare", help="score candidates on one trace")
    compare_p.add_argument("--trace", required=True, help="recorded trace JSONL")
    compare_p.add_argument(
        "--candidate",
        action="append",
        type=_candidate_arg,
        required=True,
        metavar="NAME=PATH",
        help="candidate action transcript; repeat for each agent",
    )
    compare_p.add_argument("--manifest", required=True, help="cost manifest JSON")
    compare_p.add_argument(
        "--budget-s",
        type=float,
        default=DEFAULT_BUDGET_S,
        help=f"recorded wall-clock budget (default {DEFAULT_BUDGET_S:g}s)",
    )
    compare_p.add_argument(
        "--agent", default=None, help="select one agent id in the trace"
    )
    compare_p.add_argument("--out", default=None, help="write the report JSON")

    record_p = sub.add_parser("record", help="cut a raw transcript into a fixture")
    record_p.add_argument("--transcript", required=True, help="raw transcript JSONL")
    record_p.add_argument("--manifest", required=True, help="cost manifest JSON")
    record_p.add_argument("--out", required=True, help="fixture JSONL to write")
    record_p.add_argument(
        "--cost-out",
        default=None,
        help="cost sidecar JSON (default: <out>.cost.json)",
    )
    record_p.add_argument(
        "--budget-s",
        type=float,
        default=DEFAULT_BUDGET_S,
        help=f"recorded wall-clock budget (default {DEFAULT_BUDGET_S:g}s)",
    )
    record_p.add_argument(
        "--max-steps",
        type=int,
        default=MAX_FIXTURE_STEPS,
        help=f"fixture step bound (default and maximum {MAX_FIXTURE_STEPS})",
    )
    record_p.add_argument("--agent", default=None, help="select one agent id")

    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        if args.command == "compare":
            trace_steps = load_trace(args.trace, agent_id=args.agent)
            candidates = {}
            for name, path in args.candidate:
                if name in candidates:
                    parser.error(f"duplicate candidate name: {name}")
                actions, stats = index_actions(load_rows(path))
                candidates[name] = (actions, stats)
            report = compare(trace_steps, candidates, manifest, budget_s=args.budget_s)
            if args.out is not None:
                _write_json(args.out, report)
            summary = " ".join(
                f"{item['name']}:agreement={item['agreement']} "
                f"coverage={item['coverage']}"
                for item in report["candidates"]
            )
            print(
                f"EQUAL_COST_INFO steps={report['trace']['steps']} "
                f"elapsed_s={report['trace']['elapsed_s']} {summary}"
            )
        else:
            fixture, sidecar = record(
                load_rows(args.transcript),
                manifest,
                budget_s=args.budget_s,
                max_steps=args.max_steps,
                agent_id=args.agent,
            )
            _write_rows(args.out, fixture)
            cost_out = args.cost_out or (args.out + ".cost.json")
            _write_json(cost_out, sidecar)
            print(
                f"EQUAL_COST_RECORDED steps={sidecar['steps']} "
                f"cost_usd={sidecar['cost_usd']} "
                f"stopped={sidecar['stopped_reason']}"
            )
    except (OSError, ValueError) as exc:
        print(f"equal_cost: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

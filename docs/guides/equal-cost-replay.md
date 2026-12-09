# Compare agents at equal cost

Task: score two or more agents on one recorded trajectory at the same recorded wall clock, with a fixed cost manifest and a bounded fixture.

## What it assumes

- A recorded transcript with one JSON line per step, as described in [Replay a run](replay-a-run.md).
- Python only. No server, no model and no API call: comparison reads committed files.

## Steps

1. Fix the cost manifest before recording anything. The provider, model and USD prices per million tokens are written down first, together with the hard cap:

   ```json
   {
     "schema": "equal_cost_manifest/v1",
     "provider": "example",
     "model": "example-llm",
     "currency": "USD",
     "unit_prices": {"input_per_mtok_usd": 0.15, "output_per_mtok_usd": 0.6},
     "max_cost_usd": 0.5
   }
   ```

2. Cut the raw transcript into a fixture and its cost sidecar. The run stops at the first limit it reaches: 200 steps, the recorded-time budget (60 seconds by default), or the cost cap. A step that would cross the cap is not recorded:

   ```bash
   PYTHONPATH=src python -m ml.equal_cost record \
       --transcript raw.jsonl \
       --manifest cost.json \
       --out fixture.jsonl \
       --cost-out cost_sidecar.json \
       --max-steps 200 --budget-s 60
   ```

3. Compare candidates on the fixture. Each `NAME=PATH` is an action transcript for one agent, such as the CPU DQN farm and an LLM-driven harness agent recorded through MCP. Every candidate sees the same prefix. `--agent` narrows the trace to one recorded agent; each candidate file is read whole, so keep one agent per candidate file.

   ```bash
   PYTHONPATH=src python -m ml.equal_cost compare \
       --trace fixture.jsonl \
       --candidate rl=rl.jsonl \
       --candidate llm=llm.jsonl \
       --manifest cost.json \
       --budget-s 60 \
       --out report.json
   ```

4. Read the report. Per candidate it carries `steps`, `covered`, `agreement`, `matched_reward`, token totals, `cost_usd`, `over_cap` and a fingerprint of the actions it scored.

## What to know

- The comparison is informational. The report sets `gating: false`, the command exits zero whatever the agreement is, and the soak liveness verdict never reads it.
- Equal cost means equal recorded wall clock: the budget is measured from the first step's recorded `elapsed_s`, and every candidate is scored on exactly the same rows.
- A candidate's cost is the sum of its `info.usage` token counts at the manifest prices over that window. A missing count under a nonzero price is never treated as free: `record` stops before that step with `stopped_reason: usage_missing`, and `compare` reports it in `usage_missing` without pricing it.
- The report is deterministic: sorted keys, rounded numbers, no paths or timestamps. The same inputs produce the same bytes.
- The repository fixture in `tests/fixtures/equal_cost` is a real 40 step soak recording with two recorded policies and a zero-priced local manifest. Swap in a priced LLM transcript to measure that side.

## The complete result

```bash
PYTHONPATH=src python -m ml.equal_cost compare \
    --trace tests/fixtures/equal_cost/trace.jsonl \
    --candidate recorded=tests/fixtures/equal_cost/trace_source.jsonl \
    --candidate peer=tests/fixtures/equal_cost/second_slot.jsonl \
    --manifest tests/fixtures/equal_cost/cost_manifest.json \
    --out report.json
```

On PowerShell, run `$env:PYTHONPATH = 'src'` first and drop the `PYTHONPATH=src` prefix.

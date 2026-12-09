# Equal-cost replay fixture (#629)

One recorded trajectory and two recorded action files, used by
`tests/test_equal_cost.py`. Everything here is offline data: no server, no
model and no API call is involved.

## Provenance

- `trace.jsonl` is 40 steps of a real agent transcript, recorded from a local
  soak against a local server (`TEXTMMO_GM_SEED=700`, two agents, one linear
  slot and one torch slot, 30 seconds) and then cut with
  `python -m ml.equal_cost record --max-steps 40 --budget-s 60`.
- `trace_source.jsonl` holds the same agent's recorded actions, projected to
  identity, action, reward, done, timing and the action name. Replaying it
  against the trace gives an agreement of 1.0, which proves the step keys line
  up.
- `second_slot.jsonl` holds the other slot's recorded actions over the same
  window. It is a real second policy, not an LLM, and it mostly repeats one
  action, so its agreement is low.
- `cost_manifest.json` prices this local CPU run: no metered API units, so
  both unit prices are zero and the cap is not reached. A paid LLM recording
  fills the same fields with its provider, model and prices before it spends.
- `cost_sidecar.json` is the `record` output for the trace. `usage_missing`
  is 40 because local agents do not report token usage; an LLM transcript
  carries `info.usage` and the sidecar then holds real token and cost totals.

## Regenerate

The raw transcripts come from a soak run; the fixture was built with:

```bash
PYTHONPATH=src python -m ml.equal_cost record \
    --transcript raw_trace.jsonl \
    --manifest tests/fixtures/equal_cost/cost_manifest.json \
    --out tests/fixtures/equal_cost/trace.jsonl \
    --cost-out tests/fixtures/equal_cost/cost_sidecar.json \
    --max-steps 40 --budget-s 60
PYTHONPATH=src python -m ml.equal_cost compare \
    --trace tests/fixtures/equal_cost/trace.jsonl \
    --candidate recorded=tests/fixtures/equal_cost/trace_source.jsonl \
    --candidate peer=tests/fixtures/equal_cost/second_slot.jsonl \
    --manifest tests/fixtures/equal_cost/cost_manifest.json
```

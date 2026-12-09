# Replay a run

Task: record per-agent transcripts during a soak, then replay one offline and keep the artifact.

## What it assumes

- A server running on `ws://localhost:8765`. See [Run the game server](../quickstart/server.md).
- [Observability](../../README.md#observability) for where replay fits.

## Steps

1. Run a soak with transcripts on:

   ```bash
   python src/ml/conductor/soak.py --agents 4 --duration 20 --min-agents 1 --transcript-dir transcripts
   ```

   Each agent writes one file, `transcripts/<agent_id>.jsonl`, with one JSON line per step.

2. Replay one file at full speed:

   ```bash
   PYTHONPATH=src python -m ml.replay transcripts/<agent_id>.jsonl --fast
   ```

3. Write the comparison artifact:

   ```bash
   PYTHONPATH=src python -m ml.replay transcripts/<agent_id>.jsonl --fast --out replay-artifact.json
   ```

4. Narrow to one agent, episode, or incarnation when a file holds several:

   ```bash
   PYTHONPATH=src python -m ml.replay transcripts/<agent_id>.jsonl --episode 2 --fast
   ```

## What to know

- Replay is informational. It never feeds a ranking signal.
- The artifact carries a fingerprint of the full trace, so two artifacts compare in one place.
- Drop `--fast` to play the steps at their recorded wall clock.
- To compare two agents on one trace at equal recorded wall clock, continue with [Compare agents at equal cost](equal-cost-replay.md).

## The complete result

```bash
PYTHONPATH=src python -m ml.replay transcripts/<agent_id>.jsonl --fast --out replay-artifact.json
```

On PowerShell, run `$env:PYTHONPATH = 'src'` first and drop the `PYTHONPATH=src` prefix.

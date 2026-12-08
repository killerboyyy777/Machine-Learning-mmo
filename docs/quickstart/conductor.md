# Run the conductor or a soak

End result: a 20-second soak with 4 agents that writes `soak_run/soak_report.json`.

## What it assumes

- A server running on `ws://localhost:8765`. See [Run the game server](server.md).
- The server dependencies installed.

## Steps

1. Start the server in one terminal:

   ```bash
   python src/server.py
   ```

2. Run a short soak in another terminal:

   ```bash
   python src/ml/conductor/soak.py --agents 4 --duration 20 --min-agents 1 --base-dir soak_run
   ```

3. Read the report:

   ```bash
   python -c "import json; d=json.load(open('soak_run/soak_report.json')); print(d.get('summary', d))"
   ```

4. Add PBT to a run:

   ```bash
   python src/ml/conductor/soak.py --agents 4 --duration 20 --min-agents 1 --pbt
   ```

5. Run named agent slots, including plugins and the scripted arena role:

   ```bash
   python src/ml/conductor/soak.py --agents 4 --duration 20 --min-agents 1 --slot arena
   ```

   [Use plugins](plugins.md) covers a custom slot.

6. Or run the compose soak service:

   ```bash
   docker compose --profile soak up soak
   ```

## The complete result

```bash
python src/ml/conductor/soak.py --agents 4 --duration 20 --min-agents 1 --base-dir soak_run
```

The run resumes prior state by default. Pass `--no-resume` to start empty or `--reset all` to wipe first.

## What next

- [The conductor](../../README.md#the-conductor) explains what orchestrates the run.
- [Soak](../../README.md#soak) explains the CLI and its gates.
- [PBT](../../README.md#pbt) explains population-based training.
- [The registry](../../README.md#the-registry) explains the agent pool the conductor keeps.

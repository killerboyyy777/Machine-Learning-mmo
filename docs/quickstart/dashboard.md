# Use the dashboard

End result: the browser dashboard open, the state API queried, and one terminal frame rendered.

## What it assumes

A server running on port 8765 with its dashboard on port 8766. See [Run the game server](server.md).

## Steps

1. Open http://localhost:8766/.

2. Switch tabs. The dashboard has 14: Overview, World, Players, Market, Dungeons, Arena, Agents, Plugins, Quests, Crafting, Guilds, Config, Runs, and GM.

3. Query the same data directly:

   ```bash
   curl http://localhost:8766/api/state
   curl http://localhost:8766/health
   ```

4. Stop the running server, restart it with metrics on, then scrape them:

   ```bash
   TEXTMMO_METRICS=1 python src/server.py
   curl http://localhost:8766/metrics
   ```

5. Render the terminal UI, which mirrors the same tabs:

   ```bash
   PYTHONPATH=src python -m tui --once
   ```

   On PowerShell, set `$env:PYTHONPATH = 'src'` first. Drop `--once` for the interactive view.

## The complete result

```bash
python src/server.py
curl http://localhost:8766/api/state
PYTHONPATH=src python -m tui --once
```

## What next

- [The dashboard](../../README.md#the-dashboard) explains the HTTP surface and the exposure model.
- [Observability](../../README.md#observability) covers metrics, telemetry, and structured logs.
- [SECURITY.md](../../SECURITY.md) explains what leaving the dashboard on loopback buys you.

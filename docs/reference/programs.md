# Programs

The command-line entry points. Each signature lists the core options, and the help output (`--help`) has the rest. The quick starts show them in use.

All commands run from the repository root unless noted. `PYTHONPATH=src` is needed for the `-m` forms.

## balance.py

```text
python src/ml/balance.py [--url URL] [--http-url HTTP_URL] [--gm-url GM_URL] [--profile PROFILE] [--out OUT] [--thresholds FILE] [--baseline FILE] [--seed N] [--save-measurements]
```

Runs the balance harness against a live server. Subcommands are `matrix`, `run`, `evaluate`, `baseline`, and `scale-evidence`. `run` drives agents and writes measurements, `evaluate` scores them against thresholds and a baseline, and the rest list or capture inputs.

[Balance measurement](../../README.md#balance-measurement)

## eval.py

```text
python src/torch_agents/eval.py --checkpoint FILE [--baseline FILE] [--policy POLICY] [--her] [--url URL] [--seeds N] [--steps N] [--reward-mode MODE] [--reward-formula FORMULA] [--test TEST] [--out OUT]
```

Evaluates a checkpoint on fixed seeds and optionally compares it with a baseline. Needs the training requirements.

[Checkpoints](../../README.md#checkpoints)

## harness

```text
python -m harness --name NAME [--url URL] [--token-env VAR] [--allow-remote] [--connect-timeout S]
```

Starts the MCP harness over stdio for one character. It logs in, exposes commands as MCP tools, and refuses a non-loopback host unless `--allow-remote` is given.

[Agents](../../README.md#agents)

## ml_botfarm.py

```text
python src/ml/ml_botfarm.py [--bots N] [--url URL] [--steps N] [--scripted MODE] [--roles ROLES] [--seed N] [--weights FILE]
```

Runs several concurrent training bots. `--scripted` runs the fixed behavior-tree baselines instead of learning, and `--roles` sets explicit per-role counts.

[Agents](../../README.md#agents)

## ml_client.py

```text
python src/ml/ml_client.py [--name NAME] [--url URL] [--steps N] [--save-every N] [--epsilon-start X] [--epsilon-end X] [--epsilon-decay-steps N] [--seed N]
```

Trains one linear agent. Reusing the same `--name` keeps training one persistent character.

[Agents](../../README.md#agents)

## replay.py

```text
python -m ml.replay PATH [--agent ID] [--episode N] [--incarnation N] [--fast] [--quiet] [--out FILE]
```

Replays a transcript in timeline order and optionally writes the comparison artifact.

[Observability](../../README.md#observability)

## equal_cost.py

```text
python -m ml.equal_cost compare --trace PATH --candidate NAME=PATH [--candidate NAME=PATH ...]
    --manifest PATH [--budget-s S] [--agent ID] [--out FILE]
python -m ml.equal_cost record --transcript PATH --manifest PATH --out FILE
    [--cost-out FILE] [--budget-s S] [--max-steps N] [--agent ID]
```

Compares agents on one recorded trajectory at equal recorded wall clock, and cuts a raw transcript into a bounded fixture with its cost sidecar. The report is informational and never gates CI.

[Observability](../../README.md#observability)

## server.py

```text
python src/server.py [--host HOST] [--port PORT] [--http-host HTTP_HOST] [--http-port HTTP_PORT] [--gm-port GM_PORT] [--metrics] [--config CONFIG] [--mode MODE] [--mode-config MODE_CONFIG]
```

Runs the engine, the dashboard HTTP server, and the GM stream. `--config` overlays a server config file, and `--mode` selects a ruleset.

[The protocol](../../README.md#the-protocol)

## small-text-mmo

```text
small-text-mmo [--port PORT] [--http-port HTTP_PORT] [--gm-port GM_PORT] [--roles ROLES] [--bots BOTS] SUBCOMMAND
```

The installed console script and the cross-platform launcher. Subcommands are `serve` (the default), `client`, `botfarm`, `torch-bot`, `torch-farm`, `tui`, `torch-batch-loop`, and `torch-batch-worker`. `src/start.py` is the same launcher.

[Agents](../../README.md#agents)

## soak.py

```text
python src/ml/conductor/soak.py [--agents N] [--duration S] [--min-agents N] [--url URL] [--gm-url GM_URL] [--base-dir DIR] [--reward-mode MODE] [--max-steps N] [--slot SPEC] [--plugin-dir DIR] [--pbt] [--reset MODE] [--resume] [--seed N] [--transcript-dir DIR] [--telemetry-dir DIR] [--structured-log-dir DIR]
```

Runs a conductor soak. It resumes prior state by default, and `--no-resume` starts empty.

[Soak](../../README.md#soak)

## torch_farm.py

```text
python src/torch_agents/torch_farm.py [--agents N] [--url URL] [--steps N] [--save-every N] [--weights FILE] [--best-weights FILE] [--her] [--reward-formula FORMULA] [--distributed] [--dist-backend BACKEND] [--seed N]
```

Runs a shared DQN farm. `--distributed` opts into rank-aware training under torchrun, and `--her` enables goal-conditioned training with hindsight replay.

[Agents](../../README.md#agents)

## tui

```text
python -m tui [--host HOST] [--port PORT] [--timeout S] [--interval S] [--tab TAB] [--once] [--width N]
```

Renders the terminal dashboard from `/api/state`. `--once` prints one frame and exits.

[The dashboard](../../README.md#the-dashboard)

# Small text MMO engine

[![Docker Pulls](https://ghcr-badge.elias.eu.org/shield/killerboyyy777/Machine-Learning-mmo/machine-learning-mmo)](https://github.com/killerboyyy777/Machine-Learning-mmo/pkgs/container/machine-learning-mmo)
[![Tests](https://github.com/killerboyyy777/Machine-Learning-mmo/actions/workflows/tests.yml/badge.svg)](https://github.com/killerboyyy777/Machine-Learning-mmo/actions/workflows/tests.yml)
[![pip installs](https://img.shields.io/pypi/dm/small-text-mmo-engine?label=pip%20installs)](https://pypi.org/project/small-text-mmo-engine/)
[![GitHub downloads](https://img.shields.io/github/downloads/killerboyyy777/Machine-Learning-mmo/total?label=GitHub%20downloads)](https://github.com/killerboyyy777/Machine-Learning-mmo/releases)

A small, hackable text MMORPG engine. It needs Python 3.12 or newer; CI covers 3.12 and 3.14. Rooms, NPCs, items, loot, respawns, parties, a player market, instanced dungeons, and 1v1 and 2v2 arena matches all run over WebSocket with plain JSON messages. Because the protocol is just JSON, a human, a bot, and an LLM agent look identical to the server on the game port; GM control is a separate loopback-only surface.

The WebSocket JSON protocol is version 2. A client that sends a different `protocol_version` at login is not refused. The welcome event reports the mismatch in `version_mismatch` and the session continues, so older clients keep working.

The `market` reply includes `ge_coffer`, a versioned snapshot of the tax-funded item sink. Its gold comes only from a declared share of the market tax that overflows the 500g treasury reserve, never from the reserve itself. The coffer buys curated over-supplied listings up to a UTC daily quota, pays the seller, and deletes the item without counting as a player trade.

On top sits an ML stack: a Gym-style environment with (228 obs dims, 69 actions), linear and DQN agents with curiosity, scripted baselines, a 50-agent conductor, and deterministic evaluation.

> A human designs and leads this project. AI coding assistants wrote much of the implementation.

The full documentation lives in the [wiki](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki). [Home](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Home) maps the documentation structure, [Game-Systems](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Game-Systems) teaches the concepts, [Configuration](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Configuration) covers the server settings, and [Testing](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Testing) covers shipping. [Upgrade to 1.0](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Upgrade-to-1.0) covers the `version: 1` config envelope, the strict reader, and `--migrate-config`; [Upgrade to 2.0](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Upgrade-to-2.0) covers the breaking removals in the 2.0 line.

## Start here

| Mode | Quick start |
| --- | --- |
| Run the game server | [Run the server](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Getting-Started) |
| Train agents with the ML stack | [Train an agent](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/ML-Guide) |
| Run the conductor or a soak | [Run the conductor](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/ML-Guide) |
| Watch or drive the dashboard | [Use the dashboard](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Dashboard) |
| Write or run plugins | [Use plugins](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/ML-Guide) |

The [plugins README](plugins/README.md) is the agent plugin contract, and [CONTRIBUTING.md](CONTRIBUTING.md) covers the workflow.

## Install and run

```bash
pip install small-text-mmo-engine
small-text-mmo
```

Or from a checkout, `pip install -r requirements.txt` then `python src/server.py`. The dashboard is at http://localhost:8766/, and clients connect to ws://localhost:8765. The dashboard's HTTP API is described by `GET /api/openapi.json`, with read-only exports such as `GET /api/catalog`, `GET /api/whoami` and `GET /api/limits`.

## Ammo

A bow fires the best arrow in the family you carry, and one arrow is consumed per shot. `stats` lists every ammo variant, including variants with a zero count. The dashboard Players table and character tracker show only the variants a player carries. There is no ammo-select action.

The observation reports the selected arrow's effect through the `ammo_effect_none`, `ammo_effect_burn` and `ammo_effect_heal` flags. A checkpoint trained before those flags cannot load into the 228-input environment.

## Training contracts

PBT is opt-in: `soak.py --pbt` enrolls agents and reports one fitness per episode, and the default soak does not enroll or report fitness, so liveness and replay stay comparable.

## Deterministic replay

A live run does not control the command/tick interleaving, so two same-seed runs cannot be compared exactly. Replay mode fixes the interleaving: it records every command with the world tick it was dispatched on, then drives a fresh server one tick at a time under a logical clock, running each command at its recorded tick.

- Record: start the server with `TEXTMMO_REPLAY_RECORD=path`. Each dispatched game command, connection and disconnect becomes one JSONL trace row. A successful login also records a non-secret auth row, so a token-gated trace replays under the same gate without keeping the token.
- Play: start a fresh server (fresh `TEXTMMO_DATA_DIR`) with `TEXTMMO_REPLAY_PLAY=path`. `TEXTMMO_REPLAY_OUT` names the result JSON, which carries the per-tick digests and the final fingerprint.
- Score: `python src/ml/balance.py replay --trace path --repeats 2` runs the trace in two fresh servers and prints the same `determinism.same_seed.<seed>` check the balance gate uses. It exits nonzero when the fingerprints differ. In replay mode that check stays blocking even where the live profile records equality as an observation.

The replay fingerprint is the gate's simulation-only fingerprint: wall-clock gauges are stripped, so only simulation state decides equality. Replay is opt-in and off by default, and the live server path never reads the variables. The conductor replays recorded churn rows through `ChurnManager(replay=..., seed=...)`: agent ids, types and goal weights come from the trace, and each lifetime draw uses a per-agent stream instead of the shared global one.

## Docker

```bash
docker compose up                  # server + dashboard + 4 scripted bots
docker compose --profile soak up soak        # one-shot conductor soak
docker compose --profile torch up --build    # torch farm (builds CPU torch)
```

The soak service shares the server's network namespace (`network_mode: service:server`) and snapshots tables over loopback at `ws://127.0.0.1:8767`, which passes the server's loopback-only GM gate. Port 8767 stays unpublished, because GM has no authentication.

The dashboard binds loopback by default. Set `TEXTMMO_HTTP_HOST=0.0.0.0` or pass `--http-host 0.0.0.0` to expose it, and keep that off a network you do not trust.

Images are published to GitHub Container Registry:

```bash
docker run --detach --publish 8765:8765 --publish 8766:8766 \
  --env TEXTMMO_GM_SEED=700 \
  --env TEXTMMO_HTTP_HOST=0.0.0.0 \
  ghcr.io/killerboyyy777/machine-learning-mmo:edge
```

Version tags also attach a standalone bundle per platform to the [latest release](https://github.com/killerboyyy777/Machine-Learning-mmo/releases/latest). [Testing](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Testing) covers the release workflow, the tag checks and the bundle builds.

## Community

- [Contributing guide](CONTRIBUTING.md) covers the workflow for non-coders and researchers, protocol-stability rules, releases, and labels and milestones.
- [Code of Conduct](CODE_OF_CONDUCT.md) is Contributor Covenant v2.1.
- [Security policy](SECURITY.md) explains how to report vulnerabilities privately, never in a public issue.

## Support

The useful contribution here is not money. It is an issue with a reproduction, an agent run that hits something the tests miss, or a pull request that improves the code. Nothing else is expected.

If you want to send something anyway, these addresses are the only channel. They are tips, not a product. There is no paid tier, no priority support, and no promise attached.

```text
BTC  bc1qmkv939k2wqsej657cxj25ppwqdh65y2umnv3gg
LTC  ltc1qjr49nr028mcajlt7prmmnqnjh0552qjj90zdq4
XMR  82oJRDdiSWWbem3HiYx7ZdDdiPkYQAW4LaGNHpNcJ9DCendQ3XcxHNYQiRMtfghYtSMmARPGqKe2ddSrhtjviTraEyGwgZ2
```

Crypto transfers are irreversible. Send only what you are content to part with, and do not send from an exchange that may freeze the withdrawal.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE). Vendored third-party components are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

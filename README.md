# Small text MMO engine

[![Docker Pulls](https://ghcr-badge.elias.eu.org/shield/killerboyyy777/Machine-Learning-mmo/machine-learning-mmo)](https://github.com/killerboyyy777/Machine-Learning-mmo/pkgs/container/machine-learning-mmo)
[![Tests](https://github.com/killerboyyy777/Machine-Learning-mmo/actions/workflows/tests.yml/badge.svg)](https://github.com/killerboyyy777/Machine-Learning-mmo/actions/workflows/tests.yml)
[![pip installs](https://img.shields.io/pypi/dm/small-text-mmo-engine?label=pip%20installs)](https://pypi.org/project/small-text-mmo-engine/)
[![GitHub downloads](https://img.shields.io/github/downloads/killerboyyy777/Machine-Learning-mmo/total?label=GitHub%20downloads)](https://github.com/killerboyyy777/Machine-Learning-mmo/releases)

A small, hackable text MMORPG engine. It needs Python 3.12 or newer; CI covers 3.12 and 3.14. Rooms, NPCs, items, loot, respawns, parties, a player market, instanced dungeons, and 1v1 and 2v2 arena matches all run over WebSocket with plain JSON messages. Because the protocol is just JSON, a human, a bot, and an LLM agent look identical to the server on the game port; GM control is a separate loopback-only surface.

On top sits an ML stack: a Gym-style environment with (228 obs dims, 69 actions), linear and DQN agents with curiosity, scripted baselines, a 50-agent conductor, and deterministic evaluation. Population-based training (PBT) is opt-in. `soak.py --pbt` enrolls agents, reports one fitness per episode, and runs exploit/explore rounds. The default soak does not enroll or report fitness, so liveness and replay stay comparable.

> A human designs and leads this project. AI coding assistants wrote much of the implementation.

## Start here

Pick the mode you came for. Each quick start ends with working code.

| Mode | Quick start |
| --- | --- |
| Run the game server | [Run the server](docs/quickstart/server.md) |
| Train agents with the ML stack | [Train an agent](docs/quickstart/training.md) |
| Run the conductor or a soak | [Run the conductor](docs/quickstart/conductor.md) |
| Watch or drive the dashboard | [Use the dashboard](docs/quickstart/dashboard.md) |
| Write or run plugins | [Use plugins](docs/quickstart/plugins.md) |

The concept sections below are Learn: each teaches one concept, in the order they build on each other. The operational sections near the end cover configuration, packaging, and project history. The [docs index](docs/README.md) maps the task recipes in [docs/guides](docs/guides/) and the Reference in [docs/reference](docs/reference/), which has one entry per public export. [GLOSSARY.md](GLOSSARY.md) fixes the terms.

## Rooms

The world is a graph of rooms, defined in `src/world.json`. Each room has an id, a name, exits, and flags such as `wild` or `shelter`. The world in this repository holds 43 rooms in the map. NPCs, ground items, gather nodes, merchants, and players all live in a room, and most commands act only on what shares the room: `take`, `attack`, `buy`, `gather`, `heal`.

`world.json` also defines NPCs, items, recipes, companions, gather nodes, regions, and the start room. Edit it and restart the server to load changes. Validation at load (`validate_world`) rejects inconsistent content, such as a gather node that yields a fighter-only material.

## The tick

The server is one asyncio process, and the world advances in ticks. The NPC loop runs every 3 seconds (`NPC_TICK_SECONDS`): it moves NPCs, respawns them and their gather nodes, applies burn and buff ticks, and drives the other timed world rules. Craft jobs count ticks. Bank interest pays on a world tick. A fire arrow burns for two world ticks.

The simulation advances in steps, not wall-clock time, so a fingerprint of simulation state is comparable across runs.

## The protocol

A client sends a JSON object with a `cmd` field, and the server replies with typed events that carry a `type` field. It is not JSON-RPC. The protocol is the contract between the server and every client, so a change to a command, event, or observation shape is a breaking change.

The server speaks protocol version 2 (`PROTOCOL_VERSION = 2`). Login carries the client version, and a client that sends a different one is refused with a message naming the server's version.

| Port | Surface | Exposure |
| --- | --- | --- |
| 8765 | game WebSocket | `--host`, all interfaces by default |
| 8766 | dashboard HTTP | `--http-host`, loopback by default |
| 8767 | GM stream | loopback-only gate, no auth |

The GM stream has no authentication, so the loopback gate is the boundary. Keep port 8767 unpublished. [SECURITY.md](SECURITY.md) covers the exposure model.

The `claim` channel is part of the protocol. `intel log` records what the server observed, while `claim send` records a player's unverified statement about a route, price, or loot. Neither sender nor reader gains a bonus from a claim. Only guild members can send claims, and the fee is sunk to the treasury. The `claim` command takes `send`, `query`, and `outcome`, with `query` as the default. Successful replies are `claim` messages: `send` carries `id` and `cost`, `query` carries `room`, `kind`, `subject`, `count`, and `rows` of unverified claims, and `outcome` carries `source` and the caller's `score` for that source. Bad requests and a disabled channel get an `error` message.

## Actions and observations

An action is an integer index into `ACTIONS`, which has 69 entries: movement, `attack`, `take`, `rest`, `look`, `buy`, `sell`, `equip`, `use`, `craft`, `gather`, `heal`, market and commission commands, quest commands, and the rest. `valid_action_mask()` returns 1 or 0 per action, and a policy must pick an allowed one.

An observation is a flat vector of 228 floats (`OBS_SIZE`): a room one-hot, an exit mask, NPC and item presence, and scalars such as HP fraction, gold, score, level progress, and market values.

[`TextMMOEnv`](docs/reference/env.md#textmmoenv) wraps the protocol as a Gym-style environment. `reset()` connects a character and returns an observation. `step(action_idx)` sends one action and returns `(obs, reward, done, info)`. The reward follows `--reward-mode` (`score`, `xp`, or `econ`) or a reward formula. The env also reports a reward vector over seven goal axes (`GOAL_AXES`: score, xp, gold, inv, social, quest, novelty), which goal-conditioned training consumes.

The [`TextMMOEnv`](docs/reference/env.md#textmmoenv) entry lists its methods. The module docstring of `src/ml/ml_env.py` holds the full action and observation contract.

## Agents

An agent is a policy that reads observations and returns actions. The server treats every client the same, so a human at a terminal, a scripted bot, a linear Q learner, a DQN, and an LLM agent share one interface. What differs is how the policy is built and trained.

Four agent types exist ([`KNOWN_AGENT_TYPES`](docs/reference/plugins.md#known_agent_types)): `linear`, `scripted`, `torch`, and `custom`. A linear agent is a linear-Q checkpoint with epsilon-greedy exploration. A scripted agent is a behavior-tree baseline with no learning. A torch agent is a DQN checkpoint, with optional curiosity and goal conditioning. A custom agent is anything a drop-in plugin defines.

Training follows the usual loop: connect, observe, choose an epsilon-greedy action among the valid ones, step, learn, and checkpoint on an interval. [Checkpoints](#checkpoints) records what a saved policy carries.

### Drop-in agent plugins

The conductor loads custom agents from Python files in the top-level `plugins/` directory. Each file registers an [`AgentPlugin`](docs/reference/plugins.md#agentplugin) subclass with a unique ASCII name, an `agent_type` of `linear`, `scripted`, `torch`, or `custom`, a typed `config_schema()`, and an `act()` policy. Admission refuses invalid manifests and reports the reason without discarding other valid plugins. The [plugin guide](plugins/README.md) has the full contract and a runnable example.

Start a conductor with a plugin slot. The directory defaults to `<repo>/plugins`; override it with `--plugin-dir`.

```bash
python3 src/ml/conductor/soak.py --agents 4 --slot hello:speed=5
```

A plugin may also implement the optional episode, reward, learning, and checkpoint hooks described in the plugin guide. Plugins run inside the conductor process. Admission validates a plugin before use, but it is not a security sandbox. A blocking or failing policy can still affect the run: with `--policy-timeout` set, a hung call is abandoned on a daemon worker, so it cannot hold the process open at shutdown, though the call itself keeps running until the process exits.

## The dashboard

The dashboard is a static HTML page, `src/dashboard.html`, served on port 8766. It polls `GET /api/state` and renders 14 tabs: Overview, World, Players, Market, Dungeons, Arena, Agents, Plugins, Quests, Crafting, Guilds, Config, Runs, and GM. It has no build step and loads no CDN.

The HTTP surface on port 8766:

- `/api/state` returns the full snapshot.
- `/health` reports liveness.
- `/api/arena/<match_id>` returns one live match and 404 once it ends.
- `/api/runs`, `/api/trainers`, `/api/train/status`, `/api/agents/status`, and `/api/plugins` feed the run and trainer views.
- `/api/config`, `/api/train/start`, `/api/train/stop`, and `/api/agents/stop` are write gates. They refuse non-loopback peers, a non-loopback `Origin`, and bodies that are not `application/json`.
- `/api/activity/stream` publishes the command log, refuses non-loopback peers, and caps each peer at four slots.
- `/metrics` serves Prometheus text when enabled; [Observability](#observability) covers it.

The dashboard's reads have no auth. [SECURITY.md](SECURITY.md) covers the exposure model, and [Configuration](#configuration) lists the bind variables.

`python -m tui` mirrors the same tabs in a terminal over `/api/state`, so operating the server needs no browser.

## Save files and backups

The server keeps durable state in JSON files in `TEXTMMO_DATA_DIR`, which defaults to the directory you start the server from. A pip-installed server therefore writes state to a user-writable directory, never into `site-packages`. Set `TEXTMMO_DATA_DIR` to keep runs in separate directories. Saves go through a temporary file, and most files rotate the previous copy to a `.1` name first, so a crash mid-write cannot leave a truncated file.

| File | Holds | If you delete it |
| --- | --- | --- |
| `scores.json` | Short-lived per-player scores, flushed every five seconds and evicted on a TTL. | Player score entries reset; the next start begins with an empty table. |
| `arena.json` | Arena ratings, recent match history, and the clamp count. | The ladder, history, and clamps reset to empty. |
| `guilds.json` | Guilds, their vaults, and pending transfer offers with their rolling caps. | Guilds, vault balances and pending offers are lost. |
| `market.json` | Open sell orders and escrowed standing bids. | Listed items and bid escrow are lost; restore the file or its `.1` backup. |
| `commissions.json` | Open and recent bounties with their prepaid escrow. | Bounties and their escrow are lost; restore the file or its `.1` backup. |
| `companions.json` | Player companions. | Companion progress is lost; restore the file or its `.1` backup. |
| `breeding_journal.json` | Pending and recent breeding transactions with their debit, treasury and offspring delta. | Recovery of a split debit and offspring write is lost; completed breeds keep their saved state. |
| `intel.json` | Bot-cadence intel rows. | Intel history is lost. |
| `claims.json` | Unverified claim rows and their id counter, written when a claim is sent. | Claims and the counter are lost; the next claim starts at id 1. |
| `trust.json` | Honest and total counts recorded by `claim outcome`, keyed by receiver and source, and the claim ids each receiver already reported. | Trust history is lost; a receiver can report an old claim again. |
| `freight.json` | Freight contracts and the contract counter. | Freight state is lost. |

`world.json` and `server_config.json` are inputs you edit, not saved state.

The rotated backups are safe to delete only while their primary file is present and valid: `scores.json.1`, `scores.json.2`, and `scores.json.3` are its three generations, while `companions.json`, `guilds.json`, `market.json`, `commissions.json`, `intel.json`, `claims.json`, `trust.json`, `freight.json`, and `arena.json` keep one `.1` copy each. A missing or unreadable primary falls back to a backup with a warning; a file written by a newer version is left on disk but not loaded. If both the primary and its backups are gone, that state is lost permanently.

<details>
<summary>What the loaders do with damaged or old files</summary>

Market and commission rows that fail validation are dropped with a warning, and their escrow is banked to the owner for the next login. An unknown version loads empty without blocking later saves. `scores.json` carries a `version` field and a `scores` object; an unversioned file is read as version 1, invalid entries are skipped with a warning instead of breaking login, and a foreign version is left untouched and blocks later saves until it is moved away. Companions loaded with an out-of-range level are clamped to 1-10, and rows with non-finite XP or timestamps are dropped.

</details>

## Checkpoints

A checkpoint is a saved policy, not world state. Every save embeds provenance through [`checkpoint_version()`](docs/reference/ml.md#checkpoint_version): the git SHA, a config hash over `server_config.json` and `ml_config.json`, the canonical `world.json` hash, the observation and action dimensions, and a timestamp. The world hash is a separate field, so checkpoints saved before it existed keep their old config hash and are treated as world-compatible. Changing rooms, NPCs, items, or recipes changes the world hash and marks older checkpoints as world drift.

Loaders enforce the dimensions structurally, so a checkpoint trained against a different observation or action size is refused, and an agent retrains after an observation change. Goal-conditioned training with HER widens the policy input, so a checkpoint saved without it is refused on load.

## The registry

The registry is the conductor's pool of agents, implemented by [`Registry`](docs/reference/conductor.md#registry) and [`AgentEntry`](docs/reference/conductor.md#agententry) in `src/ml/conductor/registry.py`. Each entry tracks an agent id, its type, its branch (`stable` or `experimental`), its character name, its checkpoint path, its lineage and parent, its episode count, its total reward, its goal, and whether it is alive. Entries are read-only values: callers change them through `RegistryBackend` transitions such as `mark_dead` and `set_agent_type`, never by writing fields.

The two branches per agent type let a run keep a known-good policy and a training policy at once. Holdout episodes alternate between them, and the experimental branch is promoted when it outperforms stable over a window.

The registry persists under the run's base directory and resumes by default. The reset ladder chooses how much to forget before a run: `none` resumes as-is, `lineage` forgets ancestry, `cell` also forgets learned weights, and `all` starts fresh. In-memory history and lineage views are capped at 512 entries so a long soak cannot pin every id it has seen. An opt-in Redis backend stores the registry for runs that share it.

## The conductor

The conductor orchestrates many agents against one live server. It owns the agent lifecycle: startup waves, episode ends, crash recovery, policy timeouts, checkpoint reloads, and [PBT](#pbt) rounds. Its pieces are the [registry](#the-registry), a supervisor that isolates each agent task, a churn model for arrivals and lifetimes, a mixer that reallocates agents across dungeon cells, metrics, and the PBT manager.

The conductor runs 50 agents by default. [`Conductor(pbt={})`](docs/reference/conductor.md#conductor) enables PBT for custom experiments, and `src/ml/conductor/soak.py` is the CLI that drives a conductor run. [Soak](#soak) covers that CLI.

## Soak

A soak is a long conductor run that proves the server and the agent population stay alive under load. The CLI is `src/ml/conductor/soak.py`:

```bash
python3 src/ml/conductor/soak.py --agents 50 --duration 3600
```

The defaults are 50 agents, a one-hour duration, and `--min-agents 40`. The run writes `soak_report.json` and a status JSONL under `--base-dir` (default `soak_run`), and it can also write telemetry, a structured event log, and per-agent transcripts when asked. Resume is on by default; `--no-resume` starts empty, and `--reset all` wipes first.

The `--min-agents` gate is honest: fewer agents alive at the end is a failure, not a warning. Soak runs are also where churn parameters matter: `--arrivals` and `--lifetime` shape how many agents arrive and how long they last, and the defaults hold the cap with headroom for churn dips.

The Docker compose stack can run a soak for you: the `soak` profile starts a one-shot conductor, and [Docker](#docker) has the command. That service shares the server's network namespace (`network_mode: service:server`) and snapshots tables over loopback at `ws://127.0.0.1:8767`, which passes the server's loopback-only GM gate. Port 8767 is not published to the host, and GM has no authentication, so leave it that way; publishing it does not bypass the gate (see [SECURITY.md](SECURITY.md)).

## PBT

Population-based training treats the agent pool as a population under selection. Each agent's episode reports one fitness number. After a round, the exploit step copies the best weights over the worst agents, and the explore step perturbs their hyperparameters. Selection therefore improves both the policy and its settings.

`python3 src/ml/conductor/soak.py --pbt` enrolls agents, reports one fitness per episode, and emits exploit and reload events in the metrics and structured logs. The [PBT manager entry](docs/reference/conductor.md#pbtmanager) covers the class.

## Crafting economy

Common inputs come from gathering nodes in rooms without the wild flag. An herb node in the Adventurers Guild hall and a berry patch on Artisan Row yield healing herbs and mountain berries for characters that avoid combat. These feed recipes such as blood arrows, field rations, and fortitude tonics, though some recipes still need combat inputs such as rat tails. Each node yields one or two units and respawns on a 45 second timer, and a mule companion adds one more unit. Harvested units settle at the quarter buyback, so the nodes add no gold at the merchant.

Fighter materials come only from NPC loot tables. Rat tails, wolf pelts, treant bark, troll hides, ectoplasm, serpent scales, warden trophies, glacier cores, and abyssal hearts never appear on a gather node. World validation rejects a node that yields one of them.

Crafting records total crafts, a count per recipe and per tier, the recipes a character discovered, and the running net material value of each result. Score and XP scale with recipe tier, and the first craft of a recipe pays a one-time bonus. These counters live in `scores.json` with the rest of the score entry. The command, stats event, and dashboard snapshot shapes are unchanged.

Units you actually harvest at a gathering node sell to merchants for a quarter of their static value (at least 1 gold). The same item id looted from an NPC, picked up off the ground, bought, or crafted still sells for full value.

## Bank

Gold stays in the purse until a character deposits it in Town Square or the Market. `bank balance` reports both balances anywhere. `bank deposit` and `bank withdraw` take a positive whole `gold` amount and work only in those two rooms. Each command returns a `bank` event with `action`, `amount`, `purse`, and `bank`, and `stats` adds a `bank` field.

Death hits only the purse, which drops 40 percent as a floor pile and sinks 10 percent. Banked gold is untouched, though it still raises the score penalty for a death. Rest, heal, and shop fees come from the purse, so a character with an empty purse must withdraw before buying. Gold that arrives while a character is offline, including bid refunds, commission refunds, and GM grants, lands in the bank. Older `scores.json` entries without a bank field start at zero.

Interest pays on a world tick. Each tranche pays its rate on up to `BANK_INTEREST_TRANCHE_SIZE` gold, rates come from `BANK_INTEREST_RATES`, and `BANK_INTEREST_CAP` limits the payout. Gold past the last rate earns nothing. `BANK_INTEREST_SOURCE` defaults to 0, which pays only from available treasury gold and leaves the treasury at or above zero. Set it to 1 to mint the payout. That option stays off by default because it creates new gold. The dashboard Market tab shows bank totals, and the GM stream carries `bank_interest` and `bank_change` events.

The ML environment reads banked gold from `stats` into the `bank_norm` observation and exposes `bank_deposit` and `bank_withdraw`. The mask checks the bank rooms, a purse reserve for fees, and the bank balance.

## Ammo

A bow fires the best arrow in the ammo family you carry: Arrow (+0), Iron Arrow (+1), Steel Arrow (+2), Fire Arrow (+3), or Blood Arrow (+4). One arrow is consumed per shot, and the best variant in the family wins regardless of the order you hold them.

Fire Arrows set the target ablaze for two world ticks, chipping 2 HP per tick. The burn cannot land the killing blow, so loot, gold, and credit stay with direct shots. Blood Arrows restore 2 HP to the shooter on each hit, capped at maximum HP. Both effects ride on top of the flat bonus and are crafted with the `fire_arrows` and `blood_arrows` recipes.

`stats` lists every ammo variant, including variants with a zero count. The dashboard Players table and character tracker show only the variants a player carries. The server picks the best arrow in the worn weapon's ammo family on each shot. There is no ammo-select action. This auto-select is a fixed design constraint.

The ML observation's `ammo_best_norm` reports that arrow's bonus scaled by the family maximum (4), so it stays in [0, 1] as variants are added. The `ammo_effect_none`, `ammo_effect_burn`, and `ammo_effect_heal` flags report the selected arrow's `ammo_effect` kind from world data. A burn load and a heal load with the same bonus produce different observations. With a sword equipped, or no weapon at all, the bonus is 0 and the none flag is 1 even when arrows are carried. That matches the server's damage gating.

The effect flags add three dimensions, from 225 to 228. A checkpoint trained with 225 inputs cannot load into the 228-input environment, so agents must retrain.

## Companions

Adopt a wolf, mule, or sheep companion, then summon it. Companions earn a share of your XP and level up to 10; the [wiki](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki) has the details. The `stats` command returns a read-only companion sheet with `name, species, level, hp, max_hp, attack, defense, passive, script_state`. The dashboard Agents tab and the TUI Agents panel show the same fields. DroneLang scripts drive companion actions through `companion script set|show|clear`.

`companion breed <player>` sends an offer. It charges nobody and creates no offspring until the target opts in. The target accepts with `companion breed_accept <offer id>` and declines with `companion breed_decline <offer id>`. The sender withdraws with `companion breed_cancel <offer id>`. Offers expire after 60 seconds, the queue holds 32, and a target can hold four. Acceptance rechecks both players online in the same room, both pets awake above 60% health, passive traits within 0.25 of each other, both balances, and both pet caps. Only acceptance debits both owners, credits the treasury, and adds the offspring to the sender's stable. The weaker pet costs more. The offspring blends passive traits with a bounded mutation and inherits drifted caps.

A versioned journal in `breeding_journal.json` records the debit, treasury credit, and offspring delta before either save; startup replays a pending entry so a restart cannot keep one side. Pending entries are never dropped. A new breed is refused while 16 entries are pending. A state file written by an unsupported version stays untouched on disk, and its entry waits for a restart that can read it. Traits and caps stay in the companion file and never enter agent observations.

## Guilds

Found and run a guild at the Adventurers Guild hall. A guild has a shared vault, three ranks (member, officer, leader), a configurable permission table, and a 500-entry audit log. `guild transfer` proposes gold to another guild and `guild accept` completes it. Nothing is escrowed, and the server re-checks the sending vault when the offer is accepted. Either side can close a proposal early. The receiver runs `guild decline` (leader or officer) and the sender runs `guild cancel`. Both write terminal audit rows on each side and notify the other guild.

An offer costs the target an audit row whether or not anyone accepts it. Both the queue and the day are bounded: three offers waiting with one guild, twenty in total, an hour to answer, and per target ten received from any one sender and twenty from everyone combined in a rolling day. Declining frees the queue, not the day. Pending offers and the rolling caps are stored in `guilds.json` and survive a restart. The [wiki](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki) covers the vault, rank, and withdrawal rules.

## Arena

`arena enter` queues a session for a 1v1 match, and `arena enter 2v2` queues for two-a-side. `arena status` reports the queue, the match id, the round, and both team rosters. `arena leave` forfeits. A table pairs as soon as enough live sessions are queued. A session that disconnects forfeits and frees its opponents at once.

A match lives in its own instanced room named `a_<match_id>`. That room is not a key in `ROOMS`, so the world map, its NPCs, the ML action space, and `/api/state` never see it. Rounds last 90 seconds, first to two rounds wins, and a timed-out round is scored on remaining HP. Attacking a player resolves only inside a fighting match, with the same weapon roll and armour reduction as an NPC hit. Outside a match the target is still "not here".

A match moves no value. A downed fighter loses no gold, items, or gear, does not enter the death log, and does not count toward the civilian or wild death counters. Gathering, trading, crafting, quests, healing, item use, and equipment changes are refused during a match.

The room view for an arena room carries an `arena` block with `match_id, team_size, state, round, rounds_to_win, scores, teams, hp`. `arena status` replies with a `{"type": "arena"}` event carrying the same shape plus the player's own team, rating, rank, match count, and whether that standing is still provisional.

### Ratings

Winning or losing a match moves rating on a zero-sum Elo ladder. The server computes one delta from each side's mean rating and makes the other its negation, so a match never mints rating. A draw splits the expectation and counts as a draw, not as a win for whichever side gained rating. Rating starts at 1000 and never drops below 100. The clamp is the one place the sum stops balancing, so `arena.json` counts clamps in `rating_clamps` instead of hiding them.

The ladder is durable, so it does not live in `scores.json`, which evicts entries on a TTL. `arena.json` holds the ratings, a 200-row match history, and the clamp count, written atomically with a `.1` generation. A corrupt or future-versioned file loads as an empty ladder with a warning instead of stopping the server. A forfeit or disconnect is a loss with the ordinary delta, so leaving is never cheaper than losing.

A player with fewer than five completed matches is provisional. Their rating still moves and still shows, but every provisional row sorts below every established one, so one lucky first win cannot outrank a season of wins. The `min_matches` field in the payloads below gives the count needed.

`arena ladder` returns `{"type": "arena_ladder", "ladder", "ladder_size", "ranked_size", "min_matches", "you"}`. `/api/state` carries an additive `arena` block with `queues`, `live`, `ladder`, `ladder_size`, `ranked_size`, `provisional_size`, `min_matches`, `recent`, `rating_clamps`, and `tournaments` for the dashboard. The `tournaments` block is the read-only bracket and standings view described under [Modes and tournaments](#modes-and-tournaments). Provisional ladder rows carry `"provisional": true`. The `you` object carries `rank` (null while unrated) next to `rating`, `matches`, and `provisional`.

### Watching

`arena watch <match_id>` attaches a session to a live match read-only. `arena unwatch` or `arena leave` detaches. A watcher is not in the match roster, so no seating, scoring, or HP path can see it. Every command but `arena` and `help` is refused while watching. The match id is the one in `arena status` or the dashboard's live list.

A watcher receives the score line and the combat lines as they happen, plus a `{"type": "arena_view"}` event on attach. That event carries the match id, team size, state, round, scores, both teams with name, HP and rating, and the last twelve match events. It deliberately carries no room id, exits, items, gold, or inventories, so a spectator cannot read anything a fighter holds. When the match ends the watcher gets `{"type": "arena_end"}` with the winner and final score, and its own state is cleared. An audience is capped at eight sessions per match.

HTTP clients get the same view. `/api/state` carries the lists, and `GET /api/arena/<match_id>` returns one live match in the `arena_view` shape, or 404 once it has ended. Both come from the builder the socket path uses, so the dashboard panel and a connected client cannot disagree.

The dashboard Arena tab renders live matches, the ladder, tournament standings and brackets, and recent results. Its follow box polls the per-match endpoint every two seconds. The terminal UI mirrors it as the sixth tab over the same snapshot block.

### Scripted arena agents

The conductor's opt-in `arena` scripted role queues eligible agents for 2v2 matches and fights with the normal attack action. An agent queues only when it has at least 80% HP and is idle in a non-hostile, non-dungeon room. It stays queued while waiting, leaves if it loses that eligibility, and abandons a queue when the wait exceeds 120 agent selections. While fighting it attacks when possible and otherwise uses its normal idle fallback of `rest` or `look`. The role sends ordinary arena commands through the pending-command channel and adds no environment actions or observation fields.

Run four agents with the role using the conductor's repeatable slot option.

```bash
python3 src/ml/conductor/soak.py --agents 4 --slot arena
```

## Modes and tournaments

A mode is a ruleset layered on the engine, and the mode seam is the extension point. The engine owns transport, the world simulation, and persistence; a mode owns lifecycle hooks, spawn placement, and its own scoring. [`BaseMode`](docs/reference/modes.md#basemode) defines the hooks: login, respawn, tick, kill scoring, death cost, and kill and death side effects. Every hook passes through by default, so the open world is the base mode.

A mode never mutates engine state directly. It gets a [`ModeContext`](docs/reference/modes.md#modecontext) with a read-only view of the world and a private ledger keyed by mode name, so an experimental ruleset cannot pollute the main leaderboard or another mode's scores. A hook that raises is logged and the engine carries on as if it had returned its default, so a mode cannot break another player's tick.

Modes register under a name and are selected per server with `--mode` or `TEXTMMO_MODE`, with `--mode-config` pointing at a JSON file of `{mode: {knob: value}}` overrides. An unknown name fails at startup. [Arena](#arena) is the built-in mode.

Tournaments sit above the league book and the arena ladder as a record layer, not a second ladder. `src/ml/league.py` owns the ML-side rating store, `LeagueBook`: ratings, standings, bout recording, and season rotation share its row schema with the arena ladder. `src/ml/modes/tournament.py` owns brackets and match history in a versioned state file, `arena_tournaments.json`, which nests one league record, while the server keeps the authoritative arena ratings in its own file. Pairings use a private seeded RNG, so scheduling a tournament cannot shift combat or spawn rolls.

The server reads `arena_tournaments.json` and publishes it in the `/api/state` arena block as a read-only view: the current season and standings, the latest brackets and the closed season summaries. The view never writes the file or `arena.json`, never starts a match and never changes a rating, so totals stay conserved and a closed season stays as it was recorded. A missing or corrupt file reads as an empty view, and a version 1 file is migrated in memory only. The dashboard Arena tab and the TUI render the same block.

## Balance measurement

`src/ml/balance.py` runs a mixed-agent profile against a live server. It samples `/api/state` and the loopback GM stream, scores a scenario matrix against explicit thresholds, writes a report, and exits nonzero when a check fails.

```bash
python3 src/ml/balance.py matrix                 # scenarios, profiles, skips
TEXTMMO_GM_SEED=700 python3 src/server.py &     # fresh world
python3 src/ml/balance.py run --profile smoke   # 10 min, 10 agents
python3 src/ml/balance.py run --profile gate    # 4h x 20 agents x seeds 700/701/702
python3 src/ml/balance.py baseline --seed 700 --commit "$(git rev-parse --short HEAD)" \
  --out balance/baseline-08f7453.json
```

Every later run is compared with the stored v0.10.0 baseline.

```bash
python3 src/ml/balance.py evaluate --measurements balance/measurements-smoke-700.json \
  --baseline balance/baseline-08f7453.json
```

The gate profile also runs the arena probe. It queues four fresh fighters for two 2v2 matches and checks that both matches complete, rating deltas are conserved, gold and item totals stay unchanged, the civilian and wild death counters do not move, and repeating the probe produces the same fingerprint. An unavailable arena command or a failed probe is a blocking coverage failure, not a passing skip.

Thresholds live in `DEFAULT_THRESHOLDS`. `--thresholds FILE` deep-merges a JSON override without editing code. The release gate requires measured coverage for economy, combat, craft, acquisition (#532), guilds (#588), arena (#656), market, liveness, and NPC AI v2 (#536). A missing probe or telemetry for any required scenario is a blocking failure, not a passing skip. The `progression` and `party` scenarios are observational because the server does not expose every metric needed to threshold them. Item and gold conservation and companion damage share are blocking checks.

## Generalist doctrine pilot

`src/ml/generalist.py` supplies a generalist whose TRAINING reward is one signal summed across four archetype rewards, plus purist specialists trained on one archetype each. Registering the plugins is an explicit opt-in; the module has no runtime, gate, or reward-default hook. Its same-frame curves and pilot report are informational and never gate a run.

Training reward is not an evaluation score. Because the generalist reward adds all four archetype rewards while a purist uses one, comparing those sums head-to-head makes the generalist lead whenever several axes are positive, even though no generalist policy acted or learned. `same_frame_curve` records those same-frame training-reward curves only; it cannot by itself establish that a generalist outperforms a purist.

`pilot_report` makes the distinction explicit. With `objective` set, its curves are cumulative outcomes on one common objective from separate per-policy trajectories on matched seeds and frames, and a positive lead is a genuine outcome difference. Without `objective`, curves are treated as training rewards and the generalist is reduced to a weighted average across its active archetypes, so summing more axes cannot manufacture a lead and the verdict stays inconclusive. Curves of unequal length are rejected as `misaligned_data` instead of being compared over a common prefix.

The same-frame training-reward comparison is provisional: it carries no honest performance claim. Before v0.19 either confirm a lead that survives this normalization on a common objective, or drop the claim that the pilot compares generalist and purist performance.

## Observability

Three measurement surfaces exist, all off by default. A normal server or soak run writes none of them.

- **`/metrics`.** The dashboard port serves Prometheus text with aggregate gauges only, such as players online, live connections, rooms, living NPCs, and market trades. No per-player data is exposed. Set `TEXTMMO_METRICS=1` or pass `--metrics` to `src/server.py` to enable the route. A Prometheus instance on another machine also needs the dashboard exposed with `TEXTMMO_HTTP_HOST=0.0.0.0` or `--http-host 0.0.0.0`. Both settings are needed for LAN scraping.
- **Conductor telemetry.** `src/ml/conductor/soak.py` writes `telemetry.jsonl` and a summary `telemetry.json` in the run directory. Enable it with `TEXTMMO_TELEMETRY=1` or `--telemetry-dir DIR`. This is a conductor feature, not a server feature.
- **Structured event log.** The conductor can append `structured.jsonl` records for episodes and run events. Enable it with `TEXTMMO_STRUCTURED_LOG=1` or `--structured-log-dir DIR`.

Recorded agent steps can be replayed offline. `src/ml/replay.py` reads the JSONL written by the transcript writer, emits the steps in timeline order at their recorded wall clock, and writes an artifact with a fingerprint of the full trace. Use `--fast` to skip the waits. Playback is informational and never feeds a ranking signal. `src/ml/equal_cost.py` scores two or more agents on one recorded trajectory at equal recorded wall clock, with a fixed cost manifest and a bounded fixture; see [Compare agents at equal cost](docs/guides/equal-cost-replay.md).

```bash
PYTHONPATH=src python3 -m ml.replay transcript.jsonl --fast --out replay-artifact.json
```

CI covers the other surfaces with `tests/test_metrics_route.py`, `tests/test_telemetry.py`, and `tests/test_structured_log.py`. Playback has its own suite in `tests/test_replay.py`.

## Configuration

Environment variables are read at startup. A boolean option is enabled by `1`, `true`, `yes`, or `on` (case-insensitive); unset or any other value leaves it off.

| Variable | Default | Effect |
| --- | --- | --- |
| `TEXTMMO_GM_SEED` | `0` | World RNG seed and starting GM treasury. Set it for reproducible runs and the live tests. |
| `TEXTMMO_DATA_DIR` | current directory | Directory for mutable state files and their backups (`scores.json`, `arena.json`, `guilds.json`, `freight.json`, `companions.json`, `breeding_journal.json`, `intel.json`, `claims.json`, `trust.json`, `market.json`, `commissions.json`). Bundled inputs (`world.json`, `server_config.json`, `ml/ml_config.json`) stay with the installed package. |
| `TEXTMMO_CLAIMS` | off | Enable the unverified claim channel. Guild members can then send claims for a sunk fee of 5 percent of the stated worth, at least 1 gold. The [protocol](#the-protocol) section explains the channel. Verified `intel` is unaffected. |
| `TEXTMMO_GM_HOST` | `127.0.0.1` | Bind address for the GM stream on port 8767. That stream has no auth, so `0.0.0.0` opts into Docker-network reachability only; keep the port unpublished (see [SECURITY.md](SECURITY.md)). |
| `TEXTMMO_HTTP_HOST` | `127.0.0.1` | Bind address for the dashboard on port 8766. The dashboard has no auth, so `0.0.0.0` opts into LAN exposure. Passing `--http-host` to `src/server.py` does the same (see [SECURITY.md](SECURITY.md)). |
| `TEXTMMO_REQUIRE_TOKEN` | off | Security-sensitive: require a login token for every account. Unset leaves the server-wide gate off, but a name with existing progress still needs a token. |
| `TEXTMMO_ALLOW_LEGACY_TOKEN_CLAIM` | off | Security-sensitive: let an account with no stored token hash claim a token at login. Off by default; only a server that never issued tokens should enable it. |
| `TEXTMMO_MAX_CONNECTIONS` | `1000` | Cap on total connections. |
| `TEXTMMO_MAX_ROOM_PLAYERS` | `12` | Cap on players per room. |
| `TEXTMMO_OUTBOUND_QUEUE` | `64` | Cap on the outbound queue. |
| `TEXTMMO_VERBOSE` | off | Print extra server logs and full tracebacks for handler errors. |
| `TEXTMMO_LOG_FILE` | unset | Append server stdout and stderr to this file instead of the console. |
| `TEXTMMO_METRICS` | off | Serve `/metrics` on the dashboard port. Passing `--metrics` to `src/server.py` does the same; see [Observability](#observability). |
| `TEXTMMO_TELEMETRY` | off | Conductor/soak only: write `telemetry.jsonl` for a run. |
| `TEXTMMO_STRUCTURED_LOG` | off | Conductor/soak only: write the `structured.jsonl` event log. |
| `TEXTMMO_RELOAD` | off | Conductor/soak only: watch the reload directory for changed checkpoints. |

`src/server_config.json` holds the game's tuning knobs, and `src/ml/ml_config.json` holds agent reward shaping. Overrides in `server_config.json` are limited to keys declared in `src/config_schema.py` and must fall inside that file's min/max bounds; out-of-range values are skipped with a warning and the code default stays in force. `AUTH_TOKEN_REQUIRED` remains a valid legacy boolean override outside the schema. `GROUND_ITEM_CAP` (default 200) and `GROUND_ITEM_TTL_SECONDS` (default 21600) bound the ground piles in persistent rooms: excess or expired drops become gold on that room's floor, so their value is not destroyed. `GROUND_GOLD_CAP` (default 100000) caps each floor pile; overflow is banked in the GM treasury. Freight poster and hauler names are stored and compared case-insensitively, and a future-version freight backup beside a healthy primary no longer blocks saves. A socket whose outbound writer fails is closed immediately, releasing its room and connection slots.

## Docker

The full stack needs no local Python install.

```bash
docker compose up                  # server + dashboard + 4 scripted bots
# open http://localhost:8766/ (game on ws://localhost:8765)
docker compose --profile soak up soak        # one-shot conductor soak
docker compose --profile torch up --build    # torch farm (builds CPU torch)
```

`compose.yaml` builds one small image from `python:3.14-slim` and `requirements.txt`. Torch is only in the `torch` profile. The published dashboard needs `TEXTMMO_HTTP_HOST=0.0.0.0` inside the container; a standalone server binds 127.0.0.1 until you pass `--http-host` or set that variable.

### Prebuilt images

Images are published to GitHub Container Registry, so a server needs only Docker.

```bash
docker run --detach --publish 8765:8765 --publish 8766:8766 \
  --env TEXTMMO_GM_SEED=700 \
  --env TEXTMMO_HTTP_HOST=0.0.0.0 \
  ghcr.io/killerboyyy777/machine-learning-mmo:edge
# open http://localhost:8766/ (game on ws://localhost:8765)
```

The extra `TEXTMMO_HTTP_HOST` env var is what binds the dashboard to the container's wildcard address, so the published port answers. Leave it out when the dashboard does not need to leave the machine it runs on.

The publishing workflow builds images for `linux/amd64` and `linux/arm64` and pushes these tags to GHCR:

- `edge` follows pushes to `master`. It is a moving tag for the newest development build.
- `edge-<short-sha>` names the specific master commit used for a build. Use it to pin an edge image instead of following the moving tag.
- `X.Y.Z` and `X.Y` come from version tags such as `vX.Y.Z`.
- `latest` moves only for stable `v*` release tags. Prerelease tags do not move it.

Use `edge` for the current development image. Replace the tag with a version or commit tag to pin a build. Port 8767 stays unpublished, as above.

## Standalone bundle

Version tags attach one zip per platform to the [latest release](https://github.com/killerboyyy777/Machine-Learning-mmo/releases/latest). Each zip holds a single executable and needs no Python install. Download the zip, extract it anywhere, then run the executable:

```bash
./small-text-mmo          # Linux and macOS
small-text-mmo.exe        # Windows
```

Open http://localhost:8766/ for the dashboard. Game clients connect to ws://localhost:8765. Stop the server with Ctrl+C.

| Asset suffix | Supported platform |
| --- | --- |
| `linux-x86_64.zip` | Linux on x86_64 |
| `windows-x86_64.zip` | Windows on x86_64 |
| `macos-arm64.zip` | macOS on Apple silicon, built on `macos-latest` |

Every zip has a `.sha256` file beside it in the release. On Linux and macOS, run `sha256sum -c small-text-mmo-<version>-<platform>.zip.sha256` from the download folder. On Windows, run `certutil -hashfile small-text-mmo-<version>-<platform>.zip SHA256` and compare the output with the hash in the `.sha256` file.

The bundle contains the server, the dashboard files, `world.json`, `uplot.min.js`, and the config files. It excludes the torch farm and the training agents. Mutable state goes into a `data` folder beside the executable, so extracting a newer bundle over the same folder keeps progress. Set `TEXTMMO_DATA_DIR` before starting to put that state elsewhere. The GM port 8767 stays bound to loopback by default; see [SECURITY.md](SECURITY.md).

The one-download idea started in [#323](https://github.com/killerboyyy777/Machine-Learning-mmo/issues/323), which is now a test-only in-process lab. This bundle is the distribution work tracked in [#841](https://github.com/killerboyyy777/Machine-Learning-mmo/issues/841).

## Release history

Releases live in [GitHub Releases](https://github.com/killerboyyy777/Machine-Learning-mmo/releases). Each carries the notes for its version and the tag it was cut from.

Through v0.13.0 the project also kept a `CHANGELOG.md` in this repository. It was retired so a version has one history rather than two. The file is still readable at the last commit that carried it: [`CHANGELOG.md` at 5677bc6](https://github.com/killerboyyy777/Machine-Learning-mmo/blob/5677bc6/CHANGELOG.md). That is where the detail behind the early releases lives, including anything before v0.6.0 and the longer form of the terse v0.6.0 to v0.8.0 notes.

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

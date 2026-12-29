# Contributing

Everyone is welcome. Non-coder players and config tuners sit on one side, ML researchers and engine hackers on the other. Pick a lane below. Both lanes follow the same workflow and the [Code of Conduct](CODE_OF_CONDUCT.md).

## Workflow for all contributors

1. **Issues first.** Report bugs and request features through the YAML issue forms in `.github/ISSUE_TEMPLATE/`. Fill in reproduction steps, logs, and the area, priority, and effort dropdowns so triage takes one click.
2. **One branch per change.** Branch from `master` with a name like `feature/...` or `fix/...`, and keep one concern per branch. `master` is protected, so a PR merge needs ten green CI checks on an up-to-date branch. Use the PR flow even though direct pushes are technically allowed.
3. **Prove it the way CI does.** CI splits the Python suite in two:
   - `offline` runs every suite that needs no server, including the unit, economy, persistence, ML env and conductor tests.
   - `live` starts a server and runs `tests/test_live.py`, `tests/test_env.py`, `tests/test_protocol_golden.py` and a soak smoke.

   Run the offline test suites in CI order after installing its dependencies:
   ```bash
   pip install -r requirements.txt
   pip install build==1.6.1 setuptools==78.1.0 pyyaml==6.0.3
   python scripts/run_offline_tests.py
   ```
   `--list` prints the commands and a word like `market` runs only the matching suites. The list comes from `.github/workflows/tests.yml`, so the test suites match CI by construction, and `tests/test_ci_config.py` fails when the runner and the workflow disagree. The runner replays only the `python tests/...` steps: the offline job's wheel build, wheel install, console-script smoke and top-level import check run in CI, not locally.

   If you touched the protocol or the economy, also run the live suite against a fresh server. Clear `scores.json` with `echo '{"version": 1, "scores": {}}' > scores.json`, start the server with `TEXTMMO_GM_SEED=700`, then run `python tests/test_live.py && python tests/test_env.py`.
4. **Keep the protocol stable.** The WebSocket JSON protocol is the contract between the server, dashboard, bots, and agents. If you change a command, event, or observation shape, say so in the PR and update the [wiki](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki), `src/dashboard.html`, and the ML env in the same change.
5. **Ship docs with the change.** Every PR updates the docs it affects. Do not open a "docs later" PR. `README.md` is the landing page; the quick starts, guides, reference and deep dives live in the [wiki](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki), which is pushed directly. Anything user-visible goes in the PR body, which release notes are written from; docstrings cover new modules and functions; and `.github/` docs cover workflow changes. A PR with stale docs is not done.
6. **Install the pre-commit hooks once.** Run `pip install pre-commit && pre-commit install`. Black, ruff, and a fast test subset then run on every commit. See `.pre-commit-config.yaml`.

## Lane 1: non-coders (config, dashboard, balance)

No code required.

- **Tune the game** without touching Python. `src/server_config.json` covers the economy, leveling, and dungeons. `src/ml/ml_config.json` covers agent reward shaping. Delete a key to fall back to its default. Validate a file with `python -c "import json; json.load(open('src/server_config.json'))"`.
- **Build worlds** in `src/world.json`: rooms, NPCs, items, and recipes. Restart the server to load changes.
- **Report balance issues** as bugs with numbers: faucet and sink math, what an agent or player can extract per hour, and a replay or log.
- **Suggest dashboard panels** in an issue with a sketch and the `/api/state` fields it needs.

## Lane 2: researchers and engine hackers (agents, algorithms, experiments)

- **New agent or reward mode?** Reuse the harness. `TextMMOEnv` in `src/ml/` fixes the observation and action space, `src/ml/ml_botfarm.py --scripted mixed` holds the baselines, and `python src/torch_agents/eval.py --checkpoint X --seeds 10` runs evaluation after `pip install -r requirements-train.txt`. Report the mean and standard deviation over seeds, never a single run.
- **Checkpoints carry provenance.** The git SHA, config hash, canonical `world.json` hash, and observation and action dimensions are embedded on save (see `checkpoint_version()`). The world hash is separate so checkpoints saved before it existed keep their old config hash and are treated as world-compatible. Mention the hashes when you compare runs.
- **Conductor runs** need a live server: `python src/ml/conductor/soak.py --agents N --duration S`. Keep the `--min-agents` gates honest; a failed gate is a failure. The tool resumes prior state by default. Select wipes with `--reset none|lineage|cell|all` and `--resume/--no-resume`.
- **PBT is opt-in in the soak.** `python src/ml/conductor/soak.py --pbt` enrolls agents, feeds one fitness per episode, and emits exploit/reload events in metrics and structured logs. The default CLI and the nightly soak stay PBT-free so liveness and replay remain comparable. `Conductor(pbt={})` still enables `PBTManager` directly for custom experiments.
- **Mind the perf budget.** The server is single-process asyncio. If your PR adds per-command or per-tick work, note its cost. Watch the nightly soak (`.github/workflows/soak.yml`, 50 agents by default) and the compose farm (`TORCH_AGENTS`, 2 by default) for regressions.

## Observability

These surfaces are off by default, so a normal test run does not exercise them. Check them when you change the server, dashboard, or conductor:

- `TEXTMMO_METRICS=1` or `python src/server.py --metrics` exposes `/metrics` on the dashboard port. The route has no auth and serves aggregate gauges only. A scraper off the machine also needs `TEXTMMO_HTTP_HOST=0.0.0.0` or `--http-host 0.0.0.0`; the dashboard binds loopback otherwise.
- `TEXTMMO_TELEMETRY=1` or `python src/ml/conductor/soak.py --telemetry-dir DIR` writes `telemetry.jsonl` and `telemetry.json` for a soak run.
- `TEXTMMO_STRUCTURED_LOG=1` or `--structured-log-dir DIR` writes the conductor's `structured.jsonl` event log.

Run `python tests/test_metrics_route.py`, `python tests/test_telemetry.py`, and `python tests/test_structured_log.py` alongside the suites in step 3.

## Branch protection

The "Master Branch Protection" ruleset guards `master`. A PR merge needs ten green CI checks on an up-to-date branch, and force pushes and deletions are forbidden.

There is deliberately no approval requirement. The owner cannot approve their own PR, so any approval count above zero deadlocks every merge. This was verified the hard way. Add `required_approving_review_count` when a second human joins. The convention stays branches, PRs, and green CI, then `gh pr merge --squash` once clean. Never bypass the rule for yourself.

To apply or reapply the rule after creating or transferring the repo, run:

```bash
bash scripts/enable-protection.sh
```

That script issues the exact ruleset defined in `scripts/enable-protection.sh`. Issue #132 lists the required checks.

## Release process

Releases are tag-driven. `git tag vX.Y.Z && git push origin vX.Y.Z` runs `.github/workflows/release.yml`, which smoke-tests and publishes the GitHub release with notes generated from the merged pull requests. The same tag runs `.github/workflows/docker-publish.yml` to build the versioned container images. Bump `version` in `pyproject.toml` in a merged PR before tagging; the publish job compares the tag with that version and fails before building when they differ.

## Labels and milestones

- **Labels.** `P0` to `P3` for priority, `XS` to `L` for effort, and `area:*` for subsystem. `.github/labeler.yml` applies area labels from changed paths.
- **Milestones** track phases from `Phase A` to `Phase F`, not priority. A closed phase stays closed as history. Work in progress lives on a `phase-*` or `fix-*` branch until green, then merges to `master`.

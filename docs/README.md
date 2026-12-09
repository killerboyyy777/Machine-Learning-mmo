# Documentation

The in-repo documentation has four parts, and each owns one kind of fact.

- **Learn** is [the README](../README.md). It names the problems the engine solves, then teaches each concept once in the order they build on each other. Within the repository, it is the home of every explanation.
- **Quick starts** are here in `docs/quickstart/`. Each one is the shortest path from install to working code for one mode of use.
- **Guides** are in `docs/guides/`. Each one covers a single task.
- **Reference** is in `docs/reference/`. It has one entry per public export, written by hand from the source.

[GLOSSARY.md](../GLOSSARY.md) fixes the sense of each term. A fact lives in exactly one place: Learn owns the explanation, Reference owns the interface, and a Guide links to both instead of restating them.

## Quick starts

| Mode | Page |
| --- | --- |
| Run the game server | [server.md](quickstart/server.md) |
| Train agents with the ML stack | [training.md](quickstart/training.md) |
| Run the conductor or a soak | [conductor.md](quickstart/conductor.md) |
| Watch or drive the dashboard | [dashboard.md](quickstart/dashboard.md) |
| Write or run plugins | [plugins.md](quickstart/plugins.md) |

## Guides

| Task | Page |
| --- | --- |
| Customize the world | [customize-the-world.md](guides/customize-the-world.md) |
| Configure the server | [configure-the-server.md](guides/configure-the-server.md) |
| Add a mode | [add-a-mode.md](guides/add-a-mode.md) |
| Train with a reward formula | [train-with-a-reward-formula.md](guides/train-with-a-reward-formula.md) |
| Replay a run | [replay-a-run.md](guides/replay-a-run.md) |
| Compare agents at equal cost | [equal-cost-replay.md](guides/equal-cost-replay.md) |

## How these docs are checked

`scripts/check_docs.py` runs in the Docs Check workflow. It checks that every Python example compiles and its project imports resolve, that every public export has exactly one Reference entry and every entry names a real export, that export mentions in Learn and Guides link to their entry, and that the committed URL list in `docs/urls.txt` matches the pages and anchors on disk. When a page or anchor moves, map its old URL in `docs/aliases.json` so old links keep working. The workflow also runs lychee for link targets, codespell for spelling, and a README render.

# Reference

One entry per public export, written by hand from the source.

## What counts as public

The package exposes two kinds of interface to its users:

- Everything a package declares in `__all__`. That covers `ml.plugins`, `ml.conductor`, and `tui`.
- The supported programmatic and extension interfaces declared in [`public-api.json`](public-api.json): the mode seam, the environment, the harness bridge, the torch agent, the ML helpers, and the command-line programs.

`public-api.json` is the coverage list. `scripts/check_docs.py` resolves every declared name in the source, so a name that is renamed or deleted fails the docs build, and it checks that every `__all__` name is declared. Each declared name needs exactly one entry, and each entry must name a declared export.

## Entries

| Page | Covers |
| --- | --- |
| [plugins.md](plugins.md) | The agent plugin API in `ml.plugins` |
| [modes.md](modes.md) | The engine/mode seam in `ml.modes` |
| [conductor.md](conductor.md) | The conductor package in `ml.conductor` |
| [tui.md](tui.md) | The terminal dashboard in `tui` |
| [harness.md](harness.md) | The MCP harness in `harness` |
| [env.md](env.md) | The Gym-style environment in `ml.ml_env` |
| [ml.md](ml.md) | The remaining ML helpers: agents, rewards, runs, replay, logs |
| [torch.md](torch.md) | The PyTorch agent and distributed training |
| [programs.md](programs.md) | The command-line entry points |

Each entry gives the signature, what the export does, and a link to the Learn section behind it.

## Conventions

- An anchor is the export name, lowercased, such as `#TextMMOEnv` becoming `#textmmoenv`.
- A name that exists in two modules gets one entry per page, and the link names the page.
- A signature is the first code block under an entry. The check compares it with the source, so a rename in the code fails the build until the entry is updated.

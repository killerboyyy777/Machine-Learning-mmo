# Configure the server

Task: change a server setting through an environment variable or a config file, and confirm it took effect.

## What it assumes

- A checkout with the server dependencies installed.
- [Configuration](../../README.md#configuration) for the full variable table. That table is the home of each variable, so this guide only shows the mechanics.

## Steps

1. Set an environment variable for one run. On a POSIX shell:

   ```bash
   TEXTMMO_GM_SEED=700 TEXTMMO_DATA_DIR=./run-a python src/server.py
   ```

   On PowerShell:

   ```powershell
   $env:TEXTMMO_GM_SEED = "700"; $env:TEXTMMO_DATA_DIR = "./run-a"; python src/server.py
   ```

2. Or edit a knob in `src/server_config.json`. Keys are limited to those declared in `src/config_schema.py` and must fall inside its min/max bounds:

   ```json
   {
     "economy": {"market_tax_rate": 0.05}
   }
   ```

3. Check the file parses:

   ```bash
   python -c "import json; json.load(open('src/server_config.json'))"
   ```

4. Restart the server. An out-of-range value is skipped with a warning, and the code default stays in force.

## What to know

- Environment variables are read at startup, so a change needs a restart.
- A boolean variable is on for `1`, `true`, `yes`, or `on` (case-insensitive). Anything else leaves it off.
- `TEXTMMO_DATA_DIR` moves the state files. [Save files and backups](../../README.md#save-files-and-backups) lists them.
- `src/ml/ml_config.json` holds the agent reward-shaping knobs, separate from the server knobs.

## The complete result

```bash
TEXTMMO_GM_SEED=700 python src/server.py
python -c "import json; json.load(open('src/server_config.json'))"
```

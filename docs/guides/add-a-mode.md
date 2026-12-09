# Add a mode

Task: add a ruleset that changes spawn placement and pays a kill bonus, select it at startup, and keep its state isolated.

## What it assumes

- A checkout with the server dependencies installed.
- [Modes and tournaments](../../README.md#modes-and-tournaments) for the engine/mode seam.

## Steps

1. Create `src/ml/modes/lobby.py`:

   ```python
   from ml.modes import BaseMode, register


   @register
   class LobbyMode(BaseMode):
       name = "lobby"

       @classmethod
       def config_schema(cls):
           return {
               "spawn": {
                   "type": str,
                   "default": "market",
                   "help": "room id for login and respawn",
               }
           }

       def spawn_room(self, ctx):
           return self.spawn

       def score_kill(self, ctx, killer, victim, base_points, base_xp):
           ctx.mode_state.setdefault("kills", 0)
           ctx.mode_state["kills"] += 1
           return 5.0, 10.0
   ```

2. Import it so the registry sees it. `src/ml/modes/__init__.py` imports the built-ins in `_import_builtins`, so add the import there:

   ```text
   from ml.modes import lobby as _lobby
   ```

3. Start the server with the mode:

   ```bash
   python src/server.py --mode lobby
   ```

4. Override its config from a JSON file:

   ```json
   {"lobby": {"spawn": "town_square"}}
   ```

   ```bash
   python src/server.py --mode lobby --mode-config mode_overrides.json
   ```

## What to know

- A hook that raises is logged, and the engine carries on as if it returned its default.
- `ctx.world` is read-only. `ctx.mode_state` is the mode's private ledger, keyed by mode name.
- The ledger belongs to the session, not a save file. A reconnect starts it empty.
- An unknown mode name or config key fails at startup instead of silently falling back.

## The complete result

```bash
python src/server.py --mode lobby --mode-config mode_overrides.json
```

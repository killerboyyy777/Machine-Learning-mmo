# Customize the world

Task: change rooms, NPCs, items, or recipes, and see the change in a running server.

## What it assumes

- A checkout with the server dependencies installed.
- [Rooms](../../README.md#rooms) for what a room is.

## Steps

1. Edit `src/world.json`. A room is a record under `rooms`:

   ```json
   {
     "rooms": {
       "town_square": {
         "name": "Town Square",
         "region": "town",
         "density": 11,
         "description": "A worn stone square at the heart of town.",
         "shelter": false,
         "exits": {"north": "forest_edge", "east": "old_shop", "south": "graveyard", "west": "market"},
         "rest_area": true
       }
     }
   }
   ```

   The same file holds `npcs`, `items`, `recipes`, `gather_nodes`, `companions`, `regions`, and `start_room`.

2. Check that the file still parses:

   ```bash
   python -c "import json; json.load(open('src/world.json'))"
   ```

3. Restart the server. It validates the world at load and refuses inconsistent content, such as a gather node that yields a fighter-only material.

4. Walk to the room and run `look`. New exits and descriptions show up in the room view.

## What to know

- `world.json` is an input you edit, not saved state. Nothing writes back to it.
- A checkpoint records a canonical hash of `world.json`, so a change marks older checkpoints as world drift. See [Checkpoints](../../README.md#checkpoints).
- Instanced rooms, such as dungeon floors and arena matches, are created at runtime and are not keys in the map.

## The complete result

```bash
python -c "import json; json.load(open('src/world.json'))"
python src/server.py
```

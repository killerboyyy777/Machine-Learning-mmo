# ml.modes

The engine/mode seam. [Modes and tournaments](../../README.md#modes-and-tournaments) explains the design, and [Add a mode](../guides/add-a-mode.md) is the task guide.

```python
import ml.modes
```

## ModeContext

```python
class ModeContext:
```

What a mode may see and touch during a hook call. It has three fields:

- `world` is a read-only view of static world topology, frozen once at load.
- `mode_state` is this mode's private ledger, keyed by mode name. The engine never interprets it, and the reserved `_engine` key holds the engine's own `points`, `xp`, and `penalty` totals.
- `config` is the mode's validated config.

The dataclass is frozen, and `world` is frozen recursively, so a mode cannot write engine state through it.

[Modes and tournaments](../../README.md#modes-and-tournaments)

## BaseMode

```python
class BaseMode:
```

One ruleset. Subclass it and decorate with [`register`](#register).

Every hook passes through by default: `initial_state()`, `spawn_room(ctx)`, `on_login(ctx, character)`, `on_respawn(ctx, character)`, `on_tick(ctx, character)`, `score_kill(ctx, killer, victim, base_points, base_xp)`, `score_death(ctx, character, base_penalty)`, `on_kill(ctx, killer, victim)`, and `on_death(ctx, character)`. `config_schema()` declares validated config knobs.

`score_kill` returns `(points, xp)` for the engine ledger, and `score_death` returns a penalty. A hook that raises is logged, and the engine carries on as if it returned its default.

[Modes and tournaments](../../README.md#modes-and-tournaments)

## available

```python
def available():
```

Returns the sorted names of registered modes, importing the built-ins first.

[Modes and tournaments](../../README.md#modes-and-tournaments)

## config_for

```python
def config_for(name):
```

Returns the config schema for a mode name, or `{}` for the omitted or base mode.

[Modes and tournaments](../../README.md#modes-and-tournaments)

## get

```python
def get(name):
```

Fetches a registered mode class by name. An unknown name raises `KeyError` with the available names.

[Modes and tournaments](../../README.md#modes-and-tournaments)

## instantiate

```python
def instantiate(name, **config):
```

Builds a mode instance from a name and config keyword arguments.

[Modes and tournaments](../../README.md#modes-and-tournaments)

## isolate

```python
def isolate(store, name):
```

Returns the isolated ledger for `name` in `store`, creating it when absent. A ledger that is not a dict raises `ValueError` instead of being wiped.

[Modes and tournaments](../../README.md#modes-and-tournaments)

## load_config

```python
def load_config(path):
```

Reads `{mode: {knob: value}}` from a JSON file. It returns `{}` for an empty path or an unusable file, and prints a warning instead of raising.

[Modes and tournaments](../../README.md#modes-and-tournaments)

## register

```python
def register(mode_cls):
```

Class decorator that enrolls a mode under its `name`. It raises `ValueError` for an empty or reserved name, and for a duplicate.

[Modes and tournaments](../../README.md#modes-and-tournaments)

## select

```python
def select(name=None, config=None):
```

Builds the named mode, or `BaseMode` when no name is given. An unknown name or an unknown config key raises `ValueError` instead of falling back silently.

[Modes and tournaments](../../README.md#modes-and-tournaments)

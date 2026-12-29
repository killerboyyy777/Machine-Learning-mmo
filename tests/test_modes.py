"""Engine/mode seam + arena skeleton tests (no live server needed).

Run from the repo root:  python tests/test_modes.py
Covers #474: mode registry/loading, BaseMode passthrough defaults,
world-state isolation, arena scoring ledger, arena lifecycle.
Rework: single-credit scoring per event, config type enforcement at
construction, frozen world view, corrupt-ledger refusal.
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from dataclasses import FrozenInstanceError

from ml.modes import (
    BaseMode,
    ModeContext,
    available,
    get,
    instantiate,
    isolate,
)
from ml.modes.arena import STAGING_ROOM, ArenaMode


def rejects(exc, call, label):
    """Assert call() raises exc. No raise is the failure that matters;
    a wrong-type raise propagates here and fails the run on its own."""
    try:
        call()
    except exc:
        return
    raise SystemExit(f"FAIL: {label}: no raise, want {exc.__name__}")


def setitem(mapping, key, value):
    mapping[key] = value


# --- registry: skeleton loads by name ---
assert "arena" in available(), available()
assert get("arena") is ArenaMode
rejects(KeyError, lambda: get("no_such_mode"), "unknown mode accepted")
rejects(
    ValueError,
    lambda: instantiate("arena", bogus_knob=1),
    "unknown mode config accepted",
)
print("REGISTRY_OK")

# --- base mode: every hook is passthrough, scoring pays nothing ---
base = BaseMode()
ctx = ModeContext(world={"rooms": ["town_square"]}, mode_state={})
assert base.spawn_room(ctx) is None
assert base.on_login(ctx, "Alice") is None
assert base.on_respawn(ctx, "Alice") is None
assert base.on_tick(ctx, "Alice") is None
assert base.score_kill(ctx, "Alice", "rat", 10.0, 5.0) == (0.0, 0.0)
assert base.score_death(ctx, "Alice", 5.0) == 0.0
assert ctx.mode_state == {}, ctx.mode_state
print("BASE_PASSTHROUGH_OK")

# --- isolation: ledgers are per-mode namespaces in one store ---
store: dict = {}
a = isolate(store, "arena")
b = isolate(store, "other")
a["arena_score"] = 5.0
assert b == {}, b
assert isolate(store, "arena") is a
print("ISOLATION_OK")

# --- corrupt ledgers raise instead of being silently wiped ---
for bad in ([1, 2], "ledger", None, 7):
    rejects(
        ValueError,
        lambda bad=bad: isolate({"arena": bad}, "arena"),
        f"corrupt ledger {bad!r} silently replaced",
    )
# ...and the refusal leaves the save intact for migration.
survivor = {"arena": [1, 2]}
try:
    isolate(survivor, "arena")
except ValueError:
    pass
assert survivor == {"arena": [1, 2]}, survivor
print("ISOLATION_CORRUPT_OK")

# --- the world view is frozen: writes raise, reads work ---
engine_world: dict = {
    "rooms": ["town_square"],
    "npcs": {"town_square": ["rat", "thief"]},
}
frozen = ModeContext(world=engine_world)
assert frozen.world["rooms"] == ("town_square",), frozen.world["rooms"]
assert frozen.world["npcs"]["town_square"] == ("rat", "thief")
rejects(
    TypeError,
    lambda: setitem(frozen.world, "pwned", True),
    "mode mutated the world view",
)
# Nested rosters are the actual attack surface: a mode appending to a
# roster is an engine-state write even though the top level is a proxy.
roster = frozen.world["npcs"]["town_square"]
rejects(
    AttributeError,
    lambda: roster.append("ghost"),  # type: ignore[attr-defined]
    "mode mutated a nested world roster",
)
rejects(
    TypeError,
    lambda: setitem(frozen.world["npcs"], "town_square", ()),  # type: ignore[index]
    "mode replaced a nested world roster",
)
# Rebinding the field would swap the proxy out wholesale.
rejects(
    FrozenInstanceError,
    lambda: setattr(frozen, "world", {}),
    "mode rebound ctx.world",
)
# The engine's own structures stay engine-owned: later engine ticks
# cannot move what the mode already saw.
engine_world["rooms"].append("dupe_town")
engine_world["npcs"]["town_square"].append("boss")
assert frozen.world["rooms"] == ("town_square",), frozen.world["rooms"]
assert frozen.world["npcs"]["town_square"] == ("rat", "thief")
print("WORLD_FROZEN_OK")

# --- arena: loads with defaults, stages at the foyer ---
arena = instantiate("arena")
assert arena.kill_points == 5.0
assert arena.spawn_room(ctx) == STAGING_ROOM
assert arena.on_login(ModeContext(), "Alice") == STAGING_ROOM
assert arena.on_respawn(ModeContext(), "Alice") == STAGING_ROOM
state = arena.initial_state()
assert state == {"arena_score": 0.0, "kills": 0, "deaths": 0, "streak": 0}
print("ARENA_LOAD_OK")

# --- config values must be finite numbers (#2304) ---
for bad in ("nan", "inf", float("nan"), float("inf")):
    rejects(
        ValueError,
        lambda bad=bad: instantiate("arena", kill_points=bad),
        f"non-finite kill_points {bad!r} accepted",
    )
rejects(
    ValueError,
    lambda: instantiate("arena", kill_points=10**400),
    "oversized kill_points escaped as OverflowError",
)
assert instantiate("arena", kill_points="2.5").kill_points == 2.5
print("CONFIG_FINITE_OK")

# --- arena scoring: ledger only, engine values untouched ---
ledger_ctx = ModeContext(mode_state=arena.initial_state())
engine_score_before = 100.0
pts, xp = arena.score_kill(ledger_ctx, "Alice", "Bob", 10.0, 5.0)
# The mode booked its own ledger; the engine's award is the base it passed
# in, and a match kill passes 0 (#2456).
assert (pts, xp) == (10.0, 5.0), (pts, xp)
zero_ctx = ModeContext(mode_state=arena.initial_state())
assert (arena.score_kill(zero_ctx, "Alice", "Bob", 0.0, 0.0)) == (0.0, 0.0)
assert ledger_ctx.mode_state["arena_score"] == 5.0
assert ledger_ctx.mode_state["kills"] == 1
assert ledger_ctx.mode_state["streak"] == 1
assert engine_score_before == 100.0
penalty = arena.score_death(ledger_ctx, "Alice", 5.0)
assert penalty == 0.0
assert ledger_ctx.mode_state["deaths"] == 1
assert ledger_ctx.mode_state["streak"] == 0
assert ledger_ctx.mode_state["arena_score"] == 5.0
print("ARENA_SCORING_OK")

# --- arena hooks drive the same ledger as direct scoring ---
hook_ctx = ModeContext(mode_state=arena.initial_state())
for victim in ("Bob", "Carol"):
    arena.score_kill(hook_ctx, "Alice", victim, 0.0, 0.0)
    arena.on_kill(hook_ctx, "Alice", victim)
assert hook_ctx.mode_state["kills"] == 2, hook_ctx.mode_state
assert hook_ctx.mode_state["streak"] == 2
assert hook_ctx.mode_state["arena_score"] == 10.0
arena.score_death(hook_ctx, "Alice", 0.0)
arena.on_death(hook_ctx, "Alice")
assert hook_ctx.mode_state["deaths"] == 1
assert hook_ctx.mode_state["streak"] == 0
assert hook_ctx.mode_state["arena_score"] == 10.0
print("ARENA_LIFECYCLE_OK")

# --- one event credits once: hooks never score on their own ---
single_ctx = ModeContext(mode_state=arena.initial_state())
arena.on_kill(single_ctx, "Alice", "Bob")
arena.on_death(single_ctx, "Alice")
assert single_ctx.mode_state["kills"] == 0, single_ctx.mode_state
assert single_ctx.mode_state["deaths"] == 0, single_ctx.mode_state
assert single_ctx.mode_state["arena_score"] == 0.0
# Full engine order (score then hook) per kill must move the ledger
# exactly one step, and a death costs no arena points.
order_ctx = ModeContext(mode_state=arena.initial_state())
arena.score_kill(order_ctx, "Alice", "Bob", 7.0, 3.0)
arena.on_kill(order_ctx, "Alice", "Bob")
arena.score_kill(order_ctx, "Alice", "Carol", 7.0, 3.0)
arena.on_kill(order_ctx, "Alice", "Carol")
arena.score_death(order_ctx, "Alice", 7.0)
arena.on_death(order_ctx, "Alice")
assert order_ctx.mode_state == {
    "arena_score": 10.0,
    "kills": 2,
    "deaths": 1,
    "streak": 0,
}, order_ctx.mode_state
print("NO_DOUBLE_COUNT_OK")

# --- bad knob types fail at construction, not mid-run ---
# Coercion is the contract (mirrors ml.plugins), so "12" -> 12.0; what
# must never happen is a value the knob cannot hold surviving to
# score_kill and blowing up there as a TypeError.
for bad_value in ("bad", None, [1], {"k": 1}, object()):
    rejects(
        ValueError,
        lambda bad_value=bad_value: instantiate("arena", kill_points=bad_value),
        f"bad knob type {bad_value!r} accepted at construction",
    )
assert instantiate("arena", kill_points=25).kill_points == 25.0
assert instantiate("arena", kill_points="12").kill_points == 12.0
# str(None) is the literal "None", so a string knob with a real default
# would silently keep a value it can never use unless None is refused here.
rejects(
    ValueError,
    lambda: instantiate("arena", staging_room=None),
    "None accepted for a string knob with a non-None default",
)
assert instantiate("arena", staging_room="arena_foyer").staging_room == "arena_foyer"
print("CONFIG_TYPES_OK")


# --- function converters work in modes too (#1087) ---
def parse_percent_mode(value):
    return float(str(value).rstrip("%")) / 100


class PercentMode1087(BaseMode):
    name = "percent_mode_1087"
    version = 2

    @classmethod
    def config_schema(cls):
        return {"rate": {"type": parse_percent_mode, "default": None}}


class RequiredPercentMode1087(BaseMode):
    name = "required_percent_mode_1087"
    version = 2

    @classmethod
    def config_schema(cls):
        return {"rate": {"type": parse_percent_mode, "default": 0.25}}


assert PercentMode1087().rate is None
assert PercentMode1087(rate="25%").rate == 0.25
rejects(
    ValueError,
    lambda: PercentMode1087(rate="nope"),
    "bad converter input accepted by a mode",
)
rejects(
    ValueError,
    lambda: RequiredPercentMode1087(rate=None),
    "None accepted for a converter knob with a non-None default",
)
print("MODE_CONVERTERS_OK")

# --- arena config: kill value is tunable, ledger follows it ---
rich = instantiate("arena", kill_points=25.0)
rich_ctx = ModeContext(mode_state=rich.initial_state())
rich.score_kill(rich_ctx, "Alice", "Bob", 0.0, 0.0)
rich.on_kill(rich_ctx, "Alice", "Bob")
assert rich_ctx.mode_state["arena_score"] == 25.0
print("ARENA_CONFIG_OK")

# --- the mode API is pinned at v2 and select enforces it (#1487, #2362) ---
from ml.modes import (  # noqa: E402
    MODE_API_VERSION,
    REGISTRY,
    check_version,
    register,
    select,
)

assert MODE_API_VERSION == 2
assert BaseMode.version == MODE_API_VERSION
for name in available():
    cls = get(name)
    assert check_version(cls) == MODE_API_VERSION, name
    instantiate(name)  # every registered mode builds against v2
print("MODE_API_PINNED_OK")


class FutureMode1487(BaseMode):
    name = "future_mode_1487"
    version = MODE_API_VERSION + 1


register(FutureMode1487)
try:
    rejects(ValueError, lambda: select("future_mode_1487"), "v3 mode selected")
    rejects(
        ValueError,
        lambda: instantiate("future_mode_1487"),
        "v3 mode instantiated directly",
    )
    try:
        select("future_mode_1487")
    except ValueError as exc:
        assert "v2" in str(exc), exc
finally:
    REGISTRY.pop("future_mode_1487", None)


class UnversionedMode1487(BaseMode):
    name = "unversioned_mode_1487"


register(UnversionedMode1487)
try:
    # The inherited-version grace is gone: the class must declare its own.
    assert "version" not in UnversionedMode1487.__dict__
    rejects(
        ValueError,
        lambda: check_version(UnversionedMode1487),
        "unversioned mode admitted",
    )
    rejects(
        ValueError,
        lambda: select("unversioned_mode_1487"),
        "unversioned mode selected",
    )
finally:
    REGISTRY.pop("unversioned_mode_1487", None)

for bad in (True, 1.5, "1", 0, -1, MODE_API_VERSION + 1):
    BadVersion1487 = type(
        "BadVersion1487", (BaseMode,), {"name": "bad_version_1487", "version": bad}
    )
    rejects(
        ValueError,
        lambda entry=BadVersion1487: check_version(entry),
        f"mode version {bad!r} accepted",
    )


class FutureParent2355(BaseMode):
    name = "future_parent_2355"
    version = MODE_API_VERSION + 1


class FutureChild2355(FutureParent2355):
    name = "future_child_2355"


# #2355: a subclass must not launder an unsupported parent version.
assert "version" not in FutureChild2355.__dict__
rejects(
    ValueError,
    lambda: check_version(FutureChild2355),
    "mode inheriting a future version admitted",
)


class CurrentParent2355(BaseMode):
    name = "current_parent_2355"
    version = MODE_API_VERSION


class CurrentChild2355(CurrentParent2355):
    name = "current_child_2355"


# #2362: even a parent with the supported version cannot supply the child's.
assert "version" not in CurrentChild2355.__dict__
rejects(
    ValueError,
    lambda: check_version(CurrentChild2355),
    "mode inheriting the supported version admitted",
)


class FloatParent2355(BaseMode):
    name = "float_parent_2355"
    version = float(MODE_API_VERSION)


class FloatChild2355(FloatParent2355):
    name = "float_child_2355"


rejects(
    ValueError,
    lambda: check_version(FloatChild2355),
    "mode inheriting float version admitted",
)
print("MODE_VERSION_GATE_OK")

print("ALL_MODES_OK")

"""Engine/mode seam (#474).

The engine (server.py) owns transport, the world sim, and persistence.
A mode owns one ruleset layered on top: lifecycle hooks, spawn placement,
and its own scoring. Modes never mutate engine state directly -- each
mode gets an isolated dict inside ModeContext.mode_state, keyed by mode
name, and a read-only view of the world. Per-mode scores live in that
isolated dict, never in the engine's score entries, so experimental
rulesets cannot pollute the main leaderboard. The engine keeps its own
kill and death totals in the ledger's ``_engine`` sub-dict rather than in
the top-level names, so no key a mode chose can be written by the engine.

Wiring lives in server.py: login, respawn, kill award and the NPC tick all
ask the mode, and every hook is passthrough by default, so the open world
behaves exactly as it did before a mode overrides one. The ledger is per
session by contract: the engine does not persist it across a reconnect, so
a mode must treat it as turn state, not durable storage.

The API is versioned. ``MODE_API_VERSION`` is the version this build
implements, each mode declares its own ``version``, and ``select`` refuses
a mode that declares another major. The v1 hooks are the ``BaseMode``
surface; changing one is a v2 change.

The engine contains hook failures: a raising hook is logged with mode, hook
and character, and the engine carries on as if the hook had returned its
default. A mode is therefore never able to break another player's tick, and
never able to break the server into a restart loop either.
"""

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

# The mode API version this build implements. A mode declares its own
# ``version``; 1.0 pins both at 1, and a change to a hook signature or
# return contract is a v2 change.
MODE_API_VERSION = 1


def _freeze(value):
    """Recursive read-only view of engine-owned JSON-ish data."""
    # Already frozen: the engine caches the world view and hands the same
    # proxy to every hook, so re-walking it per call would be pure churn.
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def _apply_type(value, kind):
    """Apply a schema type or converter to one config value.

    A schema may declare any callable, and isinstance() only accepts a type.
    A converter function is therefore called rather than tested for a match.
    Converter functions run on every non-None value, including already-coerced ones.
    """
    try:
        matched = isinstance(value, kind)
    except TypeError:
        matched = False
    return value if matched else kind(value)


@dataclass(frozen=True)
class ModeContext:
    """What a mode may see and touch during a hook call.

    world is read-only static topology: ``start_room`` plus ``rooms``, each
    room carrying id-keyed ``name``, ``wild``, ``shelter`` and ``exits``.
    It is frozen once at load and never rebuilt, which is why it holds no
    npc rosters or live room state -- those mutate every tick, and a view
    frozen at load would quietly report the world as it was, not as it is.

    mode_state is this mode's private ledger, keyed by mode name and never
    interpreted by the engine. It belongs to the session, not a save file:
    a reconnect starts it empty, so treat it as turn state. That is the 1.0
    contract, not a missing feature: the engine does not persist it, and a
    mode must not assume it survives a reconnect. It is seeded from
    initial_state() on first use and not re-seeded afterwards.

    The one reserved key is ``_engine``, an engine-owned sub-dict holding
    ``points``, ``xp`` and ``penalty`` -- the running totals of whatever the
    engine itself credited for kills and charged for deaths. Everything else
    in the ledger belongs to the mode, including names the engine uses for
    its own fields elsewhere; a mode may keep a ``score`` key without the
    engine ever writing to it.
    """

    world: Mapping = field(default_factory=dict)
    mode_state: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    def __post_init__(self):
        # Enforced, not conventional: frozen rejects rebinding the
        # attribute and the recursive freeze rejects writes at every
        # depth, because a mode appending to ctx.world["npcs"][room] is
        # an engine-state write wearing a proxy. Detached from the
        # engine's own structures so a later tick cannot move what the
        # mode already saw. Read-only is shallow-by-need, not
        # shallow-by-design.
        object.__setattr__(self, "world", _freeze(self.world))


class BaseMode:
    """One ruleset. Subclass + @register to add a new one.

    Every hook defaults to passthrough: an unimplemented mode changes
    nothing, so the engine can call hooks unconditionally and today's
    behavior is the default mode with zero overrides.

    ``version`` is the mode API version, not a mode release number.
    ``MODE_API_VERSION`` is the version this build implements; 1.0 pins it
    at 1 and ``select`` refuses a mode that declares a different major. The
    v1 hooks are exactly the methods below: ``initial_state``,
    ``spawn_room``, ``on_login``, ``on_respawn``, ``on_tick``,
    ``score_kill``, ``score_death``, ``on_kill``, ``on_death`` and
    ``config_schema``. Changing a hook signature or return contract is a
    v2 change.
    """

    name = "base"
    version = MODE_API_VERSION

    @classmethod
    def config_schema(cls):
        """{param: {"type": callable, "default": value, "help": str}}."""
        return {}

    def __init__(self, **config):
        schema = self.config_schema()
        unknown = set(config) - set(schema)
        if unknown:
            raise ValueError(
                f"unknown config for mode {self.name!r}: {sorted(unknown)} "
                f"(schema: {sorted(schema)})"
            )
        for key, spec in schema.items():
            default = spec.get("default")
            value = config.get(key, default)
            coerce = spec.get("type")
            # None skips only when the schema opts into it (default is
            # None). Otherwise it is just another wrong type: passing
            # kill_points=None must fail here, not as a TypeError inside
            # score_kill three events later.
            if value is None and default is not None:
                raise ValueError(
                    f"bad config {key}=None for mode {self.name!r}: "
                    f"None not allowed when default is {default!r}"
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(
                    f"bad config {key}={value!r} for mode {self.name!r}: "
                    "must be a finite number"
                )
            if coerce is not None and not (value is None and default is None):
                try:
                    value = _apply_type(value, coerce)
                except (TypeError, ValueError, OverflowError) as e:
                    raise ValueError(
                        f"bad config {key}={value!r} for mode {self.name!r}: {e}"
                    ) from e
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(
                        f"bad config {key}={value!r} for mode {self.name!r}: "
                        "must be a finite number"
                    )
            setattr(self, key, value)

    def initial_state(self):
        """Fresh isolated ledger for one character (or party)."""
        return {}

    def spawn_room(self, ctx):
        """Room id for login/respawn placement, or None for engine default."""

    def on_login(self, ctx, character):
        """After login; return spawn-room override or None."""
        return self.spawn_room(ctx)

    def on_respawn(self, ctx, character):
        """After death; return spawn-room override or None."""
        return self.spawn_room(ctx)

    def on_tick(self, ctx, character):
        """Per engine tick; return None. Used for timed mode rules."""

    def score_kill(self, ctx, killer, victim, base_points, base_xp):
        """Per-mode award for a kill. Returns (points, xp) for the LEDGER.

        base_points/base_xp are the engine's row for this kill before the
        variety and diminishing-returns multipliers are applied, so a mode
        that scales them is scaling the raw award, not the credited one.
        A non-zero return is accumulated into ledger["_engine"]; the mode
        does its own bookkeeping in ctx.mode_state.
        """
        return 0.0, 0.0

    def score_death(self, ctx, character, base_penalty):
        """Per-mode death cost. Returns the ledger penalty.

        base_penalty is the penalty the engine actually applied, already
        including the wealth term. A non-zero return is accumulated into
        ledger["_engine"]["penalty"].
        """
        return 0.0

    def on_kill(self, ctx, killer, victim):
        """Side effects of a kill beyond scoring (announcements).

        Never touches the ledger: the engine calls score_kill once per
        kill first, then this hook, so scoring here would credit twice.
        """

    def on_death(self, ctx, character):
        """Side effects of a death beyond scoring (streak resets elsewhere).

        Never touches the ledger: the engine calls score_death once per
        death first, then this hook, so scoring here would count twice.
        """


REGISTRY = {}


def register(mode_cls):
    """Class decorator enrolling a mode under its ``name``."""
    if not mode_cls.name or mode_cls.name == "base":
        raise ValueError(f"mode {mode_cls} needs a unique name")
    if mode_cls.name in REGISTRY:
        raise ValueError(f"duplicate mode name: {mode_cls.name!r}")
    REGISTRY[mode_cls.name] = mode_cls
    return mode_cls


def _import_builtins():
    from ml.modes import arena as _arena

    _ = _arena


def available():
    """Sorted mode names (imports built-ins)."""
    if "arena" not in REGISTRY:
        _import_builtins()
    return sorted(REGISTRY)


def get(name):
    """Fetch a registered mode class by name (discovers built-ins)."""
    if name not in REGISTRY:
        _import_builtins()
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown mode {name!r} (available: {sorted(REGISTRY)})"
        ) from None


def instantiate(name, **config):
    """Build a mode instance from name + config kwargs.

    The version gate runs here too, silently, so a direct caller cannot build
    a mode whose hooks this build does not implement.
    """
    mode_cls = get(name)
    check_version(mode_cls, warn=False)
    return mode_cls(**config)


def config_for(name):
    """Config schema for a mode name, or {} for the omitted/base mode."""
    if not name or name == BaseMode.name:
        return {}
    return get(name).config_schema()


MODE_CONFIG_VERSION = 1


def _mode_config_version(path, version):
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(
            f"mode config {path}: version must be an integer, got {version!r}"
        )
    if version < 0 or version > MODE_CONFIG_VERSION:
        raise ValueError(
            f"mode config {path}: version {version} is not supported by this "
            f"build (it reads version {MODE_CONFIG_VERSION})"
        )
    return version


def _split_mode_config(path, data):
    """(version, modes) for one parsed mode config.

    The envelope is recognized by its "modes" key. A version alone is not
    an envelope: a hand-added "version": 1 on a bare config must not load as
    empty while migration calls it current (#1739), so it is read as the v0
    bare shape and migration rewrites the real envelope. An explicit
    "version": 0 is dropped rather than read as a mode named "version". Load
    and migration share this, so they cannot disagree about what a file
    means.
    """
    version = _mode_config_version(path, data.get("version", 0))
    if "modes" in data:
        modes = data["modes"]
        if not isinstance(modes, dict):
            raise ValueError(f"mode config {path}: modes must be an object")
        return version, modes
    rest = {key: value for key, value in data.items() if key != "version"}
    if version >= 1 and rest:
        return 0, rest
    return version, rest


def load_config(path):
    """Read the mode config from a JSON file, or {} when unusable.

    1.0 shape: ``{"version": 1, "modes": {mode: {knob: value}}}``. A bare
    ``{mode: {knob: value}}`` object is the v0 shape and is read with one
    warning for this cycle. A version this build does not know raises
    ValueError instead of being half-read.
    """
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError, RecursionError) as e:
        # Deeply nested JSON raises RecursionError, which is a failed read
        # like a decode error (#2119).
        print(f"Warning: could not load mode config {path}: {e}")
        return {}
    if not isinstance(data, dict):
        print(f"Warning: mode config {path} must be a JSON object, ignoring.")
        return {}
    version, data = _split_mode_config(path, data)
    if version == 0:
        print(
            f"Warning: mode config {path} uses the v0 shape; "
            f"run --migrate-config to write the version {MODE_CONFIG_VERSION} "
            f"envelope"
        )
    return {
        str(key).strip().lower(): dict(value)
        for key, value in data.items()
        if isinstance(value, dict)
    }


def migrate_config(path):
    """Write the version envelope into one mode config file.

    Returns (state, message) with state "migrated", "current" or "error".
    The original bytes are kept once as ``<path>.v0``; a second run on the
    versioned file writes nothing.
    """
    if not path:
        return "error", "no mode config file given"
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            original = handle.read()
    except OSError as exc:
        return "error", f"mode config {path}: could not read ({exc})"
    try:
        data = json.loads(original)
    except (ValueError, RecursionError) as exc:
        return "error", f"mode config {path}: not valid JSON ({exc})"
    if not isinstance(data, dict):
        return "error", f"mode config {path}: top-level value must be an object"
    try:
        version, modes = _split_mode_config(path, data)
    except ValueError as exc:
        return "error", str(exc)
    if version == MODE_CONFIG_VERSION:
        return "current", f"mode config {path}: already version {version}"

    payload = {"version": MODE_CONFIG_VERSION, "modes": modes}
    try:
        updated = json.dumps(payload, indent=2) + "\n"
    except (ValueError, RecursionError) as exc:
        # A config can parse and still overflow the encoder (#2119).
        return "error", f"mode config {path}: could not write ({exc})"
    backup = path + ".v0"
    if not os.path.exists(backup):
        try:
            with open(backup, "w", encoding="utf-8", newline="") as out:
                out.write(original)
        except OSError as exc:
            return "error", f"mode config {path}: could not write backup ({exc})"
    tmp = os.path.abspath(path) + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as out:
            out.write(updated)
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return "error", f"mode config {path}: could not write ({exc})"
    return "migrated", (
        f"mode config {path}: added version {MODE_CONFIG_VERSION} " f"(backup {backup})"
    )


def check_version(mode_cls, warn=True):
    """Validate one mode class against MODE_API_VERSION, return its version.

    Only a version declared on the class itself counts, and so does one
    inherited from a parent other than the base class: a subclass that
    inherits the base default is an extension written before the field
    existed, and it is admitted as the current version with a warning for
    this cycle instead of silently becoming a future major with the next
    bump. A different declared major is refused, including one inherited
    from a non-base parent (#2355): the hooks it expects are not this
    build's hooks.
    """
    name = getattr(mode_cls, "name", "?")
    declared = mode_cls.__dict__.get("version")
    if declared is None:
        # A subclass may inherit from a parent other than the base class.
        # Treating a v2 parent as the pre-versioning default would launder it
        # into v1 and run it under v1 hooks (#2355). A non-int inherited value
        # is declared too, so it is refused below like a direct declaration.
        for parent in mode_cls.__mro__[1:]:
            inherited = parent.__dict__.get("version")
            if inherited is not None:
                if (
                    isinstance(inherited, bool)
                    or not isinstance(inherited, int)
                    or inherited != MODE_API_VERSION
                ):
                    declared = inherited
                break
    if declared is None:
        if warn:
            print(
                f"Warning: mode {name!r} declares no version of its own; "
                f"admitting as v{MODE_API_VERSION} for this cycle"
            )
        return MODE_API_VERSION
    if isinstance(declared, bool) or not isinstance(declared, int):
        raise ValueError(f"mode {name!r} version {declared!r} must be an integer")
    if declared != MODE_API_VERSION:
        raise ValueError(
            f"mode {name!r} declares API version {declared}; "
            f"this build supports v{MODE_API_VERSION}"
        )
    return declared


def select(name=None, config=None):
    """Build the named mode, or BaseMode when the operator chose none.

    An unknown name fails here rather than silently falling back to base: a
    typo in a CLI flag or config value must be visible at startup, not hidden
    in an open world that merely looks unchanged.
    """
    if not name:
        return BaseMode()
    chosen = str(name).strip().lower()
    if chosen == BaseMode.name:
        return BaseMode()
    known = available()
    if chosen not in known:
        raise ValueError(f"unknown mode {name!r} (available: {known})")
    cls = get(chosen)
    check_version(cls)
    mode_config = (config or {}).get(chosen) or {}
    if not isinstance(mode_config, dict):
        raise ValueError(f"mode config for {chosen!r} must be an object")
    unknown = set(mode_config) - set(cls.config_schema())
    if unknown:
        raise ValueError(
            f"unknown config {sorted(unknown)} for mode {chosen!r} "
            f"(schema: {sorted(cls.config_schema())})"
        )
    return instantiate(chosen, **mode_config)


def isolate(store, name):
    """Return (creating) the isolated ledger for ``name`` in ``store``.

    The engine keeps one ``store`` dict (per character or party);
    each mode sees only ``store[name]``. Modes must not reach into
    sibling keys -- that is the whole separation guarantee.
    """
    if name in store:
        ledger = store[name]
        if not isinstance(ledger, dict):
            raise ValueError(
                f"corrupt ledger for mode {name!r}: expected dict, got "
                f"{type(ledger).__name__}; refusing to wipe a legacy save"
            )
        return ledger
    ledger = {}
    store[name] = ledger
    return ledger

"""Declarative schema for the two operator-editable config files (#63).

Neither loader declares a schema: `src/server.py::_apply_config` and
`src/ml/ml_env.py::_apply_ml_config` both coerce with `type(default)(value)`
and validate nothing else, so a negative tax rate or a 99999 dungeon floor
loads silently. The dashboard editor needs bounds and help text to render
and validate a form, and this is the only place those can live without
teaching the loaders something they do not already do.

Bounds are a floor for catching typos, not a balance opinion. Values here
are rejected only where they are structurally impossible (a negative count,
a percentage over 100, a growth rate below 1). Widening them is a tuning
decision and belongs to the operator.

Every operator-editable value is one named knob in KNOBS below. Both config
loaders, the file writer and the editor read the same Knob, so a knob's name,
placement, bounds and help have a single contract.

Defaults are deliberately absent for server_config.json. The default for a
key is the module global it overrides, and duplicating those numbers here is
how a schema rots: `server.py` resolves them from `globals()`, so a default
can never drift from the code it came from.

The ML keys are the exception, and only because the server cannot resolve
them: reading ml_env's globals would import the whole env (and its torch
side) into the game server for six numbers. ML_DEFAULTS below is pinned
against ml_env by tests/test_server_unit.py, which fails if the module moves.
"""

from decimal import Decimal

# ---------------------------------------------------------------------------
# Bounds + help. type is "int" or "float"; "list" keys take a bracketed
# list of numbers and are validated elementwise.
# ---------------------------------------------------------------------------


def _i(minimum, maximum, help_text, step=1):
    return {
        "type": "int",
        "min": minimum,
        "max": maximum,
        "step": step,
        "help": help_text,
    }


def _f(minimum, maximum, help_text, step=0.01):
    return {
        "type": "float",
        "min": minimum,
        "max": maximum,
        "step": step,
        "help": help_text,
    }


def _pct(help_text):
    """0-100 percentage; stored as a number, not a 0-1 fraction."""
    return {"type": "float", "min": 0.0, "max": 100.0, "step": 0.5, "help": help_text}


def _ratio(help_text):
    """0-1 fraction (tax rate, share of a pool)."""
    return {"type": "float", "min": 0.0, "max": 1.0, "step": 0.01, "help": help_text}


def _list(count, minimum, maximum, help_text):
    return {
        "type": "list",
        "count": count,
        "min": minimum,
        "max": maximum,
        "step": 1,
        "help": help_text,
    }


def _list_upto(count, minimum, maximum, help_text):
    spec = _list(count, minimum, maximum, help_text)
    spec["min_count"] = 1
    return spec


class Knob:
    """One named operator value: its name, file, section and spec."""

    __slots__ = ("name", "file_id", "section", "spec")

    def __init__(self, name, file_id, section, spec):
        self.name = name
        self.file_id = file_id
        self.section = section
        self.spec = spec

    def validate(self, raw):
        """Check one submitted value against this knob's bounds."""
        return validate(self.file_id, self.section, self.name, raw)

    def coerce(self, value, default):
        """Apply a validated value without changing the target global's type.

        A percent spec over an int global stays int, and a tuple curriculum
        default stays a tuple. type(default) is what both loaders did before
        the registry existed, so applying a knob cannot move a global's type.
        """
        return type(default)(value)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

SERVER_SCHEMA = {
    "limits": {
        "MAX_PLAYERS_PER_ROOM": _i(1, 1000, "Characters allowed in one room."),
    },
    "scoring": {
        "ACTION_WINDOW": _i(
            1, 500, "Actions scored per decision window; the agent's move horizon."
        ),
        "MIN_HISTORY_FOR_VARIETY": _i(
            0, 100, "Actions required before variety bonus counts."
        ),
        "MIN_VARIETY": _ratio("Minimum action diversity for the variety bonus."),
        "DIFFICULTY_K": _f(
            0.0001, 1000.0, "Difficulty scaling constant for spawned mobs."
        ),
        "DISCOVERY_POINTS": _i(0, 1000, "Score points for finding a new area."),
        "DISCOVERY_XP": _i(0, 1000, "XP for finding a new area."),
        "DEATH_PENALTY": _f(0.0, 1000.0, "Flat score penalty floor on death."),
        "DEATH_GOLD_DROP_PCT": _i(
            0, 100, "Share of carried gold dropped as a floor pile on death."
        ),
        "DEATH_GOLD_LOST_PCT": _i(
            0, 100, "Share of carried gold destroyed permanently on death."
        ),
        "DEATH_SCORE_PER_GOLD_LOST": _f(
            0.0, 100.0, "Extra score penalty per gold permanently lost."
        ),
        "DEATH_ITEM_DROP_PCT": _i(0, 100, "Share of carried items dropped on death."),
        "SCORE_ENTRY_MAX": _i(1, 1000000, "Leaderboard entries retained."),
        "SCORE_ENTRY_TTL_SECONDS": _i(
            60, 31536000, "Seconds before a leaderboard entry expires."
        ),
    },
    "economy": {
        "TAX_RATE": _ratio("Market tax share of each sale."),
        "TAX_MINIMUM": _i(0, 10000, "Flat minimum tax per sale, in gold."),
        "TREASURY_RESERVE": _f(
            0, 1000000, "Gold the treasury banks before sinking the rest."
        ),
        "BANK_INTEREST_SECONDS": _i(
            1, 604800, "Seconds between interest ticks on banked gold."
        ),
        "BANK_INTEREST_TRANCHE_SIZE": _i(
            1, 1000000000, "Gold in each interest tranche."
        ),
        "BANK_INTEREST_RATES": _list_upto(
            8,
            0,
            100,
            "Interest percent per tranche, highest first; gold past the last tranche earns none.",
        ),
        "BANK_INTEREST_CAP": _i(0, 1000000, "Maximum interest paid per tick, in gold."),
        "BANK_INTEREST_SOURCE": _i(
            0,
            1,
            "0 pays interest from available treasury only; 1 mints new gold.",
        ),
        "TRAINING_DAMAGE_FRACTION": _f(
            0,
            1000000,
            "Share of NPC damage trainees take; 1.0 or more disables dampening.",
        ),
        "MARKET_ORDER_SLOTS_BASE": _i(
            1, 200, "Base sell order slots available to every character."
        ),
        "MARKET_SLOT_PRICE_BASE": _i(
            1, 100000, "Gold cost of one extra market slot at base."
        ),
        "MARKET_ORDER_TTL_SECONDS": _i(
            60, 31536000, "Seconds a sell order stays listed."
        ),
        "BROKER_FEE_PCT": _pct("Agent-to-agent listing fee, percent."),
        "RELIST_FEE_PCT": _pct("Fee to relist an expired order, percent."),
        "INVENTORY_CAP": _i(1, 500, "Item slots carried before the bag is full."),
        "AMMO_EXEMPT_COUNT": _i(
            0, 500, "Ammo stacks that never count against the inventory cap."
        ),
        "STARTING_GOLD": _i(0, 1000000, "Gold every new character begins with."),
        "GROUND_ITEM_CAP": _i(
            1, 10000, "Ground items kept per room; older drops become floor gold."
        ),
        "GROUND_ITEM_TTL_SECONDS": _i(
            60, 31536000, "Seconds a ground drop stays before its value is banked."
        ),
        "GROUND_GOLD_CAP": _i(
            1, 1000000000, "Gold kept in one floor pile; overflow goes to the GM bank."
        ),
        "MOB_EXTRA_SPAWNS": _i(
            0, 20, "Extra hostile instances of each mob template (startup-only)."
        ),
    },
    "commissions": {
        "COMMISSION_MAX_XP": _i(
            0, 100000, "Largest XP reward a single commission may offer."
        ),
        "COMMISSION_MAX_GOLD": _i(
            0, 100000000000000, "Largest gold reward a single commission may offer."
        ),
        "COMMISSION_MAX_KILLS": _i(
            0, 10000, "Largest kill count a single commission may require."
        ),
        "COMMISSION_MAX_OPEN_PER_POSTER": _i(
            1, 100, "Open commissions per poster, per quest type."
        ),
        "COMMISSION_COLLAB_CAP": _i(
            0, 10000, "Contributors allowed on one shared commission."
        ),
        "COMMISSION_TTL_SECONDS": _i(
            60, 31536000, "Seconds before an unfinished commission expires."
        ),
    },
    "guilds": {
        "GUILD_MAX_MEMBERS": _i(1, 1000, "Characters allowed in one guild."),
        "GUILD_MAX_GUILDS": _i(1, 100000, "Guilds the world may keep at once."),
        "GUILD_AUDIT_CAP": _i(1, 100000, "Audit entries kept per guild."),
        "GUILD_INVITE_TTL_SECONDS": _i(
            60, 86400, "Seconds a guild invite stays valid."
        ),
        "GUILD_VAULT_ITEM_CAP": _i(1, 100000, "Items one guild vault may hold."),
        "GUILD_NAME_MIN": _i(1, 64, "Shortest guild name, in characters."),
        "GUILD_NAME_MAX": _i(1, 64, "Longest guild name, in characters."),
    },
    "intel": {
        "INTEL_TTL_SECONDS": _i(
            60, 604800, "Seconds a logged sighting stays queryable."
        ),
        "INTEL_MAX_ENTRIES": _i(1, 100000, "Sightings the pool keeps world-wide."),
        "INTEL_MAX_PER_GUILD": _i(1, 100000, "Sightings one guild may hold."),
        "INTEL_MAX_PER_OBSERVER": _i(1, 100000, "Sightings one character may hold."),
        "INTEL_COALESCE_SECONDS": _i(
            0, 86400, "Identical sightings inside this window replace a row."
        ),
        "INTEL_LIVE_SECONDS": _i(
            1, 3600, "Age ceiling, in seconds, for the live label."
        ),
    },
    "leveling": {
        "XP_BASE": _i(1, 1000000, "XP required for level 2."),
        "XP_GROWTH": _f(1.0, 10.0, "XP curve multiplier per level."),
        "LEVEL_HP_PER_LEVEL": _i(0, 1000, "Max HP gained per level."),
        "LEVEL_ATK_PER_LEVEL": _i(0, 1000, "Attack gained per level."),
        "XP_LOSS_PCT": _pct("Share of level progress lost on death."),
    },
    "dungeon": {
        "DUNGEON_BASE_HP": _i(1, 100000, "Floor-1 monster HP."),
        "DUNGEON_BASE_ATK": _i(0, 10000, "Floor-1 monster attack."),
        "DUNGEON_HP_GROWTH": _f(0.0, 10.0, "HP multiplier per dungeon floor."),
        "DUNGEON_ATK_GROWTH": _f(0.0, 10.0, "Attack multiplier per dungeon floor."),
        "DUNGEON_MAX_FLOOR": _i(1, 1000, "Deepest floor a character may enter."),
        "WARDEN_HP": _i(1, 1000000, "Floor-boss HP."),
        "WARDEN_ATK": _i(0, 100000, "Floor-boss attack."),
        "WARDEN_GOLD": _i(0, 1000000, "Gold the floor boss drops."),
        "WARDEN_RESPAWN_SECONDS": _i(
            1, 86400, "Seconds before a slain floor boss returns."
        ),
        "PARTY_MAX_MEMBERS": _i(1, 100, "Characters allowed in one party."),
        "PARTY_INVITE_TTL_SECONDS": _i(
            10, 86400, "Seconds a party invite stays valid."
        ),
        "DUNGEON_REENTER_DELAY_SECONDS": _i(
            0, 86400, "Cooldown before re-entering the dungeon after a clear."
        ),
        "DUNGEON_REENTER_DELAY_GROWTH_SECONDS": _i(
            0, 86400, "Added re-entry cooldown per floor cleared."
        ),
        "DUNGEON_REENTER_DELAY_MAX_SECONDS": _i(
            0, 604800, "Ceiling on the re-entry cooldown."
        ),
        "DUNGEON_CLEAR_BASE_PTS": _i(0, 100000, "Score for clearing any floor."),
        "DUNGEON_CLEAR_PTS_PER_FLOOR": _i(0, 10000, "Extra score per floor cleared."),
        "DUNGEON_CLEAR_BASE_XP": _i(0, 100000, "XP for clearing any floor."),
        "DUNGEON_CLEAR_XP_PER_FLOOR": _i(0, 10000, "Extra XP per floor cleared."),
    },
    "quests": {
        "QUEST_GUARD_XP": _i(0, 100000, "Guard quest XP reward."),
        "QUEST_GUARD_GOLD": _i(0, 1000000, "Guard quest gold reward."),
        "QUEST_GUARD_POINTS": _i(0, 10000, "Guard quest score reward."),
        "QUEST_DELVER_XP": _i(0, 100000, "Delver quest XP reward."),
        "QUEST_DELVER_GOLD": _i(0, 1000000, "Delver quest gold reward."),
        "QUEST_DELVER_POINTS": _i(0, 10000, "Delver quest score reward."),
        "QUEST_DELVER_FLOORS": _i(1, 1000, "Dungeon floors a delver must clear."),
        "QUEST_REMEDY_XP": _i(0, 100000, "Remedy quest XP reward."),
        "QUEST_REMEDY_GOLD": _i(0, 1000000, "Remedy quest gold reward."),
        "QUEST_REMEDY_POINTS": _i(0, 10000, "Remedy quest score reward."),
        "QUEST_TONIC_XP": _i(0, 100000, "Tonic quest XP reward."),
        "QUEST_TONIC_GOLD": _i(0, 1000000, "Tonic quest gold reward."),
        "QUEST_TONIC_POINTS": _i(0, 10000, "Tonic quest score reward."),
    },
}

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

ML_SCHEMA = {
    "reward_shaping": {
        "SOCIAL_PER_ALLY": _f(
            0.0,
            100.0,
            "Per-step reward per ally beyond self; reward for staying in a party.",
        ),
        "FORMATION_BONUS": _f(
            0.0, 100.0, "One-time bonus for joining or forming a party."
        ),
        "FORMATION_COOLDOWN_STEPS": _i(
            1,
            1000000,
            "Env steps between formation bonuses, so cycling cannot farm it.",
        ),
        "XP_LEVEL_BONUS": _f(
            0.0, 100.0, "Extra reward per level-up in xp reward mode."
        ),
        "ECON_INV_LAMBDA": _f(
            0.0, 100.0, "Weight of inventory-value delta in econ reward mode."
        ),
    },
    "curriculum": {
        "CURRICULUM_THRESHOLDS": _list(
            4, 0, 100000, "Min score to enter rats, dungeons, crafting, full."
        ),
    },
}

# File id -> (schema, label, relative path for the operator's benefit).
FILES = {
    "server": {
        "schema": SERVER_SCHEMA,
        "label": "server_config.json",
        "path": "server_config.json",
        "restart": "Restart the server to apply these values.",
    },
    "ml": {
        "schema": ML_SCHEMA,
        "label": "ml/ml_config.json",
        "path": "ml/ml_config.json",
        "restart": "Restart training to apply these values.",
    },
}


def _build_knobs():
    registry = {}
    for file_id, meta in FILES.items():
        for section, keys in meta["schema"].items():
            for name, spec in keys.items():
                registry[name] = Knob(name, file_id, section, spec)
    return registry


KNOBS = _build_knobs()


def knob(file_id, section, name):
    """The named knob at a file/section/key, or None when it is not one."""
    found = KNOBS.get(name)
    if found is not None and found.file_id == file_id and found.section == section:
        return found
    return None


def knob_by_name(file_id, name):
    """The named knob in a file, ignoring nesting (the server's loader)."""
    found = KNOBS.get(name)
    if found is not None and found.file_id == file_id:
        return found
    return None


# ---------------------------------------------------------------------------
# Presets. Each is a value set, not a rule change: applying one stages values
# into the form for review. Nothing is written until the operator saves.
# ---------------------------------------------------------------------------

PRESETS = [
    {
        "name": "Balanced",
        "help": "Shipped defaults for the training-facing keys. Restores them to code defaults.",
        "values": {
            "server": {
                "scoring.DISCOVERY_POINTS": None,
                "scoring.DISCOVERY_XP": None,
                "scoring.DEATH_PENALTY": None,
                # Every key another preset touches is reset here too, or the
                # other preset's value survives a switch to Balanced (#2116).
                "scoring.DEATH_GOLD_LOST_PCT": None,
                "leveling.XP_LOSS_PCT": None,
                "economy.BROKER_FEE_PCT": None,
                "economy.INVENTORY_CAP": None,
                "economy.MARKET_ORDER_SLOTS_BASE": None,
                "economy.MARKET_SLOT_PRICE_BASE": None,
                "economy.RELIST_FEE_PCT": None,
            },
            "ml": {
                "reward_shaping.SOCIAL_PER_ALLY": None,
                "reward_shaping.FORMATION_BONUS": None,
                "reward_shaping.FORMATION_COOLDOWN_STEPS": None,
                "reward_shaping.XP_LEVEL_BONUS": None,
                "reward_shaping.ECON_INV_LAMBDA": None,
                "curriculum.CURRICULUM_THRESHOLDS": None,
            },
        },
    },
    {
        "name": "Fast Training",
        "help": "Reward staying alive and grouped, and open the curriculum earlier, "
        "so an agent reaches the full world in fewer steps.",
        "values": {
            "server": {
                "scoring.DEATH_PENALTY": 2.0,
                "scoring.DEATH_GOLD_LOST_PCT": 0.0,
                "leveling.XP_LOSS_PCT": 2.0,
            },
            "ml": {
                "reward_shaping.SOCIAL_PER_ALLY": 0.15,
                "reward_shaping.FORMATION_BONUS": 1.0,
                "reward_shaping.FORMATION_COOLDOWN_STEPS": 200,
                "curriculum.CURRICULUM_THRESHOLDS": [0, 5, 15, 30],
            },
        },
    },
    {
        "name": "Economy Focus",
        "help": "Weight inventory value over raw score, and widen the market so "
        "agents can actually trade the goods they farm.",
        "values": {
            "server": {
                "economy.MARKET_ORDER_SLOTS_BASE": 6,
                "economy.MARKET_SLOT_PRICE_BASE": 25,
                "economy.BROKER_FEE_PCT": 2.0,
                "economy.RELIST_FEE_PCT": 2.0,
                "economy.INVENTORY_CAP": 40,
            },
            "ml": {
                "reward_shaping.ECON_INV_LAMBDA": 3.0,
            },
        },
    },
]


# Code defaults for ml_config.json keys, copied from ml/ml_env.py. Pinned by
# test, not by import: the game server must not import the ML env.
ML_DEFAULTS = {
    "SOCIAL_PER_ALLY": 0.05,
    "FORMATION_BONUS": 0.5,
    "FORMATION_COOLDOWN_STEPS": 500,
    "XP_LEVEL_BONUS": 5.0,
    "ECON_INV_LAMBDA": 1.0,
    "CURRICULUM_THRESHOLDS": [0, 10, 30, 60],
}


def field_spec(file_id, section, key):
    """Spec for one key, or None when the key is not in the schema."""
    found = knob(file_id, section, key)
    return found.spec if found is not None else None


def sections(file_id):
    """Ordered [(section, [key, ...])] for a file."""
    grouped = {}
    for found in KNOBS.values():
        if found.file_id == file_id:
            grouped.setdefault(found.section, []).append(found.name)
    return list(grouped.items())


def validate(file_id, section, key, raw):
    """Coerce and bounds-check one submitted value.

    Returns (value, None) or (None, error). Deliberately mirrors what the
    loaders can actually accept: an int-typed global rejects 2.5 rather than
    silently truncating it through `type(default)(value)`, because a form that
    shows 2.5 in the box and saves 2 in the file is worse than a refusal.
    """
    spec = field_spec(file_id, section, key)
    if spec is None:
        return None, f"unknown key {section}.{key}"
    kind = spec["type"]

    if kind == "list":
        text = str(raw).strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        parts = [p.strip() for p in text.split(",")]
        if text and any(not part for part in parts):
            return None, f"{key}: empty element in list"
        if "min_count" in spec:
            if not spec["min_count"] <= len(parts) <= spec["count"]:
                return None, f"{key} needs {spec['min_count']}-{spec['count']} numbers"
        elif len(parts) != spec["count"]:
            return None, f"{key} needs exactly {spec['count']} numbers"
        out = []
        for part in parts:
            # float() first, then narrow: int("1e2") is a ValueError, so
            # testing for a decimal point and otherwise calling int() would
            # reject a number JSON itself accepts.
            try:
                number = float(part)
            except ValueError:
                return None, f"{key}: {part!r} is not a number"
            out.append(int(number) if number.is_integer() else number)
        for item in out:
            if not spec["min"] <= item <= spec["max"]:
                return None, f"{key}: {item} outside {spec['min']}-{spec['max']}"
        return out, None

    text = str(raw).strip()
    if not text:
        return None, f"{key} is empty"
    if kind == "int":
        try:
            value = int(text, 10)
        except ValueError:
            return None, f"{key} must be a whole number"
    else:
        try:
            value = float(text)
        except ValueError:
            return None, f"{key} must be a number"
    if not spec["min"] <= value <= spec["max"]:
        return None, f"{key}: {value} outside {spec['min']}-{spec['max']}"
    return value, None


def _float_text(value):
    """Float spelling that json.load reads back as the same value.

    repr supplies the shortest round-trip form. Negative exponents expand
    to plain decimal so small values read like a hand-edited config, while
    larger exponents stay compact.
    """
    text = repr(float(value))
    if "e-" in text:
        text = format(Decimal(text), "f")
    return text


def format_value(spec, value):
    """Render a value the way the file should spell it.

    Floats keep a decimal point (2.0, not 2) and use a spelling that
    round-trips through json.load. The writer compares the parsed value
    with the submitted one before it writes.
    """
    if spec["type"] == "list":
        return (
            "["
            + ", ".join(
                (_float_text(v) if isinstance(v, float) else str(v)) for v in value
            )
            + "]"
        )
    if spec["type"] == "float":
        return _float_text(value)
    return str(int(value))


# ---------------------------------------------------------------------------
# The 1.0 file envelope. Both operator files carry a top-level "version": 1.
# A file without it is the pre-1.0 (v0) shape and is read as v0 in memory; a
# version this build does not know is refused rather than half-read.
# ---------------------------------------------------------------------------

CONFIG_VERSION = 1
META_KEYS = ("_comment", "version")


class ConfigError(ValueError):
    """A config file that must stop startup instead of falling back."""


def check_version(file_id, data, label=None):
    """The envelope version of one parsed file: 0 when absent, 1 today.

    label names the file in the error; an overlay must not be reported as the
    file it replaces (#2027).
    """
    label = label or FILES[file_id]["label"]
    version = data.get("version", 0)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ConfigError(f"{label}: version must be an integer, got {version!r}")
    if version < 0 or version > CONFIG_VERSION:
        raise ConfigError(
            f"{label}: version {version} is not supported "
            f"by this build (it reads version {CONFIG_VERSION})"
        )
    return version


def entries(file_id, data, label=None):
    """Yield (Knob, value) for every operator entry, enforcing the contract.

    The 1.0 contract: only known sections and keys, correctly nested, with
    values inside the knob's bounds. Anything else raises ConfigError naming
    the file, section, key and value, because a silent fallback to the
    default is how a typo runs for months. A missing "version" is the v0
    shape and stays readable.
    """
    label = label or FILES[file_id]["label"]
    if not isinstance(data, dict):
        raise ConfigError(
            f"{label}: top-level value must be an object, " f"got {type(data).__name__}"
        )
    check_version(file_id, data, label)
    known_sections = {
        entry.section for entry in KNOBS.values() if entry.file_id == file_id
    }
    other_sections = {
        entry.section for entry in KNOBS.values() if entry.file_id != file_id
    }
    for section, body in data.items():
        if section in META_KEYS:
            continue
        if section not in known_sections:
            hint = (
                " (it belongs to the other config file)"
                if section in other_sections
                else " (check spelling/nesting)"
            )
            raise ConfigError(f"{label}: unknown section {section!r}{hint}")
        if not isinstance(body, dict):
            raise ConfigError(
                f"{label}: section {section!r} must be an object, got {body!r}"
            )
        for key, raw in body.items():
            if key == "_comment":
                continue
            entry = knob(file_id, section, key)
            if entry is None:
                misplaced = knob_by_name(file_id, key)
                if misplaced is not None:
                    raise ConfigError(
                        f"{label}: {key} = {raw!r} is under {section!r}; "
                        f"it belongs to {misplaced.section!r}"
                    )
                raise ConfigError(
                    f"{label}: unknown key {section}.{key} = {raw!r} "
                    f"(check spelling/nesting)"
                )
            if entry.spec["type"] == "list":
                if isinstance(raw, tuple):
                    raw = list(raw)
                if not isinstance(raw, list):
                    raise ConfigError(
                        f"{label}: {section}.{key} = {raw!r} must be a JSON list"
                    )
            value, error = entry.validate(raw)
            if error is not None:
                raise ConfigError(f"{label}: {section}.{key} = {raw!r}: {error}")
            yield entry, value

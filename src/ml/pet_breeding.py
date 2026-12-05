"""Gated companion breeding math for issue #304.

Readiness is the active pet's hp fraction, so breeding adds no energy currency
and no refill path. The gold cost leaves both owners' purses and reaches the
server treasury through the existing sink. Only numbers for the companion
record live here; the server owns the store, the players and the treasury.
"""

import math

from ml import evolution

DEFAULT_TRAIT_NAMES = ("carry_beast", "gentle_blessing", "pack_fervor")
TRAIT_BOUNDS = (0.0, 1.0)
CAP_HARD_BOUNDS = {"max_activation": (0.0, 10.0), "max_energy": (0.0, 100.0)}
DEFAULT_CAPS = {"max_activation": 2.0, "max_energy": 50.0}

READINESS_MIN = 0.6
TRAIT_SYNC_WINDOW = 0.25
BREED_GOLD_COST = 40
WEAKER_SURCHARGE = 0.5


def _finite(value, default):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def normalize_traits(raw, names=None):
    """Keep only bounded, finite passive values; default the rest to full."""
    keys = tuple(sorted(names)) if names else DEFAULT_TRAIT_NAMES
    source = raw if isinstance(raw, dict) else {}
    result = {key: 1.0 for key in keys}
    for key, value in source.items():
        if key in result:
            lo, hi = TRAIT_BOUNDS
            result[key] = min(hi, max(lo, _finite(value, 1.0)))
    return result


def normalize_caps(raw):
    """Keep only bounded, finite caps; default the rest."""
    source = raw if isinstance(raw, dict) else {}
    result = dict(DEFAULT_CAPS)
    for key, value in source.items():
        if key in result:
            lo, hi = CAP_HARD_BOUNDS[key]
            result[key] = min(hi, max(lo, _finite(value, DEFAULT_CAPS[key])))
    return result


def readiness(hp, max_hp):
    """Energy equivalent for the gate and the cost split, in [0, 1]."""
    if max_hp <= 0:
        return 0.0
    return min(1.0, max(0.0, _finite(hp, 0.0) / float(max_hp)))


def parent_cost(hp, max_hp, base=BREED_GOLD_COST):
    """A weaker parent pays relatively more: base * (1 + 0.5 * (1 - energy))."""
    return int(round(base * (1.0 + WEAKER_SURCHARGE * (1.0 - readiness(hp, max_hp)))))


def traits_synced(first, second):
    """Both parents must carry the same passives inside a bounded window."""
    if not first or not second or set(first) != set(second):
        return False
    return all(abs(first[key] - second[key]) <= TRAIT_SYNC_WINDOW for key in first)


def breed_traits(first, second, rng=None):
    """Blend both parents' passives, then mutate inside the trait bounds."""
    return evolution.inherit_traits(first, second, rng)


def breed_caps(parent, rng=None):
    """Drift one parent's caps inside the shared hard bounds."""
    return evolution.inherit_caps(parent, rng, hard_bounds=CAP_HARD_BOUNDS)

"""Offline inheritance helpers for evolvable traits and caps (#305, #306).

Both helpers are pure and take an injected RNG, so a caller can replay a
lineage exactly. They operate on plain mappings of names to numbers and
never read or write game state.
"""

import math
import random
from collections.abc import Mapping

DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 9.0
DEFAULT_MUTATION_SCALE = 0.1
DEFAULT_DRIFT = 0.05
DEFAULT_TRAIT_BOUNDS = (0.0, 1.0)


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _number_map(source, label):
    if not isinstance(source, Mapping):
        raise ValueError(f"{label} must be a mapping of names to numbers")
    result = {}
    for key, value in source.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{label} has a non-string name")
        result[key] = _number(value, f"{label}[{key!r}]")
    return result


def _pair(value, label):
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise ValueError(f"{label} must be a (lo, hi) pair")
    if len(value) != 2:
        raise ValueError(f"{label} must be a (lo, hi) pair")
    lo = _number(value[0], f"{label} lo")
    hi = _number(value[1], f"{label} hi")
    if lo >= hi:
        raise ValueError(f"{label} lo must be below hi")
    return lo, hi


def _bounds_map(bounds, label):
    if bounds is None:
        return {}
    if not isinstance(bounds, Mapping):
        raise ValueError(f"{label} must be a mapping of names to (lo, hi)")
    result = {}
    for key, value in bounds.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{label} has a non-string name")
        result[key] = _pair(value, f"{label}[{key!r}]")
    return result


def _clamp(value, lo, hi):
    return min(hi, max(lo, value))


def inherit_traits(
    parent_a,
    parent_b,
    rng=None,
    *,
    bounds=None,
    default_bounds=DEFAULT_TRAIT_BOUNDS,
    alpha=DEFAULT_ALPHA,
    beta=DEFAULT_BETA,
    mutation_scale=DEFAULT_MUTATION_SCALE,
):
    """Blend two parents per trait, then apply a beta-skewed mutation.

    Each shared trait takes a uniform interpolation between the parents.
    A trait held by one parent is inherited unchanged apart from mutation.
    Mutation magnitude is a Beta(alpha, beta) draw times mutation_scale
    times the trait's bound width; its sign is a fair coin. Alpha=1 and
    beta=9 make small changes common and large ones rare. Results are
    clamped to the trait bounds. Malformed parents, bounds or parameters
    raise ValueError.
    """
    first = _number_map(parent_a, "parent_a")
    second = _number_map(parent_b, "parent_b")
    limits = _bounds_map(bounds, "bounds")
    fallback_lo, fallback_hi = _pair(default_bounds, "default_bounds")
    alpha = _number(alpha, "alpha")
    beta = _number(beta, "beta")
    mutation_scale = _number(mutation_scale, "mutation_scale")
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("alpha and beta must be positive")
    if mutation_scale < 0.0:
        raise ValueError("mutation_scale must not be negative")

    for source, label in ((first, "parent_a"), (second, "parent_b")):
        for key, value in source.items():
            lo, hi = limits.get(key, (fallback_lo, fallback_hi))
            if not lo <= value <= hi:
                raise ValueError(f"{label}[{key!r}] is outside its bounds")

    chooser = random if rng is None else rng
    result = {}
    for key in sorted(first.keys() | second.keys()):
        lo, hi = limits.get(key, (fallback_lo, fallback_hi))
        if key in first and key in second:
            weight = chooser.uniform(0.0, 1.0)
            value = first[key] + (second[key] - first[key]) * weight
        else:
            value = first.get(key, second.get(key))
        if mutation_scale:
            magnitude = chooser.betavariate(alpha, beta) * mutation_scale * (hi - lo)
            value += -magnitude if chooser.random() < 0.5 else magnitude
        result[key] = _clamp(value, lo, hi)
    return result


def inherit_caps(parent_caps, rng=None, *, hard_bounds, drift=DEFAULT_DRIFT):
    """Inherit caps with a small multiplicative drift inside hard bounds.

    Each cap moves by a uniform factor in [1 - drift, 1 + drift], then is
    clamped to its hard bound. Parent caps must be finite and within those
    bounds, and every cap must have a bound. Malformed input raises
    ValueError; bounded output is guaranteed.
    """
    parent = _number_map(parent_caps, "parent_caps")
    limits = _bounds_map(hard_bounds, "hard_bounds")
    drift = _number(drift, "drift")
    if not 0.0 <= drift <= 1.0:
        raise ValueError("drift must be between 0 and 1")

    for key, value in parent.items():
        if key not in limits:
            raise ValueError(f"no hard bounds for cap {key!r}")
        lo, hi = limits[key]
        if not lo <= value <= hi:
            raise ValueError(f"parent_caps[{key!r}] is outside its hard bounds")

    chooser = random if rng is None else rng
    result = {}
    for key in sorted(parent):
        lo, hi = limits[key]
        factor = 1.0 + chooser.uniform(-drift, drift)
        result[key] = _clamp(parent[key] * factor, lo, hi)
    return result

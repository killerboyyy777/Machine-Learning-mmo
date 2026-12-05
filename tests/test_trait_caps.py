"""Trait inheritance and evolvable cap helpers (#305, #306).

Run from the repo root:  python tests/test_trait_caps.py

The scripted RNG fixes every draw so blend, mutation and drift are exact.
A seeded RNG checks the Beta(1, 9) shape without depending on wall time.
"""

import math
import os
import random
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml import evolution  # noqa: E402


class ScriptedRng:
    def __init__(self, uniform=(), betavariate=(), random_draws=()):
        self.uniform_values = list(uniform)
        self.beta_values = list(betavariate)
        self.random_values = list(random_draws)

    @staticmethod
    def _take(values):
        assert values, "RNG script exhausted"
        return values.pop(0)

    def uniform(self, low, high):
        return low + (high - low) * self._take(self.uniform_values)

    def betavariate(self, alpha, beta):
        assert (alpha, beta) == (1.0, 9.0)
        return self._take(self.beta_values)

    def random(self):
        return self._take(self.random_values)


def close(actual, expected):
    assert abs(actual - expected) < 1e-9, (actual, expected)


def rejects(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"expected ValueError from {fn.__name__}")


def test_two_parent_blend():
    rng = ScriptedRng(uniform=[0.25, 0.75])
    out = evolution.inherit_traits(
        {"speed": 0.2, "armor": 0.8},
        {"speed": 0.6, "armor": 0.4},
        rng,
        mutation_scale=0.0,
    )
    assert set(out) == {"speed", "armor"}
    close(out["armor"], 0.7)
    close(out["speed"], 0.5)
    assert not rng.beta_values and not rng.random_values

    rng = ScriptedRng(uniform=[0.5], betavariate=[0.5, 0.0], random_draws=[0.9, 0.1])
    out = evolution.inherit_traits(
        {"speed": 0.2},
        {"speed": 0.6, "armor": 0.4},
        rng,
        mutation_scale=0.1,
    )
    close(out["armor"], 0.45)
    close(out["speed"], 0.4)

    rng = ScriptedRng(uniform=[0.5], betavariate=[0.5], random_draws=[0.9])
    out = evolution.inherit_traits(
        {"size": 4.0},
        {"size": 4.0},
        rng,
        bounds={"size": (0.0, 10.0)},
        mutation_scale=0.1,
    )
    close(out["size"], 4.5)

    rng = ScriptedRng(uniform=[0.5], betavariate=[1.0], random_draws=[0.9])
    out = evolution.inherit_traits({"x": 0.95}, {"x": 0.95}, rng, mutation_scale=0.2)
    close(out["x"], 1.0)

    rng = ScriptedRng(uniform=[0.5], betavariate=[1.0], random_draws=[0.1])
    out = evolution.inherit_traits({"x": 0.05}, {"x": 0.05}, rng, mutation_scale=0.2)
    close(out["x"], 0.0)

    first = evolution.inherit_traits({"x": 0.2}, {"x": 0.8}, random.Random(23))
    second = evolution.inherit_traits({"x": 0.2}, {"x": 0.8}, random.Random(23))
    assert first == second


def test_beta_skew():
    small = evolution.inherit_traits(
        {"x": 0.5},
        {"x": 0.5},
        ScriptedRng(uniform=[0.5], betavariate=[0.02], random_draws=[0.9]),
        mutation_scale=0.2,
    )
    large = evolution.inherit_traits(
        {"x": 0.5},
        {"x": 0.5},
        ScriptedRng(uniform=[0.5], betavariate=[0.98], random_draws=[0.9]),
        mutation_scale=0.2,
    )
    close(small["x"], 0.504)
    close(large["x"], 0.696)
    assert large["x"] - 0.5 > 30 * (small["x"] - 0.5)

    rng = random.Random(700)
    values = [
        evolution.inherit_traits(
            {"x": 0.0},
            {"x": 0.0},
            rng,
            bounds={"x": (-1000.0, 1000.0)},
            mutation_scale=1.0,
        )["x"]
        for _ in range(5000)
    ]
    large_count = sum(abs(value) > 1000.0 for value in values)
    assert large_count < 50, large_count
    mean = sum(abs(value) for value in values) / len(values)
    assert 180.0 < mean < 220.0, mean


def test_cap_clamp_and_reject():
    bounds = {"max_energy": (0.0, 103.0), "max_activation": (0.0, 10.0)}
    caps = {"max_energy": 100.0, "max_activation": 2.0}
    out = evolution.inherit_caps(
        caps, ScriptedRng(uniform=[1.0, 1.0]), hard_bounds=bounds
    )
    close(out["max_energy"], 103.0)
    close(out["max_activation"], 2.1)

    out = evolution.inherit_caps(
        caps, ScriptedRng(uniform=[0.0, 0.0]), hard_bounds=bounds, drift=0.05
    )
    close(out["max_energy"], 95.0)
    close(out["max_activation"], 1.9)

    first = evolution.inherit_caps(caps, random.Random(11), hard_bounds=bounds)
    second = evolution.inherit_caps(caps, random.Random(11), hard_bounds=bounds)
    assert first == second

    rejects(
        evolution.inherit_caps,
        {"max_energy": 200.0},
        ScriptedRng(),
        hard_bounds=bounds,
    )
    rejects(
        evolution.inherit_caps,
        {"unknown": 1.0},
        ScriptedRng(),
        hard_bounds=bounds,
    )
    rejects(
        evolution.inherit_caps,
        caps,
        ScriptedRng(),
        hard_bounds={"max_energy": (10.0, 5.0)},
    )
    rejects(evolution.inherit_caps, caps, ScriptedRng(), hard_bounds=bounds, drift=1.5)


def test_bad_input():
    good = {"x": 0.5}
    rejects(evolution.inherit_traits, None, good)
    rejects(evolution.inherit_traits, good, [("x", 0.5)])
    rejects(evolution.inherit_traits, {1: 0.5}, good)
    rejects(evolution.inherit_traits, {"x": "0.5"}, good)
    rejects(evolution.inherit_traits, {"x": True}, good)
    rejects(evolution.inherit_traits, {"x": math.nan}, good)
    rejects(evolution.inherit_traits, {"x": math.inf}, good)
    rejects(evolution.inherit_traits, {"x": 10**400}, good)
    rejects(evolution.inherit_traits, good, good, bounds=["bad"])
    rejects(evolution.inherit_traits, good, good, bounds={"x": (1.0, 0.0)})
    rejects(evolution.inherit_traits, good, good, default_bounds=(1.0, 1.0))
    rejects(evolution.inherit_traits, {"x": 2.0}, good)
    rejects(evolution.inherit_traits, good, good, alpha=0.0)
    rejects(evolution.inherit_traits, good, good, beta=-1.0)
    rejects(evolution.inherit_traits, good, good, mutation_scale=-0.1)

    rejects(evolution.inherit_caps, None, hard_bounds={"x": (0.0, 1.0)})
    rejects(evolution.inherit_caps, {"x": math.nan}, hard_bounds={"x": (0.0, 1.0)})
    rejects(evolution.inherit_caps, {"x": False}, hard_bounds={"x": (0.0, 1.0)})
    rejects(evolution.inherit_caps, good, hard_bounds={"x": (1.0, 1.0)})
    rejects(evolution.inherit_caps, good, hard_bounds={"x": (0.0, 1.0)}, drift=-0.1)


if __name__ == "__main__":
    test_two_parent_blend()
    test_beta_skew()
    test_cap_clamp_and_reject()
    test_bad_input()
    print("TRAIT_CAPS_OK")

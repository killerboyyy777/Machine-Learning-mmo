"""Arena tournaments and seasons (issue #66).

Run from the repo root:  python tests/test_arena_tournament.py

A tournament is a seeded bracket over a fixed population; a season closes
after a set number of matches and the next one carries ratings forward. The
state is its own versioned file, so it never rewrites the arena ladder or a
checkpoint. Ratings are rated with the same Elo expectation the ladder uses,
and a fixed population under a fixed result function converges across
seasons.
"""

import json
import os
import random
import sys
import tempfile

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml.modes import BaseMode, isolate, select
from ml.modes import tournament as t

POPULATION = [f"P{index}" for index in range(8)]
SKILL = {name: index for index, name in enumerate(POPULATION)}


def fixed_result(a, b, _rng):
    return 1.0 if SKILL[a] > SKILL[b] else 0.0


def ordered_names(state):
    return [row["name"] for row in t.standings(state)]


def spread(state):
    table = t.standings(state)
    return round(table[0]["rating"] - table[-1]["rating"], 2)


# --- A bracket is seeded from a private stream -----------------------------
state = t.new_state()
random.seed(99)
before = random.getstate()
bracket, closed = t.run_tournament(
    state, POPULATION, seed=7, outcome=fixed_result, matches_per_season=21
)
assert random.getstate() == before, "tournament moved the global RNG stream"
assert bracket["seed"] == 7 and len(bracket["entrants"]) == 8
assert bracket["champion"] == "P7", bracket["champion"]
assert [len(r["matches"]) for r in bracket["rounds"]] == [4, 2, 1]
assert closed is None, "one bracket must not close a 21-match season"
assert state["season"] == 1 and state["season_matches"] == 7
assert sum(row["rating"] for row in state["ratings"].values()) == 8000.0
print("BRACKET_PRIVATE_RNG_OK")

same = t.new_state()
same_bracket, _ = t.run_tournament(
    same, POPULATION, seed=7, outcome=fixed_result, matches_per_season=21
)
assert same_bracket == bracket, "same seed gave a different bracket"
assert same["ratings"] == state["ratings"], "same seed gave different ratings"
other = t.new_state()
other_bracket, _ = t.run_tournament(
    other, POPULATION, seed=8, outcome=fixed_result, matches_per_season=21
)
assert other_bracket != bracket, "a different seed gave the same bracket"
print("BRACKET_DETERMINISM_OK")

# --- State does not leak between runs or mode switches ---------------------
fresh = t.new_state()
assert fresh["ratings"] == {} and fresh["history"] == []
assert fresh is not state and fresh["ratings"] is not state["ratings"]
arena_mode = select("arena")
base_mode = select("base")
assert isinstance(base_mode, BaseMode)
assert arena_mode.initial_state() == {
    "arena_score": 0.0,
    "kills": 0,
    "deaths": 0,
    "streak": 0,
}
assert base_mode.initial_state() == {}
assert "history" not in arena_mode.initial_state()
assert "tournaments" not in arena_mode.initial_state()
store = {}
assert isolate(store, "arena") is not isolate(store, "base")
assert select("arena").initial_state() == arena_mode.initial_state()
print("STATE_ISOLATION_OK")

# --- A full season rotates once and carries ratings forward ---------------
season_state = t.new_state()
summaries = []
for index in range(3):
    _, closed = t.run_tournament(
        season_state,
        POPULATION,
        seed=100 + index,
        outcome=fixed_result,
        matches_per_season=21,
    )
    if closed is not None:
        summaries.append(closed)
assert len(summaries) == 1 and summaries[0]["season"] == 1
assert summaries[0]["matches"] == 21
assert season_state["season"] == 2 and season_state["season_matches"] == 0
assert [row["name"] for row in summaries[0]["standings"]] == ordered_names(
    season_state
), "rotation changed ratings"
assert t.rotate_season(t.new_state()) is None
print("SEASON_ROTATION_OK")

# --- Ratings converge under one fixed population over several seasons -----
converged = t.new_state()
season_order = []
season_spread = []
season_changes = []
previous = None
for season in range(1, 7):
    for bout in range(3):
        t.run_tournament(
            converged,
            POPULATION,
            seed=1000 + season * 10 + bout,
            outcome=fixed_result,
            matches_per_season=21,
        )
    assert converged["season"] == season + 1, converged["season"]
    table = t.standings(converged)
    season_order.append([row["name"] for row in table])
    season_spread.append(spread(converged))
    if previous is not None:
        season_changes.append(
            round(
                max(abs(row["rating"] - previous[row["name"]]) for row in table),
                2,
            )
        )
    previous = {row["name"]: row["rating"] for row in table}

expected = list(reversed(POPULATION))
assert season_order[-1] == expected, season_order[-1]
assert season_order[-2] == season_order[-1], "ordering must settle across seasons"
assert converged["clamps"] == 0, converged["clamps"]
assert sum(row["rating"] for row in converged["ratings"].values()) == 8000.0
assert season_spread[0] < season_spread[-1], season_spread
assert season_changes[-1] < season_changes[0], season_changes
assert len(converged["past_seasons"]) == 6 and len(converged["tournaments"]) == 18
print("RATING_CONVERGENCE_OK")
print(f"SEASON_SPREADS={season_spread}")
print(f"SEASON_CHANGES={season_changes}")

# --- State file is versioned and does not touch other save formats ---------
with tempfile.TemporaryDirectory(prefix="arena-season-") as tmp:
    path = os.path.join(tmp, "arena_tournaments.json")
    ladder = os.path.join(tmp, "arena.json")
    with open(ladder, "w", encoding="utf-8") as handle:
        handle.write('{"version": 1, "ratings": {"keep": {"rating": 1111}}}')
    ladder_before = open(ladder, encoding="utf-8").read()

    assert t.save_state(converged, path)
    loaded = t.load_state(path)
    assert loaded == converged, "state file did not round-trip"
    assert open(ladder, encoding="utf-8").read() == ladder_before
    assert json.load(open(path, encoding="utf-8"))["version"] == t.STATE_VERSION

    legacy = {
        "season": 4,
        "ratings": {"p1": {"name": "P1", "rating": 1234.5, "matches": 9}},
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(legacy, handle)
    migrated = t.load_state(path)
    assert migrated["version"] == t.STATE_VERSION, migrated
    assert migrated["season"] == 4 and migrated["ratings"]["p1"]["rating"] == 1234.5
    assert migrated["history"] == [] and migrated["ratings"]["p1"]["matches"] == 9

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {"version": t.STATE_VERSION, "tournaments": [{"id": 5, "season": 2}]},
            handle,
        )
    numbered = t.load_state(path)
    assert numbered["next_tournament"] == 6, numbered["next_tournament"]
    new_bracket, _ = t.run_tournament(
        numbered, POPULATION, seed=3, outcome=fixed_result
    )
    assert new_bracket["id"] == 6, new_bracket["id"]

    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"version": t.STATE_VERSION + 1, "ratings": {"p1": {}}}, handle)
    assert t.load_state(path) == t.new_state(), "future version was trusted"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{not json")
    assert t.load_state(path) == t.new_state(), "corrupt file was trusted"
    assert t.load_state(os.path.join(tmp, "absent.json")) == t.new_state()
print("STATE_FILE_VERSION_OK")

print("ALL_ARENA_TOURNAMENT_OK")

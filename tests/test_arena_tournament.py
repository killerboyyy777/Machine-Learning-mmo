"""Arena tournaments and seasons (issue #66).

Run from the repo root:  python tests/test_arena_tournament.py

A tournament is a seeded bracket over a fixed population; a season closes
after a set number of matches and the next one carries ratings forward. The
state is its own versioned file, nesting one league record, so it never
rewrites the arena ladder or a checkpoint. Ratings use the same Elo
expectation the ladder uses, and a fixed population under a fixed result
function converges across seasons.
"""

import json
import os
import random
import sys
import tempfile
import time

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml.league import DEFAULT_RATING, LeagueBook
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
assert state["league"]["season"] == 1 and state["league"]["season_matches"] == 7
assert sum(row["rating"] for row in state["league"]["ratings"].values()) == 8000.0
print("BRACKET_PRIVATE_RNG_OK")

same = t.new_state()
same_bracket, _ = t.run_tournament(
    same, POPULATION, seed=7, outcome=fixed_result, matches_per_season=21
)
assert same_bracket == bracket, "same seed gave a different bracket"
assert (
    same["league"]["ratings"] == state["league"]["ratings"]
), "same seed gave different ratings"
other = t.new_state()
other_bracket, _ = t.run_tournament(
    other, POPULATION, seed=8, outcome=fixed_result, matches_per_season=21
)
assert other_bracket != bracket, "a different seed gave the same bracket"
print("BRACKET_DETERMINISM_OK")

# --- State does not leak between runs or mode switches ---------------------
fresh = t.new_state()
assert fresh["league"]["ratings"] == {} and fresh["history"] == []
assert (
    fresh is not state and fresh["league"]["ratings"] is not state["league"]["ratings"]
)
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
assert (
    season_state["league"]["season"] == 2
    and season_state["league"]["season_matches"] == 0
)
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
    assert converged["league"]["season"] == season + 1, converged["league"]["season"]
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
assert converged["league"]["clamps"] == 0, converged["league"]["clamps"]
assert sum(row["rating"] for row in converged["league"]["ratings"].values()) == 8000.0
assert season_spread[0] < season_spread[-1], season_spread
assert season_changes[-1] < season_changes[0], season_changes
assert (
    len(converged["league"]["past_seasons"]) == 6
    and len(converged["tournaments"]) == 18
)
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

    # A backup from a newer build is that build's only copy: no rotation over
    # it (#2168).
    future_backup = {"version": t.STATE_VERSION + 1, "league": {}}
    with open(path + ".1", "w", encoding="utf-8") as handle:
        json.dump(future_backup, handle)
    assert t.save_state(converged, path)
    with open(path + ".1", encoding="utf-8") as handle:
        assert json.load(handle) == future_backup
    os.remove(path + ".1")

    legacy = {
        "season": 4,
        "ratings": {"p1": {"name": "P1", "rating": 1234.5, "matches": 9}},
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(legacy, handle)
    migrated = t.load_state(path)
    assert migrated["version"] == t.STATE_VERSION, migrated
    assert (
        migrated["league"]["season"] == 4
        and migrated["league"]["ratings"]["p1"]["rating"] == 1234.5
    )
    assert (
        migrated["history"] == []
        and migrated["league"]["ratings"]["p1"]["matches"] == 9
    )

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "version": t.STATE_VERSION,
                "league": t.new_state()["league"],
                "tournaments": [{"id": 5, "season": 2}],
            },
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
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("[" * 200000 + "]" * 200000)
    assert t.load_state(path) == t.new_state(), "deeply nested file was trusted"
    with open(path, "w", encoding="utf-8") as handle:
        # Past the integer digit limit json.load raises plain ValueError, not
        # JSONDecodeError (#2369).
        handle.write(
            '{"version": %d, "league": {"season": %s}}' % (t.STATE_VERSION, "9" * 5000)
        )
    assert t.load_state(path) == t.new_state(), "oversized integer was trusted"
    # The save path reads the same file and must survive it too.
    assert t.save_state(t.new_state(), path) is True, "oversized integer stopped save"
    assert t.load_state(path) == t.new_state()
    assert t.load_state(os.path.join(tmp, "absent.json")) == t.new_state()
print("STATE_FILE_VERSION_OK")

# --- A version 1 file migrates into the nested league record ---------------
with tempfile.TemporaryDirectory(prefix="arena-v1-") as tmp:
    path = os.path.join(tmp, "arena_tournaments.json")
    v1 = {
        "version": 1,
        "season": 5,
        "season_matches": 7,
        "ratings": {
            " a ": {
                "name": "A",
                "rating": 1111.0,
                "peak": 1200.0,
                "wins": 3,
                "losses": 1,
                "draws": 0,
                "matches": 4,
            },
        },
        "history": [{"tournament": 2, "a": "A", "b": "B"}],
        "tournaments": [{"id": 2, "season": 4, "entrants": ["A", "B"]}],
        "past_seasons": [
            {"season": 4, "matches": 24, "standings": [{"name": "A", "rating": 1090.0}]}
        ],
        "clamps": 3,
        "next_tournament": 3,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(v1, handle)
    migrated = t.load_state(path)
    assert migrated["version"] == t.STATE_VERSION
    assert migrated["league"]["season"] == 5
    assert migrated["league"]["season_matches"] == 7
    assert migrated["league"]["clamps"] == 3
    assert migrated["league"]["ratings"]["a"]["rating"] == 1111.0
    assert migrated["league"]["ratings"]["a"]["peak"] == 1200.0
    assert migrated["league"]["past_seasons"][0]["standings"][0]["rating"] == 1090.0
    assert migrated["tournaments"][0]["id"] == 2
    assert migrated["history"][0]["tournament"] == 2
    assert migrated["next_tournament"] == 3
    assert t.save_state(migrated, path)
    assert json.load(open(path, encoding="utf-8"))["version"] == t.STATE_VERSION
    assert t.load_state(path) == migrated
print("VERSION_ONE_MIGRATION_OK")

# --- Migrated keys are canonical and unknown markers are refused (#1319/#1321) ---
with tempfile.TemporaryDirectory(prefix="arena-loader-") as tmp:
    path = os.path.join(tmp, "arena_tournaments.json")

    def write_state(payload):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)

    write_state(
        {
            "version": 1,
            "ratings": {" A ": {"name": "A", "rating": 1234.5, "matches": 9}},
        }
    )
    padded = t.load_state(path)
    assert list(padded["league"]["ratings"]) == ["a"], padded["league"]["ratings"]
    assert t.rating(padded, "A") == 1234.5
    t.record_match(padded, "A", "B", 1.0)
    assert list(padded["league"]["ratings"]) == ["a", "b"], padded["league"]["ratings"]

    write_state(
        {
            "version": 1,
            "ratings": {
                " A ": {"name": "A", "rating": 1234.5, "matches": 9},
                "a": {"name": "A", "rating": 1100.0, "matches": 3},
            },
        }
    )
    collided = t.load_state(path)
    assert list(collided["league"]["ratings"]) == ["a"], collided["league"]["ratings"]
    assert t.rating(collided, "A") == 1234.5
    assert collided["league"]["ratings"]["a"]["matches"] == 12

    write_state(
        {
            "version": "v-next",
            "ratings": {"a": {"name": "A", "rating": 1500, "matches": 3}},
        }
    )
    assert t.load_state(path) == t.new_state(), "non-integer version was trusted"
    write_state({"version": None, "ratings": {"a": {"name": "A", "rating": 1500}}})
    assert t.load_state(path) == t.new_state(), "null version was trusted"
    assert t.save_state(t.new_state(), path)
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle)["version"] == t.STATE_VERSION
print("LOADER_CANONICAL_KEYS_OK")


# --- Floor bouts conserve rating total and report applied changes (#1313) ---
def seeded(rows):
    state = t.new_state()
    state["league"] = LeagueBook({"ratings": rows}).snapshot()
    return state


floored = seeded({"a": {"name": "A", "rating": 100}, "b": {"name": "B", "rating": 100}})
for seed in range(4):
    before = {
        row["name"]: row["rating"] for row in floored["league"]["ratings"].values()
    }
    bracket, _ = t.run_tournament(
        floored,
        ["A", "B"],
        seed=seed,
        outcome=lambda a, b, rng: 1.0 if a == "B" else 0.0,
        matches_per_season=100,
    )
    match = bracket["rounds"][0]["matches"][0]
    applied = tuple(
        round(t.rating(floored, name) - before[name], 2)
        for name in (match["a"], match["b"])
    )
    assert match["deltas"] == list(applied), match["deltas"]
    assert sum(applied) == 0.0, applied
    assert sum(row["rating"] for row in floored["league"]["ratings"].values()) == 200.0
assert floored["league"]["clamps"] == 4, floored["league"]["clamps"]
assert floored["history"][-1]["deltas"] == match["deltas"]

draw = seeded({"a": {"name": "A", "rating": 100}, "b": {"name": "B", "rating": 100}})
assert t.record_match(draw, "A", "B", 0.5) == (0.0, 0.0)
assert draw["league"]["clamps"] == 0 and draw["league"]["season_matches"] == 1

partial = seeded({"a": {"name": "A", "rating": 110}, "b": {"name": "B", "rating": 100}})
assert t.record_match(partial, "A", "B", 0.0) == (-10.0, 10.0)
assert partial["league"]["ratings"]["a"]["rating"] == 100.0
assert partial["league"]["ratings"]["b"]["rating"] == 110.0
assert partial["league"]["clamps"] == 1
print("FLOOR_CLAMP_CONSERVATION_OK")

# --- A closed season keeps the standings it had at close (#1314) ---
history_state = t.new_state()
t.record_match(history_state, "A", "B", 1.0)
t.record_match(history_state, "A", "B", 1.0)
history_state["league"]["season_matches"] = 24
closed = t.rotate_season(history_state)
assert closed is not None
live_ids = {id(row) for row in history_state["league"]["ratings"].values()}
assert all(id(row) not in live_ids for row in closed["standings"])
closed_at_close = json.loads(json.dumps(closed["standings"], sort_keys=True))
t.record_match(history_state, "A", "B", 0.0)
t.record_match(history_state, "A", "B", 0.0)
assert closed["standings"] == closed_at_close, closed["standings"]
assert history_state["league"]["past_seasons"][0] == closed
with tempfile.TemporaryDirectory(prefix="arena-history-") as tmp:
    path = os.path.join(tmp, "arena_tournaments.json")
    assert t.save_state(history_state, path)
    saved = json.load(open(path, encoding="utf-8"))
    assert saved["league"]["past_seasons"][0]["standings"] == closed_at_close

legacy_rows = [{"name": "A", "rating": 1030.53}]
migrated = t._migrate(
    {
        "version": t.STATE_VERSION,
        "season": 2,
        "past_seasons": [{"season": 1, "matches": 24, "standings": legacy_rows}],
    }
)
assert migrated["league"]["past_seasons"][0]["standings"] == legacy_rows
assert migrated["league"]["past_seasons"][0]["standings"] is not legacy_rows
assert migrated["league"]["past_seasons"][0]["standings"][0] is not legacy_rows[0]
print("CLOSED_SEASON_IMMUTABILITY_OK")

# --- A bout rejects names that resolve to one row (#1315) ---
collision = t.new_state()
try:
    t.record_match(collision, "Same", "same", 1.0)
except ValueError as error:
    assert "distinct" in str(error), error
else:
    raise AssertionError("same-key names were accepted")
assert collision == t.new_state(), collision
for first, second in (("Same", " SAME "), ("same", "Same")):
    try:
        t.record_match(collision, first, second, 0.5)
    except ValueError:
        pass
    else:
        raise AssertionError(f"same-key names were accepted: {first!r}, {second!r}")
assert collision == t.new_state(), collision

clean = t.new_state()
deltas = t.record_match(clean, "Alpha", "Beta", 1.0)
assert clean["league"]["ratings"]["alpha"]["rating"] == 1016.0
assert clean["league"]["ratings"]["beta"]["rating"] == 984.0
assert deltas == (16.0, -16.0), deltas
assert deltas == (
    round(clean["league"]["ratings"]["alpha"]["rating"] - DEFAULT_RATING, 2),
    round(clean["league"]["ratings"]["beta"]["rating"] - DEFAULT_RATING, 2),
)
print("DISTINCT_COMPETITORS_OK")

# --- The published view is read-only, bounded and shows stored records ----
with tempfile.TemporaryDirectory(prefix="arena-view-") as tmp:
    path = os.path.join(tmp, "arena_tournaments.json")
    viewer = t.new_state()
    for index in range(6):
        t.run_tournament(
            viewer,
            POPULATION,
            seed=200 + index,
            outcome=fixed_result,
            matches_per_season=14,
        )
    assert len(viewer["tournaments"]) == 6
    assert viewer["league"]["past_seasons"], "six brackets must close seasons"
    before = json.dumps(viewer, sort_keys=True)
    assert t.save_state(viewer, path)
    file_before = open(path, "rb").read()

    shown = t.view(viewer)
    assert json.dumps(viewer, sort_keys=True) == before, "view mutated the state"
    assert open(path, "rb").read() == file_before, "view wrote the state file"
    assert shown["version"] == t.STATE_VERSION
    assert shown["season"] == viewer["league"]["season"]
    assert shown["season_matches"] == viewer["league"]["season_matches"]
    assert shown["season_limit"] == 24
    assert shown["standings_size"] == len(t.standings(viewer))
    assert shown["standings"] == t.standings(viewer)[: t.VIEW_STANDINGS]
    assert shown["rating_total"] == round(
        sum(row["rating"] for row in viewer["league"]["ratings"].values()), 2
    ), "the view changed a rating total"
    assert round(sum(row["rating"] for row in shown["standings"]), 2) == round(
        sum(row["rating"] for row in viewer["league"]["ratings"].values()), 2
    ), "the view changed a rating total"
    assert shown["bracket_count"] == 6
    assert len(shown["brackets"]) == t.VIEW_BRACKETS
    assert shown["brackets"][-1]["id"] == viewer["tournaments"][-1]["id"]
    assert shown["past_season_count"] == len(viewer["league"]["past_seasons"])
    assert len(shown["past_seasons"]) == min(
        t.VIEW_SEASONS, len(viewer["league"]["past_seasons"])
    )
    closed = viewer["league"]["past_seasons"][-1]
    closed_view = shown["past_seasons"][-1]
    assert closed_view["season"] == closed["season"]
    assert closed_view["standings_size"] == len(closed["standings"])
    assert closed_view["standings"][0]["name"] == closed["standings"][0]["name"]
    assert closed_view["standings"][0]["rating"] == closed["standings"][0]["rating"]
    assert t.view(viewer) == shown, "the view is not deterministic"

    wide = t.new_state()
    wide["league"] = LeagueBook(
        {
            "ratings": {
                f"wide{index}": {"name": f"Wide{index}", "rating": 1000 + index}
                for index in range(30)
            }
        }
    ).snapshot()
    wide_view = t.view(wide)
    assert wide_view["standings_size"] == 30
    assert len(wide_view["standings"]) == t.VIEW_STANDINGS
    assert wide_view["rating_total"] == round(
        sum(1000 + index for index in range(30)), 2
    )
    assert wide_view["brackets"] == [] and wide_view["bracket_count"] == 0

    junk = t.view(
        {
            "league": {
                "past_seasons": [
                    {
                        "season": 1,
                        "matches": 3,
                        "standings": [None, {"name": "A", "rating": "inf"}],
                    }
                ]
            },
            "tournaments": [
                None,
                {
                    "id": 2,
                    "rounds": [
                        {
                            "round": 1,
                            "matches": [
                                {
                                    "a": "A",
                                    "b": "B",
                                    "score_a": 9,
                                    "deltas": ["nan", 1],
                                }
                            ],
                        }
                    ],
                },
            ],
            "history": "not a list",
        }
    )
    assert junk["brackets"][0]["rounds"][0]["matches"][0]["score_a"] == 1.0
    assert junk["brackets"][0]["rounds"][0]["matches"][0]["deltas"] == [0.0, 1.0]
    assert junk["past_seasons"][0]["standings_size"] == 1
    assert junk["past_seasons"][0]["standings"][0]["rating"] == 100.0
    assert junk["match_count"] == 0

    capped = t.view(
        {"tournaments": [{"id": 1, "entrants": [f"E{i}" for i in range(2000)]}]}
    )
    assert len(capped["brackets"][0]["entrants"]) == 1024
print("VIEW_READ_ONLY_OK")

# --- The server-owned season records, closes and stays frozen -------------
with tempfile.TemporaryDirectory(prefix="arena-season-record-") as tmp:
    path = os.path.join(tmp, "arena_tournaments.json")
    record = t.SeasonRecord(path=path, matches_per_season=8)
    assert record.state["league"]["season"] == 1
    assert record.view()["rating_total"] == 0.0
    assert record.view()["season_limit"] == 8
    assert not os.path.exists(path), "constructing the record must not write"

    first = record.record(["A", "B"], ["C", "D"], 1)
    assert first["bouts"] == 4 and first["saved"] is True and first["closed"] is None
    assert record.state["league"]["season_matches"] == 4
    assert record.view()["rating_total"] == 4000.0

    second = record.record(["A", "B"], ["C", "D"], 0)
    assert second["bouts"] == 4, "a draw still records every cross pair"
    assert second["closed"] is not None and second["closed"]["season"] == 1
    assert record.state["league"]["season"] == 2
    assert record.state["league"]["season_matches"] == 0
    assert record.view()["past_season_count"] == 1
    assert record.view()["bracket_count"] == 1
    assert record.view()["brackets"][0]["champion"]

    assert record.record(["A"], ["a"], 1)["bouts"] == 0, "one row cannot play itself"
    assert record.record(["A"], ["E"], 1)["bouts"] == 1
    assert record.state["league"]["season_matches"] == 1

    frozen = json.dumps(record.state["league"]["past_seasons"][-1], sort_keys=True)
    for _ in range(3):
        record.record(["A"], ["E"], 1)
    assert (
        json.dumps(record.state["league"]["past_seasons"][-1], sort_keys=True) == frozen
    ), "a closed season changed after more matches"
    assert t.load_state(path) == record.state, "the server path did not persist"
    assert record.dirty is False and record.flush() is True

    good_path = record.path
    record.path = os.path.join(tmp, "missing", "arena_tournaments.json")
    failed = record.record(["A"], ["Z"], 1)
    assert failed["saved"] is False and record.dirty is True
    assert record.flush() is False, "a failed write must keep retrying"
    record.path = good_path
    assert record.flush() is True

    # #1968: a torn write falls back to the previous copy instead of
    # silently starting a new season, and the write is fsynced.
    with open(path + ".1", encoding="utf-8") as handle:
        backup_payload = json.load(handle)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write('{"version": 2, "league": {')
    recovered = t.SeasonRecord(path=path, matches_per_season=8)
    assert (
        recovered.state["league"]["season_matches"]
        == backup_payload["league"]["season_matches"]
    )
    synced = []
    real_fsync = t.os.fsync
    t.os.fsync = lambda fd: synced.append(fd) or real_fsync(fd)
    try:
        assert recovered.record(["A"], ["E"], 1)["saved"] is True
    finally:
        t.os.fsync = real_fsync
    assert synced, "the season write was not fsynced"
    with open(path + ".1", encoding="utf-8") as handle:
        assert json.load(handle) == backup_payload, "the torn primary overwrote .1"
    # A non-object file starts fresh instead of crashing the snapshot path.
    junk_path = os.path.join(tmp, "junk.json")
    with open(junk_path, "w", encoding="utf-8") as handle:
        handle.write("[]")
    assert t.SeasonRecord(path=junk_path).state["league"]["season"] == 1

    # #2021: a version 2 record whose nested league is null or missing is
    # torn, so the standings survive and the next save does not rotate the
    # good backup away.
    for drop in ("null", "missing"):
        with open(path + ".1", encoding="utf-8") as handle:
            backup_payload = json.load(handle)
        torn = dict(backup_payload)
        if drop == "null":
            torn["league"] = None
        else:
            del torn["league"]
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(torn, handle)
        recovered = t.SeasonRecord(path=path, matches_per_season=8)
        assert (
            recovered.state["league"]["season_matches"]
            == backup_payload["league"]["season_matches"]
        ), drop
        assert recovered.record(["A"], ["E"], 1)["saved"] is True
        with open(path + ".1", encoding="utf-8") as handle:
            assert (
                json.load(handle) == backup_payload
            ), f"the torn league ({drop}) overwrote .1"
    # #2172: save_state never writes an empty league, so {} is corruption and
    # must recover like null instead of rotating the good .1 away.
    with open(path + ".1", encoding="utf-8") as handle:
        backup_payload = json.load(handle)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"version": 2, "league": {}}, handle)
    recovered = t.SeasonRecord(path=path, matches_per_season=8)
    assert (
        recovered.state["league"]["season_matches"]
        == backup_payload["league"]["season_matches"]
    )
    assert recovered.record(["A"], ["E"], 1)["saved"] is True
    with open(path + ".1", encoding="utf-8") as handle:
        assert json.load(handle) == backup_payload, "the empty league overwrote .1"
    # #2045: a primary that parses to null or an empty object is torn too,
    # so the standings in .1 survive and the next save keeps the backup.
    for junk in ("null", "{}"):
        with open(path + ".1", encoding="utf-8") as handle:
            backup_payload = json.load(handle)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(junk)
        recovered = t.SeasonRecord(path=path, matches_per_season=8)
        assert (
            recovered.state["league"]["season_matches"]
            == backup_payload["league"]["season_matches"]
        ), junk
        assert recovered.record(["A"], ["E"], 1)["saved"] is True
        with open(path + ".1", encoding="utf-8") as handle:
            assert (
                json.load(handle) == backup_payload
            ), f"the empty primary ({junk}) overwrote .1"
    # #2220: a primary whose version is not an integer is corruption too:
    # load recovers from .1 and save does not rotate it over the backup.
    with open(path + ".1", encoding="utf-8") as handle:
        backup_payload = json.load(handle)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"version": "2", "league": backup_payload["league"]}, handle)
    recovered = t.SeasonRecord(path=path, matches_per_season=8)
    assert (
        recovered.state["league"]["season_matches"]
        == backup_payload["league"]["season_matches"]
    )
    assert recovered.record(["A"], ["E"], 1)["saved"] is True
    with open(path + ".1", encoding="utf-8") as handle:
        assert json.load(handle) == backup_payload, "the string version overwrote .1"
    # #2153: a backup from a newer build is refused like a newer primary,
    # on both recovery paths: adopting it would migrate a half-understood
    # record and the next save would write this build's version over it.
    future_path = os.path.join(tmp, "future.json")
    newer = {
        "version": t.STATE_VERSION + 100,
        "league": t.new_state()["league"],
        "tournaments": [{"id": 42}],
    }
    with open(future_path + ".1", "w", encoding="utf-8") as handle:
        json.dump(newer, handle)
    with open(future_path, "w", encoding="utf-8") as handle:
        handle.write("{not json")
    refused = t.SeasonRecord(path=future_path, matches_per_season=8)
    assert refused.state["tournaments"] == [], refused.state["tournaments"]
    with open(future_path, "w", encoding="utf-8") as handle:
        json.dump({"version": 2, "league": None, "tournaments": []}, handle)
    refused = t.SeasonRecord(path=future_path, matches_per_season=8)
    assert refused.state["tournaments"] == [], refused.state["tournaments"]
    # #2237: a kill mid-save leaves temporaries beside the state; load clears
    # the old ones but must not unlink a temp a live save still owns.
    leftover_path = os.path.join(tmp, "leftover.json")
    assert t.save_state(t.new_state(), leftover_path) is True
    for suffix in (".tmp", ".1.tmp"):
        with open(leftover_path + suffix, "w", encoding="utf-8") as handle:
            handle.write("{")
        old = time.time() - t.TEMP_AGE_SECONDS - 1
        os.utime(leftover_path + suffix, (old, old))
    t.load_state(leftover_path)
    assert not os.path.exists(leftover_path + ".tmp")
    assert not os.path.exists(leftover_path + ".1.tmp")
    fresh_path = os.path.join(tmp, "fresh.json")
    with open(fresh_path + ".tmp", "w", encoding="utf-8") as handle:
        handle.write("{")
    t.load_state(fresh_path)
    assert os.path.exists(fresh_path + ".tmp"), "a fresh temp must survive"
    os.remove(fresh_path + ".tmp")
    print("TOURNAMENT_LEFTOVERS_OK")
print("SEASON_RECORD_OK")

print("ALL_ARENA_TOURNAMENT_OK")

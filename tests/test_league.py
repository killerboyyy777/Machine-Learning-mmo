"""Tests for the ML-side league bookkeeping (#625).

Standalone script: sys.path setup, plain asserts, one *_OK marker per area.
No server is involved -- the whole point of ml/league.py is that the PFSP
sampling and the fixed-seed metric can be checked in isolation.
"""

import json
import math
import os
import random
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml.league import (  # noqa: E402
    DEFAULT_RATING,
    MAX_PAST_SEASONS,
    RATING_FLOOR,
    LeagueBook,
    OpponentBook,
    PFSPMatcher,
    expected_score,
    ingest_arena_history,
    paired_seed_summary,
)


def test_book_records_and_round_trips():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "league", "book.json")
        book = OpponentBook(path)
        book.record("champ", "rival_a", "win")
        book.record("champ", "rival_a", "loss")
        book.record("champ", "rival_a", 0.5)
        book.record("champ", "rival_b", 1)
        assert book.stats("champ", "rival_a") == {
            "games": 3,
            "wins": 1,
            "losses": 1,
            "draws": 1,
        }
        assert book.stats("champ", "rival_b")["wins"] == 1
        assert book.stats("champ", "never")["games"] == 0
        assert book.entrants() == ["champ"]
        book.save()
        assert os.path.exists(path)
        on_disk = json.load(open(path, encoding="utf-8"))
        assert on_disk["version"] == 1

        reloaded = OpponentBook(path)
        assert reloaded.stats("champ", "rival_a")["losses"] == 1
        assert reloaded.snapshot() == book.snapshot()
    print("LEAGUE_BOOK_OK")


def test_book_survives_corrupt_file():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "book.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        book = OpponentBook(path)
        assert book.snapshot() == {}
        book.record("a", "b", "win")
        assert book.stats("a", "b")["games"] == 1
    print("LEAGUE_CORRUPT_OK")


def test_pfsp_samples_toward_losses_with_a_floor():
    book = OpponentBook()
    matcher = PFSPMatcher(book, prior=0.1, alpha=1.0)
    # entrant loses every game to nemesis, wins every game to pushover.
    for _ in range(10):
        matcher.record_outcome("e", "nemesis", "loss")
        matcher.record_outcome("e", "pushover", "win")
    weights = matcher.weights("e", ["nemesis", "pushover", "unseen"])
    assert abs(weights[0] - 1.1) < 1e-9
    assert abs(weights[1] - 0.1) < 1e-9
    assert abs(weights[2] - 0.1) < 1e-9
    # The unseen opponent still has the prior floor, so it can be sampled.
    draws = matcher.sample(
        "e", ["nemesis", "pushover", "unseen"], 3000, random.Random(7)
    )
    counts = {name: draws.count(name) for name in ("nemesis", "pushover", "unseen")}
    assert counts["nemesis"] > counts["pushover"]
    assert counts["unseen"] > 0
    # Same seed reproduces the same matchups (variance control).
    again = matcher.sample(
        "e", ["nemesis", "pushover", "unseen"], 3000, random.Random(7)
    )
    assert again == draws
    print("PFSP_SAMPLING_OK")


def test_pfsp_weighted_win_rate():
    book = OpponentBook()
    matcher = PFSPMatcher(book, prior=0.0, alpha=1.0)
    matcher.record_outcome("e", "nemesis", "win")
    matcher.record_outcome("e", "nemesis", "win")
    matcher.record_outcome("e", "pushover", "loss")
    matcher.record_outcome("e", "pushover", "loss")
    matcher.record_outcome("e", "pushover", "loss")
    # Win where never lost (weight 0), lose where always lost (weight 3).
    rate = matcher.weighted_win_rate("e", ["nemesis", "pushover"])
    assert abs(rate - 0.0) < 1e-9
    assert matcher.weighted_win_rate("e", []) == 0.0
    print("PFSP_WINRATE_OK")


def test_pfsp_weighted_win_rate_uniform_fallback():
    matcher = PFSPMatcher(OpponentBook(), prior=0.0, alpha=1.0)
    matcher.record_outcome("e", "a", "win")
    matcher.record_outcome("e", "b", "win")
    assert matcher.weights("e", ["a", "b"]) == [0.0, 0.0]
    assert matcher.weighted_win_rate("e", ["a", "b"]) == 1.0
    assert matcher.weighted_win_rate("e", []) == 0.0
    print("PFSP_WINRATE_UNIFORM_FALLBACK_OK")


def test_unhashable_outcomes_are_draws():
    book = OpponentBook()
    for outcome in ([], {}, ["win"], {"win": 1}, None):
        book.record("champ", "rival", outcome)
    assert book.stats("champ", "rival") == {
        "games": 5,
        "wins": 0,
        "losses": 0,
        "draws": 5,
    }
    print("LEAGUE_OUTCOME_TYPES_OK")


def test_ingest_arena_history():
    book = OpponentBook()
    rows = [
        {"winner": 1, "teams": {"team1": ["a", "b"], "team2": ["c"]}},
        {"winner": 2, "teams": {"team1": ["c"], "team2": ["a"]}},
        {"winner": 0, "teams": {"team1": ["b"], "team2": ["c"]}},
        {"winner": 1, "teams": {}},  # no teams: skipped
        "garbage",  # not a dict: skipped
    ]
    assert ingest_arena_history(book, rows) == 3
    # a beat c in bout 1 and again in bout 2 (team2 = [a] won).
    assert book.stats("a", "c") == {"games": 2, "wins": 2, "losses": 0, "draws": 0}
    assert book.stats("c", "a") == {"games": 2, "wins": 0, "losses": 2, "draws": 0}
    # c lost bout 1 to b, then drew b: its own row shows both.
    assert book.stats("c", "b") == {"games": 2, "wins": 0, "losses": 1, "draws": 1}
    # draw bout recorded from both sides.
    assert book.stats("b", "c")["draws"] == 1
    # int keys are accepted too (arena has used both).
    book2 = OpponentBook()
    ingest_arena_history(book2, [{"winner": 1, "teams": {1: ["x"], 2: ["y"]}}])
    assert book2.stats("x", "y")["wins"] == 1
    print("ARENA_HISTORY_OK")


def test_expected_score_matches_server_formula():
    assert abs(expected_score(1000, 1000) - 0.5) < 1e-12
    assert abs(expected_score(1400, 1000) - (1 / (1 + 10 ** (-1)))) < 1e-12
    assert expected_score(1000, float("nan")) == 0.5
    assert expected_score(None, 1000) == 0.5
    print("ELO_EXPECTED_OK")


def test_expected_score_saturates_on_large_finite_gaps():
    # #1117: a finite but huge gap must not overflow the Elo power.
    for rating, opponent in ((0, 200_000), (0, -200_000), (-1e9, 1e9), (1e9, -1e9)):
        score = expected_score(rating, opponent)
        assert math.isfinite(score), (rating, opponent, score)
        assert 0.0 <= score <= 1.0, (rating, opponent, score)
    assert expected_score(0, 200_000) < 1e-12
    assert expected_score(0, -200_000) > 1.0 - 1e-12
    print("ELO_LARGE_GAP_OK")


def test_book_rejects_corrupt_counters_and_matcher_stays_nonnegative():
    # #1136: a corrupt ledger row must not poison sampling for its neighbours.
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "book.json")
        data = {
            "version": 1,
            "opponents": {
                "agent": {
                    "bad_games": {
                        "games": -10,
                        "wins": 0,
                        "losses": 10,
                        "draws": 0,
                    },
                    "bad_losses": {
                        "games": 5,
                        "wins": 5,
                        "losses": -1,
                        "draws": 1,
                    },
                    "fractional": {
                        "games": 2.5,
                        "wins": 1,
                        "losses": 1,
                        "draws": 0,
                    },
                    "boolean": {"games": True, "wins": 0, "losses": 0, "draws": 0},
                    "inconsistent": {
                        "games": 4,
                        "wins": 2,
                        "losses": 1,
                        "draws": 0,
                    },
                    "good": {"games": 4, "wins": 1, "losses": 2, "draws": 1},
                },
                "broken_entrant": {
                    "rival": {"games": -1, "wins": 0, "losses": 1, "draws": 0}
                },
                "not_a_row": [],
            },
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        book = OpponentBook(path)
        assert book.entrants() == ["agent"], book.entrants()
        assert book.stats("agent", "good") == {
            "games": 4,
            "wins": 1,
            "losses": 2,
            "draws": 1,
        }
        for name in (
            "bad_games",
            "bad_losses",
            "fractional",
            "boolean",
            "inconsistent",
        ):
            assert book.stats("agent", name)["games"] == 0, name
        candidates = ["bad_games", "bad_losses", "good"]
        matcher = PFSPMatcher(book, prior=0.1, alpha=1.0)
        assert all(w >= 0.0 for w in matcher.weights("agent", candidates))
        assert matcher.sample("agent", candidates, 50, random.Random(3))

    # Direct in-memory corruption must not produce a negative weight either.
    book = OpponentBook()
    book._rows = {
        "agent": {"rival": {"games": -10, "wins": 0, "losses": 10, "draws": 0}}
    }
    matcher = PFSPMatcher(book, prior=0.1, alpha=1.0)
    assert all(w >= 0.0 for w in matcher.weights("agent", ["rival"]))
    assert matcher.sample("agent", ["rival"], 2, random.Random(4))
    print("LEAGUE_COUNTER_VALIDATION_OK")


def test_league_book_defaults_and_bouts():
    book = LeagueBook()
    assert book.rating("Newcomer") == DEFAULT_RATING
    assert book.standings() == []
    deltas = book.record_match("Alpha", "Beta", 1.0)
    assert deltas == (16.0, -16.0), deltas
    assert book.rating("alpha") == 1016.0
    assert book.rating("BETA") == 984.0
    assert [row["name"] for row in book.standings()] == ["Alpha", "Beta"]
    book.standings()[0]["rating"] = 0.0
    assert book.rating("Alpha") == 1016.0, "standings leaked a live row"
    assert book.season_matches == 1
    # The record is plain JSON and a fresh book reads it back unchanged.
    record = json.loads(json.dumps(book.snapshot()))
    assert LeagueBook(record).snapshot() == book.snapshot()
    print("LEAGUE_RATING_BOOK_OK")


def test_league_book_row_schema_matches_ladder():
    ladder = {
        "version": 1,
        "ratings": {" A ": {"name": "A", "rating": 1234.5, "peak": 1300, "wins": 9}},
        "history": [],
        "clamps": 2,
    }
    book = LeagueBook(ladder)
    assert book.rating("A") == 1234.5
    row = book.standings()[0]
    assert set(row) == {"name", "rating", "peak", "wins", "losses", "draws", "matches"}
    assert row["wins"] == 9 and row["peak"] == 1300.0
    assert book.clamps == 2
    print("LEAGUE_LADDER_SCHEMA_OK")


def test_league_book_merges_colliding_rows():
    book = LeagueBook(
        {
            "ratings": {
                " A ": {"name": "A", "rating": 1234.5, "matches": 9},
                "a": {"name": "A", "rating": 1100.0, "matches": 3},
                "bad": "not a row",
            },
            "season": 0,
        }
    )
    assert list(book.snapshot()["ratings"]) == ["a"]
    assert book.rating("A") == 1234.5
    assert book.snapshot()["ratings"]["a"]["matches"] == 12
    assert book.season == 1
    print("LEAGUE_MERGE_OK")


def test_league_book_conserves_rating_at_the_floor():
    book = LeagueBook(
        {
            "ratings": {
                "a": {"name": "A", "rating": 100},
                "b": {"name": "B", "rating": 100},
            }
        }
    )
    total = 200.0
    for _ in range(4):
        before = {name: book.rating(name) for name in ("A", "B")}
        applied = book.record_match("A", "B", 1.0)
        assert sum(applied) == 0.0, applied
        assert book.rating("A") + book.rating("B") == total
        assert applied[0] == round(book.rating("A") - before["A"], 2)
    assert book.clamps == 4, book.clamps
    assert book.rating("A") >= RATING_FLOOR and book.rating("B") >= RATING_FLOOR
    print("LEAGUE_FLOOR_OK")


def test_league_book_rotates_seasons_and_keeps_summaries():
    book = LeagueBook()
    for _ in range(2):
        book.record_match("A", "B", 1.0)
    assert book.rotate_season(3) is None
    summary = book.rotate_season(2)
    assert summary is not None and summary["season"] == 1
    assert summary["matches"] == 2
    frozen = json.loads(json.dumps(summary["standings"]))
    book.record_match("A", "B", 0.0)
    assert summary["standings"] == frozen
    assert book.season == 2 and book.season_matches == 1
    for _ in range(MAX_PAST_SEASONS + 5):
        book.record_match("A", "B", 1.0)
        book.rotate_season(1)
    assert len(book.snapshot()["past_seasons"]) == MAX_PAST_SEASONS
    print("LEAGUE_SEASON_OK")


def test_league_book_rejects_bad_bouts_without_changing():
    book = LeagueBook()
    for a, b, score in (("Same", "same", 1.0), ("", "B", 1.0), ("A", "B", 2.0)):
        before = book.snapshot()
        try:
            book.record_match(a, b, score)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {a!r} vs {b!r} at {score!r}")
        assert book.snapshot() == before
    print("LEAGUE_BOOK_VALIDATION_OK")


def test_paired_seed_summary():
    result = paired_seed_summary([1, 0, 0.5, 1], [0, 1, 0.5, 0])
    assert result["n"] == 4
    assert abs(result["champion_win_rate"] - 0.625) < 1e-12
    assert abs(result["baseline_win_rate"] - 0.375) < 1e-12
    assert abs(result["mean_diff"] - 0.25) < 1e-12
    assert result["seeds_won"] == 2
    assert abs(result["std_diff"] - 0.6875**0.5) < 1e-12
    empty = paired_seed_summary([], [])
    assert empty["n"] == 0 and empty["mean_diff"] == 0.0
    try:
        paired_seed_summary([1], [0, 1])
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched seed sequences must be refused")
    print("PAIRED_SEED_OK")


def main():
    test_book_records_and_round_trips()
    test_book_survives_corrupt_file()
    test_pfsp_samples_toward_losses_with_a_floor()
    test_pfsp_weighted_win_rate()
    test_pfsp_weighted_win_rate_uniform_fallback()
    test_unhashable_outcomes_are_draws()
    test_ingest_arena_history()
    test_expected_score_matches_server_formula()
    test_expected_score_saturates_on_large_finite_gaps()
    test_book_rejects_corrupt_counters_and_matcher_stays_nonnegative()
    test_league_book_defaults_and_bouts()
    test_league_book_row_schema_matches_ladder()
    test_league_book_merges_colliding_rows()
    test_league_book_conserves_rating_at_the_floor()
    test_league_book_rotates_seasons_and_keeps_summaries()
    test_league_book_rejects_bad_bouts_without_changing()
    test_paired_seed_summary()
    print("ALL_LEAGUE_OK")


if __name__ == "__main__":
    main()

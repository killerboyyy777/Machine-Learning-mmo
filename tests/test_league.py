"""Tests for the ML-side league bookkeeping (#625).

Standalone script: sys.path setup, plain asserts, one *_OK marker per area.
No server is involved -- the Elo expected score and LeagueBook record can be
checked in isolation.
"""

import json
import math
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml.league import (  # noqa: E402
    DEFAULT_RATING,
    MAX_PAST_SEASONS,
    RATING_FLOOR,
    LeagueBook,
    expected_score,
)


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


def main():
    test_expected_score_matches_server_formula()
    test_expected_score_saturates_on_large_finite_gaps()
    test_league_book_defaults_and_bouts()
    test_league_book_row_schema_matches_ladder()
    test_league_book_merges_colliding_rows()
    test_league_book_conserves_rating_at_the_floor()
    test_league_book_rotates_seasons_and_keeps_summaries()
    test_league_book_rejects_bad_bouts_without_changing()
    print("ALL_LEAGUE_OK")


if __name__ == "__main__":
    main()

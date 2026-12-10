"""Season probe contract (#66).

Run from the repo root:  python tests/test_season_probe.py

The probe is the gate's evidence that the server-owned season path works,
so it is tested both ways: an honest season block has to pass every check,
and a stale, leaking or rolling-back one has to fail the exact check it
breaks. The rotation half runs a scratch record, so its failure mode is a
limit no gate could reach in a bounded run.
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

import ml.season_probe as probe  # noqa: E402

BEFORE = {
    "season": 3,
    "season_matches": 10,
    "season_limit": 24,
    "past_season_count": 2,
    "bracket_count": 2,
    "standings_size": 12,
    "rating_total": 12000.0,
    "clamps": 0,
    "bout_count": 40,
}
AFTER = dict(
    BEFORE,
    season_matches=14,
    bout_count=44,
    standings_size=16,
    rating_total=16000.0,
)
NAMES = ["A", "B", "C", "D"]
BRACKET = {
    "id": 3,
    "season": 3,
    "rounds": [
        {"round": 1, "matches": [{"a": "A", "b": "B"}, {"a": "C", "b": "D"}]},
        {"round": 2, "matches": [{"a": "A", "b": "C"}]},
    ],
}


def test_block_reader():
    assert probe.season_block({"arena": {"tournaments": {"season": 1}}})["season"] == 1
    assert probe.season_block({"arena": {}}) == {}
    assert probe.season_block({"arena": {"tournaments": "junk"}}) == {}
    assert probe.season_block(None) == {}
    print("SEASON_BLOCK_OK")


def test_honest_record_passes():
    report = probe.compare_seasons(BEFORE, AFTER, 4, NAMES)
    assert report["checked"] is True, report
    assert report["recorded"] is True, report
    assert report["conserved"] is True, report
    assert report["season"] == 3, report
    assert not report["problems"], report["problems"]
    print("SEASON_HONEST_OK")


def test_stale_record_fails():
    stale = dict(AFTER, bout_count=BEFORE["bout_count"])
    report = probe.compare_seasons(BEFORE, stale, 4, NAMES)
    assert report["recorded"] is False, report
    assert any("bouts" in problem for problem in report["problems"]), report
    print("SEASON_STALE_OK")


def test_leaked_rating_fails():
    leaky = dict(AFTER, rating_total=AFTER["rating_total"] + 16.0)
    report = probe.compare_seasons(BEFORE, leaky, 4, NAMES)
    assert report["conserved"] is False, report
    assert any("rating total" in problem for problem in report["problems"]), report
    # A floor clamp is the one legitimate exception, and only downward.
    clamped = dict(leaky, clamps=1)
    assert probe.compare_seasons(BEFORE, clamped, 4, NAMES)["conserved"] is False
    floor = dict(AFTER, rating_total=AFTER["rating_total"] - 16.0, clamps=1)
    assert probe.compare_seasons(BEFORE, floor, 4, NAMES)["conserved"] is True
    print("SEASON_LEAK_OK")


def test_rollback_and_missing_bracket_fail():
    back = dict(AFTER, season=2)
    report = probe.compare_seasons(BEFORE, back, 4, NAMES)
    assert any("backwards" in problem for problem in report["problems"]), report
    rotated = dict(AFTER, season=4, past_season_count=3, bracket_count=2)
    report = probe.compare_seasons(BEFORE, rotated, 4, NAMES)
    assert any("brackets" in problem for problem in report["problems"]), report
    print("SEASON_ROLLBACK_OK")


def test_rotation_during_probe():
    # A close during the probe adds the season final's bouts to the book, so
    # the expected delta is the arena pairs plus the published bracket.
    after = dict(
        AFTER,
        season=4,
        past_season_count=3,
        bracket_count=3,
        bout_count=AFTER["bout_count"] + 3,
        brackets=[BRACKET],
    )
    report = probe.compare_seasons(BEFORE, after, 4, NAMES)
    assert report["recorded"] is True, report
    assert not report["problems"], report["problems"]

    # A server that kept the bracket but lost the arena pairs is not a pass.
    missing = dict(after, bout_count=BEFORE["bout_count"] + 3)
    report = probe.compare_seasons(BEFORE, missing, 4, NAMES)
    assert report["recorded"] is False, report

    # A rotation with no published bracket cannot be accounted for.
    unaccounted = dict(after, brackets=[])
    report = probe.compare_seasons(BEFORE, unaccounted, 4, NAMES)
    assert report["recorded"] is False, report
    assert any("account" in problem for problem in report["problems"]), report

    # A capped long-lived record stops growing the season and bracket lists.
    capped = dict(BEFORE, past_season_count=20, bracket_count=probe.t.MAX_TOURNAMENTS)
    at_cap = dict(
        after,
        past_season_count=20,
        bracket_count=probe.t.MAX_TOURNAMENTS,
        rating_total=16000.0,
        standings_size=16,
        bout_count=47,
    )
    report = probe.compare_seasons(capped, at_cap, 4, NAMES)
    assert report["recorded"] is True, report
    assert not report["problems"], report["problems"]
    print("SEASON_ROTATION_DELTA_OK")


def test_missing_block_fails():
    report = probe.compare_seasons({}, AFTER, 4, NAMES)
    assert report["checked"] is False and report["recorded"] is False, report
    assert report["problems"], report
    print("SEASON_MISSING_OK")


def test_rotation_evidence():
    evidence = probe.rotation_evidence(limit=8)
    assert evidence["rotated"] is True, evidence
    assert evidence["bracketed"] is True, evidence
    assert evidence["immutable"] is True, evidence
    assert evidence["conserved"] is True, evidence
    assert evidence["durable"] is True, evidence
    assert evidence["seasons"] >= 1, evidence
    assert not evidence["problems"], evidence["problems"]

    # A limit no bounded run can reach must report the rotation as not
    # exercised, not as a pass.
    unexercised = probe.rotation_evidence(limit=1000000)
    assert unexercised["rotated"] is False, unexercised
    assert unexercised["problems"], unexercised
    print("SEASON_ROTATION_OK")


def test_probe_aggregates():
    report = probe.probe_season(BEFORE, AFTER, 4, NAMES)
    for field in (
        "recorded",
        "conserved",
        "rotated",
        "bracketed",
        "immutable",
        "durable",
    ):
        assert report[field] is True, (field, report)
    assert report["bouts"] == 4 and report["season"] == 3, report
    assert report["seasons"] >= 1, report
    assert not report["problems"], report["problems"]
    print("SEASON_AGGREGATE_OK")


def main():
    test_block_reader()
    test_honest_record_passes()
    test_stale_record_fails()
    test_leaked_rating_fails()
    test_rollback_and_missing_bracket_fail()
    test_rotation_during_probe()
    test_missing_block_fails()
    test_rotation_evidence()
    test_probe_aggregates()
    print("ALL_SEASON_PROBE_OK")


if __name__ == "__main__":
    main()

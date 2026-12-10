"""Season probe for the release gate (#66).

The server owns the arena season now: every rated match lands in
arena_tournaments.json, a full season closes with a seeded bracket, and
ratings carry into the next season. This probe has two halves:

- live: the season block the server publishes is read before and after
  the arena probe's matches. The recorded bout count, the season counter
  and the bracket list must move together, and the league rating total
  must not change.
- rotation: a scratch season record with a small limit is driven to a
  close, so the bracket, the carried ratings and the frozen standings are
  exercised even on a gate too short to fill a 24-match season.

Nothing here writes the live record.
"""

import json
import math
import os
import tempfile

from ml.league import DEFAULT_RATING, MAX_PAST_SEASONS
from ml.modes import tournament as t


def season_block(snapshot):
    """The published tournament block from one /api/state snapshot."""
    block = ((snapshot or {}).get("arena") or {}).get("tournaments")
    return block if isinstance(block, dict) else {}


def _count(value):
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _bracket_bouts(after, rotations):
    """Bouts stored in the brackets the given rotations added, or None.

    A rotation plays the season final, so those bouts land in the book too
    and the live delta has to expect them. None means the published bracket
    list cannot account for every rotation (capped or truncated).
    """
    if rotations <= 0:
        return 0
    rows = after.get("brackets")
    rows = rows if isinstance(rows, list) else []
    if rotations > len(rows):
        return None
    total = 0
    for row in rows[-rotations:]:
        rounds = row.get("rounds") if isinstance(row, dict) else None
        for rnd in rounds if isinstance(rounds, list) else []:
            matches = rnd.get("matches") if isinstance(rnd, dict) else None
            total += len(matches) if isinstance(matches, list) else 0
    return total


def compare_seasons(before, after, bouts, names=()):
    """Check the published record across ``bouts`` recorded league bouts.

    ``names`` are the fighters the probe's history rows listed; the rated
    population must grow by exactly that many. An absent block is a problem,
    not a pass: this build ships the season path.
    """
    problems = []
    if not before or not after:
        return {
            "checked": False,
            "recorded": False,
            "conserved": None,
            "season": None,
            "season_delta": 0,
            "problems": ["no tournament season block in the snapshot"],
        }
    before_bouts = _count(before.get("bout_count"))
    after_bouts = _count(after.get("bout_count"))
    before_season = _count(before.get("season")) or 1
    after_season = _count(after.get("season")) or 1
    before_closed = _count(before.get("past_season_count"))
    after_closed = _count(after.get("past_season_count"))
    before_brackets = _count(before.get("bracket_count"))
    after_brackets = _count(after.get("bracket_count"))
    before_rated = _count(before.get("standings_size"))
    after_rated = _count(after.get("standings_size"))

    season_delta = after_season - before_season
    if season_delta < 0:
        problems.append(f"season went backwards: {before_season} -> {after_season}")
    # Both lists are capped, so a long-lived record stops growing them.
    closed_room = max(0, MAX_PAST_SEASONS - before_closed)
    if after_closed - before_closed != min(season_delta, closed_room):
        problems.append(
            f"{after_closed - before_closed} closed seasons for {season_delta} rotations"
        )
    bracket_room = max(0, t.MAX_TOURNAMENTS - before_brackets)
    if after_brackets - before_brackets != min(season_delta, bracket_room):
        problems.append(
            f"{after_brackets - before_brackets} brackets for {season_delta} rotations"
        )

    bracket_bouts = _bracket_bouts(after, season_delta)
    recorded = (
        bouts > 0
        and bracket_bouts is not None
        and after_bouts - before_bouts == bouts + bracket_bouts
    )
    if bouts <= 0:
        problems.append("no league bouts were played")
    elif bracket_bouts is None:
        problems.append("the published brackets do not account for every rotation")
    elif not recorded:
        problems.append(
            f"season record moved {after_bouts - before_bouts} bouts, "
            f"expected {bouts} plus {bracket_bouts} bracket bouts"
        )

    expected_rated = len(
        {str(name).strip().lower() for name in names if str(name).strip()}
    )
    if after_rated - before_rated != expected_rated:
        problems.append(
            f"rated population moved {after_rated - before_rated}, "
            f"expected {expected_rated}"
        )

    conserved = None
    before_total = _number(before.get("rating_total"))
    after_total = _number(after.get("rating_total"))
    if before_total is not None and after_total is not None:
        clamps = _count(after.get("clamps")) - _count(before.get("clamps"))
        # A newcomer starts at the default, so the expected total includes
        # one default per new row. A floor clamp is the one legitimate way
        # rating leaves the book, and it can only lower the total.
        expected_total = before_total + DEFAULT_RATING * expected_rated
        drift = round(after_total - expected_total, 2)
        conserved = abs(drift) <= 0.05 if clamps <= 0 else drift <= 0.05
        if not conserved:
            problems.append(f"season rating total moved {drift} with {clamps} clamps")

    return {
        "checked": True,
        "recorded": recorded,
        "conserved": conserved,
        "season": after_season,
        "season_delta": season_delta,
        "problems": problems,
    }


def _conserved(league):
    """Every row starts at the default and bouts transfer, so the total holds."""
    rows = league["ratings"].values()
    total = round(sum(row["rating"] for row in rows), 2)
    return (
        total == round(DEFAULT_RATING * len(league["ratings"]), 2)
        and not league["clamps"]
    )


def rotation_evidence(limit=8, population=None, rounds=4):
    """Drive a scratch record to a close and report what the rotation kept.

    ``limit`` is small on purpose: the live server keeps the 24-bout default,
    and a gate cannot play that many arena matches. The path is the same one.
    """
    population = [
        str(name) for name in (population or [f"Season{i}" for i in range(8)])
    ]
    if len(population) < 4:
        return {"rotated": False, "problems": ["rotation needs four names"]}
    problems = []
    with tempfile.TemporaryDirectory(prefix="season-probe-") as tmp:
        path = os.path.join(tmp, "arena_tournaments.json")
        record = t.SeasonRecord(path=path, matches_per_season=limit)
        for index in range(rounds):
            record.record(population[:2], population[2:4], 1 if index % 2 == 0 else 2)
        league = record.state["league"]
        rotated = league["season"] > 1
        if not rotated:
            problems.append(f"no season closed after {rounds} matches at limit {limit}")
        bracketed = bool(record.state["tournaments"])
        if not bracketed:
            problems.append("a closed season left no bracket")
        summaries = league["past_seasons"]
        if not summaries:
            problems.append("a closed season left no summary")
        frozen = json.dumps(summaries[0], sort_keys=True) if summaries else None
        # Keep playing until another rotation: a later close must not rewrite
        # the first summary it appended.
        for index in range(rounds):
            record.record(population[4:6], population[6:8], 1 if index % 2 else 2)
        final = record.state["league"]
        conserved = _conserved(final)
        if not conserved:
            problems.append("the rotation minted or lost rating")
        immutable = bool(summaries) and (
            json.dumps(final["past_seasons"][0], sort_keys=True) == frozen
        )
        if not immutable:
            problems.append("a closed season changed after a later rotation")
        durable = t.load_state(path) == record.state
        if not durable:
            problems.append("the season file did not round-trip")
        return {
            "rotated": rotated,
            "bracketed": bracketed,
            "immutable": immutable,
            "conserved": conserved,
            "durable": durable,
            "seasons": max(0, final["season"] - 1),
            "problems": problems,
        }


def probe_season(before, after, bouts, names=()):
    """Live record checks plus a scratch rotation. Read-only on the live file."""
    live = compare_seasons(before, after, bouts, names)
    try:
        rotation = rotation_evidence()
    except Exception as e:  # noqa: BLE001 - a probe reports, it never raises
        rotation = {"problems": [f"rotation probe failed: {type(e).__name__}: {e}"]}
    return {
        "bouts": bouts,
        "season": live.get("season"),
        "season_delta": live.get("season_delta"),
        "recorded": live["recorded"],
        "conserved": live["conserved"],
        "rotated": rotation.get("rotated"),
        "bracketed": rotation.get("bracketed"),
        "immutable": rotation.get("immutable"),
        "durable": rotation.get("durable"),
        "seasons": rotation.get("seasons"),
        "problems": list(live["problems"]) + list(rotation["problems"]),
    }

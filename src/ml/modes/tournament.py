"""Arena tournament and season structure (#66).

This is a record layer above the arena ladder, not a second ladder. The
server keeps the authoritative rating file; this module owns brackets and
season boundaries in its own versioned state file. It imports no server code
and holds no module-level mutable state, so a run that asks for a new state
starts clean after any other run.

Pairings use a private seeded Random. The world RNG stream is untouched, so
scheduling a tournament cannot shift combat or spawn rolls.
"""

import json
import math
import os
import random
from os.path import abspath, join

from ml.league import expected_score

STATE_VERSION = 1
DEFAULT_RATING = 1000.0
RATING_FLOOR = 100.0
K_FACTOR = 32.0
DEFAULT_SEASON_MATCHES = 24
DEFAULT_BRACKET_SIZE = 8
MAX_PAST_SEASONS = 20
MAX_TOURNAMENTS = 50
MAX_HISTORY = 500

STATE_FILE = join(
    abspath(os.environ.get("TEXTMMO_DATA_DIR") or os.getcwd()),
    "arena_tournaments.json",
)

_CAPS = {
    "history": MAX_HISTORY,
    "tournaments": MAX_TOURNAMENTS,
    "past_seasons": MAX_PAST_SEASONS,
}


def _number(value, default):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _count(value, cap=1000000):
    return max(0, min(int(_number(value, 0.0)), cap))


def _copy_rows(rows):
    return [dict(row) for row in rows if isinstance(row, dict)]


def _rating_row(key, rec):
    if not isinstance(rec, dict):
        return None
    name = str(rec.get("name") or key or "").strip()
    if not name:
        return None
    rating = max(RATING_FLOOR, _number(rec.get("rating"), DEFAULT_RATING))
    peak = max(rating, _number(rec.get("peak"), rating))
    return {
        "name": name,
        "rating": round(rating, 2),
        "peak": round(peak, 2),
        "wins": _count(rec.get("wins")),
        "losses": _count(rec.get("losses")),
        "draws": _count(rec.get("draws")),
        "matches": _count(rec.get("matches")),
    }


def _merge_rating_rows(current, incoming):
    """Fold a colliding row into one entry without dropping either record."""
    if incoming["matches"] > current["matches"] or (
        incoming["matches"] == current["matches"]
        and incoming["rating"] > current["rating"]
    ):
        current, incoming = incoming, current
    for field in ("wins", "losses", "draws", "matches"):
        current[field] = _count(current[field] + incoming[field])
    current["peak"] = round(max(current["peak"], incoming["peak"]), 2)
    return current


def new_state():
    """An empty state with no shared containers."""
    return {
        "version": STATE_VERSION,
        "season": 1,
        "season_matches": 0,
        "ratings": {},
        "history": [],
        "tournaments": [],
        "past_seasons": [],
        "clamps": 0,
        "next_tournament": 1,
    }


def _migrate(data):
    """Fill a saved state forward to the current version.

    Missing keys and older records are kept where they can be trusted. The
    ladder file and every other save format stay untouched.
    """
    state = new_state()
    state["season"] = max(1, _count(data.get("season")))
    state["season_matches"] = _count(data.get("season_matches"))
    raw = data.get("ratings")
    if isinstance(raw, dict):
        for key, rec in raw.items():
            row = _rating_row(key, rec)
            if row is None:
                continue
            normalized = str(key).strip().lower() or row["name"].lower()
            current = state["ratings"].get(normalized)
            if current is None:
                state["ratings"][normalized] = row
            else:
                state["ratings"][normalized] = _merge_rating_rows(current, row)
    for field, cap in _CAPS.items():
        value = data.get(field)
        if isinstance(value, list):
            rows = _copy_rows(value)[-cap:]
            if field == "past_seasons":
                for row in rows:
                    if isinstance(row.get("standings"), list):
                        row["standings"] = _copy_rows(row["standings"])
            state[field] = rows
    state["clamps"] = _count(data.get("clamps"))
    highest = max((_count(row.get("id")) for row in state["tournaments"]), default=0)
    state["next_tournament"] = max(1, _count(data.get("next_tournament")), highest + 1)
    return state


def load_state(path=None):
    """Load a state file, or return an empty one.

    A missing file is normal. A future version is refused rather than guessed
    at, so a downgrade cannot write a half-understood record back to disk.
    """
    path = path or STATE_FILE
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return new_state()
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"Warning: could not load tournament state {path}: {e}")
        return new_state()
    if not isinstance(data, dict):
        print(f"Warning: tournament state {path} is not an object; starting fresh")
        return new_state()
    if "version" in data:
        version = data["version"]
        if isinstance(version, bool) or not isinstance(version, int):
            print(
                f"Warning: tournament state {path} version {version!r} is not an "
                "integer; starting fresh"
            )
            return new_state()
        if version > STATE_VERSION:
            print(
                f"Warning: tournament state {path} version {version} is newer; "
                "starting fresh"
            )
            return new_state()
    return _migrate(data)


def save_state(state, path=None):
    """Write the state atomically. False means the old file is still intact."""
    path = path or STATE_FILE
    payload = dict(state)
    payload["version"] = STATE_VERSION
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, path)
    except OSError as e:
        print(f"Warning: could not save tournament state {path}: {e}")
        return False
    return True


def rating(state, name):
    """Current rating of a name, or the league default for a newcomer."""
    row = state["ratings"].get(str(name or "").strip().lower())
    return row["rating"] if row else DEFAULT_RATING


def _row(state, name):
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("a competitor needs a name")
    row = state["ratings"].get(key)
    if row is None:
        row = _rating_row(key, {"name": name})
        state["ratings"][key] = row
    return row


def record_match(state, a, b, score_a):
    """Rate one bout and return (delta_a, delta_b). score_a is 1, 0.5 or 0."""
    score_a = _number(score_a, 0.5)
    if not 0.0 <= score_a <= 1.0:
        raise ValueError(f"score_a must be between 0 and 1, got {score_a!r}")
    left_key, right_key = str(a or "").strip().lower(), str(b or "").strip().lower()
    if not left_key or not right_key:
        raise ValueError("a competitor needs a name")
    if left_key == right_key:
        raise ValueError("a bout needs two distinct competitor names")
    left, right = _row(state, a), _row(state, b)
    before_a, before_b = left["rating"], right["rating"]
    delta = K_FACTOR * (score_a - expected_score(before_a, before_b))
    if delta >= 0.0:
        raw = round(before_b - delta, 2)
        clamped = max(RATING_FLOOR, raw)
        applied_b = round(clamped - before_b, 2)
        applied_a = round(-applied_b, 2) if applied_b else 0.0
    else:
        raw = round(before_a + delta, 2)
        clamped = max(RATING_FLOOR, raw)
        applied_a = round(clamped - before_a, 2)
        applied_b = round(-applied_a, 2) if applied_a else 0.0
    if clamped != raw:
        state["clamps"] += 1
    after_a = round(before_a + applied_a, 2)
    after_b = round(before_b + applied_b, 2)
    left["rating"], right["rating"] = after_a, after_b
    left["peak"] = round(max(left["peak"], after_a), 2)
    right["peak"] = round(max(right["peak"], after_b), 2)
    outcomes = ((left, score_a), (right, 1.0 - score_a))
    for row, score in outcomes:
        row["matches"] += 1
        if score == 1.0:
            row["wins"] += 1
        elif score == 0.0:
            row["losses"] += 1
        else:
            row["draws"] += 1
    state["season_matches"] += 1
    return applied_a, applied_b


def standings(state):
    """Rating order, then name, independent of insertion order."""
    return sorted(
        state["ratings"].values(),
        key=lambda row: (-row["rating"], row["name"].lower()),
    )


def rotate_season(state, matches_per_season=None):
    """Close a full season and start the next. Ratings carry forward."""
    limit = max(1, _count(matches_per_season or DEFAULT_SEASON_MATCHES, 1000000))
    if state["season_matches"] < limit:
        return None
    summary = {
        "season": state["season"],
        "matches": state["season_matches"],
        "standings": _copy_rows(standings(state)),
    }
    state["past_seasons"].append(summary)
    state["past_seasons"] = state["past_seasons"][-MAX_PAST_SEASONS:]
    state["season"] += 1
    state["season_matches"] = 0
    return summary


def _default_outcome(state):
    def outcome(a, b, _rng):
        left, right = rating(state, a), rating(state, b)
        return 1.0 if left > right else 0.0 if left < right else 0.5

    return outcome


def run_tournament(
    state,
    names,
    seed=0,
    outcome=None,
    bracket_size=None,
    matches_per_season=None,
):
    """Play one seeded single-elimination bracket and close a season if due.

    `outcome(a, b, rng)` returns a's score. The caller may supply a fixed
    result function for deterministic evidence; the default lets the current
    ratings decide. Returns (tournament, season_summary_or_None).
    """
    unique = []
    seen = set()
    for raw in names:
        name = str(raw).strip()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            unique.append(name)
    if len(unique) < 2:
        raise ValueError("a tournament needs at least two distinct names")
    size = 1
    ceiling = min(
        len(unique), max(2, _count(bracket_size or DEFAULT_BRACKET_SIZE, 1024))
    )
    while size * 2 <= ceiling:
        size *= 2
    entrants = unique[:size]
    rng = random.Random(int(seed))
    rng.shuffle(entrants)
    decide = outcome or _default_outcome(state)

    current = entrants
    rounds = []
    round_no = 1
    while len(current) > 1:
        pairs = []
        winners = []
        for index in range(0, len(current), 2):
            a, b = current[index], current[index + 1]
            score_a = _number(decide(a, b, rng), 0.5)
            deltas = record_match(state, a, b, min(1.0, max(0.0, score_a)))
            pairs.append(
                {"a": a, "b": b, "score_a": round(score_a, 2), "deltas": list(deltas)}
            )
            winners.append(a if score_a >= 0.5 else b)
        rounds.append({"round": round_no, "matches": pairs})
        current = winners
        round_no += 1

    tournament = {
        "id": state["next_tournament"],
        "season": state["season"],
        "seed": int(seed),
        "entrants": entrants,
        "rounds": rounds,
        "champion": current[0],
    }
    state["next_tournament"] += 1
    state["tournaments"].append(tournament)
    state["tournaments"] = state["tournaments"][-MAX_TOURNAMENTS:]
    for rnd in rounds:
        for match in rnd["matches"]:
            state["history"].append(
                {
                    "tournament": tournament["id"],
                    "season": tournament["season"],
                    "round": rnd["round"],
                    "a": match["a"],
                    "b": match["b"],
                    "score_a": match["score_a"],
                    "deltas": match["deltas"],
                }
            )
    state["history"] = state["history"][-MAX_HISTORY:]
    return tournament, rotate_season(state, matches_per_season)

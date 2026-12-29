"""ML-side league bookkeeping for #625.

The arena ratings and bout core are server-authoritative (#652/#653): the
server keeps the Elo ladder and rates every finished bout, and this module
never writes its arena file. :class:`LeagueBook` is the ML-side rating
record, using the ladder's row schema: it is the one home for tournament
ratings, standings, bout recording and season rotation, so no second parser
or migration policy grows beside the server's.

:func:`expected_score` converts a rating gap from the authoritative ladder
into an expected win rate without storing a local copy.

Everything is pure or file-backed with no server dependency, so it can be
tested in isolation and stays inert until a conductor opts in.
"""

import copy
import math

ELO_SCALE = 400.0
ELO_EXPONENT_LIMIT = 300.0


def expected_score(rating, opponent):
    """Elo expected score of `rating` against `opponent` in [0, 1].

    The formula is the server's (#653) so a rating gap from the authoritative
    ladder can be read as an expected win rate without storing a local copy.
    The power saturates before it can overflow on a large finite gap.
    """
    try:
        own = float(rating)
        other = float(opponent)
    except (TypeError, ValueError, OverflowError):
        return 0.5
    if not math.isfinite(own) or not math.isfinite(other):
        return 0.5
    gap = other - own
    if math.isinf(gap):
        return 0.0 if gap > 0 else 1.0
    exponent = gap / ELO_SCALE
    if exponent >= ELO_EXPONENT_LIMIT:
        return 0.0
    if exponent <= -ELO_EXPONENT_LIMIT:
        return 1.0
    return 1.0 / (1.0 + 10.0**exponent)


DEFAULT_RATING = 1000.0
RATING_FLOOR = 100.0
K_FACTOR = 32.0
DEFAULT_SEASON_MATCHES = 24
MAX_PAST_SEASONS = 20


def _number(value, default):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _count(value, cap=1000000):
    return max(0, min(int(_number(value, 0.0)), cap))


def _name_key(name):
    return str(name or "").strip().lower()


def _copy_rows(rows):
    return [dict(row) for row in rows if isinstance(row, dict)]


def _rating_row(key, rec):
    """One rating row from a record, or None when it cannot be trusted."""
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


def _normalize_record(data):
    """Trust a saved league record only as far as each field can be checked."""
    if not isinstance(data, dict):
        data = {}
    record = {
        "season": max(1, _count(data.get("season"))),
        "season_matches": _count(data.get("season_matches")),
        "bouts": _count(data.get("bouts")),
        "ratings": {},
        "past_seasons": [],
        "clamps": _count(data.get("clamps")),
    }
    raw = data.get("ratings")
    if isinstance(raw, dict):
        for key, rec in raw.items():
            row = _rating_row(key, rec)
            if row is None:
                continue
            normalized = str(key).strip().lower() or row["name"].lower()
            current = record["ratings"].get(normalized)
            if current is None:
                record["ratings"][normalized] = row
            else:
                record["ratings"][normalized] = _merge_rating_rows(current, row)
    past = data.get("past_seasons")
    if isinstance(past, list):
        rows = _copy_rows(past)[-MAX_PAST_SEASONS:]
        for row in rows:
            if isinstance(row.get("standings"), list):
                row["standings"] = _copy_rows(row["standings"])
        record["past_seasons"] = rows
    return record


class LeagueBook:
    """The ML-side rating store, one record per league.

    Rows use the arena ladder schema (name, rating, peak, wins, losses,
    draws, matches), so a server snapshot can seed a book and a book can be
    read as a ladder with no translation layer. The record is plain JSON:
    season, season_matches, bouts, ratings, past_seasons and clamps. A book
    never writes the server's arena file; the server stays authoritative there.
    """

    def __init__(self, record=None):
        self._record = _normalize_record(record)

    @property
    def season(self):
        return self._record["season"]

    @property
    def season_matches(self):
        return self._record["season_matches"]

    @property
    def clamps(self):
        return self._record["clamps"]

    def rating(self, name):
        """Current rating of a name, or the league default for a newcomer."""
        row = self._record["ratings"].get(_name_key(name))
        return row["rating"] if row else DEFAULT_RATING

    def _row(self, name):
        key = _name_key(name)
        if not key:
            raise ValueError("a competitor needs a name")
        row = self._record["ratings"].get(key)
        if row is None:
            row = _rating_row(key, {"name": name})
            self._record["ratings"][key] = row
        return row

    def record_match(self, a, b, score_a):
        """Rate one bout and return (delta_a, delta_b). score_a is 1, 0.5 or 0."""
        score_a = _number(score_a, 0.5)
        if not 0.0 <= score_a <= 1.0:
            raise ValueError(f"score_a must be between 0 and 1, got {score_a!r}")
        left_key, right_key = _name_key(a), _name_key(b)
        if not left_key or not right_key:
            raise ValueError("a competitor needs a name")
        if left_key == right_key:
            raise ValueError("a bout needs two distinct competitor names")
        left, right = self._row(a), self._row(b)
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
            self._record["clamps"] += 1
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
        self._record["season_matches"] += 1
        self._record["bouts"] += 1
        return applied_a, applied_b

    def standings(self):
        """Rating order, then name, independent of insertion order."""
        rows = (dict(row) for row in self._record["ratings"].values())
        return sorted(rows, key=lambda row: (-row["rating"], row["name"].lower()))

    def rotate_season(self, matches_per_season=None):
        """Close a full season and start the next. Ratings carry forward."""
        limit = max(1, _count(matches_per_season or DEFAULT_SEASON_MATCHES))
        if self._record["season_matches"] < limit:
            return None
        summary = {
            "season": self._record["season"],
            "matches": self._record["season_matches"],
            "standings": self.standings(),
        }
        past = self._record["past_seasons"]
        past.append(summary)
        self._record["past_seasons"] = past[-MAX_PAST_SEASONS:]
        self._record["season"] += 1
        self._record["season_matches"] = 0
        return summary

    def snapshot(self):
        """A copy of the record, safe to store or serialize."""
        return copy.deepcopy(self._record)

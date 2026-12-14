"""ML-side league bookkeeping for #625.

The arena ratings and bout core are server-authoritative (#652/#653): the
server keeps the Elo ladder and rates every finished bout, and this module
never writes its arena file. :class:`LeagueBook` is the ML-side rating
record, using the ladder's row schema: it is the one home for tournament
ratings, standings, bout recording and season rotation, so no second parser
or migration policy grows beside the server's.

The opponent book keeps the piece the server has no concept of -- who has
played whom, and with what result -- so a matchmaker can sample opponents
weighted toward the ones a policy loses to (PFSP-style prioritized
fictitious self-play). Ratings used in the champion metric are supplied by
the caller from the server snapshot; :func:`expected_score` only converts a
rating gap into an expected rate.

Everything is pure or file-backed with no server dependency, so it can be
tested in isolation and stays inert until a conductor opts in.
"""

import copy
import json
import math
import os
import random

DEFAULT_PRIOR = 0.1
DEFAULT_ALPHA = 1.0
ELO_SCALE = 400.0
ELO_EXPONENT_LIMIT = 300.0

_WIN = frozenset(("win", "w", 1, 1.0, True))
_LOSS = frozenset(("loss", "lose", "l", 0, 0.0, False))


def _outcome(value):
    """Normalize a bout outcome to a 'wins' / 'losses' / 'draws' row key.

    Accepts the words and the 1/0/0.5 numbers used by arena history so a
    recorded bout can be fed straight in. Unknown values, including JSON
    lists and objects, are a draw rather than a crash: a malformed row must
    not poison the sampling table.
    """
    try:
        if value in _WIN:
            return "wins"
        if value in _LOSS:
            return "losses"
    except TypeError:
        pass
    return "draws"


def _atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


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


def _valid_counts(counts):
    """Return a trusted counter row, or None for a corrupt one."""
    if not isinstance(counts, dict):
        return None
    row = {}
    for key in ("games", "wins", "losses", "draws"):
        value = counts.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        row[key] = value
    if sum(row[key] for key in ("wins", "losses", "draws")) != row["games"]:
        return None
    return row


class OpponentBook:
    """Per-entrant counts of bouts against each opponent.

    Stored separately from arena.json: the server owns that file, and two
    writers would lose updates. This is a private sampling ledger.
    """

    def __init__(self, path=None):
        self.path = os.path.abspath(path) if path else None
        self._rows = {}
        if self.path and os.path.exists(self.path):
            self._load()

    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            rows = data.get("opponents", data) if isinstance(data, dict) else {}
            if not isinstance(rows, dict):
                return
            clean = {}
            for entrant, opponents in rows.items():
                if not isinstance(opponents, dict):
                    continue
                valid = {}
                for other, counts in opponents.items():
                    row = _valid_counts(counts)
                    if row is not None:
                        valid[str(other)] = row
                if valid:
                    clean[str(entrant)] = valid
            self._rows = clean
        except (OSError, ValueError, TypeError):
            # A missing or corrupt ledger must never stop a run; start clean.
            self._rows = {}

    def save(self):
        """Atomic write, so a killed process leaves a readable ledger."""
        if not self.path:
            return
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        _atomic_write_json(self.path, {"version": 1, "opponents": self._rows})

    def record(self, entrant, opponent, outcome):
        row = self._rows.setdefault(str(entrant), {}).setdefault(
            str(opponent), {"games": 0, "wins": 0, "losses": 0, "draws": 0}
        )
        row["games"] += 1
        row[_outcome(outcome)] += 1

    def stats(self, entrant, opponent):
        return dict(
            self._rows.get(str(entrant), {}).get(
                str(opponent), {"games": 0, "wins": 0, "losses": 0, "draws": 0}
            )
        )

    def entrants(self):
        return sorted(self._rows)

    def snapshot(self):
        return {
            str(entrant): {str(k): dict(v) for k, v in opponents.items()}
            for entrant, opponents in self._rows.items()
        }


class PFSPMatcher:
    """Sample opponents weighted toward the ones an entrant loses to.

    Weight for an opponent is `prior + alpha * loss_rate`, where loss_rate is
    the entrant's losses against that opponent over their games there. A new
    matchup has loss_rate 0, so every candidate starts at the same prior and
    sampling is uniform until results arrive. The prior is the exploration
    floor: a policy that beats everyone still meets fresh opponents, and a
    bad matchup is never sampled exclusively.
    """

    def __init__(self, book=None, prior=DEFAULT_PRIOR, alpha=DEFAULT_ALPHA):
        self.book = book if book is not None else OpponentBook()
        self.prior = max(0.0, float(prior))
        self.alpha = max(0.0, float(alpha))

    def weights(self, entrant, candidates):
        weights = []
        for opponent in candidates:
            stats = self.book.stats(entrant, opponent)
            games = stats["games"]
            loss_rate = stats["losses"] / games if games else 0.0
            weights.append(max(0.0, self.prior + self.alpha * loss_rate))
        return weights

    def sample(self, entrant, candidates, k=1, rng=None):
        """Sample `k` opponents; `rng` makes a run reproducible."""
        candidates = list(candidates)
        if not candidates or k <= 0:
            return []
        chooser = rng if rng is not None else random
        weights = self.weights(entrant, candidates)
        if not any(w > 0 for w in weights):
            # Degenerate prior=0 and no losses: fall back to uniform so the
            # matchmaker still produces a bout.
            weights = [1.0] * len(candidates)
        return chooser.choices(candidates, weights=weights, k=k)

    def record_outcome(self, entrant, opponent, outcome):
        self.book.record(entrant, opponent, outcome)

    def weighted_win_rate(self, entrant, candidates):
        """Win rate under the PFSP sampling distribution, in [0, 1].

        This is the second half of the #625 metric: the champion's win rate
        where the weights are the very ones used to pick its opponents.
        """
        candidates = list(candidates)
        weights = self.weights(entrant, candidates)
        total = sum(weights)
        if total <= 0:
            if not candidates:
                return 0.0
            weights = [1.0] * len(candidates)
            total = float(len(candidates))
        rate = 0.0
        for opponent, weight in zip(candidates, weights, strict=False):
            stats = self.book.stats(entrant, opponent)
            games = stats["games"]
            win_rate = stats["wins"] / games if games else 0.0
            rate += weight * win_rate
        return rate / total

    def snapshot(self):
        return {
            "prior": self.prior,
            "alpha": self.alpha,
            "opponents": self.book.snapshot(),
        }


def _team_names(teams, key):
    """Read a team's names across the int/str keys arena history has used."""
    if not isinstance(teams, dict):
        return []
    names = teams.get(key) or teams.get(1 if key == "team1" else 2) or []
    if not names:
        names = teams.get("1" if key == "team1" else "2") or []
    return [str(name) for name in names]


def ingest_arena_history(book, rows):
    """Fold the server's authoritative `arena.recent` rows into a book.

    Each finished bout contributes one pairing record per cross-team pair,
    from BOTH perspectives: a win for the winner over the loser and a loss
    for the loser against the winner. PFSP samples from the entrant's own
    record, so the loser's losses must be in its own row. Bouts without a
    winner (0) are recorded as draws so they still count as encounters.
    Returns the number of bout rows consumed.
    """
    consumed = 0
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        teams = row.get("teams") or {}
        one = _team_names(teams, "team1")
        two = _team_names(teams, "team2")
        if not one or not two:
            continue
        winner = row.get("winner")
        for left in one:
            for right in two:
                if winner == 1:
                    book.record(left, right, "win")
                    book.record(right, left, "loss")
                elif winner == 2:
                    book.record(right, left, "win")
                    book.record(left, right, "loss")
                else:
                    book.record(left, right, "draw")
                    book.record(right, left, "draw")
        consumed += 1
    return consumed


def paired_seed_summary(champion, baseline):
    """Compare two per-seed score sequences with paired variance control.

    Both sequences are aligned by seed index so the comparison is paired:
    each seed is its own control, which is how the plan keeps variance down
    on deterministic seeds. Scores are 1 (win), 0 (loss) or 0.5 (draw).
    std_diff is the population standard deviation (divide by n), not the
    sample estimator. It describes these seeds rather than estimating a wider
    population.
    """
    champion = [float(x) for x in champion]
    baseline = [float(x) for x in baseline]
    if len(champion) != len(baseline):
        raise ValueError("champion and baseline must have one score per seed")
    n = len(champion)
    if not n:
        return {
            "n": 0,
            "champion_win_rate": 0.0,
            "baseline_win_rate": 0.0,
            "mean_diff": 0.0,
            "std_diff": 0.0,
            "seeds_won": 0,
        }
    diffs = [c - b for c, b in zip(champion, baseline, strict=False)]
    mean_diff = sum(diffs) / n
    var = sum((d - mean_diff) ** 2 for d in diffs) / n
    return {
        "n": n,
        "champion_win_rate": sum(champion) / n,
        "baseline_win_rate": sum(baseline) / n,
        "mean_diff": mean_diff,
        "std_diff": math.sqrt(var),
        "seeds_won": sum(1 for d in diffs if d > 0),
    }

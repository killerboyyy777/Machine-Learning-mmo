"""Arena tournament and season structure (#66).

This is a record layer above the league book and the arena ladder, not a
second ladder. ml.league.LeagueBook owns ratings, standings, bout recording
and season rotation; this module owns brackets, match history and the
versioned tournament file that nests one league record. The server keeps the
authoritative arena ladder in its own file and drives the season record from
its rated matches through SeasonRecord. It imports no server code and holds
no module-level mutable state, so a run that asks for a new state starts
clean after any other run.

Pairings use a private seeded Random. The world RNG stream is untouched, so
scheduling a tournament cannot shift combat or spawn rolls.
"""

import json
import math
import os
import random
import shutil
import time
from os.path import abspath, join

from ml.league import DEFAULT_SEASON_MATCHES, RATING_FLOOR, LeagueBook

STATE_VERSION = 2
DEFAULT_BRACKET_SIZE = 8
MAX_TOURNAMENTS = 50
MAX_HISTORY = 500

# Display caps for view(): the state file is already bounded, but one long
# season's standings are not, and a snapshot rebuilt every second must not
# grow with the population.
VIEW_STANDINGS = 20
VIEW_BRACKETS = 4
VIEW_SEASONS = 5
VIEW_SEASON_STANDINGS = 8
# A saved bracket row is not validated field by field on load, so the view
# caps what it walks: a hand-edited round list must not turn into a million
# copied matches in every snapshot.
VIEW_BRACKET_ROUNDS = 16
VIEW_BRACKET_MATCHES = 1024

STATE_FILE = join(
    abspath(os.environ.get("TEXTMMO_DATA_DIR") or os.getcwd()),
    "arena_tournaments.json",
)

# A save on another thread owns <state>.tmp and <state>.1.tmp; only a file old
# enough that no live write can hold it is a crash leftover.
TEMP_AGE_SECONDS = 3600

_CAPS = {
    "history": MAX_HISTORY,
    "tournaments": MAX_TOURNAMENTS,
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


def new_state():
    """An empty state with no shared containers."""
    return {
        "version": STATE_VERSION,
        "league": LeagueBook().snapshot(),
        "history": [],
        "tournaments": [],
        "next_tournament": 1,
    }


def _migrate(data):
    """Fill a saved state forward to the current version.

    Version 1 kept the league fields at the top level; version 2 nests the
    same rows under "league" so the league book has one schema. Missing keys
    and older records are kept where they can be trusted. The ladder file and
    every other save format stay untouched.
    """
    state = new_state()
    record = data.get("league")
    if not isinstance(record, dict):
        record = {
            field: data.get(field)
            for field in (
                "season",
                "season_matches",
                "ratings",
                "past_seasons",
                "clamps",
            )
        }
    state["league"] = LeagueBook(record).snapshot()
    for field, cap in _CAPS.items():
        value = data.get(field)
        if isinstance(value, list):
            state[field] = _copy_rows(value)[-cap:]
    highest = max((_count(row.get("id")) for row in state["tournaments"]), default=0)
    state["next_tournament"] = max(1, _count(data.get("next_tournament")), highest + 1)
    return state


def _read_state_file(path):
    """(data, error): a missing file is (None, None), a bad one (None, error)."""
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle), None
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError, UnicodeDecodeError, RecursionError) as e:
        # A huge integer raises plain ValueError, not JSONDecodeError, and
        # json.load overflows the stack on deeply nested input. The server
        # reads this file on every snapshot, so a crash here would freeze the
        # whole dashboard, not just the arena panel.
        return None, e


def _future_version(data):
    """The version when data is a record this build must not overwrite."""
    if not isinstance(data, dict):
        return None
    version = data.get("version")
    if (
        isinstance(version, int)
        and not isinstance(version, bool)
        and version > STATE_VERSION
    ):
        return version
    return None


def _bad_version(data):
    """True when a record carries a version that is not a usable integer.

    A missing version is a legacy v1 record. A present non-integer one is
    corruption: it must neither be loaded nor rotated over the backup (#2220).
    """
    if not isinstance(data, dict) or "version" not in data:
        return False
    version = data["version"]
    return isinstance(version, bool) or not isinstance(version, int)


def _torn_league(data):
    """True when a version 2 record carries no usable league object.

    Version 1 kept the league fields at the top level, so only a record that
    claims version 2 or later is expected to nest one (#2021). A v2 record
    without it would migrate to a fresh season and rotate the good backup
    away on the next save.
    """
    version = data.get("version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or version < 2:
        return False
    league = data.get("league")
    # save_state never writes an empty league, so {} is corruption, not a
    # fresh season, and accepting it rotates the good backup away (#2172).
    return not isinstance(league, dict) or not league


def _usable_backup(path):
    """The .1 copy when it is a record this build can migrate, else None.

    A backup from a newer build is refused like a newer primary: adopting it
    would migrate a half-understood record, and the next save would write
    this build's version over it (#2153).
    """
    backup, _ = _read_state_file(path + ".1")
    if not isinstance(backup, dict):
        return None
    version = backup.get("version", 1)
    if isinstance(version, bool) or not isinstance(version, int):
        print(
            f"Warning: tournament state {path}.1 version {version!r} is not an "
            "integer; ignoring it"
        )
        return None
    if version > STATE_VERSION:
        print(
            f"Warning: tournament state {path}.1 version {version} is newer; "
            "ignoring it"
        )
        return None
    if _torn_league(backup):
        return None
    return backup


def load_state(path=None):
    """Load a state file, or return an empty one.

    A missing file is normal. A future version is refused rather than guessed
    at, so a downgrade cannot write a half-understood record back to disk.
    """
    path = path or STATE_FILE
    # A kill mid-save leaves these beside the state; nothing else owns them
    # once they are older than any live write.
    for suffix in (".tmp", ".1.tmp"):
        candidate = path + suffix
        try:
            if time.time() - os.path.getmtime(candidate) > TEMP_AGE_SECONDS:
                os.remove(candidate)
        except OSError:
            pass
    data, error = _read_state_file(path)
    if error is None and os.path.isfile(path) and data in (None, {}):
        # A file that parses to null or {} is a torn write, not a state: the
        # same values a missing file gives, but the file is there, so the
        # previous copy still holds the standings (#2045).
        error = "empty document"
    if error is None and data is not None and not isinstance(data, dict):
        error = f"not an object ({type(data).__name__})"
    if error is not None:
        print(f"Warning: could not load tournament state {path}: {error}")
        backup = _usable_backup(path)
        if backup is not None:
            # A torn primary keeps the standings only in the previous copy;
            # starting a new season would discard them (#1968).
            print(f"Warning: tournament state {path} recovered from {path}.1")
            data = backup
        else:
            data = None
    if not isinstance(data, dict):
        return new_state()
    if "version" in data:
        version = data["version"]
        if _bad_version(data):
            print(
                f"Warning: tournament state {path} version {version!r} is not an "
                "integer"
            )
            backup = _usable_backup(path)
            if backup is not None:
                print(f"Warning: tournament state {path} recovered from {path}.1")
                data = backup
            else:
                return new_state()
        elif version > STATE_VERSION:
            print(
                f"Warning: tournament state {path} version {version} is newer; "
                "starting fresh"
            )
            return new_state()
    if _torn_league(data):
        # _migrate would hand the torn record to LeagueBook, which starts a
        # fresh season and loses every standing (#2021).
        print(f"Warning: tournament state {path} league has the wrong type")
        backup = _usable_backup(path)
        if backup is not None:
            print(f"Warning: tournament state {path} recovered from {path}.1")
            data = backup
        else:
            return new_state()
    return _migrate(data)


def save_state(state, path=None):
    """Write the state atomically. False means the old file is still intact."""
    path = path or STATE_FILE
    try:
        with open(path, encoding="utf-8") as handle:
            existing = json.load(handle)
    except (
        FileNotFoundError,
        OSError,
        ValueError,
        UnicodeDecodeError,
        RecursionError,
    ):
        # A huge integer literal raises plain ValueError, not JSONDecodeError,
        # so the corrupt primary is skipped instead of stopping the save.
        existing = None
    if isinstance(existing, dict):
        version = _future_version(existing)
        if version is not None:
            print(
                f"Warning: tournament state {path} version {version} is newer; "
                "not overwriting"
            )
            return False
    payload = dict(state)
    payload["version"] = STATE_VERSION
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        backup, _ = _read_state_file(path + ".1")
        if (
            isinstance(existing, dict)
            and existing
            and not _torn_league(existing)
            and not _bad_version(existing)
            and _future_version(backup) is None
        ):
            # Rotate only a readable, non-empty primary: after a backup
            # recovery the primary is still torn (or empty), and copying it
            # over .1 would destroy the only good copy (#1968, #2021, #2045).
            # A backup from a newer build is that build's only copy, so it is
            # never rotated over either (#2168).
            backup_tmp = path + ".1.tmp"
            try:
                with open(path, "rb") as source, open(backup_tmp, "wb") as target:
                    shutil.copyfileobj(source, target)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(backup_tmp, path + ".1")
            except OSError:
                try:
                    os.remove(backup_tmp)
                except OSError:
                    pass
        os.replace(tmp, path)
    except OSError as e:
        print(f"Warning: could not save tournament state {path}: {e}")
        return False
    return True


def rating(state, name):
    """Current rating of a name, or the league default for a newcomer."""
    return LeagueBook(state["league"]).rating(name)


def record_match(state, a, b, score_a):
    """Rate one bout into the league record and return (delta_a, delta_b)."""
    book = LeagueBook(state["league"])
    deltas = book.record_match(a, b, score_a)
    state["league"] = book.snapshot()
    return deltas


def standings(state):
    """Rating order, then name, independent of insertion order."""
    return LeagueBook(state["league"]).standings()


def rotate_season(state, matches_per_season=None):
    """Close a full season and start the next. Ratings carry forward."""
    book = LeagueBook(state["league"])
    summary = book.rotate_season(matches_per_season)
    if summary is not None:
        state["league"] = book.snapshot()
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
        "season": state["league"]["season"],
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


def _unique_names(names):
    """Non-empty names with case-insensitive duplicates dropped, in order."""
    seen = set()
    unique = []
    for raw in names or []:
        name = str(raw).strip()
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            unique.append(name)
    return unique


class SeasonRecord:
    """One season file driven by finished matches.

    The server builds one at startup and hands it every rated match, so the
    season path runs by default instead of waiting for an offline script.
    Each match becomes one league bout per cross-team pair, a season closes
    at ``matches_per_season`` with a seeded bracket over the standings, and
    ratings carry into the next season. The file is the existing versioned
    tournament record: this class adds no new save format, reads no arena
    ladder and touches no checkpoint.

    A probe builds one on a scratch path and drives the same path without a
    server. Writes are atomic and a failed write keeps the record dirty for
    the next flush; a newer-version file on disk is never overwritten.
    """

    def __init__(self, path=None, matches_per_season=None, bracket_size=None):
        self.path = path or STATE_FILE
        self.matches_per_season = max(
            1, _count(matches_per_season or DEFAULT_SEASON_MATCHES)
        )
        self.bracket_size = max(2, _count(bracket_size or DEFAULT_BRACKET_SIZE, 1024))
        self.state = load_state(self.path)
        self.dirty = False

    def record(self, team1, team2, winner=0):
        """Fold one finished match in. Returns a summary of what changed.

        ``winner`` is 1, 2 or 0 for a draw, the server's arena result. A bout
        is one cross-team pair, so a 2v2 match records four. Recording a
        match can close the season, which runs the bracket and rotates.
        """
        one, two = _unique_names(team1), _unique_names(team2)
        keys = {name.lower() for name in one}
        score = 0.5 if winner == 0 else 1.0 if winner == 1 else 0.0
        bouts = 0
        for left in one:
            for right in two:
                if right.lower() in keys:
                    continue
                record_match(self.state, left, right, score)
                bouts += 1
        closed = self._close_if_due() if bouts else None
        saved = self.save() if bouts else self.flush()
        return {
            "bouts": bouts,
            "season": self.state["league"]["season"],
            "closed": closed,
            "saved": saved,
        }

    def _close_if_due(self):
        """Run the season final and rotate when the limit is reached."""
        if self.state["league"]["season_matches"] < self.matches_per_season:
            return None
        names = [row["name"] for row in standings(self.state)]
        if len(names) >= 2:
            _, closed = run_tournament(
                self.state,
                names,
                seed=self.state["league"]["season"],
                bracket_size=self.bracket_size,
                matches_per_season=self.matches_per_season,
            )
            return closed
        return rotate_season(self.state, self.matches_per_season)

    def save(self):
        """Write the record atomically. False means the file was left alone."""
        self.dirty = not save_state(self.state, self.path)
        return not self.dirty

    def flush(self):
        """Retry one failed save. True when nothing is left unsaved."""
        return self.save() if self.dirty else True

    def view(self):
        """The published read-only block, same shape as the server's."""
        return view(self.state, season_limit=self.matches_per_season)


def _standing_row(row):
    """One display row from a stored standing, or None when it is unusable."""
    if not isinstance(row, dict):
        return None
    name = str(row.get("name") or "").strip()
    if not name:
        return None
    rating = max(RATING_FLOOR, _number(row.get("rating"), 0.0))
    return {
        "name": name,
        "rating": round(rating, 2),
        "peak": round(max(rating, _number(row.get("peak"), rating)), 2),
        "wins": _count(row.get("wins")),
        "losses": _count(row.get("losses")),
        "draws": _count(row.get("draws")),
        "matches": _count(row.get("matches")),
    }


def _bracket_view(row):
    """One bracket as display copies, or None for a malformed record."""
    if not isinstance(row, dict):
        return None
    rounds = []
    budget = VIEW_BRACKET_MATCHES
    raw_rounds = row.get("rounds")
    for rnd in (raw_rounds if isinstance(raw_rounds, list) else [])[
        :VIEW_BRACKET_ROUNDS
    ]:
        if not isinstance(rnd, dict):
            continue
        matches = []
        raw_matches = rnd.get("matches")
        for match in raw_matches if isinstance(raw_matches, list) else []:
            if budget <= 0:
                break
            if not isinstance(match, dict):
                continue
            budget -= 1
            deltas = match.get("deltas")
            matches.append(
                {
                    "a": str(match.get("a") or ""),
                    "b": str(match.get("b") or ""),
                    "score_a": round(
                        min(1.0, max(0.0, _number(match.get("score_a"), 0.5))), 2
                    ),
                    "deltas": [
                        round(_number(delta, 0.0), 2)
                        for delta in (deltas if isinstance(deltas, list) else [])[:2]
                    ],
                }
            )
        rounds.append({"round": _count(rnd.get("round")), "matches": matches})
    entrants = row.get("entrants")
    return {
        "id": _count(row.get("id")),
        "season": _count(row.get("season")),
        "seed": _count(row.get("seed")),
        "champion": str(row.get("champion") or ""),
        "entrants": [
            str(name)
            for name in (entrants if isinstance(entrants, list) else [])[:1024]
        ],
        "rounds": rounds,
    }


def view(state, season_limit=DEFAULT_SEASON_MATCHES):
    """Read-only bracket and standings view for the server snapshot.

    The server calls this with whatever load_state read and publishes the
    result; nothing here records a bout, rotates a season or saves, so the
    ladder file, the checkpoint and every stored total stay untouched. The
    lists are display copies under fixed caps, so a long season or an old
    bracket cannot grow the snapshot without bound.
    """
    data = state if isinstance(state, dict) else {}
    league = LeagueBook(data.get("league")).snapshot()
    standings = LeagueBook(league).standings()
    seasons = []
    for row in league["past_seasons"][-VIEW_SEASONS:]:
        if not isinstance(row, dict):
            continue
        raw = row.get("standings")
        rows = [
            clean
            for clean in (
                _standing_row(standing)
                for standing in (raw if isinstance(raw, list) else [])
            )
            if clean is not None
        ]
        seasons.append(
            {
                "season": _count(row.get("season")),
                "matches": _count(row.get("matches")),
                "standings": rows[:VIEW_SEASON_STANDINGS],
                "standings_size": len(rows),
            }
        )
    tournaments = data.get("tournaments")
    tournaments = tournaments if isinstance(tournaments, list) else []
    brackets = [
        clean
        for clean in (_bracket_view(row) for row in tournaments[-VIEW_BRACKETS:])
        if clean is not None
    ]
    history = data.get("history")
    return {
        "version": STATE_VERSION,
        "season": league["season"],
        "season_matches": league["season_matches"],
        "season_limit": season_limit,
        "clamps": league["clamps"],
        "standings": standings[:VIEW_STANDINGS],
        "standings_size": len(standings),
        "rating_total": round(
            sum(row["rating"] for row in league["ratings"].values()), 2
        ),
        "past_seasons": seasons,
        "past_season_count": len(league["past_seasons"]),
        "brackets": brackets,
        "bracket_count": len(tournaments),
        "match_count": len(history) if isinstance(history, list) else 0,
        "bout_count": league["bouts"],
    }

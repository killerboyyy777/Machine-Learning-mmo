"""Versioned scores.json and safe companion rows on load (#980).

Run from the repo root:  python tests/test_scores_version.py
"""

import contextlib
import copy
import io
import json
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
import server as srv  # noqa: E402


def _write(path, payload):
    with open(path, "w") as f:
        json.dump(payload, f)


_saved_scores = copy.deepcopy(srv.SCORES)
_saved_file = srv.SCORES_FILE
_saved_blocked = srv.SCORES_FILE_BLOCKED
_saved_warning_at = getattr(srv, "_scores_blocked_warning_at", 0.0)
try:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "scores.json")
        srv.SCORES_FILE = path
        srv.SCORES = {}

        # Manual edits can differ only by case. The later entry still wins,
        # but the collapse must not be silent (#1098).
        _write(
            path,
            {
                "version": srv.SCORES_VERSION,
                "scores": {"Alice": {"level": 1}, "alice": {"level": 2}},
            },
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert srv.load_scores() == {"alice": {"level": 2}}
        assert "duplicate score key 'alice'" in out.getvalue(), out.getvalue()
        print("SCORES_CASE_DUPLICATE_OK")

        # A future version is left on disk and blocks writes, as the other
        # versioned state files do.
        raw = {"version": srv.SCORES_VERSION + 1, "scores": {"future": {}}}
        _write(path, raw)
        srv.SCORES_FILE_BLOCKED = False
        srv._scores_blocked_warning_at = 0.0
        assert srv.load_scores() == {}, "future scores were loaded"
        assert srv.SCORES_FILE_BLOCKED is True
        assert srv.world_snapshot()["server"]["scores_save_blocked"] is True
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            for _ in range(5):
                assert srv.save_scores() is False
        lines = [line for line in out.getvalue().splitlines() if "blocked" in line]
        assert len(lines) == 1, out.getvalue()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert srv.save_scores() is False
        assert out.getvalue() == "", out.getvalue()
        srv._scores_blocked_warning_at -= srv.SCORES_BLOCKED_WARNING_SECONDS
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert srv.save_scores() is False
        assert "blocked" in out.getvalue(), out.getvalue()
        with open(path) as f:
            assert json.load(f) == raw, "future file was overwritten"
        print("SCORES_FUTURE_UNTOUCHED_OK")

        # A bad backup beside a healthy primary cannot veto saves.
        _write(path, {"version": srv.SCORES_VERSION, "scores": {"ok": {}}})
        _write(
            path + ".1",
            {"version": srv.SCORES_VERSION + 1, "scores": {"bad": {}}},
        )
        srv.SCORES_FILE_BLOCKED = False
        assert set(srv.load_scores()) == {"ok"}
        assert srv.SCORES_FILE_BLOCKED is False
        assert srv.save_scores() is True
        print("SCORES_BAD_BACKUP_SAVES_OK")

        # Non-dict entries are skipped; get_score_entry can repair the name.
        _write(
            path,
            {
                "version": srv.SCORES_VERSION,
                "scores": {"good": {"level": 2}, "scalar": 7},
            },
        )
        srv.SCORES_FILE_BLOCKED = False
        loaded = srv.load_scores()
        assert loaded == {"good": {"level": 2}}, loaded
        srv.SCORES = loaded
        fixed = srv.get_score_entry("Scalar")
        assert isinstance(fixed, dict) and fixed["level"] == 1, fixed
        print("SCORES_SCALAR_SKIPPED_OK")

        # The default backfill runs once per entry, not on every lookup,
        # and a replaced entry is normalized again (#2253).
        class CountingEntry(dict):
            def __init__(self):
                super().__init__()
                self.setdefaults = 0

            def setdefault(self, key, default=None):
                self.setdefaults += 1
                return super().setdefault(key, default)

        probe = CountingEntry()
        srv.SCORES["cacheprobe"] = probe
        srv.get_score_entry("CacheProbe")
        first = probe.setdefaults
        assert first > 0, first
        srv.get_score_entry("CacheProbe")
        assert probe.setdefaults == first, (probe.setdefaults, first)
        replaced = CountingEntry()
        srv.SCORES["cacheprobe"] = replaced
        srv.get_score_entry("CacheProbe")
        assert replaced.setdefaults > 0, replaced.setdefaults
        srv.SCORES.pop("cacheprobe", None)
        print("SCORE_ENTRY_NORMALIZED_ONCE_OK")

        # Unversioned files (including a bare "{}" seed) are refused in 2.0.
        _write(path, {"legacy": {"level": 3}})
        assert srv.load_scores() == {}
        assert srv.SCORES_FILE_BLOCKED is True
        srv._set_scores_blocked(False)
        _write(path, {})
        assert srv.load_scores() == {}
        assert srv.SCORES_FILE_BLOCKED is True
        srv._set_scores_blocked(False)
        _write(path, {"version": 1, "scores": {}})
        assert srv.load_scores() == {}
        assert srv.SCORES_FILE_BLOCKED is False
        print("SCORES_UNVERSIONED_REFUSED_OK")
finally:
    srv.SCORES_FILE = _saved_file
    srv.SCORES.clear()
    srv.SCORES.update(_saved_scores)
    srv.SCORES_FILE_BLOCKED = _saved_blocked
    srv._scores_blocked_warning_at = _saved_warning_at

# --- companion rows are clamped and finite on load -------------------------
base = {"species": "wolf", "name": "Wolf", "hp": 20, "xp": 5, "acquired_at": 1.0}
rec = srv._normalize_companion_record(dict(base, level=100000))
assert rec is not None and rec["level"] == srv.COMPANION_LEVEL_CAP, rec
rec = srv._normalize_companion_record(dict(base, level=0))
assert rec is not None and rec["level"] == 1, rec
rec = srv._normalize_companion_record(dict(base, level=3))
assert rec is not None and rec["level"] == 3, rec
for bad in (
    {"xp": float("inf")},
    {"downed_until": float("nan")},
    {"acquired_at": float("inf")},
    {"hp": float("inf")},
):
    assert srv._normalize_companion_record(dict(base, **bad)) is None, bad
print("COMPANION_CLAMP_OK")

print("ALL_SCORES_VERSION_OK")

"""server_config.json obeys the strict config contract (#981, #1491, #2361).

Run from the repo root:  python tests/test_config_bounds.py

A file without a version is refused like an unsupported version. A file with
an unknown key, wrong nesting, a bad type or an out-of-range value stops
startup with the full location instead of keeping the default.
"""

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
import config_schema  # noqa: E402
import server as srv  # noqa: E402

KEYS = (
    "CONFIG_FILE",
    "MAX_PLAYERS_PER_ROOM",
    "SCORE_ENTRY_MAX",
    "DEATH_ITEM_DROP_PCT",
    "TAX_RATE",
    "GROUND_ITEM_CAP",
    "AUTH_TOKEN_REQUIRED",
)
_saved = {key: getattr(srv, key) for key in KEYS}


def _write(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def _rejects(path, payload, *fragments):
    _write(path, payload)
    try:
        srv._apply_config()
    except config_schema.ConfigError as exc:
        text = str(exc)
        for fragment in fragments:
            assert fragment in text, (fragment, text)
        return text
    raise AssertionError(f"accepted {payload!r}")


try:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "server_config.json")
        srv.CONFIG_FILE = path

        # A v0 file (no version) is refused, not half-read.
        _rejects(
            path,
            {"economy": {"TAX_RATE": 0.25, "GROUND_ITEM_CAP": 40}},
            "version must be an integer",
            "got None",
        )
        print("CONFIG_V0_REFUSED_OK")

        # The version 1 envelope with valid values applies them.
        _write(
            path,
            {
                "version": 1,
                "limits": {"MAX_PLAYERS_PER_ROOM": 8},
                "scoring": {"SCORE_ENTRY_MAX": 500, "DEATH_ITEM_DROP_PCT": 25},
                "economy": {"GROUND_ITEM_CAP": 12},
            },
        )
        srv._apply_config()
        assert srv.MAX_PLAYERS_PER_ROOM == 8
        assert srv.SCORE_ENTRY_MAX == 500 and srv.GROUND_ITEM_CAP == 12
        assert srv.DEATH_ITEM_DROP_PCT == 25 and isinstance(
            srv.DEATH_ITEM_DROP_PCT, int
        ), "a float-typed percentage must not change an int global's type"
        print("CONFIG_VALID_VALUES_APPLIED_OK")

        # Paired knobs pass their own bounds but cannot be crossed (#2359).
        before_min, before_max = srv.GUILD_NAME_MIN, srv.GUILD_NAME_MAX
        _rejects(
            path,
            {"version": 1, "guilds": {"GUILD_NAME_MIN": 30, "GUILD_NAME_MAX": 5}},
            "GUILD_NAME_MIN",
            "GUILD_NAME_MAX",
        )
        assert (srv.GUILD_NAME_MIN, srv.GUILD_NAME_MAX) == (before_min, before_max)
        _write(
            path,
            {"version": 1, "guilds": {"GUILD_NAME_MIN": 30, "GUILD_NAME_MAX": 30}},
        )
        srv._apply_config()
        assert (srv.GUILD_NAME_MIN, srv.GUILD_NAME_MAX) == (30, 30)
        srv.GUILD_NAME_MIN, srv.GUILD_NAME_MAX = before_min, before_max
        print("CONFIG_PAIRED_BOUNDS_OK")

        # A version this build does not know is refused, not half-read.
        _rejects(path, {"version": 2}, "version 2", "not supported")
        _rejects(path, {"version": "1"}, "version must be an integer")
        print("CONFIG_VERSION_REFUSED_OK")

        # Unknown keys fail with file, section, key and value.
        _rejects(
            path,
            {"version": 1, "scoring": {"DUNGEON_MAX_FLOORs": 60}},
            "server_config.json",
            "scoring.DUNGEON_MAX_FLOORs",
            "60",
        )
        # A real global outside the schema cannot be redirected.
        _rejects(
            path, {"version": 1, "flags": {"CONFIG_FILE": "/tmp/evil.json"}}, "flags"
        )
        assert srv.CONFIG_FILE == path
        print("CONFIG_UNKNOWN_KEY_FATAL_OK")

        # Wrong nesting names where the key belongs.
        _rejects(
            path,
            {"version": 1, "scoring": {"TAX_RATE": 0.2}},
            "TAX_RATE",
            "scoring",
            "economy",
        )
        # Out-of-range values and bad types fail the same way.
        _rejects(
            path,
            {"version": 1, "limits": {"MAX_PLAYERS_PER_ROOM": 0}},
            "MAX_PLAYERS_PER_ROOM",
            "0",
            "outside",
        )
        _rejects(
            path, {"version": 1, "economy": {"TAX_RATE": "abc"}}, "TAX_RATE", "abc"
        )
        # A section that is not an object is a nesting error, not a skip.
        _rejects(path, {"version": 1, "economy": 5}, "'economy'", "must be an object")
        # An unknown section is refused even when it is empty or comment-only.
        _rejects(path, {"version": 1, "bogus": {}}, "unknown section", "bogus")
        _rejects(
            path,
            {"version": 1, "bogus": {"_comment": "hi"}},
            "unknown section",
            "bogus",
        )
        _rejects(
            path,
            {"version": 1, "reward_shaping": {}},
            "unknown section",
            "other config",
        )
        _rejects(path, [], "top-level value must be an object")
        print("CONFIG_BAD_SHAPE_FATAL_OK")

        # The legacy token alias is retired: TEXTMMO_REQUIRE_TOKEN is the
        # only switch, so the file key is an unknown key now.
        assert not hasattr(srv, "CONFIG_BOOL_KEYS")
        _rejects(
            path,
            {"version": 1, "economy": {"AUTH_TOKEN_REQUIRED": "false"}},
            "AUTH_TOKEN_REQUIRED",
        )
        _rejects(
            path, {"version": 1, "flags": {"AUTH_TOKEN_REQUIRED": "false"}}, "flags"
        )
        assert srv.AUTH_TOKEN_REQUIRED == _saved["AUTH_TOKEN_REQUIRED"]
        print("CONFIG_TOKEN_ALIAS_RETIRED_OK")

        # A failed load leaves no partial override behind.
        _write(
            path,
            {"version": 1, "economy": {"TAX_RATE": 0.33}, "scoring": {"NOPE": 1}},
        )
        before_bad = srv.TAX_RATE
        try:
            srv._apply_config()
        except config_schema.ConfigError:
            pass
        assert srv.TAX_RATE == before_bad, "half of a bad file applied"
        print("CONFIG_NO_PARTIAL_APPLY_OK")

        # An explicit --config that is missing is an error, while the
        # implicit default file stays optional (#1696). --migrate-config
        # keeps the probe short: it exits before doing any migration work.
        srv.CONFIG_FILE = os.path.join(tmp, "typo.json")
        srv._apply_config()
        try:
            srv._apply_config(required=True)
        except config_schema.ConfigError as exc:
            assert "typo.json" in str(exc) and "not found" in str(exc), exc
        else:
            raise AssertionError("a missing explicit --config was ignored")
        out = subprocess.run(
            [
                sys.executable,
                os.path.join(ROOT, "server.py"),
                "--config",
                os.path.join(tmp, "typo.json"),
                "--migrate-config",
            ],
            capture_output=True,
            text=True,
            cwd=tmp,
        )
        assert out.returncode == 2, (out.returncode, out.stdout, out.stderr)
        assert "typo.json" in out.stdout and "file not found" in out.stdout, out.stdout
        print("CONFIG_EXPLICIT_MISSING_OK")
finally:
    for key, value in _saved.items():
        setattr(srv, key, value)

print("ALL_CONFIG_BOUNDS_OK")

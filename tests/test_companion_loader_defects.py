"""Companion loader must survive bad player metadata and bound downed windows (#1190, #1191, #1196).

Run from the repo root:  python tests/test_companion_loader_defects.py
"""

import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
import server as srv  # noqa: E402

SPECIES = sorted(srv.COMPANIONS)[0]
INF = "1e9999"
HUGE = 10**400
FUTURE = "1e100"

SAVED = {
    "players": srv.COMPANION_PLAYERS,
    "blocked": srv.COMPANION_FILE_BLOCKED,
    "dirty": srv._companions_dirty,
    "tick": srv.DRONELANG_TICK,
    "file": srv.COMPANIONS_FILE,
}


def _restore():
    srv.COMPANION_PLAYERS = SAVED["players"]
    srv.COMPANION_FILE_BLOCKED = SAVED["blocked"]
    srv._companions_dirty = SAVED["dirty"]
    srv.DRONELANG_TICK = SAVED["tick"]
    srv.COMPANIONS_FILE = SAVED["file"]


def _write(path, payload):
    text = json.dumps(payload)
    text = text.replace('"1e9999"', "1e9999").replace('"1e100"', "1e100")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _rec(hp=1, downed_until=0.0):
    return {
        "species": SPECIES,
        "name": "Pet",
        "level": 1,
        "xp": 0.0,
        "hp": hp,
        "downed_until": downed_until,
        "script": "",
        "acquired_at": 0.0,
    }


def test_oversized_player_metadata(tmp):
    path = os.path.join(tmp, "companions.json")
    _write(
        path,
        {
            "version": srv.COMPANION_VERSION,
            "players": {
                "alice": {"companions": [_rec()], "active": 0, "updated_at": 1.0},
                "bob": {"companions": [_rec()], "active": INF},
                "carol": {"companions": [_rec()], "active": 0, "updated_at": HUGE},
            },
        },
    )
    loaded = srv.load_companions(path)
    assert set(loaded) == {"alice", "bob", "carol"}, loaded
    assert loaded["bob"]["active"] == 0, loaded["bob"]
    assert loaded["carol"]["updated_at"] == 0.0, loaded["carol"]
    print("COMPANION_OVERSIZED_METADATA_OK")


def test_non_list_companions(tmp):
    path = os.path.join(tmp, "companions.json")
    good = {
        "version": srv.COMPANION_VERSION,
        "players": {"alice": {"companions": [_rec(hp=7)], "active": 0}},
    }
    _write(path + ".1", good)
    _write(
        path,
        {
            "version": srv.COMPANION_VERSION,
            "players": {
                "alice": {"companions": [_rec()], "active": 0},
                "bob": {"companions": 5},
                "carol": {"companions": True},
            },
        },
    )
    # A torn roster is a torn file: loading it as empty would let the next
    # save persist the loss over the readable backup (#2020).
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        loaded = srv.load_companions(path)
    assert set(loaded) == {"alice"}, loaded
    assert loaded["alice"]["companions"][0]["hp"] == 7, loaded["alice"]
    assert "trying backup" in out.getvalue(), out.getvalue()
    # With no readable backup the torn row is dropped and the rest survives.
    os.remove(path + ".1")
    loaded = srv.load_companions(path)
    assert set(loaded) == {"alice"}, loaded
    print("COMPANION_NON_LIST_OK")


def test_case_variant_keys(tmp):
    path = os.path.join(tmp, "companions.json")
    _write(
        path,
        {
            "version": srv.COMPANION_VERSION,
            "players": {
                "Alice": {"companions": [_rec(hp=7)], "active": 0, "updated_at": 2.0},
                "alice": {"companions": [_rec(hp=1)], "active": 0, "updated_at": 1.0},
            },
        },
    )
    loaded = srv.load_companions(path)
    assert set(loaded) == {"alice"}, loaded
    assert loaded["alice"]["companions"][0]["hp"] == 7, loaded["alice"]
    print("COMPANION_CASE_VARIANT_OK")


def test_far_future_downed(tmp):
    path = os.path.join(tmp, "companions.json")
    now = time.time()
    _write(
        path,
        {
            "version": srv.COMPANION_VERSION,
            "players": {
                "alice": {
                    "companions": [_rec(hp=0, downed_until=FUTURE)],
                    "active": 0,
                }
            },
        },
    )
    loaded = srv.load_companions(path)
    rec = loaded["alice"]["companions"][0]
    bound = now + srv.COMPANION_DOWNED_SECONDS + 300
    assert rec["downed_until"] <= bound, rec
    assert srv._companion_revive_cost(rec) <= 10 * srv.COMPANION_REVIVE_GOLD_PER_MINUTE

    raw = _rec(hp=0, downed_until=1e100)
    assert srv._companion_revive_cost(raw) <= (
        10 * srv.COMPANION_REVIVE_GOLD_PER_MINUTE
    )

    srv.COMPANION_PLAYERS = loaded
    asyncio.run(srv.tick_companions(bound + 1))
    healed = srv._companion_active("alice")
    assert healed is not None and healed["hp"] > 0, healed
    assert not srv._companion_is_downed(healed, bound + 1), healed
    print("COMPANION_DOWNED_BOUND_OK")


def test_backup_rotation_and_recovery(tmp):
    path = os.path.join(tmp, "companions.json")
    rec = _rec()
    rec["xp"] = 12.5
    players = {"alice": {"companions": [rec], "active": 0, "updated_at": 1.0}}
    saved_players = srv.COMPANION_PLAYERS
    srv.COMPANION_PLAYERS = players
    try:
        for stale in (path, path + ".1"):
            if os.path.exists(stale):
                os.remove(stale)
        assert srv.save_companions(path) is True
        assert os.path.isfile(path)
        assert not os.path.exists(
            path + ".1"
        ), "fresh save rotated without a prior file"
        srv.COMPANION_PLAYERS = {}
        assert srv.save_companions(path) is True
        with open(path + ".1", encoding="utf-8") as f:
            assert json.load(f)["players"] == players, "prior save was not rotated"
        expected = srv.load_companions(path + ".1")
        assert expected["alice"]["companions"][0]["xp"] == 12.5, expected

        with open(path, "w", encoding="utf-8") as f:
            f.write("{not json")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            recovered = srv.load_companions(path)
        assert recovered == expected, recovered
        assert "recovered from companions.json.1" in out.getvalue(), out.getvalue()
        assert srv.COMPANION_FILE_BLOCKED is SAVED["blocked"]

        os.remove(path)
        assert srv.load_companions(path) == recovered
        print("COMPANION_BACKUP_RECOVERY_OK")
    finally:
        srv.COMPANION_PLAYERS = saved_players


def test_backup_survives_save_after_recovery(tmp):
    path = os.path.join(tmp, "companions.json")
    rec = _rec()
    rec["xp"] = 12.5
    players = {"alice": {"companions": [rec], "active": 0, "updated_at": 1.0}}
    saved_players = srv.COMPANION_PLAYERS
    saved_file = srv.COMPANIONS_FILE
    saved_blocked = srv.COMPANION_FILE_BLOCKED
    srv.COMPANIONS_FILE = path
    srv.COMPANION_FILE_BLOCKED = False
    srv.COMPANION_PLAYERS = players
    try:
        for stale in (path, path + ".1"):
            if os.path.exists(stale):
                os.remove(stale)
        assert srv.save_companions()
        assert srv.save_companions()
        with open(path, "w", encoding="utf-8") as f:
            f.write("{corrupt")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            recovered = srv.load_companions()
        assert recovered["alice"]["companions"][0]["xp"] == 12.5, recovered
        assert "recovered from companions.json.1" in out.getvalue(), out.getvalue()

        srv.COMPANION_PLAYERS = recovered
        assert srv.save_companions()
        with open(path + ".1", encoding="utf-8") as f:
            backup = json.load(f)
        assert backup["players"] == players, backup
        assert backup["players"]["alice"]["companions"][0]["xp"] == 12.5
        with open(path, encoding="utf-8") as f:
            assert json.load(f)["players"] == recovered

        assert srv.save_companions()
        with open(path + ".1", encoding="utf-8") as f:
            rotated = json.load(f)
        assert rotated["players"] == recovered, rotated
        print("COMPANION_BACKUP_SURVIVES_RECOVERY_SAVE_OK")
    finally:
        srv.COMPANION_PLAYERS = saved_players
        srv.COMPANIONS_FILE = saved_file
        srv.COMPANION_FILE_BLOCKED = saved_blocked


def test_unknown_version_backup_and_failed_write(tmp):
    path = os.path.join(tmp, "companions.json")
    players = {"alice": {"companions": [_rec()], "active": 0, "updated_at": 1.0}}
    real_replace = srv.os.replace
    srv.COMPANIONS_FILE = path
    srv.COMPANION_FILE_BLOCKED = False
    srv.COMPANION_PLAYERS = players
    try:
        _write(path, {"version": srv.COMPANION_VERSION, "players": players})
        _write(path + ".1", {"version": srv.COMPANION_VERSION + 99, "players": {}})
        assert srv.load_companions() == srv.load_companions(path)
        assert srv.COMPANION_FILE_BLOCKED is False
        assert srv.save_companions() is True

        def fail_replace(src, dst):
            raise OSError("simulated replace failure")

        srv.os.replace = fail_replace
        try:
            assert srv.save_companions() is False
        finally:
            srv.os.replace = real_replace
        assert not os.path.exists(path + ".tmp"), "temp file left behind"
        print("COMPANION_BACKUP_WRITE_GUARDS_OK")
    finally:
        srv.os.replace = real_replace


def test_offline_store_reaped():
    now = time.time()
    rec = _rec(hp=10)
    saved_players = srv.COMPANION_PLAYERS
    saved_summoned = set(srv.COMPANION_SUMMONED)
    saved_max = srv.COMPANION_MAX_PLAYERS
    try:
        srv.COMPANION_SUMMONED.clear()
        srv.COMPANION_PLAYERS = {
            "stale": {
                "companions": [dict(rec)],
                "active": 0,
                "updated_at": now - srv.COMPANION_OFFLINE_REAP_SECONDS - 1,
            },
            "fresh": {"companions": [dict(rec)], "active": 0, "updated_at": now - 60},
            "empty": {"companions": [], "active": 0, "updated_at": now},
            "legacy": {"companions": [dict(rec)], "active": 0},
        }
        asyncio.run(srv.tick_companions(now))
        assert "stale" not in srv.COMPANION_PLAYERS, srv.COMPANION_PLAYERS
        assert "empty" not in srv.COMPANION_PLAYERS, srv.COMPANION_PLAYERS
        assert "fresh" in srv.COMPANION_PLAYERS, srv.COMPANION_PLAYERS
        # A pre-updated_at store gets a grace period, not instant deletion.
        assert srv.COMPANION_PLAYERS["legacy"]["updated_at"] == now

        # Reaping frees the bounded table for a new owner.
        srv.COMPANION_PLAYERS = {
            f"stale{i}": {
                "companions": [dict(rec)],
                "active": 0,
                "updated_at": now - srv.COMPANION_OFFLINE_REAP_SECONDS - 1,
            }
            for i in range(3)
        }
        srv.COMPANION_MAX_PLAYERS = 3
        assert srv._companion_store("newcomer", create=True) is None
        asyncio.run(srv.tick_companions(now))
        assert srv._companion_store("newcomer", create=True) is not None
    finally:
        srv.COMPANION_PLAYERS = saved_players
        srv.COMPANION_SUMMONED.clear()
        srv.COMPANION_SUMMONED.update(saved_summoned)
        srv.COMPANION_MAX_PLAYERS = saved_max
    print("COMPANION_OFFLINE_REAP_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_oversized_player_metadata(tmp)
            test_non_list_companions(tmp)
            test_case_variant_keys(tmp)
            test_far_future_downed(tmp)
            test_backup_rotation_and_recovery(tmp)
            test_backup_survives_save_after_recovery(tmp)
            test_unknown_version_backup_and_failed_write(tmp)
            test_offline_store_reaped()
    finally:
        _restore()
    print("ALL_COMPANION_LOADER_DEFECTS_OK")


if __name__ == "__main__":
    main()

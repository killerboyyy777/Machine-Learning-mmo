"""Companion loader must survive bad player metadata and bound downed windows (#1190, #1191, #1196).

Run from the repo root:  python tests/test_companion_loader_defects.py
"""

import asyncio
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
}


def _restore():
    srv.COMPANION_PLAYERS = SAVED["players"]
    srv.COMPANION_FILE_BLOCKED = SAVED["blocked"]
    srv._companions_dirty = SAVED["dirty"]
    srv.DRONELANG_TICK = SAVED["tick"]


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
    assert set(srv.load_companions(path)) == {"alice"}
    print("COMPANION_NON_LIST_OK")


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


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_oversized_player_metadata(tmp)
            test_non_list_companions(tmp)
            test_far_future_downed(tmp)
    finally:
        _restore()
    print("ALL_COMPANION_LOADER_DEFECTS_OK")


if __name__ == "__main__":
    main()

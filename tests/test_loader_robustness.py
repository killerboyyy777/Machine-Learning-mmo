"""Malformed persisted state must not abort loaders or login (#1128, #1129, #1130).

Run from the repo root:  python tests/test_loader_robustness.py
"""

import asyncio
import copy
import json
import os
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
import server as srv  # noqa: E402

HUGE = 10**400
INF = "1e9999"


def _write(path, payload):
    text = json.dumps(payload).replace('"1e9999"', "1e9999")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _corrupt(path):
    with open(path, "wb") as f:
        f.write(b"\xff")


def _freight_row(fid, posted_at=1.0):
    return {
        "id": fid,
        "poster": "poster",
        "origin": "market",
        "destination": "smithy",
        "items": ["iron_ore"],
        "state": "open",
        "fee": 0,
        "deposit": 0,
        "bonus": 0,
        "bonus_until": 0,
        "posted_at": posted_at,
        "expires_at": 0,
        "refund": 0,
        "delivered_at": 0,
        "lost_at": 0,
    }


def _guild(gid, name, created_ts=1.0):
    return {"name": name, "founder": "founder", "created_ts": created_ts}


def _intel_row(seq, ts=None, first_ts=None):
    now = time.time()
    return {
        "seq": seq,
        "ts": now if ts is None else ts,
        "guild": 1,
        "observer": "aria",
        "room": "deep_forest",
        "kind": "hostile",
        "subject": "treant",
        "value": "alive",
        "confidence": 100,
        "source": "sensor",
        "repeats": 1,
        "first_ts": now if first_ts is None else first_ts,
    }


def _commission(cid, created_ts=1.0):
    return {
        "id": cid,
        "poster": "poster",
        "target": "rat",
        "required_kills": 1,
        "reward_gold": 10,
        "reward_xp": 5,
        "escrow": 10,
        "status": "open",
        "created_ts": created_ts,
    }


SAVED = {
    "scores": copy.deepcopy(srv.SCORES),
    "scores_file": srv.SCORES_FILE,
    "scores_blocked": srv.SCORES_FILE_BLOCKED,
    "rotation": srv._last_scores_backup_rotation,
    "freight_blocked": srv.FREIGHT_FILE_BLOCKED,
    "freight_counter": srv._freight_counter,
    "freight_stats": dict(srv.FREIGHT_STATS),
    "guild_blocked": srv.GUILDS_FILE_BLOCKED,
    "guild_transfers": dict(srv.GUILD_TRANSFERS),
    "guild_incoming": dict(srv.GUILD_TRANSFER_INCOMING),
    "guild_transfer_ids": srv._guild_transfer_ids,
    "guild_completed": srv.GUILD_TRANSFERS_COMPLETED,
    "guild_expired": srv.GUILD_TRANSFERS_EXPIRED,
    "guild_gold": srv.GUILD_GOLD_TRANSFERRED,
    "intel_blocked": srv.INTEL_FILE_BLOCKED,
    "arena_blocked": srv.ARENA_FILE_BLOCKED,
    "companion_blocked": srv.COMPANION_FILE_BLOCKED,
    "id_counter": srv._id_counter,
    "commission_counter": srv._commission_counter,
}


def _restore():
    srv.SCORES.clear()
    srv.SCORES.update(SAVED["scores"])
    for name, value in SAVED.items():
        if name != "scores":
            setattr(srv, name, value)


def test_oversized_numbers(tmp):
    path = os.path.join(tmp, "oversized.json")

    _write(
        path,
        {
            "version": srv.FREIGHT_VERSION,
            "contracts": [
                _freight_row(1),
                _freight_row(2, HUGE),
                _freight_row(3, INF),
            ],
            "stats": {},
        },
    )
    freight = srv.load_freight(path)
    assert set(freight) == {1}, freight
    print("FREIGHT_OVERSIZE_OK")

    _write(
        path,
        {
            "version": srv.MARKET_VERSION,
            "orders": [
                {
                    "id": 1,
                    "seller": "good",
                    "item": "iron_ore",
                    "price": 10,
                    "ts": 1.0,
                },
                {
                    "id": 2,
                    "seller": "bad",
                    "item": "iron_ore",
                    "price": 10,
                    "ts": HUGE,
                },
                {
                    "id": 3,
                    "seller": "bad",
                    "item": "iron_ore",
                    "price": 10,
                    "ts": INF,
                },
            ],
            "bids": [],
        },
    )
    orders, bids = srv.load_market(path)
    assert [row["id"] for row in orders] == [1], orders
    assert bids == [], bids
    print("MARKET_OVERSIZE_OK")

    _write(
        path,
        {
            "version": srv.GUILD_VERSION,
            "guilds": {
                "1": _guild(1, "Good"),
                "2": _guild(2, "Huge", HUGE),
                "3": _guild(3, "Infinite", INF),
            },
            "tombstones": [],
            "transfers": {
                "1": {
                    "id": 1,
                    "from": 1,
                    "to": 2,
                    "amount": 5,
                    "from_key": "a",
                    "to_key": "b",
                    "by": "a",
                    "ts": HUGE,
                }
            },
            "transfer_incoming": {},
        },
    )
    guilds, _ = srv.load_guilds(path)
    assert set(guilds) == {1, 2, 3}, guilds
    assert guilds[1]["created_ts"] == 1.0
    assert guilds[2]["created_ts"] == 0.0, guilds[2]
    assert guilds[3]["created_ts"] == 0.0, guilds[3]
    print("GUILD_OVERSIZE_OK")

    _write(
        path,
        {
            "version": srv.INTEL_VERSION,
            "seq": 3,
            "observations": [
                _intel_row(1),
                _intel_row(2, HUGE),
                _intel_row(3, first_ts=INF),
            ],
        },
    )
    rows, seq = srv.load_intel(path)
    assert [row["seq"] for row in rows] == [1, 3], rows
    assert seq >= 3, seq
    print("INTEL_OVERSIZE_OK")

    _write(
        path,
        {
            "version": srv.ARENA_VERSION,
            "ratings": {
                "good": {"name": "Good", "rating": 1200.0, "wins": 1},
                "huge": {"name": "Huge", "rating": HUGE},
                "infinite": {"name": "Infinite", "rating": INF},
            },
            "history": [],
            "clamps": 0,
        },
    )
    ratings, _, _ = srv.load_arena(path)
    assert ratings["good"]["rating"] == 1200.0, ratings["good"]
    assert ratings["huge"]["rating"] < 1200.0, ratings["huge"]
    print("ARENA_OVERSIZE_OK")

    _write(
        path,
        {
            "version": srv.COMMISSIONS_VERSION,
            "commissions": [
                _commission(1),
                _commission(2, HUGE),
                _commission(3, INF),
            ],
        },
    )
    commissions = srv.load_commissions(path)
    assert set(commissions) == {1}, commissions
    print("COMMISSION_OVERSIZE_OK")


def test_invalid_utf8_recovery(tmp):
    path = os.path.join(tmp, "corrupt.json")
    scores_path = os.path.join(tmp, "scores.json")
    srv.SCORES_FILE = scores_path

    _corrupt(scores_path)
    _write(
        scores_path + ".1",
        {"version": srv.SCORES_VERSION, "scores": {"alice": {"level": 2}}},
    )
    assert srv.load_scores() == {"alice": {"level": 2}}
    os.remove(scores_path + ".1")
    _corrupt(scores_path)
    assert srv.load_scores() == {}, "empty fallback expected without a backup"
    print("SCORES_UTF8_OK")

    _corrupt(path)
    _write(
        path + ".1",
        {
            "version": srv.FREIGHT_VERSION,
            "contracts": [_freight_row(1)],
            "stats": {},
        },
    )
    assert set(srv.load_freight(path)) == {1}
    print("FREIGHT_UTF8_OK")

    _corrupt(path)
    _write(
        path + ".1",
        {
            "version": srv.GUILD_VERSION,
            "guilds": {"1": _guild(1, "Recovered")},
            "tombstones": [],
        },
    )
    guilds, _ = srv.load_guilds(path)
    assert set(guilds) == {1}, guilds
    print("GUILD_UTF8_OK")

    _corrupt(path)
    _write(
        path + ".1",
        {
            "version": srv.INTEL_VERSION,
            "seq": 1,
            "observations": [_intel_row(1)],
        },
    )
    rows, _ = srv.load_intel(path)
    assert [row["seq"] for row in rows] == [1], rows
    print("INTEL_UTF8_OK")

    _corrupt(path)
    _write(
        path + ".1",
        {
            "version": srv.ARENA_VERSION,
            "ratings": {"aria": {"name": "Aria", "rating": 1000.0}},
            "history": [],
        },
    )
    ratings, _, _ = srv.load_arena(path)
    assert ratings["aria"]["name"] == "Aria", ratings
    print("ARENA_UTF8_OK")

    _corrupt(path)
    assert srv.load_companions(path) == {}
    print("COMPANION_UTF8_OK")


def test_score_rows_survive_login(tmp):
    path = os.path.join(tmp, "scores.json")
    srv.SCORES_FILE = path
    now = time.time()
    _write(
        path,
        {
            "version": srv.SCORES_VERSION,
            "scores": {
                "alice": {
                    "display_name": "Alice",
                    "level": 3,
                    "xp": 10.0,
                    "score": 5.0,
                    "history": [["move", "north"]],
                    "rooms_visited": ["market"],
                    "gold_bank": 4,
                    "kills_by_npc": {"rat": [now]},
                    "last_seen": now,
                },
                "bob": {
                    "level": "oops",
                    "xp": "oops",
                    "score": HUGE,
                    "history": "oops",
                    "rooms_visited": "oops",
                    "gold_bank": "oops",
                    "kills": "oops",
                    "last_seen": "oops",
                    "kills_by_npc": {"rat": "oops"},
                    "craft_profitability": {"iron_plate": "oops"},
                    "collab_fills": {"alice": "oops"},
                    "craft_jobs": [
                        {
                            "ticks_total": "oops",
                            "started_at": "oops",
                            "output_qty": "oops",
                            "inputs": {"iron_ore": INF},
                        }
                    ],
                    "craft_pending": [{"qty": INF, "gathered": "oops"}],
                },
                "carol": {"level": 1, "history": [], "rooms_visited": []},
            },
        },
    )
    srv.SCORES = srv.load_scores()
    assert srv.SCORES["alice"]["level"] == 3
    assert srv.SCORES["alice"]["history"] == [["move", "north"]]
    assert srv.SCORES["carol"]["level"] == 1

    bad = srv.SCORES["bob"]
    assert bad.get("level", 1) == 1
    assert not isinstance(bad.get("history"), str)
    assert not isinstance(bad.get("rooms_visited"), str)
    assert bad["kills_by_npc"] == {}
    assert bad["craft_profitability"] == {}
    assert bad["collab_fills"] == {}
    assert bad["craft_jobs"][0]["ticks_total"] == 1
    assert bad["craft_jobs"][0]["inputs"] == {}
    assert bad["craft_pending"][0].get("gathered", 0) == 0

    entry = srv.get_score_entry("Bob")
    assert entry["level"] == 1 and entry["xp"] == 0.0
    assert isinstance(entry["history"], list)
    assert isinstance(entry["rooms_visited"], list)
    srv.record_action("Bob", ("move", "north"))
    assert isinstance(srv.compute_variety(entry), float)
    assert srv.verified_npc_kills("Bob", "rat", 0) == 0
    assert srv.consume_npc_kills("Bob", "rat", 0, 1) == []
    asyncio.run(srv.tick_craft_jobs(now))
    print("SCORE_ROWS_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_oversized_numbers(tmp)
            test_invalid_utf8_recovery(tmp)
            test_score_rows_survive_login(tmp)
    finally:
        _restore()
    print("ALL_LOADER_ROBUSTNESS_OK")


if __name__ == "__main__":
    main()

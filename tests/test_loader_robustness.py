"""Malformed persisted state must not abort loaders or login (#1128, #1129, #1130).

Run from the repo root:  python tests/test_loader_robustness.py
"""

import asyncio
import copy
import json
import os
import subprocess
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


def _vault_guild(gid, leader, gold, items):
    row = srv.new_guild_record(gid, f"Guild {gid}", leader, 1.0)
    row["vault_gold"] = gold
    row["vault_items"] = items
    return row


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

    # The market recovery above left its own .1 beside this shared path, and
    # every store uses version 1: intel must not read another store's backup.
    try:
        os.remove(path + ".1")
    except OSError:
        pass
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


def test_parser_level_errors(tmp):
    """Non-JSONDecodeError parse failures still fall back to the backup (#1690)."""
    scores_path = os.path.join(tmp, "scores.json")
    srv.SCORES_FILE = scores_path
    _write(
        scores_path + ".1",
        {"version": srv.SCORES_VERSION, "scores": {"alice": {"level": 2}}},
    )
    # CPython raises a plain ValueError for an integer literal past the
    # 4300-digit conversion limit.
    with open(scores_path, "w", encoding="utf-8") as f:
        f.write(
            '{"version": 1, "scores": {"alice": {"gold_bank": ' + "9" * 5000 + "}}}"
        )
    assert srv.load_scores()["alice"]["level"] == 2
    print("SCORES_HUGE_INT_OK")

    # Deep nesting raises RecursionError from json.load. The depth the C
    # scanner tolerates depends on the platform stack, so raise it directly.
    real_load = srv.durable_state.json.load

    def deep_load(handle, **kwargs):
        if handle.name == scores_path:
            raise RecursionError("deeply nested")
        return real_load(handle, **kwargs)

    srv.durable_state.json.load = deep_load
    try:
        assert srv.load_scores()["alice"]["level"] == 2
    finally:
        srv.durable_state.json.load = real_load
    print("SCORES_DEEP_NEST_OK")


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
                    "craft_pending": [
                        {"result": "iron_plate", "qty": INF, "gathered": "oops"}
                    ],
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


STARTUP_PROBE = r"""
import json
import server as srv


def bank(name):
    entry = srv.get_score_entry(name)
    return {
        "gold": entry.get("gold_bank", 0),
        "items": sorted(entry.get("item_bank", [])),
        "gathered": entry.get("gathered_units", {}),
    }


print("PROBE " + json.dumps({
    "poster": bank("FreightPoster"),
    "hauler": bank("FreightHauler"),
    "founder": bank("GuildFounder"),
    "freight_ids": sorted(srv.FREIGHT),
    "guild_ids": sorted(srv.GUILDS),
}))
"""


def test_startup_recovery_order():
    """Import-time recovery banks property after every helper it calls exists (#1380)."""
    with tempfile.TemporaryDirectory() as data:
        _write(
            os.path.join(data, "scores.json"),
            {
                "version": srv.SCORES_VERSION,
                "scores": {"freightposter": {"gold_bank": 5, "item_bank": ["torch"]}},
            },
        )
        _write(
            os.path.join(data, "freight.json"),
            {
                "version": srv.FREIGHT_VERSION,
                "contracts": [
                    # Rejected for a nonzero refund on an open row. Recovery
                    # still owes the fee and banks the gathered unit.
                    {
                        "id": 1,
                        "poster": "FreightPoster",
                        "poster_kind": "player",
                        "hauler": None,
                        "origin": "market",
                        "destination": "smithy",
                        "items": ["arrow"],
                        "fee": 10,
                        "deposit": 2,
                        "bonus": 0,
                        "bonus_until": 0,
                        "posted_at": 1000,
                        "expires_at": 2000,
                        "state": "open",
                        "refund": 5,
                        "delivered_at": 0,
                        "lost_at": 0,
                        "gathered_items": ["arrow"],
                    },
                    # Carried row: the poster is owed fee, the hauler deposit.
                    {
                        "id": 2,
                        "poster": "FreightPoster",
                        "poster_kind": "player",
                        "hauler": "FreightHauler",
                        "origin": "market",
                        "destination": "smithy",
                        "items": ["shield"],
                        "fee": 20,
                        "deposit": 5,
                        "bonus": 0,
                        "bonus_until": 0,
                        "posted_at": 1000,
                        "expires_at": 2000,
                        "state": "carried",
                        "refund": 5,
                        "delivered_at": 0,
                        "lost_at": 0,
                        "gathered_items": [],
                    },
                ],
                "stats": {},
            },
        )
        _write(
            os.path.join(data, "guilds.json"),
            {
                "version": srv.GUILD_VERSION,
                "guilds": {
                    "7": _vault_guild(7, "GuildKeeper", 25, ["arrow"]),
                    "007": _vault_guild(7, "GuildFounder", 40, ["shield"]),
                },
                "tombstones": [],
                "transfers": {},
                "transfer_incoming": {},
            },
        )
        env = dict(os.environ)
        env["TEXTMMO_DATA_DIR"] = data
        env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-c", STARTUP_PROBE],
            cwd=data,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        lines = [line for line in proc.stdout.splitlines() if line.startswith("PROBE ")]
        assert len(lines) == 1, proc.stdout
        info = json.loads(lines[0][len("PROBE ") :])
    assert info["freight_ids"] == [], info
    assert info["guild_ids"] == [7], info
    assert info["poster"] == {
        "gold": 35,
        "items": ["arrow", "shield", "torch"],
        "gathered": {"arrow": 1},
    }, info["poster"]
    assert info["hauler"] == {"gold": 5, "items": [], "gathered": {}}, info["hauler"]
    assert info["founder"] == {
        "gold": 40,
        "items": ["shield"],
        "gathered": {},
    }, info["founder"]
    print("STARTUP_RECOVERY_ORDER_OK")


MARKET_PROBE = r"""
import json
import server as srv

entry = srv.get_score_entry("MarketSeller")
print("PROBE " + json.dumps({
    "items": entry.get("item_bank", []),
    "gathered": entry.get("gathered_units", {}),
    "order_ids": [row["id"] for row in srv.market_orders],
}))
"""


SEED_PROBE = r"""
import json
import server as srv

print("PROBE " + json.dumps({
    "world_seed": srv.WORLD_SEED,
    "claim_rng": srv.CLAIM_RNG.random() >= 0.0,
}))
"""


def test_gm_seed_env_guard():
    """A bad TEXTMMO_GM_SEED falls back to 0 instead of ending the import (#1413)."""
    for raw, expected in (("abc", 0.0), ("1e9999", 0.0), ("700", 700.0)):
        with tempfile.TemporaryDirectory() as data:
            env = dict(os.environ)
            env["TEXTMMO_DATA_DIR"] = data
            env["TEXTMMO_GM_SEED"] = raw
            env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
            proc = subprocess.run(
                [sys.executable, "-c", SEED_PROBE],
                cwd=data,
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, (raw, proc.stdout + proc.stderr)
            lines = [
                line for line in proc.stdout.splitlines() if line.startswith("PROBE ")
            ]
            assert len(lines) == 1, (raw, proc.stdout)
            info = json.loads(lines[0][len("PROBE ") :])
            assert info["world_seed"] == expected, (raw, info)
            assert info["claim_rng"] is True, (raw, info)
    print("GM_SEED_ENV_GUARD_OK")


def test_market_startup_recovery_order():
    """A rejected gathered order banks its harvest credit during import (#1432)."""
    with tempfile.TemporaryDirectory() as data:
        row = {
            "id": 1,
            "seller": "MarketSeller",
            "item": "arrow",
            "price": 10,
            "ts": 1.0,
            "gathered": True,
        }
        # The first row keeps id 1. The colliding row differs, so it is rejected
        # and refunded, and its gathered marker must still reach _credit_gathered.
        dupe = dict(row)
        dupe["price"] = 11
        _write(
            os.path.join(data, "market.json"),
            {"version": srv.MARKET_VERSION, "orders": [row, dupe], "bids": []},
        )
        env = dict(os.environ)
        env["TEXTMMO_DATA_DIR"] = data
        env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-c", MARKET_PROBE],
            cwd=data,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        lines = [line for line in proc.stdout.splitlines() if line.startswith("PROBE ")]
        assert len(lines) == 1, proc.stdout
        info = json.loads(lines[0][len("PROBE ") :])
    assert info == {
        "items": ["arrow"],
        "gathered": {"arrow": 1},
        "order_ids": [1],
    }, info
    print("MARKET_STARTUP_RECOVERY_ORDER_OK")


def test_torn_collections_try_backup(tmp):
    """A versioned envelope with a null collection is torn, not empty (#1587)."""
    path = os.path.join(tmp, "torn.json")
    cases = (
        ("companions", srv._decode_companions, "players"),
        ("freight", srv._decode_freight, "contracts"),
        ("guilds", srv._decode_guilds, "guilds"),
        ("claims", srv._decode_claims, "claims"),
        ("trust", srv._decode_trust, "receivers"),
        ("market orders", srv._decode_market, "orders"),
        ("market bids", srv._decode_market, "bids"),
        ("commissions", srv._decode_commissions, "commissions"),
        ("arena", srv._decode_arena, "ratings"),
    )
    for name, decode, key in cases:
        torn = {"version": 1, key: None}
        assert decode(torn, path, path) is srv.durable_state.RETRY, name
        # A missing key is a legacy file and still decodes.
        assert decode({"version": 1}, path, path) is not srv.durable_state.RETRY, name
    # Secondary collections of a versioned envelope are torn too (#1967):
    # a wrong type must try the backup instead of loading empty.
    for name, decode, key in (
        ("guild tombstones", srv._decode_guilds, "tombstones"),
        ("guild transfers", srv._decode_guilds, "transfers"),
        ("guild transfer stats", srv._decode_guilds, "transfer_stats"),
        ("guild transfer incoming", srv._decode_guilds, "transfer_incoming"),
        ("trust reported", srv._decode_trust, "reported"),
    ):
        torn = {"version": 1, "guilds": {}, "receivers": {}, key: "torn"}
        assert decode(torn, path, path) is srv.durable_state.RETRY, name
    # End to end for one store: the readable backup is what loads, not empty.
    guilds_path = os.path.join(tmp, "guilds.json")
    _write(guilds_path, {"version": srv.GUILD_VERSION, "guilds": None})
    _write(
        guilds_path + ".1",
        {"version": srv.GUILD_VERSION, "guilds": {"1": _guild(1, "Kept")}},
    )
    guilds, _ = srv.load_guilds(guilds_path)
    assert set(guilds) == {1}, guilds
    print("TORN_COLLECTIONS_RETRY_OK")


def test_freight_over_cap_journal(tmp):
    """Rows past the contract cap are journaled, not silently dropped (#1713)."""
    path = os.path.join(tmp, "freight-over-cap.json")
    rows = [_freight_row(i) for i in range(1, srv.FREIGHT_MAX_CONTRACTS + 2)]
    rows[0].update(
        {
            "poster": "OverCapPoster",
            "fee": 10,
            "deposit": max(1, 10 * srv.FREIGHT_DEPOSIT_PCT // 100),
            "refund": 5,
        }
    )
    _write(path, {"version": srv.FREIGHT_VERSION, "contracts": rows, "stats": {}})
    saved = (dict(srv.FREIGHT), dict(srv.SCORES), dict(srv._RECOVERY_APPLIED))
    srv.FREIGHT.clear()
    srv.SCORES.clear()
    srv._RECOVERY_APPLIED.clear()
    try:
        loaded = srv.load_freight(path)
        assert len(loaded) == srv.FREIGHT_MAX_CONTRACTS, len(loaded)
        entry = srv.get_score_entry("OverCapPoster")
        assert entry.get("gold_bank") == 10, entry
        assert "iron_ore" in entry.get("item_bank", []), entry

        # A dropped row whose id is still live is a stale copy: it must not be
        # refunded on top of the kept row (#1713).
        srv.FREIGHT.clear()
        srv.SCORES.clear()
        dup_path = os.path.join(tmp, "freight-over-cap-dup.json")
        rows = [_freight_row(i) for i in range(1, srv.FREIGHT_MAX_CONTRACTS + 2)]
        stale = dict(rows[1])
        stale.update(
            {
                "poster": "DupPoster",
                "fee": 10,
                "deposit": max(1, 10 * srv.FREIGHT_DEPOSIT_PCT // 100),
                "refund": 5,
            }
        )
        rows[0] = stale
        _write(
            dup_path, {"version": srv.FREIGHT_VERSION, "contracts": rows, "stats": {}}
        )
        assert len(srv.load_freight(dup_path)) == srv.FREIGHT_MAX_CONTRACTS
        stale_entry = srv.SCORES.get("dupposter", {})
        assert stale_entry.get("gold_bank", 0) == 0, stale_entry
        assert not stale_entry.get("item_bank"), stale_entry
    finally:
        srv.FREIGHT.clear()
        srv.FREIGHT.update(saved[0])
        srv.SCORES.clear()
        srv.SCORES.update(saved[1])
        srv._RECOVERY_APPLIED.clear()
        srv._RECOVERY_APPLIED.update(saved[2])
    print("FREIGHT_OVER_CAP_JOURNAL_OK")


def test_breeding_journal_bad_names(tmp):
    path = os.path.join(tmp, "breeding_journal.json")
    _write(
        path,
        {
            "version": srv.BREED_JOURNAL_VERSION,
            "entries": [
                {
                    "id": "tx1",
                    "state": "pending",
                    "sender": 5,
                    "target": "bob",
                    "sender_cost": 1,
                    "target_cost": 1,
                }
            ],
        },
    )
    saved = srv.BREED_JOURNAL_FILE
    srv.BREED_JOURNAL_FILE = path
    try:
        assert srv._load_breeding_journal() == []
        # Startup replayed the row through get_score_entry and died on the int.
        assert srv.reconcile_breeding_journal() == 0
    finally:
        srv.BREED_JOURNAL_FILE = saved
    print("BREED_JOURNAL_BAD_NAMES_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_oversized_numbers(tmp)
            test_invalid_utf8_recovery(tmp)
            test_parser_level_errors(tmp)
            test_score_rows_survive_login(tmp)
            test_torn_collections_try_backup(tmp)
            test_freight_over_cap_journal(tmp)
            test_breeding_journal_bad_names(tmp)
            test_startup_recovery_order()
            test_market_startup_recovery_order()
            test_gm_seed_env_guard()
    finally:
        _restore()
    print("ALL_LOADER_ROBUSTNESS_OK")


if __name__ == "__main__":
    main()

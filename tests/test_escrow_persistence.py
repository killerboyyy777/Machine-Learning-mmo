"""Escrow persistence for market, commissions and guild transfers (#974).

Run from the repo root:  python tests/test_escrow_persistence.py
No live server or sockets are needed.
"""

import asyncio
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

import server as srv  # noqa: E402


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _write(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


def _item():
    return next(iter(srv.ITEM_DEFS))


def _freight_row(cid, poster, item, **over):
    now = time.time()
    row = {
        "id": cid,
        "poster": poster,
        "poster_kind": "player",
        "hauler": None,
        "origin": "market",
        "destination": "smithy",
        "items": [item],
        "fee": 20,
        "deposit": 5,
        "bonus": 0,
        "bonus_until": 0.0,
        "posted_at": now,
        "expires_at": now + srv.FREIGHT_TTL_SECONDS,
        "state": "open",
        "refund": 0,
        "delivered_at": 0.0,
        "lost_at": 0.0,
        "gathered_items": [],
    }
    row.update(over)
    return row


def _crash_before_flush(scores_snapshot):
    """Lose the in-memory payout and its journal bookkeeping, as a crash would."""
    srv.SCORES.clear()
    srv.SCORES.update(scores_snapshot)
    srv._RECOVERY_APPLIED.clear()


def market_round_trip():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        saved = (
            srv.MARKET_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._id_counter,
            srv._market_dirty,
        )
        try:
            srv.MARKET_FILE = path
            srv.market_orders = []
            srv.market_bids = []
            srv._id_counter = itertools.count(900)
            srv._market_dirty = False
            item = _item()
            ask = {
                "id": 901,
                "seller": "Seller",
                "item": item,
                "price": 7,
                "ts": 1000.0,
            }
            bid = {
                "id": 902,
                "buyer": "Buyer",
                "item": item,
                "price": 5,
                "ts": 1001.0,
            }
            srv.market_orders.append(ask)
            srv.market_bids.append(bid)
            srv.mark_market_dirty()
            assert srv._market_dirty is True
            assert srv.save_market(path) is True
            blob = _read(path)
            assert blob["version"] == srv.MARKET_VERSION
            assert blob["orders"] == [ask] and blob["bids"] == [bid]

            srv.market_orders, srv.market_bids = [], []
            srv._id_counter = itertools.count(1)
            orders, bids = srv.load_market(path)
            assert orders == [ask], orders
            assert bids == [bid], bids
            assert next(srv._id_counter) > 902
            print("MARKET_ROUND_TRIP_OK")
        finally:
            (
                srv.MARKET_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._id_counter,
                srv._market_dirty,
            ) = saved


def market_invalid_row_refunds():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        saved_scores = dict(srv.SCORES)
        saved_dirty = srv._scores_dirty
        saved_market_dirty = srv._market_dirty
        try:
            item = _item()
            good = {
                "id": 1,
                "seller": "Good",
                "item": item,
                "price": 4,
                "ts": 1000.0,
            }
            bad_ask = {
                "id": 2,
                "seller": "RefundSeller",
                "item": item,
                "price": 0,
                "ts": 1001.0,
            }
            bad_bid = {
                "id": 3,
                "buyer": "RefundBuyer",
                "item": item,
                "price": 9,
                "ts": "not a timestamp",
            }
            # #1969: the loader is bounded like the command path, so a huge
            # price is refunded instead of loading as real escrow.
            huge_bid = {
                "id": 4,
                "buyer": "HugeBuyer",
                "item": item,
                "price": srv.MARKET_PRICE_MAX + 1,
                "ts": 1002.0,
            }
            _write(
                path,
                {
                    "version": srv.MARKET_VERSION,
                    "orders": [bad_ask, good],
                    "bids": [bad_bid, huge_bid],
                },
            )
            orders, bids = srv.load_market(path)
            assert orders == [good], orders
            assert bids == [], bids
            assert item in srv.get_score_entry("RefundSeller")["item_bank"]
            assert srv.get_score_entry("RefundBuyer")["gold_bank"] >= 9
            # #2010: a rejected over-bound row never held more escrow than
            # the command path accepts, so its refund is capped.
            assert srv.get_score_entry("HugeBuyer")["gold_bank"] == srv.MARKET_PRICE_MAX
            assert srv._scores_dirty is True
            assert srv._market_dirty is True
            cleaned = _read(path)
            assert cleaned["orders"] == [good] and cleaned["bids"] == []
            print("MARKET_INVALID_REFUND_OK")
        finally:
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._scores_dirty = saved_dirty
            srv._market_dirty = saved_market_dirty


def market_version_and_backup():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        row = {
            "id": 5,
            "seller": "Later",
            "item": _item(),
            "price": 3,
            "ts": 1000.0,
        }
        _write(path, {"version": 999, "orders": [row], "bids": []})
        assert srv.load_market(path) == ([], [])
        # A newer file is never overwritten, and the block lasts until a
        # restart after an operator moves it aside.
        assert srv.save_market(path) is False
        assert _read(path)["version"] == 999
        srv._MARKET_STORE._own_blocked = False
        assert srv.save_market(path) is True
        assert _read(path)["version"] == srv.MARKET_VERSION

        _write(
            path + ".1", {"version": srv.MARKET_VERSION, "orders": [row], "bids": []}
        )
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        orders, bids = srv.load_market(path)
        assert orders == [row] and bids == []
        print("MARKET_VERSION_BACKUP_OK")


def market_wrong_shape_primary_recovers_backup():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        row = {
            "id": 5,
            "seller": "Rotated",
            "item": _item(),
            "price": 3,
            "ts": 1000.0,
        }
        # A bad write left valid JSON of the wrong shape; the rotated copy
        # still holds the escrow, so it must be the one loaded (#1415).
        _write(path, [])
        _write(
            path + ".1", {"version": srv.MARKET_VERSION, "orders": [row], "bids": []}
        )
        orders, bids = srv.load_market(path)
        assert orders == [row] and bids == [], (orders, bids)
        print("MARKET_SHAPE_BACKUP_OK")


def market_cleanup_failure_blocks_save():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        saved = (
            srv.MARKET_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._market_dirty,
            srv._MARKET_PENDING_CLEANUP,
            srv._save_market_rows,
        )
        saved_scores = dict(srv.SCORES)
        try:
            srv.MARKET_FILE = path
            srv.market_orders = []
            srv.market_bids = []
            srv._market_dirty = False
            srv._MARKET_PENDING_CLEANUP = None
            srv.SCORES.pop("cleanupseller", None)
            bad = {
                "id": 71,
                "seller": "CleanupSeller",
                "item": _item(),
                "price": 4,
                "ts": "not a timestamp",
            }
            _write(path, {"version": srv.MARKET_VERSION, "orders": [bad], "bids": []})
            srv._save_market_rows = lambda *args, **kwargs: False
            assert srv.load_market(path) == ([], [])
            assert srv._MARKET_PENDING_CLEANUP is not None
            # The next save retries the cleanup and must not overwrite the
            # rows whose escrow is still unrefunded (#1412).
            assert srv.save_market(path) is False
            assert _read(path)["orders"] == [bad], _read(path)
            assert srv.get_score_entry("CleanupSeller").get("item_bank", []) == []
            srv._save_market_rows = saved[5]
            assert srv.save_market(path) is True
            entry = srv.get_score_entry("CleanupSeller")
            assert _item() in entry["item_bank"], entry
            assert srv._MARKET_PENDING_CLEANUP is None
            assert _read(path)["orders"] == []
            print("MARKET_CLEANUP_FAILURE_OK")
        finally:
            (
                srv.MARKET_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._market_dirty,
                srv._MARKET_PENDING_CLEANUP,
                srv._save_market_rows,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)


def commission_cleanup_failure_blocks_save():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "commissions.json")
        saved = (
            srv.COMMISSIONS_FILE,
            srv._commissions,
            srv._commission_counter,
            srv._commissions_dirty,
            srv._COMMISSIONS_PENDING_CLEANUP,
            srv._save_commission_rows,
        )
        saved_scores = dict(srv.SCORES)
        try:
            srv.COMMISSIONS_FILE = path
            srv._commissions = {}
            srv._commissions_dirty = False
            srv._COMMISSIONS_PENDING_CLEANUP = None
            srv.SCORES.pop("cleanupposter", None)
            bad = {
                "id": 72,
                "poster": "CleanupPoster",
                "target": "rat",
                "required_kills": 1,
                "reward_gold": 11,
                "reward_xp": 0,
                "escrow": 11,
                "status": "bogus",
                "created_ts": 1.0,
            }
            _write(path, {"version": srv.COMMISSIONS_VERSION, "commissions": [bad]})
            srv._save_commission_rows = lambda *args, **kwargs: False
            assert srv.load_commissions(path) == {}
            assert srv._COMMISSIONS_PENDING_CLEANUP is not None
            assert srv.save_commissions(path) is False
            assert _read(path)["commissions"] == [bad], _read(path)
            assert srv.get_score_entry("CleanupPoster").get("gold_bank", 0) == 0
            srv._save_commission_rows = saved[5]
            assert srv.save_commissions(path) is True
            entry = srv.get_score_entry("CleanupPoster")
            assert entry["gold_bank"] >= 11, entry
            assert srv._COMMISSIONS_PENDING_CLEANUP is None
            assert _read(path)["commissions"] == []
            print("COMMISSION_CLEANUP_FAILURE_OK")
        finally:
            (
                srv.COMMISSIONS_FILE,
                srv._commissions,
                srv._commission_counter,
                srv._commissions_dirty,
                srv._COMMISSIONS_PENDING_CLEANUP,
                srv._save_commission_rows,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)


def commission_round_trip():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "commissions.json")
        saved = (
            srv.COMMISSIONS_FILE,
            srv._commissions,
            srv._commission_counter,
            srv._commissions_dirty,
        )
        try:
            srv.COMMISSIONS_FILE = path
            srv._commissions = {}
            srv._commissions_dirty = False
            row = {
                "id": 12,
                "poster": "Poster",
                "target": "rat",
                "required_kills": 2,
                "reward_gold": 30,
                "reward_xp": 5,
                "escrow": 30,
                "status": "open",
                "created_ts": 10.0,
            }
            srv._commissions[12] = row
            srv.mark_commissions_dirty()
            assert srv._commissions_dirty is True
            assert srv.save_commissions(path) is True
            assert _read(path)["version"] == srv.COMMISSIONS_VERSION

            srv._commissions = {}
            loaded = srv.load_commissions(path)
            assert loaded == {12: row}, loaded
            assert next(srv._commission_counter) > 12
            print("COMMISSION_ROUND_TRIP_OK")
        finally:
            (
                srv.COMMISSIONS_FILE,
                srv._commissions,
                srv._commission_counter,
                srv._commissions_dirty,
            ) = saved


def commission_invalid_and_version():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "commissions.json")
        saved_scores = dict(srv.SCORES)
        saved_dirty = srv._scores_dirty
        saved_commissions_dirty = srv._commissions_dirty
        saved_commissions = srv._commissions
        saved_counter = srv._commission_counter
        try:
            srv._commissions = {}
            row = {
                "id": 12,
                "poster": "EscrowPoster",
                "target": "rat",
                "required_kills": 2,
                "reward_gold": 30,
                "reward_xp": 5,
                "escrow": 30,
                "status": "open",
                "created_ts": 10.0,
            }
            bad = dict(row, id=13, escrow=20, status="bogus")
            _write(
                path, {"version": srv.COMMISSIONS_VERSION, "commissions": [row, bad]}
            )
            loaded = srv.load_commissions(path)
            assert loaded == {12: row}, loaded
            assert srv.get_score_entry("EscrowPoster")["gold_bank"] >= 20
            assert srv._commissions_dirty is True
            assert _read(path)["commissions"] == [row]

            _write(path, {"version": 999, "commissions": [row]})
            assert srv.load_commissions(path) == {}
            assert srv.save_commissions(path) is False
            assert _read(path)["version"] == 999
            srv._COMMISSIONS_STORE._own_blocked = False
            assert srv.save_commissions(path) is True
            assert _read(path)["version"] == srv.COMMISSIONS_VERSION
            print("COMMISSION_INVALID_VERSION_OK")
        finally:
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._scores_dirty = saved_dirty
            srv._commissions_dirty = saved_commissions_dirty
            srv._commissions = saved_commissions
            srv._commission_counter = saved_counter


def guild_transfer_round_trip():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "guilds.json")
        saved = (
            srv.GUILDS_FILE,
            srv.GUILDS,
            srv.GUILD_TOMBSTONES,
            srv.GUILD_TRANSFERS,
            srv.GUILD_TRANSFER_INCOMING,
            srv._guild_transfer_ids,
            srv.GUILD_TRANSFERS_COMPLETED,
            srv.GUILD_TRANSFERS_EXPIRED,
            srv.GUILD_GOLD_TRANSFERRED,
            srv.GUILDS_FILE_BLOCKED,
        )
        try:
            srv.GUILDS_FILE = path
            srv.GUILDS_FILE_BLOCKED = False
            srv.GUILDS = {}
            srv.GUILD_TOMBSTONES = []
            srv.GUILD_TRANSFERS = {}
            srv.GUILD_TRANSFER_INCOMING = {}
            srv.GUILD_TRANSFERS_COMPLETED = 3
            srv.GUILD_TRANSFERS_EXPIRED = 1
            srv.GUILD_GOLD_TRANSFERRED = 100
            row = {
                "id": 7,
                "from": 1,
                "to": 2,
                "from_key": "alpha",
                "to_key": "beta",
                "amount": 50,
                "by": "Leader",
                "ts": 100.0,
            }
            srv.GUILD_TRANSFERS[7] = row
            srv.GUILD_TRANSFER_INCOMING[2] = [{"ts": 100.0, "from": 1}]
            assert srv.save_guilds(path) is True
            blob = _read(path)
            assert blob["transfers"]["7"] == row
            assert blob["transfer_incoming"]["2"] == [{"ts": 100.0, "from": 1}]
            assert blob["transfer_stats"]["completed"] == 3

            srv.GUILD_TRANSFERS = {}
            srv.GUILD_TRANSFER_INCOMING = {}
            srv.GUILD_TRANSFERS_COMPLETED = 0
            srv.GUILD_TRANSFERS_EXPIRED = 0
            srv.GUILD_GOLD_TRANSFERRED = 0
            srv.load_guilds(path)
            assert srv.GUILD_TRANSFERS == {7: row}, srv.GUILD_TRANSFERS
            assert srv.GUILD_TRANSFER_INCOMING == {2: [{"ts": 100.0, "from": 1}]}
            assert srv.GUILD_TRANSFERS_COMPLETED == 3
            assert srv.GUILD_TRANSFERS_EXPIRED == 1
            assert srv.GUILD_GOLD_TRANSFERRED == 100
            assert next(srv._guild_transfer_ids) > 7
            print("GUILD_TRANSFER_ROUND_TRIP_OK")
        finally:
            (
                srv.GUILDS_FILE,
                srv.GUILDS,
                srv.GUILD_TOMBSTONES,
                srv.GUILD_TRANSFERS,
                srv.GUILD_TRANSFER_INCOMING,
                srv._guild_transfer_ids,
                srv.GUILD_TRANSFERS_COMPLETED,
                srv.GUILD_TRANSFERS_EXPIRED,
                srv.GUILD_GOLD_TRANSFERRED,
                srv.GUILDS_FILE_BLOCKED,
            ) = saved


def no_double_refund_after_crash():
    """A score flush before a crash must not pay invalid-row escrow twice."""
    with tempfile.TemporaryDirectory() as d:
        market_path = os.path.join(d, "market.json")
        commission_path = os.path.join(d, "commissions.json")
        saved_scores = dict(srv.SCORES)
        saved_dirty = srv._scores_dirty
        saved_market_dirty = srv._market_dirty
        saved_commission_dirty = srv._commissions_dirty
        item = _item()
        bad_ask = {
            "id": 2,
            "seller": "CrashSeller",
            "item": item,
            "price": 0,
            "ts": 1.0,
        }
        bad_bid = {
            "id": 3,
            "buyer": "CrashBuyer",
            "item": item,
            "price": 9,
            "ts": "bad timestamp",
        }
        bad_commission = {
            "id": 4,
            "poster": "CrashPoster",
            "target": "rat",
            "required_kills": 1,
            "reward_gold": 11,
            "reward_xp": 0,
            "escrow": 11,
            "status": "bogus",
            "created_ts": 1.0,
        }
        _write(
            market_path,
            {"version": srv.MARKET_VERSION, "orders": [bad_ask], "bids": [bad_bid]},
        )
        _write(
            commission_path,
            {"version": srv.COMMISSIONS_VERSION, "commissions": [bad_commission]},
        )
        try:
            # First start: the source rows are cleaned on disk before the
            # refunds reach SCORES.
            assert srv.load_market(market_path) == ([], [])
            assert srv.load_commissions(commission_path) == {}
            assert srv._scores_dirty is True
            seller = srv.get_score_entry("CrashSeller")["item_bank"]
            buyer = srv.get_score_entry("CrashBuyer")["gold_bank"]
            poster = srv.get_score_entry("CrashPoster")["gold_bank"]
            assert seller.count(item) == 1, seller
            assert buyer == 9, buyer
            assert poster == 11, poster
            assert _read(market_path)["orders"] == []
            assert _read(market_path)["bids"] == []
            assert _read(commission_path)["commissions"] == []

            # Crash after the 5s score flush, before any other save.
            srv._scores_dirty = False

            # Next start: no source rows remain, so no second refund.
            assert srv.load_market(market_path) == ([], [])
            assert srv.load_commissions(commission_path) == {}
            assert srv._scores_dirty is False
            assert srv.get_score_entry("CrashSeller")["item_bank"].count(item) == 1
            assert srv.get_score_entry("CrashBuyer")["gold_bank"] == 9
            assert srv.get_score_entry("CrashPoster")["gold_bank"] == 11
            print("NO_DOUBLE_REFUND_AFTER_CRASH_OK")
        finally:
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._scores_dirty = saved_dirty
            srv._market_dirty = saved_market_dirty
            srv._commissions_dirty = saved_commission_dirty


def freight_recovery_survives_crash():
    """A crash after cleanup but before the score flush must not lose payout."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "freight.json")
        scores_path = os.path.join(d, "scores.json")
        saved_scores = dict(srv.SCORES)
        saved_scores_file = srv.SCORES_FILE
        saved_applied = dict(srv._RECOVERY_APPLIED)
        saved_dirty = srv._scores_dirty
        saved_freight_dirty = srv._freight_dirty
        saved_duplicates = srv.FREIGHT_DUPLICATE_IDS
        saved_freight = srv.FREIGHT
        saved_counter = srv._freight_counter
        item = _item()
        try:
            srv.SCORES_FILE = scores_path
            srv.SCORES.clear()
            srv._RECOVERY_APPLIED.clear()
            srv._scores_dirty = False
            assert srv.save_scores() is True
            first = _freight_row(11, "FirstPoster", item)
            second = _freight_row(11, "SecondPoster", item, fee=40, deposit=10, bonus=2)
            _write(
                path,
                {
                    "version": srv.FREIGHT_VERSION,
                    "contracts": [first, second],
                    "stats": {},
                },
            )
            with open(path, "rb") as fh:
                original = fh.read()
            srv.FREIGHT_DUPLICATE_IDS = 0
            assert set(srv.load_freight(path)) == {11}
            sidecars = srv._recovery_sidecars(path)
            assert len(sidecars) == 1, sidecars
            sidecar = sidecars[0]
            with open(sidecar, encoding="utf-8") as fh:
                journal = json.load(fh)

            # Crash before the 5s score flush: the source is clean, the sidecar
            # and the on-disk scores (without the payout) are all that remain.
            _crash_before_flush({})
            # Crash before the clean write too: the source still holds the bad
            # row, so the replay finishes the cleanup and pays exactly once.
            with open(path, "wb") as fh:
                fh.write(original)
            assert srv._replay_recovery_path(path) == 1
            entry = srv.get_score_entry("SecondPoster")
            assert entry["gold_bank"] == 42, entry
            assert entry["item_bank"].count(item) == 1, entry
            with open(path, encoding="utf-8") as fh:
                cleaned = json.load(fh)
            assert [row["id"] for row in cleaned["contracts"]] == [11], cleaned

            # The sidecar is not a snapshot to restore: a row saved after the
            # recovery must survive the replay.
            srv.FREIGHT = dict(srv.load_freight(path))
            srv.FREIGHT[99] = _freight_row(99, "LaterPoster", item)
            assert srv.save_freight(path) is True
            assert srv._replay_recovery_path(path) == 1
            with open(path, encoding="utf-8") as fh:
                saved = json.load(fh)
            assert 99 in [row["id"] for row in saved["contracts"]], saved
            assert srv.get_score_entry("SecondPoster")["gold_bank"] == 42

            # Flush, then replay the old sidecar: the persisted claim must make
            # the replay a no-op.
            assert srv.save_scores() is True
            assert srv._recovery_sidecars(path) == []
            with open(sidecar, "w", encoding="utf-8") as fh:
                json.dump(journal, fh)
            srv.SCORES.clear()
            srv.SCORES.update(srv.load_scores())
            srv._RECOVERY_APPLIED.clear()
            assert srv._replay_recovery_path(path) == 1
            entry = srv.get_score_entry("SecondPoster")
            assert entry["gold_bank"] == 42, entry
            assert entry["item_bank"].count(item) == 1, entry
            assert srv.save_scores() is True
            assert srv._recovery_sidecars(path) == []
            print("FREIGHT_RECOVERY_CRASH_OK")
        finally:
            srv.SCORES_FILE = saved_scores_file
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)
            srv._scores_dirty = saved_dirty
            srv._freight_dirty = saved_freight_dirty
            srv.FREIGHT_DUPLICATE_IDS = saved_duplicates
            srv.FREIGHT = saved_freight
            srv._freight_counter = saved_counter


def market_recovery_survives_crash():
    """Market escrow is durable across a crash between cleanup and flush."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        scores_path = os.path.join(d, "scores.json")
        saved_scores = dict(srv.SCORES)
        saved_scores_file = srv.SCORES_FILE
        saved_applied = dict(srv._RECOVERY_APPLIED)
        saved_dirty = srv._scores_dirty
        saved_market_dirty = srv._market_dirty
        item = _item()
        bad_ask = {
            "id": 2,
            "seller": "CrashSeller",
            "item": item,
            "price": 0,
            "ts": 1.0,
        }
        bad_bid = {
            "id": 3,
            "buyer": "CrashBuyer",
            "item": item,
            "price": 9,
            "ts": "bad timestamp",
        }
        try:
            srv.SCORES_FILE = scores_path
            srv.SCORES.clear()
            srv._RECOVERY_APPLIED.clear()
            srv._scores_dirty = False
            assert srv.save_scores() is True
            _write(
                path,
                {"version": srv.MARKET_VERSION, "orders": [bad_ask], "bids": [bad_bid]},
            )
            assert srv.load_market(path) == ([], [])
            sidecars = srv._recovery_sidecars(path)
            assert len(sidecars) == 1, sidecars
            sidecar = sidecars[0]
            with open(sidecar, encoding="utf-8") as fh:
                journal = json.load(fh)

            _crash_before_flush({})
            assert srv._replay_recovery_path(path) == 1
            assert srv.get_score_entry("CrashSeller")["item_bank"].count(item) == 1
            assert srv.get_score_entry("CrashBuyer")["gold_bank"] == 9
            assert srv.save_scores() is True
            assert srv._recovery_sidecars(path) == []

            with open(sidecar, "w", encoding="utf-8") as fh:
                json.dump(journal, fh)
            srv.SCORES.clear()
            srv.SCORES.update(srv.load_scores())
            srv._RECOVERY_APPLIED.clear()
            assert srv._replay_recovery_path(path) == 1
            assert srv.get_score_entry("CrashSeller")["item_bank"].count(item) == 1
            assert srv.get_score_entry("CrashBuyer")["gold_bank"] == 9
            assert srv.save_scores() is True
            assert srv._recovery_sidecars(path) == []
            print("MARKET_RECOVERY_CRASH_OK")
        finally:
            srv.SCORES_FILE = saved_scores_file
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)
            srv._scores_dirty = saved_dirty
            srv._market_dirty = saved_market_dirty


def freight_station_recovery_does_not_pin_journal():
    """A row with no durable claim must not keep the sidecar forever."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "freight.json")
        scores_path = os.path.join(d, "scores.json")
        saved_scores = dict(srv.SCORES)
        saved_scores_file = srv.SCORES_FILE
        saved_applied = dict(srv._RECOVERY_APPLIED)
        saved_dirty = srv._scores_dirty
        saved_freight_dirty = srv._freight_dirty
        saved_duplicates = srv.FREIGHT_DUPLICATE_IDS
        item = _item()
        try:
            srv.SCORES_FILE = scores_path
            srv.SCORES.clear()
            srv._RECOVERY_APPLIED.clear()
            srv._scores_dirty = False
            assert srv.save_scores() is True
            station = _freight_row(
                0, "Station", item, poster_kind="station", origin="market"
            )
            first = _freight_row(11, "FirstPoster", item)
            second = _freight_row(11, "SecondPoster", item)
            _write(
                path,
                {
                    "version": srv.FREIGHT_VERSION,
                    "contracts": [station, first, second],
                    "stats": {},
                },
            )
            srv.FREIGHT_DUPLICATE_IDS = 0
            assert set(srv.load_freight(path)) == {11}
            assert srv.get_score_entry("SecondPoster")["gold_bank"] == 20
            assert srv.save_scores() is True
            assert srv._recovery_sidecars(path) == []
            print("FREIGHT_STATION_JOURNAL_OK")
        finally:
            srv.SCORES_FILE = saved_scores_file
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)
            srv._scores_dirty = saved_dirty
            srv._freight_dirty = saved_freight_dirty
            srv.FREIGHT_DUPLICATE_IDS = saved_duplicates


def market_recovery_without_primary():
    """A missing primary is writable: recovery must not deadlock on it."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        scores_path = os.path.join(d, "scores.json")
        saved_scores = dict(srv.SCORES)
        saved_scores_file = srv.SCORES_FILE
        saved_applied = dict(srv._RECOVERY_APPLIED)
        saved_dirty = srv._scores_dirty
        saved_market_dirty = srv._market_dirty
        saved_pending = srv._MARKET_PENDING_CLEANUP
        bad_row = {
            "id": 2,
            "seller": "NoPrimarySeller",
            "item": _item(),
            "price": 0,
            "ts": 1.0,
        }
        try:
            srv.SCORES_FILE = scores_path
            srv.SCORES.clear()
            srv._RECOVERY_APPLIED.clear()
            srv._scores_dirty = False
            srv._MARKET_PENDING_CLEANUP = None
            assert srv.save_scores() is True
            _write(
                path + ".1",
                {"version": srv.MARKET_VERSION, "orders": [bad_row], "bids": []},
            )
            assert srv.load_market(path) == ([], [])
            assert os.path.exists(path), "the clean primary was not written"
            assert srv._MARKET_PENDING_CLEANUP is None
            assert srv.get_score_entry("NoPrimarySeller")["item_bank"] == [_item()]
            assert srv.save_scores() is True
            assert srv._recovery_sidecars(path) == []
            print("MARKET_MISSING_PRIMARY_OK")
        finally:
            srv.SCORES_FILE = saved_scores_file
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)
            srv._scores_dirty = saved_dirty
            srv._market_dirty = saved_market_dirty
            srv._MARKET_PENDING_CLEANUP = saved_pending


def commission_recovery_survives_crash():
    """Commission escrow is durable across a crash between cleanup and flush."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "commissions.json")
        scores_path = os.path.join(d, "scores.json")
        saved_scores = dict(srv.SCORES)
        saved_scores_file = srv.SCORES_FILE
        saved_applied = dict(srv._RECOVERY_APPLIED)
        saved_dirty = srv._scores_dirty
        saved_commissions_dirty = srv._commissions_dirty
        saved_counter = srv._commission_counter
        bad = {
            "id": 4,
            "poster": "CrashPoster",
            "target": "rat",
            "required_kills": 1,
            "reward_gold": 11,
            "reward_xp": 0,
            "escrow": 11,
            "status": "bogus",
            "created_ts": 1.0,
        }
        try:
            srv.SCORES_FILE = scores_path
            srv.SCORES.clear()
            srv._RECOVERY_APPLIED.clear()
            srv._scores_dirty = False
            assert srv.save_scores() is True
            _write(path, {"version": srv.COMMISSIONS_VERSION, "commissions": [bad]})
            assert srv.load_commissions(path) == {}
            assert len(srv._recovery_sidecars(path)) == 1

            _crash_before_flush({})
            assert srv._replay_recovery_path(path) == 1
            assert srv.get_score_entry("CrashPoster")["gold_bank"] == 11
            assert srv.save_scores() is True
            assert srv._recovery_sidecars(path) == []
            print("COMMISSION_RECOVERY_CRASH_OK")
        finally:
            srv.SCORES_FILE = saved_scores_file
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)
            srv._scores_dirty = saved_dirty
            srv._commissions_dirty = saved_commissions_dirty
            srv._commission_counter = saved_counter


def save_loops_flush():
    async def run():
        with tempfile.TemporaryDirectory() as d:
            market_path = os.path.join(d, "market.json")
            commission_path = os.path.join(d, "commissions.json")
            saved = (
                srv.MARKET_FILE,
                srv.COMMISSIONS_FILE,
                srv.MARKET_SAVE_SECONDS,
                srv.COMMISSIONS_SAVE_SECONDS,
                srv.market_orders,
                srv._commissions,
                srv._market_dirty,
                srv._commissions_dirty,
            )
            try:
                srv.MARKET_FILE = market_path
                srv.COMMISSIONS_FILE = commission_path
                srv.MARKET_SAVE_SECONDS = 0.01
                srv.COMMISSIONS_SAVE_SECONDS = 0.01
                srv.market_orders = [
                    {
                        "id": 41,
                        "seller": "LoopSeller",
                        "item": _item(),
                        "price": 2,
                        "ts": 1000.0,
                    }
                ]
                srv._commissions = {}
                srv._market_dirty = True
                srv._commissions_dirty = True
                tasks = [
                    asyncio.create_task(srv.market_save_loop()),
                    asyncio.create_task(srv.commissions_save_loop()),
                ]
                await asyncio.sleep(0.05)
                for task in tasks:
                    task.cancel()
                for task in tasks:
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                assert os.path.exists(market_path)
                assert os.path.exists(commission_path)
                assert srv._market_dirty is False
                assert srv._commissions_dirty is False
            finally:
                (
                    srv.MARKET_FILE,
                    srv.COMMISSIONS_FILE,
                    srv.MARKET_SAVE_SECONDS,
                    srv.COMMISSIONS_SAVE_SECONDS,
                    srv.market_orders,
                    srv._commissions,
                    srv._market_dirty,
                    srv._commissions_dirty,
                ) = saved

    asyncio.run(run())
    print("SAVE_LOOPS_FLUSH_OK")


def market_fill_journal():
    """A fill crash between the market removal and the payout is replayed (#1591)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        saved_scores = json.loads(json.dumps(srv.SCORES))
        saved_applied = dict(srv._RECOVERY_APPLIED)
        saved = (
            srv.MARKET_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._id_counter,
            srv._market_dirty,
            srv._scores_dirty,
            list(srv.market_history),
            srv.tax_treasury,
            srv.tax_collected_lifetime,
            srv.tax_sunk_lifetime,
        )
        buyer = srv.Player(
            ws=None,
            id=99001,
            name="JournalBuyer",
            logged_in=True,
            room="market",
            gold=10,
        )
        try:
            srv.MARKET_FILE = path
            srv.market_orders = []
            srv.market_bids = []
            srv._id_counter = itertools.count(900)
            srv.players[buyer.id] = buyer
            item = _item()
            ask = {
                "id": 901,
                "seller": "JournalSeller",
                "item": item,
                "price": 10,
                "ts": 1000.0,
            }
            srv.market_orders.append(ask)
            assert srv.save_market(path) is True
            seller_entry = srv.get_score_entry("JournalSeller")
            seller_entry["gold_bank"] = 0
            buyer_entry = srv.get_score_entry("JournalBuyer")
            buyer_entry["item_bank"] = []
            snapshot = json.loads(json.dumps(srv.SCORES))
            asyncio.run(srv.cmd_market_buy(buyer, {"id": 901}))
            _tax, payout = srv.economy_rules.settle_sale(
                10, srv.TAX_RATE, srv.TAX_MINIMUM
            )
            assert payout > 0
            assert not srv.market_orders, srv.market_orders
            assert seller_entry["gold_bank"] == payout, seller_entry
            assert buyer.inventory == [item], buyer.inventory
            sidecars = [n for n in os.listdir(d) if ".fill." in n]
            assert len(sidecars) == 1, sidecars
            # Crash before the scores save: the in-memory payout and the
            # delivered pack item are gone, the journal is not.
            srv.SCORES.clear()
            srv.SCORES.update(snapshot)
            srv._RECOVERY_APPLIED.clear()
            buyer.inventory = []
            srv._replay_market_fills()
            assert srv.get_score_entry("JournalSeller")["gold_bank"] == payout
            assert srv.get_score_entry("JournalBuyer")["item_bank"] == [item]
            # A second replay pays nothing twice.
            srv._replay_market_fills()
            assert srv.get_score_entry("JournalSeller")["gold_bank"] == payout
            assert srv.get_score_entry("JournalBuyer")["item_bank"] == [item]
            # A bid lift refunds the excess escrow, which can exceed the fill
            # price; that sidecar must still be readable on restart (#1591).
            srv.get_score_entry("JournalBidder")["gold_bank"] = 0
            old = {n for n in os.listdir(d) if ".fill." in n}
            ask2 = {
                "id": 903,
                "seller": "JournalSeller2",
                "item": item,
                "price": 100,
                "ts": 1001.0,
            }
            bid2 = {
                "id": 902,
                "buyer": "JournalBidder",
                "item": item,
                "price": 300,
                "ts": 1002.0,
            }
            srv.market_orders[:] = [ask2]
            srv.market_bids[:] = [bid2]
            asyncio.run(srv._sweep_crossed_orders(item))
            fresh = [n for n in os.listdir(d) if ".fill." in n and n not in old]
            assert len(fresh) == 1, fresh
            row = srv._read_market_fill(os.path.join(d, fresh[0]))
            assert row is not None, "a refund above the price must still replay"
            assert row["refund"] == 200 and row["price"] == 100, row
            print("MARKET_FILL_JOURNAL_OK")
        finally:
            srv.players.pop(buyer.id, None)
            (
                srv.MARKET_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._id_counter,
                srv._market_dirty,
                srv._scores_dirty,
                history,
                srv.tax_treasury,
                srv.tax_collected_lifetime,
                srv.tax_sunk_lifetime,
            ) = saved
            srv.market_history[:] = history
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)


def market_fill_kept_until_market_save():
    """A fill sidecar clears only after the sold ask leaves market.json (#1961)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        scores_path = os.path.join(d, "scores.json")
        saved = (
            srv.MARKET_FILE,
            srv.SCORES_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._id_counter,
            srv._market_dirty,
            srv._scores_dirty,
            srv.tax_treasury,
            srv.tax_collected_lifetime,
            srv.tax_sunk_lifetime,
        )
        saved_scores = json.loads(json.dumps(srv.SCORES))
        saved_applied = dict(srv._RECOVERY_APPLIED)
        buyer = srv.Player(
            ws=None,
            id=99002,
            name="KeptBuyer",
            logged_in=True,
            room="market",
            gold=10,
        )
        try:
            srv.MARKET_FILE = path
            srv.SCORES_FILE = scores_path
            srv.market_orders = []
            srv.market_bids = []
            srv._id_counter = itertools.count(900)
            srv.players[buyer.id] = buyer
            item = _item()
            srv.market_orders.append(
                {
                    "id": 901,
                    "seller": "KeptSeller",
                    "item": item,
                    "price": 10,
                    "ts": 1000.0,
                }
            )
            assert srv.save_market(path) is True
            srv.get_score_entry("KeptSeller")["gold_bank"] = 0
            asyncio.run(srv.cmd_market_buy(buyer, {"id": 901}))
            sidecars = [n for n in os.listdir(d) if ".fill." in n]
            assert len(sidecars) == 1, sidecars
            # The ask is still in the saved market file, so the sidecar stays.
            assert srv.save_scores() is True
            sidecars = [n for n in os.listdir(d) if ".fill." in n]
            assert sidecars, "fill sidecar cleared before the market save"
            # Once the market save drops the ask, the next scores save clears it.
            assert srv.save_market(path) is True
            assert srv.save_scores() is True
            sidecars = [n for n in os.listdir(d) if ".fill." in n]
            assert not sidecars, sidecars
            print("MARKET_FILL_KEPT_OK")
        finally:
            srv.players.pop(buyer.id, None)
            (
                srv.MARKET_FILE,
                srv.SCORES_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._id_counter,
                srv._market_dirty,
                srv._scores_dirty,
                srv.tax_treasury,
                srv.tax_collected_lifetime,
                srv.tax_sunk_lifetime,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)


def market_fill_pack_bank_not_replayed():
    """A fill item banked from the pack is not delivered again by a replay (#1960)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        scores_path = os.path.join(d, "scores.json")
        saved = (
            srv.MARKET_FILE,
            srv.SCORES_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._id_counter,
            srv._market_dirty,
            srv._scores_dirty,
            srv.tax_treasury,
            srv.tax_collected_lifetime,
            srv.tax_sunk_lifetime,
        )
        saved_scores = json.loads(json.dumps(srv.SCORES))
        saved_applied = dict(srv._RECOVERY_APPLIED)
        saved_players = dict(srv.players)
        buyer = srv.Player(
            ws=None,
            id=99003,
            name="PackBuyer",
            logged_in=True,
            room="market",
            gold=10,
        )
        try:
            srv.MARKET_FILE = path
            srv.SCORES_FILE = scores_path
            srv.market_orders = []
            srv.market_bids = []
            srv._id_counter = itertools.count(900)
            srv.players[buyer.id] = buyer
            item = _item()
            srv.market_orders.append(
                {
                    "id": 902,
                    "seller": "PackSeller",
                    "item": item,
                    "price": 10,
                    "ts": 1000.0,
                }
            )
            assert srv.save_market(path) is True
            srv.get_score_entry("PackSeller")["gold_bank"] = 0
            asyncio.run(srv.cmd_market_buy(buyer, {"id": 902}))
            assert buyer.inventory == [item], buyer.inventory
            entry = srv.get_score_entry("PackBuyer")
            entry["item_bank"] = []
            # The disconnect bank moves the pack into durable storage.
            srv._bank_carried(buyer)
            buyer.inventory = []
            assert entry["item_bank"] == [item], entry["item_bank"]
            real_clear = srv._recovery_clear
            srv._recovery_clear = lambda path: False
            try:
                assert srv.save_scores() is True
            finally:
                srv._recovery_clear = real_clear
            # A restart replays the surviving sidecar.
            srv._RECOVERY_APPLIED.clear()
            srv.players.clear()
            srv._replay_market_fills()
            banked = srv.get_score_entry("PackBuyer")["item_bank"]
            assert banked == [item], banked
            print("MARKET_FILL_PACK_BANK_OK")
        finally:
            srv.players.clear()
            srv.players.update(saved_players)
            (
                srv.MARKET_FILE,
                srv.SCORES_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._id_counter,
                srv._market_dirty,
                srv._scores_dirty,
                srv.tax_treasury,
                srv.tax_collected_lifetime,
                srv.tax_sunk_lifetime,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)


def market_fill_consumed_not_replayed():
    """A fill item consumed before disconnect is not delivered again (#2012)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        scores_path = os.path.join(d, "scores.json")
        saved = (
            srv.MARKET_FILE,
            srv.SCORES_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._id_counter,
            srv._market_dirty,
            srv._scores_dirty,
            srv.tax_treasury,
            srv.tax_collected_lifetime,
            srv.tax_sunk_lifetime,
        )
        saved_scores = json.loads(json.dumps(srv.SCORES))
        saved_applied = dict(srv._RECOVERY_APPLIED)
        saved_players = dict(srv.players)
        buyer = srv.Player(
            ws=None, id=99006, name="EatBuyer", logged_in=True, room="market", gold=10
        )
        try:
            srv.MARKET_FILE = path
            srv.SCORES_FILE = scores_path
            srv.market_orders = []
            srv.market_bids = []
            srv._id_counter = itertools.count(900)
            srv.players[buyer.id] = buyer
            item = _item()
            srv.market_orders.append(
                {
                    "id": 906,
                    "seller": "EatSeller",
                    "item": item,
                    "price": 10,
                    "ts": 1000.0,
                }
            )
            assert srv.save_market(path) is True
            srv.get_score_entry("EatSeller")["gold_bank"] = 0
            asyncio.run(srv.cmd_market_buy(buyer, {"id": 906}))
            assert buyer.inventory == [item], buyer.inventory
            # The buyer consumes the delivered item before disconnecting.
            buyer.inventory.remove(item)
            entry = srv.get_score_entry("EatBuyer")
            entry["item_bank"] = []
            srv._bank_carried(buyer)
            assert entry.get("recovery_claims"), entry
            real_clear = srv._recovery_clear
            srv._recovery_clear = lambda path: False
            try:
                assert srv.save_scores() is True
            finally:
                srv._recovery_clear = real_clear
            srv._RECOVERY_APPLIED.clear()
            srv.players.clear()
            sidecars = [name for name in os.listdir(d) if ".fill." in name]
            assert sidecars, sidecars
            srv._replay_market_fills()
            assert [name for name in os.listdir(d) if ".fill." in name] == sidecars
            banked = srv.get_score_entry("EatBuyer")["item_bank"]
            assert banked == [], banked
            print("MARKET_FILL_CONSUMED_OK")
        finally:
            srv.players.clear()
            srv.players.update(saved_players)
            (
                srv.MARKET_FILE,
                srv.SCORES_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._id_counter,
                srv._market_dirty,
                srv._scores_dirty,
                srv.tax_treasury,
                srv.tax_collected_lifetime,
                srv.tax_sunk_lifetime,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)


def market_fill_market_row_pair():
    """A journal holding an ask and a bid stays while either is saved (#1961)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        saved_file = srv.MARKET_FILE
        srv.MARKET_FILE = path
        item = _item()
        order = {"id": 951, "seller": "PairSeller", "item": item, "price": 5, "ts": 1.0}
        bid = {"id": 952, "buyer": "PairBuyer", "item": item, "price": 9, "ts": 2.0}
        journal = srv._market_fill_begin(
            "PairBuyer", "PairSeller", item, 5, 0, order, bid
        )
        assert journal is not None
        try:
            # Only the bid reached the market save; the ask never did.
            _write(path, {"version": srv.MARKET_VERSION, "orders": [], "bids": [bid]})
            assert srv._market_row_saved(journal["_path"]) is True
            _write(path, {"version": srv.MARKET_VERSION, "orders": [], "bids": []})
            assert srv._market_row_saved(journal["_path"]) is False
            print("MARKET_FILL_ROW_PAIR_OK")
        finally:
            srv.MARKET_FILE = saved_file
            try:
                os.remove(journal["_path"])
            except OSError:
                pass


def market_fill_seller_purse_not_replayed():
    """A seller payout banked at disconnect is not paid again by a replay (#1960)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        scores_path = os.path.join(d, "scores.json")
        saved = (
            srv.MARKET_FILE,
            srv.SCORES_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._id_counter,
            srv._market_dirty,
            srv._scores_dirty,
            srv.tax_treasury,
            srv.tax_collected_lifetime,
            srv.tax_sunk_lifetime,
        )
        saved_scores = json.loads(json.dumps(srv.SCORES))
        saved_applied = dict(srv._RECOVERY_APPLIED)
        saved_players = dict(srv.players)
        buyer = srv.Player(
            ws=None, id=99004, name="PurseBuyer", logged_in=True, room="market", gold=10
        )
        seller = srv.Player(
            ws=None, id=99005, name="PurseSeller", logged_in=True, room="market"
        )
        try:
            srv.MARKET_FILE = path
            srv.SCORES_FILE = scores_path
            srv.market_orders = []
            srv.market_bids = []
            srv._id_counter = itertools.count(900)
            srv.players[buyer.id] = buyer
            srv.players[seller.id] = seller
            srv.add_member(seller)
            item = _item()
            srv.market_orders.append(
                {
                    "id": 903,
                    "seller": "PurseSeller",
                    "item": item,
                    "price": 10,
                    "ts": 1000.0,
                }
            )
            assert srv.save_market(path) is True
            seller_entry = srv.get_score_entry("PurseSeller")
            seller_entry["gold_bank"] = 0
            asyncio.run(srv.cmd_market_buy(buyer, {"id": 903}))
            assert seller.gold > 0, seller.gold
            # The disconnect bank makes the purse durable.
            srv._bank_carried(seller)
            banked = seller_entry["gold_bank"]
            assert banked == seller.gold, (banked, seller.gold)
            seller.gold = 0
            assert srv.save_scores() is True
            # A restart replays the surviving sidecar.
            srv._RECOVERY_APPLIED.clear()
            srv.players.clear()
            srv._replay_market_fills()
            got = srv.get_score_entry("PurseSeller")["gold_bank"]
            assert got == banked, (got, banked)
            print("MARKET_FILL_PURSE_OK")
        finally:
            srv.remove_member(seller)
            srv.players.clear()
            srv.players.update(saved_players)
            (
                srv.MARKET_FILE,
                srv.SCORES_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._id_counter,
                srv._market_dirty,
                srv._scores_dirty,
                srv.tax_treasury,
                srv.tax_collected_lifetime,
                srv.tax_sunk_lifetime,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)


def expired_bid_refunded_once():
    """Expiry refunds a bid once across a lost save and a replay (#1829)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        scores_path = os.path.join(d, "scores.json")
        saved = (
            srv.MARKET_FILE,
            srv.market_bids,
            srv.market_orders,
            srv._last_market_prune,
            srv._market_dirty,
        )
        saved_scores = dict(srv.SCORES)
        saved_scores_file = srv.SCORES_FILE
        saved_scores_dirty = srv._scores_dirty
        saved_applied = dict(srv._RECOVERY_APPLIED)
        try:
            srv.MARKET_FILE = path
            srv.SCORES_FILE = scores_path
            srv.market_bids = []
            srv.market_orders = []
            srv._last_market_prune = 0.0
            srv._market_dirty = False
            srv.SCORES.clear()
            srv._RECOVERY_APPLIED.clear()
            srv._scores_dirty = False
            assert srv.save_scores() is True
            now = time.time()
            bid = {
                "id": 501,
                "buyer": "ExpiredBidder",
                "item": _item(),
                "price": 100,
                "ts": now - srv.MARKET_ORDER_TTL_SECONDS - 100,
            }
            srv.market_bids.append(bid)
            assert srv.save_market(path) is True
            with open(path, "rb") as fh:
                with_bid = fh.read()

            asyncio.run(srv.prune_market_orders(now=now))
            entry = srv.get_score_entry("ExpiredBidder")
            assert entry["gold_bank"] == 100, entry
            assert len(entry.get(srv.RECOVERY_CLAIMS_KEY, [])) == 1, entry
            assert _read(path)["bids"] == [], _read(path)

            # Crash before the scores flush: the sidecar is all that holds the
            # refund, and its replay pays it once.
            _crash_before_flush({})
            assert srv._replay_recovery_path(path) == 1
            assert srv.get_score_entry("ExpiredBidder")["gold_bank"] == 100
            assert srv.save_scores() is True
            assert srv._recovery_sidecars(path) == []

            # Crash before the market save: the bid is back on disk while the
            # refund is in the saved scores, so the next expiry pays nothing.
            with open(path, "wb") as fh:
                fh.write(with_bid)
            srv.market_orders, srv.market_bids = srv.load_market(path)
            srv._market_dirty = False
            srv._last_market_prune = 0.0
            asyncio.run(srv.prune_market_orders(now=now + 1000))
            assert (
                srv.get_score_entry("ExpiredBidder")["gold_bank"] == 100
            ), "paid twice"

            # Cancel takes the same journal path and refunds the purse.
            canceller = srv.Player(
                ws=None, id=97501, name="CancelBidder", logged_in=True, room="market"
            )
            srv.players[canceller.id] = canceller
            srv.add_member(canceller)
            try:
                srv.market_bids.append(
                    {
                        "id": 502,
                        "buyer": "CancelBidder",
                        "item": _item(),
                        "price": 50,
                        "ts": now,
                    }
                )
                asyncio.run(srv.cmd_market_cancel(canceller, {"id": 502}))
                assert srv.market_bids == [], srv.market_bids
                assert canceller.gold == 50, canceller.gold
                cancel_entry = srv.get_score_entry("CancelBidder")
                assert len(cancel_entry.get(srv.RECOVERY_CLAIMS_KEY, [])) == 1
            finally:
                srv.remove_member(canceller)
                srv.players.pop(canceller.id, None)
                srv.SCORES.pop("cancelbidder", None)
            print("EXPIRED_BID_REFUND_ONCE_OK")
        finally:
            (
                srv.MARKET_FILE,
                srv.market_bids,
                srv.market_orders,
                srv._last_market_prune,
                srv._market_dirty,
            ) = saved
            srv.SCORES_FILE = saved_scores_file
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._scores_dirty = saved_scores_dirty
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)


def expired_ask_returned_once():
    """Expiry returns an ask's item once across a lost save and a replay."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        scores_path = os.path.join(d, "scores.json")
        saved = (
            srv.MARKET_FILE,
            srv.market_bids,
            srv.market_orders,
            srv._last_market_prune,
            srv._market_dirty,
            srv._MARKET_PENDING_CLEANUP,
        )
        saved_scores = dict(srv.SCORES)
        saved_scores_file = srv.SCORES_FILE
        saved_scores_dirty = srv._scores_dirty
        saved_applied = dict(srv._RECOVERY_APPLIED)
        item = _item()
        try:
            srv.MARKET_FILE = path
            srv.SCORES_FILE = scores_path
            srv.market_bids = []
            srv.market_orders = []
            srv._MARKET_PENDING_CLEANUP = None
            srv._last_market_prune = 0.0
            srv._market_dirty = False
            srv.SCORES.clear()
            srv._RECOVERY_APPLIED.clear()
            srv._scores_dirty = False
            assert srv.save_scores() is True
            now = time.time()
            ask = {
                "id": 601,
                "seller": "ExpiredSeller",
                "item": item,
                "price": 5,
                "ts": now - srv.MARKET_ORDER_TTL_SECONDS - 100,
            }
            srv.market_orders.append(ask)
            assert srv.save_market(path) is True
            with open(path, "rb") as fh:
                with_ask = fh.read()

            asyncio.run(srv.prune_market_orders(now=now))
            entry = srv.get_score_entry("ExpiredSeller")
            assert entry["item_bank"].count(item) == 1, entry
            assert len(entry.get(srv.RECOVERY_CLAIMS_KEY, [])) == 1, entry
            assert _read(path)["orders"] == [], _read(path)

            # Crash before the scores flush: the sidecar replay returns it once.
            _crash_before_flush({})
            assert srv._replay_recovery_path(path) == 1
            assert srv.get_score_entry("ExpiredSeller")["item_bank"].count(item) == 1
            assert srv.save_scores() is True
            assert srv._recovery_sidecars(path) == []

            # Crash before the market save: the ask is back on disk while the
            # return is in the saved scores, so the next expiry returns nothing.
            with open(path, "wb") as fh:
                fh.write(with_ask)
            srv.market_orders, srv.market_bids = srv.load_market(path)
            srv._market_dirty = False
            srv._last_market_prune = 0.0
            asyncio.run(srv.prune_market_orders(now=now + 1000))
            assert (
                srv.get_score_entry("ExpiredSeller")["item_bank"].count(item) == 1
            ), "returned twice"
            print("EXPIRED_ASK_RETURN_ONCE_OK")
        finally:
            (
                srv.MARKET_FILE,
                srv.market_bids,
                srv.market_orders,
                srv._last_market_prune,
                srv._market_dirty,
                srv._MARKET_PENDING_CLEANUP,
            ) = saved
            srv.SCORES_FILE = saved_scores_file
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._scores_dirty = saved_scores_dirty
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)


def bid_refund_retried_once():
    """A failed market write keeps a bid refund pending, not lost (#1829)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        saved = (
            srv.MARKET_FILE,
            srv.market_bids,
            srv.market_orders,
            srv._last_market_prune,
            srv._market_dirty,
            srv._MARKET_PENDING_CLEANUP,
        )
        saved_scores = dict(srv.SCORES)
        saved_applied = dict(srv._RECOVERY_APPLIED)
        try:
            srv.MARKET_FILE = path
            srv.market_bids = []
            srv.market_orders = []
            srv._last_market_prune = 0.0
            srv._market_dirty = False
            srv._MARKET_PENDING_CLEANUP = None
            for name in ("RetryBidder", "SecondBidder"):
                srv.SCORES.pop(name.lower(), None)
            srv._RECOVERY_APPLIED.clear()
            now = time.time()
            first = {
                "id": 601,
                "buyer": "RetryBidder",
                "item": _item(),
                "price": 70,
                "ts": now - srv.MARKET_ORDER_TTL_SECONDS - 100,
            }
            second = {
                "id": 602,
                "buyer": "SecondBidder",
                "item": _item(),
                "price": 30,
                "ts": now - srv.MARKET_ORDER_TTL_SECONDS - 100,
            }
            srv.market_bids.append(first)
            assert srv.save_market(path) is True

            # The sidecar write fails: the recovery is pending with no
            # journal on disk, so only the pending slot remembers it.
            real_begin = srv._recovery_begin

            def failing_begin(entry):
                return False

            srv._recovery_begin = failing_begin
            try:
                asyncio.run(srv.prune_market_orders(now=now))
            finally:
                srv._recovery_begin = real_begin
            assert srv._MARKET_PENDING_CLEANUP is not None
            assert srv.get_score_entry("RetryBidder")["gold_bank"] == 0

            # A second refund settles: it must retire the pending one first,
            # not replace it.
            srv._last_market_prune = 0.0
            srv.market_bids.append(second)
            asyncio.run(srv.prune_market_orders(now=now))
            assert srv._MARKET_PENDING_CLEANUP is None, srv._MARKET_PENDING_CLEANUP
            assert srv.get_score_entry("RetryBidder")["gold_bank"] == 70
            assert srv.get_score_entry("SecondBidder")["gold_bank"] == 30
            print("BID_REFUND_RETRY_OK")
        finally:
            (
                srv.MARKET_FILE,
                srv.market_bids,
                srv.market_orders,
                srv._last_market_prune,
                srv._market_dirty,
                srv._MARKET_PENDING_CLEANUP,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)


def terminal_commission_escrow_refunded():
    """Escrow left on a terminal commission is refunded, not pruned (#1830)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "commissions.json")
        saved = (
            srv.COMMISSIONS_FILE,
            srv._commissions,
            srv._commissions_dirty,
            srv._commission_counter,
            srv._last_commission_prune,
            srv.tax_treasury,
            srv.tax_sunk_lifetime,
        )
        saved_scores = dict(srv.SCORES)
        saved_applied = dict(srv._RECOVERY_APPLIED)
        try:
            now = time.time()
            row = {
                "id": 71,
                "poster": "EscrowPoster",
                "target": "rat",
                "required_kills": 1,
                "reward_gold": 10,
                "reward_xp": 0,
                "escrow": 10,
                "status": "completed",
                "created_ts": now,
                "filled_ts": now,
            }
            _write(path, {"version": srv.COMMISSIONS_VERSION, "commissions": [row]})
            srv.SCORES.pop("escrowposter", None)
            srv.SCORES.pop("pruneposter", None)
            srv._RECOVERY_APPLIED.clear()
            assert srv.load_commissions(path) == {}
            assert srv.get_score_entry("EscrowPoster")["gold_bank"] == 10
            # A terminal row that reaches the prune in memory pays out too,
            # through the journal that cleans the file.
            srv._commissions = {72: dict(row, id=72, poster="PrunePoster")}
            srv._last_commission_prune = 0.0
            assert srv.prune_commissions(now + srv.COMMISSION_TTL_SECONDS + 120) == 1
            assert srv.get_score_entry("PrunePoster")["gold_bank"] == 10
            assert _read(path)["commissions"] == [], _read(path)

            # A standing bounty is treasury-funded: its leftover escrow goes
            # back to the treasury, not to a guild score entry.
            treasury = srv.tax_treasury
            sunk = srv.tax_sunk_lifetime
            srv.SCORES.pop(srv.GUILD_POSTER.lower(), None)
            srv._commissions = {
                73: dict(row, id=73, poster=srv.GUILD_POSTER, standing="wolf")
            }
            srv._last_commission_prune = 0.0
            assert srv.prune_commissions(now + srv.COMMISSION_TTL_SECONDS + 120) == 1
            gained = (srv.tax_treasury - treasury) + (srv.tax_sunk_lifetime - sunk)
            assert gained == 10, gained
            assert srv.GUILD_POSTER.lower() not in srv.SCORES
            print("TERMINAL_COMMISSION_ESCROW_OK")
        finally:
            (
                srv.COMMISSIONS_FILE,
                srv._commissions,
                srv._commissions_dirty,
                srv._commission_counter,
                srv._last_commission_prune,
                srv.tax_treasury,
                srv.tax_sunk_lifetime,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv._RECOVERY_APPLIED.clear()
            srv._RECOVERY_APPLIED.update(saved_applied)


def market_busy_leaves_no_trace():
    """A failed fill journal must leave the order, purse and fee untouched."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        saved = (
            srv.MARKET_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._market_dirty,
            srv._id_counter,
            srv._market_fill_begin,
        )
        saved_scores = dict(srv.SCORES)
        saved_treasury = srv.tax_treasury
        item = _item()
        name = srv.ITEM_DEFS[item]["name"]
        sent = []

        async def _send(player, payload):
            sent.append(payload)

        saved_send = srv.send
        try:
            srv.MARKET_FILE = path
            srv.send = _send
            srv.market_orders = []
            srv.market_bids = []
            srv._market_dirty = False
            srv._market_fill_begin = lambda *args, **kwargs: None
            player = srv.Player(
                ws=None,
                id=9905,
                name="BusyProbe",
                logged_in=True,
                room="market",
                gold=100,
            )
            srv.players[player.id] = player
            player.inventory.append(item)
            resting_bid = {
                "id": 901,
                "buyer": "OtherBuyer",
                "item": item,
                "price": 9,
                "ts": 999.0,
            }
            srv.market_bids.append(resting_bid)

            asyncio.run(srv.cmd_market_post(player, {"item": name, "price": 5}))
            assert sent[-1]["text"] == "The market is busy; try again.", sent[-1]
            assert item in player.inventory, player.inventory
            assert srv.market_orders == [], srv.market_orders
            assert srv.market_bids == [resting_bid]

            resting_ask = {
                "id": 902,
                "seller": "OtherSeller",
                "item": item,
                "price": 3,
                "ts": 1000.0,
            }
            srv.market_orders.append(resting_ask)
            gold, treasury = player.gold, srv.tax_treasury
            asyncio.run(srv.cmd_market_buy_order(player, {"item": name, "price": 10}))
            assert sent[-1]["text"] == "The market is busy; try again.", sent[-1]
            assert player.gold == gold
            assert srv.tax_treasury == treasury
            assert srv.market_bids == [resting_bid]

            own_bid = {
                "id": 903,
                "buyer": player.name,
                "item": item,
                "price": 8,
                "ts": 1001.0,
            }
            srv.market_bids.append(own_bid)
            gold, treasury = player.gold, srv.tax_treasury
            asyncio.run(srv.cmd_market_buy_modify(player, {"id": 903, "price": 20}))
            assert sent[-1]["text"] == "The market is busy; try again.", sent[-1]
            assert own_bid["price"] == 8
            assert player.gold == gold
            assert srv.tax_treasury == treasury
            print("MARKET_BUSY_ROLLBACK_OK")
        finally:
            srv.send = saved_send
            (
                srv.MARKET_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._market_dirty,
                srv._id_counter,
                srv._market_fill_begin,
            ) = saved
            srv.tax_treasury = saved_treasury
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv.players.pop(9905, None)


def market_recovery_keeps_newer_backup():
    """A recovery's clean write must not rotate over a newer backup (#2168)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        saved = (
            srv.MARKET_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._market_dirty,
            srv._MARKET_BACKUP_PURGE,
        )
        saved_scores = dict(srv.SCORES)
        try:
            srv.MARKET_FILE = path
            srv._MARKET_BACKUP_PURGE = False
            bad = {
                "id": 1,
                "seller": "NewerSeller",
                "item": _item(),
                "price": 0,
                "ts": 1.0,
            }
            _write(path, {"version": srv.MARKET_VERSION, "orders": [bad], "bids": []})
            future = {"version": srv.MARKET_VERSION + 1, "orders": [], "bids": []}
            _write(path + ".1", future)
            assert srv.load_market(path) == ([], [])
            assert _read(path + ".1") == future, _read(path + ".1")
            print("MARKET_RECOVERY_KEEPS_NEWER_OK")
        finally:
            (
                srv.MARKET_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._market_dirty,
                srv._MARKET_BACKUP_PURGE,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)


def settled_market_ask_does_not_return():
    """A sold ask must not come back from the rotated backup (#2163)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        saved = (
            srv.MARKET_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._market_dirty,
            srv._MARKET_BACKUP_PURGE,
            srv._MARKET_RECOVERED_FROM_BACKUP,
        )
        saved_scores = dict(srv.SCORES)
        item = _item()
        try:
            srv.MARKET_FILE = path
            srv.market_orders = []
            srv.market_bids = []
            srv._market_dirty = False
            srv._MARKET_BACKUP_PURGE = False
            ask = {
                "id": 701,
                "seller": "BackupSeller",
                "item": item,
                "price": 10,
                "ts": 1000.0,
            }
            srv.market_orders.append(ask)
            assert srv.save_market(path) is True
            buyer = srv.Player(
                ws=None,
                id=9906,
                name="BackupBuyer",
                logged_in=True,
                room="market",
                gold=100,
            )
            srv.players[buyer.id] = buyer
            asyncio.run(srv.cmd_market_buy(buyer, {"id": 701}))
            assert srv.market_orders == [], srv.market_orders
            assert srv.save_market(path) is True
            # The rotated copy must no longer hold the settled ask.
            assert _read(path + ".1")["orders"] == [], _read(path + ".1")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("{not json")
            orders, _bids = srv.load_market(path)
            assert orders == [], orders
            print("MARKET_SOLD_ASK_BACKUP_OK")
        finally:
            (
                srv.MARKET_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._market_dirty,
                srv._MARKET_BACKUP_PURGE,
                srv._MARKET_RECOVERED_FROM_BACKUP,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)
            srv.players.pop(9906, None)


def cancelled_commission_does_not_return():
    """A cancelled bounty must not come back from its backup (#2164)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "commissions.json")
        saved = (
            srv.COMMISSIONS_FILE,
            srv._commissions,
            srv._commissions_dirty,
            srv._commission_counter,
            srv._COMMISSIONS_BACKUP_PURGE,
            srv._COMMISSIONS_RECOVERED_FROM_BACKUP,
        )
        saved_scores = dict(srv.SCORES)
        try:
            srv.COMMISSIONS_FILE = path
            srv._COMMISSIONS_BACKUP_PURGE = False
            srv.SCORES.pop("backupposter", None)
            row = {
                "id": 77,
                "poster": "BackupPoster",
                "target": "rat",
                "required_kills": 1,
                "reward_gold": 100,
                "reward_xp": 0,
                "escrow": 100,
                "status": "open",
                "created_ts": time.time(),
            }
            srv._commissions = {77: row}
            assert srv.save_commissions(path) is True
            poster = srv.Player(ws=None, id=9907, name="BackupPoster", logged_in=True)
            asyncio.run(srv.cmd_commission_cancel(poster, {"commission_id": 77}))
            bank = srv.get_score_entry("BackupPoster")["gold_bank"]
            assert bank == 50, bank
            assert srv.save_commissions(path) is True
            backup = _read(path + ".1")["commissions"]
            assert backup and backup[0]["status"] == "cancelled", backup
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("{not json")
            loaded = srv.load_commissions(path)
            assert loaded[77]["status"] == "cancelled", loaded
            # A second cancel pays nothing.
            asyncio.run(srv.cmd_commission_cancel(poster, {"commission_id": 77}))
            assert srv.get_score_entry("BackupPoster")["gold_bank"] == 50
            print("COMMISSION_CANCEL_BACKUP_OK")
        finally:
            (
                srv.COMMISSIONS_FILE,
                srv._commissions,
                srv._commissions_dirty,
                srv._commission_counter,
                srv._COMMISSIONS_BACKUP_PURGE,
                srv._COMMISSIONS_RECOVERED_FROM_BACKUP,
            ) = saved
            srv.SCORES.clear()
            srv.SCORES.update(saved_scores)


def stranded_recovery_journal_settled_at_boot():
    """A crash-left journal whose payout is saved must not outlive the boot.

    The replay proves the claims, but only a scores save clears the sidecar,
    and an idle restart may never make one. A journal whose claim is not on
    disk yet stays, so a crash between the two cannot lose the payout.
    """
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "market.json")
        settled = "0123456789abcdef"
        unpaid = "fedcba9876543210"
        item = _item()
        _write(
            os.path.join(d, "scores.json"),
            {
                "version": srv.SCORES_VERSION,
                "scores": {"StrandedSeller": {"recovery_claims": [settled]}},
            },
        )
        _write(path, {"version": srv.MARKET_VERSION, "orders": [], "bids": []})
        for claim in (settled, unpaid):
            _write(
                srv._recovery_sidecar(path, claim),
                {
                    "store": "market",
                    "path": path,
                    "payload": {
                        "version": srv.MARKET_VERSION,
                        "orders": [],
                        "bids": [],
                    },
                    "rows": [
                        {
                            "row": {
                                "id": 5,
                                "seller": "StrandedSeller",
                                "item": item,
                                "price": 2,
                                "ts": 1.0,
                            },
                            "owner": "seller",
                        }
                    ],
                    "claim": claim,
                    "claims": [claim],
                    "before": "0" * 64,
                    "version": srv.RECOVERY_VERSION,
                    "seq": 1,
                },
            )
        env = dict(os.environ)
        env["TEXTMMO_DATA_DIR"] = d
        env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-c", "import server"],
            cwd=d,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        left = [os.path.basename(p) for p in srv._recovery_sidecars(path)]
        assert left == [os.path.basename(srv._recovery_sidecar(path, unpaid))], left
    print("STRANDED_RECOVERY_JOURNAL_OK")


if __name__ == "__main__":
    market_fill_journal()
    market_fill_kept_until_market_save()
    market_fill_pack_bank_not_replayed()
    market_fill_consumed_not_replayed()
    market_fill_market_row_pair()
    market_fill_seller_purse_not_replayed()
    market_round_trip()
    market_invalid_row_refunds()
    market_version_and_backup()
    market_wrong_shape_primary_recovers_backup()
    market_cleanup_failure_blocks_save()
    market_busy_leaves_no_trace()
    market_recovery_keeps_newer_backup()
    settled_market_ask_does_not_return()
    commission_round_trip()
    commission_invalid_and_version()
    commission_cleanup_failure_blocks_save()
    cancelled_commission_does_not_return()
    guild_transfer_round_trip()
    no_double_refund_after_crash()
    expired_bid_refunded_once()
    expired_ask_returned_once()
    bid_refund_retried_once()
    terminal_commission_escrow_refunded()
    freight_recovery_survives_crash()
    market_recovery_survives_crash()
    stranded_recovery_journal_settled_at_boot()
    freight_station_recovery_does_not_pin_journal()
    market_recovery_without_primary()
    commission_recovery_survives_crash()
    save_loops_flush()
    print("ALL_ESCROW_PERSISTENCE_OK")

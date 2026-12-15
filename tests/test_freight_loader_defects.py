"""Freight loader must recover goods and reject abusive persisted state (#1189, #1198, #1199, #1200, #1205).

Run from the repo root:  python tests/test_freight_loader_defects.py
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

ITEM = sorted(srv.ITEM_DEFS)[0]
INF = "1e9999"
FUTURE = "1e100"
SENT = []


async def _send(player, payload):
    SENT.append(payload)


srv.send = _send

SAVED = {
    "scores": dict(srv.SCORES),
    "stats": dict(srv.FREIGHT_STATS),
    "freight": srv.FREIGHT,
    "scores_dirty": srv._scores_dirty,
    "freight_dirty": srv._freight_dirty,
    "blocked": srv.FREIGHT_FILE_BLOCKED,
}


def _restore():
    srv.SCORES.clear()
    srv.SCORES.update(SAVED["scores"])
    srv.FREIGHT.clear()
    srv.FREIGHT.update(SAVED["freight"])
    srv.FREIGHT_STATS.clear()
    srv.FREIGHT_STATS.update(SAVED["stats"])
    srv._scores_dirty = SAVED["scores_dirty"]
    srv._freight_dirty = SAVED["freight_dirty"]
    srv.FREIGHT_FILE_BLOCKED = SAVED["blocked"]


def _write(path, payload):
    text = json.dumps(payload)
    text = text.replace('"1e9999"', "1e9999").replace('"1e100"', "1e100")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _row(cid, **over):
    now = time.time()
    row = {
        "id": cid,
        "poster": "FreightPoster",
        "poster_kind": "player",
        "hauler": None,
        "origin": "market",
        "destination": "smithy",
        "items": [ITEM],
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


def _player():
    return srv.Player(
        ws=None,
        id=9101,
        name="BonusPoster",
        logged_in=True,
        hp=20,
        max_hp=20,
        room="market",
        gold=100,
        inventory=[ITEM],
    )


def test_stats_fields(tmp):
    path = os.path.join(tmp, "freight.json")
    _write(
        path,
        {"version": srv.FREIGHT_VERSION, "contracts": [_row(1)], "stats": ["bad"]},
    )
    assert set(srv.load_freight(path)) == {1}
    assert srv.FREIGHT_STATS["accepted"] == 0
    print("FREIGHT_STATS_LIST_OK")

    _write(
        path,
        {
            "version": srv.FREIGHT_VERSION,
            "contracts": [_row(1)],
            "stats": {"accepted": "bad", "posted": 7},
        },
    )
    srv.load_freight(path)
    assert srv.FREIGHT_STATS["accepted"] == 0
    assert srv.FREIGHT_STATS["posted"] == 7
    print("FREIGHT_STATS_COUNTER_OK")


def test_bonus_seconds_atomic(tmp):
    srv.FREIGHT.clear()
    for key in srv.FREIGHT_STATS:
        srv.FREIGHT_STATS[key] = 0
    SENT.clear()
    sender = _player()
    asyncio.run(
        srv.cmd_freight(
            sender,
            {
                "action": "post",
                "destination": "smithy",
                "fee": 10,
                "bonus": 5,
                "bonus_seconds": 10**400,
                "items": [ITEM],
            },
        )
    )
    assert len(srv.FREIGHT) == 1, srv.FREIGHT
    rec = next(iter(srv.FREIGHT.values()))
    assert rec["fee"] == 10, rec
    assert rec["bonus"] == 5, rec
    # 10**400 is not a usable duration, so the rush window is the default.
    assert rec["bonus_until"] == rec["posted_at"] + srv.FREIGHT_BONUS_DEFAULT_SECONDS, (
        rec["bonus_until"],
        rec["posted_at"],
        srv.FREIGHT_BONUS_DEFAULT_SECONDS,
    )
    assert rec["bonus_until"] <= time.time() + srv.FREIGHT_TTL_SECONDS
    assert sender.gold == 100 - 10 - 5, sender.gold
    assert ITEM in rec["items"], rec
    assert sender.inventory == [], sender.inventory
    assert not [p for p in SENT if p.get("type") == "error"], SENT
    print("FREIGHT_BONUS_SECONDS_ATOMIC_OK")


def test_future_expiry_recovered(tmp):
    path = os.path.join(tmp, "freight.json")
    bad = _row(2, posted_at=time.time(), expires_at=INF)
    _write(
        path,
        {"version": srv.FREIGHT_VERSION, "contracts": [_row(1), bad], "stats": {}},
    )
    assert set(srv.load_freight(path)) == {1}
    entry = srv.get_score_entry("FreightPoster")
    assert ITEM in entry.get("item_bank", []), entry
    assert entry.get("gold_bank", 0) >= 20, entry
    banked = entry["gold_bank"]
    srv.load_freight(path)
    assert srv.get_score_entry("FreightPoster")["gold_bank"] == banked
    print("FREIGHT_FUTURE_EXPIRY_OK")


def test_bad_state_recovered(tmp):
    path = os.path.join(tmp, "freight.json")
    bad = _row(3, state="bogus")
    _write(
        path,
        {"version": srv.FREIGHT_VERSION, "contracts": [_row(1), bad], "stats": {}},
    )
    assert set(srv.load_freight(path)) == {1}
    entry = srv.get_score_entry("FreightPoster")
    assert ITEM in entry.get("item_bank", []), entry
    assert entry.get("gold_bank", 0) >= 20, entry
    print("FREIGHT_BAD_STATE_RECOVERY_OK")


def test_junk_rows_retire_the_sidecar(tmp):
    """#2147: a non-dict row settles no claim, so its sidecar is cleared."""
    srv.SCORES.clear()
    saved_pending = srv._FREIGHT_PENDING_CLEANUP
    saved_applied = dict(srv._RECOVERY_APPLIED)
    srv._FREIGHT_PENDING_CLEANUP = None
    srv._RECOVERY_APPLIED.clear()
    path = os.path.join(tmp, "freight-junk.json")
    try:
        _write(
            path,
            {
                "version": srv.FREIGHT_VERSION,
                "contracts": ["junk row", 42, {"id": "not an int"}],
                "stats": {},
            },
        )
        assert srv.load_freight(path) == {}
        assert srv._recovery_sidecars(path) == []
    finally:
        srv._FREIGHT_PENDING_CLEANUP = saved_pending
        srv._RECOVERY_APPLIED.clear()
        srv._RECOVERY_APPLIED.update(saved_applied)
    print("FREIGHT_JUNK_ROW_SIDECAR_OK")


def test_duplicate_rejected_rows_paid_once(tmp):
    srv.SCORES.clear()
    path = os.path.join(tmp, "freight.json")
    bad = _row(11, state="bogus")
    _write(
        path,
        {"version": srv.FREIGHT_VERSION, "contracts": [bad, dict(bad)], "stats": {}},
    )
    assert srv.load_freight(path) == {}
    entry = srv.get_score_entry("FreightPoster")
    # Equal rejected rows are one piece of property: _recovery_claims would
    # give each occurrence its own claim and pay the escrow twice.
    assert entry.get("gold_bank") == 20, entry
    assert len(entry.get("recovery_claims", [])) == 1, entry
    assert entry.get("item_bank", []).count(ITEM) == 1, entry
    print("FREIGHT_DUPLICATE_REJECTED_ONCE_OK")


def test_forged_refund_rejected(tmp):
    srv.SCORES.clear()
    path = os.path.join(tmp, "freight.json")
    expired = _row(
        4,
        state="expired",
        items=[],
        refund=30,
        expires_at=time.time() - 1,
    )
    delivered = _row(
        5,
        state="delivered",
        refund=30,
        delivered_at=time.time(),
        hauler="Hauler",
    )
    _write(
        path,
        {
            "version": srv.FREIGHT_VERSION,
            "contracts": [_row(1), expired, delivered],
            "stats": {},
        },
    )
    assert set(srv.load_freight(path)) == {1}
    # Expiry can return fee + bonus only. A delivered row already paid the
    # hauler, so its forged refund is worth nothing here.
    assert srv.get_score_entry("FreightPoster").get("gold_bank", 0) == 20
    assert srv.get_score_entry("Hauler").get("gold_bank", 0) == 0
    print("FREIGHT_REFUND_INVARIANT_OK")


def test_forged_escrow_rejected(tmp):
    srv.SCORES.clear()
    path = os.path.join(tmp, "freight.json")
    big_deposit = _row(
        6,
        state="carried",
        expires_at=FUTURE,
        hauler="Hauler",
        fee=20,
        deposit=100000,
    )
    big_fee = _row(
        7,
        state="carried",
        expires_at=FUTURE,
        hauler="Hauler",
        fee=100000,
        deposit=5,
        bonus=100000,
    )
    _write(
        path,
        {
            "version": srv.FREIGHT_VERSION,
            "contracts": [_row(1), big_deposit, big_fee],
            "stats": {},
        },
    )
    assert set(srv.load_freight(path)) == {1}
    assert srv.get_score_entry("Hauler").get("gold_bank", 0) == 0
    assert srv.get_score_entry("FreightPoster").get("gold_bank", 0) == 0
    print("FREIGHT_ESCROW_INVARIANT_OK")


def test_carried_future_expiry(tmp):
    srv.SCORES.clear()
    path = os.path.join(tmp, "freight.json")
    carried = _row(
        8,
        state="carried",
        expires_at=FUTURE,
        hauler="Hauler",
        fee=20,
        deposit=5,
    )
    _write(
        path,
        {"version": srv.FREIGHT_VERSION, "contracts": [_row(1), carried], "stats": {}},
    )
    assert set(srv.load_freight(path)) == {1}
    poster = srv.get_score_entry("FreightPoster")
    hauler = srv.get_score_entry("Hauler")
    assert ITEM in poster.get("item_bank", []), poster
    assert poster.get("gold_bank", 0) == 20, poster
    assert hauler.get("gold_bank", 0) == 5, hauler
    print("FREIGHT_CARRIED_EXPIRY_OK")


def test_carried_restart_no_double_refund(tmp):
    srv.SCORES.clear()
    path = os.path.join(tmp, "freight.json")
    carried = _row(
        9,
        state="carried",
        expires_at=FUTURE,
        hauler="Hauler",
        fee=20,
        deposit=5,
    )
    _write(
        path,
        {"version": srv.FREIGHT_VERSION, "contracts": [_row(1), carried], "stats": {}},
    )
    assert set(srv.load_freight(path)) == {1}
    poster = srv.get_score_entry("FreightPoster")
    hauler = srv.get_score_entry("Hauler")
    before = (
        list(poster.get("item_bank", [])),
        poster.get("gold_bank", 0),
        hauler.get("gold_bank", 0),
    )
    assert set(srv.load_freight(path)) == {1}
    after = (
        list(poster.get("item_bank", [])),
        poster.get("gold_bank", 0),
        hauler.get("gold_bank", 0),
    )
    assert after == before, (before, after)
    print("FREIGHT_CARRIED_RESTART_OK")


def test_station_reject_returns_ground(tmp):
    origin = "market"
    ground = srv.room_items[origin]
    ground_saved = list(ground)
    marks = srv.ground_gathered.setdefault(origin, [])
    marks_saved = list(marks)
    stamps = srv.ground_added_at.setdefault(origin, {})
    stamps_saved = {key: list(times) for key, times in stamps.items()}
    try:
        path = os.path.join(tmp, "freight.json")
        _write(
            path,
            {
                "version": srv.FREIGHT_VERSION,
                "contracts": [
                    _row(
                        1,
                        poster_kind="station",
                        origin=origin,
                        expires_at=time.time() + srv.FREIGHT_TTL_SECONDS + 10**6,
                    )
                ],
                "stats": {},
            },
        )
        assert srv.load_freight(path) == {}
        assert ground.count(ITEM) == ground_saved.count(ITEM) + 1, ground
    finally:
        ground[:] = ground_saved
        marks[:] = marks_saved
        stamps.clear()
        stamps.update(stamps_saved)
    print("FREIGHT_STATION_REJECT_GROUND_OK")


def test_station_rows_not_persisted(tmp):
    path = os.path.join(tmp, "freight.json")
    station = _row(1, poster_kind="station", poster="Market", origin="market")
    settled = _row(
        3,
        poster_kind="station",
        poster="Market",
        origin="market",
        state="delivered",
        items=[],
    )
    player_row = _row(2)
    _write(
        path,
        {
            "version": srv.FREIGHT_VERSION,
            "contracts": [station, player_row, settled],
            "stats": {},
        },
    )
    # A station row that still holds units is ground stock and is dropped; a
    # settled one holds none and survives.
    assert set(srv.load_freight(path)) == {2, 3}
    saved = dict(srv.FREIGHT)
    try:
        srv.FREIGHT.clear()
        srv.FREIGHT[91] = dict(station, id=91)
        srv.FREIGHT[92] = dict(player_row, id=92)
        srv.FREIGHT[93] = dict(settled, id=93)
        assert srv.save_freight(path)
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        assert [row["id"] for row in payload["contracts"]] == [
            92,
            93,
        ], payload["contracts"]
    finally:
        srv.FREIGHT.clear()
        srv.FREIGHT.update(saved)
    print("FREIGHT_STATION_NOT_PERSISTED_OK")


def test_oversized_package_capped(tmp):
    path = os.path.join(tmp, "freight.json")
    _write(
        path,
        {
            "version": srv.FREIGHT_VERSION,
            "contracts": [
                _row(
                    9,
                    state="delivered",
                    hauler="Hauler",
                    items=[ITEM] * 100,
                )
            ],
            "stats": {},
        },
    )
    loaded = srv.load_freight(path)
    # The post path caps a package at FREIGHT_MAX_PACKAGE_UNITS and the claim
    # pays every unit, so the loader must cap too (#2062).
    assert loaded[9]["items"] == [ITEM] * srv.FREIGHT_MAX_PACKAGE_UNITS, loaded[9]
    print("FREIGHT_PACKAGE_CAP_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_stats_fields(tmp)
            test_bonus_seconds_atomic(tmp)
            test_future_expiry_recovered(tmp)
            test_bad_state_recovered(tmp)
            test_junk_rows_retire_the_sidecar(tmp)
            test_duplicate_rejected_rows_paid_once(tmp)
            test_forged_refund_rejected(tmp)
            test_forged_escrow_rejected(tmp)
            test_carried_future_expiry(tmp)
            test_carried_restart_no_double_refund(tmp)
            test_station_reject_returns_ground(tmp)
            test_station_rows_not_persisted(tmp)
            test_oversized_package_capped(tmp)
    finally:
        _restore()
    print("ALL_FREIGHT_LOADER_DEFECTS_OK")


if __name__ == "__main__":
    main()

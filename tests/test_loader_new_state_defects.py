"""Loader bounds and duplicate-id recovery for #1220, #1221, #1222 and #1223.

Run from the repo root:  python tests/test_loader_new_state_defects.py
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

ITEMS = sorted(srv.ITEM_DEFS)
ITEM, OTHER = ITEMS[0], ITEMS[1]
SENT = []


async def _send(player, payload):
    SENT.append(payload)


srv.send = _send

SAVED = {
    "scores": dict(srv.SCORES),
    "scores_dirty": srv._scores_dirty,
    "commissions": srv._commissions,
    "commission_counter": srv._commission_counter,
    "companions": srv.COMPANION_PLAYERS,
    "companions_dirty": srv._companions_dirty,
    "freight": srv.FREIGHT,
    "freight_dirty": srv._freight_dirty,
    "freight_duplicates": getattr(srv, "FREIGHT_DUPLICATE_IDS", 0),
    "guilds": srv.GUILDS,
    "guild_tombstones": srv.GUILD_TOMBSTONES,
    "guild_transfers": srv.GUILD_TRANSFERS,
    "guild_incoming": srv.GUILD_TRANSFER_INCOMING,
    "guild_collisions": getattr(srv, "GUILD_ID_COLLISIONS", 0),
}


def _restore():
    srv.SCORES.clear()
    srv.SCORES.update(SAVED["scores"])
    srv._scores_dirty = SAVED["scores_dirty"]
    srv._commissions = SAVED["commissions"]
    srv._commission_counter = SAVED["commission_counter"]
    srv.COMPANION_PLAYERS = SAVED["companions"]
    srv._companions_dirty = SAVED["companions_dirty"]
    srv.FREIGHT = SAVED["freight"]
    srv._freight_dirty = SAVED["freight_dirty"]
    srv.FREIGHT_DUPLICATE_IDS = SAVED["freight_duplicates"]
    srv.GUILDS = SAVED["guilds"]
    srv.GUILD_TOMBSTONES = SAVED["guild_tombstones"]
    srv.GUILD_TRANSFERS = SAVED["guild_transfers"]
    srv.GUILD_TRANSFER_INCOMING = SAVED["guild_incoming"]
    srv.GUILD_ID_COLLISIONS = SAVED["guild_collisions"]


def _write(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def _commission(cid, **over):
    row = {
        "id": cid,
        "poster": "XpPoster",
        "target": "rat",
        "required_kills": 1,
        "reward_gold": 0,
        "reward_xp": srv.COMMISSION_MAX_XP + 1,
        "escrow": 0,
        "status": "open",
        "created_ts": time.time(),
    }
    row.update(over)
    return row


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


def _guild(gid, name, gold, items):
    row = srv.new_guild_record(gid, name, "Founder", 1.0)
    row["vault_gold"] = gold
    row["vault_items"] = list(items)
    return row


def test_commission_xp_cap(tmp):
    path = os.path.join(tmp, "commissions.json")
    _write(
        path,
        {
            "version": srv.COMMISSIONS_VERSION,
            "commissions": [_commission(1)],
        },
    )
    assert srv.load_commissions(path) == {}
    srv._commissions = {}
    filler = srv.Player(
        ws=None,
        id=9401,
        name="XpFiller",
        logged_in=True,
        hp=20,
        max_hp=20,
        room=srv.GUILD_ROOM,
        gold=10,
        inventory=[],
    )
    srv.record_npc_kill("XpFiller", "Giant Rat")
    xp_before = srv.get_score_entry("XpFiller")["xp"]
    SENT.clear()
    asyncio.run(srv.cmd_commission_fill(filler, {"commission_id": 1}))
    assert srv.get_score_entry("XpFiller")["xp"] == xp_before
    assert any(p.get("type") == "error" for p in SENT), SENT
    print("COMMISSION_XP_CAP_OK")


def test_companion_xp_floor(tmp):
    path = os.path.join(tmp, "companions.json")
    species = sorted(srv.COMPANIONS)[0]
    rec = {
        "species": species,
        "level": 1,
        "hp": 1,
        "xp": -1e300,
        "downed_until": 0.0,
        "acquired_at": 0.0,
    }
    _write(
        path,
        {
            "version": srv.COMPANION_VERSION,
            "players": {"alice": {"companions": [rec], "active": 0}},
        },
    )
    loaded = srv.load_companions(path)
    pet = loaded["alice"]["companions"][0]
    assert pet["xp"] == 0.0, pet
    srv.COMPANION_PLAYERS = loaded
    owner = srv.Player(
        ws=None,
        id=9402,
        name="Alice",
        logged_in=True,
        hp=20,
        max_hp=20,
        room="market",
        gold=10,
        inventory=[],
    )
    srv._companion_award_xp(owner, 1000)
    assert pet["level"] > 1, pet
    print("COMPANION_XP_FLOOR_OK")


def test_freight_duplicate_ids(tmp):
    path = os.path.join(tmp, "freight.json")
    first = _freight_row(1, "FirstPoster", ITEM)
    second = _freight_row(1, "SecondPoster", OTHER)
    _write(
        path,
        {
            "version": srv.FREIGHT_VERSION,
            "contracts": [first, second],
            "stats": {},
        },
    )
    loaded = srv.load_freight(path)
    assert set(loaded) == {1}, loaded
    assert loaded[1]["poster"] == "firstposter", loaded[1]
    assert getattr(srv, "FREIGHT_DUPLICATE_IDS", 0) == 1
    second_entry = srv.get_score_entry("SecondPoster")
    assert OTHER in second_entry.get("item_bank", []), second_entry
    assert second_entry.get("gold_bank", 0) >= 20, second_entry
    banked = second_entry["gold_bank"]
    assert srv.load_freight(path) == loaded
    assert srv.get_score_entry("SecondPoster")["gold_bank"] == banked
    assert getattr(srv, "FREIGHT_DUPLICATE_IDS", 0) == 1
    print("FREIGHT_DUPLICATE_ID_OK")


def test_guild_duplicate_ids(tmp):
    path = os.path.join(tmp, "guilds.json")
    first = _guild(1, "First Guild", 10, [ITEM])
    second = _guild(1, "Second Guild", 30, [OTHER])
    _write(
        path,
        {
            "version": srv.GUILD_VERSION,
            "guilds": {"01": first, "1": second},
            "tombstones": [],
            "transfers": {},
            "transfer_incoming": {},
        },
    )
    loaded, _ = srv.load_guilds(path)
    assert set(loaded) == {1}, loaded
    assert loaded[1]["name"] == "First Guild", loaded[1]
    assert getattr(srv, "GUILD_ID_COLLISIONS", 0) == 1
    entry = srv.get_score_entry("second guild")
    assert entry.get("gold_bank", 0) == 30, entry
    assert OTHER in entry.get("item_bank", []), entry
    banked = entry["gold_bank"]
    assert set(srv.load_guilds(path)[0]) == {1}
    assert srv.get_score_entry("second guild")["gold_bank"] == banked
    assert getattr(srv, "GUILD_ID_COLLISIONS", 0) == 1
    print("GUILD_DUPLICATE_ID_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_commission_xp_cap(tmp)
            test_companion_xp_floor(tmp)
            test_freight_duplicate_ids(tmp)
            test_guild_duplicate_ids(tmp)
    finally:
        _restore()
    print("ALL_NEW_STATE_DEFECTS_OK")


if __name__ == "__main__":
    main()

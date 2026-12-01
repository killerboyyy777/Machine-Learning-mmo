"""Loader bounds and duplicate-id recovery for #1220 through #1223 and #1234, #1237, #1239.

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
    "freight_blocked": srv.FREIGHT_FILE_BLOCKED,
    "guilds_blocked": srv.GUILDS_FILE_BLOCKED,
    "freight_pending": srv._FREIGHT_PENDING_CLEANUP,
    "guilds_pending": srv._GUILDS_PENDING_CLEANUP,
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
    srv.FREIGHT_FILE_BLOCKED = SAVED["freight_blocked"]
    srv.GUILDS_FILE_BLOCKED = SAVED["guilds_blocked"]
    srv._FREIGHT_PENDING_CLEANUP = SAVED["freight_pending"]
    srv._GUILDS_PENDING_CLEANUP = SAVED["guilds_pending"]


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


def _guild(gid, name, gold, items, founder="Founder"):
    row = srv.new_guild_record(gid, name, founder, 1.0)
    row["vault_gold"] = gold
    row["vault_items"] = list(items)
    return row


def _guild_payload(guilds):
    return {
        "version": srv.GUILD_VERSION,
        "guilds": guilds,
        "tombstones": [],
        "transfers": {},
        "transfer_incoming": {},
    }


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
    second = _guild(1, "Second Guild", 30, [OTHER], founder="Alice")
    second["members"] = {
        "alice": {"rank": "member", "joined_ts": 1.0},
        "bob": {"rank": "leader", "joined_ts": 2.0},
    }
    _write(path, _guild_payload({"01": first, "1": second}))
    srv.GUILD_ID_COLLISIONS = 0
    for key in ("bob", "alice", "second guild"):
        srv.SCORES.pop(key, None)
    loaded, _ = srv.load_guilds(path)
    assert set(loaded) == {1}, loaded
    assert loaded[1]["name"] == "First Guild", loaded[1]
    assert getattr(srv, "GUILD_ID_COLLISIONS", 0) == 1
    owner = srv.get_score_entry("bob")
    assert owner.get("gold_bank", 0) == 30, owner
    assert OTHER in owner.get("item_bank", []), owner
    guild_name = srv.get_score_entry("second guild")
    assert guild_name.get("gold_bank", 0) == 0, guild_name
    assert OTHER not in guild_name.get("item_bank", []), guild_name
    assert srv.get_score_entry("alice").get("gold_bank", 0) == 0
    banked = owner["gold_bank"]
    assert set(srv.load_guilds(path)[0]) == {1}
    assert srv.get_score_entry("bob")["gold_bank"] == banked
    assert getattr(srv, "GUILD_ID_COLLISIONS", 0) == 1
    print("GUILD_DUPLICATE_ID_OK")


def test_guild_recovery_owner(tmp):
    record = _guild(5, "Policy Guild", 0, [], founder="Alice")
    assert srv._guild_recovery_owner(record) == "alice"
    record["members"] = {
        "alice": {"rank": "member", "joined_ts": 1.0},
        "bob": {"rank": "leader", "joined_ts": 2.0},
    }
    assert srv._guild_recovery_owner(record) == "bob"
    record["members"] = {}
    assert srv._guild_recovery_owner(record) == "alice"
    print("GUILD_RECOVERY_OWNER_OK")


def test_guild_identical_duplicate_no_double_credit(tmp):
    path = os.path.join(tmp, "guilds.json")
    record = _guild(2, "Twin Guild", 30, [ITEM], founder="Aria")
    _write(path, _guild_payload({"02": record, "2": dict(record)}))
    srv.SCORES.pop("aria", None)
    loaded, _ = srv.load_guilds(path)
    assert set(loaded) == {2}, loaded
    assert loaded[2]["vault_gold"] == 30, loaded[2]
    assert loaded[2]["vault_items"] == [ITEM], loaded[2]
    entry = srv.get_score_entry("aria")
    assert entry.get("gold_bank", 0) == 0, entry
    assert ITEM not in entry.get("item_bank", []), entry
    print("GUILD_IDENTICAL_DUPLICATE_OK")


def test_guild_distinct_duplicate_recovered(tmp):
    path = os.path.join(tmp, "guilds.json")
    first = _guild(3, "Kept Guild", 10, [ITEM], founder="Aria")
    second = _guild(3, "Lost Guild", 30, [OTHER], founder="Aria")
    _write(path, _guild_payload({"03": first, "3": second}))
    srv.SCORES.pop("aria", None)
    loaded, _ = srv.load_guilds(path)
    assert set(loaded) == {3}, loaded
    assert loaded[3]["name"] == "Kept Guild", loaded[3]
    entry = srv.get_score_entry("aria")
    assert entry.get("gold_bank", 0) == 30, entry
    assert OTHER in entry.get("item_bank", []), entry
    assert ITEM not in entry.get("item_bank", []), entry
    banked = entry["gold_bank"]
    assert set(srv.load_guilds(path)[0]) == {3}
    assert srv.get_score_entry("aria")["gold_bank"] == banked
    print("GUILD_DISTINCT_DUPLICATE_OK")


def test_freight_cleanup_failure_blocks_save(tmp):
    path = os.path.join(tmp, "freight.json")
    first = _freight_row(11, "FirstPoster", ITEM)
    second = _freight_row(11, "SecondPoster", OTHER)
    _write(
        path,
        {"version": srv.FREIGHT_VERSION, "contracts": [first, second], "stats": {}},
    )
    srv.FREIGHT_DUPLICATE_IDS = 0
    srv.SCORES.pop("secondposter", None)
    original = srv._save_freight_rows
    srv._save_freight_rows = lambda *args, **kwargs: False
    try:
        loaded = srv.load_freight(path)
        assert set(loaded) == {11}, loaded
        assert srv.FREIGHT_FILE_BLOCKED is True
        srv.FREIGHT = loaded
        assert srv.save_freight(path) is False
        with open(path, encoding="utf-8") as f:
            blob = json.load(f)
        assert len(blob["contracts"]) == 2, blob
        assert srv.get_score_entry("SecondPoster").get("gold_bank", 0) == 0
        assert srv.get_score_entry("SecondPoster").get("item_bank", []) == []
    finally:
        srv._save_freight_rows = original
    assert srv.save_freight(path) is True
    entry = srv.get_score_entry("SecondPoster")
    assert OTHER in entry.get("item_bank", []), entry
    assert entry.get("gold_bank", 0) >= 20, entry
    banked = entry["gold_bank"]
    with open(path, encoding="utf-8") as f:
        blob = json.load(f)
    assert len(blob["contracts"]) == 1, blob
    assert srv.load_freight(path) == loaded
    assert srv.get_score_entry("SecondPoster")["gold_bank"] == banked
    assert srv.FREIGHT_FILE_BLOCKED is False
    print("FREIGHT_CLEANUP_FAILURE_OK")


def test_guild_cleanup_failure_blocks_save(tmp):
    path = os.path.join(tmp, "guilds.json")
    first = _guild(12, "Kept Guild", 10, [ITEM])
    second = _guild(12, "Lost Guild", 30, [OTHER], founder="Alice")
    _write(path, _guild_payload({"012": first, "12": second}))
    srv.SCORES.pop("alice", None)
    original = srv._atomic_json_write
    srv._atomic_json_write = lambda *args, **kwargs: False
    try:
        loaded, _ = srv.load_guilds(path)
        assert set(loaded) == {12}, loaded
        assert srv.GUILDS_FILE_BLOCKED is True
        srv.GUILDS = loaded
        assert srv.save_guilds(path) is False
        with open(path, encoding="utf-8") as f:
            blob = json.load(f)
        assert set(blob["guilds"]) == {"012", "12"}, blob
        assert srv.get_score_entry("alice").get("gold_bank", 0) == 0
        assert srv.get_score_entry("alice").get("item_bank", []) == []
    finally:
        srv._atomic_json_write = original
    assert srv.save_guilds(path) is True
    entry = srv.get_score_entry("alice")
    assert entry.get("gold_bank", 0) == 30, entry
    assert OTHER in entry.get("item_bank", []), entry
    banked = entry["gold_bank"]
    with open(path, encoding="utf-8") as f:
        blob = json.load(f)
    assert set(blob["guilds"]) == {"12"}, blob
    assert set(srv.load_guilds(path)[0]) == {12}
    assert srv.get_score_entry("alice")["gold_bank"] == banked
    assert srv.GUILDS_FILE_BLOCKED is False
    print("GUILD_CLEANUP_FAILURE_OK")


def test_three_way_duplicates_credited_once(tmp):
    freight = os.path.join(tmp, "freight.json")
    first_row = _freight_row(7, "FirstPoster", ITEM)
    second_row = _freight_row(7, "SecondPoster", OTHER)
    _write(
        freight,
        {
            "version": srv.FREIGHT_VERSION,
            "contracts": [first_row, second_row, dict(second_row)],
            "stats": {},
        },
    )
    srv.FREIGHT_DUPLICATE_IDS = 0
    srv.SCORES.pop("secondposter", None)
    loaded = srv.load_freight(freight)
    assert set(loaded) == {7}, loaded
    entry = srv.get_score_entry("SecondPoster")
    assert entry.get("gold_bank", 0) == 20, entry
    assert entry.get("item_bank", []).count(OTHER) == 1, entry
    banked = entry["gold_bank"]
    assert srv.load_freight(freight) == loaded
    assert srv.get_score_entry("SecondPoster")["gold_bank"] == banked

    guilds = os.path.join(tmp, "guilds.json")
    first_guild = _guild(6, "Kept Guild", 10, [ITEM], founder="Aria")
    second_guild = _guild(6, "Lost Guild", 50, [OTHER], founder="Aria")
    _write(
        guilds,
        _guild_payload(
            {"06": first_guild, "6": second_guild, "006": dict(second_guild)}
        ),
    )
    srv.SCORES.pop("aria", None)
    assert set(srv.load_guilds(guilds)[0]) == {6}
    owner = srv.get_score_entry("aria")
    assert owner.get("gold_bank", 0) == 50, owner
    assert owner.get("item_bank", []).count(OTHER) == 1, owner
    banked = owner["gold_bank"]
    assert set(srv.load_guilds(guilds)[0]) == {6}
    assert srv.get_score_entry("aria")["gold_bank"] == banked
    print("THREE_WAY_DUPLICATES_OK")


def test_backup_cleanup_failure_blocks_default_save(tmp):
    freight = os.path.join(tmp, "freight_backup.json")
    first_row = _freight_row(15, "FirstPoster", ITEM)
    second_row = _freight_row(15, "SecondPoster", OTHER)
    _write(
        freight + ".1",
        {
            "version": srv.FREIGHT_VERSION,
            "contracts": [first_row, second_row],
            "stats": {},
        },
    )
    srv.SCORES.pop("secondposter", None)
    original_file = srv.FREIGHT_FILE
    original_writer = srv._save_freight_rows
    srv.FREIGHT_FILE = freight
    try:
        srv._save_freight_rows = lambda *args, **kwargs: False
        try:
            loaded = srv.load_freight(freight)
            assert set(loaded) == {15}, loaded
            assert srv.FREIGHT_FILE_BLOCKED is True
            srv.FREIGHT = loaded
            assert srv.save_freight() is False
        finally:
            srv._save_freight_rows = original_writer
        assert srv.save_freight() is True
        entry = srv.get_score_entry("SecondPoster")
        assert OTHER in entry.get("item_bank", []), entry
        assert srv.FREIGHT_FILE_BLOCKED is False
    finally:
        srv.FREIGHT_FILE = original_file

    guilds = os.path.join(tmp, "guilds_backup.json")
    first_guild = _guild(16, "Kept Guild", 10, [ITEM])
    second_guild = _guild(16, "Lost Guild", 30, [OTHER], founder="Alice")
    _write(guilds + ".1", _guild_payload({"016": first_guild, "16": second_guild}))
    srv.SCORES.pop("alice", None)
    original_file = srv.GUILDS_FILE
    original_writer = srv._atomic_json_write
    srv.GUILDS_FILE = guilds
    try:
        srv._atomic_json_write = lambda *args, **kwargs: False
        try:
            loaded, _ = srv.load_guilds(guilds)
            assert set(loaded) == {16}, loaded
            assert srv.GUILDS_FILE_BLOCKED is True
            srv.GUILDS = loaded
            assert srv.save_guilds() is False
        finally:
            srv._atomic_json_write = original_writer
        assert srv.save_guilds() is True
        entry = srv.get_score_entry("alice")
        assert entry.get("gold_bank", 0) == 30, entry
        assert OTHER in entry.get("item_bank", []), entry
        assert srv.GUILDS_FILE_BLOCKED is False
    finally:
        srv.GUILDS_FILE = original_file
    print("BACKUP_CLEANUP_FAILURE_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_commission_xp_cap(tmp)
            test_companion_xp_floor(tmp)
            test_freight_duplicate_ids(tmp)
            test_guild_duplicate_ids(tmp)
            test_guild_recovery_owner(tmp)
            test_guild_identical_duplicate_no_double_credit(tmp)
            test_guild_distinct_duplicate_recovered(tmp)
            test_freight_cleanup_failure_blocks_save(tmp)
            test_guild_cleanup_failure_blocks_save(tmp)
            test_three_way_duplicates_credited_once(tmp)
            test_backup_cleanup_failure_blocks_default_save(tmp)
    finally:
        _restore()
    print("ALL_NEW_STATE_DEFECTS_OK")


if __name__ == "__main__":
    main()

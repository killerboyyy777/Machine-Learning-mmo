"""Guild loader must reject bad ledger rows, tombstones and vault collections (#1193, #1194, #1206).

Run from the repo root:  python tests/test_guild_loader_defects.py
"""

import json
import os
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
import server as srv  # noqa: E402

INF = "1e9999"
HUGE = 10**400

SAVED = {
    "guilds": srv.GUILDS,
    "tombstones": srv.GUILD_TOMBSTONES,
    "transfers": srv.GUILD_TRANSFERS,
    "incoming": srv.GUILD_TRANSFER_INCOMING,
    "ids": srv._guild_transfer_ids,
    "blocked": srv.GUILDS_FILE_BLOCKED,
    "index": srv.GUILD_BY_MEMBER,
}


def _restore():
    srv.GUILDS = SAVED["guilds"]
    srv.GUILD_TOMBSTONES = SAVED["tombstones"]
    srv.GUILD_TRANSFERS = SAVED["transfers"]
    srv.GUILD_TRANSFER_INCOMING = SAVED["incoming"]
    srv._guild_transfer_ids = SAVED["ids"]
    srv.GUILDS_FILE_BLOCKED = SAVED["blocked"]
    srv.GUILD_BY_MEMBER = SAVED["index"]


def _write(path, payload):
    text = json.dumps(payload).replace('"1e9999"', "1e9999")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _payload(guilds, tombstones=None, incoming=None):
    return {
        "version": srv.GUILD_VERSION,
        "guilds": guilds,
        "tombstones": tombstones or [],
        "transfers": {},
        "transfer_incoming": incoming or {},
    }


def test_infinite_incoming(tmp):
    path = os.path.join(tmp, "guilds.json")
    now = time.time()
    _write(
        path,
        _payload(
            {"1": srv.new_guild_record(1, "Good Guild", "Aria", now)},
            incoming={
                "1": [
                    {"ts": now, "from": 2},
                    {"ts": INF, "from": 3},
                    {"ts": HUGE, "from": 4},
                    {"ts": now, "from": True},
                ]
            },
        ),
    )
    srv.load_guilds(path)
    srv._guild_transfer_incoming_prune(now)
    rows = srv.GUILD_TRANSFER_INCOMING.get(1) or []
    assert len(rows) == 1, rows
    assert rows[0]["from"] == 2, rows
    assert srv._guild_transfer_incoming_count(1, now=now) == 1
    print("GUILD_INCOMING_FINITE_OK")


def test_bad_tombstones(tmp):
    path = os.path.join(tmp, "guilds.json")
    now = time.time()
    stale = now - srv.GUILD_TOMBSTONE_SECONDS - 10
    _write(
        path,
        _payload(
            {},
            tombstones=[
                {"name": "Huge", "name_key": "huge", "disbanded_ts": HUGE},
                {"name": "Infinite", "name_key": "infinite", "disbanded_ts": INF},
                {"name": "Empty", "name_key": "", "disbanded_ts": now},
                {"name": "Old", "name_key": "old", "disbanded_ts": stale},
            ],
        ),
    )
    _, stones = srv.load_guilds(path)
    assert [t["name_key"] for t in stones] == ["old"], stones
    srv.GUILD_TOMBSTONES = list(stones)
    srv._guild_sweep_tombstones(now)
    assert srv.GUILD_TOMBSTONES == [], srv.GUILD_TOMBSTONES
    assert not srv._guild_tombstoned("infinite", now)
    print("GUILD_TOMBSTONES_VALIDATED_OK")


def test_bad_vault_items(tmp):
    path = os.path.join(tmp, "guilds.json")
    guilds = {"1": srv.new_guild_record(1, "Good Guild", "Aria", 1.0)}
    for gid, value in ((2, 7), (3, True), (4, "abc")):
        row = srv.new_guild_record(gid, f"Guild {gid}", "Aria", 1.0)
        row["vault_items"] = value
        guilds[str(gid)] = row
    _write(path, _payload(guilds))
    loaded, _ = srv.load_guilds(path)
    assert set(loaded) == {1, 2, 3, 4}, loaded
    assert loaded[1]["vault_items"] == []
    for gid in (2, 3, 4):
        assert loaded[gid]["vault_items"] == [], loaded[gid]
    print("GUILD_VAULT_ITEMS_LIST_OK")


def test_infinite_audit_seq(tmp):
    path = os.path.join(tmp, "guilds.json")
    now = time.time()
    record = srv.new_guild_record(1, "Good Guild", "Aria", now)
    record["audit"] = [
        {"seq": 2, "ts": now, "actor": "Aria", "action": "invite", "target": "Bob"},
        {
            "seq": float("inf"),
            "ts": now,
            "actor": "Aria",
            "action": "deposit_gold",
            "amount": 5,
        },
    ]
    _write(path, _payload({"1": record}))
    loaded, _ = srv.load_guilds(path)
    rows = loaded[1]["audit"]
    assert [row["seq"] for row in rows] == [2], rows
    srv._guild_audit_line(rows[0])
    written = srv._guild_audit(loaded[1], "Aria", "invite", "Cara")
    assert written["seq"] == 3, written
    assert srv._guild_int(float("inf")) == 0
    print("GUILD_AUDIT_SEQ_VALIDATED_OK")


def test_out_of_range_audit_ts(tmp):
    path = os.path.join(tmp, "guilds.json")
    now = time.time()
    record = srv.new_guild_record(1, "Good Guild", "Aria", now)
    record["audit"] = [
        {"seq": 1, "ts": now, "actor": "Aria", "action": "create"},
        {"seq": 2, "ts": 1e18, "actor": "Aria", "action": "join"},
        {"seq": 3, "ts": -5, "actor": "Aria", "action": "join"},
    ]
    _write(path, _payload({"1": record}))
    loaded, _ = srv.load_guilds(path)
    rows = loaded[1]["audit"]
    assert [row["ts"] for row in rows] == [now, 0.0, 0.0], rows
    for row in rows:
        srv._guild_audit_line(row)
    # A row that bypasses the loader still cannot hide the whole log.
    srv._guild_audit_line({"seq": 4, "ts": 1e18, "actor": "Aria", "action": "join"})
    print("GUILD_AUDIT_TS_VALIDATED_OK")


def test_torn_members_map(tmp):
    path = os.path.join(tmp, "guilds.json")
    record = srv.new_guild_record(1, "Torn Guild", "Aria", 1.0)
    record["vault_gold"] = 75
    record["vault_items"] = ["rusty_sword"]
    record["members"] = None
    _write(path, _payload({"1": record}))
    srv.SCORES.pop("aria", None)
    loaded, _ = srv.load_guilds(path)
    # A memberless guild would keep its vault locked forever, so the row is
    # settled like a duplicate: the vault goes to the founder (#2023).
    assert loaded == {}, loaded
    entry = srv.get_score_entry("Aria")
    assert entry["gold_bank"] == 75, entry
    assert entry["item_bank"] == ["rusty_sword"], entry
    # With no founder to bank to, the row is kept so its vault is not deleted.
    ownerless = srv.new_guild_record(2, "Ownerless", "Ghost", 1.0)
    ownerless["members"] = None
    ownerless["founder"] = ""
    ownerless["vault_gold"] = 5
    _write(path, _payload({"2": ownerless}))
    loaded, _ = srv.load_guilds(path)
    assert 2 in loaded and loaded[2]["vault_gold"] == 5, loaded
    print("GUILD_TORN_MEMBERS_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_infinite_incoming(tmp)
            test_bad_tombstones(tmp)
            test_bad_vault_items(tmp)
            test_infinite_audit_seq(tmp)
            test_out_of_range_audit_ts(tmp)
            test_torn_members_map(tmp)
    finally:
        _restore()
    print("ALL_GUILD_LOADER_DEFECTS_OK")


if __name__ == "__main__":
    main()

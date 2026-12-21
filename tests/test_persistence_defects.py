"""Persistence defects in the #1381-#1399 cluster.

Run from the repo root:  python tests/test_persistence_defects.py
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


def _write(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _corrupt(path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("{corrupt primary")


def _check_torn_scalar(store, decode, payload, corrupt):
    """A wrong-typed scalar retries with a backup and drops without one."""
    primary = json.loads(json.dumps(payload))
    corrupt(primary)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, store)
        _write(path + ".1", payload)
        assert decode(primary, path, path) is srv.durable_state.RETRY, corrupt
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, store)
        result = decode(primary, path, path)
        assert result is not srv.durable_state.RETRY, corrupt


def test_wrong_typed_scalars_retry_backup():
    # A cleaned or defaulted row is a healthy load, so the next save rotates the
    # corrupt primary over the readable .1 (#2418). A wrong-typed scalar now
    # asks for the backup first.
    arena = {
        "version": srv.ARENA_VERSION,
        "ratings": {"Alice": {"name": "Alice", "rating": 1200.0}},
        "history": [],
        "clamps": 0,
    }
    _check_torn_scalar(
        "arena.json",
        srv._decode_arena,
        arena,
        lambda data: data["ratings"]["Alice"].update(rating="x"),
    )
    bank = {"version": srv.BANK_VERSION, "last_interest_ts": 1234.5}
    _check_torn_scalar(
        "bank.json",
        srv._decode_bank,
        bank,
        lambda data: data.update(last_interest_ts="abc"),
    )
    claims = {
        "version": srv.CLAIM_VERSION,
        "seq": 3,
        "claims": [
            {
                "id": 3,
                "sender": "alice",
                "room": "market",
                "kind": "loot",
                "value": "sword",
                "subject": None,
                "ts": 1000.0,
                "cost": 2,
                "nonce": 7,
            }
        ],
    }
    for field, value in (("cost", "x"), ("id", "x"), ("sender", 5)):
        _check_torn_scalar(
            "claims.json",
            srv._decode_claims,
            claims,
            lambda data, field=field, value=value: data["claims"][0].update(
                {field: value}
            ),
        )
    trust = {
        "version": srv.TRUST_VERSION,
        "receivers": {"Alice": {"Bob": {"honest": 3, "total": 4}}},
        "reported": [],
    }
    _check_torn_scalar(
        "trust.json",
        srv._decode_trust,
        trust,
        lambda data: data["receivers"]["Alice"]["Bob"].update(honest="x"),
    )
    now = time.time()
    intel = {
        "version": srv.INTEL_VERSION,
        "seq": 1,
        "observations": [
            {
                "seq": 1,
                "ts": now,
                "guild": 7,
                "observer": "alice",
                "room": "market",
                "kind": "hostile",
                "subject": "rat",
                "value": "alive",
                "confidence": 80,
                "source": "sensor",
                "repeats": 2,
                "first_ts": now,
            }
        ],
    }
    for field, value in (("confidence", "x"), ("observer", 5)):
        _check_torn_scalar(
            "intel.json",
            srv._decode_intel,
            intel,
            lambda data, field=field, value=value: data["observations"][0].update(
                {field: value}
            ),
        )
    companions = {
        "version": srv.COMPANION_VERSION,
        "players": {
            "Alice": {
                "active": 0,
                "updated_at": 100.0,
                "companions": [
                    {
                        "species": "mule",
                        "level": 2,
                        "xp": 10.5,
                        "hp": 10,
                        "acquired_at": 100.0,
                    }
                ],
            }
        },
    }
    for corrupt in (
        lambda data: data["players"]["Alice"]["companions"][0].update(xp="x"),
        lambda data: data["players"]["Alice"]["companions"][0].update(level="x"),
        lambda data: data["players"]["Alice"].update(updated_at="y"),
    ):
        _check_torn_scalar(
            "companions.json", srv._decode_companions, companions, corrupt
        )
    print("PERSIST_TORN_SCALARS_OK")


def test_freight_backup_survives_save_after_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "freight.json")
        backup = {"version": srv.FREIGHT_VERSION, "contracts": [], "stats": {}}
        _write(path, backup)
        saved = (
            srv.FREIGHT_FILE,
            srv.FREIGHT_FILE_BLOCKED,
            srv._FREIGHT_RECOVERED_FROM_BACKUP,
            dict(srv.FREIGHT),
            dict(srv.FREIGHT_STATS),
            srv._freight_counter,
            srv._freight_dirty,
        )
        try:
            srv.FREIGHT_FILE = path
            srv.FREIGHT_FILE_BLOCKED = False
            srv._FREIGHT_RECOVERED_FROM_BACKUP = False
            assert srv.load_freight(path) == {}
            assert srv._FREIGHT_RECOVERED_FROM_BACKUP is False, "healthy primary"
            _write(path + ".1", backup)
            _corrupt(path)
            assert srv.load_freight(path) == {}
            assert srv._FREIGHT_RECOVERED_FROM_BACKUP is True
            srv.FREIGHT.clear()
            real_replace = srv.os.replace

            def fail_replace(src, dst):
                raise OSError("simulated replace failure")

            srv.os.replace = fail_replace
            try:
                assert srv.save_freight(path) is False
            finally:
                srv.os.replace = real_replace
            assert _read(path + ".1") == backup, "backup lost on a failed save"
            assert srv._FREIGHT_RECOVERED_FROM_BACKUP is True
            assert srv.save_freight(path) is True
            assert _read(path + ".1") == backup, "good backup rotated over"
            assert srv._FREIGHT_RECOVERED_FROM_BACKUP is False
            assert srv.save_freight(path) is True
            assert _read(path + ".1")["version"] == srv.FREIGHT_VERSION
        finally:
            (
                srv.FREIGHT_FILE,
                srv.FREIGHT_FILE_BLOCKED,
                srv._FREIGHT_RECOVERED_FROM_BACKUP,
                freight,
                stats,
                srv._freight_counter,
                srv._freight_dirty,
            ) = saved
            srv.FREIGHT.clear()
            srv.FREIGHT.update(freight)
            srv.FREIGHT_STATS.clear()
            srv.FREIGHT_STATS.update(stats)
        print("PERSIST_FREIGHT_BACKUP_OK")


def test_guild_backup_survives_save_after_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "guilds.json")
        backup = {"version": srv.GUILD_VERSION, "guilds": {}, "tombstones": []}
        _write(path + ".1", backup)
        _corrupt(path)
        saved = (
            srv.GUILDS_FILE,
            srv.GUILDS,
            srv.GUILD_TOMBSTONES,
            srv.GUILDS_FILE_BLOCKED,
            srv._GUILDS_RECOVERED_FROM_BACKUP,
            srv.GUILD_TRANSFERS,
            srv.GUILD_TRANSFER_INCOMING,
            srv.GUILD_TRANSFERS_COMPLETED,
            srv.GUILD_TRANSFERS_EXPIRED,
            srv.GUILD_GOLD_TRANSFERRED,
            srv._guild_transfer_ids,
            srv.GUILD_ID_COLLISIONS,
        )
        try:
            srv.GUILDS_FILE = path
            srv.GUILDS_FILE_BLOCKED = False
            srv._GUILDS_RECOVERED_FROM_BACKUP = False
            guilds, tombstones = srv.load_guilds(path)
            assert guilds == {} and tombstones == []
            assert srv._GUILDS_RECOVERED_FROM_BACKUP is True
            srv.GUILDS = {}
            srv.GUILD_TOMBSTONES = []
            assert srv.save_guilds(path) is True
            assert _read(path + ".1") == backup, "good backup rotated over"
            assert srv._GUILDS_RECOVERED_FROM_BACKUP is False
            assert srv.save_guilds(path) is True
            assert _read(path + ".1")["version"] == srv.GUILD_VERSION
        finally:
            (
                srv.GUILDS_FILE,
                srv.GUILDS,
                srv.GUILD_TOMBSTONES,
                srv.GUILDS_FILE_BLOCKED,
                srv._GUILDS_RECOVERED_FROM_BACKUP,
                srv.GUILD_TRANSFERS,
                srv.GUILD_TRANSFER_INCOMING,
                srv.GUILD_TRANSFERS_COMPLETED,
                srv.GUILD_TRANSFERS_EXPIRED,
                srv.GUILD_GOLD_TRANSFERRED,
                srv._guild_transfer_ids,
                srv.GUILD_ID_COLLISIONS,
            ) = saved
        print("PERSIST_GUILD_BACKUP_OK")


def test_intel_backup_survives_save_after_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "intel.json")
        backup = {"version": srv.INTEL_VERSION, "seq": 0, "observations": []}
        _write(path + ".1", backup)
        _corrupt(path)
        saved = (
            srv.INTEL_FILE,
            srv.INTEL_FILE_BLOCKED,
            srv._INTEL_RECOVERED_FROM_BACKUP,
            srv.INTEL_ROWS,
            srv.INTEL_SEQ,
        )
        try:
            srv.INTEL_FILE = path
            srv.INTEL_FILE_BLOCKED = False
            srv._INTEL_RECOVERED_FROM_BACKUP = False
            rows, seq = srv.load_intel(path)
            assert rows == [] and seq == 0
            assert srv._INTEL_RECOVERED_FROM_BACKUP is True
            srv.INTEL_ROWS = rows
            srv.INTEL_SEQ = seq
            assert srv.save_intel(path) is True
            assert _read(path + ".1") == backup, "good backup rotated over"
            assert srv._INTEL_RECOVERED_FROM_BACKUP is False
            assert srv.save_intel(path) is True
            assert _read(path + ".1")["version"] == srv.INTEL_VERSION
        finally:
            (
                srv.INTEL_FILE,
                srv.INTEL_FILE_BLOCKED,
                srv._INTEL_RECOVERED_FROM_BACKUP,
                srv.INTEL_ROWS,
                srv.INTEL_SEQ,
            ) = saved
        print("PERSIST_INTEL_BACKUP_OK")


def test_lineage_rows_stay_bounded():
    with tempfile.TemporaryDirectory() as tmp:
        saved_file = srv.BREED_JOURNAL_FILE
        srv.BREED_JOURNAL_FILE = os.path.join(tmp, "breeding_journal.json")
        try:
            counts = []
            for i in range(40):
                entries = srv._load_breeding_journal()
                entries.append(
                    {
                        "id": f"tx{i:02d}",
                        "state": "done",
                        "created_at": float(i),
                        "sender": f"p{i}",
                        "target": f"p{i - 1}",
                        "child": {"breed_tx": f"tx{i:02d}"},
                    }
                )
                assert srv._write_breeding_journal(entries)
                payload = srv._load_breeding_journal_payload()
                counts.append(len(payload.get("lineage_rows") or []))
            assert max(counts) <= 2, counts
            payload = srv._load_breeding_journal_payload()
            assert payload["lineage"]["breeds"] == 40 - srv.BREED_JOURNAL_MAX_ENTRIES
            shot = srv._companion_lineage_snapshot()
            assert shot["breeds"] == 40, shot
            assert shot["max_depth"] == 40, shot
        finally:
            srv.BREED_JOURNAL_FILE = saved_file
        print("PERSIST_LINEAGE_BOUNDED_OK")


def test_legacy_full_rows_do_not_double_count():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "breeding_journal.json")
        saved_file = srv.BREED_JOURNAL_FILE
        srv.BREED_JOURNAL_FILE = path
        try:
            facts = [
                {"id": "a", "created_at": 1.0, "sender": "one", "target": "two"},
                {"id": "b", "created_at": 2.0, "sender": "two", "target": "three"},
            ]
            summary = srv._new_lineage_summary()
            for fact in facts:
                srv._lineage_apply(summary, fact["sender"], fact["target"])
            _write(
                path,
                {
                    "version": srv.BREED_JOURNAL_VERSION,
                    "entries": [],
                    "lineage": summary,
                    "lineage_rows": facts,
                },
            )
            assert srv._companion_lineage_snapshot()["breeds"] == 2
            assert srv._write_breeding_journal([])
            payload = srv._load_breeding_journal_payload()
            assert payload["lineage"]["breeds"] == 2, payload
            assert payload["lineage_rows"] == [], payload
            assert srv._companion_lineage_snapshot()["breeds"] == 2
        finally:
            srv.BREED_JOURNAL_FILE = saved_file
        print("PERSIST_LEGACY_LINEAGE_OK")


def test_foreign_journal_is_kept_and_blocks_writes():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "breeding_journal.json")
        foreign = {
            "version": srv.BREED_JOURNAL_VERSION + 1,
            "entries": [{"id": "future", "state": "pending"}],
        }
        _write(path, foreign)
        with open(path, "rb") as f:
            raw = f.read()
        saved_file = srv.BREED_JOURNAL_FILE
        saved_blocked = srv.BREED_JOURNAL_FILE_BLOCKED
        srv.BREED_JOURNAL_FILE = path
        srv.BREED_JOURNAL_FILE_BLOCKED = False
        try:
            assert srv._write_breeding_journal([]) is False
            assert srv.BREED_JOURNAL_FILE_BLOCKED is True
            with open(path, "rb") as f:
                assert f.read() == raw
            child = srv._normalize_companion_record(
                {
                    "species": "wolf",
                    "name": "Wolf",
                    "level": 1,
                    "hp": 26,
                    "breed_tx": "foreign_tx",
                }
            )
            assert (
                srv.begin_breeding_journal(
                    "foreign_tx",
                    "alice",
                    "bob",
                    1,
                    1,
                    (0.0, 0.0, 0.0),
                    child,
                    "scores_first",
                )
                is None
            )
            with open(path, "rb") as f:
                assert f.read() == raw
        finally:
            srv.BREED_JOURNAL_FILE = saved_file
            srv.BREED_JOURNAL_FILE_BLOCKED = saved_blocked
        print("PERSIST_FOREIGN_JOURNAL_OK")


class _MapProbe:
    def __init__(self, pid, name, room):
        self.id = pid
        self.name = name
        self.room = room


def test_empty_session_maps_drop_their_keys():
    room = "issue_1383_room"
    probe = _MapProbe(987654, "MapLeakProbe", room)
    srv.add_member(probe)
    assert room in srv.room_members
    assert "mapleakprobe" in srv.players_by_name
    srv.remove_member(probe)
    assert room not in srv.room_members, srv.room_members.get(room)
    assert "mapleakprobe" not in srv.players_by_name
    print("PERSIST_SESSION_MAPS_OK")


def test_deleted_dungeon_drops_instance_keys():
    party = srv.Party(id=987654, leader_id=1, dungeon_id=987654)
    prefix = f"d_{party.dungeon_id}_f"
    srv.dungeons[party.dungeon_id] = object()
    srv.parties[party.id] = party
    srv.ground_gathered[prefix + "1"] = [True]
    srv.room_members[prefix + "1"] = set()
    try:
        srv._delete_party(party)
        assert not [k for k in srv.ground_gathered if k.startswith(prefix)]
        assert not [k for k in srv.room_members if k.startswith(prefix)]
    finally:
        srv.dungeons.pop(party.dungeon_id, None)
        srv.parties.pop(party.id, None)
        srv.ground_gathered.pop(prefix + "1", None)
        srv.room_members.pop(prefix + "1", None)
    print("PERSIST_DUNGEON_KEYS_OK")


class _QuietWS:
    remote_address = ("127.0.0.1", 4499)

    def __init__(self):
        self.closed = asyncio.Event()
        self.probe_pid = None

    def __aiter__(self):
        async def frames():
            yield json.dumps({"cmd": "login", "name": "MapLeakProbe"})
            await asyncio.sleep(0.05)
            self.probe_pid = srv.name_owners.get("mapleakprobe")
            assert self.probe_pid is not None
            srv.LAST_HIT[self.probe_pid] = ("npc", srv.START_ROOM, 1, 10)

        return frames()

    async def send(self, payload):
        pass

    async def close(self):
        self.closed.set()


async def _disconnect_cleanup():
    ws = _QuietWS()
    await asyncio.wait_for(srv.handle_connection(ws), timeout=5)
    assert ws.probe_pid is not None
    assert ws.probe_pid not in srv.LAST_HIT, "LAST_HIT leaked past disconnect"
    assert "mapleakprobe" not in srv.players_by_name
    assert srv.START_ROOM not in srv.room_members
    assert "mapleakprobe" not in srv.name_owners


def test_disconnect_drops_last_hit():
    saved = (
        srv._scores_dirty,
        srv.activity_seq,
        list(srv.command_log),
        srv.track_log.pop("MapLeakProbe", None),
    )
    try:
        asyncio.run(_disconnect_cleanup())
    finally:
        (
            srv._scores_dirty,
            srv.activity_seq,
            command_log,
            track,
        ) = saved
        srv.command_log[:] = command_log
        if track is None:
            srv.track_log.pop("MapLeakProbe", None)
        else:
            srv.track_log["MapLeakProbe"] = track
        srv.SCORES.pop("mapleakprobe", None)
    print("PERSIST_DISCONNECT_LAST_HIT_OK")


class _CarriedLootWS:
    remote_address = ("127.0.0.1", 4501)

    def __init__(self, item):
        self.item = item

    def __aiter__(self):
        async def frames():
            yield json.dumps({"cmd": "login", "name": "CarriedLootProbe"})
            player = next(
                p for p in srv.players.values() if p.name == "CarriedLootProbe"
            )
            player.inventory.append(self.item)
            player.gold = 25

        return frames()

    async def send(self, payload):
        pass

    async def close(self):
        pass


def test_disconnect_banks_carried_items():
    item = sorted(srv.ITEM_DEFS)[0]
    saved = (srv._scores_dirty, srv.activity_seq, list(srv.command_log))
    saved_track = srv.track_log.pop("CarriedLootProbe", None)
    try:
        asyncio.run(
            asyncio.wait_for(srv.handle_connection(_CarriedLootWS(item)), timeout=5)
        )
        entry = srv.SCORES.get("carriedlootprobe", {})
        assert entry.get("gold_bank") == 25, entry
        assert entry.get("item_bank") == [item], entry
    finally:
        (srv._scores_dirty, srv.activity_seq, command_log) = saved
        srv.command_log[:] = command_log
        if saved_track is None:
            srv.track_log.pop("CarriedLootProbe", None)
        else:
            srv.track_log["CarriedLootProbe"] = saved_track
        srv.SCORES.pop("carriedlootprobe", None)
    print("PERSIST_DISCONNECT_BANKS_ITEMS_OK")


class _OneLoginWS:
    remote_address = ("127.0.0.1", 4500)

    def __init__(self, name):
        self.name = name

    def __aiter__(self):
        async def frames():
            yield json.dumps({"cmd": "login", "name": self.name})

        return frames()

    async def send(self, payload):
        pass

    async def close(self):
        pass


async def _login_once(name):
    await asyncio.wait_for(srv.handle_connection(_OneLoginWS(name)), timeout=5)


def test_login_track_log_bounded():
    saved = dict(srv.track_log)
    try:
        srv.track_log.clear()
        # Pre-auth login attempts must not mint permanent tracker keys (#1346).
        for i in range(40):
            name = f"TrackLeak{i}"
            srv.log_command(name, "login", {"cmd": "login", "name": name})
        assert srv.track_log == {}, srv.track_log
        # An authenticated login still reaches the tracker feed, keyed by the
        # case-insensitive identity.
        asyncio.run(_login_once("TrackLoginProbe"))
        per = srv.track_log.get("trackloginprobe", [])
        assert per and per[-1]["cmd"] == "login", per
    finally:
        srv.track_log.clear()
        srv.track_log.update(saved)
        srv.SCORES.pop("trackloginprobe", None)
    print("PERSIST_LOGIN_TRACK_BOUNDED_OK")


def test_banked_item_marks_scores_dirty():
    item = sorted(srv.ITEM_DEFS)[0]
    player = srv.Player(
        ws=None,
        id=987655,
        name="BankDirtyProbe",
        logged_in=True,
        hp=20,
        max_hp=20,
        room="town_square",
        inventory=[item] * srv.INVENTORY_CAP,
    )
    saved_dirty = srv._scores_dirty
    saved_entry = srv.SCORES.pop("bankdirtyprobe", None)
    try:
        srv._scores_dirty = False
        assert srv._deliver_item_or_bank(player, item) is False
        assert srv._scores_dirty is True, "banked item never queued the scores save"
        assert item in srv.get_score_entry("BankDirtyProbe").get("item_bank", [])
    finally:
        srv._scores_dirty = saved_dirty
        srv.SCORES.pop("bankdirtyprobe", None)
        if saved_entry is not None:
            srv.SCORES["bankdirtyprobe"] = saved_entry
    print("PERSIST_BANK_DIRTY_OK")


def _reload_market(path):
    srv.market_orders, srv.market_bids = srv.load_market(path)


def _reload_commissions(path):
    srv._commissions = srv.load_commissions(path)


def _reload_arena(path):
    srv.ARENA_RATINGS, srv.ARENA_HISTORY, srv.ARENA_RATING_CLAMPS = srv.load_arena(path)


def _reload_claims(path):
    srv.CLAIM_ROWS, srv.CLAIM_SEQ = srv.load_claims(path)


def _reload_trust(path):
    srv.TRUST_ROWS = srv.load_trust(path)


def _assert_recovery_keeps_backup(path, backup, recovered_attr, version, load, save):
    _write(path + ".1", backup)
    _corrupt(path)
    setattr(srv, recovered_attr, False)
    load(path)
    recovered = getattr(srv, recovered_attr, False)
    assert save(path) is True
    assert _read(path + ".1") == backup, "good backup rotated over"
    assert recovered is True, "backup not marked recovered"
    assert getattr(srv, recovered_attr) is False
    assert save(path) is True
    assert _read(path + ".1")["version"] == version


def _assert_journal_clean_keeps_backup(path, backup, recovered_attr, load, write):
    _write(path + ".1", backup)
    _corrupt(path)
    setattr(srv, recovered_attr, False)
    load(path)
    assert getattr(srv, recovered_attr) is True, "backup not marked recovered"
    with open(path + ".1", encoding="utf-8") as handle:
        expected = handle.read()
    real_replace = os.replace

    def fail_live_replace(src, dst):
        if dst == path:
            raise OSError("simulated replace failure")
        return real_replace(src, dst)

    os.replace = fail_live_replace
    try:
        assert write() is False
    finally:
        os.replace = real_replace
    with open(path + ".1", encoding="utf-8") as handle:
        assert handle.read() == expected, "journal clean write rotated over the backup"


def test_market_journal_clean_keeps_backup():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "market.json")
        backup = {"version": srv.MARKET_VERSION, "orders": [], "bids": []}
        saved = (
            srv.MARKET_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._MARKET_PENDING_CLEANUP,
            srv._market_dirty,
            srv._MARKET_RECOVERED_FROM_BACKUP,
        )
        try:
            srv.MARKET_FILE = path
            srv.market_orders, srv.market_bids = [], []
            srv._MARKET_PENDING_CLEANUP = None
            srv._market_dirty = False
            _assert_journal_clean_keeps_backup(
                path,
                backup,
                "_MARKET_RECOVERED_FROM_BACKUP",
                _reload_market,
                lambda: srv._save_market_rows(path, [], []),
            )
        finally:
            (
                srv.MARKET_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._MARKET_PENDING_CLEANUP,
                srv._market_dirty,
                srv._MARKET_RECOVERED_FROM_BACKUP,
            ) = saved
        print("PERSIST_MARKET_JOURNAL_BACKUP_OK")


def test_commissions_journal_clean_keeps_backup():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "commissions.json")
        backup = {"version": srv.COMMISSIONS_VERSION, "commissions": []}
        saved = (
            srv.COMMISSIONS_FILE,
            srv._commissions,
            srv._COMMISSIONS_PENDING_CLEANUP,
            srv._commissions_dirty,
            srv._commission_counter,
            srv._COMMISSIONS_RECOVERED_FROM_BACKUP,
        )
        try:
            srv.COMMISSIONS_FILE = path
            srv._commissions = {}
            srv._COMMISSIONS_PENDING_CLEANUP = None
            srv._commissions_dirty = False
            _assert_journal_clean_keeps_backup(
                path,
                backup,
                "_COMMISSIONS_RECOVERED_FROM_BACKUP",
                _reload_commissions,
                lambda: srv._save_commission_rows(path, []),
            )
        finally:
            (
                srv.COMMISSIONS_FILE,
                srv._commissions,
                srv._COMMISSIONS_PENDING_CLEANUP,
                srv._commissions_dirty,
                srv._commission_counter,
                srv._COMMISSIONS_RECOVERED_FROM_BACKUP,
            ) = saved
        print("PERSIST_COMMISSIONS_JOURNAL_BACKUP_OK")


def test_market_backup_survives_save_after_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "market.json")
        backup = {"version": srv.MARKET_VERSION, "orders": [], "bids": []}
        saved = (
            srv.MARKET_FILE,
            srv.market_orders,
            srv.market_bids,
            srv._MARKET_PENDING_CLEANUP,
            srv._market_dirty,
        )
        try:
            srv.MARKET_FILE = path
            srv.market_orders, srv.market_bids = [], []
            srv._MARKET_PENDING_CLEANUP = None
            srv._market_dirty = False
            _assert_recovery_keeps_backup(
                path,
                backup,
                "_MARKET_RECOVERED_FROM_BACKUP",
                srv.MARKET_VERSION,
                _reload_market,
                srv.save_market,
            )
        finally:
            (
                srv.MARKET_FILE,
                srv.market_orders,
                srv.market_bids,
                srv._MARKET_PENDING_CLEANUP,
                srv._market_dirty,
            ) = saved
        print("PERSIST_MARKET_BACKUP_OK")


def test_commissions_backup_survives_save_after_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "commissions.json")
        backup = {"version": srv.COMMISSIONS_VERSION, "commissions": []}
        saved = (
            srv.COMMISSIONS_FILE,
            srv._commissions,
            srv._COMMISSIONS_PENDING_CLEANUP,
            srv._commissions_dirty,
            srv._commission_counter,
        )
        try:
            srv.COMMISSIONS_FILE = path
            srv._commissions = {}
            srv._COMMISSIONS_PENDING_CLEANUP = None
            srv._commissions_dirty = False
            _assert_recovery_keeps_backup(
                path,
                backup,
                "_COMMISSIONS_RECOVERED_FROM_BACKUP",
                srv.COMMISSIONS_VERSION,
                _reload_commissions,
                srv.save_commissions,
            )
        finally:
            (
                srv.COMMISSIONS_FILE,
                srv._commissions,
                srv._COMMISSIONS_PENDING_CLEANUP,
                srv._commissions_dirty,
                srv._commission_counter,
            ) = saved
        print("PERSIST_COMMISSIONS_BACKUP_OK")


def test_arena_backup_survives_save_after_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "arena.json")
        backup = {
            "version": srv.ARENA_VERSION,
            "ratings": {},
            "history": [],
            "clamps": 0,
        }
        saved = (
            srv.ARENA_FILE,
            srv.ARENA_FILE_BLOCKED,
            srv.ARENA_RATINGS,
            srv.ARENA_HISTORY,
            srv.ARENA_RATING_CLAMPS,
            srv._arena_dirty,
        )
        try:
            srv.ARENA_FILE = path
            srv.ARENA_FILE_BLOCKED = False
            srv.ARENA_RATINGS, srv.ARENA_HISTORY, srv.ARENA_RATING_CLAMPS = {}, [], 0
            srv._arena_dirty = False
            _assert_recovery_keeps_backup(
                path,
                backup,
                "_ARENA_RECOVERED_FROM_BACKUP",
                srv.ARENA_VERSION,
                _reload_arena,
                srv.save_arena,
            )
        finally:
            (
                srv.ARENA_FILE,
                srv.ARENA_FILE_BLOCKED,
                srv.ARENA_RATINGS,
                srv.ARENA_HISTORY,
                srv.ARENA_RATING_CLAMPS,
                srv._arena_dirty,
            ) = saved
        print("PERSIST_ARENA_BACKUP_OK")


def test_arena_case_variant_keys():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "arena.json")
        saved = (srv.ARENA_FILE_BLOCKED, srv._ARENA_RECOVERED_FROM_BACKUP)
        try:
            srv.ARENA_FILE_BLOCKED = False
            srv._ARENA_RECOVERED_FROM_BACKUP = False
            _write(
                path,
                {
                    "version": srv.ARENA_VERSION,
                    "ratings": {
                        "Alice": {"name": "Alice", "rating": 1500.0, "matches": 50},
                        "alice": {"name": "alice", "rating": 900.0, "matches": 1},
                    },
                    "history": [],
                    "clamps": 0,
                },
            )
            ratings, _, _ = srv.load_arena(path)
            assert set(ratings) == {"alice"}, ratings
            assert ratings["alice"]["rating"] == 1500.0, ratings
        finally:
            srv.ARENA_FILE_BLOCKED, srv._ARENA_RECOVERED_FROM_BACKUP = saved
        print("PERSIST_ARENA_CASE_VARIANT_OK")


def test_claims_backup_survives_save_after_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "claims.json")
        backup = {"version": srv.CLAIM_VERSION, "seq": 0, "claims": []}
        saved = (srv.CLAIM_FILE, srv.CLAIM_ROWS, srv.CLAIM_SEQ)
        try:
            srv.CLAIM_FILE = path
            srv.CLAIM_ROWS, srv.CLAIM_SEQ = [], 0
            _assert_recovery_keeps_backup(
                path,
                backup,
                "_CLAIMS_RECOVERED_FROM_BACKUP",
                srv.CLAIM_VERSION,
                _reload_claims,
                srv.save_claims,
            )
        finally:
            srv.CLAIM_FILE, srv.CLAIM_ROWS, srv.CLAIM_SEQ = saved
        print("PERSIST_CLAIMS_BACKUP_OK")


def test_trust_backup_survives_save_after_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "trust.json")
        backup = {"version": srv.TRUST_VERSION, "receivers": {}, "reported": []}
        saved = (
            srv.TRUST_FILE,
            srv.TRUST_ROWS,
            set(srv._REPORTED_OUTCOMES),
        )
        try:
            srv.TRUST_FILE = path
            srv.TRUST_ROWS = {}
            srv._REPORTED_OUTCOMES.clear()
            _assert_recovery_keeps_backup(
                path,
                backup,
                "_TRUST_RECOVERED_FROM_BACKUP",
                srv.TRUST_VERSION,
                _reload_trust,
                srv.save_trust,
            )
        finally:
            srv.TRUST_FILE, srv.TRUST_ROWS, reported = saved
            srv._REPORTED_OUTCOMES.clear()
            srv._REPORTED_OUTCOMES.update(reported)
        print("PERSIST_TRUST_BACKUP_OK")


def test_lineage_summary_name_maps_stay_bounded():
    # #2254: the parents and owner_depth maps were keyed by name with no cap.
    summary = srv._new_lineage_summary()
    for i in range(4200):
        srv._lineage_apply(summary, f"p{i}", f"p{i - 1}")
    assert len(summary["parents"]) <= 4096, len(summary["parents"])
    assert len(summary["owner_depth"]) <= 4096, len(summary["owner_depth"])
    raw = {
        "version": srv.LINEAGE_SUMMARY_VERSION,
        "breeds": 1,
        "max_depth": 1,
        "depth": {"1": 1},
        "parents": {f"n{i}": i + 1 for i in range(5000)},
        "owner_depth": {f"n{i}": i + 1 for i in range(5000)},
    }
    clean = srv._normalize_lineage_summary(raw)
    assert len(clean["parents"]) == 4096 and len(clean["owner_depth"]) == 4096
    assert "n4999" in clean["parents"] and "n0" not in clean["parents"], clean
    print("PERSIST_LINEAGE_NAMES_BOUNDED_OK")


def main():
    test_wrong_typed_scalars_retry_backup()
    test_freight_backup_survives_save_after_recovery()
    test_guild_backup_survives_save_after_recovery()
    test_intel_backup_survives_save_after_recovery()
    test_market_backup_survives_save_after_recovery()
    test_market_journal_clean_keeps_backup()
    test_commissions_backup_survives_save_after_recovery()
    test_commissions_journal_clean_keeps_backup()
    test_arena_backup_survives_save_after_recovery()
    test_arena_case_variant_keys()
    test_claims_backup_survives_save_after_recovery()
    test_trust_backup_survives_save_after_recovery()
    test_lineage_rows_stay_bounded()
    test_lineage_summary_name_maps_stay_bounded()
    test_legacy_full_rows_do_not_double_count()
    test_foreign_journal_is_kept_and_blocks_writes()
    test_empty_session_maps_drop_their_keys()
    test_deleted_dungeon_drops_instance_keys()
    test_disconnect_drops_last_hit()
    test_disconnect_banks_carried_items()
    test_login_track_log_bounded()
    test_banked_item_marks_scores_dirty()
    print("ALL_PERSISTENCE_DEFECTS_OK")


if __name__ == "__main__":
    main()

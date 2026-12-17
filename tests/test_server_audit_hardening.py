"""Regression tests for the 1.0 server audit hardening pass.

Run from the repo root:  python tests/test_server_audit_hardening.py

No game server: server is imported and its helpers are driven directly, with
stub sockets for the connection deadline.
"""

import asyncio
import json
import os
import sys
import threading
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
import server as srv  # noqa: E402


class _LockCheckedList(list):
    """A list that fails when touched without its lock held."""

    def __init__(self, items, lock):
        super().__init__(items)
        self.lock = lock

    def _check(self):
        assert self.lock.locked(), "shared activity state touched without its lock"

    def __iter__(self):
        self._check()
        return super().__iter__()

    def append(self, item):
        self._check()
        return super().append(item)

    def __delitem__(self, index):
        self._check()
        return super().__delitem__(index)


def test_track_log_case_insensitive():
    saved = dict(srv.track_log)
    try:
        srv.track_log.clear()
        srv.log_command("MixedCase", "look", {})
        srv.log_command("mixedcase", "inventory", {})
        srv.log_command("MIXEDCASE", "stats", {})
        assert set(srv.track_log) == {"mixedcase"}, srv.track_log
        per = srv.track_log["mixedcase"]
        assert [row["cmd"] for row in per] == ["look", "inventory", "stats"], per
        # The entry keeps the casing the client actually sent.
        assert [row["name"] for row in per] == [
            "MixedCase",
            "mixedcase",
            "MIXEDCASE",
        ], per
        # Reconnecting with a new casing appends to the same bucket.
        srv.log_command("MixedCase", "who", {})
        assert len(srv.track_log["mixedcase"]) == 4, srv.track_log
    finally:
        srv.track_log.clear()
        srv.track_log.update(saved)
    print("TRACK_LOG_CASE_OK")


def test_activity_log_lock():
    saved_subs = srv.activity_subscribers
    saved_log = srv.command_log
    saved_seq = srv.activity_seq
    try:
        srv.activity_subscribers = _LockCheckedList([], srv._activity_subscribers_lock)
        srv.command_log = _LockCheckedList([], srv._command_log_lock)
        srv.log_command("", "look", {})
        assert len(srv.command_log) == 1, srv.command_log
        assert len(srv._activity_snapshot()) == 1
    finally:
        srv.activity_subscribers = saved_subs
        srv.command_log = saved_log
        srv.activity_seq = saved_seq
    print("ACTIVITY_LOCK_OK")


def test_activity_log_hammer():
    saved_log = srv.command_log
    saved_seq = srv.activity_seq
    srv.command_log = _LockCheckedList([], srv._command_log_lock)
    srv.activity_seq = 0
    errors = []
    try:

        def writer():
            try:
                for _ in range(300):
                    srv.log_command("", "look", {})
            except Exception as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        def reader():
            try:
                for _ in range(600):
                    srv._activity_snapshot()
            except Exception as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        threads = [threading.Thread(target=writer) for _ in range(4)]
        threads += [threading.Thread(target=reader) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors, errors
        entries = srv._activity_snapshot()
        assert len(entries) <= srv.ACTIVITY_LOG_SIZE, len(entries)
        seqs = [entry["seq"] for entry in entries]
        assert seqs == sorted(seqs), "activity log lost its order"
        assert len(set(seqs)) == len(seqs), "duplicate activity sequence"
    finally:
        srv.command_log = saved_log
        srv.activity_seq = saved_seq
    print("ACTIVITY_HAMMER_OK")


def test_dronelang_rules_cached():
    rec = {
        "name": "CacheProbe",
        "species": "wolf",
        "hp": 10,
        "max_hp": 20,
        "script": "if (always) { idle };",
    }
    owner = type(
        "Owner",
        (),
        {
            "name": "CacheOwner",
            "hp": 15,
            "max_hp": 20,
            "inventory": [],
            "room": "town_square",
        },
    )()
    calls = []
    real_parse = srv.dronelang_parse

    def counting(script):
        calls.append(script)
        return real_parse(script)

    saved_parse = srv.dronelang_parse
    srv.dronelang_parse = counting
    srv._DRONELANG_RULES.clear()
    try:
        assert asyncio.run(srv.dronelang_tick(owner, rec)) == (True, None)
        assert asyncio.run(srv.dronelang_tick(owner, rec)) == (True, None)
        assert len(calls) == 1, calls
        # A different text is a different cache key.
        rec["script"] = "if (tick_mod(1)) { idle };"
        assert asyncio.run(srv.dronelang_tick(owner, rec)) == (True, None)
        assert len(calls) == 2, calls
        # Setting a script invalidates the parse cached for the old text.
        key = "cacheowner"
        srv.COMPANION_PLAYERS[key] = {
            "companions": [rec],
            "active": 0,
            "updated_at": time.time(),
        }
        sent = []

        async def capture(player, payload):
            sent.append(payload)

        saved_send = srv.send
        srv.send = capture
        try:
            asyncio.run(
                srv.cmd_companion(
                    owner,
                    {"action": "script", "sub": "set", "script": rec["script"]},
                )
            )
        finally:
            srv.send = saved_send
        assert rec["script"] not in srv._DRONELANG_RULES, srv._DRONELANG_RULES
        # Clearing a script drops its cached parse too.
        cleared = rec["script"]
        srv._dronelang_rules(cleared)
        assert cleared in srv._DRONELANG_RULES
        srv.send = capture
        try:
            asyncio.run(srv.cmd_companion(owner, {"action": "script", "sub": "clear"}))
        finally:
            srv.send = saved_send
            srv.COMPANION_PLAYERS.pop(key, None)
        assert rec["script"] == ""
        assert cleared not in srv._DRONELANG_RULES, srv._DRONELANG_RULES
    finally:
        srv.dronelang_parse = saved_parse
        srv._DRONELANG_RULES.clear()
    print("DRONELANG_CACHE_OK")


class _IdleWS:
    """A connected socket that never sends anything."""

    remote_address = ("127.0.0.1", 9911)

    def __init__(self):
        self.closed = False
        self.release = asyncio.Event()

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self.release.wait()
        raise StopAsyncIteration

    async def send(self, payload):
        pass

    async def close(self):
        self.closed = True
        self.release.set()


class _LoginThenIdleWS(_IdleWS):
    """Logs in with the first frame, then stays connected and silent."""

    def __init__(self, name):
        super().__init__()
        self.name = name
        self.sent = False

    async def __anext__(self):
        if not self.sent:
            self.sent = True
            return json.dumps({"cmd": "login", "name": self.name})
        await self.release.wait()
        raise StopAsyncIteration


class _LateCommandWS(_IdleWS):
    """Sends one well-formed command after a delay, then stays silent."""

    def __init__(self, delay):
        super().__init__()
        self.delay = delay
        self.sent = False

    async def __anext__(self):
        if not self.sent:
            self.sent = True
            await asyncio.sleep(self.delay)
            return json.dumps({"cmd": "look"})
        await self.release.wait()
        raise StopAsyncIteration


def test_login_deadline():
    saved = srv.LOGIN_TIMEOUT
    srv.LOGIN_TIMEOUT = 0.1
    try:
        idle = _IdleWS()
        asyncio.run(asyncio.wait_for(srv.handle_connection(idle), timeout=5))
        assert idle.closed, "a connection that never logs in was not closed"
        assert not srv.players, srv.players
        assert not srv._peer_connections, srv._peer_connections

        logged_in = _LoginThenIdleWS("DeadlineProbe")

        async def drive():
            task = asyncio.ensure_future(srv.handle_connection(logged_in))
            await asyncio.sleep(0.3)
            assert not logged_in.closed, "a logged-in session hit the deadline"
            logged_in.release.set()
            await asyncio.wait_for(task, timeout=5)
            assert not srv.players, srv.players

        asyncio.run(drive())

        # A late first command restarts the login window once.
        srv.LOGIN_TIMEOUT = 1.0
        late = _LateCommandWS(0.7)

        async def extension():
            task = asyncio.ensure_future(srv.handle_connection(late))
            await asyncio.sleep(1.1)
            assert not late.closed, "first command did not restart the login window"
            late.release.set()
            await asyncio.wait_for(task, timeout=5)
            assert not srv.players, srv.players

        asyncio.run(extension())
        srv.LOGIN_TIMEOUT = 0.1

        saved_peer = srv.MAX_PEER_CONNECTIONS
        srv.MAX_PEER_CONNECTIONS = 1
        try:

            async def peer_cap():
                first, second = _IdleWS(), _IdleWS()
                task = asyncio.ensure_future(srv.handle_connection(first))
                await asyncio.sleep(0)
                await asyncio.wait_for(srv.handle_connection(second), timeout=5)
                assert second.closed, "a second connection from one peer survived"
                assert not first.closed, "the first connection was refused too"
                await asyncio.wait_for(task, timeout=5)
                assert first.closed
                assert not srv._peer_connections, srv._peer_connections

            asyncio.run(peer_cap())
        finally:
            srv.MAX_PEER_CONNECTIONS = saved_peer
    finally:
        srv.LOGIN_TIMEOUT = saved
        srv.SCORES.pop("deadlineprobe", None)
    print("LOGIN_DEADLINE_OK")


def test_craft_pending_cap():
    entry = {"display_name": "CapProbe"}
    for index in range(srv.CRAFT_PENDING_MAX + 8):
        srv._queue_craft_pending(
            entry, index, "recipe", f"cap_item_{index}", 1, 0, "output", False
        )
    pending = entry["craft_pending"]
    assert len(pending) == srv.CRAFT_PENDING_MAX, len(pending)
    assert len(entry["item_bank"]) == 8, entry["item_bank"]
    # A repeat result folds into its row instead of growing the list, and the
    # fold keeps harvest credit that no single unit could hold alone.
    repeat = pending[0]["result"]
    before = pending[0]["qty"]
    srv._queue_craft_pending(
        entry, 99, "recipe", repeat, 1, 0, "output", True, gathered=3
    )
    assert len(pending) == srv.CRAFT_PENDING_MAX, len(pending)
    assert pending[0]["qty"] == before + 1, pending[0]
    assert pending[0]["gathered"] == 3, pending[0]
    assert len(entry["item_bank"]) == 8, entry["item_bank"]

    # The loader keeps quest-hook results pending and banks the rest with
    # their harvest credit.
    rows = [
        {
            "id": index,
            "result": "banked_item",
            "qty": 2,
            "kind": "output",
            "gathered": 2,
        }
        for index in range(srv.CRAFT_PENDING_MAX + 5)
    ]
    rows.insert(0, {"id": 500, "result": srv.QUEST_CHARM_RESULT, "qty": 1})
    norm = srv._normalize_score_entry(
        {"display_name": "LoadProbe", "craft_pending": rows}
    )
    kept = norm["craft_pending"]
    assert len(kept) == srv.CRAFT_PENDING_MAX, len(kept)
    assert any(row.get("id") == 500 for row in kept), "quest charm was banked"
    assert len(norm["item_bank"]) == 12, norm["item_bank"]
    assert norm["gathered_units"].get("banked_item") == 12, norm["gathered_units"]

    # The writer makes room for a quest-hook result by banking an ordinary row.
    full = {"display_name": "WriteProbe", "craft_pending": [], "item_bank": []}
    for index in range(srv.CRAFT_PENDING_MAX):
        srv._queue_craft_pending(
            full, index, "recipe", f"ordinary_{index}", 1, 0, "output", False
        )
    srv._queue_craft_pending(
        full, 900, "recipe", srv.QUEST_CHARM_RESULT, 1, 0, "output", True
    )
    assert len(full["craft_pending"]) == srv.CRAFT_PENDING_MAX
    assert any(
        row.get("result") == srv.QUEST_CHARM_RESULT for row in full["craft_pending"]
    ), "quest charm did not stay pending"
    assert full["item_bank"], "no ordinary row was banked to make room"
    print("CRAFT_PENDING_CAP_OK")


def test_commission_progress_cap():
    cap = srv.COMMISSION_PROGRESS_CAP
    progress = {f"hunter{index:03d}": index for index in range(cap + 20)}
    srv._prune_commission_progress(progress)
    assert len(progress) == cap, len(progress)
    assert "hunter000" not in progress, "lowest count survived"
    assert progress[f"hunter{cap + 19:03d}"] == cap + 19

    saved = srv._commissions
    try:
        srv._commissions = {
            1: {
                "id": 1,
                "poster": "Poster",
                "target": "rat",
                "status": "open",
                "progress": {f"p{index:03d}": 1 for index in range(cap)},
            }
        }
        srv._attribute_commission_progress("NewHunter", "giant rat")
        prog = srv._commissions[1]["progress"]
        assert len(prog) == cap, len(prog)
        assert prog.get("newhunter") == 1, prog.get("newhunter")
    finally:
        srv._commissions = saved
    print("COMMISSION_PROGRESS_CAP_OK")


def test_help_covers_commands():
    sent = []

    async def capture(player, payload):
        sent.append(payload)

    saved = srv.send
    srv.send = capture
    try:
        asyncio.run(srv.cmd_help(object(), {}))
    finally:
        srv.send = saved
    text = sent[0]["text"]
    commands = text.split("Recipes:", 1)[0]
    verbs = {token.split("[", 1)[0] for token in commands.split()}
    missing = [
        name
        for name, spec in srv.COMMANDS.items()
        if spec.game is not None and not name.startswith("gm_") and name not in verbs
    ]
    assert not missing, missing
    guild = commands.split("guild [", 1)[1].split("]", 1)[0].split("|")
    assert tuple(guild) == tuple(action for action, _ in srv.GUILD_ACTIONS), guild
    assert "permissions" in guild, "a documented guild action went missing"
    print("HELP_COVERS_COMMANDS_OK")


def main():
    test_track_log_case_insensitive()
    test_activity_log_lock()
    test_activity_log_hammer()
    test_dronelang_rules_cached()
    test_login_deadline()
    test_craft_pending_cap()
    test_commission_progress_cap()
    test_help_covers_commands()
    print("SERVER_AUDIT_HARDENING_OK")


if __name__ == "__main__":
    main()

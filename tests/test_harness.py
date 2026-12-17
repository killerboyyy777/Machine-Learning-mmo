"""Offline MCP harness test: fake game server + real stdio subprocess."""

import asyncio
import collections
import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import websockets

REPO = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(REPO))

import harness.bridge as bridge_module  # noqa: E402
import harness.mcp_stdio as mcp_stdio  # noqa: E402
import harness.__main__ as main_module  # noqa: E402
from harness.__main__ import _parser, _run, _validate_url  # noqa: E402
from harness.bridge import (  # noqa: E402
    DRAIN_FRAME_LIMIT,
    RECONNECT_ATTEMPTS,
    BacklogError,
    BridgeError,
    GameBridge,
    LoginError,
)
from harness.mcp_stdio import McpServer, RpcError  # noqa: E402

DEEP_NESTING = 200000


def deep_json_frame():
    return '{"nested":' + '{"a":' * DEEP_NESTING + "0" + "}" * (DEEP_NESTING + 1)


def room_view(room_id):
    name = "Town Square" if room_id == "town_square" else "Old Shop"
    exits = (
        {"west": "old_shop"} if room_id == "town_square" else {"east": "town_square"}
    )
    return {
        "type": "room",
        "id": room_id,
        "name": name,
        "description": "A test room.",
        "exits": exits,
        "npcs": [],
        "items": [],
        "gold": 0,
        "players": [],
        "is_dungeon": False,
        "dungeon_floor": 0,
        "party_size": 1,
        "shelter": True,
        "wild": False,
    }


def stats_view():
    return {
        "type": "stats",
        "hp": 20,
        "max_hp": 20,
        "gold": 10,
        "level": 1,
        "pack": 0,
        "pack_max": 20,
        "party_size": 1,
    }


async def test_bridge_recursion_frame():
    class FakeWS:
        def __init__(self):
            self.frames = [
                deep_json_frame().encode(),
                b'{"type": "stats", "hp": 20}',
            ]

        async def recv(self):
            return self.frames.pop(0)

    bridge = GameBridge("ws://127.0.0.1:1", "BadFrame")
    bridge._ws = FakeWS()
    assert await bridge._recv_frame(1) is None
    assert await bridge._recv_frame(1) == {"type": "stats", "hp": 20}
    print("HARNESS_BRIDGE_RECURSION_OK")


class FakeQueueWS:
    """Socket whose recv blocks only while the frame queue is empty."""

    def __init__(self, frames=()):
        self.frames = collections.deque(frames)
        self.sent = []
        self._wake = asyncio.Event()

    def push(self, frame):
        self.frames.append(json.dumps(frame).encode())
        self._wake.set()

    async def recv(self):
        while not self.frames:
            self._wake.clear()
            await self._wake.wait()
        return self.frames.popleft()

    async def send(self, raw):
        msg = json.loads(raw)
        self.sent.append(msg)
        if msg.get("cmd") == "move":
            self.push({"type": "room", "id": "fresh"})
            self.push(stats_view())
        elif msg.get("cmd") == "attack":
            # A landed hit may answer with combat text alone; a no-op with a
            # message only (#1771).
            if msg.get("target") == "noop":
                self.push({"type": "message", "text": "nothing to hit"})
            else:
                self.push({"type": "combat", "text": "You hit the rat for 2."})
        elif msg.get("cmd") in ("rest", "heal", "use"):
            # A successful no-op answers with a message only (#1340).
            self.push({"type": "message", "text": "no-op"})


async def test_bridge_backlog():
    stale = json.dumps({"type": "room", "id": "stale"}).encode()
    for count in (1, 100, 150):
        ws = FakeQueueWS([stale] * count)
        bridge = GameBridge("ws://127.0.0.1:1", "BacklogTest", command_timeout=2.0)
        bridge._ws = ws
        result = await asyncio.wait_for(
            bridge.command("move", {"dir": "west"}, expect=("room",)), 5
        )
        assert result["ok"] is True, result
        assert result["state"]["room"] == "fresh", result
        assert ws.sent == [{"cmd": "move", "dir": "west"}], ws.sent

    ws = FakeQueueWS([stale] * (DRAIN_FRAME_LIMIT + 1))
    bridge = GameBridge("ws://127.0.0.1:1", "BacklogTest", command_timeout=2.0)
    bridge._ws = ws
    result = await asyncio.wait_for(
        bridge.command("move", {"dir": "west"}, expect=("room",)), 5
    )
    assert result["ok"] is False, result
    assert "backlog" in result["error"].lower(), result
    assert ws.sent == [], ws.sent

    ws = FakeQueueWS([stale] * (DRAIN_FRAME_LIMIT + 1))
    bridge = GameBridge("ws://127.0.0.1:1", "BacklogTest")
    bridge._ws = ws
    try:
        await asyncio.wait_for(bridge._drain(), 5)
    except BacklogError as exc:
        assert "backlog" in str(exc).lower(), exc
    else:
        raise AssertionError("expected BacklogError from _drain")
    print("HARNESS_BRIDGE_BACKLOG_OK")


async def test_bridge_reconnect():
    generations = []
    logins = []
    commands = []

    async def handler(ws):
        generation = len(generations)
        generations.append(generation)
        async for raw in ws:
            msg = json.loads(raw)
            cmd = msg.get("cmd")
            if cmd == "login":
                logins.append((generation, msg))
                await ws.send(json.dumps({"type": "welcome", "protocol_version": 2}))
                await ws.send(json.dumps(room_view(f"room_{generation}")))
                await ws.send(json.dumps(stats_view()))
            elif cmd == "buy":
                commands.append((generation, cmd))
                await ws.close()
                return
            elif cmd == "move":
                commands.append((generation, cmd))
                await ws.send(json.dumps(room_view(f"moved_{generation}")))
                await ws.send(json.dumps(stats_view()))
            else:
                await ws.send(json.dumps({"type": "error", "text": "unknown command"}))

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    bridge = GameBridge(
        f"ws://127.0.0.1:{port}",
        "HarnessTest",
        token="owner-token",
        connect_timeout=1.0,
        command_timeout=1.0,
        move_timeout=1.0,
    )
    try:
        await asyncio.wait_for(bridge.connect(), 5)
        assert bridge.cache["room"]["id"] == "room_0", bridge.cache

        lost = await asyncio.wait_for(
            bridge.command("buy", {"item": "potion"}, expect=("room",)), 5
        )
        assert lost["ok"] is False, lost
        assert "indeterminate" in lost["error"], lost
        assert bridge._ws is None
        assert commands == [(0, "buy")], commands

        moved = await asyncio.wait_for(
            bridge.command("move", {"dir": "west"}, expect=("room",)), 5
        )
        assert moved["ok"] is True, moved
        assert moved["state"]["room"] == "moved_1", moved
        assert generations == [0, 1], generations
        assert [msg.get("token") for _, msg in logins] == ["owner-token"] * 2, logins
        assert commands == [(0, "buy"), (1, "move")], commands
    finally:
        await bridge.close()
        server.close()
        await server.wait_closed()
    print("HARNESS_BRIDGE_RECONNECT_OK")


async def test_bridge_login_rejected():
    async def handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("cmd") == "login":
                await ws.send(json.dumps({"type": "error", "text": "bad token"}))

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    bridge = GameBridge(
        f"ws://127.0.0.1:{port}", "HarnessTest", token="bad", connect_timeout=1.0
    )
    try:
        try:
            await asyncio.wait_for(bridge._reconnect(), 5)
        except LoginError as exc:
            assert "login rejected" in str(exc), exc
            assert "bad token" in str(exc), exc
        else:
            raise AssertionError("expected LoginError")
        assert bridge._ws is None
    finally:
        await bridge.close()
        server.close()
        await server.wait_closed()
    print("HARNESS_BRIDGE_LOGIN_REJECTED_OK")


async def test_bridge_reconnect_bounded():
    attempts = []

    async def fake_connect(*args, **kwargs):
        attempts.append(1)
        raise OSError("server down")

    bridge = GameBridge("ws://127.0.0.1:1", "HarnessTest", connect_timeout=0.01)
    with patch.object(bridge_module.websockets, "connect", fake_connect):
        try:
            await asyncio.wait_for(bridge._reconnect(), 5)
        except BridgeError as exc:
            assert "reconnect failed" in str(exc), exc
        else:
            raise AssertionError("expected reconnect failure")
    assert len(attempts) == RECONNECT_ATTEMPTS, attempts
    print("HARNESS_BRIDGE_RECONNECT_BOUNDED_OK")


async def test_bridge_keeps_issued_token():
    """#1337: the token issued on welcome must be reused by the reconnect."""
    issued = "issued-token-1"
    logins = []

    async def handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            cmd = msg.get("cmd")
            if cmd == "look":
                await ws.send(json.dumps(room_view("room_0")))
                await ws.send(json.dumps(stats_view()))
                continue
            if cmd != "login":
                continue
            logins.append(dict(msg))
            if len(logins) > 1 and msg.get("token") != issued:
                await ws.send(
                    json.dumps({"type": "error", "text": "protected by a token"})
                )
                continue
            welcome = {"type": "welcome", "protocol_version": 2}
            if len(logins) == 1:
                welcome["auth_token"] = issued
            await ws.send(json.dumps(welcome))
            await ws.send(json.dumps(room_view("room_0")))
            await ws.send(json.dumps(stats_view()))

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    bridge = GameBridge(f"ws://127.0.0.1:{port}", "HarnessTest", connect_timeout=1.0)
    try:
        await asyncio.wait_for(bridge.connect(), 5)
        assert bridge._token == issued, bridge._token
        assert bridge.issued_token == issued, bridge.issued_token
        await bridge.close()
        await asyncio.wait_for(bridge.connect(), 5)
        assert logins[1]["token"] == issued, logins
        looked = await asyncio.wait_for(bridge.command("look", expect=("room",)), 5)
        assert looked["ok"] is True, looked
    finally:
        await bridge.close()
        server.close()
        await server.wait_closed()
    print("HARNESS_BRIDGE_ISSUED_TOKEN_OK")


def test_bridge_protocol_version_is_shared():
    """#1504/#1545: one wire version, in the leaf module the bridge imports."""
    import protocol
    import server as srv

    assert bridge_module.PROTOCOL_VERSION == srv.PROTOCOL_VERSION
    assert bridge_module.PROTOCOL_VERSION == protocol.PROTOCOL_VERSION
    print("HARNESS_BRIDGE_PROTOCOL_SHARED_OK")


def test_bridge_import_has_no_server_side_effects():
    """#1545: importing the bridge must not import server or touch DATA_DIR."""
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "data")
        os.makedirs(data)
        commissions = os.path.join(data, "commissions.json")
        with open(commissions, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": 1,
                    "commissions": [
                        {
                            "id": 1,
                            "poster": "Poster",
                            "target": "rat",
                            "required_kills": 0,
                            "reward_gold": 10,
                            "reward_xp": 5,
                            "escrow": 10,
                            "status": "open",
                            "created_ts": 1000,
                        }
                    ],
                },
                f,
            )
        with open(commissions, "rb") as f:
            before = f.read()
        probe = (
            "import sys\n"
            f"sys.path.insert(0, {str(REPO)!r})\n"
            "import harness.bridge\n"
            "print(int('server' in sys.modules))\n"
        )
        env = dict(os.environ)
        env["TEXTMMO_DATA_DIR"] = data
        out = subprocess.run(
            [sys.executable, "-c", probe],
            env=env,
            capture_output=True,
            text=True,
        )
        assert out.returncode == 0, out.stdout + out.stderr
        assert out.stdout.strip().splitlines()[-1] == "0", out.stdout
        with open(commissions, "rb") as f:
            assert f.read() == before, "bridge import ran server recovery in DATA_DIR"
    print("HARNESS_BRIDGE_NO_SERVER_SIDE_EFFECTS_OK")


async def test_bridge_protocol_mismatch_warns():
    """#1504: a protocol mismatch warns; it never refuses the login."""
    cases = [
        # An old server may omit the version: no warning.
        ({"type": "welcome"}, None),
        (
            {"type": "welcome", "protocol_version": bridge_module.PROTOCOL_VERSION + 1},
            "this client speaks",
        ),
        (
            {
                "type": "welcome",
                "protocol_version": bridge_module.PROTOCOL_VERSION + 1,
                "version_mismatch": "Server speaks protocol 3; you sent 2.",
            },
            "you sent 2",
        ),
    ]
    frames = [frame for frame, _ in cases]

    async def handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("cmd") == "login" and frames:
                await ws.send(json.dumps(frames.pop(0)))
                await ws.send(json.dumps(room_view("town_square")))
                await ws.send(json.dumps(stats_view()))

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        for _, expected in cases:
            bridge = GameBridge(
                f"ws://127.0.0.1:{port}", "HarnessTest", connect_timeout=1.0
            )
            err = io.StringIO()
            try:
                with contextlib.redirect_stderr(err):
                    await asyncio.wait_for(bridge.connect(), 5)
                assert bridge.cache["room"]["id"] == "town_square", bridge.cache
                if expected is None:
                    assert err.getvalue() == "", err.getvalue()
                else:
                    assert expected in err.getvalue(), err.getvalue()
            finally:
                await bridge.close()
    finally:
        server.close()
        await server.wait_closed()
    print("HARNESS_BRIDGE_MISMATCH_WARNS_OK")


async def test_run_reports_issued_token_on_failed_login():
    """#1337/#1621: an issued token goes to a 0600 file, never to the log."""

    async def handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("cmd") == "login":
                await ws.send(
                    json.dumps(
                        {
                            "type": "welcome",
                            "protocol_version": 2,
                            "auth_token": "tok-before-failure",
                        }
                    )
                )
                await ws.close()

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    assert (
        _parser()
        .parse_args(["--name", "HarnessTest", "--token-file", "tok"])
        .token_file
        == "tok"
    )
    args = SimpleNamespace(
        url=f"ws://127.0.0.1:{port}",
        name="HarnessTest",
        connect_timeout=1.0,
        token_file=None,
    )
    try:
        with tempfile.TemporaryDirectory() as tmp:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = await _run(args, None)
            assert code == 2, code
            assert "tok-before-failure" not in err.getvalue(), err.getvalue()
            assert "issued a login token" in err.getvalue(), err.getvalue()

            # A looser pre-existing destination ends up 0600.
            token_path = os.path.join(tmp, "issued.token")
            with open(token_path, "w", encoding="utf-8") as fh:
                fh.write("stale")
            if os.name != "nt":
                os.chmod(token_path, 0o644)
            args.token_file = token_path
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = await _run(args, None)
            assert code == 2, code
            assert "tok-before-failure" not in err.getvalue(), err.getvalue()
            assert "saved it to" in err.getvalue(), err.getvalue()
            with open(token_path, encoding="utf-8") as fh:
                assert fh.read().strip() == "tok-before-failure"
            if os.name != "nt":
                assert stat.S_IMODE(os.stat(token_path).st_mode) == 0o600

            # An unwritable token path is reported and does not hide the login
            # error or skip the close.
            blocker = os.path.join(tmp, "blocker")
            with open(blocker, "w", encoding="utf-8") as fh:
                fh.write("x")
            args.token_file = os.path.join(blocker, "token")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = await _run(args, None)
            assert code == 2, code
            assert (
                "could not save the issued login token" in err.getvalue()
            ), err.getvalue()
            assert "login failed" in err.getvalue(), err.getvalue()
            assert "tok-before-failure" not in err.getvalue(), err.getvalue()
    finally:
        server.close()
        await server.wait_closed()
    print("HARNESS_ISSUED_TOKEN_FAILURE_OK")


async def test_bridge_reconnect_waits_for_fresh_state():
    """#1338: a reconnect must not complete on the previous login's cache."""
    generations = []
    welcome_sent = asyncio.Event()
    release = asyncio.Event()

    async def handler(ws):
        generation = len(generations)
        generations.append(generation)
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("cmd") != "login":
                continue
            await ws.send(json.dumps({"type": "welcome", "protocol_version": 2}))
            if generation:
                welcome_sent.set()
                await release.wait()
            await ws.send(json.dumps(room_view(f"room_{generation}")))
            await ws.send(json.dumps(stats_view()))

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    bridge = GameBridge(f"ws://127.0.0.1:{port}", "HarnessTest", connect_timeout=2.0)
    try:
        await asyncio.wait_for(bridge.connect(), 5)
        assert bridge.cache["room"]["id"] == "room_0", bridge.cache
        await bridge.close()
        reconnect = asyncio.create_task(bridge.connect())
        await asyncio.wait_for(welcome_sent.wait(), 5)
        await asyncio.sleep(0.05)
        assert not reconnect.done(), "reconnect returned on the stale cache"
        release.set()
        await asyncio.wait_for(reconnect, 5)
        assert bridge.cache["room"]["id"] == "room_1", bridge.cache
    finally:
        release.set()
        await bridge.close()
        server.close()
        await server.wait_closed()
    print("HARNESS_BRIDGE_FRESH_CACHE_OK")


class _FakeStdin:
    """Text stdin over a byte stream, like a locale-decoded console."""

    def __init__(self, data, encoding, errors):
        self.buffer = io.BytesIO(data)
        self._text = io.TextIOWrapper(
            io.BytesIO(data), encoding=encoding, errors=errors
        )

    def readline(self):
        return self._text.readline()


class _RecordingBridge:
    def __init__(self):
        self.calls = []

    async def command(self, cmd, params=None, *, expect):
        self.calls.append((cmd, params))
        return {
            "ok": True,
            "command": cmd,
            "events": [],
            "state": {},
            "error": None,
            "truncated": False,
        }

    def summary(self):
        return {}


async def test_mcp_stdio_reads_utf8():
    """#1339: stdio input is UTF-8 whatever the locale code page is."""
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "game_take", "arguments": {"item": "Caf\u00e9"}},
    }
    payload = (json.dumps(request, ensure_ascii=False) + "\n").encode(
        "utf-8"
    ) + b"\xff\xfe\n"
    for encoding, errors in (("cp1252", "surrogateescape"), ("utf-8", "strict")):
        bridge = _RecordingBridge()
        saved_in, saved_out = sys.stdin, sys.stdout
        sys.stdin = _FakeStdin(payload, encoding, errors)
        sys.stdout = io.StringIO()
        try:
            await McpServer(bridge).serve()
            replies = [json.loads(line) for line in sys.stdout.getvalue().splitlines()]
        finally:
            sys.stdin, sys.stdout = saved_in, saved_out
        assert bridge.calls == [("take", {"item": "Caf\u00e9"})], (
            encoding,
            bridge.calls,
        )
        assert replies[0]["result"]["isError"] is False, (encoding, replies)
        assert replies[1]["error"]["code"] == -32700, (encoding, replies)
    print("HARNESS_STDIO_UTF8_OK")


async def test_mcp_noop_message_settles():
    """#1340: a message-only no-op reply must settle, not time out."""
    bridge = GameBridge("ws://127.0.0.1:1", "NoOpTest", command_timeout=0.5)
    bridge._ws = FakeQueueWS()
    server = McpServer(bridge)
    for name, arguments in (
        ("game_rest", {}),
        ("game_heal", {}),
        ("game_use", {"item": "potion"}),
    ):
        result = await server._tools_call({"name": name, "arguments": arguments})
        assert result["isError"] is False, (name, result)
    print("HARNESS_MCP_NOOP_OK")


async def test_mcp_attack_combat_settles():
    """#1771: an attack answered by combat or a message alone must settle."""
    bridge = GameBridge("ws://127.0.0.1:1", "CombatTest", command_timeout=0.5)
    bridge._ws = FakeQueueWS()
    server = McpServer(bridge)
    for target, kind in (("rat", "combat"), ("noop", "message")):
        result = await server._tools_call(
            {"name": "game_attack", "arguments": {"target": target}}
        )
        assert result["isError"] is False, (target, result)
        payload = json.loads(result["content"][0]["text"])
        assert any(row["type"] == kind for row in payload["events"]), payload
    print("HARNESS_MCP_ATTACK_SETTLES_OK")


class _ReplyWS(FakeQueueWS):
    """Queue socket that answers every command with prepared frames."""

    def __init__(self, replies):
        super().__init__()
        self.replies = replies

    async def send(self, raw):
        self.sent.append(json.loads(raw))
        for frame in self.replies:
            self.push(frame)


async def test_mcp_error_envelopes():
    """#2285: unknown tool, unknown target and unexpected frame are structured."""
    server = McpServer(bridge=None)
    reply = await server._handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "game_nope", "arguments": {}},
        }
    )
    assert reply["error"]["code"] == -32602, reply
    assert reply["error"]["message"] == "unknown tool: game_nope", reply
    assert reply["error"]["data"] == {
        "code": "unknown_tool",
        "message": "unknown tool: game_nope",
        "tool": "game_nope",
        "action": None,
        "retryable": False,
    }, reply

    bridge = GameBridge("ws://127.0.0.1:1", "EnvelopeTest", command_timeout=0.3)
    bridge._ws = _ReplyWS([{"type": "error", "text": "No 'rat' here to attack."}])
    result = await McpServer(bridge)._tools_call(
        {"name": "game_attack", "arguments": {"target": "rat"}}
    )
    payload = json.loads(result["content"][0]["text"])
    assert result["isError"] is True, payload
    assert payload["error"] == "No 'rat' here to attack.", payload
    assert payload["error_detail"] == {
        "code": "unknown_target",
        "message": "No 'rat' here to attack.",
        "tool": "game_attack",
        "action": "attack",
        "retryable": False,
    }, payload

    bridge = GameBridge("ws://127.0.0.1:1", "EnvelopeTest", command_timeout=0.3)
    bridge._ws = _ReplyWS([{"type": "message", "text": "still here"}])
    result = await McpServer(bridge)._tools_call({"name": "game_look"})
    payload = json.loads(result["content"][0]["text"])
    assert result["isError"] is True, payload
    assert payload["error_detail"] == {
        "code": "unexpected_frame",
        "message": payload["error"],
        "tool": "game_look",
        "action": "look",
        "retryable": True,
    }, payload

    bridge = GameBridge("ws://127.0.0.1:1", "EnvelopeTest", command_timeout=0.3)
    bridge._ws = _ReplyWS([{"type": "error", "text": ""}])
    result = await McpServer(bridge)._tools_call({"name": "game_look"})
    payload = json.loads(result["content"][0]["text"])
    assert payload["error"], payload
    assert payload["error_detail"]["message"] == payload["error"], payload
    print("HARNESS_MCP_ERROR_ENVELOPE_OK")


async def test_mcp_stdio_batch_and_resource_errors():
    """#1342/#1343/#1618: batch gating and the missing-resource error code."""
    server = McpServer(bridge=None)
    batch = [{"jsonrpc": "2.0", "id": 1, "method": "ping"}]
    refused = await server._handle(batch)
    assert refused == {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": -32600, "message": "invalid request"},
    }, refused
    await server._handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }
    )
    refused = await server._handle(batch)
    assert refused["error"]["code"] == -32600, refused
    await server._handle(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
    )
    single = await server._handle(batch)
    assert single == [{"jsonrpc": "2.0", "id": 1, "result": {}}], single
    mixed = await server._handle(
        [
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        ]
    )
    assert mixed == [{"jsonrpc": "2.0", "id": 2, "result": {}}], mixed
    assert await server._handle([{"jsonrpc": "2.0", "method": "noop"}]) is None
    empty = await server._handle([])
    assert empty["error"]["code"] == -32600, empty

    # #1624: only string, number or null ids are valid JSON-RPC ids.
    # #1721: a float id that overflowed to infinity is not JSON either.
    for bad_id in ({"nested": True}, [1], True, float("inf"), float("nan")):
        reply = await server._handle({"jsonrpc": "2.0", "id": bad_id, "method": "ping"})
        assert reply == {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "invalid request"},
        }, (bad_id, reply)
    for good_id in ("text", 3, 3.5, None):
        reply = await server._handle(
            {"jsonrpc": "2.0", "id": good_id, "method": "ping"}
        )
        assert reply == {"jsonrpc": "2.0", "id": good_id, "result": {}}, (
            good_id,
            reply,
        )

    # A malformed Request without an id is answered with id null; only a
    # valid notification is silent (#1514).
    for bad in (
        {"jsonrpc": "1.0", "method": "ping"},
        {"jsonrpc": "2.0", "method": 1, "params": "bar"},
        {"jsonrpc": "2.0"},
    ):
        reply = await server._handle(bad)
        assert reply == {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "invalid request"},
        }, (bad, reply)
    assert await server._handle({"jsonrpc": "2.0", "method": "ping"}) is None

    for params, code in (({"uri": "game://missing"}, -32002), ({}, -32602)):
        try:
            server._resources_read(params)
        except RpcError as exc:
            assert exc.code == code, (params, exc.code)
        else:
            raise AssertionError(f"expected RpcError for {params}")
    print("HARNESS_MCP_BATCH_RESOURCE_OK")


async def _stdio_replies(stdin, cap):
    saved_in, saved_out = sys.stdin, sys.stdout
    sys.stdin, sys.stdout = stdin, io.StringIO()
    try:
        with patch.object(mcp_stdio, "MAX_LINE_BYTES", cap):
            await McpServer(None).serve()
        return [json.loads(line) for line in sys.stdout.getvalue().splitlines()]
    finally:
        sys.stdin, sys.stdout = saved_in, saved_out


def _pipe_stdin(payload):
    read_fd, write_fd = os.pipe()
    os.write(write_fd, payload)
    os.close(write_fd)
    return SimpleNamespace(buffer=os.fdopen(read_fd, "rb"))


async def test_mcp_stdio_caps_stdin_line():
    """#1625: an oversized stdin line is dropped and answered -32700."""
    valid = {"jsonrpc": "2.0", "id": 7, "method": "ping"}
    payload = b"x" * 128 + b"\n" + (json.dumps(valid) + "\n").encode()

    for stdin in (_FakeStdin(payload, "utf-8", "strict"), _pipe_stdin(payload)):
        got = await _stdio_replies(stdin, 64)
        stdin.buffer.close()
        assert got == [
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "parse error"},
            },
            {"jsonrpc": "2.0", "id": 7, "result": {}},
        ], got
    print("HARNESS_STDIO_LINE_CAP_OK")


async def test_mcp_stdio_line_cap_parity():
    """#1773: both stdin paths agree at, and one past, the cap."""
    valid = {"jsonrpc": "2.0", "id": 7, "method": "ping"}
    line = json.dumps(valid).encode()
    assert len(line) < 64, len(line)
    parse_error = {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": -32700, "message": "parse error"},
    }
    cases = (
        (
            line + b" " * (64 - len(line)) + b"\n",
            [{"jsonrpc": "2.0", "id": 7, "result": {}}],
        ),
        (b"x" * 65 + b"\n", [parse_error]),
    )
    for payload, expected in cases:
        for stdin in (_FakeStdin(payload, "utf-8", "strict"), _pipe_stdin(payload)):
            got = await _stdio_replies(stdin, 64)
            stdin.buffer.close()
            assert got == expected, (payload[:8], got)
    print("HARNESS_STDIO_CAP_PARITY_OK")


async def test_mcp_stdio_shutdown_does_not_wait_for_stdin():
    """#1341: cancelling serve() must not wait for the blocking stdin read."""
    code = (
        "import asyncio, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from harness.mcp_stdio import McpServer\n"
        "async def main():\n"
        "    task = asyncio.create_task(McpServer(None).serve())\n"
        "    await asyncio.sleep(0.2)\n"
        "    task.cancel()\n"
        "    try:\n"
        "        await task\n"
        "    except asyncio.CancelledError:\n"
        "        pass\n"
        "asyncio.run(main())\n"
        "print('EXITED')\n"
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        code,
        str(REPO),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        try:
            await asyncio.wait_for(proc.wait(), 10)
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise AssertionError(
                "harness did not exit after serve() was cancelled"
            ) from exc
        out = await proc.stdout.read()
        err = await proc.stderr.read()
        assert proc.returncode == 0, (proc.returncode, err)
        assert b"EXITED" in out, out
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
    print("HARNESS_STDIO_SHUTDOWN_OK")


def test_url_validation_errors():
    """#1711: a structurally bad --url is a usage error, not a traceback."""
    parser = _parser()
    for bad in ("ws://127.0.0.1:99999", "ws://127.0.0.1:-1", "ws://[::1"):
        try:
            _validate_url(parser, bad, False)
        except SystemExit as exc:
            assert exc.code == 2, (bad, exc.code)
        else:
            raise AssertionError(f"{bad} accepted")
    _validate_url(parser, "ws://127.0.0.1:8765", False)
    print("HARNESS_URL_VALIDATION_OK")


def test_connect_timeout_validation():
    """#1772: a non-finite --connect-timeout is a usage error, not a crash."""
    parser = _parser()
    for bad in ("nan", "inf", "-inf", "0", "-1"):
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                parser.parse_args(["--name", "X", "--connect-timeout", bad])
        except SystemExit as exc:
            assert exc.code == 2, (bad, exc.code)
            continue
        raise AssertionError(f"{bad} accepted")
    args = parser.parse_args(["--name", "X", "--connect-timeout", "2.5"])
    assert args.connect_timeout == 2.5
    print("HARNESS_CONNECT_TIMEOUT_OK")


async def test_preset_flag_reaches_server():
    """#2286: --preset selects the MCP tool set and defaults to full."""
    parser = _parser()
    assert parser.parse_args(["--name", "X"]).preset == "full"
    basic = parser.parse_args(["--name", "X", "--preset", "basic"])
    assert basic.preset == "basic"
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            parser.parse_args(["--name", "X", "--preset", "nope"])
        except SystemExit as exc:
            assert exc.code == 2, exc.code
        else:
            raise AssertionError("unknown preset accepted")

    recorded = {}

    class FakeBridge:
        issued_token = None

        def __init__(self, *args, **kwargs):
            pass

        async def connect(self):
            pass

        async def close(self):
            pass

    class FakeServer:
        def __init__(self, bridge, tools=None):
            recorded["tools"] = tools

        async def serve(self):
            pass

    with (
        patch.object(main_module, "GameBridge", FakeBridge),
        patch.object(main_module, "McpServer", FakeServer),
    ):
        assert await main_module._run(basic, None) == 0
    names = {tool["name"] for tool in recorded["tools"]}
    assert names == {
        "game_look",
        "game_move",
        "game_attack",
        "game_gather",
        "game_stats",
    }, names
    print("HARNESS_PRESET_OK")


async def main():
    await test_bridge_recursion_frame()
    await test_bridge_backlog()
    await test_bridge_reconnect()
    await test_bridge_login_rejected()
    await test_bridge_reconnect_bounded()
    await test_bridge_keeps_issued_token()
    test_bridge_protocol_version_is_shared()
    test_url_validation_errors()
    test_connect_timeout_validation()
    await test_preset_flag_reaches_server()
    test_bridge_import_has_no_server_side_effects()
    await test_bridge_protocol_mismatch_warns()
    await test_run_reports_issued_token_on_failed_login()
    await test_bridge_reconnect_waits_for_fresh_state()
    await test_mcp_stdio_reads_utf8()
    await test_mcp_noop_message_settles()
    await test_mcp_attack_combat_settles()
    await test_mcp_error_envelopes()
    await test_mcp_stdio_batch_and_resource_errors()
    await test_mcp_stdio_caps_stdin_line()
    await test_mcp_stdio_line_cap_parity()
    await test_mcp_stdio_shutdown_does_not_wait_for_stdin()
    seen = []
    current = {"room": "town_square"}

    async def handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            seen.append(msg)
            cmd = msg.get("cmd")
            if cmd == "login":
                await ws.send(
                    json.dumps(
                        {
                            "type": "welcome",
                            "protocol_version": 2,
                            "client_version": 2,
                            "text": "Welcome, HarnessTest (level 1).",
                        }
                    )
                )
                await ws.send(json.dumps(room_view(current["room"])))
                await ws.send(json.dumps(stats_view()))
            elif cmd == "look":
                await ws.send(json.dumps(room_view(current["room"])))
            elif cmd == "move":
                direction = msg.get("dir")
                if direction == "bad":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "error",
                                "text": "You can't go 'bad' from here.",
                            }
                        )
                    )
                    continue
                current["room"] = "old_shop" if direction == "west" else "town_square"
                await ws.send(json.dumps(room_view(current["room"])))
                await ws.send(json.dumps(stats_view()))
            elif cmd == "attack":
                await ws.send(
                    json.dumps({"type": "combat", "text": "You hit the target."})
                )
                await ws.send(json.dumps(stats_view()))
            elif cmd == "take":
                await ws.send(json.dumps({"type": "inventory", "items": []}))
                await ws.send(json.dumps(stats_view()))
            elif cmd in (
                "rest",
                "buy",
                "sell",
                "equip",
                "use",
                "craft",
                "gather",
                "heal",
                "drop",
            ):
                await ws.send(json.dumps(stats_view()))
            elif cmd == "companion":
                action = msg.get("action")
                sub = msg.get("sub")
                if action == "script" and sub == "set":
                    await ws.send(json.dumps({"type": "message", "script_set": True}))
                elif action == "script" and sub == "show":
                    await ws.send(json.dumps({"type": "message", "script": ""}))
                elif action == "script" and sub == "clear":
                    await ws.send(json.dumps({"type": "message", "script_set": False}))
                elif action == "status":
                    await ws.send(
                        json.dumps({"type": "companion", "has_companion": False})
                    )
                else:
                    await ws.send(
                        json.dumps(
                            {"type": "error", "text": "unknown companion action"}
                        )
                    )
            else:
                await ws.send(json.dumps({"type": "error", "text": "unknown command"}))

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    proc = None
    try:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO)
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "harness",
            "--url",
            f"ws://127.0.0.1:{port}",
            "--name",
            "HarnessTest",
            cwd=str(REPO),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )

        async def rpc(message):
            proc.stdin.write((json.dumps(message) + "\n").encode())
            await proc.stdin.drain()
            if "id" not in message:
                return None
            while True:
                line = await asyncio.wait_for(proc.stdout.readline(), 10)
                if not line:
                    raise AssertionError("harness closed stdout before replying")
                reply = json.loads(line)
                if reply.get("id") == message["id"]:
                    return reply

        deep = deep_json_frame()
        proc.stdin.write((deep + "\n").encode())
        await proc.stdin.drain()
        parse_error = json.loads(await asyncio.wait_for(proc.stdout.readline(), 10))
        assert parse_error["error"]["code"] == -32700, parse_error
        print("HARNESS_DEEP_JSON_PARSE_ERROR_OK")

        init = await rpc(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "harness-test", "version": "0"},
                },
            }
        )
        assert init["result"]["serverInfo"]["name"] == "textmmo-harness", init
        assert init["result"]["protocolVersion"] == "2025-06-18", init
        print("HARNESS_INIT_OK")

        await rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})

        listed = await rpc(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        )
        names = {tool["name"] for tool in listed["result"]["tools"]}
        expected = {
            "game_look",
            "game_stats",
            "game_move",
            "game_attack",
            "game_take",
            "game_rest",
            "game_buy",
            "game_sell",
            "game_equip",
            "game_use",
            "game_craft",
            "game_gather",
            "game_heal",
            "game_drop",
            "companion_script_set",
            "companion_script_show",
            "companion_script_clear",
            "companion_status",
        }
        assert names == expected, names
        print("HARNESS_TOOLS_OK")

        extra_cases = [
            ("game_look", {"extra": 1}),
            ("game_move", {"dir": "west", "extra": 1}),
            ("game_attack", {"target": "rat", "extra": 1}),
            ("game_take", {"item": "herb", "extra": 1}),
            ("game_buy", {"item": "potion", "extra": 1}),
            ("game_craft", {"recipe": "oil", "extra": 1}),
            ("companion_script_set", {"script": "x", "extra": 1}),
        ]
        for index, (tool_name, args) in enumerate(extra_cases):
            before = len(seen)
            reply = await rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 100 + index,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": args},
                }
            )
            assert reply["error"]["code"] == -32602, reply
            assert len(seen) == before, reply
        print("HARNESS_TOOL_EXTRA_ARGS_OK")

        for index, value in enumerate(([], "", 0, None, False)):
            reply = await rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 200 + index,
                    "method": "tools/call",
                    "params": {"name": "game_look", "arguments": value},
                }
            )
            assert reply["error"]["code"] == -32602, reply
        bad_params = await rpc(
            {"jsonrpc": "2.0", "id": 299, "method": "tools/list", "params": []}
        )
        assert bad_params["error"]["code"] == -32602, bad_params
        print("HARNESS_TOOL_ARG_TYPES_OK")

        no_arguments = await rpc(
            {
                "jsonrpc": "2.0",
                "id": 300,
                "method": "tools/call",
                "params": {"name": "game_look"},
            }
        )
        assert no_arguments["result"]["isError"] is False, no_arguments
        assert {"cmd": "look"} in seen, seen
        print("HARNESS_TOOL_MISSING_ARGS_OK")

        looked = await rpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "game_look", "arguments": {}},
            }
        )
        look_payload = json.loads(looked["result"]["content"][0]["text"])
        assert looked["result"]["isError"] is False, looked
        assert look_payload["ok"] is True, look_payload
        assert look_payload["state"]["room"] == "town_square", look_payload
        assert look_payload["events"][-1]["type"] == "room", look_payload
        assert {"cmd": "look"} in seen, seen
        print("HARNESS_LOOK_OK")

        resource = await rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "resources/read",
                "params": {"uri": "game://room"},
            }
        )
        room_payload = json.loads(resource["result"]["contents"][0]["text"])
        assert room_payload["available"] is True, room_payload
        assert room_payload["room"]["id"] == "town_square", room_payload
        print("HARNESS_RESOURCE_OK")

        moved = await rpc(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "game_move", "arguments": {"dir": "west"}},
            }
        )
        move_payload = json.loads(moved["result"]["content"][0]["text"])
        assert moved["result"]["isError"] is False, moved
        assert move_payload["state"]["room"] == "old_shop", move_payload
        assert {"cmd": "move", "dir": "west"} in seen, seen
        print("HARNESS_MOVE_OK")

        refused = await rpc(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "game_move", "arguments": {"dir": "bad"}},
            }
        )
        refused_payload = json.loads(refused["result"]["content"][0]["text"])
        assert refused["result"]["isError"] is True, refused
        assert "can't go" in refused_payload["error"], refused_payload
        print("HARNESS_ERROR_OK")

        unknown = await rpc(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "game_nope", "arguments": {}},
            }
        )
        assert unknown["error"]["code"] == -32602, unknown
        print("HARNESS_UNKNOWN_OK")

        proc.stdin.close()
        await proc.stdin.wait_closed()
        code = await asyncio.wait_for(proc.wait(), 10)
        assert code == 0, code
        print("HARNESS_EOF_OK")

        async def cli_exit(args, child_env=None):
            child = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "harness",
                *args,
                cwd=str(REPO),
                env=child_env or env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            return await asyncio.wait_for(child.wait(), 10)

        code = await cli_exit(
            ["--url", "ws://203.0.113.1:8765", "--name", "HarnessTest"]
        )
        assert code == 2, code
        print("HARNESS_REMOTE_GATE_OK")

        missing = env.copy()
        missing.pop("HARNESS_MISSING_ENV", None)
        code = await cli_exit(
            [
                "--url",
                "ws://127.0.0.1:1",
                "--name",
                "HarnessTest",
                "--token-env",
                "HARNESS_MISSING_ENV",
            ],
            child_env=missing,
        )
        assert code == 2, code
        print("HARNESS_TOKEN_ENV_GATE_OK")
    finally:
        if proc is not None and proc.returncode is None:
            proc.kill()
            await proc.wait()
        server.close()
        await server.wait_closed()

    print("HARNESS_MCP_OK")


if __name__ == "__main__":
    asyncio.run(main())

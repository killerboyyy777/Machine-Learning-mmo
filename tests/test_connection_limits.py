"""Connection liveness bounds (#1578, #1584).

Run from the repo root:  python tests/test_connection_limits.py
No game server: a scratch websockets server is started with the options
main() uses, with the constants lowered so the test lasts a second.
"""

import asyncio
import base64
import json
import os
import sys
from collections import deque

import websockets

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
import server as srv  # noqa: E402


async def _handler(ws):
    try:
        await ws.wait_closed()
    except websockets.ConnectionClosed:
        pass


async def _wait_closed(reader, timeout):
    """Read until EOF or timeout; True when the peer closed the socket."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        left = deadline - asyncio.get_running_loop().time()
        try:
            data = await asyncio.wait_for(reader.read(4096), timeout=max(0.01, left))
        except asyncio.TimeoutError:
            return False
        if not data:
            return True
    return False


async def _silent_client(port):
    """A TCP client that completes the WebSocket handshake and never pongs."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    key = base64.b64encode(os.urandom(16)).decode()
    writer.write(
        (
            "GET / HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ).encode()
    )
    await writer.drain()
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
    assert b"101 Switching Protocols" in head, head
    return reader, writer


async def _outbound_bounds():
    """#2342: oversized command names and the outbound byte cap."""

    class Recorder:
        remote_address = ("127.0.0.1", 1)

        def __init__(self):
            self.sent = []

        async def send(self, payload):
            self.sent.append(payload)

    ws = Recorder()
    player = srv.Player(ws=ws, id=990001, name="", logged_in=False)
    player.outbound = None
    player.logged_in = True
    player.name = "BoundsProbe"
    port = srv.GamePort(player)
    await port.receive(json.dumps({"cmd": "x" * 900000}))
    text = json.loads(ws.sent[-1])["text"]
    assert text == "command name too long", text
    assert len(text) < 100, len(text)

    # A direct dispatch still truncates instead of echoing the whole value.
    await port.dispatch("q" * 200, {"cmd": "q" * 200})
    echoed = json.loads(ws.sent[-1])["text"]
    assert echoed.startswith("Unknown command '"), echoed
    assert len(echoed) <= srv.MAX_CMD_LEN + 25, len(echoed)

    # The entry cap alone held 64 large frames; bytes are bounded too.
    player.outbound = deque(maxlen=srv.OUTBOUND_QUEUE_MAX)
    player.outbound_event = asyncio.Event()
    player.outbound_bytes = 0
    for _ in range(50):
        await srv.send(player, "z" * 100000)
    assert len(player.outbound) <= srv.OUTBOUND_QUEUE_MAX
    assert sum(len(m) for m in player.outbound) <= srv.OUTBOUND_BYTES_MAX
    assert player.outbound_bytes == sum(len(m) for m in player.outbound)
    print("OUTBOUND_BOUNDS_OK")


async def main():
    await _outbound_bounds()
    with open(os.path.join(BASE, "src", "server.py"), encoding="utf-8") as fh:
        assert "handle_connection, HOST, PORT, **ws_serve_options()" in fh.read()
    saved = (srv.WS_PING_INTERVAL, srv.WS_PING_TIMEOUT, srv.WS_OPEN_TIMEOUT)
    srv.WS_PING_INTERVAL, srv.WS_PING_TIMEOUT, srv.WS_OPEN_TIMEOUT = 0.2, 0.2, 0.5
    options = srv.ws_serve_options()
    async with websockets.serve(
        _handler, "127.0.0.1", 0, close_timeout=0.2, **options
    ) as server:
        port = server.sockets[0].getsockname()[1]
        try:
            # #1584: a connection that never sends the upgrade is dropped by
            # the open timeout instead of holding a file descriptor.
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            assert await _wait_closed(reader, 3), "empty TCP connection survived"
            writer.close()

            # #1578: a client that completes the handshake but never answers
            # a ping is dropped, so it cannot hold a player slot forever.
            reader, writer = await _silent_client(port)
            assert await _wait_closed(reader, 3), "silent client survived pings"
            writer.close()

            # Control: a client that answers pings stays connected.
            async with websockets.connect(
                f"ws://127.0.0.1:{port}", ping_interval=None
            ) as ws:
                await asyncio.sleep(0.8)
                await ws.send("still here")
                assert ws.state.name == "OPEN", ws.state
        finally:
            srv.WS_PING_INTERVAL, srv.WS_PING_TIMEOUT, srv.WS_OPEN_TIMEOUT = saved
    print("CONNECTION_LIMITS_OK")


if __name__ == "__main__":
    asyncio.run(main())

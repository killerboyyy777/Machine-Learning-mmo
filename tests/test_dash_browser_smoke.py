"""Regression for the dashboard smoke bot (#1725).

Run from the repo root:  python tests/test_dash_browser_smoke.py

A server that accepts the connection but never sends the welcome event used
to make the bot print SMOKE_BOT_OK, because every receive timeout was
swallowed. The browser half needs Playwright, so this checks the bot's login
read against an in-process websockets server.
"""

import asyncio
import sys
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dash_browser_smoke  # noqa: E402


async def _welcome(reply, timeout=0.05):
    async def handler(ws):
        if reply is not None:
            await ws.send(reply)
        await ws.wait_closed()

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            return await dash_browser_smoke.read_welcome(ws, timeout=timeout)


def test_mute_server_fails():
    try:
        asyncio.run(_welcome(None))
    except RuntimeError as exc:
        assert "welcome" in str(exc), exc
    else:
        raise AssertionError("a mute server passed the smoke bot")
    print("SMOKE_BOT_MUTE_FAILS_OK")


def test_welcome_server_passes():
    event = asyncio.run(_welcome('{"type": "welcome", "name": "SmokeBot"}'))
    assert event["type"] == "welcome", event
    print("SMOKE_BOT_WELCOME_OK")


if __name__ == "__main__":
    test_mute_server_fails()
    test_welcome_server_passes()
    print("DASH_SMOKE_BOT_OK")

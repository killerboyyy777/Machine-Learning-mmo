"""Env reset-timeout unit tests (no live server needed).

Run from the repo root:  python tests/test_env_reset.py
Covers the wedge fix: _close_ws() abandons a hung socket within
close_timeout, and reset() raises ConnectionError (instead of hanging)
when the server is unreachable.
"""

import asyncio
import os
import sys
import time

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml.ml_env import ACTIONS, TextMMOEnv, reset_backoff_delay, reset_with_retry


class _HungSocket:
    async def close(self):
        await asyncio.sleep(3600)


async def _close_check():
    env = TextMMOEnv("CloseTest", close_timeout=0.5)
    env._reader_task = None
    env.ws = _HungSocket()
    t0 = time.time()
    await env._close_ws()
    dt = time.time() - t0
    assert dt < 2.0 and env.ws is None, dt


asyncio.run(_close_check())
print("CLOSE_TIMEOUT_OK")


async def _refused_check():
    env = TextMMOEnv(
        "RefusedTest", url="ws://127.0.0.1:1", connect_timeout=0.5, connect_retries=2
    )
    t0 = time.time()
    try:
        await env.reset()
        raise SystemExit("FAIL: reset to closed port did not raise")
    except ConnectionError:
        pass
    assert time.time() - t0 < 10.0


asyncio.run(_refused_check())
print("CONNECT_RETRIES_OK")


def _backoff_check():
    assert reset_backoff_delay(1, 1.0, 20.0, 0.5) == 1.5
    assert reset_backoff_delay(7, 1.0, 20.0, 0.5) == 20.0
    # An unbounded power used to raise OverflowError before the cap applied.
    for attempt in (1025, 10_000, 10**6):
        assert reset_backoff_delay(attempt, 1.0, 20.0, 0.5) == 20.0

    class FlakyEnv:
        def __init__(self):
            self.attempts = 0

        async def reset(self):
            self.attempts += 1
            if self.attempts <= 1030:
                raise ConnectionError("still down")
            return "connected"

    async def no_sleep(_delay):
        pass

    delays = []

    async def retry_past_the_old_overflow():
        env = FlakyEnv()
        result = await reset_with_retry(
            env,
            on_retry=lambda _attempt, delay, _error: delays.append(delay),
            backoff_base=1.0,
            backoff_max=20.0,
            sleep=no_sleep,
        )
        return result, env.attempts

    result, attempts = asyncio.run(retry_past_the_old_overflow())
    assert result == "connected" and attempts == 1031, (result, attempts)
    assert len(delays) == 1030 and delays[-1] == 20.0, delays[-1]


_backoff_check()
print("RECONNECT_BACKOFF_OK")


async def _zero_delay_waits_for_the_server():
    """#2387: step_delay=0 still waits for the frames of the login and step."""
    import json as _json

    import websockets

    async def handler(ws):
        async for raw in ws:
            cmd = _json.loads(raw)["cmd"]
            if cmd == "login":
                await ws.send(_json.dumps({"type": "welcome", "protocol_version": 2}))
                await ws.send(
                    _json.dumps(
                        {
                            "type": "room",
                            "id": "town_square",
                            "exits": {"south": "cellar"},
                            "npcs": [],
                            "items": [],
                            "players": [],
                            "gold": 0,
                        }
                    )
                )
            elif cmd == "stats":
                # The login snapshot trails the sleep the old reset() used.
                await asyncio.sleep(0.05)
                await ws.send(
                    _json.dumps(
                        {
                            "type": "stats",
                            "gold": 7,
                            "hp": 10,
                            "max_hp": 10,
                            "level": 1,
                            "xp": 0,
                            "xp_to_next": 10,
                            "score": 0,
                            "inv": [],
                        }
                    )
                )
            elif cmd == "market_list":
                await ws.send(_json.dumps({"type": "market", "orders": [], "bids": []}))
            elif cmd == "move":
                # The room reply trails the zero step delay.
                await asyncio.sleep(0.05)
                await ws.send(
                    _json.dumps(
                        {
                            "type": "room",
                            "id": "cellar",
                            "exits": {"north": "town_square"},
                            "npcs": [],
                            "items": [],
                            "players": [],
                            "gold": 0,
                        }
                    )
                )

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        env = TextMMOEnv("ZeroDelay", url=f"ws://127.0.0.1:{port}", step_delay=0)
        try:
            await env.reset()
            assert env._state["gold"] == 7, env._state
            assert env._state["room_id"] == "town_square", env._state
            await env.step(ACTIONS.index("move_south"))
            assert env._state["room_id"] == "cellar", env._state
        finally:
            await env.close()


asyncio.run(_zero_delay_waits_for_the_server())
print("ZERO_DELAY_DETERMINISM_OK")


def _zero_delay_reset_waits_for_market():
    """#2520: reset() at step_delay=0 waits for its own market_list reply."""
    import json as _json

    import websockets

    async def handler(ws):
        async for raw in ws:
            cmd = _json.loads(raw)["cmd"]
            if cmd == "login":
                await ws.send(_json.dumps({"type": "welcome", "protocol_version": 2}))
                await ws.send(
                    _json.dumps(
                        {
                            "type": "room",
                            "id": "town_square",
                            "exits": {},
                            "npcs": [],
                            "items": [],
                            "players": [],
                            "gold": 0,
                        }
                    )
                )
            elif cmd == "stats":
                await ws.send(
                    _json.dumps(
                        {
                            "type": "stats",
                            "gold": 7,
                            "hp": 10,
                            "max_hp": 10,
                            "level": 1,
                            "xp": 0,
                            "xp_to_next": 10,
                            "score": 0,
                            "inv": [],
                        }
                    )
                )
            elif cmd == "market_list":
                # The market frame trails stats, so only stats settles the
                # login wait used by the old reset().
                await asyncio.sleep(0.05)
                await ws.send(
                    _json.dumps(
                        {
                            "type": "market",
                            "orders": [
                                {
                                    "id": 1,
                                    "seller": "Merchant",
                                    "item": "healing herb",
                                    "price": 12,
                                }
                            ],
                            "bids": [],
                        }
                    )
                )

    async def run():
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            env = TextMMOEnv(
                "ResetMarket",
                url=f"ws://127.0.0.1:{port}",
                step_delay=0,
                connect_timeout=1.0,
            )
            try:
                await env.reset()
                assert env._state["market_state"] is not None, env._state
                assert env._book_index().cheapest_ask == 12
                assert env.valid_action_mask()[ACTIONS.index("market_buy")] == 0
                assert env._market_requests == 1, env._market_requests
            finally:
                await env.close()

    asyncio.run(run())


_zero_delay_reset_waits_for_market()
print("ZERO_DELAY_RESET_MARKET_OK")


def _zero_delay_attributes_replies():
    """#2387: a reply to the step lands in that step, whatever its delay."""
    import json as _json

    import websockets

    def room_event(room):
        return {
            "type": "room",
            "id": room,
            "exits": {"north": "town_square", "south": "cellar"},
            "npcs": [],
            "items": [],
            "players": [],
            "gold": 0,
        }

    stats = {
        "type": "stats",
        "gold": 0,
        "hp": 10,
        "max_hp": 10,
        "level": 1,
        "xp": 0,
        "xp_to_next": 10,
        "score": 0,
        "inv": [],
    }
    market = {"type": "market", "orders": [], "bids": []}

    async def handler(ws, xp_delay):
        async for raw in ws:
            cmd = _json.loads(raw)["cmd"]
            if cmd == "login":
                await ws.send(_json.dumps({"type": "welcome", "protocol_version": 2}))
                await ws.send(_json.dumps(room_event("town_square")))
            elif cmd == "stats":
                await ws.send(_json.dumps(stats))
            elif cmd == "market_list":
                await ws.send(_json.dumps(market))
            elif cmd == "move":
                await ws.send(_json.dumps(room_event("cellar")))
                # The xp reply trails the room event by a timer, so a step
                # that does not wait reads its counters before it lands.
                await asyncio.sleep(xp_delay)
                await ws.send(_json.dumps({"type": "xp", "gained": 1.0}))

    async def one(xp_delay):
        async with websockets.serve(
            lambda ws: handler(ws, xp_delay), "127.0.0.1", 0
        ) as server:
            port = server.sockets[0].getsockname()[1]
            env = TextMMOEnv(
                f"Det{int(xp_delay * 1000)}",
                url=f"ws://127.0.0.1:{port}",
                step_delay=0,
                reward_mode="xp",
            )
            try:
                await env.reset()
                _obs, reward, _done, _info = await env.step(ACTIONS.index("move_south"))
                return env._state["room_id"], round(reward, 6)
            finally:
                await env.close()

    for delay in (0.005, 0.02):
        room, reward = asyncio.run(one(delay))
        assert room == "cellar", (delay, room)
        assert reward == 1.0, (delay, reward)


_zero_delay_attributes_replies()
print("ZERO_DELAY_ATTRIBUTION_OK")


def _zero_delay_survives_a_lost_reply():
    """#2387: a reply lost with the socket does not stall the next connection."""
    import json as _json

    import websockets

    market = {"type": "market", "orders": [], "bids": []}
    stats = {
        "type": "stats",
        "gold": 0,
        "hp": 10,
        "max_hp": 10,
        "level": 1,
        "xp": 0,
        "xp_to_next": 10,
        "score": 0,
        "inv": [],
    }
    state = {"market_lists": 0}

    async def handler(ws):
        async for raw in ws:
            cmd = _json.loads(raw)["cmd"]
            if cmd == "login":
                await ws.send(_json.dumps({"type": "welcome", "protocol_version": 2}))
                await ws.send(
                    _json.dumps(
                        {
                            "type": "room",
                            "id": "town_square",
                            "exits": {},
                            "npcs": [],
                            "items": [],
                            "players": [],
                        }
                    )
                )
            elif cmd == "stats":
                await ws.send(_json.dumps(stats))
            elif cmd == "market_list":
                state["market_lists"] += 1
                if state["market_lists"] == 2:
                    # The step barrier's reply dies with the connection.
                    await ws.close()
                    return
                await ws.send(_json.dumps(market))

    async def run():
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            env = TextMMOEnv(
                "LostReply",
                url=f"ws://127.0.0.1:{port}",
                step_delay=0,
                connect_timeout=0.5,
            )
            try:
                await env.reset()
                await env.step(ACTIONS.index("look"))
                await env.reset()
                started = time.monotonic()
                await env.step(ACTIONS.index("look"))
                return time.monotonic() - started
            finally:
                await env.close()

    elapsed = asyncio.run(run())
    assert elapsed < 0.4, elapsed


_zero_delay_survives_a_lost_reply()
print("ZERO_DELAY_RECONNECT_OK")

# #1775: deaths_total is per episode ("0/0 means episode start").
_death_env = TextMMOEnv("DeathCarry")
_death_env._apply_event({"type": "death", "gold_lost": 5, "gold_dropped": 3})
assert _death_env._state["deaths"] == 1
_death_env._reset_episode_counters()
_death_sig = _death_env._reward_signals(0, 0, 0, 0, 0, 0, 0, 0, 0, steps_since_death=0)
assert _death_sig["deaths_total"] == 0.0, _death_sig
print("DEATHS_RESET_OK")

# #1899: queued market_list/arena commands belong to the episode that
# queued them, not the fresh one.
_pending_env = TextMMOEnv("PendingReset")
_pending_env._pending_market_list = True
_pending_env._pending_arena = {"action": "enter"}
_pending_env._reset_episode_counters()
assert _pending_env._pending_market_list is False
assert _pending_env._pending_arena is None
print("PENDING_COMMANDS_RESET_OK")

print("ALL_ENV_RESET_OK")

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

from ml.ml_env import TextMMOEnv, reset_backoff_delay, reset_with_retry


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

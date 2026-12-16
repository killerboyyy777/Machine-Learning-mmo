"""Default-path world tick parity (#1561).

Run from the repo root:  python tests/test_world_tick_parity.py

Replay mode must leave the live game path bit-identical. This probe seeds the
RNG, replaces wall time with a counter and runs exactly TICKS real
npc_ai_loop bodies, then hashes the simulation state (tables without their
wall-clock gauges, NPCs, scores, rooms and the RNG state). The golden value
was captured on master before replay landed; any default-path drift changes
it.
"""

import asyncio
import hashlib
import json
import os
import random
import sys
import tempfile
import time
import types
from collections import deque

# Fresh persisted state and one seed: the digest must not depend on files a
# previous run left behind.
os.environ["TEXTMMO_DATA_DIR"] = tempfile.mkdtemp(prefix="tick-parity-")
os.environ["TEXTMMO_GM_SEED"] = "700"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import server as srv  # noqa: E402

NOW = 1000.0
TICKS = 20
SEED = 700
GOLDEN = "92144fd7429c2f40"

WALL_CLOCK_TABLE_PATHS = (
    ("bank", "last_tick"),
    ("bank", "interest_ticks"),
    ("bank", "interest_paid"),
    ("bank", "interest_paid_treasury"),
    ("bank", "interest_paid_mint"),
    ("npc_ai", "since"),
    ("npc_ai", "time_in_combat_s"),
    ("intel", "since"),
    ("intel", "ages"),
)
ACQUISITION_WALL_CLOCK_KEYS = ("first_earn_at", "first_earn_s")


def simulation_tables(tables):
    state = json.loads(json.dumps(tables, default=str))
    for path in WALL_CLOCK_TABLE_PATHS:
        parent = state
        for key in path[:-1]:
            parent = parent.get(key) if isinstance(parent, dict) else None
        if isinstance(parent, dict):
            parent.pop(path[-1], None)
    for key in ACQUISITION_WALL_CLOCK_KEYS:
        for row in (state.get("acquisition") or {}).get("sources", {}).values():
            row.pop(key, None)
    return state


def digest(payload):
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class Sink:
    def __init__(self):
        self.outbound = deque(maxlen=64)


async def run_ticks():
    random.seed(SEED)
    srv._last_bank_interest_ts = NOW
    clock = {"t": NOW}
    sleeps = []
    real_asyncio = srv.asyncio
    real_time = srv.time

    async def fake_sleep(seconds, *args, **kwargs):
        sleeps.append(seconds)
        if len(sleeps) > TICKS:
            raise asyncio.CancelledError()
        clock["t"] += seconds
        await asyncio.sleep(0)

    proxy = types.SimpleNamespace(
        **{
            name: getattr(asyncio, name)
            for name in dir(asyncio)
            if not name.startswith("_")
        }
    )
    proxy.sleep = fake_sleep

    class Clock:
        def __getattr__(self, name):
            return getattr(time, name)

        def time(self):
            return clock["t"]

    try:
        srv.asyncio = proxy
        srv.time = Clock()
        try:
            await srv.npc_ai_loop()
        except asyncio.CancelledError:
            pass
    finally:
        srv.asyncio = real_asyncio
        srv.time = real_time
    assert len(sleeps) == TICKS + 1, sleeps


def main():
    asyncio.run(run_ticks())
    gm = Sink()
    asyncio.run(srv.cmd_gm_tables(gm, {}))
    tables = json.loads(gm.outbound[-1])
    observed = digest(
        {
            "tables": simulation_tables(tables),
            "npcs": srv.npcs,
            "scores": srv.SCORES,
            "room_items": srv.room_items,
            "room_gold": srv.room_gold,
            "rng": random.getstate(),
        }
    )
    assert observed == GOLDEN, f"default world tick drifted: {observed} != {GOLDEN}"
    print("WORLD_TICK_PARITY_OK")


if __name__ == "__main__":
    main()

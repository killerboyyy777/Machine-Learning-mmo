"""ML env end-to-end test (needs a live server on ws://127.0.0.1:8765).

Run from the repo root:  python tests/test_env.py
Covers: obs size, GM-seeded gear-up, party invite/accept/info, a real fight
in the old shop, shared dungeon entry, the floor-1 guard refusal, and market
post/buy across two envs.

The party step reads the room event: it waits until the server's room view
names the freshly arrived player, so a stale broadcast cannot stand in for
the invite target.
"""

import asyncio
import json
import os
import sys
import time

sys.path.insert(
    0,
    os.path.join(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
        ),
        "ml",
    ),
)

import websockets
from ml_env import ACTIONS, N_ACTIONS, OBS_SIZE, TextMMOEnv, flatten_obs

A2IDX = {a: i for i, a in enumerate(ACTIONS)}
GM_URI = "ws://127.0.0.1:8767"


async def wait_state(env, predicate, timeout=5.0):
    """Poll the reader-populated state until predicate holds or time runs out."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate(env._state):
            return env._state
        await asyncio.sleep(0.05)
    raise AssertionError(f"state condition unmet after {timeout}s: {env._state}")


async def _gm_command(cmd, **fields):
    async with websockets.connect(GM_URI) as ws:
        await ws.send(json.dumps({"cmd": cmd, **fields}))
        return json.loads(await asyncio.wait_for(ws.recv(), 5))


async def gm(cmd, **fields):
    """Send one GM command and check its reply.

    The GM port allows one command per second per connection, so each call
    opens its own connection (the cooldown is per connection). A second
    reward sent on the same connection used to be dropped silently.
    """
    reply = await _gm_command(cmd, **fields)
    assert reply.get("type") != "error", reply
    return reply


async def gm_heal(env):
    """Top up a player; a heal at full HP answers an error and costs nothing."""
    reply = await _gm_command("gm_heal", player=env.name)
    if reply.get("type") == "error":
        text = str(reply.get("text", ""))
        assert (
            "already at full HP" in text
        ), f"gm_heal for {env.name} failed for a reason other than full HP: {reply}"


async def main():
    e1 = TextMMOEnv("EnvA", url="ws://127.0.0.1:8765")
    e2 = TextMMOEnv("EnvB", url="ws://127.0.0.1:8765")
    o1 = await e1.reset()
    await e2.reset()
    assert len(flatten_obs(o1)) == OBS_SIZE, (len(flatten_obs(o1)), OBS_SIZE)
    assert N_ACTIONS == len(ACTIONS)
    print("OBS_SIZE match:", OBS_SIZE)

    # seed gold via GM (dedicated port -- the game port rejects gm_*) so the
    # env can buy a sword + herb
    for e in (e1, e2):
        await gm("gm_reward", player=e.name, gold=60)

    await e1.step(A2IDX["move_west"])
    await e1.step(A2IDX["buy"])
    await e1.step(A2IDX["buy"])
    await e1.step(A2IDX["buy"])
    await e1.step(A2IDX["market_list"])
    # buy a sword: market_post a healing herb first to spawn a cheap order,
    # then have B buy it; also A needs a weapon -> craft from wolf drops later.
    await e2.step(A2IDX["move_west"])
    await e2.step(A2IDX["buy"])
    await e2.step(A2IDX["buy"])
    await e1.step(A2IDX["move_east"])
    await e2.step(A2IDX["move_east"])
    # A real fight the survivability mask allows: the old shop's rat is
    # weak enough at level 1, unlike the sealed dungeon guard below. The rat
    # leaving the room list proves the attack landed, so a refused or broken
    # attack cannot pass as a fight (#1784).
    await e1.step(A2IDX["move_east"])
    await wait_state(e1, lambda s: s.get("room_id") == "old_shop")
    for _ in range(30):
        if "Giant Rat" not in (e1._state.get("npc_names") or []):
            break
        if e1._action_cmd("attack") is None:
            # The mask refuses once the rat can kill; top up and retry.
            await gm_heal(e1)
        await e1.step(A2IDX["attack"])
        await asyncio.sleep(0.4)
    assert "Giant Rat" not in (e1._state.get("npc_names") or []), e1._state
    # A death respawns in town_square, where no rat is listed: without this
    # the kill assert above would pass on death (#1784).
    assert e1._state.get("room_id") == "old_shop", e1._state
    print("ATTACK_ENV_OK rat killed at hp", e1._state["hp"])
    await e1.step(A2IDX["move_west"])
    await wait_state(e1, lambda s: s.get("room_id") == "town_square")
    await wait_state(e2, lambda s: s.get("room_id") == "town_square")
    # Look again after EnvB arrived: the room event is computed per request,
    # so a stale broadcast from before the arrival cannot pass for absence.
    await e1.step(A2IDX["look"])
    await wait_state(e1, lambda s: "EnvB" in (s.get("player_names") or []))
    await e2.step(A2IDX["look"])
    await e1.step(A2IDX["party_invite"])
    await asyncio.sleep(0.4)
    await e2.step(A2IDX["party_accept"])
    await asyncio.sleep(0.4)
    await e1.step(A2IDX["party_info"])
    state = await wait_state(
        e1, lambda s: len((s.get("party_info") or {}).get("members", [])) == 2
    )
    pi = state["party_info"]
    assert pi and len(pi["members"]) == 2, pi
    print("PARTY_ENV_OK", pi["leader"], [m["name"] for m in pi["members"]])

    # Flake guard (#274): heal to full before the shared dungeon entry --
    # same graveyard idle-death window as test_live's party enter (a dead
    # character respawns to town, where move_enter cannot resolve).
    for e in (e1, e2):
        await gm_heal(e)
    await e1.step(A2IDX["move_south"])
    await e2.step(A2IDX["move_south"])
    await e1.step(A2IDX["move_enter"])
    await e2.step(A2IDX["move_enter"])
    s1 = await wait_state(
        e1, lambda s: s.get("is_dungeon") and s.get("dungeon_floor") == 1
    )
    s2 = await wait_state(
        e2, lambda s: s.get("is_dungeon") and s.get("party_size") == 2
    )
    assert s1["is_dungeon"] and s1["dungeon_floor"] == 1, s1
    assert s2["is_dungeon"] and s2["party_size"] == 2, s2
    print(
        "DUNGEON_ENV_OK floor=",
        s1["dungeon_floor"],
        "party=",
        s2["party_size"],
    )

    # sealed below floor 1 until guards die. The first guard outclasses a
    # fresh character, so the survivability mask refuses the fight: assert
    # that refusal (nothing paid, still on floor 1) rather than re-checking
    # the dungeon obs, which the attack cannot change. The landed-hit path
    # is the old shop fight above (#1784).
    assert e1._action_cmd("attack") is None, e1._state
    o, r, d, info = await e1.step(A2IDX["attack"])
    assert o["is_dungeon"] == 1.0 and o["floor_norm"] == 1 / 20, o
    # Only the party's social shaping may pay; a masked attack earns no
    # combat reward at all.
    vec = info["reward_vector"]
    assert (vec["score"], vec["xp"], vec["gold"], vec["inv"]) == (0, 0, 0, 0), vec
    assert not d, info
    print("ATTACK_GUARD_MASKED_OK reward=", r)

    await e1.step(A2IDX["take"])
    await e2.step(A2IDX["market_list"])
    before_ids = {
        o.get("id") for o in ((e2._state.get("market_state") or {}).get("orders") or [])
    }
    await e1.step(A2IDX["market_post"])
    # The buyer's book is a snapshot from before the post (refreshed at the
    # start of the next step), so list again and wait for a new order id:
    # a failed post must not pass on an older listing (#1784).
    await e2.step(A2IDX["market_list"])
    listed = await wait_state(
        e2,
        lambda s: any(
            o.get("seller") == e1.name and o.get("id") not in before_ids
            for o in ((s.get("market_state") or {}).get("orders") or [])
        ),
    )
    posted = next(
        o
        for o in listed["market_state"]["orders"]
        if o.get("seller") == e1.name and o.get("id") not in before_ids
    )
    seller_gold = e1._state["gold"]
    gold_before = e2._state["gold"]
    await e2.step(A2IDX["market_buy"])
    bought = await wait_state(e2, lambda s: s.get("gold") < gold_before)
    # The seller's purse is credited by the fill, so this attributes the buy
    # to the posted order instead of any affordable ask (#1784).
    paid = await wait_state(e1, lambda s: s.get("gold") > seller_gold)
    print(
        "MARKET_ENV_OK order=",
        posted["id"],
        "spent=",
        gold_before - bought["gold"],
        "seller_gained=",
        paid["gold"] - seller_gold,
    )

    await e1._send("market_list")
    await asyncio.sleep(0.3)
    print(
        "FINAL",
        {
            k: e1._state[k]
            for k in ("room_id", "is_dungeon", "party_size", "market_orders")
        },
    )
    await e1.close()
    await e2.close()
    print("ALL_ENV_OK")


asyncio.run(main())

"""Scripted-bot baseline unit tests (no live server needed).

Run from the repo root:  python tests/test_scripted_bots.py
Covers #34: role policies pick the expected action from crafted states,
and --scripted=mixed assigns roles round-robin.
"""

import os
import sys
import types
from collections import Counter

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

import server as srv
from ml.ml_botfarm import (
    SCRIPTED_POLICIES,
    BotRunner,
    CommissionerPolicy,
    DungeonClearerPolicy,
    GatherSellPolicy,
    MarketFlipperPolicy,
    build_role_list,
    parse_roles,
)
from ml.ml_env import ACTIONS, QUEST_GIVER_NAME, TextMMOEnv
from ml.plugins.scripted import (
    ArenaPlugin,
    CrafterPolicy,
    PartyLeaderPolicy,
    QuesterPolicy,
)


def fresh_env():
    env = TextMMOEnv("ScriptTest")
    env._state["hp"] = 20
    env._state["max_hp"] = 20
    return env


def selected(policy, env):
    return ACTIONS[policy.select(env)]


# --- gather role: nodes present -> gather ---
env = fresh_env()
env._state["gatherables"] = ["Iron Vein"]
assert selected(GatherSellPolicy(), env) == "gather", selected(GatherSellPolicy(), env)
print("GATHER_OK")

# --- gather role: loose gold -> take first ---
env = fresh_env()
env._state["room_gold"] = 5
assert selected(GatherSellPolicy(), env) == "take"
print("TAKE_OK")

# --- dungeon role: hostile present -> attack ---
hostile = next(n["name"] for n in srv.WORLD["npcs"].values() if n.get("hostile"))
env = fresh_env()
env._state["npc_names"] = [hostile]
env._state["equipped"] = "Rusty Sword"
assert selected(DungeonClearerPolicy(), env) == "attack"
print(f"ATTACK_OK ({hostile})")

# --- dungeon role: no hostiles, dungeon door open -> enter ---
env = fresh_env()
env._state["exits"] = ["enter", "north"]
assert selected(DungeonClearerPolicy(), env) == "move_enter"
print("DUNGEON_ENTER_OK")

# --- dungeon role: giver present, no quest -> accept (not turn_in) (#235) ---
env = fresh_env()
env._state["npc_names"] = [QUEST_GIVER_NAME]
env._state["quest_delver_active"] = False
assert selected(DungeonClearerPolicy(), env) == "quest2_accept"
# --- dungeon role: active + ready -> turn_in; active-but-not-ready must
# fall through to the descent instead of repeating turn-in (#357) ---
env._state["quest_delver_active"] = True
env._state["quest_delver_ready"] = True
assert selected(DungeonClearerPolicy(), env) == "quest2_turn_in"
# Active-but-not-ready falls through to the descent on a fresh observation
# (masks cache per-observation, so set exits before the first select).
env = fresh_env()
env._state["npc_names"] = [QUEST_GIVER_NAME]
env._state["quest_delver_active"] = True
env._state["quest_delver_ready"] = False
env._state["exits"] = ["enter", "north"]
assert selected(DungeonClearerPolicy(), env) == "move_enter"
print("DELVER_ACCEPT_OK")

# --- market role: no snapshot yet -> list ---
env = fresh_env()
env._state["market_state"] = None
assert selected(MarketFlipperPolicy(), env) == "market_list"
print("MARKET_LIST_OK")

# --- market role: empty book -> buy masked, re-lists instead ---
env = fresh_env()
env._state["market_state"] = {"orders": []}
assert selected(MarketFlipperPolicy(), env) == "market_list"
print("MARKET_BUY_MASKED_OK")

# --- market role: affordable order on the book -> buy ---
env = fresh_env()
env._state["gold"] = 100
env._state["market_state"] = {
    "orders": [{"item": "Healing Herb", "price": 10, "seller": "Other"}]
}
assert selected(MarketFlipperPolicy(), env) == "market_buy"
print("MARKET_BUY_OK")

# --- circuit breaker: same action + frozen state 15x -> escalate (#357) ---
env = fresh_env()
env._state["npc_names"] = [QUEST_GIVER_NAME]
env._state["quest_delver_active"] = True
env._state["quest_delver_ready"] = False
env._state["exits"] = ["enter", "north"]
env._step_count = 0
pol = DungeonClearerPolicy()
for _ in range(14):
    env._step_count += 1
    assert selected(pol, env) == "move_enter"
env._step_count += 1
assert selected(pol, env) != "move_enter"
print("STUCK_BREAK_OK")


# --- one agent's stuck history must not drive another on a shared slot (#1532) ---
def stuck_env(name):
    env = fresh_env()
    env.name = name
    env._state["npc_names"] = [QUEST_GIVER_NAME]
    env._state["quest_delver_active"] = True
    env._state["quest_delver_ready"] = False
    env._state["exits"] = ["enter", "north"]
    env._step_count = 0
    return env


shared = DungeonClearerPolicy()
a, b = stuck_env("AgentA"), stuck_env("AgentB")
for i in range(14):
    a._step_count += 1
    b._step_count += 1
    b._state["gold"] = i  # B's world keeps changing, so B is never stuck
    assert selected(shared, a) == "move_enter"
    assert selected(shared, b) == "move_enter"
a._step_count += 1
assert selected(shared, a) != "move_enter", "A's own streak never fired"
b._step_count += 1
b._state["gold"] = 99
assert selected(shared, b) == "move_enter", "A's ban was served to B"
print("STUCK_SHARED_SLOT_OK")

# --- a new episode clears stuck bans and guild clocks (#1641) ---
env = stuck_env("AgentReset")
pol = DungeonClearerPolicy()
for _ in range(15):
    env._step_count += 1
    selected(pol, env)
assert pol._stuck_state["AgentReset"]["ban"], pol._stuck_state["AgentReset"]

from ml.plugins.scripted import GuildFounderPolicy  # noqa: E402

guild = GuildFounderPolicy()
guild._last_step["AgentReset"] = 15
guild._guild_state["AgentReset"] = {
    "idle_guild": "G",
    "busy_at": 5,
    "info_at": 5,
    "invite_at": 5,
}
env._step_count = 0  # env.reset() restarts the counter
selected(pol, env)
assert pol._stuck_state["AgentReset"]["ban"] == {}, pol._stuck_state["AgentReset"]
guild._guild_for(env)
assert guild._guild_state["AgentReset"]["busy_at"] is None, guild._guild_state
print("EPISODE_RESET_OK")

# --- escalate resolving to index 0 must not collapse to look: 0 is a
# real move (falsy-index bug, #358) ---
assert ACTIONS[0].startswith("move_"), ACTIONS[0]
env = fresh_env()
env._step_count = 0
atk = ACTIONS.index("attack")
mask = [0] * len(ACTIONS)
mask[0] = 1
env.valid_action_mask = lambda: mask
pol = GatherSellPolicy()
pol.plan = lambda e, m: iter([atk])
for _ in range(14):
    env._step_count += 1
    assert pol.select(env) == atk
env._step_count += 1
got = pol.select(env)
assert got == 0, got
print("ESCALATE_ZERO_OK")


# --- stuck signature sees book churn, node changes, bounty values (#358) ---
def _sig(**kw):
    e = fresh_env()
    for k, v in kw.items():
        e._state[k] = v
    return GatherSellPolicy()._stuck_state_sig(e)


_book5 = {"orders": [{"seller": "Other", "item": "Rat Tail", "price": 5}]}
_book6 = {"orders": [{"seller": "Other", "item": "Rat Tail", "price": 6}]}
assert _sig() != _sig(market_state=_book5)
assert _sig(market_state=_book5) != _sig(market_state=_book6)
assert _sig() != _sig(gatherables=["Iron Vein"])
_c1 = [{"id": 1, "poster": "Other", "target": "rat", "kills": 3, "gold": 10}]
_c2 = [{"id": 1, "poster": "Other", "target": "rat", "kills": 2, "gold": 10}]
assert _sig() != _sig(open_commissions=_c1)
assert _sig(open_commissions=_c1) != _sig(open_commissions=_c2)
print("SIG_COVERAGE_OK")

# --- commissioner role: empty board, even step -> list ---
env = fresh_env()
env._state["open_commissions"] = []
env._step_count = 0
assert selected(CommissionerPolicy(), env) == "commission_list"
print("COMM_LIST_OK")

# --- commissioner role: empty board, odd step -> (re)stock via post ---
env = fresh_env()
env._state["room_id"] = "guild_hall"  # post is guild-gated
env._state["gold"] = 10  # ITEM-3: broke bots never emit zero-reward posts
env._state["open_commissions"] = []
env._step_count = 1
assert selected(CommissionerPolicy(), env) == "commission_post"
print("COMM_POST_OK")

# --- commissioner role: hostile present -> attack first ---
env = fresh_env()
env._state["npc_names"] = [hostile]
env._state["open_commissions"] = []
env._state["equipped"] = "Rusty Sword"
assert selected(CommissionerPolicy(), env) == "attack"
print("COMM_ATTACK_OK")

# --- commissioner role: other's bounty present -> fill richest ---
env = fresh_env()
env._state["room_id"] = "guild_hall"  # fill is guild-gated
env._state["open_commissions"] = [
    {
        "id": 7,
        "kills": 1,
        "target": "rat",
        "gold": 10,
        "xp": 0,
        "rate": 1.0,
        "poster": "Other",
    },
]
assert selected(CommissionerPolicy(), env) == "commission_fill"
print("COMM_FILL_OK")

# --- commissioner role: only own bounty -> cancel oldest ---
env = fresh_env()
env._state["open_commissions"] = [
    {
        "id": 9,
        "kills": 1,
        "target": "rat",
        "gold": 0,
        "xp": 0,
        "rate": None,
        "poster": "ScriptTest",
    },
]
assert selected(CommissionerPolicy(), env) == "commission_cancel"
print("COMM_CANCEL_OK")

# --- hurt bot heals first regardless of role ---
for cls in (
    GatherSellPolicy,
    DungeonClearerPolicy,
    MarketFlipperPolicy,
    CommissionerPolicy,
    QuesterPolicy,
    CrafterPolicy,
    PartyLeaderPolicy,
):
    env = fresh_env()
    env._state["hp"] = 2
    env._state["inv_names"] = ["Healing Herb"]
    got = selected(cls(), env)
    assert got == "use", (cls.__name__, got)
print("HEAL_FIRST_OK")

# --- quester role: giver present, guard quest inactive -> accept ---
env = fresh_env()
env._state["npc_names"] = [QUEST_GIVER_NAME]
env._state["quest_guard_active"] = False
env._state["guard_charm_crafted"] = False
assert selected(QuesterPolicy(), env) == "quest_accept", selected(QuesterPolicy(), env)
env._state["quest_guard_active"] = True
env._state["guard_charm_crafted"] = True
assert selected(QuesterPolicy(), env) == "quest_turn_in"
print("QUESTER_ACCEPT_OK")

# --- quester role: no giver, charm mats held -> craft_charm ---
env = fresh_env()
env._state["npc_names"] = []
env._state["quest_guard_active"] = True
env._state["inv_names"] = ["Treant Bark", "Troll Hide", "Ectoplasm"]
assert selected(QuesterPolicy(), env) == "craft_charm"
print("QUESTER_CRAFT_OK")

# --- crafter role: iron ore held -> craft_arrows ---
env = fresh_env()
env._state["npc_names"] = []
env._state["inv_names"] = ["Iron Ore"]
assert selected(CrafterPolicy(), env) == "craft_arrows"
print("CRAFTER_CRAFT_OK")

# --- party-leader role: another player present, even step -> invite ---
env = fresh_env()
env._state["player_names"] = ["PartyTest", "Other"]
env._state["party_size"] = 1
env._state["npc_names"] = []
env._step_count = 0
assert selected(PartyLeaderPolicy(), env) == "party_invite"
env._step_count = 1
assert selected(PartyLeaderPolicy(), env) == "party_accept"
print("PARTY_LEADER_INVITE_OK")

# --- party-leader role: already in a party -> descend ---
env = fresh_env()
env._state["player_names"] = ["PartyTest"]
env._state["party_size"] = 2
env._state["npc_names"] = []
env._state["exits"] = ["enter", "north"]
assert selected(PartyLeaderPolicy(), env) == "move_enter"
print("PARTY_LEADER_DESCEND_OK")

# --- mixed assignment round-robins roles ---
farm = types.SimpleNamespace(
    args=types.SimpleNamespace(
        name_prefix="T", url="ws://x", scripted="mixed", bots=8, roles=None
    ),
    role_list=build_role_list(
        types.SimpleNamespace(scripted="mixed", bots=8, roles=None)
    ),
)
roles = [BotRunner(i, farm).policy.name for i in range(8)]
assert roles == [
    "gather",
    "dungeon",
    "hunter",
    "market",
    "commissioner",
    "quester",
    "crafter",
    "party_leader",
], roles
farm.args.scripted = "dungeon"
farm.role_list = build_role_list(farm.args)
assert BotRunner(0, farm).policy.name == "dungeon"
farm.args.scripted = "commissioner"
farm.role_list = build_role_list(farm.args)
assert BotRunner(0, farm).policy.name == "commissioner"
farm.args.scripted = "quester"
farm.role_list = build_role_list(farm.args)
assert BotRunner(0, farm).policy.name == "quester"
farm.args.scripted = "none"
farm.role_list = build_role_list(farm.args)
assert BotRunner(0, farm).policy is None
print("MIXED_ASSIGN_OK")

# --- --roles explicit split (maker retired: share to flipper/gather) ---
farm.args.roles = "gather:8,dungeon:4,market:7,commissioner:2,flex:gather"
farm.args.bots = 24
farm.role_list = build_role_list(farm.args)
got = [BotRunner(i, farm).policy.name for i in range(24)]
assert Counter(got) == {
    "gather": 11,
    "dungeon": 4,
    "market": 7,
    "commissioner": 2,
}, Counter(got)
assert parse_roles(farm.args.roles, farm.args.bots) == farm.role_list
print("ROLES_SPLIT_OK")

# --- arena role lifecycle (#655, #679): one enter while the queue waits, one
# leave on losing eligibility, a fresh queue only after a match ends ---


def arena_tick(policy, env):
    """One selection as the supervisor makes it: plan runs, step sends."""
    env._pending_arena = None
    env._step_count += 1
    selected(policy, env)
    return env._pending_arena


def arena_env():
    env = fresh_env()
    env._state["room_id"] = srv.START_ROOM
    env._state["exits"] = []
    env._step_count = 0
    return env


env = arena_env()
arena = ArenaPlugin()
assert arena_tick(arena, env) == {"action": "enter", "mode": "2v2"}
# The bot waits in a world room until the server pairs it, so the queued
# phase has to survive plain selections or the role re-sends enter.
for _ in range(5):
    assert arena_tick(arena, env) is None, env._pending_arena
env._state["hp"] = 2
assert arena_tick(arena, env) == {"action": "leave"}
for _ in range(3):
    assert arena_tick(arena, env) is None, env._pending_arena
print("ARENA_QUEUE_OK")

env = arena_env()
arena = ArenaPlugin()
assert arena_tick(arena, env) == {"action": "enter", "mode": "2v2"}
env._state["room_id"] = "a_9001"
assert arena_tick(arena, env) is None
assert arena._state_for(env)["phase"] == "fighting"
# The match ends and the server restores the bot to the world: it queues
# again for a new match, and never keeps a finished match's phase.
env._state["room_id"] = srv.START_ROOM
assert arena_tick(arena, env) == {"action": "enter", "mode": "2v2"}
print("ARENA_MATCH_CYCLE_OK")

env = arena_env()
arena = ArenaPlugin()
arena.QUEUE_WAIT_SELECTS = 3
assert arena_tick(arena, env) == {"action": "enter", "mode": "2v2"}
assert arena_tick(arena, env) is None
assert arena_tick(arena, env) is None
assert arena_tick(arena, env) is None
assert arena_tick(arena, env) == {"action": "leave"}
assert arena_tick(arena, env) == {"action": "enter", "mode": "2v2"}
print("ARENA_QUEUE_TIMEOUT_OK")

assert set(SCRIPTED_POLICIES) == {
    "arena",
    "gather",
    "dungeon",
    "hunter",
    "market",
    "commissioner",
    "quester",
    "crafter",
    "party_leader",
    "guild",
}
print("ALL_SCRIPTED_OK")

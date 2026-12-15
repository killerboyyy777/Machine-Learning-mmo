"""Ambient NPC expression (#320): flavor-only barks, no live server.

Run from the repo root:  python tests/test_npc_ambient.py

Covers state-derived composition with an id/phase RNG, per-entity voice traits,
process-global counters, the per-tick volume cap, and the parsing regressions:
a generated bark must never be read as a commission list, guild invite or
guild-found message by ml_env's structured message handler.
"""

import asyncio
import copy
import os
import random
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import server as srv  # noqa: E402
from ml_env import TextMMOEnv  # noqa: E402


def _npc(state="IDLE", archetype=None, hp=10, phase_id="ambient_probe", **extra):
    npc = {
        "id": phase_id,
        "name": "Ambient Probe",
        "room": "forest_edge",
        "alive": True,
        "hp": hp,
        "max_hp": 10,
        "state": state,
        "archetype": archetype,
    }
    npc.update(extra)
    return npc


def _snapshot(env, keys):
    return {key: copy.deepcopy(env._state[key]) for key in keys}


# --- voice traits are world data, plus a per-entity override -----------------
assert srv.NPC_VOICES["stalker"] == {"temper": "low", "edge": "hiss"}
assert srv.NPC_VOICES["hunter"] == {"temper": "clipped", "edge": "click"}
assert srv.NPC_VOICES["skirmisher"] == {"temper": "brisk", "edge": "gasp"}
assert srv._npc_voice(_npc(archetype="hunter")) == {
    "temper": "clipped",
    "edge": "click",
}
assert srv._npc_voice(_npc()) == srv.NPC_VOICE_DEFAULT
assert srv._npc_voice(_npc(voice={"temper": "even"})) == {
    "temper": "even",
    "edge": "hush",
}
print("VOICE_TRAITS_OK")


# --- state drives the motif, low health raises inflection -------------------
texts = {}
for state in srv.NPC_STATES:
    texts[state] = {srv._npc_bark(_npc(state=state), phase) for phase in range(1, 80)}
assert len(texts["IDLE"]) > 5, texts["IDLE"]
assert texts["IDLE"].isdisjoint(texts["FLEEING"])
assert texts["AGGRO"].isdisjoint(texts["LEASHING"])
assert all(text.startswith(srv.NPC_BARK_PREFIX) for text in texts["IDLE"])
print("STATE_DERIVED_OK")


# --- id/phase RNG: repeatable, phase-sensitive, no global stream use --------
probe = _npc(phase_id="rng_probe")
before = random.getstate()
first = srv._npc_bark(probe, 7)
assert random.getstate() == before
assert srv._npc_bark(probe, 7) == first
assert len({srv._npc_bark(probe, phase) for phase in range(1, 80)}) > 5
other = srv._npc_bark(_npc(phase_id="other_probe"), 7)
assert other != first, (first, other)
print("DERIVED_RNG_OK")


# --- generated text cannot reach a structured message branch ----------------
keys = (
    "open_commissions",
    "guild_name",
    "guild_rank",
    "guild_members",
    "guild_vault_gold",
    "guild_invite",
)
env = TextMMOEnv("AmbientParse")
env._state["open_commissions"] = [{"id": 99, "poster": "Sentinel", "gold": 1, "xp": 0}]
env._state["guild_name"] = "Sentinel House"
env._state["guild_rank"] = "leader"
env._state["guild_members"] = 4
env._state["guild_vault_gold"] = 77
env._state["guild_invite"] = "Sentinel Invite"
baseline = _snapshot(env, keys)
for archetype in (None, "stalker", "hunter", "skirmisher"):
    for state in srv.NPC_STATES:
        for hp in (10, 2):
            for phase in range(1, 60):
                text = srv._npc_bark(
                    _npc(state=state, archetype=archetype, hp=hp), phase
                )
                env._apply_event({"type": "message", "text": text})
                assert _snapshot(env, keys) == baseline, (text, _snapshot(env, keys))
print("PARSE_SAFE_OK")

# The same assertions are only meaningful if the parser really reacts to the
# colliding shapes, so prove that with plain structured messages.
control = TextMMOEnv("AmbientControl")
control._state["open_commissions"] = [{"id": 1}]
control._apply_event({"type": "message", "text": "No open commissions"})
assert control._state["open_commissions"] == []
control._apply_event(
    {
        "type": "message",
        "text": "Sentinel invites you to join Rivals. Send guild join to accept.",
    }
)
assert control._state["guild_invite"] == "Rivals"
control._apply_event({"type": "message", "text": "Guild Founders founded."})
assert control._state["guild_name"] == "Founders"
print("PARSE_CONTROLS_OK")


# --- volume cap, cooldown, counters and no persistent state ------------------
saved = {
    "all_npcs": srv.all_npcs,
    "players_in_room": srv.players_in_room,
    "broadcast_room": srv.broadcast_room,
    "stats": copy.deepcopy(srv.NPC_BARK_STATS),
    "last": dict(srv._NPC_BARK_LAST),
    "scores": dict(srv.SCORES),
}
try:
    assert srv.NPC_BARK_MAX_PER_TICK < srv.OUTBOUND_QUEUE_MAX
    assert set(srv.NPC_BARK_STATS) == {"emitted", "phase", "by_state", "by_voice"}
    assert set(srv.NPC_BARK_STATS["by_state"]) == set(srv.NPC_STATES)

    population = [
        _npc(phase_id=f"ambient_{i}", archetype="hunter", room="forest_edge")
        for i in range(srv.OUTBOUND_QUEUE_MAX * 2)
    ]
    sent = []

    def fake_players(room_id):
        return [object()]

    async def fake_broadcast(room_id, payload, exclude=None):
        sent.append((room_id, payload))

    srv.all_npcs = lambda: population
    srv.players_in_room = fake_players
    srv.broadcast_room = fake_broadcast

    assert asyncio.run(srv._emit_npc_ambient(1000.0)) == srv.NPC_BARK_MAX_PER_TICK
    assert len(sent) == srv.NPC_BARK_MAX_PER_TICK
    assert all(payload["type"] == "message" for _, payload in sent)
    assert all(payload["text"].startswith(srv.NPC_BARK_PREFIX) for _, payload in sent)
    assert srv.NPC_BARK_STATS["emitted"] == srv.NPC_BARK_MAX_PER_TICK
    assert srv.NPC_BARK_STATS["by_state"]["IDLE"] == srv.NPC_BARK_MAX_PER_TICK
    assert srv.NPC_BARK_STATS["by_voice"]["clipped"] == srv.NPC_BARK_MAX_PER_TICK

    marked = population[: srv.NPC_BARK_MAX_PER_TICK]
    srv.all_npcs = lambda: marked
    assert asyncio.run(srv._emit_npc_ambient(1001.0)) == 0
    assert len(sent) == srv.NPC_BARK_MAX_PER_TICK
    assert (
        asyncio.run(srv._emit_npc_ambient(1000.0 + srv.NPC_BARK_COOLDOWN_S + 1.0))
        == srv.NPC_BARK_MAX_PER_TICK
    )
    assert len(sent) == 2 * srv.NPC_BARK_MAX_PER_TICK
    assert srv.NPC_BARK_STATS["emitted"] == 2 * srv.NPC_BARK_MAX_PER_TICK
    assert dict(srv.SCORES) == saved["scores"]

    for i in range(srv.NPC_BARK_TRACK_CAP + 100):
        srv._npc_bark_due(f"leak_probe_{i}", 5000.0)
    assert len(srv._NPC_BARK_LAST) <= srv.NPC_BARK_TRACK_CAP

    # At capacity a new id is deferred, not admitted by clearing the cache.
    # Live cooldowns survive the overflow and still block their owners.
    srv._NPC_BARK_LAST.clear()
    for i in range(srv.NPC_BARK_TRACK_CAP):
        assert srv._npc_bark_due(f"live_{i}", 1000.0) is True
    assert len(srv._NPC_BARK_LAST) == srv.NPC_BARK_TRACK_CAP
    assert srv._npc_bark_due("overflow", 1001.0) is False
    assert "overflow" not in srv._NPC_BARK_LAST
    assert len(srv._NPC_BARK_LAST) == srv.NPC_BARK_TRACK_CAP
    assert srv._npc_bark_due("live_0", 1002.0) is False
    assert srv._npc_bark_due("live_511", 1002.0) is False
    assert srv._npc_bark_due("live_0", 1013.0) is True
    assert srv._npc_bark_due("overflow", 1013.0) is True
    assert len(srv._NPC_BARK_LAST) <= srv.NPC_BARK_TRACK_CAP
    print("COOLDOWN_OVERFLOW_OK")
finally:
    srv.all_npcs = saved["all_npcs"]
    srv.players_in_room = saved["players_in_room"]
    srv.broadcast_room = saved["broadcast_room"]
    srv.NPC_BARK_STATS.clear()
    srv.NPC_BARK_STATS.update(saved["stats"])
    srv._NPC_BARK_LAST.clear()
    srv._NPC_BARK_LAST.update(saved["last"])
print("VOLUME_AND_COUNTERS_OK")

print("ALL_NPC_AMBIENT_OK")

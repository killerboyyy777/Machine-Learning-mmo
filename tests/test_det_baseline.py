"""Deterministic baseline arm tests (#2261): no live server needed.

Run from the repo root:  python tests/test_det_baseline.py
Covers the deterministic decision path, no-RNG guard, runner registration and
byte-for-byte reproducibility on fixed seeds.
"""

import ast
import hashlib
import inspect
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import server as srv  # noqa: E402
from ml import agent_compare as ac  # noqa: E402
from ml.conductor.runners import make_det_baseline_policy  # noqa: E402
from ml.ml_env import ACTIONS, TextMMOEnv  # noqa: E402
from ml.plugins import (  # noqa: E402
    REGISTRY,
    discover,
    get,
    instantiate,
    manifest_problems,
    parse_slot,
)
from ml.plugins.det_baseline import DetBaselinePlugin  # noqa: E402
from ml.plugins.scripted import SCRIPTED_POLICIES  # noqa: E402
from ml.det_baseline_compare import arm_name  # noqa: E402

POLICY_PATH = os.path.join(ROOT, "src", "ml", "plugins", "det_baseline.py")


class FakeEnv:
    """Scripted observation stream: a deterministic env-shaped policy seam."""

    def __init__(self, observations, name="DetFake"):
        self.name = name
        self._observations = observations
        self._state = observations[0]
        self._step_count = 0

    def valid_action_mask(self):
        return mask_for(self._state)

    def observe(self, step):
        self._step_count = step
        self._state = self._observations[step % len(self._observations)]
        return self._state


def mask_for(state):
    """Deterministic valid-action mask derived only from the observation."""
    mask = [0] * len(ACTIONS)
    s = state

    def allow(name):
        idx = ACTIONS.index(name)
        mask[idx] = 1

    allow("look")
    for direction in s.get("exits") or ():
        allow("move_" + direction)
    hostile = bool(s.get("hostile_names"))
    if hostile and s.get("can_win"):
        allow("attack")
    if hostile:
        allow("flee")
    if s.get("room_gold", 0) > 0 or s.get("item_names"):
        allow("take")
    if s.get("gatherables"):
        allow("gather")
    if s.get("hp", 20) < s.get("max_hp", 20):
        if "Sister Maren" in (s.get("npc_names") or []) and s.get("gold", 0) >= 20:
            allow("heal")
        if "Healing Herb" in (s.get("inv_names") or []):
            allow("use")
    if s.get("inv_names"):
        allow("sell")
    if not s.get("equipped"):
        if "Rusty Sword" in (s.get("inv_names") or []):
            allow("equip")
        if s.get("room_id") == "market" and s.get("gold", 0) >= 10:
            allow("buy")
    if s.get("room_id") in ("town_square", "market"):
        if s.get("gold", 0) > 20:
            allow("bank_deposit")
        if s.get("bank", 0) > 0 and s.get("gold", 0) < 20:
            allow("bank_withdraw")
    return mask


def fresh_env(**state):
    env = TextMMOEnv("DetUnit")
    defaults = {
        "room_id": "town_square",
        "exits": ["north", "east", "south", "west"],
        "hp": 20,
        "max_hp": 20,
        "gold": 0,
        "bank": 0,
        "room_gold": 0,
        "item_names": [],
        "gatherables": [],
        "npc_names": [],
        "hostile_names": [],
        "can_win": False,
        "inv_names": [],
        "equipped": None,
        "pack_units": 0,
        "pack_max": 20,
    }
    defaults.update(state)
    env._state = defaults
    env.valid_action_mask = lambda: mask_for(env._state)
    return env


def selected(env, policy=None):
    return ACTIONS[(policy or DetBaselinePlugin()).select(env)]


# --- runner and plugin registration (opt-in, gate untouched) ---
discover()
assert "det_baseline" in REGISTRY
assert get("det_baseline") is DetBaselinePlugin
assert manifest_problems(DetBaselinePlugin) == []
plugin = instantiate("det_baseline")
assert plugin.name == "det_baseline" and plugin.agent_type == "scripted"
assert len(inspect.signature(plugin.make_policy()).parameters) == 4
runner = make_det_baseline_policy()
assert len(inspect.signature(runner).parameters) == 4
assert runner({}, "DetUnit", [1] * len(ACTIONS), fresh_env()) == runner(
    {}, "DetUnit", [1] * len(ACTIONS), fresh_env()
)
assert parse_slot("det_baseline") == {
    "plugin": "det_baseline",
    "config": {},
    "env": {},
    "weight": 1,
}
assert "det_baseline" not in SCRIPTED_POLICIES
assert "det_baseline" not in {check[0] for check in ac.CHECKS}
assert "det_baseline" not in ac.SCENARIOS
assert len(arm_name("det_baseline", "det700", 0)) <= srv.MAX_NAME_LEN
print("REGISTRATION_OK")

# --- no RNG, clock or hidden policy state in the decision path ---
with open(POLICY_PATH, encoding="utf-8") as handle:
    tree = ast.parse(handle.read())
imports = [
    node.names[0].name
    for node in ast.walk(tree)
    if isinstance(node, ast.Import) and node.names
]
assert "random" not in imports and "time" not in imports, imports
assert not any(
    isinstance(node, ast.ImportFrom) and node.module in ("random", "time")
    for node in ast.walk(tree)
)
assert not any(
    isinstance(node, ast.Attribute)
    and isinstance(node.value, ast.Name)
    and node.value.id in ("random", "time")
    for node in ast.walk(tree)
)
print("NO_RNG_OK")

# --- coverage: move, gather, fight, bank, recover ---
env = fresh_env(room_id="forest_edge", exits=["south", "north"])
assert selected(env).startswith("move_"), selected(env)
assert selected(env) == "move_south", selected(env)

env = fresh_env(gatherables=[{"item": "Iron Ore"}])
assert selected(env) == "gather", selected(env)

env = fresh_env(hostile_names=["Rat"], can_win=True)
assert selected(env) == "attack", selected(env)

env = fresh_env(room_id="town_square", gold=60)
assert selected(env) == "bank_deposit", selected(env)

env = fresh_env(room_id="market", gold=5, bank=50)
assert selected(env) == "bank_withdraw", selected(env)

env = fresh_env(hp=4, inv_names=["Healing Herb"])
assert selected(env) == "use", selected(env)

saved_npcs = getattr(srv, "npcs", {})
try:
    srv.npcs = {"rat1": {"room": "town_square", "hostile": True, "attack": 3}}
    env = fresh_env(hp=4, hostile_names=["Rat"], can_win=False)
    assert selected(env) == "flee", selected(env)
finally:
    srv.npcs = saved_npcs
print("BEHAVIOR_OK")

# --- identical observation -> identical action, regardless of world noise ---
state = fresh_env(
    room_id="forest_edge",
    hp=12,
    gold=30,
    gatherables=[{"item": "Iron Ore"}],
    inv_names=["Healing Herb"],
)
noise = dict(state._state, last_combat="Rat hits for 3", guild_invite_at=12345.678)
a = DetBaselinePlugin().select(state)
b = DetBaselinePlugin().select(fresh_env(**noise))
assert a == b == ACTIONS.index("use"), (a, b)
print("PURE_CHOICE_OK")

# --- byte-for-byte deterministic action stream on fixed seeds ---
ROOMS = ("town_square", "market", "forest_edge", "graveyard")
EXITS = {
    "town_square": ["east", "west", "north", "south"],
    "market": ["east", "west", "north"],
    "forest_edge": ["south", "north", "east"],
    "graveyard": ["north", "up", "enter", "down"],
}
SAVED_NPCS = getattr(srv, "npcs", {})


def stream(seed, count=200):
    rng = random.Random(seed)
    observations = []
    for step in range(count):
        room = rng.choice(ROOMS)
        observations.append(
            {
                "room_id": room,
                "exits": EXITS[room],
                "hp": rng.choice((2, 8, 20)),
                "max_hp": 20,
                "gold": rng.choice((0, 5, 30, 60)),
                "bank": rng.choice((0, 40)),
                "room_gold": rng.choice((0, 0, 5)),
                "item_names": ["Rat Tail"] if rng.random() < 0.2 else [],
                "gatherables": [{"item": "Iron Ore"}] if rng.random() < 0.3 else [],
                "npc_names": [],
                "hostile_names": ["Rat"] if rng.random() < 0.25 else [],
                "can_win": rng.random() < 0.5,
                "inv_names": (
                    ["Healing Herb", "Rusty Sword"] if rng.random() < 0.4 else []
                ),
                "equipped": "Rusty Sword" if rng.random() < 0.6 else None,
                "pack_units": rng.choice((0, 20)),
                "pack_max": 20,
                "last_combat": f"tick {step} {rng.random()}",
            }
        )
    return observations


def replay(seed):
    srv.npcs = {}
    env = FakeEnv(stream(seed))
    policy = DetBaselinePlugin()
    actions = []
    rows = []
    for step in range(200):
        env.observe(step)
        action = policy.select(env)
        actions.append(action)
        rows.append({"step": step, "action": action, "reward": 0.0})
    payload = json.dumps(rows, separators=(",", ":"), sort_keys=True)
    return actions, hashlib.sha256(payload.encode("utf-8")).hexdigest()


try:
    first, digest = replay(700)
    second, digest2 = replay(700)
    assert first == second and digest == digest2
    other, other_digest = replay(701)
    assert other_digest != digest
finally:
    srv.npcs = SAVED_NPCS
print(f"DETERMINISM_OK digest={digest}")

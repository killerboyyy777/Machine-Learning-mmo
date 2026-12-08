"""Conductor runner tests (no live server needed).

Run from the repo root:  python tests/test_runners.py
Covers #52: env_factory builds configured envs, linear/torch policies run
inference on offline-built observations, and the supervisor passes the
valid-action mask to 3-arg policies (2-arg policies keep working).
Covers #183: torch quest-reward targets fire on all four chains' turn-ins.
"""

import asyncio
import os
import sys
import types

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml.conductor.runners import make_env_factory, make_linear_policy, make_torch_policy
from ml.conductor.supervisor import AgentTask
from ml.ml_env import GOAL_AXES, N_ACTIONS, QUESTS, TextMMOEnv

# --- env_factory: configured env per agent id, no connection yet ---
factory = make_env_factory(url="ws://x:1", reward_mode="econ", max_steps=7)
env = factory("RunnerA")
assert isinstance(env, TextMMOEnv)
assert env.name == "RunnerA" and env.url == "ws://x:1"
assert env.reward_mode == "econ" and env.max_steps == 7
try:
    make_env_factory(reward_mode="fame")("X")
    raise SystemExit("FAIL: bad reward_mode accepted")
except ValueError:
    pass
print("ENV_FACTORY_OK")

# --- linear policy: inference on an offline-built observation ---
obs_env = TextMMOEnv("RunnerObs")
obs = obs_env._build_obs()
mask = obs_env.valid_action_mask()
lin = make_linear_policy(epsilon=0.0)
a = lin(obs, "RunnerObs", mask)
assert isinstance(a, int) and 0 <= a < N_ACTIONS, a
print("LINEAR_POLICY_OK")

# --- torch policy: same seam (lazy torch import) ---
tch = make_torch_policy(epsilon=0.0)
a = tch(obs, "RunnerObs", mask)
assert isinstance(a, int) and 0 <= a < N_ACTIONS, a
print("TORCH_POLICY_OK")


class _MaskEnv:
    def valid_action_mask(self):
        return [1] * N_ACTIONS

    async def reset(self):
        await asyncio.sleep(0)
        return {"o": 0}

    async def step(self, action):
        await asyncio.sleep(0)
        return ({"o": 1}, 0.5, True, {})


async def _run_once(task):
    gen = task.run()
    async for _ev in gen:
        task.cancel()
        await gen.aclose()
        break
    return task


# --- 3-arg policy receives the mask ---
seen = {}


def _p3(obs, aid, mask):
    seen.update(aid=aid, mask=list(mask))
    return 0


at3 = asyncio.run(_run_once(AgentTask("r3", _MaskEnv(), _p3, max_steps=2)))
assert seen["aid"] == "r3" and len(seen["mask"]) == N_ACTIONS
assert at3.steps == 1
print("MASK_ARITY_OK")

# --- 2-arg policy still works (arity probe falls back) ---
at2 = asyncio.run(_run_once(AgentTask("r2", _MaskEnv(), lambda o, a: 0, max_steps=2)))
assert at2.steps == 1
print("LEGACY_ARITY_OK")

# --- #183: torch quest-reward targets fire on all four chains' turn-ins ---
sys.path.insert(
    0,
    os.path.join(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
        ),
        "torch_agents",
    ),
)
from torch_farm import Runner as TorchRunner  # noqa: E402

_farm = types.SimpleNamespace(
    args=types.SimpleNamespace(
        name_prefix="T", url="ws://x", spawn_spread=False, reward_formula=None
    ),
    agent=types.SimpleNamespace(
        intrinsic_accept=1.0,
        intrinsic_progress=2.0,
        rnd_lambda=0,
        _rnd_weight=lambda: 0.0,
    ),
    spawn_rooms=[],
    spawn_room_for=lambda index: None,
)
_tr = TorchRunner(0, _farm)
# A legacy args object has no her flag; construction and a step must keep
# the flag-off behavior instead of raising AttributeError (#39).
assert getattr(_farm.args, "her", False) is False
assert _tr.achieved == [0.0] * len(GOAL_AXES)
assert _tr.transition_targets({"gold_raw": 0}, [], {})[3] == 0.0
_info_all = {
    "quest": {
        "by_quest": {
            "guard_charm": {"turned_in": True},
            "delver": {"turned_in": True},
            "remedy": {"turned_in": True},
            "tonic": {"turned_in": True},
        }
    }
}
_gold, _loot, _pnl, _qr, _qi, _rnd = _tr.transition_targets(
    {"gold_raw": 0}, [], _info_all
)
assert _qr == float(
    QUESTS["guard_charm"]["reward_points"]
    + QUESTS["delver"]["reward_points"]
    + QUESTS["remedy"]["reward_points"]
    + QUESTS["tonic"]["reward_points"]
), _qr
assert _qi == 0.0 and _rnd == 0.0
_gold, _loot, _pnl, _qr0, _qi0, _rnd0 = _tr.transition_targets({"gold_raw": 0}, [], {})
assert _qr0 == 0.0
print("TORCH_QUEST_TARGETS_OK")

# --- #1421: market aux P&L credits a vanished order only when gold paid ---
from ml_env import market_net, srv  # noqa: E402

_net = market_net(10)
_iid = next(iter(srv.ITEM_DEFS))
_iname = srv.ITEM_DEFS[_iid]["name"]


def _market_runner():
    runner = TorchRunner(0, _farm)
    runner.prev_gold = 100.0
    runner.prev_orders = [{"id": 7, "item": _iid, "price": 10, "net": _net}]
    runner.market_pending_gold = 0.0
    return runner


def _market_pnl(runner, gold_raw, info, inv=()):
    _, _, pnl, _, _, _ = runner.transition_targets(
        {"gold_raw": gold_raw, "inv_names": list(inv)}, [], info
    )
    return pnl


# A cancel (or expiry) returns the item, not gold: it must book nothing even
# after unrelated gold arrived while the order was listed.
_cancel = _market_runner()
_listed = {"own_orders": [{"id": 7, "item": _iid, "price": 10}]}
assert _market_pnl(_cancel, 150.0, _listed) == 0.0
assert _market_pnl(_cancel, 200.0, _listed) == 0.0
assert _cancel.market_pending_gold == _net, _cancel.market_pending_gold
assert _market_pnl(_cancel, 200.0, {"own_orders": []}, inv=[_iname]) == 0.0
# A fill pays the after-tax net into the purse (the item does not return).
assert _market_pnl(_market_runner(), 100.0 + _net, {"own_orders": []}) == _net
# The fill and the snapshot that reveals it land on different steps, so the
# gold carries forward instead of being dropped.
_early = _market_runner()
assert _market_pnl(_early, 100.0 + _net, _listed) == 0.0
assert _market_pnl(_early, 100.0 + _net, {"own_orders": []}) == _net
# A buy fill the env reports is a real cost, not a silent step.
assert (
    _market_pnl(
        _market_runner(),
        88.0,
        {"market_fill": {"side": "buy", "cost": 12.0}, "own_orders": []},
    )
    == -12.0
)
# A sale on the same step as a buy is not hidden by the net outflow.
assert (
    _market_pnl(
        _market_runner(),
        100.0 + _net - 12.0,
        {"market_fill": {"side": "buy", "cost": 12.0}, "own_orders": []},
    )
    == _net - 12.0
)
# The env reports a market_buy_order fill when the bid is created and filled
# in one step: gold drops and the item arrives. A resting bid's later fill
# moves no gold at fill time and stays unreported.
_fenv = TextMMOEnv("stub")
_fenv._state["gold"] = 88.0
_fenv._state["inv_names"] = ["Sword"]
assert _fenv._detect_fill("market_buy_order", 100.0, []) == {
    "side": "buy",
    "cost": 12.0,
}
assert _fenv._detect_fill("attack", 100.0, []) is None
print("TORCH_MARKET_TARGETS_OK")

# --- torch plugin learn stores the done key (ported from #382): without
# it, TorchDQNAgent.learn() raises KeyError: 'done' once the batch fills ---
try:
    from ml.plugins import instantiate

    _tp = instantiate("torch", learn_every=1)
    _tenv = TextMMOEnv("stub")
    _fobs = _tenv._build_obs()
    for _ in range(32):
        _tp.learn(_fobs, 0, 1.0, _fobs, False)
    print("TORCH_LEARN_OK")
except ImportError as _e:
    print(f"TORCH_LEARN_SKIP (no torch: {_e})")

print("ALL_RUNNERS_OK")

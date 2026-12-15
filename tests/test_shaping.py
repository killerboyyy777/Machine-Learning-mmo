"""Transition shaper unit tests (architecture candidate 8).

Run from the repo root: python tests/test_shaping.py
No server and no torch: the shaper is pure bookkeeping over env info, so one
test covers the targets both training loops consume.
"""

import os
import sys
from types import SimpleNamespace

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "torch_agents"))

from ml_env import QUESTS, market_net, srv  # noqa: E402
from shaping import TransitionShaper  # noqa: E402


def _agent(**overrides):
    values = dict(
        intrinsic_accept=1.0,
        intrinsic_progress=2.0,
        rnd_bonus=lambda features: 0.25,
        _rnd_weight=lambda: 1.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_gold_and_loot():
    shaper = TransitionShaper()
    shaper.reset({"gold_raw": 10.0, "inv_names": []})
    shaped = shaper.shape(_agent(), {"gold_raw": 25.0, "inv_names": ["Sword"]}, [], {})
    assert (shaped.gold_delta, shaped.loot_delta) == (15.0, 1.0), shaped
    # Two new items in one step split the capped loot target.
    shaper.reset({"gold_raw": 10.0, "inv_names": []})
    shaped = shaper.shape(
        _agent(), {"gold_raw": 25.0, "inv_names": ["Sword", "Shield"]}, [], {}
    )
    assert (shaped.gold_delta, shaped.loot_delta) == (15.0, 0.5), shaped
    # A missing gold field keeps the last purse value, so no delta.
    shaped = shaper.shape(_agent(), {}, [], {})
    assert shaped.gold_delta == 0.0, shaped
    # The loot target is capped at one gold even when the purse is poorer.
    shaper.reset({"gold_raw": 0.0})
    shaped = shaper.shape(_agent(), {"gold_raw": 0.5, "inv_names": ["Sword"]}, [], {})
    assert shaped.loot_delta == 0.5, shaped
    print("GOLD_LOOT_OK")


def test_charm_loot():
    from ml_env import quest_charm_net

    shaper = TransitionShaper()
    shaper.reset({"gold_raw": 0.0})
    shaped = shaper.shape(
        _agent(),
        {"gold_raw": 0.0, "inv_names": []},
        [],
        {"quest": {"crafted_charm": True}},
    )
    assert shaped.loot_delta == float(quest_charm_net()), shaped.loot_delta
    print("CHARM_LOOT_OK")


_net = market_net(10)
_iid = next(iter(srv.ITEM_DEFS))
_iname = srv.ITEM_DEFS[_iid]["name"]


def _market_shaper():
    shaper = TransitionShaper()
    shaper.reset({"gold_raw": 100.0, "inv_names": []})
    shaper.prev_orders = [{"id": 7, "item": _iid, "price": 10, "net": _net}]
    return shaper


def _market_pnl(shaper, gold_raw, info, inv=()):
    shaped = shaper.shape(
        _agent(), {"gold_raw": gold_raw, "inv_names": list(inv)}, [], info
    )
    return shaped.market_pnl


def test_market_attribution():
    # A cancel (or expiry) returns the item, not gold: it books nothing even
    # after unrelated gold arrived while the order was listed.
    cancel = _market_shaper()
    listed = {"own_orders": [{"id": 7, "item": _iid, "price": 10}]}
    assert _market_pnl(cancel, 150.0, listed) == 0.0
    assert _market_pnl(cancel, 200.0, listed) == 0.0
    assert cancel.pending_gold == _net, cancel.pending_gold
    assert _market_pnl(cancel, 200.0, {"own_orders": []}, inv=[_iname]) == 0.0
    # A fill pays the after-tax net into the purse (the item does not return).
    assert _market_pnl(_market_shaper(), 100.0 + _net, {"own_orders": []}) == _net
    # The fill and the snapshot that reveals it land on different steps, so
    # the gold carries forward instead of being dropped.
    early = _market_shaper()
    assert _market_pnl(early, 100.0 + _net, listed) == 0.0
    assert _market_pnl(early, 100.0 + _net, {"own_orders": []}) == _net
    # A buy fill the env reports is a real cost, not a silent step.
    assert (
        _market_pnl(
            _market_shaper(),
            88.0,
            {"market_fill": {"side": "buy", "cost": 12.0}, "own_orders": []},
        )
        == -12.0
    )
    # A sale on the same step as a buy is not hidden by the net outflow.
    assert (
        _market_pnl(
            _market_shaper(),
            100.0 + _net - 12.0,
            {"market_fill": {"side": "buy", "cost": 12.0}, "own_orders": []},
        )
        == _net - 12.0
    )
    print("MARKET_ATTRIBUTION_OK")


def test_quest_targets():
    shaper = TransitionShaper()
    shaper.reset({"gold_raw": 0.0})
    info = {
        "quest": {
            "by_quest": {
                quest: {"turned_in": True}
                for quest in ("guard_charm", "delver", "remedy", "tonic")
            }
        }
    }
    shaped = shaper.shape(_agent(), {"gold_raw": 0.0}, [], info)
    expected = float(
        QUESTS["guard_charm"]["reward_points"]
        + QUESTS["delver"]["reward_points"]
        + QUESTS["remedy"]["reward_points"]
        + QUESTS["tonic"]["reward_points"]
    )
    assert shaped.quest_reward == expected, shaped.quest_reward
    assert shaped.guard_turned and shaped.delver_turned, shaped
    assert shaped.quest_intrinsic == 0.0 and shaped.rnd_bonus == 0.25, shaped
    print("QUEST_TARGETS_OK")


def test_intrinsic_and_rnd():
    shaper = TransitionShaper()
    shaper.reset({"gold_raw": 0.0})
    accepted = shaper.shape(
        _agent(),
        {"gold_raw": 0.0},
        [],
        {"quest": {"by_quest": {"remedy": {"accepted": True}}}},
    )
    assert accepted.quest_intrinsic == 1.0, accepted.quest_intrinsic
    ready = shaper.shape(
        _agent(), {"gold_raw": 0.0}, [], {"quest": {"delver_became_ready": True}}
    )
    assert ready.quest_intrinsic == 2.0, ready.quest_intrinsic
    crafted = shaper.shape(
        _agent(), {"gold_raw": 0.0}, [], {"quest": {"crafted_charm": True}}
    )
    assert crafted.quest_intrinsic == 2.0, crafted.quest_intrinsic
    accepted = shaper.shape(
        _agent(),
        {"gold_raw": 0.0},
        [],
        {
            "quest": {
                "by_quest": {
                    "guard_charm": {"accepted": True},
                    "delver": {"accepted": True},
                }
            }
        },
    )
    assert accepted.guard_accepted and accepted.delver_accepted, accepted
    assert accepted.quest_intrinsic == 1.0, accepted.quest_intrinsic
    assert not accepted.guard_turned and not accepted.delver_turned, accepted
    off = shaper.shape(_agent(_rnd_weight=lambda: 0.0), {"gold_raw": 0.0}, [], {})
    assert off.rnd_bonus == 0.0, off.rnd_bonus
    print("INTRINSIC_RND_OK")


def test_none_info_is_tolerated():
    """A custom env or plugin may return info=None; the shaper's contract
    (the `(info or {})` guard) must hold for the whole method (#1605)."""
    shaper = TransitionShaper()
    shaper.reset({"gold_raw": 10.0, "inv_names": []})
    shaped = shaper.shape(_agent(), {"gold_raw": 5.0, "inv_names": []}, [], None)
    assert shaped.market_pnl == 0.0, shaped
    assert shaped.quest_reward == 0.0, shaped
    print("NONE_INFO_OK")


def test_reset_reseeds():
    shaper = TransitionShaper()
    shaper.prev_gold = 99.0
    shaper.prev_inventory = {"Old"}
    shaper.prev_orders = [{"id": 1}]
    shaper.pending_gold = 5.0
    shaper.reset({"gold_raw": 7.0, "inv_names": ["Sword"]})
    assert (
        shaper.prev_gold,
        shaper.prev_inventory,
        shaper.prev_orders,
        shaper.pending_gold,
    ) == (7.0, {"Sword"}, [], 0.0)
    print("RESET_RESEEDS_OK")


def test_one_owner_in_the_torch_stack():
    """Neither loop may keep a private copy of the shaping policy."""
    for name in ("dqn_agent.py", "torch_farm.py"):
        with open(os.path.join(ROOT, "torch_agents", name), encoding="utf-8") as handle:
            source = handle.read()
        assert "attribute_market_pnl(" not in source, name
        assert "prev_inventory" not in source, name
        assert "TransitionShaper()" in source, name
    print("ONE_OWNER_OK")


test_gold_and_loot()
test_charm_loot()
test_market_attribution()
test_quest_targets()
test_intrinsic_and_rnd()
test_none_info_is_tolerated()
test_reset_reseeds()
test_one_owner_in_the_torch_stack()
print("ALL_SHAPING_OK")

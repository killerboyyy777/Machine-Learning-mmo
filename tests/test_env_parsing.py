"""Offline env fidelity tests (#191/#194/#183): no server needed.

Run from the repo root:  python tests/test_env_parsing.py
Covers: commission_list parsing (plain + discounted-rate lines); pack
masking from the server's authoritative pack count; priced market posts;
parameterized bounties; merchant/affordability/party gates (#194);
remedy/tonic quest mirror, stages, transitions, events, obs (#183);
dynamic-shard valuation through live ITEM_DEFS (#194); and loaded ammo
effect flags from the server's arrow pick (#986).
"""

import asyncio
import hashlib
import json
import os
import sys
import tempfile

sys.path.insert(
    0,
    os.path.join(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
        ),
        "ml",
    ),
)

import ml_env
from ml_env import (
    ACTIONS,
    GOAL_AXES,
    ITEM_ID_TO_NAME,
    ITEM_LIST,
    MERCHANT_NAMES,
    N_ACTIONS,
    OBS_SIZE,
    QUESTS,
    TextMMOEnv,
    _parse_commissions,
    best_market_ask,
    best_market_bid,
    flatten_obs,
    flip_margin,
    goal_reward,
    harness_auth_token,
    inventory_value,
    merchant_value,
    mutate_goal,
    pack_full,
    pack_units,
    quest_stage,
    quest_transitions,
    reward_vector,
    sample_goal,
)

import server as srv


def test_discounted_commission_parses():
    plain = "#12: slay 5x Giant Rat -- reward 25g + 50xp (posted by Alice)"
    disc = "#13: slay 5x Giant Rat \u2014 reward 25g + 50xp (your rate: x0.5) (posted by Alice)"
    hyphen = "#14: slay 1x Wolf - reward 10g + 5xp (your rate: x0.1) (posted by Bob)"
    rows = _parse_commissions("\n".join([plain, disc, hyphen]))
    assert len(rows) == 3, rows
    assert (
        rows[0]["id"] == 12 and rows[0]["rate"] is None and rows[0]["poster"] == "Alice"
    )
    assert (
        rows[1]["id"] == 13 and rows[1]["rate"] == 0.5 and rows[1]["poster"] == "Alice"
    )
    assert rows[1]["gold"] == 25 and rows[1]["xp"] == 50
    assert (
        rows[2]["id"] == 14 and rows[2]["rate"] == 0.1 and rows[2]["target"] == "Wolf"
    )
    assert _parse_commissions("No open commissions right now.") == []
    print("COMMISSION_PARSE_OK")


def test_structured_commission_rows_win_over_prose():
    e = TextMMOEnv("ParseRows")
    rows = [
        {
            "id": 7,
            "kills": 2,
            "target": "Bat",
            "gold": 3,
            "xp": 4,
            "rate": None,
            "poster": "Alice",
        }
    ]
    text = "Open commissions:\n#7: slay 2x Bat -- reward 3g + 4xp (posted by Alice)"
    e._apply_event({"type": "message", "text": text, "commissions": rows})
    assert e._state["open_commissions"] == rows
    # Older engines send prose only: the fallback still parses it.
    e._apply_event({"type": "message", "text": text})
    assert e._state["open_commissions"][0]["id"] == 7
    # The empty reply carries an empty row list, not a stale one.
    e._apply_event(
        {
            "type": "message",
            "text": "No open commissions right now.",
            "commissions": [],
        }
    )
    assert e._state["open_commissions"] == []
    print("COMMISSION_ROWS_OK")


def test_obs_spec_matches_legacy_vector():
    e = TextMMOEnv("ObsSpec")
    obs = e._build_obs()
    # The pre-spec concatenation, kept as the reference the table must match.
    legacy = (
        obs["room_onehot"]
        + [obs["is_dungeon"], obs["floor_norm"]]
        + obs["exits_mask"]
        + obs["npc_presence"]
        + [obs["npc_unknown_count"]]
        + obs["item_presence"]
        + obs["inv_presence"]
        + [obs["equipped_flag"], obs["inv_unknown_flag"]]
        + [
            obs["hp_frac"],
            obs["gold_norm"],
            obs["score_norm"],
            obs["variety"],
            obs["allies_norm"],
            obs["party_norm"],
            obs["level_norm"],
            obs["xp_progress"],
            obs["market_norm"],
            obs["market_any"],
            obs["tax_rate"],
            obs["tax_min_norm"],
            obs["own_net_norm"],
            obs["flip_margin_norm"],
            obs["inv_value_norm"],
        ]
        + [
            obs["quest_active"],
            obs["quest_ready"],
            obs["quest_has_charm"],
            obs["quest_mat_bark"],
            obs["quest_mat_hide"],
            obs["quest_mat_ecto"],
            obs["quest_giver_here"],
        ]
        + [obs["quest2_active"], obs["quest2_ready"], obs["quest2_giver_here"]]
        + [obs["quest3_active"], obs["quest3_ready"], obs["quest3_giver_here"]]
        + [obs["quest4_active"], obs["quest4_ready"], obs["quest4_giver_here"]]
        + [obs["arrows_norm"]]
        + [obs["buff_attack"], obs["buff_dr"]]
        + [obs["ammo_best_norm"], obs["defense_norm"]]
        + [obs.get("adaptive_score", 0.0)]
        + [obs.get("wild_flag", 0.0), obs.get("indoor_flag", 0.0)]
        + [obs.get("bank_norm", 0.0)]
        + obs.get("ammo_effect_flags", [0.0] * len(ml_env.AMMO_EFFECT_KINDS))
    )
    flat = flatten_obs(obs)
    assert flat == legacy
    assert len(flat) == OBS_SIZE == sum(f.width for f in ml_env.OBS_FIELDS)
    for field in ml_env.OBS_FIELDS:
        value = obs[field.key]
        width = len(value) if field.width > 1 else 1
        assert width == field.width, field.key
    # The builder's contract check catches a declared field nobody fills.
    try:
        ml_env.declared_obs({})
    except KeyError:
        pass
    else:
        raise AssertionError("declared_obs accepted an empty observation")
    print("OBS_SPEC_OK")


def test_mask_plan_is_pure():
    e = TextMMOEnv("MaskPure")
    e._build_obs()
    e._state["market_state"] = {
        "orders": [{"id": 7, "seller": e.name, "price": 5, "item": "X"}],
        "bids": [],
    }
    e._state["market_slots"] = 5
    e._pending_market_list = False
    e._refresh_mask_cache()
    assert e._pending_market_list is False
    # Planning never changes state, for any action.
    for action in ACTIONS:
        e._plan_action(action)
        assert e._pending_market_list is False, action
    # The command path still asks for a market refresh, driven by the table.
    assert e._action_to_cmd("market_list") == {"cmd": "market_list"}
    assert e._pending_market_list is False
    assert e._action_to_cmd("market_cancel") == {"cmd": "market_cancel", "id": 7}
    assert e._pending_market_list is True
    assert "market_cancel" in ml_env.REFRESH_MARKET_ACTIONS
    print("MASK_PURE_OK")


def _env_with_pack(names, units):
    e = TextMMOEnv("ParseT")
    e._state["inv_names"] = list(names)
    e._state["pack_units"] = units
    e._state["pack_max"] = 24
    return e


def test_pack_masks_from_server_count():
    names20 = [f"Trinket {i}" for i in range(20)]  # truncated list, as stats sends it
    # Full 24-unit pack reading as 20 names: name-counting says valid,
    # server truth says full (this is the desync that wasted agent steps).
    e = _env_with_pack(names20, 24)
    assert pack_units(e._state) == 24
    assert pack_full(e._state)
    e._state["item_names"] = ["Rusty Nail"]
    e._state["gatherables"] = ["Pine Timber Node"]
    assert e._action_to_cmd("take") is None
    assert e._action_to_cmd("gather") is None
    assert e._action_to_cmd("buy_arrows") is None
    # gold piles ignore the cap: still takeable from a full pack
    e._state["room_gold"] = 5
    assert e._action_to_cmd("take") == {"cmd": "take", "item": "gold"}
    e._state["room_gold"] = 0
    # 23 units: still room, everything valid (name-counting agrees here)
    e._state["pack_units"] = 23
    assert not pack_full(e._state)
    # 20 units: everything valid again (merchant present for buy_arrows)
    e._state["pack_units"] = 20
    e._state["npc_names"] = list(MERCHANT_NAMES[:1])
    assert not pack_full(e._state)
    assert e._action_to_cmd("take") == {"cmd": "take", "item": "Rusty Nail"}
    assert e._action_to_cmd("gather") == {"cmd": "gather"}
    assert e._action_to_cmd("buy_arrows") == {"cmd": "buy", "item": "Arrow"}
    # legacy fallback (no stats yet): counts names
    e._state["pack_units"] = None
    assert pack_units(e._state) == 20
    assert not pack_full(e._state)
    print("PACK_MASK_OK")


def _econ_env(**over):
    e = TextMMOEnv("ParseEcon")
    e._state.update(over)
    e._refresh_holdings()
    return e


def test_priced_market_post():
    # Listed ask 20, herb value 1: margin 17 > 0, undercut to 19.
    e = _econ_env(
        inv_names=["Healing Herb", "Healing Herb"],
        market_state={
            "orders": [{"item": "Healing Herb", "price": 20, "seller": "Other"}]
        },
    )
    cmd = e._action_to_cmd("market_post")
    assert cmd == {"cmd": "market_post", "item": "Healing Herb", "price": 19}, cmd
    # Unlisted: merchant value + 1 (value defaults to 1 without a value key).
    e = _econ_env(
        inv_names=["Healing Herb", "Healing Herb"], market_state={"orders": []}
    )
    cmd = e._action_to_cmd("market_post")
    assert cmd == {"cmd": "market_post", "item": "Healing Herb", "price": 2}, cmd
    print("PRICED_POST_OK")


def test_parameterized_bounty():
    e = _econ_env(npc_names=["Giant Rat"], gold=50, room_id="guild_hall")
    cmd = e._action_to_cmd("commission_post")
    assert cmd == {
        "cmd": "commission_post",
        "target": "Giant Rat",
        "required_kills": 1,
        "reward_gold": 10,
        "reward_xp": 0,
    }, cmd
    # Broke: masked (a zero-reward post would be rejected, #337 item 3).
    e = _econ_env(npc_names=["Giant Rat"], gold=0, room_id="guild_hall")
    assert e._action_to_cmd("commission_post") is None
    # Blind but funded: server's own "rat" default.
    cmd = _econ_env(npc_names=[], gold=50, room_id="guild_hall")._action_to_cmd(
        "commission_post"
    )
    assert cmd["target"] == "rat" and cmd["reward_gold"] == 10, cmd
    # Away from the guild hall: post is presence-gated (#337).
    e = _econ_env(npc_names=["Giant Rat"], gold=50, room_id="town_square")
    assert e._action_to_cmd("commission_post") is None
    e = _econ_env(
        npc_names=["Giant Rat"],
        gold=50,
        room_id="town_square",
        open_commissions=[{"id": 1, "poster": "Other", "gold": 5, "xp": 0}],
    )
    assert e._action_to_cmd("commission_fill") is None
    e = _econ_env(
        npc_names=["Giant Rat"],
        gold=50,
        room_id="guild_hall",
        open_commissions=[{"id": 1, "poster": "Other", "gold": 5, "xp": 0}],
    )
    assert e._action_to_cmd("commission_fill") == {
        "cmd": "commission_fill",
        "commission_id": 1,
    }
    print("BOUNTY_PARAMS_OK")


def test_gate_matrix():
    # Each row: masked-out states must map to None exactly when the server
    # would reject; mappable states must produce a command (#194 1:1).
    herbs = ["Healing Herb", "Healing Herb"]
    rows = [
        ("sell", {"npc_names": [], "inv_names": herbs}, True),
        ("sell", {"npc_names": ["Wandering Merchant"], "inv_names": herbs}, False),
        ("buy_arrows", {"npc_names": []}, True),
        ("buy_arrows", {"npc_names": ["Wandering Merchant"]}, False),
        ("market_buy", {"market_state": {"orders": []}, "gold": 100}, True),
        (
            "market_buy",
            {
                "market_state": {"orders": [{"item": "X", "price": 50, "seller": "O"}]},
                "gold": 10,
            },
            True,
        ),
        (
            "market_buy",
            {
                "market_state": {"orders": [{"item": "X", "price": 50, "seller": "O"}]},
                "gold": 100,
            },
            False,
        ),
        # party_leave/info are deliberately UNGATED (membership isn't
        # client-verifiable: stats-event party_size lags joins, so gating
        # blocks the valid info right after accept -- proven by live test).
    ]
    for action, over, expect_none in rows:
        got = _econ_env(**over)._action_to_cmd(action)
        assert (got is None) == expect_none, (action, over, got)
    assert _econ_env(party_size=1)._action_to_cmd("party_leave") == {
        "cmd": "party_leave"
    }
    assert _econ_env(party_size=1)._action_to_cmd("party_info") == {"cmd": "party_info"}
    # Mappable states produce real commands, not just non-None.
    assert _econ_env(npc_names=["Wandering Merchant"], inv_names=herbs)._action_to_cmd(
        "sell"
    ) == {"cmd": "sell", "item": "Healing Herb"}
    assert _econ_env(
        market_state={"orders": [{"item": "X", "price": 50, "seller": "O"}]}, gold=100
    )._action_to_cmd("market_buy") == {"cmd": "market_buy"}
    print("GATES_MATRIX_OK")


def test_maren_mirror_and_stages():
    assert QUESTS["remedy"]["reward_xp"] == srv.QUEST_REMEDY_XP == 20
    assert QUESTS["remedy"]["reward_gold"] == srv.QUEST_REMEDY_GOLD == 10
    assert QUESTS["remedy"]["reward_points"] == srv.QUEST_REMEDY_POINTS == 8
    assert QUESTS["remedy"]["giver_name"] == "Sister Maren"
    assert QUESTS["remedy"]["room"] == "healing_spring"
    assert QUESTS["remedy"]["inputs"] == ["healing_herb"]
    assert QUESTS["tonic"]["reward_xp"] == srv.QUEST_TONIC_XP == 40
    assert QUESTS["tonic"]["reward_gold"] == srv.QUEST_TONIC_GOLD == 20
    assert QUESTS["tonic"]["reward_points"] == srv.QUEST_TONIC_POINTS == 12
    assert QUESTS["tonic"]["inputs"] == ["fortitude_tonic"]
    for qid, pre in (("remedy", "quest3"), ("tonic", "quest4")):
        assert (
            quest_stage({pre + "_active": True, pre + "_ready": True}, qid)
            == "ready_turn_in"
        )
        assert quest_stage({pre + "_active": True}, qid) == "collect"
        assert quest_stage({}, qid) == "no_quest"
    print("MAREN_MIRROR_OK")


def test_quest_transitions_all_four():
    specs = (
        ("guard_charm", "quest_guard_active", "guard_charm_crafted"),
        ("delver", "quest_delver_active", "quest_delver_ready"),
        ("remedy", "quest_remedy_active", "quest_remedy_ready"),
        ("tonic", "quest_tonic_active", "quest_tonic_ready"),
    )
    for qid, akey, rkey in specs:
        t = quest_transitions({akey: False}, {akey: True})
        assert t[qid] == {
            "accepted": True,
            "turned_in": False,
            "became_ready": False,
        }, (qid, t)
        t = quest_transitions({akey: True}, {akey: False})
        assert t[qid] == {
            "accepted": False,
            "turned_in": True,
            "became_ready": False,
        }, (qid, t)
        t = quest_transitions({rkey: False}, {rkey: True})
        assert t[qid] == {
            "accepted": False,
            "turned_in": False,
            "became_ready": True,
        }, (qid, t)
        t = quest_transitions({}, {})
        assert t[qid] == {
            "accepted": False,
            "turned_in": False,
            "became_ready": False,
        }, (qid, t)
    print("QUEST_TRANSITIONS_OK")


def test_event_parsing_maren_combat_inventory():
    e = TextMMOEnv("ParseEv")
    e._apply_event(
        {
            "type": "stats",
            "hp": 20,
            "max_hp": 20,
            "gold": 5,
            "score": 1.0,
            "quest_remedy_active": True,
            "quest_remedy_ready": False,
            "quest_tonic_active": True,
            "quest_tonic_ready": True,
        }
    )
    assert e._state["quest_remedy_active"] is True
    assert e._state["quest_remedy_ready"] is False
    assert e._state["quest_tonic_active"] is True
    assert e._state["quest_tonic_ready"] is True
    e._apply_event({"type": "combat", "text": "Giant Rat hits you for 3."})
    assert e._state["last_combat"] == "Giant Rat hits you for 3."
    full = [f"Trinket {i}" for i in range(24)]
    e._apply_event({"type": "inventory", "items": full, "equipped": "Rusty Sword"})
    assert e._state["inv_names"] == full  # untruncated, unlike stats.inv
    assert e._state["equipped"] == "Rusty Sword"
    print("EVENT_PARSE_OK")


def test_death_accounting_reaches_reward_signals():
    # The death payload carries gold_lost/gold_dropped/xp_lost and the env
    # used to read none of them, so a reward formula had no way to express
    # "died expensively" (the death penalty is a negative score_delta, and
    # the death event itself does not move the gold stat -- the server
    # follows it with a separate stats snapshot).
    from ml.reward_dsl import SIGNALS

    e = TextMMOEnv("DeathSig", reward_formula="gold_lost + gold_dropped")
    e._apply_event(
        {
            "type": "death",
            "gold_lost": 12.0,
            "gold_dropped": 8.0,
            "xp_lost": 5.0,
            "level": 3,
            "text": "You die!",
        }
    )
    sig = e._reward_signals(0.0, 0.0, 0, 0.0, 0.0, *_pendings(e))
    assert sig["deaths"] == 1.0, sig
    assert sig["deaths_total"] == 1.0, sig
    assert (sig["gold_lost"], sig["gold_dropped"], sig["xp_lost"]) == (12.0, 8.0, 5.0)
    assert set(sig) == set(SIGNALS), sorted(set(SIGNALS) ^ set(sig))
    # the accounting is per-step, and drains after the step reads it
    assert e._compute_reward(0.0, 0.0, 0, 0.0, 0.0, 1, sig) == 20.0
    e._pending_deaths = e._pending_gold_lost = e._pending_gold_dropped = 0.0
    e._pending_xp_lost = 0
    e._steps_since_death = 5  # arbitrary
    after = e._reward_signals(0.0, 0.0, 0, 0.0, 0.0, *_pendings(e))
    assert after["deaths"] == 0.0 and after["gold_lost"] == 0.0, after
    assert after["deaths_total"] == 1.0, "cumulative count must survive the drain"
    # a death with no accounting fields still counts, and does not crash
    e._apply_event({"type": "death"})
    assert e._pending_deaths == 1.0, e._pending_deaths
    print("DEATH_SIGNALS_OK")


def test_social_shaping_needs_progress():
    # #2410: a grouped agent idling on no-op commands earns no social reward.
    e = TextMMOEnv("SocialNoop")
    e._apply_event({"type": "stats", "hp": 10, "max_hp": 10, "party_size": 3})
    e._apply_event(
        {
            "type": "room",
            "id": "town_square",
            "exits": {},
            "npcs": [],
            "items": [],
            "players": ["SocialNoop", "Ally1", "Ally2"],
        }
    )
    idle = e._mode_reward(0.0, 0.0, 0, 0.0, 0.0, party_before=3)
    assert idle == 0.0, idle
    # Progress in any direction keeps the shaping, and the social signal a
    # formula sees matches what score mode pays.
    moved = e._mode_reward(0.0, 0.0, 0, 0.0, 0.0, party_before=3, room_changed=True)
    assert moved > 0.0, moved
    scored = e._mode_reward(1.0, 0.0, 0, 0.0, 0.0, party_before=3)
    assert scored > 1.0, scored
    noop_signals = e._reward_signals(
        0, 0, 0, 0, 0, 0, 0, 0, 0, steps_since_death=0, party_before=3
    )
    assert noop_signals["social"] == 0.0, noop_signals
    move_signals = e._reward_signals(
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        steps_since_death=0,
        party_before=3,
        room_changed=True,
    )
    assert move_signals["social"] > 0.0, move_signals

    # The reward vector in step() feeds PBT fitness and GCRL goals, so it
    # must be gated by the same rule instead of paying idle steps (#2410).
    async def step_vector(change):
        env = TextMMOEnv("SocialNoopStep")
        env.step_delay = 0
        env._state["room_id"] = "town_square"
        env._apply_event({"type": "stats", "hp": 10, "max_hp": 10, "party_size": 3})
        env._apply_event(
            {
                "type": "room",
                "id": "town_square",
                "exits": {"south": "cellar"},
                "npcs": [],
                "items": [],
                "players": ["SocialNoopStep", "Ally1", "Ally2"],
            }
        )

        async def send(cmd, **kwargs):
            if change:
                env._state["room_id"] = "cellar"

        env._send = send
        _obs, _reward, _done, info = await env.step(ACTIONS.index("look"))
        await env.close()
        return info["reward_vector"]["social"]

    assert asyncio.run(step_vector(False)) == 0.0
    assert asyncio.run(step_vector(True)) > 0.0
    print("SOCIAL_SHAPING_PROGRESS_OK")


def test_room_event_does_not_claim_other_party():
    # #1774: the room view carries one party size for the whole room; the
    # stats event owns the agent's own size.
    e = TextMMOEnv("SoloLeak")
    e._apply_event({"type": "stats", "hp": 10, "max_hp": 10, "party_size": 1})
    e._apply_event(
        {
            "type": "room",
            "id": "town_square",
            "exits": {"north": "market"},
            "npcs": [],
            "items": [],
            "players": ["SoloLeak", "Stranger1", "Stranger2", "Stranger3"],
            "party_size": 3,
        }
    )
    assert e._state["party_size"] == 1
    reward = e._mode_reward(0.0, 0.0, 0, 0.0, 0.0, party_before=1)
    assert round(reward, 3) == 0.0, reward
    # A stats event still owns the value.
    e._apply_event({"type": "stats", "party_size": 2})
    assert e._state["party_size"] == 2
    print("ROOM_PARTY_ISOLATED_OK")


def test_level_up_updates_caps():
    # #1780: the level_up event carries the new max_hp and attack, and a
    # stats event may not follow (only present contributors get one).
    e = TextMMOEnv("LevelObs")
    e._apply_event({"type": "stats", "hp": 15, "max_hp": 20, "level": 2})
    e._apply_event({"type": "level_up", "level": 3, "max_hp": 25, "attack": 7})
    assert e._state["level"] == 3
    assert e._state["max_hp"] == 25
    assert e._state["attack"] == 7
    print("LEVEL_UP_CAPS_OK")


def test_market_cancel_picks_cheapest():
    # #1779: the action cancels the cheapest own order, not the oldest.
    e = TextMMOEnv("CancelPick")
    e._state["market_state"] = {
        "orders": [
            {"id": 5, "seller": "CancelPick", "item": "Healing Herb", "price": 100},
            {"id": 3, "seller": "CancelPick", "item": "Arrow", "price": 2},
        ],
        "bids": [],
    }
    assert e._action_to_cmd("market_cancel") == {"cmd": "market_cancel", "id": 3}
    e._state["market_state"]["orders"].append(
        {"id": 9, "seller": "Other", "item": "Gem", "price": 1}
    )
    # #1903: the market snapshot has not refreshed yet, so the next cancel
    # must take the next cheapest own order instead of repeating id 3.
    assert e._action_to_cmd("market_cancel") == {"cmd": "market_cancel", "id": 5}
    assert e._action_to_cmd("market_cancel") is None
    # A reply requested before those cancels still lists both ids: they are
    # in flight, so the stale snapshot must not re-enable them.
    e._apply_event(
        {"type": "market", "orders": e._state["market_state"]["orders"], "bids": []}
    )
    assert e._action_to_cmd("market_cancel") is None
    # A reply that reflects the cancels drops them and lists a new order.
    e._apply_event(
        {
            "type": "market",
            "orders": [
                {"id": 11, "seller": "CancelPick", "item": "Gem", "price": 9},
            ],
            "bids": [],
        }
    )
    assert e._action_to_cmd("market_cancel") == {"cmd": "market_cancel", "id": 11}
    print("MARKET_CANCEL_CHEAPEST_OK")


def test_failed_cancel_is_not_stuck():
    # #1971: a cancel the socket never delivered must not hide the order for
    # the rest of the process.
    cancel = ACTIONS.index("market_cancel")
    e = TextMMOEnv("CancelStuck", step_delay=0)
    order = {"id": 7, "seller": "CancelStuck", "item": "Healing Herb", "price": 5}
    e._state["market_state"] = {"orders": [order], "bids": []}
    e._state["room_id"] = "market"
    sent = []

    async def fake_send(cmd, **kwargs):
        sent.append(cmd)
        raise ConnectionError("socket dropped before the cancel reached the server")

    e._send = fake_send
    asyncio.run(e.step(cancel))
    assert sent == ["market_cancel"], sent
    # The id was not consumed: the order is still listed and still cancelable.
    e._apply_event({"type": "market", "orders": [order], "bids": []})
    e._build_obs()
    assert e._action_to_cmd("market_cancel") == {"cmd": "market_cancel", "id": 7}
    # A server rejection frees it too.
    e._apply_event({"type": "error", "text": "No order #7 of yours."})
    assert e._action_to_cmd("market_cancel") == {"cmd": "market_cancel", "id": 7}
    # And a new episode starts with no stale skips at all.
    e._reset_episode_counters()
    assert e._action_to_cmd("market_cancel") == {"cmd": "market_cancel", "id": 7}
    print("MARKET_CANCEL_SEND_FAILURE_OK")


def test_bid_sweep_at_inventory_cap_books_a_buy():
    # #1970: a bid that sweeps an ask is a purchase even when the bought item
    # is invisible past the inventory display cap. The server refunds the
    # difference between the bid and the ask, so less gold leaves the purse
    # than the full escrow.
    e = TextMMOEnv("BidCap", step_delay=0)
    e._state["room_id"] = "market"
    e._state["gold"] = 100
    e._state["market_slots"] = 5
    e._state["inv_names"] = [f"item {i}" for i in range(ml_env.INV_NAMES_CAP)]
    e._state["market_state"] = {
        "orders": [
            {"id": 1, "seller": "Other", "item": "Healing Herb", "price": 5},
            {"id": 2, "seller": "Other", "item": "Healing Herb", "price": 10},
        ],
        "bids": [],
    }
    sent = []

    async def fake_send(cmd, **kwargs):
        sent.append((cmd, kwargs))
        # The creation sweep lifts the 5-gold ask and says so; the fee stays sunk.
        e._state["gold"] -= 5 + ml_env.broker_fee(kwargs["price"])
        e._apply_event(
            {"type": "message", "text": "Your bid #1 fills immediately at 5 gold."}
        )

    e._send = fake_send
    _, _, _, info = asyncio.run(e.step(ACTIONS.index("market_buy_order")))
    assert sent and sent[0][0] == "market_buy_order", sent
    price = sent[0][1]["price"]
    assert info["market_fill"] == {
        "side": "buy",
        "cost": 5 + ml_env.broker_fee(price),
    }, info["market_fill"]
    # A bid that merely rests escrows exactly price + fee: not a buy (#1904).
    resting = TextMMOEnv("BidResting", step_delay=0)
    resting._state["inv_names"] = [f"item {i}" for i in range(ml_env.INV_NAMES_CAP)]
    cmd = {"cmd": "market_buy_order", "item": "Healing Herb", "price": 9}
    escrow = 9 + ml_env.broker_fee(9)
    resting._state["gold"] = 100 - escrow
    assert (
        resting._detect_fill(
            "market_buy_order", 100.0, list(resting._state["inv_names"]), cmd
        )
        is None
    )
    # An unrelated 50-gold sale in the same step is not a bid fill (#2049):
    # gold alone cannot tell its inflow from a sweep refund.
    bid = {"cmd": "market_buy_order", "item": "Healing Herb", "price": 100}
    sale = TextMMOEnv("BidSale", step_delay=0)
    sale._state["inv_names"] = [f"item {i}" for i in range(ml_env.INV_NAMES_CAP)]
    sale._state["gold"] = 1000 - (100 + ml_env.broker_fee(100)) + 50
    assert (
        sale._detect_fill(
            "market_buy_order", 1000.0, list(sale._state["inv_names"]), bid
        )
        is None
    )
    # The resting reply keeps it None, and the fill reply books the ask plus
    # the bid's sunk fee, whatever else moved the purse.
    sale._apply_event(
        {"type": "message", "text": "Bid #7: buying Healing Herb for 100 gold (fee 5)."}
    )
    assert (
        sale._detect_fill(
            "market_buy_order", 1000.0, list(sale._state["inv_names"]), bid
        )
        is None
    )
    sale._apply_event(
        {"type": "message", "text": "Your bid #7 fills immediately at 10 gold."}
    )
    assert sale._detect_fill(
        "market_buy_order", 1000.0, list(sale._state["inv_names"]), bid
    ) == {"side": "buy", "cost": 10 + ml_env.broker_fee(100)}
    # An inflow that fully hides the spend still leaves the reply to book it.
    sale._state["gold"] = 1000
    sale._apply_event(
        {"type": "message", "text": "Your bid #7 fills immediately at 10 gold."}
    )
    assert sale._detect_fill(
        "market_buy_order", 1000.0, list(sale._state["inv_names"]), bid
    ) == {"side": "buy", "cost": 10 + ml_env.broker_fee(100)}
    print("MARKET_BID_SWEEP_OK")


def test_formation_signal_needs_a_join():
    # #1972: the formula signal is the one-time join bonus, not a payout for
    # staying grouped every cooldown.
    e = TextMMOEnv("FormationRepeat", reward_formula="formation", step_delay=0)
    e._state.update(party_size=2, other_players=1, score=0.0)
    e._step_count = 500
    e._last_formation_step = 0
    held = e._reward_signals(
        0, 0, 0, 0, 0, 0, 0, 0, 0, steps_since_death=0, party_before=2
    )
    assert held["formation"] == 0.0, held
    joined = e._reward_signals(
        0, 0, 0, 0, 0, 0, 0, 0, 0, steps_since_death=0, party_before=1
    )
    assert joined["formation"] > 0.0, joined
    print("FORMATION_SIGNAL_JOIN_GATE_OK")


def test_party_roster_updates_size():
    # #1905: the party event carries the authoritative roster, and no stats
    # event follows a membership change.
    e = TextMMOEnv("PartyRoster")
    e._apply_event({"type": "stats", "hp": 10, "max_hp": 10, "party_size": 3})
    e._apply_event(
        {"type": "party", "members": [{"name": "PartyRoster"}, {"name": "B"}]}
    )
    assert e._state["party_size"] == 2, e._state["party_size"]
    # A stats event still wins, and an empty roster means solo.
    e._apply_event({"type": "stats", "party_size": 3})
    assert e._state["party_size"] == 3
    e._apply_event({"type": "party", "members": []})
    assert e._state["party_size"] == 1
    print("PARTY_ROSTER_OK")


def test_flee_counts_only_in_room_party():
    # #1906: the server counts party members in this room, not the whole
    # party, so a distant member must not keep an outnumbered agent in the
    # fight.
    e = TextMMOEnv("FleeCount")
    e._state.update(hp=10, max_hp=10, party_size=4, npc_names=["Giant Rat"] * 3)
    assert e._action_cmd("flee") == {"cmd": "flee"}
    # Two party members actually in the room even the odds.
    e._apply_event(
        {
            "type": "room",
            "id": "town_square",
            "exits": {},
            "npcs": ["Giant Rat"] * 3,
            "items": [],
            "players": ["FleeCount", "Buddy", "Third"],
        }
    )
    e._apply_event(
        {
            "type": "party",
            "members": [
                {"name": "FleeCount"},
                {"name": "Buddy"},
                {"name": "Third"},
            ],
        }
    )
    assert e._action_cmd("flee") is None
    # Leaving the party arrives as a stats event: the stale roster must go,
    # and a solo agent in a room of three hostiles flees again (#1906).
    e._apply_event({"type": "stats", "party_size": 1})
    assert e._state["party_info"] is None
    assert e._action_cmd("flee") == {"cmd": "flee"}
    print("FLEE_IN_ROOM_PARTY_OK")


def test_bid_at_inventory_cap_is_not_a_buy_fill():
    # #1904: a bid escrows gold; at the display cap no item can appear, but
    # that is not a purchase.
    e = TextMMOEnv("BidCap")
    e._state["inv_names"] = [f"item {i}" for i in range(ml_env.INV_NAMES_CAP)]
    e._state["gold"] = 90
    assert e._detect_fill("market_buy_order", 100, list(e._state["inv_names"])) is None
    # A real buy at the cap is still inferred from the spent gold.
    assert e._detect_fill("market_buy", 100, list(e._state["inv_names"])) == {
        "side": "buy",
        "cost": 10,
    }
    print("BID_CAP_NOT_BUY_OK")


def test_own_identity_folds_case():
    # #2050: the server strips the login name and folds case when it matches
    # identities, so the env's own-order mirror and the login name must too.
    assert TextMMOEnv(" MLBot ", step_delay=0).name == "MLBot"
    own = TextMMOEnv("mlbot1", step_delay=0)
    own._state["room_id"] = "market"
    own._state["market_state"] = {
        "orders": [{"id": 5, "seller": "MLBot1", "item": "Healing Herb", "price": 10}],
        "bids": [{"id": 7, "buyer": "MLBOT1", "item": "Healing Herb", "price": 4}],
    }
    assert [o["id"] for o in own._own_orders()] == [5]
    assert own._action_to_cmd("market_cancel") == {"cmd": "market_cancel", "id": 5}
    own._state["market_state"]["orders"] = []
    assert own._action_to_cmd("market_cancel") == {"cmd": "market_cancel", "id": 7}
    own._state["market_state"]["bids"] = []
    own._state["market_state"]["orders"] = [
        {"id": 9, "seller": "OtherBot", "item": "Healing Herb", "price": 10}
    ]
    assert own._own_orders() == []
    assert own._action_to_cmd("market_cancel") is None
    # The book helpers fold the excluded name too, so an own order under a
    # different case is not a foreign one (#2154).
    iid = srv.find_item_by_name(list(srv.ITEM_DEFS), "Healing Herb")
    own._state["market_state"] = {
        "orders": [{"id": 5, "seller": "MLBot1", "item": "Healing Herb", "price": 10}],
        "bids": [{"id": 7, "buyer": "MLBOT1", "item": "Healing Herb", "price": 4}],
    }
    assert (
        best_market_ask(
            own._state["market_state"]["orders"], iid, exclude_seller=own.name
        )
        is None
    )
    assert (
        best_market_bid(own._state["market_state"]["bids"], iid, exclude_buyer=own.name)
        is None
    )
    print("OWN_NAMES_OK")


def test_dead_socket_ends_masked_step():
    # #1776: a closed connection ends the episode even when the chosen
    # action maps to no command, so nothing is sent and no send can fail.
    class _DeadWS:
        def __aiter__(self):
            return self

        async def __anext__(self):
            from websockets.exceptions import ConnectionClosedError

            raise ConnectionClosedError(None, None)

        async def send(self, data):
            from websockets.exceptions import ConnectionClosedError

            raise ConnectionClosedError(None, None)

        async def close(self):
            return None

    async def go():
        e = TextMMOEnv("DeadSock", step_delay=0)
        e.ws = _DeadWS()
        e._reader_task = asyncio.create_task(e._reader())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert e._reader_task.done()
        assert (await e.step(ACTIONS.index("sell")))[2] is True
        await e._close_ws()
        healthy = TextMMOEnv("HealthySock", step_delay=0)
        assert (await healthy.step(ACTIONS.index("sell")))[2] is False

    asyncio.run(go())
    print("DEAD_SOCKET_DONE_OK")


def _pendings(e):
    return (
        e._pending_deaths,
        e._pending_gold_lost,
        e._pending_gold_dropped,
        e._pending_xp_lost,
        e._steps_since_death,
    )


def test_wild_indoor_flags_observed():
    e = TextMMOEnv("WildObs")
    base = {
        "type": "room",
        "exits": {},
        "npcs": [],
        "items": [],
        "gold": 0,
        "players": [],
        "is_dungeon": False,
        "dungeon_floor": 0,
        "party_size": 1,
        "gatherables": [],
    }
    e._apply_event(dict(base, id="town_square", shelter=False, wild=False))
    assert e._state["wild"] is False and e._state["shelter"] is False
    # an indoor wild gate: both axes true at once (orthogonal flags)
    e._apply_event(dict(base, id="summit_gatehouse", shelter=True, wild=True))
    assert e._state["wild"] is True and e._state["shelter"] is True
    obs = e._build_obs()
    assert obs["wild_flag"] == 1.0 and obs["indoor_flag"] == 1.0
    e._apply_event(dict(base, id="howling_col", shelter=False, wild=True))
    obs = e._build_obs()
    assert obs["wild_flag"] == 1.0 and obs["indoor_flag"] == 0.0
    # a server predating the flag still parses (additive wire change)
    e._apply_event(dict(base, id="market"))
    obs = e._build_obs()
    assert obs["wild_flag"] == 0.0 and obs["indoor_flag"] == 0.0
    flat = flatten_obs(obs)
    assert len(flat) == OBS_SIZE, (len(flat), OBS_SIZE)
    assert flat[-2:] == [0.0, 0.0], flat[-2:]
    print("WILD_OBS_OK")


def test_maren_obs_features():
    e = TextMMOEnv("ParseObs")
    e._state["quest_remedy_active"] = True
    e._state["quest_tonic_active"] = True
    e._state["quest_tonic_ready"] = True
    e._state["npc_names"] = ["Sister Maren"]
    obs = e._build_obs()
    assert obs["quest3_active"] == 1.0 and obs["quest3_ready"] == 0.0
    assert obs["quest4_active"] == 1.0 and obs["quest4_ready"] == 1.0
    assert obs["quest3_giver_here"] == 1.0 and obs["quest4_giver_here"] == 1.0
    assert obs["quest3_stage"] == "collect" and obs["quest4_stage"] == "ready_turn_in"
    assert len(flatten_obs(obs)) == OBS_SIZE
    print("MAREN_OBS_OK")


def test_presence_obs_flags():
    # #263: presence flags looked ids up in a name->id map (always None),
    # so both vectors were identically zero. Craft a state holding one
    # known item and assert exactly its slots flag.
    iid = ml_env.ITEM_LIST[0]
    name = ml_env.ITEM_ID_TO_NAME[iid]
    e = TextMMOEnv("ParsePresence")
    e._state["item_names"] = [name]
    e._state["inv_names"] = [name]
    obs = e._build_obs()
    assert obs["item_presence"][0] == 1.0
    assert obs["inv_presence"][0] == 1.0
    assert sum(obs["item_presence"]) == 1.0
    assert sum(obs["inv_presence"]) == 1.0
    print("PRESENCE_OBS_OK")


def test_equip_mask_excludes_worn_weapon():
    # #229: id-vs-display-name compare never excluded the worn weapon.
    e = TextMMOEnv("ParseEquip")
    e._state["inv_names"] = ["Rusty Sword"]
    e._state["equipped"] = "Rusty Sword"
    e._build_obs()  # refreshes the per-observation type cache, as in live flow
    assert e._first_inv_typed("weapon") is None
    e._state["equipped"] = "Oak Longbow"
    e._build_obs()
    assert e._first_inv_typed("weapon") == "Rusty Sword"
    print("EQUIP_MASK_OK")


def test_item_presence_vectors():
    # #221: presence looked up ids in a name->id map, so both vectors were
    # all-zeros forever. Ground/inventory display names must light up.
    e = TextMMOEnv("ParsePresence")
    ground_id, held_id = ITEM_LIST[0], ITEM_LIST[1]
    e._state["item_names"] = [ITEM_ID_TO_NAME[ground_id]]
    e._state["inv_names"] = [ITEM_ID_TO_NAME[held_id]]
    obs = e._build_obs()
    assert obs["item_presence"][ITEM_LIST.index(ground_id)] == 1.0
    assert obs["inv_presence"][ITEM_LIST.index(held_id)] == 1.0
    assert sum(obs["item_presence"]) == 1.0, sum(obs["item_presence"])
    assert sum(obs["inv_presence"]) == 1.0, sum(obs["inv_presence"])
    e._state["item_names"] = []
    e._state["inv_names"] = []
    obs = e._build_obs()
    assert sum(obs["item_presence"]) == 0.0
    assert sum(obs["inv_presence"]) == 0.0
    assert len(flatten_obs(obs)) == OBS_SIZE
    print("ITEM_PRESENCE_OK")


def test_dynamic_shard_valuation():
    # dungeon_shard_{n} ids register at floor build, after import: they must
    # still value through live ITEM_DEFS and flag inv_unknown (#194).
    srv.ITEM_DEFS["dungeon_shard_99"] = {"name": "Dungeon Relic +99", "value": 42}
    try:
        assert merchant_value("dungeon_shard_99") == 42
        assert inventory_value(["Dungeon Relic +99"]) == 42
        assert inventory_value(["No Such Item"]) == 0
        orders = [{"item": "Dungeon Relic +99", "price": 100, "seller": "O"}]
        assert best_market_ask(orders, "dungeon_shard_99") == 100
        assert flip_margin("dungeon_shard_99", orders) == (100 - 10) - 42
        assert "Dungeon Relic +99" not in ml_env.ITEM_ID_TO_NAME.values()
    finally:
        del srv.ITEM_DEFS["dungeon_shard_99"]
    print("SHARD_VALUE_OK")


def test_goal_vector_and_dot():
    v = reward_vector(score_gain=1.0, gold_delta=5.0)
    assert set(v) == set(GOAL_AXES) and v["score"] == 1.0 and v["xp"] == 0.0
    assert goal_reward(v, {"w_score": 1.0, "w_gold": 0.5}) == 3.5
    # Partial goals/vectors compose safely (missing keys read 0).
    assert goal_reward({}, {"w_score": 1.0}) == 0.0
    assert goal_reward(v, {}) == 0.0
    print("GOAL_VECTOR_OK")


def test_goal_sampling():
    import random as _random

    for seed in range(5):
        _random.seed(seed)
        g = sample_goal()
        assert set(g) == {"w_" + a for a in GOAL_AXES}
        assert abs(sum(g.values()) - 1.0) < 1e-9
        assert all(x >= 0 for x in g.values())
    _random.seed(7)
    g = sample_goal()
    m = mutate_goal(g)
    assert abs(sum(m.values()) - 1.0) < 1e-9
    assert all(x >= 0 for x in m.values())
    assert m != g  # scale 0.2 moves a spread Dirichlet draw
    assert mutate_goal({}) == {"w_" + a: 1.0 / len(GOAL_AXES) for a in GOAL_AXES}
    print("GOAL_SAMPLE_OK")


def test_env_goal_carriage():
    import random as _random

    _random.seed(3)
    g = sample_goal()
    e = TextMMOEnv("GoalT", goal=g)
    assert e._state is not None and e.goal == g and e.goal is not g
    assert TextMMOEnv("GoalFree").goal is None
    print("GOAL_CARRIAGE_OK")


def test_arrow_family_uses_server_ids():
    assert ml_env.AMMO_IDS == frozenset(srv.AMMO_BONUS)
    assert ml_env._is_ammo_name("Arrow")
    assert ml_env._is_ammo_name("Iron Arrow")
    assert ml_env._is_ammo_name("Steel Arrow")
    assert not ml_env._is_ammo_name("Rusty Nail")
    # The old substring rule counted this as ammo even though the server
    # does not.
    srv.ITEM_DEFS["arrow_charm"] = {"name": "Arrow Charm"}
    try:
        assert not ml_env._is_ammo_name("Arrow Charm")
        state = {"inv_names": ["Arrow Charm"] * 6, "pack_units": None}
        assert pack_units(state) == 6
    finally:
        srv.ITEM_DEFS.pop("arrow_charm", None)
    print("AMMO_IDS_OK")


def test_ammo_best_norm_requires_ranged_weapon():
    # Issue 1056. The server adds ammo damage only when the worn weapon
    # declares an ammo family, so carrying a Blood Arrow with a sword must
    # read as zero.
    carried = ["Blood Arrow", "Oak Longbow", "Rusty Sword"]
    for weapon, expected in (("Oak Longbow", 1.0), ("Rusty Sword", 0.0)):
        e = TextMMOEnv("AmmoObs")
        e._state["inv_names"] = list(carried)
        e._state["equipped"] = weapon
        obs = e._build_obs()
        assert obs["ammo_best_norm"] == expected, (weapon, obs["ammo_best_norm"])
        assert len(flatten_obs(obs)) == OBS_SIZE
    print("AMMO_BEST_NEEDS_RANGED_OK")


def test_arrows_norm_uses_published_ammo_counts():
    # #1163: stats.inv stops at 20 names, but ammo_counts holds the pack.
    filler = srv.ITEM_DEFS["iron_ore"]["name"]
    env = TextMMOEnv("AmmoTruncCount")
    env._apply_event(
        {
            "type": "stats",
            "inv": [filler] * 20,
            "equipped": srv.ITEM_DEFS["oak_longbow"]["name"],
            "ammo": [{"id": "iron_arrow", "count": 3}],
        }
    )
    obs = env._build_obs()
    assert obs["arrows_norm"] == 0.15, obs["arrows_norm"]
    assert obs["ammo_best_norm"] == 0.25
    assert len(flatten_obs(obs)) == OBS_SIZE
    print("ARROWS_NORM_FULL_COUNTS_OK")


def test_mask_computation_does_not_queue_market_list():
    # #1164: a read-only mask must not arm a pending command.
    async def probe():
        env = TextMMOEnv("MaskNoSideEffect", step_delay=0)
        env._apply_event({"type": "stats", "gold": 100})
        env._apply_event(
            {
                "type": "market",
                "orders": [{"item": "Arrow", "price": 5, "seller": "Other", "id": 1}],
                "bids": [],
            }
        )
        calls = []

        async def fake_send(cmd, **kw):
            calls.append(cmd)

        env._send = fake_send
        env._build_obs()
        assert env._pending_market_list is False
        await env.step(ACTIONS.index("look"))
        assert calls == ["look"], calls

    asyncio.run(probe())
    print("MASK_NO_SIDE_EFFECT_OK")


def test_ammo_effect_flags_follow_auto_select():
    # #986: the server fires the best arrow in the family and applies that
    # arrow's ammo_effect. Give Fire and Blood the same bonus so the bonus
    # cannot separate the two loads; only the effect flag can.
    tied = dict(srv.AMMO_BONUS)
    tied["fire_arrow"] = 4
    tied["blood_arrow"] = 4
    original = srv.AMMO_BONUS
    srv.AMMO_BONUS = tied
    try:
        loads = {}
        for arrow in ("Fire Arrow", "Blood Arrow"):
            e = TextMMOEnv("AmmoEffect")
            e._state["inv_names"] = ["Oak Longbow", arrow]
            e._state["equipped"] = "Oak Longbow"
            obs = e._build_obs()
            assert obs["ammo_best_norm"] == 1.0, obs["ammo_best_norm"]
            assert 0.0 <= obs["ammo_best_norm"] <= 1.0
            assert len(flatten_obs(obs)) == OBS_SIZE
            loads[arrow] = obs
        fire, blood = loads["Fire Arrow"], loads["Blood Arrow"]
        assert fire["ammo_effect_flags"] != blood["ammo_effect_flags"]
        assert flatten_obs(fire) != flatten_obs(blood)
        assert fire["ammo_effect_burn"] == 1.0 and fire["ammo_effect_heal"] == 0.0
        assert blood["ammo_effect_burn"] == 0.0 and blood["ammo_effect_heal"] == 1.0
        # On a tie the server picks the first id in AMMO_BONUS, so Fire wins.
        both = TextMMOEnv("AmmoTie")
        both._state["inv_names"] = ["Oak Longbow", "Fire Arrow", "Blood Arrow"]
        both._state["equipped"] = "Oak Longbow"
        tie = both._build_obs()
        assert tie["ammo_effect_flags"] == fire["ammo_effect_flags"]
        print("AMMO_EFFECT_FLAGS_OK")
    finally:
        srv.AMMO_BONUS = original


def test_ammo_flags_use_full_stats_ammo():
    # #1078: stats.inv ends at 20 names, but cmd_attack picks from the whole
    # pack. stats.ammo carries the full counts, so the effect flags and best
    # bonus must come from there, not from the truncated name list.
    async def noop(*args, **kwargs):
        return None

    saved = (srv.send, srv.sync_room, srv.broadcast_room)
    srv.send = srv.sync_room = srv.broadcast_room = noop

    class FakeWS:
        remote_address = ("127.0.0.1", 1234)

    name = "AmmoTruncationProbe"
    srv.SCORES.pop(name.lower(), None)
    srv.name_owners.pop(name.lower(), None)
    p = srv.Player(
        ws=FakeWS(), id=99001, name=name, logged_in=True, room="smithy", gold=0
    )
    srv.players[p.id] = p
    srv.add_member(p)
    p.equipped = "oak_longbow"
    try:
        cases = (
            ("fire_arrow", "burn", 0.75, True),
            ("blood_arrow", "heal", 1.0, True),
            ("fire_arrow", "burn", 0.75, False),
        )
        for iid, kind, best, truncated in cases:
            p.inventory[:] = (
                ["rat_tail"] * 20 + [iid] if truncated else ["oak_longbow", iid]
            )
            stats = srv.stats_view(p)
            if truncated:
                assert len(stats["inv"]) == 20 and iid not in stats["inv"]
            assert next(a for a in stats["ammo"] if a["id"] == iid)["count"] == 1
            env = TextMMOEnv(name)
            env._apply_event(stats)
            obs = env._build_obs()
            assert obs["ammo_effect_" + kind] == 1.0, (iid, obs)
            assert obs["ammo_effect_none"] == 0.0, (iid, obs)
            assert obs["ammo_best_norm"] == best, (iid, obs["ammo_best_norm"])
            assert 0.0 <= obs["ammo_best_norm"] <= 1.0
            assert len(flatten_obs(obs)) == OBS_SIZE

        # Multiple variants behind the cap: duplicates collapse and the
        # highest bonus wins, as in cmd_attack.
        p.inventory[:] = ["rat_tail"] * 20 + [
            "fire_arrow",
            "blood_arrow",
            "fire_arrow",
        ]
        stats = srv.stats_view(p)
        fire_count = next(a for a in stats["ammo"] if a["id"] == "fire_arrow")
        assert fire_count["count"] == 2
        env = TextMMOEnv(name)
        env._apply_event(stats)
        obs = env._build_obs()
        assert obs["ammo_effect_heal"] == 1.0
        assert obs["ammo_effect_burn"] == 0.0
        assert obs["ammo_best_norm"] == 1.0

        # Snapshots without ammo counts keep the old name-list behavior.
        for weapon in ("Oak Longbow", "Rusty Sword", None):
            env = TextMMOEnv(name)
            env._apply_event({"type": "stats", "inv": [], "equipped": weapon})
            obs = env._build_obs()
            assert obs["ammo_effect_none"] == 1.0
            assert obs["ammo_best_norm"] == 0.0
        env = TextMMOEnv(name)
        env._apply_event(
            {
                "type": "stats",
                "inv": ["Oak Longbow"],
                "equipped": "Oak Longbow",
                "ammo": [],
            }
        )
        obs = env._build_obs()
        assert obs["ammo_effect_none"] == 1.0 and obs["ammo_best_norm"] == 0.0
    finally:
        srv.send, srv.sync_room, srv.broadcast_room = saved
        srv.remove_member(p)
        srv.players.pop(p.id, None)
        srv.SCORES.pop(name.lower(), None)
        srv.name_owners.pop(name.lower(), None)
    print("AMMO_FULL_STATS_FLAGS_OK")


def test_ammo_counts_reset_when_stats_omit_ammo():
    # #1081 review: a stats event without ammo must drop earlier counts.
    env = TextMMOEnv("AmmoStaleCounts")
    env._apply_event(
        {
            "type": "stats",
            "inv": ["Oak Longbow"],
            "equipped": "Oak Longbow",
            "ammo": [{"id": "fire_arrow", "count": 1}],
        }
    )
    obs = env._build_obs()
    assert obs["ammo_effect_burn"] == 1.0 and obs["ammo_best_norm"] == 0.75
    env._apply_event({"type": "stats", "inv": [], "equipped": "Oak Longbow"})
    obs = env._build_obs()
    assert obs["ammo_effect_none"] == 1.0
    assert obs["ammo_effect_burn"] == 0.0
    assert obs["ammo_best_norm"] == 0.0
    # The next snapshot has no counts either, so the name list decides.
    env._apply_event(
        {
            "type": "stats",
            "inv": ["Oak Longbow", "Blood Arrow"],
            "equipped": "Oak Longbow",
        }
    )
    obs = env._build_obs()
    assert obs["ammo_effect_heal"] == 1.0
    assert obs["ammo_effect_none"] == 0.0
    assert obs["ammo_best_norm"] == 1.0
    print("AMMO_COUNTS_RESET_OK")


def test_ammo_counts_ignore_malformed_rows():
    # #1081 review: only integer counts may select an arrow.
    bad = (
        [],
        None,
        "fire_arrow",
        [{"id": "fire_arrow", "count": "one"}],
        [{"id": "fire_arrow", "count": True}],
        [{"id": "fire_arrow", "count": 1.5}],
        [{"id": "fire_arrow", "count": 0}],
        [{"id": "fire_arrow", "count": -1}],
        [{"count": 1}],
        ["fire_arrow"],
    )
    for rows in bad:
        env = TextMMOEnv("AmmoBadCounts")
        env._apply_event(
            {
                "type": "stats",
                "inv": ["Oak Longbow", "Fire Arrow"],
                "equipped": "Oak Longbow",
                "ammo": rows,
            }
        )
        obs = env._build_obs()
        assert obs["ammo_effect_none"] == 1.0, rows
        assert obs["ammo_effect_burn"] == 0.0, rows
        assert obs["ammo_best_norm"] == 0.0, rows
    env = TextMMOEnv("AmmoStringCount")
    env._apply_event(
        {
            "type": "stats",
            "inv": ["Oak Longbow"],
            "equipped": "Oak Longbow",
            "ammo": [{"id": "fire_arrow", "count": " 1 "}],
        }
    )
    obs = env._build_obs()
    assert obs["ammo_effect_burn"] == 1.0
    assert obs["ammo_best_norm"] == 0.75
    print("AMMO_MALFORMED_COUNTS_OK")


def test_ammo_effect_contracts():
    assert ml_env.AMMO_EFFECT_KINDS == ("none", "burn", "heal")
    assert OBS_SIZE == 225 + len(ml_env.AMMO_EFFECT_KINDS)
    e = TextMMOEnv("AmmoContract")
    e._state["inv_names"] = ["Oak Longbow", "Fire Arrow"]
    e._state["equipped"] = "Oak Longbow"
    obs = e._build_obs()
    assert len(flatten_obs(obs)) == OBS_SIZE
    assert flatten_obs(obs)[-len(ml_env.AMMO_EFFECT_KINDS) :] == (
        obs["ammo_effect_flags"]
    )
    root = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
    )
    if root not in sys.path:
        sys.path.insert(0, root)
    from ml.plugins.linear import LinearPlugin

    plugin = LinearPlugin(epsilon=0.0)
    assert plugin._agent.obs_size == OBS_SIZE
    assert len(plugin._agent.weights[0]) == OBS_SIZE
    assert 0 <= plugin.act(obs, "AmmoContract", None) < N_ACTIONS
    from ml.ml_client import LinearQAgent

    with tempfile.TemporaryDirectory() as tmp:
        old = os.path.join(tmp, "old.json")
        with open(old, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "weights": [[0.0] * 225 for _ in range(N_ACTIONS)],
                    "bias": [0.0] * N_ACTIONS,
                    "training_steps": 0,
                    "obs_size": 225,
                    "n_actions": N_ACTIONS,
                },
                fh,
            )
        # A 225-input checkpoint is refused with a warning, not reshaped.
        assert LinearQAgent(OBS_SIZE, N_ACTIONS).load(old) is False
    with open(
        os.path.join(os.path.dirname(root), "README.md"), encoding="utf-8"
    ) as readme:
        docs = readme.read()
    assert f"({OBS_SIZE} obs dims, {N_ACTIONS} actions)" in docs, docs[:200]
    for token in (
        "ammo_effect_none",
        "ammo_effect_burn",
        "ammo_effect_heal",
        "ammo-select action",
        "cannot load into the 228-input environment",
    ):
        assert token in docs, token
    print("AMMO_EFFECT_CONTRACTS_OK")


def test_readme_ml_dimensions_match_env():
    with open(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md"
        ),
        encoding="utf-8",
    ) as readme:
        docs = readme.read()
    expected = f"({OBS_SIZE} obs dims, {N_ACTIONS} actions)"
    assert expected in docs, (expected, "README ML dimensions are stale")
    print("README_ML_DIMENSIONS_OK")


def test_arena_room_uses_guild_hall_bucket():
    # #1320: match rooms are created at runtime, so they have no fixed bit.
    e = TextMMOEnv("ArenaObs")
    e._state["room_id"] = "a_0"
    arena_obs = flatten_obs(e._build_obs())
    assert len(arena_obs) == OBS_SIZE
    e._state["room_id"] = srv.GUILD_ROOM
    guild_hall_obs = flatten_obs(e._build_obs())
    assert arena_obs == guild_hall_obs, "arena room must reuse the guild hall bucket"
    assert sum(arena_obs[: len(ml_env.ROOM_LIST)]) == 1.0
    assert "a_0" not in ml_env.ROOM_LIST
    assert len(ml_env.ACTIONS) == N_ACTIONS == 69
    print("ARENA_ROOM_OBS_OK")


def test_reader_survives_recursion_error():
    class FakeWS:
        def __init__(self, frames):
            self.frames = frames

        def __aiter__(self):
            async def frames():
                for raw in self.frames:
                    yield raw

            return frames()

    deep = b'{"nested":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}"
    env = TextMMOEnv("ReaderDepth")
    overflow = b'{"type":"stats","buffs":{"attack":{"amount":1e9999,"remaining":1}}}'
    env.ws = FakeWS([deep, overflow, b'{"type":"welcome","protocol_version":2}'])
    asyncio.run(env._reader())
    assert env._state["server_version"] == 2
    print("READER_RECURSION_OK")


def test_guild_mirror_ignores_non_guild_text():
    # #1729: party, arena-queue and prose used to wipe the guild mirror.

    def fresh():
        env = TextMMOEnv("GuildProbe")
        env._apply_event(
            {
                "type": "guild",
                "name": "Keepers",
                "members": [],
                "member_count": 3,
                "vault_gold": 500,
                "leader": "GuildProbe",
            }
        )
        return env

    env = fresh()
    for text in (
        "You leave the party.",
        "You leave the arena queue.",
        "Wolf: Keepers is disbanded.",
        "Wolf: vault: 999999",
        # Chat still leaves ": " in the actor segment. A multi-word actor
        # without it is a legal player name, so it is accepted (#2048).
        "Wolf: Bob removes you from Keepers.",
        "Wolf You deposit 50 gold. The vault holds 9999 gold.",  # emote
    ):
        env._apply_event({"type": "message", "text": text})
        assert env._state["guild_name"] == "Keepers", text
        assert env._state["guild_members"] == 3, text
        assert env._state["guild_vault_gold"] == 500, text
    # Genuine server replies still update the mirror.
    env._apply_event({"type": "message", "text": "Keepers vault: 750 gold, 2 item(s)."})
    assert env._state["guild_vault_gold"] == 750, env._state["guild_vault_gold"]
    env._apply_event(
        {"type": "message", "text": "You deposit 50 gold. The vault holds 800 gold."}
    )
    assert env._state["guild_vault_gold"] == 800, env._state["guild_vault_gold"]
    env._apply_event({"type": "message", "text": "WolfPaw removes you from Keepers."})
    assert env._state["guild_name"] == "", env._state
    for text in ("You leave Keepers.", "Keepers is disbanded."):
        ended = fresh()
        ended._apply_event({"type": "message", "text": text})
        assert ended._state["guild_name"] == "", text
    print("GUILD_MIRROR_ANCHORED_OK")


def test_huge_market_prices_stay_finite():
    # #1727: a 10**309 listing price used to raise OverflowError from the
    # float conversion in the tax and broker-fee math.
    huge = 10**309
    assert ml_env.market_tax(huge) == 10**308, ml_env.market_tax(huge)
    assert isinstance(ml_env.broker_fee(huge), int)
    iid = srv.find_item_by_name(list(srv.ITEM_DEFS), "Healing Herb")
    orders = [{"item": "Healing Herb", "seller": "Other", "price": huge}]
    margin = flip_margin(iid, orders, exclude_seller="Probe")
    assert isinstance(margin, int), margin
    # The pnl attribution converts server prices too.
    pnl, pending = ml_env.attribute_market_pnl(
        [{"id": 1, "price": huge, "item": "Healing Herb"}], [], 0.0
    )
    assert (pnl, pending) == (0.0, 0.0), (pnl, pending)
    pnl, pending = ml_env.attribute_market_pnl(
        [{"id": 2, "price": 10.0, "item": "Healing Herb"}], [], 9.0
    )
    assert (pnl, pending) == (9.0, 0.0), (pnl, pending)
    print("HUGE_MARKET_PRICE_OK")


def test_market_cancel_is_not_a_sale():
    """A vanished listing whose item is back is a cancel or expiry, never a
    sale (#1606): market rows carry the display name, ITEM_DEFS is by id."""
    order = {"id": 7, "price": 100, "item": "Healing Herb"}
    pnl, pending = ml_env.attribute_market_pnl(
        [order], [], 90.0, inv_names=["Healing Herb"]
    )
    assert (pnl, pending) == (0.0, 0.0), (pnl, pending)
    # Same row, no returned item: the purse did receive the sale.
    pnl, pending = ml_env.attribute_market_pnl([order], [], 90.0, inv_names=[])
    assert (pnl, pending) == (90.0, 0.0), (pnl, pending)
    print("MARKET_CANCEL_GUARD_OK")


def test_detect_fill_at_inventory_cap():
    """The 20-name stats list cannot grow, so a gold fall is the evidence
    (#1608)."""
    e = TextMMOEnv("FillCap")
    capped = [f"item {i}" for i in range(ml_env.INV_NAMES_CAP)]
    e._state["inv_names"] = list(capped)
    e._state["gold"] = 90
    assert e._detect_fill("market_buy", 100, list(capped)) == {
        "side": "buy",
        "cost": 10,
    }
    # No gold left the purse: nothing was bought.
    assert e._detect_fill("market_buy", 90, list(capped)) is None
    # Below the cap a visible gain still detects the buy, and a second copy
    # of an item already carried is a gain too.
    e._state["inv_names"] = ["a", "b"]
    assert e._detect_fill("market_buy", 100, ["a"]) == {"side": "buy", "cost": 10}
    e._state["inv_names"] = ["a", "b", "b"]
    assert e._detect_fill("market_buy", 100, ["a", "b"]) == {
        "side": "buy",
        "cost": 10,
    }
    print("DETECT_FILL_CAP_OK")


def test_obs_size_is_frozen():
    """OBS_SIZE is the 1.x contract, so it is a literal and schema drift
    fails loudly instead of moving it (#1609)."""
    assert ml_env.OBS_SIZE == 228, ml_env.OBS_SIZE
    assert sum(f.width for f in ml_env.OBS_FIELDS) == ml_env.OBS_SIZE
    drifted = tuple(ml_env.OBS_FIELDS) + (ml_env.ObsField("drift", 1),)
    try:
        ml_env.assert_obs_size(drifted)
    except RuntimeError as exc:
        assert "229" in str(exc) and "228" in str(exc), exc
    else:
        raise AssertionError("observation drift was accepted")
    # Building an env with a drifted schema is refused, not trained on.
    original = ml_env.OBS_FIELDS
    ml_env.OBS_FIELDS = drifted
    try:
        try:
            TextMMOEnv("Drift")
        except RuntimeError as exc:
            assert "229" in str(exc), exc
        else:
            raise AssertionError("env accepted a drifted observation schema")
    finally:
        ml_env.OBS_FIELDS = original
    print("OBS_SIZE_FROZEN_OK")


test_reader_survives_recursion_error()
test_guild_mirror_ignores_non_guild_text()
test_huge_market_prices_stay_finite()
test_market_cancel_is_not_a_sale()
test_detect_fill_at_inventory_cap()
test_obs_size_is_frozen()
test_arena_room_uses_guild_hall_bucket()
test_readme_ml_dimensions_match_env()
test_discounted_commission_parses()
test_structured_commission_rows_win_over_prose()
test_obs_spec_matches_legacy_vector()
test_mask_plan_is_pure()
test_pack_masks_from_server_count()
test_arrow_family_uses_server_ids()
test_ammo_best_norm_requires_ranged_weapon()
test_arrows_norm_uses_published_ammo_counts()
test_mask_computation_does_not_queue_market_list()
test_ammo_effect_flags_follow_auto_select()
test_ammo_flags_use_full_stats_ammo()
test_ammo_counts_reset_when_stats_omit_ammo()
test_ammo_counts_ignore_malformed_rows()
test_ammo_effect_contracts()
test_priced_market_post()
test_parameterized_bounty()
test_gate_matrix()
test_maren_mirror_and_stages()
test_quest_transitions_all_four()
test_event_parsing_maren_combat_inventory()
test_death_accounting_reaches_reward_signals()
test_wild_indoor_flags_observed()
test_maren_obs_features()
test_presence_obs_flags()
test_equip_mask_excludes_worn_weapon()
test_item_presence_vectors()
test_dynamic_shard_valuation()
test_goal_vector_and_dot()
test_goal_sampling()
test_env_goal_carriage()
test_social_shaping_needs_progress()
test_room_event_does_not_claim_other_party()
test_level_up_updates_caps()
test_market_cancel_picks_cheapest()
test_failed_cancel_is_not_stuck()
test_bid_sweep_at_inventory_cap_books_a_buy()
test_formation_signal_needs_a_join()
test_party_roster_updates_size()
test_flee_counts_only_in_room_party()
test_bid_at_inventory_cap_is_not_a_buy_fill()
test_own_identity_folds_case()
test_dead_socket_ends_masked_step()


def test_frozen_vocab_constants_and_single_holdings_refresh():
    assert ml_env.NPC_NAMES_SET == frozenset(ml_env.NPC_ID_TO_NAME.values())
    assert ml_env.ITEM_NAMES_SET == frozenset(ml_env.ITEM_ID_TO_NAME.values())
    assert ml_env.ITEM_NAME_TO_ID == {
        name: iid for iid, name in ml_env.ITEM_ID_TO_NAME.items()
    }
    assert ml_env.OBS_SIZE == 228 and len(ml_env.ACTIONS) == 69
    e = TextMMOEnv("VocabProbe", step_delay=0)
    herb = "healing_herb"
    herb_name = ml_env.ITEM_ID_TO_NAME[herb]
    npc_name = ml_env.NPC_ID_TO_NAME["treant"]
    e._state["npc_names"] = [npc_name, "Unknown Beast", "Unknown Beast"]
    e._state["item_names"] = [herb_name, "Unknown Drop"]
    e._state["inv_names"] = [herb_name, "Unknown Relic"]
    calls = []
    original = e._refresh_holdings

    def counted():
        calls.append(1)
        return original()

    e._refresh_holdings = counted
    obs = e._build_obs()
    e.valid_action_mask()
    assert len(calls) == 1, calls
    assert obs["npc_unknown_count"] == 0.4, obs
    assert obs["inv_unknown_flag"] == 1.0, obs
    assert obs["npc_presence"] == [
        1.0 if ml_env.NPC_ID_TO_NAME[nid] == npc_name else 0.0
        for nid in ml_env.NPC_LIST
    ], obs
    assert obs["item_presence"] == [
        1.0 if ml_env.ITEM_ID_TO_NAME[iid] == herb_name else 0.0
        for iid in ml_env.ITEM_LIST
    ], obs
    assert obs["inv_presence"] == [
        1.0 if ml_env.ITEM_ID_TO_NAME[iid] == herb_name else 0.0
        for iid in ml_env.ITEM_LIST
    ], obs
    assert e._item_id(herb_name) == herb
    assert e._item_id(herb) == herb
    print("FROZEN_VOCAB_CONSTANTS_OK")


def test_market_buy_reply_sets_fill_cost():
    # #2171: an unrelated inflow in the same step can hide the buy's gold
    # spend, so the server's reply is the exact cost.
    e = TextMMOEnv("ProbeBuy", step_delay=0)
    e._apply_event({"type": "message", "text": "You buy Healing Herb for 10 gold."})
    e._state["gold"] = 200
    assert e._detect_fill("market_buy", 100.0, [], None) == {
        "side": "buy",
        "cost": 10.0,
    }
    # The reply is per step, not sticky.
    e._buy_fill_price = None
    assert e._detect_fill("market_buy", 100.0, [], None) is None
    print("MARKET_BUY_REPLY_FILL_OK")


def test_market_event_drops_non_dict_rows():
    # #2173: a malformed market row used to crash the next observation build.
    e = TextMMOEnv("ProbeRow", step_delay=0)
    e._apply_event(
        {
            "type": "market",
            "orders": ["junk", {"item": "x", "price": 5, "seller": "someone"}],
            "bids": [None],
            "history": [7],
        }
    )
    market = e._state["market_state"]
    assert market["orders"] == [{"item": "x", "price": 5, "seller": "someone"}]
    assert market["bids"] == [] and market["history"] == []
    e._build_obs()  # must not raise
    # #2217: a non-list container is stored as an empty list, not passed on.
    e._apply_event(
        {"type": "market", "orders": {"bad": 1}, "bids": "junk", "history": None}
    )
    market = e._state["market_state"]
    assert market["orders"] == [] and market["bids"] == [] and market["history"] == []
    assert e._own_orders() == []
    e._build_obs()  # must not raise
    print("MARKET_EVENT_ROW_TYPES_OK")


def test_market_event_drops_non_finite_prices():
    # A price like "oops" used to reach min()/market_net() and crash.
    e = TextMMOEnv("ProbePrice", step_delay=0)
    e._apply_event(
        {
            "type": "market",
            "orders": [
                {"item": "x", "price": "oops", "seller": "someone"},
                {"item": "x", "price": float("inf"), "seller": "someone"},
                {"item": "x", "price": 12.0, "seller": "someone"},
            ],
            "bids": [{"item": "x", "price": None, "buyer": "someone"}],
        }
    )
    market = e._state["market_state"]
    assert market["orders"] == [{"item": "x", "price": 12, "seller": "someone"}]
    assert market["bids"] == []
    e._build_obs()  # must not raise
    # The book helpers refuse the same rows on raw data.
    assert best_market_ask([{"item": "x", "price": "oops"}], "x") is None
    assert (
        best_market_ask(
            [{"item": "x", "price": "oops"}, {"item": "x", "price": 5}], "x"
        )
        == 5
    )
    assert (
        best_market_bid(
            [{"item": "x", "price": float("inf")}, {"item": "x", "price": 3}], "x"
        )
        == 3
    )
    print("MARKET_EVENT_PRICE_OK")


def test_commission_rows_need_their_fields():
    # The fill/cancel masks index id, poster, gold and xp unguarded.
    e = TextMMOEnv("ProbeCommission", step_delay=0)
    e._apply_event(
        {
            "type": "message",
            "text": "Open commissions:",
            "commissions": [
                {"id": 1, "poster": "Alice", "gold": 5},
                {"id": 2, "poster": "Bob", "gold": 3, "xp": 4},
                {"id": None, "poster": "Eve", "gold": 9, "xp": 9},
                {"id": 4, "poster": "Dan", "gold": "oops", "xp": 0},
                {"id": 5, "poster": None, "gold": 1, "xp": 1},
                "junk",
            ],
        }
    )
    assert [row["id"] for row in e._state["open_commissions"]] == [2]
    e._state["room_id"] = getattr(srv, "GUILD_ROOM", "guild_hall")
    assert e._action_to_cmd("commission_fill") == {
        "cmd": "commission_fill",
        "commission_id": 2,
    }
    assert e._action_to_cmd("commission_cancel") is None
    print("COMMISSION_ROW_FIELDS_OK")


def test_observation_book_work_is_one_pass():
    """#2353: one book fold per observation, and the index keeps the old answers."""
    names = [row["name"] for row in list(srv.ITEM_DEFS.values())[:20]]

    def folds_at(order_count):
        e = TextMMOEnv("BookPerf", step_delay=0)
        e._state["inv_names"] = list(names)
        e._state["market_state"] = {
            "orders": [
                {
                    "id": i,
                    "seller": f"Seller{i % 7}",
                    "price": 5 + i,
                    "item": names[i % len(names)],
                }
                for i in range(order_count)
            ],
            "bids": [
                {
                    "id": i,
                    "buyer": f"Buyer{i % 5}",
                    "price": 1 + i,
                    "item": names[i % len(names)],
                }
                for i in range(order_count // 2)
            ],
        }
        count = 0
        original = e._is_me

        def counting(name):
            nonlocal count
            count += 1
            return original(name)

        e._is_me = counting
        e._build_obs()
        return count

    small, large = folds_at(100), folds_at(1000)
    # One pass over orders + bids. The old code folded the whole book once
    # per carried item and once per market action (about 21 scans at 20
    # items), so it grew an order of magnitude past this bound.
    assert large < 4000, large
    assert small < 500, small

    # The index answers what the per-call scan it replaced did.
    e = TextMMOEnv("BookEq", step_delay=0)
    e._state["inv_names"] = [names[0], names[1]]
    e._state["market_state"] = {
        "orders": [
            {"id": 1, "seller": "Other", "item": names[0], "price": 12},
            {"id": 2, "seller": "BookEq", "item": names[0], "price": 3},
            {"id": 3, "seller": "Other", "item": names[1], "price": 8},
        ],
        "bids": [],
    }
    e._build_obs()
    orders = e._state["market_state"]["orders"]
    assert e._flip_table, "holdings were not priced"
    for row in e._flip_table:
        assert row["margin"] == flip_margin(
            row["iid"], orders, exclude_seller=e.name
        ), row
    print("BOOK_INDEX_OK")


def test_harness_token_is_keyed_on_a_secret():
    # #2422: the login credential must not be computable from the public
    # character name. The same name under different operator secrets gives
    # different tokens, and one secret keeps a token stable across restarts.
    a = harness_auth_token("role_0", secret="secret-a")
    b = harness_auth_token("role_0", secret="secret-b")
    assert a != b, (a, b)
    assert a == harness_auth_token("role_0", secret="secret-a")
    legacy = hashlib.sha256(b"harness:role_0").hexdigest()[:32]
    assert a != legacy and b != legacy, (a, b, legacy)
    print("HARNESS_TOKEN_SECRET_OK")


def test_ml_auth_secret_fails_closed():
    # #2422 follow-up: an empty or unreadable secret must raise, never key
    # every harness token on an empty HMAC key that anyone can reproduce.
    with tempfile.TemporaryDirectory() as tmp:
        empty = os.path.join(tmp, "ml_auth_secret")
        with open(empty, "w", encoding="ascii") as fh:
            fh.write("   \n")
        saved = ml_env._ML_AUTH_SECRET
        ml_env._ML_AUTH_SECRET = None
        try:
            try:
                ml_env._ml_auth_secret(empty)
            except RuntimeError:
                pass
            else:
                raise AssertionError("an empty secret file must fail closed")
        finally:
            ml_env._ML_AUTH_SECRET = saved
        fresh = os.path.join(tmp, "fresh", "ml_auth_secret")
        ml_env._ML_AUTH_SECRET = None
        try:
            created = ml_env._ml_auth_secret(fresh)
            assert created, "a fresh secret must be generated"
            ml_env._ML_AUTH_SECRET = None
            assert ml_env._ml_auth_secret(fresh) == created, "secret must persist"
        finally:
            ml_env._ML_AUTH_SECRET = saved
    print("ML_AUTH_SECRET_FAIL_CLOSED_OK")


test_market_buy_reply_sets_fill_cost()
test_market_event_drops_non_dict_rows()
test_market_event_drops_non_finite_prices()
test_commission_rows_need_their_fields()
test_harness_token_is_keyed_on_a_secret()
test_ml_auth_secret_fails_closed()
test_observation_book_work_is_one_pass()


def test_step_timeout_sets_truncated():
    """#2535: max_steps timeout is truncation, not a character death."""
    e = TextMMOEnv("TruncProbe", step_delay=0, max_steps=1)
    _obs, _reward, done, info = asyncio.run(e.step(ACTIONS.index("flee")))
    assert done is True and info.get("truncated") is True, info
    e._socket_closed = True
    _obs, _reward, done, info = asyncio.run(e.step(ACTIONS.index("flee")))
    assert done is True and info.get("truncated") is False, info
    print("STEP_TRUNCATED_INFO_OK")


def test_book_index_snapshot_seq_prevents_id_reuse():
    """#2536: distinct market snapshots never reuse a stale _BookIndex."""
    e = TextMMOEnv("BookSeq", step_delay=0)
    seen = []
    for price in (11, 22, 33):
        e._apply_event(
            {
                "type": "market",
                "orders": [
                    {"id": 1, "seller": "Other", "item": "iron ore", "price": price}
                ],
                "bids": [],
            }
        )
        book = e._book_index()
        seen.append((e._market_snapshot_seq, book.stamp, book.cheapest_ask))
    assert e._market_snapshot_seq == 3
    assert [row[0] for row in seen] == [1, 2, 3]
    assert len({row[1] for row in seen}) == 3, seen
    assert [row[2] for row in seen] == [11, 22, 33], seen
    print("BOOK_INDEX_SNAPSHOT_SEQ_OK")


def test_allies_norm_counts_party_and_companion():
    """#2537: allies_norm is party members here plus a summoned companion."""
    e = TextMMOEnv("AllyProbe", step_delay=0)
    e._state["party_size"] = 1
    e._state["party_info"] = {"members": [{"name": "AllyProbe"}]}
    e._state["player_names"] = ["AllyProbe", "HostileA", "HostileB", "HostileC"]
    e._state["other_players"] = 3
    assert e._build_obs()["allies_norm"] == 0.0
    assert flatten_obs(e._build_obs())[189] == 0.0
    e._state["party_info"] = {
        "members": [{"name": "AllyProbe"}, {"name": "Friend"}, {"name": "Elsewhere"}]
    }
    e._state["player_names"] = ["AllyProbe", "Friend", "HostileA"]
    assert e._build_obs()["allies_norm"] == 0.2
    e._state["companion"] = {"summoned": True}
    assert e._build_obs()["allies_norm"] == 0.4
    print("ALLIES_NORM_OK")


test_market_buy_reply_sets_fill_cost()
test_market_event_drops_non_dict_rows()
test_market_event_drops_non_finite_prices()
test_commission_rows_need_their_fields()
test_harness_token_is_keyed_on_a_secret()
test_ml_auth_secret_fails_closed()
test_observation_book_work_is_one_pass()
test_step_timeout_sets_truncated()
test_book_index_snapshot_seq_prevents_id_reuse()
test_allies_norm_counts_party_and_companion()
test_frozen_vocab_constants_and_single_holdings_refresh()
print("ALL_ENV_PARSE_OK")

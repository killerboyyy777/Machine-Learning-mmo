"""One transition shaper for the farm and the single-agent loop.

Both loops turn an env step into the auxiliary targets their heads train on:
gold delta, loot, market P&L, quest reward, quest intrinsic and RND bonus.
They carried a copy each, so the two objectives could drift. The shaper owns
the running per-episode context (previous gold, inventory, standing orders and
unbooked sale gold) and returns one value object.
"""

from dataclasses import dataclass

from ml_env import (
    QUESTS,
    QUEST_DELVER_REWARD_POINTS,
    QUEST_REWARD_POINTS,
    attribute_market_pnl,
    quest_charm_net,
)


@dataclass(frozen=True)
class TransitionTargets:
    """Auxiliary targets and quest events for one transition."""

    gold_delta: float
    loot_delta: float
    market_pnl: float
    quest_reward: float
    quest_intrinsic: float
    rnd_bonus: float
    guard_accepted: bool = False
    guard_turned: bool = False
    delver_accepted: bool = False
    delver_turned: bool = False


class TransitionShaper:
    """Shapes env steps into targets; one instance per training loop."""

    def __init__(self):
        self.prev_gold = 0.0
        self.prev_inventory = set()
        self.prev_orders = []
        self.pending_gold = 0.0

    def reset(self, obs):
        """Re-seed the running context at an episode boundary."""
        self.prev_gold = float(obs.get("gold_raw", 0.0))
        self.prev_inventory = set(obs.get("inv_names", []) or [])
        self.prev_orders = []
        self.pending_gold = 0.0

    def shape(self, agent, next_obs, next_features, info):
        """Targets for one step; updates the running context in place.

        The agent supplies the intrinsic weights and the RND bonus, so the
        farm and the single-agent loop score a transition with one policy.
        """
        info = info or {}
        gold = float(next_obs.get("gold_raw", self.prev_gold))
        gold_delta = gold - self.prev_gold
        self.prev_gold = gold

        # loot: inventory value change, but quest-aware -- when this step
        # crafted the Ancient Guardian Charm, regress toward the charm's
        # gold-terms net (turn-in gold minus the merchant value of the
        # consumed mats) instead of the naive proxy. The mats would sell for
        # quest_charm_cost() gold while the turn-in pays QUEST_REWARD_GOLD, so
        # the target is negative whenever the quest is gold-costly: the head
        # learns the sell-mats-vs-quest tradeoff, while the XP/score upside
        # flows through the quest head and the real reward.
        cur_inv = set(next_obs.get("inv_names", []) or [])
        new_items = cur_inv - self.prev_inventory
        qinfo = info.get("quest") or {}
        if qinfo.get("crafted_charm"):
            loot_delta = float(quest_charm_net())
        else:
            loot_delta = 0.0
            if new_items:
                loot_delta = min(1.0, gold) / max(1.0, len(new_items))
        self.prev_inventory = cur_inv

        # market P&L, tax-aware (the server takes TAX_RATE with a TAX_MINIMUM
        # floor, mirrored exactly by ml_env.market_net):
        # - buying: we pay full price, so negative P&L of the fill cost;
        # - our listing filled by someone else: exact after-tax net, credited
        #   only out of gold the purse actually received, so a cancel or
        #   expiry is not booked as a sale (#1421).
        fill = info.get("market_fill") or {}
        buy_cost = 0.0
        if fill.get("side") == "buy" and fill.get("cost", 0.0) > 0:
            buy_cost = float(fill["cost"])
        sale_pnl, self.pending_gold = attribute_market_pnl(
            self.prev_orders,
            info.get("own_orders"),
            # The buy outflow is known, so undo it before asking whether the
            # purse rose: a sale can land on the same step as a buy.
            gold_delta + buy_cost,
            self.pending_gold,
            next_obs.get("inv_names"),
        )
        market_pnl = sale_pnl - buy_cost
        self.prev_orders = info.get("own_orders") or []

        # quest reward target: each turn-in pays its fixed score points via
        # the server (already inside the step reward); the quest head
        # regresses toward the summed fixed value on turn-in steps so the
        # trunk learns every quest's stage encoding.
        byq = qinfo.get("by_quest") or {}
        guard_turned = bool((byq.get("guard_charm") or {}).get("turned_in"))
        delver_turned = bool((byq.get("delver") or {}).get("turned_in"))
        guard_accepted = bool((byq.get("guard_charm") or {}).get("accepted"))
        delver_accepted = bool((byq.get("delver") or {}).get("accepted"))
        remedy_turned = bool((byq.get("remedy") or {}).get("turned_in"))
        tonic_turned = bool((byq.get("tonic") or {}).get("turned_in"))
        remedy_accepted = bool((byq.get("remedy") or {}).get("accepted"))
        tonic_accepted = bool((byq.get("tonic") or {}).get("accepted"))
        quest_reward = (
            (float(QUEST_REWARD_POINTS) if guard_turned else 0.0)
            + (float(QUEST_DELVER_REWARD_POINTS) if delver_turned else 0.0)
            + (float(QUESTS["remedy"]["reward_points"]) if remedy_turned else 0.0)
            + (float(QUESTS["tonic"]["reward_points"]) if tonic_turned else 0.0)
        )

        # quest-gated exploration bonus: accept and progress transitions
        # only -- turn-ins already pay real score. The state machine enforces
        # order (cannot re-accept while active, cannot re-craft while
        # flagged), so the bonus bootstraps chains without becoming a
        # farmable substitute for turn-ins. No per-material loop: a pickup
        # alone never pays.
        quest_intrinsic = 0.0
        if guard_accepted or delver_accepted or remedy_accepted or tonic_accepted:
            quest_intrinsic += agent.intrinsic_accept
        if qinfo.get("crafted_charm") or qinfo.get("delver_became_ready"):
            quest_intrinsic += agent.intrinsic_progress

        # RND curiosity on the post-step observation (novel states pay more;
        # the predictor fit in learn() makes them familiar).
        rnd_bonus = agent.rnd_bonus(next_features) if agent._rnd_weight() > 0 else 0.0

        return TransitionTargets(
            gold_delta=gold_delta,
            loot_delta=loot_delta,
            market_pnl=market_pnl,
            quest_reward=quest_reward,
            quest_intrinsic=quest_intrinsic,
            rnd_bonus=rnd_bonus,
            guard_accepted=guard_accepted,
            guard_turned=guard_turned,
            delver_accepted=delver_accepted,
            delver_turned=delver_turned,
        )

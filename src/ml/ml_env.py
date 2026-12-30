"""
A thin, Gym-style wrapper around the text MMO's WebSocket protocol, for
plugging in a machine-learning agent instead of a hand-written bot.

An ML client is NOT special-cased by the server -- it's just another
WebSocket connection speaking the same JSON protocol as any client. This
file only exists to turn that protocol into fixed-size numeric observations
and a small discrete action space, which is the part an RL agent actually
needs and a hand-written bot doesn't.

Reward defaults to the change in the server's own `score` between steps --
including any assist payouts from other players' kills that land on you
asynchronously. This means an RL agent trained against this env is directly
optimizing the same score an anti-hardcoding curve already governs (see
README.md "Scoring"): the agent inherits that pressure for free. On top of
that, two small group-play shaping terms (reward only -- no behavior is
scripted): a per-ally bonus while grouped, paid only on a step that changes
state, and a one-time bonus on joining/forming a party (cooldown-gated so
leave/rejoin cycling can't farm it). Both scale with `diminish_factor`,
mirroring the server's difficulty curve, so they track the score signal
instead of dwarfing it late in a run.

Specialist reward modes (constructor flag `reward_mode`, same obs/actions):
"xp" pays raw XP gained plus XP_LEVEL_BONUS per level-up (pure combat/quest
agent, ignores gold); "econ" pays gold_delta plus ECON_INV_LAMBDA times the
merchant payout for carried items (pure market/craft/loot agent, ignores XP).
The stats event carries gathered_units, so harvested copies price at the
server's discounted buyback and looted copies at full value. Both are tuned
via ml_config.json like the social terms.

Curriculum (flags `curriculum_stage` 0-3 + `curriculum_auto`): progressive
action-space unlock -- rats (0), +dungeons (1), +crafting (2), full
economy (3). Locked actions map to None like any other invalid action, so
masks shrink/expand with the stage. Auto-advance promotes on score
thresholds (CURRICULUM_THRESHOLDS). Default is stage 3 / manual: today's
behavior, byte-identical.

The observation covers everything a fixed-size vector can reasonably carry
about the core systems (instanced party dungeons, the player market, parties,
and leveling), plus four repeatable quest chains: Town Guard's guard_charm
and delver quests, and Sister Maren's remedy and tonic quests:
  - room one-hot over the static surface world + is_dungeon / floor number
  - exit mask across ALL directions including "up"/"down"/"enter"
  - static NPC + ground-item presence, plus a count of unknown NPCs (dungeon
    guards are spawned dynamically and aren't part of the startup vocab)
  - inventory presence over the known item catalog + unknown-inv flag
  - scalars: hp/gold/score/variety, allies, party size, level + XP progress,
    market order count + presence, equipped-flag, banked gold
  - market-tax terms: the server's tax rate, the minimum-tax floor, and the
    exact after-tax net value of our own standing sell orders.
  - quest terms: active/ready state and giver presence for all four chains,
    plus the three materials and crafted-charm flag for guard_charm (accept
    and turn-in require the relevant quest giver in the room).
  - ammo terms: arrow count as a scalar (bows consume 1 arrow per shot, so
    unlike other items the count -- not just presence -- drives decisions),
    plus the best carried bonus in the worn weapon's ammo family, scaled by
    the family maximum. A weapon with no ammo attribute reports zero. Effect
    variants carry a higher bonus under the same best-in-family rule.

Market tax (10% with a 1-gold minimum, see server.py TAX_RATE/TAX_MINIMUM)
is first-class here, not an ignored detail:
  - `market_tax(price)` / `market_net(price)` reproduce the server formula
    exactly, so any importer can price the tax into decisions;
  - the observation carries the live tax terms plus our listings' net worth;
  - `step()` returns an info dict with per-step `gold_delta`, the live tax
    terms, any detected buy fill (`market_fill`), and our standing orders
    with nets (`own_orders`) so trainers can attribute tax-aware P&L;
  - the `market` reply carries an additive `ge_coffer` snapshot (version,
    gold, UTC day, daily quota and curated sink items), which the env mirrors
    into state without changing the observation or action spaces.

Disposition (quicksell vs hold vs speculate) is decided, not hardcoded:
  - every holding carries merchant value vs best-market-ask margin
    (`flip_margin()`; unlisted items count nominal +1 so first listings do
    price discovery); `sell` takes the lowest margin, `market_post` the
    highest positive one, holding is whatever is picked neither for;
  - keep rules protect worn gear, the quest charm, a last healing herb,
    and bow arrows while low;
  - the observation carries `flip_margin_norm` + `inv_value_norm` and
    `step()` info carries `flip_margin`, so trainers can see (and shape)
    whether each disposition matched the opportunity.

Actions exposed to policies (the integer indices are defined by `ACTIONS` below):
  - move_<direction>, attack, take, rest, look, flee, drop
    (surface and dungeon travel, combat escape, and shedding a full pack)
  - buy / sell / equip / use / craft / gather / heal
    (merchant trade, gear and consumables, resource gathering, and the
    Sister Maren full-heal action)
  - craft_* actions for charms, armor, blades, arrows, oils, and tonics;
    buy_arrows stocks ammunition for bows
  - market_post / market_buy / market_cancel / market_list / market_expand /
    market_buy_order (sell listings, immediate buys, slot expansion, and
    escrowed standing bids)
  - commission_post / commission_list / commission_fill / commission_cancel
    (slay contracts and their escrowed rewards)
  - party_invite / party_accept / party_leave / party_info
  - quest_accept / quest_turn_in / quest_list plus quest2_*, quest3_* and
    quest4_* accept/turn-in pairs (the four repeatable quest chains)
  - companion_adopt / companion_summon / companion_dismiss / companion_status
  - guild_create / guild_invite / guild_join / guild_deposit /
    guild_withdraw / guild_disband / guild_leave / guild_info
  - bank_deposit / bank_withdraw (safe storage at the bank rooms)

Two ways to use this:
  - Fresh name every reset() -> standard episodic RL (clean score=0 start
    each episode, matches most RL library assumptions).
  - Same name every reset() -> continual learning against a persistent
    character whose score never resets, which arguably fits this game's
    philosophy (no permanent solution, always more to learn) better than
    artificial episode boundaries. Pick whichever your training setup wants.

Spawn spreading (#417): the server always places a character in START_ROOM,
on login and again after every death, so a farm of N trainers shares one
starting observation and one respawn point. `spawn_room=` walks the exits
to a chosen room instead (pool: safe_spread_rooms). Where the exploration
signal comes from is a trainer decision: this env pays no novelty by
design (RND curiosity lives in the agent).

Usage (see the __main__ block at the bottom for a full random-agent demo):

    import asyncio
    from ml_env import TextMMOEnv, ACTIONS, N_ACTIONS

    async def main():
        env = TextMMOEnv("MLBot1")
        obs = await env.reset()
        for _ in range(200):
            action = my_policy(obs)          # returns an int in range(N_ACTIONS)
            obs, reward, done, info = await env.step(action)
            if done:
                obs = await env.reset()
        await env.close()

    asyncio.run(main())
"""

import asyncio
import hashlib
import hmac
import json
import math
import os
import random
import secrets
import sys
import time

# ml_env.py lives in the ml/ subfolder but reuses the engine's already-loaded
# world data for the observation vocab. Make the repo root importable.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config_schema
import websockets

import economy_rules
import server as srv
from protocol import PROTOCOL_VERSION

# Absolute, not relative: this module is imported both as ml.ml_env and as a
# bare ml_env (tests add ml/ to sys.path), and only the repo root is
# guaranteed to be on the path either way.
from ml.reward_dsl import RewardFormulaError, compile_formula
from ml.telemetry import record_ws_rtt

DEFAULT_URL = "ws://localhost:8765"

# The ML login credential is keyed on an operator secret, never on the
# character name alone: names are public (online players, /api/state, scores),
# so a name-derived token is a published password (#2422). One secret per
# user, shared by every ML client on the host, keeps a character's token
# stable across restarts. A distributed run sets TEXTMMO_ML_AUTH_SECRET so
# every host agrees.
ML_AUTH_SECRET_ENV = "TEXTMMO_ML_AUTH_SECRET"
_ML_AUTH_SECRET = None


def _ml_auth_secret(path=None):
    """Return the operator secret, creating the per-user file once.

    Fails closed: an unreadable or empty secret source raises instead of
    keying every token on an empty HMAC key, which anyone could reproduce.
    """
    global _ML_AUTH_SECRET
    if _ML_AUTH_SECRET is not None:
        return _ML_AUTH_SECRET
    from_env = os.environ.get(ML_AUTH_SECRET_ENV)
    if from_env:
        _ML_AUTH_SECRET = from_env
        return _ML_AUTH_SECRET
    if path is None:
        path = os.path.join(os.path.expanduser("~"), ".textmmo", "ml_auth_secret")
    secret = ""
    try:
        with open(path, encoding="ascii") as fh:
            secret = fh.read().strip()
    except OSError:
        pass
    if not secret:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            # Another process won the race; read its secret once it lands.
            for _ in range(50):
                try:
                    with open(path, encoding="ascii") as fh:
                        secret = fh.read().strip()
                except OSError:
                    secret = ""
                if secret:
                    break
                time.sleep(0.01)
        except OSError as exc:
            raise RuntimeError(
                f"ML auth secret at {path} is unreadable ({exc}); "
                f"set {ML_AUTH_SECRET_ENV}"
            ) from exc
        else:
            candidate = secrets.token_hex(32)
            with os.fdopen(fd, "w", encoding="ascii") as fh:
                fh.write(candidate + "\n")
            secret = candidate
    if not secret:
        raise RuntimeError(
            f"ML auth secret at {path} is empty; set {ML_AUTH_SECRET_ENV} "
            "or remove the file"
        )
    _ML_AUTH_SECRET = secret
    return _ML_AUTH_SECRET


def harness_auth_token(name, secret=None):
    """Login token for one harness character, keyed on the operator secret."""
    key = _ml_auth_secret() if secret is None else secret
    return hmac.new(
        key.encode("utf-8"), str(name).strip().encode("utf-8"), hashlib.sha256
    ).hexdigest()[:32]


# --- Fixed vocab, built once from world.json --------------------------------
# Room ids come straight from room events, but NPCs/items are reported by
# display name over the protocol, so we need name -> id lookups to turn
# them into stable indices for a fixed-size observation vector.
ITEM_ID_TO_NAME = {k: v["name"] for k, v in srv.WORLD["items"].items()}
NPC_ID_TO_NAME = {k: v["name"] for k, v in srv.WORLD["npcs"].items()}
ITEM_NAME_TO_ID = {name: iid for iid, name in ITEM_ID_TO_NAME.items()}
NPC_NAMES_SET = frozenset(NPC_ID_TO_NAME.values())
ITEM_NAMES_SET = frozenset(ITEM_ID_TO_NAME.values())
NPC_LIST = sorted(NPC_ID_TO_NAME.keys())
# Frozen at import from world.json: dynamic ids (dungeon_shard_{n},
# registered on demand at floor build) never enter this vocab. They still
# resolve through live ITEM_DEFS in valuation/holdings
# (merchant_value/inventory_value/_refresh_holdings all read the live
# dict), and surface as inv_unknown in obs -- presence features just
# don't get per-shard bits, by design (#194).
ITEM_LIST = sorted(ITEM_ID_TO_NAME.keys())
ROOM_LIST = sorted(srv.ROOMS.keys())

# Shopkeepers and their wares, read live from world.json (server is
# authoritative; this only mirrors it so buy decisions can weigh needs).
MERCHANT_NAMES = sorted(
    {v["name"] for v in srv.WORLD["npcs"].values() if v.get("shop")}
)
MERCHANT_PRICES = {}
for _npc in srv.WORLD["npcs"].values():
    for _iid, _price in (_npc.get("shop") or {}).items():
        MERCHANT_PRICES.setdefault(_iid, _price)

# Display names of items that heal (mirror server.py heal_amount), used to
# count healing supplies for the adaptive descent-readiness hint (#335).
HEAL_ITEM_NAMES = {
    v["name"] for v in srv.ITEM_DEFS.values() if v.get("heal_amount", 0) > 0
}

# Stall-slot terms, read from the engine at import (getattr fallbacks as
# elsewhere); the rule itself lives in economy_rules.
MARKET_SLOTS_BASE = getattr(
    srv, "MARKET_ORDER_SLOTS_BASE", economy_rules.MARKET_ORDER_SLOTS_BASE
)
MARKET_SLOT_PRICE_BASE = getattr(
    srv, "MARKET_SLOT_PRICE_BASE", economy_rules.MARKET_SLOT_PRICE_BASE
)


def market_slot_price(slots):
    """Gold cost of the next stall slot (doubling from the base price)."""
    return economy_rules.market_slot_price(
        slots, MARKET_SLOT_PRICE_BASE, MARKET_SLOTS_BASE
    )


def merchant_value(iid, gathered=False):
    """Gold the merchant pays for one unit (mirrors cmd_sell)."""
    return srv.merchant_sell_value(iid, gathered)


def best_market_ask(orders, iid, exclude_seller=None):
    """Cheapest open ask for an item from other sellers (None if unlisted)."""
    name = srv.ITEM_DEFS.get(iid, {}).get("name", iid)
    return economy_rules.best_ask(orders, name, exclude_seller)


def best_market_bid(bids, iid, exclude_buyer=None):
    """Highest open bid for an item from other buyers (None if no bids)."""
    name = srv.ITEM_DEFS.get(iid, {}).get("name", iid)
    return economy_rules.best_bid(bids, name, exclude_buyer)


def flip_margin(iid, orders, exclude_seller=None, gathered=False):
    """Expected profit of listing over merchant sale: best ask minus tax
    minus merchant value. None when no comparable ask exists (the market
    hasn't priced it yet -- first listings do price discovery)."""
    ask = best_market_ask(orders, iid, exclude_seller)
    return economy_rules.flip_margin(
        ask, merchant_value(iid, gathered), TAX_RATE, TAX_MINIMUM
    )


class _BookIndex:
    """The market book split and priced in one pass for one observation.

    _refresh_holdings and the market mask used to rescan every order for
    every carried item and every market action: at 1000 orders that was
    about 7,000 seller-name folds per observation (#2353). This keeps the
    own/other split, the cheapest non-own ask per item, and the cheapest
    ask overall from a single pass.
    """

    __slots__ = (
        "ask_by_item",
        "cheapest_ask",
        "others_asks",
        "others_bids",
        "own_asks",
        "own_bids",
        "stamp",
    )

    def __init__(self, orders, bids, is_me, exclude_seller, snapshot_seq):
        # A monotonic market-event sequence identifies the snapshot; CPython
        # recycles list ids of equal length across snapshots (#2536).
        self.stamp = (
            snapshot_seq,
            id(orders),
            id(bids),
            len(orders or ()),
            len(bids or ()),
        )
        self.own_asks = []
        self.own_bids = []
        self.others_asks = []
        self.others_bids = []
        grouped = {}
        for order in orders or []:
            if not isinstance(order, dict):
                continue
            if is_me(order.get("seller")):
                self.own_asks.append(order)
                continue
            self.others_asks.append(order)
            grouped.setdefault(order.get("item"), []).append(order)
        for bid in bids or []:
            if not isinstance(bid, dict):
                continue
            if is_me(bid.get("buyer")):
                self.own_bids.append(bid)
            else:
                self.others_bids.append(bid)
        # best_ask per item reuses the shared price and identity rules, and
        # the sum of the groups is the whole book, so this stays linear.
        self.ask_by_item = {
            item: economy_rules.best_ask(rows, item, exclude_seller)
            for item, rows in grouped.items()
        }
        priced = [p for p in self.ask_by_item.values() if p is not None]
        self.cheapest_ask = min(priced) if priced else None

    def ask(self, item):
        """Cheapest non-own ask for an item display name, or None."""
        return self.ask_by_item.get(item)


# Item ids the agent must never liquidate blindly (resolved once; rules
# degrade gracefully to "no exception" if the catalog ever renames them).
_HEALING_HERB_ID = srv.find_item_by_name(srv.ITEM_DEFS, "healing herb")

# Display names that must never be attacked (merchants, quest givers,
# healers). Everything else in a room -- hostile static NPCs and unknown
# dynamic ones like dungeon guards -- is a legal target.
NON_HOSTILE_NAMES = {
    v["name"] for v in srv.WORLD["npcs"].values() if not v.get("hostile")
}


# Open-commission list lines used to be parsed from prose; the engine now
# also sends structured rows and the parser in economy_rules stays for older
# servers. Kept under its old name for importers.
def _parse_commissions(text):
    """Best-effort parse of a commission_list message; [] when unparsable."""
    return economy_rules.parse_commission_list(text)


def _invited_to_guild(text):
    """The guild name in the server's invite line, or "" for prose.

    Chat is "Speaker: text": the actor segment of a quoted line either ends
    with ":" (the marker's leading space is consumed by partition) or
    contains ": ". A player name may contain spaces or a bare colon, so
    those are accepted; a name that ends with ":" or contains ": " is
    refused as indistinguishable from chat. A multi-word emote is
    indistinguishable from a legal name, the same residual the kick
    mirror accepts (#1729, #1987, #2048).
    """
    actor, marker, tail = text.partition(" invites you to join ")
    suffix = ". Send guild join to accept."
    if not marker or not tail.endswith(suffix):
        return ""
    if not actor or actor.endswith(":") or ": " in actor:
        return ""
    return tail[: -len(suffix)].strip()


def _kicked_from_guild(text, guild):
    """True for the server's "{actor} removes you from {guild}." line.

    Chat is "Speaker: text", so a quoted line leaves a trailing ":" or
    ": " in the actor segment and is refused; a legal name may contain
    spaces or a bare colon (#1729, #2048).
    """
    actor, marker, tail = text.partition(" removes you from ")
    return (
        bool(marker)
        and bool(guild)
        and tail == f"{guild}."
        and bool(actor)
        and not actor.endswith(":")
        and ": " not in actor
    )


# Market tax terms, read from the engine at import so the env (and any
# importer) computes exactly what a trade nets; the formula lives in
# economy_rules. The getattr fallbacks keep this file importable even if the
# server module ever drops the constants.
TAX_RATE = getattr(srv, "TAX_RATE", economy_rules.TAX_RATE)
TAX_MINIMUM = getattr(srv, "TAX_MINIMUM", economy_rules.TAX_MINIMUM)

# Server difficulty curve (server.py compute_diminish): marginal score gains
# shrink as total score grows, so the social bonus below is scaled by the
# same factor -- otherwise a constant bonus would dominate the (diminishing)
# score signal late in a run and reward idling in a party over playing well.
DIFFICULTY_K = getattr(srv, "DIFFICULTY_K", 50.0)


def diminish_factor(score):
    """Server's difficulty multiplier at a given total score."""
    return DIFFICULTY_K / (DIFFICULTY_K + max(0.0, score))


def _as_float(value):
    """Event payloads are optional and untyped; a reward signal must be a
    float or the formula walk dies mid-episode."""
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


# Group-play shaping (reward only -- no behavior is scripted, so agents must
# still discover *how* to group via invite/accept and staying together).
SOCIAL_PER_ALLY = 0.05  # per-step, per ally beyond self, times diminish;
# paid only on a step that changes state (#2410)
FORMATION_BONUS = 0.5  # one-time join/form bonus, times diminish ...
FORMATION_COOLDOWN_STEPS = 500  # ... paid at most this often (env steps), so
# leave/rejoin cycling can't farm it.

# Specialist reward modes (reward only -- observation/action space unchanged).
# "score" (default): change in server score + group-play shaping above.
# "xp": raw XP gained this step + XP_LEVEL_BONUS per level-up. Pure
#   combat/quest signal: ignores gold, score, and social terms.
# "econ": gold_delta + ECON_INV_LAMBDA * inventory-value delta (merchant
#   value of carried items). Pure economic signal: market arbitrage, craft
#   margins, and loot all show up; combat XP does not.
REWARD_MODES = ("score", "xp", "econ")
XP_LEVEL_BONUS = 5.0  # extra reward per level-up in "xp" mode
ECON_INV_LAMBDA = 1.0  # weight of inventory-value delta in "econ" mode

# Inheritable goal axes (#162 Phase 1): per-step reward *vector* components
# a policy can weight. The step reward returned for training stays
# mode-based (unchanged); the vector rides alongside in info so trainers,
# selection, and analysis can shape from raw flows instead. Novelty is a
# carried weight only -- trainers supply it (e.g. torch RND), the env
# reports 0.0.
GOAL_AXES = ("score", "xp", "gold", "inv", "social", "quest", "novelty")
OFFSPRING_FRACTION = 0.5  # new spawns mutating a recent goal vs fresh Dirichlet


def reward_vector(
    score_gain=0.0,
    xp_gain=0.0,
    gold_delta=0.0,
    inv_delta=0.0,
    social=0.0,
    quest=0.0,
    novelty=0.0,
):
    """Per-step reward vector as a plain dict (pure, unit-testable)."""
    return {
        "score": float(score_gain),
        "xp": float(xp_gain),
        "gold": float(gold_delta),
        "inv": float(inv_delta),
        "social": float(social),
        "quest": float(quest),
        "novelty": float(novelty),
    }


def goal_reward(vector, goal):
    """Dot product of a reward vector with goal weights (missing keys read
    0 on both sides, so partial goals and vectors compose safely)."""
    return sum(
        float((vector or {}).get(k, 0.0)) * float((goal or {}).get("w_" + k, 0.0))
        for k in GOAL_AXES
    )


def sample_goal(rng=None):
    """Fresh goal: Dirichlet(1, ..., 1) over GOAL_AXES via stdlib gamma
    sampling (uniform over the simplex, no numpy). Weights sum to 1."""
    r = rng or random
    draws = [r.gammavariate(1.0, 1.0) for _ in GOAL_AXES]
    total = sum(draws) or 1.0
    return {"w_" + k: d / total for k, d in zip(GOAL_AXES, draws, strict=False)}


def mutate_goal(goal, scale=0.2, rng=None):
    """Offspring goal: Gaussian perturbation, floored at 0, renormalized
    to the simplex (uniform fallback for empty/all-floored parents)."""
    if not goal:
        return {"w_" + a: 1.0 / len(GOAL_AXES) for a in GOAL_AXES}
    r = rng or random
    vals = [
        max(0.0, float(goal.get("w_" + k, 0.0)) + r.gauss(0.0, scale))
        for k in GOAL_AXES
    ]
    total = sum(vals)
    if total <= 0:
        return {"w_" + a: 1.0 / len(GOAL_AXES) for a in GOAL_AXES}
    return {"w_" + k: v / total for k, v in zip(GOAL_AXES, vals, strict=False)}


# Curriculum stages (progressive action-space unlock, #59): 0 = surface
# rats (combat/loot/rest/heal/shop/party only), 1 adds dungeon travel and
# the delver quest, 2 adds gathering/crafting and the quest chains (guard
# charm, remedy, tonic), 3 unlocks the full economy (market +
# commissions). Gating is mask-level
# (locked actions map to None like any other invalid action), so the same
# policy architecture trains through every stage. Auto-advance promotes on
# score thresholds when curriculum_auto is on; default is stage 3 / manual
# (today's behavior, byte-identical).
CURRICULUM_STAGES = ("rats", "dungeons", "crafting", "full")
CURRICULUM_THRESHOLDS = (0, 10, 30, 60)  # min score to enter each stage
# Unlock sets live below ACTIONS (they match on action names).

# ---------------------------------------------------------------------------
# Optional config file: ml_config.json overrides reward shaping constants.
# ---------------------------------------------------------------------------
# The server owns where operator config lives (server._config_file): the
# bundled file in a checkout, the persistent data dir in a frozen bundle, and
# the dashboard editor writes exactly that path. Reading its answer keeps one
# owner, so an edit cannot land in a file training never opens (#1539).
_ML_CONFIG_FILE = srv._ML_CONFIG_FILE


def _apply_ml_config():
    """Apply ml_config.json under the same strict contract as the server.

    A malformed file, missing or unsupported "version", unknown key, misplaced
    key or out-of-range value raises config_schema.ConfigError.
    """
    if not os.path.isfile(_ML_CONFIG_FILE):
        return
    try:
        with open(_ML_CONFIG_FILE) as f:
            cfg = json.load(f)
    except (ValueError, RecursionError, UnicodeDecodeError, OSError) as e:
        # json.load raises plain ValueError for an integer literal past the
        # digit limit and RecursionError for deep nesting, not only
        # JSONDecodeError (#2370).
        raise config_schema.ConfigError(f"ml_config.json: could not load ({e})") from e
    g = globals()
    # Materialize first: a file that fails halfway must not leave the
    # process with half of its overrides applied.
    for entry, value in list(config_schema.entries("ml", cfg)):
        if entry.name not in g:
            raise config_schema.ConfigError(
                f"ml_config.json: {entry.name} is in the schema but not an "
                f"ml_env global"
            )
        g[entry.name] = entry.coerce(value, g[entry.name])


try:
    _apply_ml_config()
except config_schema.ConfigError as exc:
    print(f"Could not start training: {exc}")
    raise SystemExit(2) from None


def market_tax(price):
    """Gold taken by the treasury on a sale at `price` (formula in
    economy_rules: commercial half-up rounding, minimum 1 gold, never the
    whole price -- 1g trades pay out in full with 0 tax).
    """
    return economy_rules.market_tax(price, TAX_RATE, TAX_MINIMUM)


def market_net(price):
    """Gold the seller actually receives for a sale at `price`."""
    return price - market_tax(price)


def _price_float(price):
    """A market number as a finite float, or None past the float range.

    A price that large cannot be paid, so its order is never a sale to
    attribute; dropping it keeps the step math finite (#1727).
    """
    try:
        value = float(price or 0)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _market_row(row):
    """A market order/bid row with a usable price, or None.

    Rows come off the wire and masks index price unguarded: one with
    price "oops" turned a min() or market_net() into a crash. Dropping it
    here keeps every stored row safe to index (#2173).
    """
    if not isinstance(row, dict) or row.get("price") is None:
        return None
    price = _price_float(row.get("price"))
    if price is None:
        return None
    normalized = dict(row)
    normalized["price"] = int(price) if price.is_integer() else price
    return normalized


def _commission_row(row):
    """An open-commission row the fill/cancel masks can index, or None.

    The masks read id, poster, gold and xp without a guard, so a row
    missing one of them is dropped at the source.
    """
    if not isinstance(row, dict) or row.get("id") is None:
        return None
    if not str(row.get("poster") or "").strip():
        return None
    if row.get("gold") is None or row.get("xp") is None:
        return None
    gold = _price_float(row.get("gold"))
    xp = _price_float(row.get("xp"))
    if gold is None or xp is None:
        return None
    normalized = dict(row)
    normalized["gold"] = int(gold) if gold.is_integer() else gold
    normalized["xp"] = int(xp) if xp.is_integer() else xp
    return normalized


def attribute_market_pnl(
    prev_orders, cur_orders, gold_delta, pending_gold=0.0, inv_names=()
):
    """Attribute vanished own listings to sales the purse actually paid for.

    `own_orders` is a market snapshot, refreshed only by market_list, so an
    order that disappears from it may have filled, been cancelled, or
    expired. Only a fill pays: pool positive gold received since the last
    snapshot and credit a vanished order only while that pool covers its
    after-tax net. A vanished order whose item is back in the inventory was
    returned, so it is never credited as a sale. The unclaimed pool carries
    forward because the fill and the snapshot that reveals it land on
    different steps.

    Returns (market_pnl, pending_gold).
    """
    prev = {o.get("id"): o for o in (prev_orders or [])}
    cur = {o.get("id"): o for o in (cur_orders or [])}
    nets = {}
    for order in list(prev.values()) + list(cur.values()):
        price = _price_float(order.get("price"))
        if price is not None:
            nets[order.get("id")] = market_net(price)
    pool = min(
        max(0.0, _price_float(pending_gold) or 0.0)
        + max(0.0, _price_float(gold_delta) or 0.0),
        sum(nets.values()),
    )
    returned = list(inv_names or ())
    credited = 0.0
    for oid, net in sorted(nets.items(), key=lambda kv: kv[1], reverse=True):
        if oid in cur or net > pool:
            continue
        name = srv.ITEM_DEFS.get(prev[oid].get("item"), {}).get("name")
        if name is None:
            # Market order rows carry the display name, which is not an
            # ITEM_DEFS key, so fall back to it as-is (#1606).
            name = prev[oid].get("item")
        if name and name in returned:
            # The item came back: a cancel or an expiry, not a sale.
            returned.remove(name)
            continue
        pool -= net
        credited += net
    # Gold beyond the value of what is still listed cannot be sale proceeds;
    # drop it so a much later cancel cannot spend an old kill's gold.
    outstanding = 0.0
    for order in cur.values():
        price = _price_float(order.get("price"))
        if price is not None:
            outstanding += market_net(price)
    return credited, min(pool, outstanding)


# Standing-bid broker terms, read from the engine at import; the formula
# lives in economy_rules (getattr fallbacks as elsewhere).
BROKER_FEE_PCT = getattr(srv, "BROKER_FEE_PCT", economy_rules.BROKER_FEE_PCT)


def broker_fee(price):
    """Gold sunk to the treasury on bid create/modify: percent of value,
    minimum 1 gold."""
    return economy_rules.broker_fee(price, BROKER_FEE_PCT)


def _credit_counts(credits):
    """Normalize the server's gathered_units map to nonnegative int counts."""
    out = {}
    for iid, qty in (credits or {}).items():
        try:
            out[iid] = max(0, int(qty or 0))
        except (TypeError, ValueError):
            out[iid] = 0
    return out


def inventory_value(names, gathered_units=None):
    """Merchant payout for a carried item list (unresolvable names count 0).

    Used by the "econ" reward mode to price loot pickups, crafts, and
    sales into the step reward. Credits from gathered_units price only as
    many copies of an item as the player actually harvested; the rest keep
    full value."""
    credits = _credit_counts(gathered_units)
    total = 0
    for n in names or []:
        iid = srv.find_item_by_name(srv.ITEM_DEFS, n)
        if not iid:
            continue
        gathered = credits.get(iid, 0) > 0
        if gathered:
            credits[iid] -= 1
        total += merchant_value(iid, gathered)
    return total


# --- Quest catalog (mirrors server.py QUESTS) --------------------------------
# What the Town Guard quest IS, in one place, so models (and their trainers)
# don't have to reverse-engineer it from reward traces:
#   giver:      Town Guard ("guard") in town_square -- accept AND turn-in both
#               require standing in his room;
#   goal:       craft 1x Ancient Guardian Charm from 1x Treant Bark +
#               1x Troll Hide + 1x Ectoplasm (craft_charm action);
#   reward:     fixed every completion (repeatable): XP + gold + score;
#   flow:       quest_accept -> collect mats -> craft_charm -> quest_turn_in.
# Values below prefer the live server constants (getattr fallbacks keep this
# importable even if the server module ever drops them).
QUEST_GIVER_ID = getattr(srv, "QUEST_GUARD_NPC", "guard")
QUEST_GIVER_NAME = "Town Guard"
QUEST_GIVER_ROOM = "town_square"
QUEST_RESULT_ID = getattr(srv, "QUEST_CHARM_RESULT", "ancient_guardian_charm")
QUEST_INPUT_IDS = list(
    getattr(
        srv, "QUEST_CHARM_INPUTS", {"treant_bark": 1, "troll_hide": 1, "ectoplasm": 1}
    ).keys()
)
QUEST_REWARD_XP = getattr(srv, "QUEST_GUARD_XP", 50)
QUEST_REWARD_GOLD = getattr(srv, "QUEST_GUARD_GOLD", 25)
QUEST_REWARD_POINTS = getattr(srv, "QUEST_GUARD_POINTS", 15)

QUESTS = {
    "guard_charm": {
        "giver_id": QUEST_GIVER_ID,
        "giver_name": QUEST_GIVER_NAME,
        "room": QUEST_GIVER_ROOM,
        "inputs": list(QUEST_INPUT_IDS),
        "result": QUEST_RESULT_ID,
        "reward_xp": QUEST_REWARD_XP,
        "reward_gold": QUEST_REWARD_GOLD,
        "reward_points": QUEST_REWARD_POINTS,
        "repeatable": True,
    },
    "delver": {
        "giver_id": QUEST_GIVER_ID,
        "giver_name": QUEST_GIVER_NAME,
        "room": QUEST_GIVER_ROOM,
        "inputs": [],
        "result": None,
        "reward_xp": getattr(srv, "QUEST_DELVER_XP", 30),
        "reward_gold": getattr(srv, "QUEST_DELVER_GOLD", 15),
        "reward_points": getattr(srv, "QUEST_DELVER_POINTS", 10),
        "repeatable": True,
    },
}

# Sister Maren's chains (server QUEST_GIVERS["healer"]); same mirror pattern
# as the guard quests so trainers can price all four chains (#183).
_HEALER = getattr(srv, "QUEST_GIVERS", {}).get("healer", {})
MAREN_ID = "healer"
MAREN_NAME = _HEALER.get("name", "Sister Maren")
MAREN_ROOM = _HEALER.get("room", "healing_spring")

QUESTS.update(
    {
        "remedy": {
            "giver_id": MAREN_ID,
            "giver_name": MAREN_NAME,
            "room": MAREN_ROOM,
            "inputs": list(
                getattr(srv, "QUEST_REMEDY_INPUTS", {"healing_herb": 3}).keys()
            ),
            "result": None,
            "reward_xp": getattr(srv, "QUEST_REMEDY_XP", 20),
            "reward_gold": getattr(srv, "QUEST_REMEDY_GOLD", 10),
            "reward_points": getattr(srv, "QUEST_REMEDY_POINTS", 8),
            "repeatable": True,
        },
        "tonic": {
            "giver_id": MAREN_ID,
            "giver_name": MAREN_NAME,
            "room": MAREN_ROOM,
            "inputs": list(
                getattr(srv, "QUEST_TONIC_INPUTS", {"fortitude_tonic": 1}).keys()
            ),
            "result": None,
            "reward_xp": getattr(srv, "QUEST_TONIC_XP", 40),
            "reward_gold": getattr(srv, "QUEST_TONIC_GOLD", 20),
            "reward_points": getattr(srv, "QUEST_TONIC_POINTS", 12),
            "repeatable": True,
        },
    }
)

QUEST_DELVER_REWARD_XP = QUESTS["delver"]["reward_xp"]
QUEST_DELVER_REWARD_GOLD = QUESTS["delver"]["reward_gold"]
QUEST_DELVER_REWARD_POINTS = QUESTS["delver"]["reward_points"]


def quest_charm_cost():
    """Merchant value of the charm mats (what selling them would pay).

    Treant Bark 10 + Troll Hide 18 + Ectoplasm 6 = 34 base. Used to teach
    profitability: the charm turn-in pays QUEST_REWARD_GOLD gold, so the
    gold-terms trade is reward minus cost (currently negative -- the quest
    pays in XP/score instead, which is exactly the tradeoff to learn)."""
    need = getattr(
        srv, "QUEST_CHARM_INPUTS", {"treant_bark": 1, "troll_hide": 1, "ectoplasm": 1}
    )
    total = 0
    for iid, qty in need.items():
        total += srv.ITEM_DEFS.get(iid, {}).get("value", 0) * qty
    return total


def quest_charm_net():
    """Gold-terms P&L of one charm cycle: turn-in gold minus mat value."""
    return QUEST_REWARD_GOLD - quest_charm_cost()


# Stats-flag keys per quest: (quest id, active-flag, ready-flag). Guard
# readiness is the crafted flag; the other three use server ready flags.
_QUEST_FLAG_SPECS = (
    ("guard_charm", "quest_guard_active", "guard_charm_crafted"),
    ("delver", "quest_delver_active", "quest_delver_ready"),
    ("remedy", "quest_remedy_active", "quest_remedy_ready"),
    ("tonic", "quest_tonic_active", "quest_tonic_ready"),
)


def quest_transitions(before, after):
    """Pure per-quest accept/turn_in/ready transitions from stats-flag
    snapshots (dicts of flag -> bool, as step() reads them). Extracted so
    the transition matrix is unit-testable without a connection (#183)."""
    out = {}
    for qid, akey, rkey in _QUEST_FLAG_SPECS:
        ab, aa = bool(before.get(akey)), bool(after.get(akey))
        rb, ra = bool(before.get(rkey)), bool(after.get(rkey))
        out[qid] = {
            "accepted": (not ab) and aa,
            "turned_in": ab and (not aa),
            "became_ready": (not rb) and ra,
        }
    return out


def quest_stage(obs, quest="guard_charm"):
    """Human-readable quest stage for a structured obs dict (debug/logs).

    guard_charm stages: "no_quest", "collect" (active, mats missing),
    "ready_turn_in" (active + charm crafted), "charm_no_quest" (holding a
    charm but no active quest -- accept first, then craft counts).
    delver stages: "no_quest", "collect" (active, floors missing),
    "ready_turn_in" (active + floors cleared).
    remedy/tonic stages: "no_quest", "collect", "ready_turn_in".
    """
    if quest == "delver":
        active = bool(obs.get("quest2_active"))
        ready = bool(obs.get("quest2_ready"))
        if active and ready:
            return "ready_turn_in"
        if active:
            return "collect"
        return "no_quest"
    if quest in ("remedy", "tonic"):
        # quest3_* = remedy, quest4_* = tonic (quest2_* = delver pattern).
        pre = "quest3" if quest == "remedy" else "quest4"
        active = bool(obs.get(pre + "_active"))
        ready = bool(obs.get(pre + "_ready"))
        if active and ready:
            return "ready_turn_in"
        if active:
            return "collect"
        return "no_quest"
    active = bool(obs.get("quest_active"))
    ready = bool(obs.get("quest_ready"))
    has_charm = bool(obs.get("quest_has_charm"))
    if active and ready:
        return "ready_turn_in"
    if active:
        return "collect"
    if has_charm:
        return "charm_no_quest"
    return "no_quest"


# Every direction used anywhere in world.json -- including the dungeon
# travel spellings "up"/"down" and the graveyard dungeon doorway "enter".
DIRECTIONS = sorted({d for room in srv.ROOMS.values() for d in room["exits"]})
DIRECTIONS = sorted(set(DIRECTIONS) | {srv.DUNGEON_ENTRANCE_DIR, "up", "down"})

# Discrete action space. "attack"/"take"/"buy"/... act on whichever npc/item
# is first in the room's list -- a fixed-size discrete space can't easily
# parameterize "attack THIS specific one of N targets" without a more complex
# action head, so this is the practical MVP. Extend _action_cmd below if
# you want to add targeted actions, multi-discrete spaces, etc.
#
# Client-verifiable gating: actions whose prerequisites are visibly missing
# (wrong room, no gold, no mats) map to None instead of a guaranteed-error
# command. Agents read valid_action_mask() and only ever pick valid actions,
# so training steps are never wasted on sure rejections. Anything the client
# can't verify (merchant stock, party timing) still goes through and errors
# as a learning signal.

# Cost/location rules mirrored from the server (getattr fallbacks keep this
# importable even if the server module ever drops the constants).
REST_COST = getattr(srv, "REST_COST", 2)
HEAL_COST = getattr(srv, "HEAL_COST", 5)
HEALER_NAME = "Sister Maren"

# Carry-cap mirror (server authoritative; this only gates masks the same way
# cmd_take/gather/buy/market_buy reject: worn gear and up to 5 arrows ride free).
INVENTORY_CAP = getattr(srv, "INVENTORY_CAP", 24)
# stats_view truncates the inventory to this many display names
# (src/server.py), so at the cap the obs list cannot show a new item.
INV_NAMES_CAP = 20
AMMO_EXEMPT_COUNT = getattr(srv, "AMMO_EXEMPT_COUNT", 5)
PARTY_MAX_MEMBERS = getattr(srv, "PARTY_MAX_MEMBERS", 4)
AMMO_IDS = frozenset(
    getattr(
        srv,
        "AMMO_BONUS",
        {
            "arrow": 0,
            "iron_arrow": 1,
            "steel_arrow": 2,
            "fire_arrow": 3,
            "blood_arrow": 4,
        },
    )
)
# Server combat reads ITEM_DEFS[best]["ammo_effect"]["kind"]. The "none"
# slot covers an uneffected arrow or no fired arrow at all. The other slots
# follow the kinds present in world data; the frozen OBS_SIZE check below
# fails loudly if a world edit adds one, and a rename with the same count
# reorders the flags, so it is a 2.0 change too.
AMMO_EFFECT_KINDS = ("none",) + tuple(
    sorted(
        {
            (srv.ITEM_DEFS.get(iid, {}).get("ammo_effect") or {}).get("kind")
            for iid in AMMO_IDS
        }
        - {None}
    )
)


# Exact display-name and id hits in the server resolver's own priority order
# (first item wins), so a known name answers without the linear scan. A hit is
# validated against the live table below: a renamed or removed item falls back
# to the server's resolver instead of answering from a stale map.
_ITEM_EXACT = {}
for _iid in srv.ITEM_DEFS:
    _defn = srv.ITEM_DEFS.get(_iid, {})
    _ITEM_EXACT.setdefault(_defn.get("name", _iid).lower(), _iid)
    _ITEM_EXACT.setdefault(_iid.lower(), _iid)


def _is_ammo_name(name):
    """Resolve through the server: AMMO_BONUS is the authoritative family."""
    frag = (name or "").lower()
    iid = _ITEM_EXACT.get(frag)
    if iid is not None:
        defn = srv.ITEM_DEFS.get(iid, {})
        if frag == defn.get("name", iid).lower() or frag == iid.lower():
            return iid in AMMO_IDS
    return srv.find_item_by_name(srv.ITEM_DEFS, name) in AMMO_IDS


def pack_units(state):
    """Pack load in units. Prefer the server's own count from the stats
    event (state["pack_units"]): the 20-name inv list truncates near the
    cap, so counting names under-reports 21-24-unit packs and leaves
    take/gather/buy mask-valid when the server will reject them (#191).
    Falls back to name-counting when no stats have landed yet."""
    if state.get("pack_units") is not None:
        return max(0, int(state["pack_units"]))
    inv = state.get("inv_names") or []
    units = len(inv)
    for slot in (state.get("equipped"), state.get("armor"), state.get("offhand")):
        if slot and slot in inv:
            units -= 1
    arrows = sum(1 for n in inv if _is_ammo_name(n))
    units -= min(arrows, AMMO_EXEMPT_COUNT)
    return max(0, units)


def pack_full(state):
    cap = state.get("pack_max") or INVENTORY_CAP
    return pack_units(state) >= cap


# --- Trainer-side spawn plumbing (#417) --------------------------------------
# Spawn spreading is a trainer concern: the env pays no novelty by contract
# (Novelty is always 0.0 in the reward vector -- trainers supply it), so the
# primitives live here, torch-free, for both torch_agents trainers to share.
#
# The server has no teleport and always places a character in START_ROOM, on
# login and again on every death. A farm of N trainers therefore shares one
# starting observation and one respawn point, and 16 agents observing the
# same room is exactly what the learning pilot measured. Spreading is done
# by walking the exits, not by moving world.json (the world lane owns it).

RETRY_BASE_DELAY = 1.0
RETRY_MAX_DELAY = 60.0
# A moved character's room event can trail the move reply under latency; a
# hop is only called refused after this many step delays with no room change.
WALK_SETTLE_TRIES = 3
# Same tuple the legacy supervisor already retries on. websockets raises
# ConnectionClosed from a dead socket mid-step; OSError covers a refused
# connect on Windows; asyncio.TimeoutError covers the connect/close waits.
CONNECTION_ERRORS = (
    ConnectionError,
    OSError,
    asyncio.TimeoutError,
    websockets.ConnectionClosed,
)


def reachable_path(rooms, start, goal, blocked=()):
    """Shortest direction sequence walking `start` -> `goal` over a
    {room_id: {"exits": {dir: room}}} map, or None when unreachable.

    Directed edges only, on purpose: world.json carries one-way exits (the
    four escape shafts from #415), so a BFS that invented the reverse edge
    would hand trainers paths that do not exist.

    `blocked` rooms are never used as transit, but the goal itself may be
    one: callers that deliberately enter a dangerous room still need a way
    to get there.
    """
    if start == goal:
        return []
    if start not in rooms or goal not in rooms:
        return None
    blocked = set(blocked)
    seen = {start}
    queue = [(start, [])]
    while queue:
        room, path = queue.pop(0)
        for direction, dest in (rooms[room].get("exits") or {}).items():
            if dest in seen or dest not in rooms:
                continue
            walked = path + [direction]
            if dest == goal:
                return walked
            if dest in blocked:
                continue
            seen.add(dest)
            queue.append((dest, walked))
    return None


def hostile_room_ids():
    """Rooms with a hostile resident, from the static world and live table."""
    rooms = {v.get("room") for v in srv.WORLD["npcs"].values() if v.get("hostile")}
    rooms.update(
        npc.get("room")
        for npc in (getattr(srv, "npcs", {}) or {}).values()
        if npc.get("hostile")
    )
    rooms.discard(None)
    return rooms


def safe_spread_rooms(start=None):
    """Surface rooms a trainer may park a character in to break spatial
    collapse: walkable from the spawn room without crossing a hostile room,
    not inside a dungeon, and with no hostile npc resident (a trainee dropped
    into a rat room starts the episode already dying). Indoor rooms are fine
    -- the criterion is safety, not weather. Sorted for stable per-index
    assignment.
    """
    start = start or srv.START_ROOM
    hostile_rooms = hostile_room_ids()
    return sorted(
        room_id
        for room_id in srv.ROOMS
        if room_id not in hostile_rooms
        and not srv.dungeon_for_room(room_id)
        and reachable_path(srv.ROOMS, start, room_id, blocked=hostile_rooms) is not None
    )


def reset_backoff_delay(
    attempt, backoff_base=RETRY_BASE_DELAY, backoff_max=RETRY_MAX_DELAY, jitter=0.0
):
    """Capped exponential delay without an unbounded integer exponent.

    ``2 ** (attempt - 1)`` overflows as a float after about 1025 attempts,
    which used to end an otherwise indefinite retry loop. Once the exponent
    reaches the cap no larger power can change the result, so stop growing it.
    """
    exponent = max(0, min(attempt - 1, 64))
    return min(backoff_max, backoff_base * (2**exponent) + jitter)


async def reset_with_retry(
    env,
    name="",
    on_retry=None,
    backoff_base=RETRY_BASE_DELAY,
    backoff_max=RETRY_MAX_DELAY,
    jitter=0.0,
    should_stop=None,
    sleep=asyncio.sleep,
):
    """`await env.reset()` with logged, capped exponential retry.

    A connection error out of reset() used to kill a torch runner task with
    no trace at all: asyncio.gather reported only the first failure, the
    summary printed only the runners that finished, and nothing was logged
    per runner -- so 4 of 16 pilot trainees could vanish mid-run with zero
    evidence (#418). Every failed attempt is now reported, and errors that
    are not connection problems still propagate immediately.
    """
    attempt = 0
    while True:
        try:
            return await env.reset()
        except CONNECTION_ERRORS as error:
            attempt += 1
            # Jitter goes inside the cap and the exponent never grows past
            # the point where the cap has already been reached.
            delay = reset_backoff_delay(attempt, backoff_base, backoff_max, jitter)
            if on_retry is not None:
                on_retry(attempt, delay, error)
            else:
                print(
                    f"[{name or 'agent'}] reset failed (attempt {attempt}): "
                    f"{error}; retrying in {delay:.1f}s",
                    flush=True,
                )
            if should_stop is not None and should_stop():
                raise
            await sleep(delay)


# Guild play (#591). The role keeps this much gold on its person and banks the
# rest; it draws a fixed step back only when it is short. Both are constants so
# the behaviour is auditable rather than learned, and the vault exists to make
# death cheaper rather than to be optimised.
GUILD_RESERVE_GOLD = 60
# The server expires an invitation after this many seconds; the env clears its
# own copy on the same clock so `guild_join` is not offered for a dead invite.
GUILD_INVITE_TTL_SECONDS = 300
# Rank ladder: inviting and withdrawing need officer or better (server rule).
GUILD_OUTRANK = ("leader", "officer")
GUILD_WITHDRAW_STEP = 40
# Bank role (#153). A reserve stays in the purse for rest, heal and shop fees,
# and the role moves only one step per decision so a masked action cannot
# strip the whole purse before a death.
BANK_KEEP_PURSE = 20
BANK_MOVE_STEP = 40

ACTIONS = [f"move_{d}" for d in DIRECTIONS] + [
    "attack",
    "take",
    "rest",
    "look",
    "buy",
    "sell",
    "equip",
    "use",
    "craft",
    "market_post",
    "market_buy",
    "market_cancel",
    "market_list",
    "party_invite",
    "party_accept",
    "party_leave",
    "party_info",
    # Quest + gear-craft actions appended last so existing indices never shift.
    "quest_accept",
    "quest_turn_in",
    "quest_list",
    "craft_charm",
    "quest2_accept",
    "quest2_turn_in",
    "craft_iron",
    "buy_arrows",
    "craft_arrows",
    # New crafting actions for buffs and ammo.
    "craft_sharpening_oil",
    "craft_fortitude_tonic",
    "craft_greater_sharpening_oil",
    "craft_ironhide_draught",
    # Gathering and commission actions.
    "gather",
    "commission_post",
    "commission_list",
    "commission_fill",
    "commission_cancel",
    # Market stall expansion (buy +1 sell-order slot; fee -> treasury).
    "market_expand",
    # Healer visit (full heal, but only on Sister Maren's tile).
    "heal",
    # Endgame craft: Warden's Trophy + mats -> fixed-damage blade.
    "craft_wardens_blade",
    # Ammo variant crafts (feed the ammo family) + mid-tier blade.
    "craft_iron_arrow",
    "craft_steel_arrow",
    "craft_serpentbrand",
    # Shedding load: only valid with a full pack (server rule).
    "drop",
    # Sister Maren's chains (#183): accept/turn_in mirror the guard and
    # delver actions. Appended last (never-shift rule); pre-#194
    # checkpoints restart fresh.
    "quest3_accept",
    "quest3_turn_in",
    "quest4_accept",
    "quest4_turn_in",
    # Standing buy order (#158): escrowed bid from the market room.
    "market_buy_order",
    # Flee combat when hurt or outnumbered.
    "flee",
    # Companion playstyle (#535): acquire, summon, dismiss, inspect.
    "companion_adopt",
    "companion_summon",
    "companion_dismiss",
    "companion_status",
    # Guild play (#591). Appended last (never-shift rule), so a pre-#591
    # checkpoint keeps its action indices; the action space itself grows,
    # which is why this lands in its own release.
    "guild_create",
    "guild_invite",
    "guild_join",
    "guild_deposit",
    "guild_withdraw",
    "guild_disband",
    "guild_leave",
    # Refresh: the server pushes guild state only when asked, so the role
    # needs one action that asks. Appended after the verbs above.
    "guild_info",
    # Bank vs purse (#153). Appended last so earlier action indices survive.
    "bank_deposit",
    "bank_withdraw",
]
N_ACTIONS = len(ACTIONS)
# Frozen for the 1.x line (#1493): the action list may only grow in a 2.0
# release, because a checkpoint's head shape is bound to this count.

# Curriculum unlock sets (action names gated below their stage).
STAGE1_UNLOCK = {"move_enter", "move_down", "quest2_accept", "quest2_turn_in"}
STAGE2_UNLOCK = {
    "gather",
    "quest_accept",
    "quest_turn_in",
    "quest3_accept",
    "quest3_turn_in",
    "quest4_accept",
    "quest4_turn_in",
} | {a for a in ACTIONS if a == "craft" or a.startswith("craft_")}
STAGE3_UNLOCK = {
    "market_post",
    "market_buy",
    "market_cancel",
    "market_expand",
    "commission_post",
    "commission_list",
    "commission_fill",
    "commission_cancel",
    "market_buy_order",
    "bank_deposit",
    "bank_withdraw",
}

# Action metadata: market actions whose command asks the server for a fresh
# market snapshot, so the next observation sees the new book. Every market
# action except the read-only list changes the book; the plan for an action
# carries this flag, and applying it is the caller's job.
REFRESH_MARKET_ACTIONS = frozenset(
    a for a in ACTIONS if a.startswith("market_") and a != "market_list"
)

# Recipe ids the generic "craft" action may emit (kept in check so it never
# picks an unmapped recipe like mule_deed). Simpler recipes first.
_GENERIC_CRAFT_RECIPES = [
    "arrows",
    "field_ration",
    "iron_arrows",
    "sharpening_oil",
    "bandage",
    "fortitude_tonic",
    "reinforced_leather",
    "greater_sharpening_oil",
    "ironhide_draught",
    "iron_plate",
    "serpentbrand",
    "ancient_guardian_charm",
    "wardens_blade",
    "steel_arrows",
]


_MISSING = object()


class ObsField:
    """One declared component of the flat observation vector.

    `width` is 1 for a scalar and the vector length otherwise; `default`
    marks a field the flattener may omit (hand-built test dicts predating
    it), while a field without one must be present.
    """

    __slots__ = ("key", "width", "default")

    def __init__(self, key, width, default=_MISSING):
        self.key = key
        self.width = width
        self.default = default

    def value(self, obs):
        if self.default is _MISSING:
            return obs[self.key]
        return obs.get(self.key, self.default)


# The observation schema, declared once. Order is the flat vector order, so
# new fields are appended and earlier indices never shift (a pre-existing
# checkpoint with a different size restarts fresh anyway). The builder,
# flatten_obs and OBS_SIZE all read this table.
OBS_FIELDS = (
    ObsField("room_onehot", len(ROOM_LIST)),
    ObsField("is_dungeon", 1),
    ObsField("floor_norm", 1),
    ObsField("exits_mask", len(DIRECTIONS)),
    ObsField("npc_presence", len(NPC_LIST)),
    ObsField("npc_unknown_count", 1),
    ObsField("item_presence", len(ITEM_LIST)),
    ObsField("inv_presence", len(ITEM_LIST)),
    ObsField("equipped_flag", 1),
    ObsField("inv_unknown_flag", 1),
    # Scalars: hp_frac, gold_norm, score_norm, variety, allies_norm,
    # party_norm, level_norm, xp_progress, market_norm, market_any,
    # tax_rate, tax_min_norm, own_net_norm, flip_margin_norm, inv_value_norm.
    ObsField("hp_frac", 1),
    ObsField("gold_norm", 1),
    ObsField("score_norm", 1),
    ObsField("variety", 1),
    ObsField("allies_norm", 1),
    ObsField("party_norm", 1),
    ObsField("level_norm", 1),
    ObsField("xp_progress", 1),
    ObsField("market_norm", 1),
    ObsField("market_any", 1),
    ObsField("tax_rate", 1),
    ObsField("tax_min_norm", 1),
    ObsField("own_net_norm", 1),
    ObsField("flip_margin_norm", 1),
    ObsField("inv_value_norm", 1),
    # Quest block: active/ready/has_charm/3 mats/giver_here.
    ObsField("quest_active", 1),
    ObsField("quest_ready", 1),
    ObsField("quest_has_charm", 1),
    ObsField("quest_mat_bark", 1),
    ObsField("quest_mat_hide", 1),
    ObsField("quest_mat_ecto", 1),
    ObsField("quest_giver_here", 1),
    # Delver quest block.
    ObsField("quest2_active", 1),
    ObsField("quest2_ready", 1),
    ObsField("quest2_giver_here", 1),
    # Maren chains (#183): remedy then tonic, appended after the others.
    ObsField("quest3_active", 1),
    ObsField("quest3_ready", 1),
    ObsField("quest3_giver_here", 1),
    ObsField("quest4_active", 1),
    ObsField("quest4_ready", 1),
    ObsField("quest4_giver_here", 1),
    # Ammo count (bows eat one per shot) and the buff/gear block.
    ObsField("arrows_norm", 1),
    ObsField("buff_attack", 1),
    ObsField("buff_dr", 1),
    ObsField("ammo_best_norm", 1),
    ObsField("defense_norm", 1),
    # Descent-readiness hint (#335), terrain flags (#424), bank (#153) and
    # loaded ammo effects (#986): appended last, defaults so older hand-built
    # observation dicts still flatten.
    ObsField("adaptive_score", 1, 0.0),
    ObsField("wild_flag", 1, 0.0),
    ObsField("indoor_flag", 1, 0.0),
    ObsField("bank_norm", 1, 0.0),
    ObsField(
        "ammo_effect_flags",
        len(AMMO_EFFECT_KINDS),
        [0.0] * len(AMMO_EFFECT_KINDS),
    ),
)


def flatten_obs(obs):
    """Turn the structured observation dict into one flat list of floats,
    e.g. for np.array(flatten_obs(obs)) or torch.tensor(...). Kept as a
    plain list (no numpy dependency in this file) so it's usable regardless
    of what ML framework you're using."""
    out = []
    for field in OBS_FIELDS:
        value = field.value(obs)
        if field.width == 1:
            out.append(value)
        else:
            out.extend(value)
    return out


# Frozen for the 1.x line (#1493): adding a field, even an optional one,
# changes the policy input and is a 2.0 checkpoint-format change. A literal
# rather than a sum, so a world edit that widens a derived field (ammo effect
# kinds, room or item lists) is refused by assert_obs_size instead of
# silently invalidating every checkpoint (#1609).
OBS_SIZE = 228


def assert_obs_size(fields, size=OBS_SIZE):
    """Fail loudly when the declared schema no longer matches the frozen
    width: every 1.x checkpoint is keyed to `size`."""
    width = sum(field.width for field in fields)
    if width != size:
        raise RuntimeError(
            f"observation schema drifted: fields sum to {width}, but the "
            f"frozen OBS_SIZE is {size}; a new field or ammo effect kind "
            f"invalidates every 1.x checkpoint"
        )
    return size


def declared_obs(obs):
    """The builder's contract check: every declared field present, in order.

    Optional fields are filled with their defaults; a missing required one
    fails here instead of producing a short flat vector later. Extra keys
    (debug-only readouts) pass through untouched.
    """
    for field in OBS_FIELDS:
        if field.key not in obs:
            if field.default is _MISSING:
                raise KeyError(f"observation missing declared field {field.key!r}")
            obs[field.key] = field.default
    return obs


class TextMMOEnv:
    """One instance = one connected character. Create several instances
    (different names) for multi-agent training; they're independent
    WebSocket connections into the same shared, persistent world, so
    multiple ML agents (and/or bots, and/or humans) can occupy it together
    -- including sharing party dungeons and trading on the same market."""

    def __init__(
        self,
        name,
        url=DEFAULT_URL,
        step_delay=0.15,
        max_steps=None,
        reward_mode="score",
        curriculum_stage=3,
        curriculum_auto=False,
        connect_timeout=10.0,
        close_timeout=5.0,
        connect_retries=3,
        goal=None,
        spawn_room=None,
        reward_formula=None,
        reward_fn=None,
        telemetry=None,
    ):
        if reward_mode not in REWARD_MODES:
            raise ValueError(
                f"reward_mode must be one of {REWARD_MODES}, got {reward_mode!r}"
            )
        # The world tables this schema was built from are fixed by now (a
        # plugin or test may have changed them after import): refuse to build
        # an env whose observation width no longer matches the 1.x contract.
        assert_obs_size(OBS_FIELDS)
        if curriculum_stage not in (0, 1, 2, 3):
            raise ValueError(f"curriculum_stage must be 0-3, got {curriculum_stage!r}")
        if spawn_room is not None and spawn_room not in srv.ROOMS:
            raise ValueError(f"spawn_room {spawn_room!r} is not a room in world.json")
        self.name = str(name).strip()
        # Folded once: _is_me runs thousands of times per observation.
        self._name_lower = self.name.lower()
        # Never derive the login credential from the character name alone:
        # the name is public, the secret is not (#2422). Filled on connect.
        self._auth_token = None
        self.url = url
        self.step_delay = step_delay
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        # Custom reward (#68). A formula (or a plugin's reward hook) replaces
        # the mode computation outright, social/formation shaping included,
        # so both are exposed as signals instead of being applied silently.
        # Compiled here, not lazily: a typo should stop the run at startup,
        # not once per step for the next six hours.
        self._formula = compile_formula(reward_formula) if reward_formula else None
        self._reward_fn = reward_fn
        self._has_custom_reward = self._formula is not None or reward_fn is not None
        self.custom_reward_errors = 0
        if reward_formula and reward_mode != "score":
            print(
                f"Warning: {name}: reward_formula is set, so reward_mode="
                f"{reward_mode!r} is ignored (the formula replaces it)",
                flush=True,
            )
        self.curriculum_stage = curriculum_stage
        self.curriculum_auto = curriculum_auto
        # Optional spread target walked after login (#417). None = the
        # server's own placement (START_ROOM), today's behavior unchanged.
        self.spawn_room = spawn_room
        # reset() timeouts: a half-dead socket's close handshake (or a
        # stalled listener's accept) must never wedge an agent task
        # forever -- supervisor tasks have no other way out of reset().
        self.connect_timeout = connect_timeout
        self.close_timeout = close_timeout
        self.connect_retries = connect_retries
        # Inheritable goal weights (#162 Phase 1): carried for info/metrics
        # only in this phase (reward stays mode-based); the supervisor sets
        # this from the registry at spawn.
        self.goal = dict(goal) if goal else None
        self.telemetry = telemetry
        self.ws = None
        self._reader_task = None
        # Set when the reader ends on a closed connection: a masked action
        # sends nothing, so step() must see the loss without a send error.
        self._socket_closed = False
        self._state = {
            "room_id": None,
            "exits": [],
            "npc_names": [],
            "item_names": [],
            "player_names": [],
            "arena": {},
            "is_dungeon": False,
            "dungeon_floor": 0,
            "party_size": 1,
            "shelter": False,
            "wild": False,
            "hp": 0,
            "max_hp": 1,
            "gold": 0,
            "bank": 0,
            "score": 0.0,
            "variety": 1.0,
            "level": 1,
            "xp": 0.0,
            "xp_to_next": 100.0,
            "equipped": None,
            "armor": None,
            "offhand": None,
            "defense": 0,
            "inv_names": [],
            # Full ammo counts from stats.ammo. None until a stats event with
            # that field lands, so older snapshots keep the inv-name path.
            "ammo_counts": None,
            "gathered_units": {},
            "deaths": 0,
            # Server-authoritative pack load + cap from the stats event
            # (None until the first stats lands; pack_units() falls back
            # to counting inv_names meanwhile).
            "pack_units": None,
            "pack_max": INVENTORY_CAP,
            "market_orders": 0,
            "market_state": None,
            "ge_coffer": None,
            "tax_rate": TAX_RATE,
            "tax_min": TAX_MINIMUM,
            "other_players": 0,
            # Guild state (#591), mirrored from the guild event payload and
            # from the server's own reply text: guild verbs predate the env,
            # so most of the signal arrives as prose.
            "guild_name": "",
            "guild_rank": "",
            "guild_members": 0,
            "guild_vault_gold": 0,
            "guild_invite": "",
            "guild_invite_at": 0.0,
            "guild_cycle": 0,
            # Quest state, mirrored from the server's stats event. Until the
            # first stats lands these stay False (no quest assumed).
            "quest_guard_active": False,
            "guard_charm_crafted": False,
            "quest_delver_active": False,
            "quest_delver_ready": False,
            "quest_remedy_active": False,
            "quest_remedy_ready": False,
            "quest_tonic_active": False,
            "quest_tonic_ready": False,
            # Last combat text seen (trainer signal; empty until first hit).
            "last_combat": "",
            "buff_attack_amount": 0,
            "buff_damage_reduction_amount": 0,
            # Market/gathering/commission mirrors (server is authoritative;
            # these only let action mapping see what events already said).
            "room_gold": 0,
            "gatherables": [],
            "market_slots": 3,
            "open_commissions": [],
            # Protocol handshake (#72): server's version from the welcome
            # event (None until login lands).
            "server_version": None,
            # Active companion sheet from the stats event (None when none).
            "companion": None,
        }
        self._pending_reward = 0.0
        self._login_error = None
        # Set when the login snapshot arrives (or the login is rejected), so
        # reset() can wait for it instead of a fixed sleep (#2387).
        self._login_settled = asyncio.Event()
        # Set by a market reply that answers a zero-delay step barrier (#2387).
        self._settle_waiter = None
        # Market requests sent and market replies applied. The barrier waits
        # for the reply to its own request, so a stale reply cannot settle it.
        self._market_requests = 0
        self._market_replies = 0
        self._pending_xp = 0.0  # accumulated "xp" event gains (for "xp" mode)
        self._pending_levels = 0  # accumulated "level_up" events (for "xp" mode)
        self._pending_market_list = (
            False  # refresh market snapshot after market actions
        )
        self._pending_arena = None  # queued arena command (enter/leave/status)
        # Order ids this step already asked to cancel; the market snapshot
        # only refreshes when the next step's market_list reply lands, so
        # without this two cancels in a row target the same id (#1903).
        self._cancelled_order_ids = set()
        # The last cancel sent, so the server's rejection can free it again.
        self._last_cancel_id = None
        # Ask price the server reported for this step's standing-bid fill
        # (None while the bid rests). Gold alone cannot tell a sweep refund
        # from an unrelated inflow in the same step (#2049).
        self._bid_fill_price = None
        # Exact price the server reported for this step's buy fill. A
        # simultaneous sale can hide the spend in the gold delta (#2171).
        self._buy_fill_price = None
        # Per-step death economics (#68). The server already sends the whole
        # accounting on the death event; the env read only the counter, so a
        # formula had no way to ask what a death cost.
        self._pending_deaths = 0
        self._pending_gold_lost = 0.0
        self._pending_gold_dropped = 0.0
        self._pending_xp_lost = 0.0
        self._steps_since_death = 0
        self._step_count = 0
        self._last_formation_step = -(10**9)  # paid-formation cooldown cursor
        self._mask_cache = None  # refreshed by every _build_obs()
        self._inv_type_cache = {}  # ditto: item-type -> first display name
        # Display name -> item id, resolved once. The item table is fixed for
        # a running env (dynamic shard ids register on the server, not here),
        # and the mask rebuild asks for the same names dozens of times.
        self._item_ids = {}
        self._flip_table = []  # ditto: per-holding value/margin rows
        self._book = None  # ditto: one market-book pass per observation (#2353)
        self._market_snapshot_seq = 0
        # Rooms traversed by the last reset()'s spawn walk, so a trainer can
        # tell setup apart from wherever the character wanders next (#417).
        self.walked_rooms: list[str] = []

    async def _reader(self):
        try:
            async for raw in self.ws:
                try:
                    self._apply_event(json.loads(raw))
                except (
                    ValueError,
                    RecursionError,
                    OverflowError,
                    KeyError,
                    TypeError,
                    AttributeError,
                ) as e:
                    # One malformed event must not kill the reader: decoder
                    # recursion exhaustion and field access are frame-local.
                    print(f"[{self.name}] reader event error: {e}", flush=True)
                    continue
        except websockets.ConnectionClosed:
            # Remember the loss: a masked action maps to no command and
            # would never send, so step() must end the episode anyway (#1776).
            self._socket_closed = True

    def _apply_event(self, event):
        """Fold one server event into state. Split out of _reader so event
        parsing (flags, commissions, combat, inventory) is unit-testable
        without a socket (#194)."""
        t = event.get("type")
        if t == "welcome":
            self._state["server_version"] = event.get("protocol_version")
        elif t == "room":
            self._state["room_id"] = event["id"]
            self._state["exits"] = event["exits"]
            self._state["npc_names"] = event["npcs"]
            self._state["item_names"] = event["items"]
            self._state["room_gold"] = event.get("gold", 0) or 0
            self._state["gatherables"] = event.get("gatherables") or []
            self._state["player_names"] = event["players"]
            # Only the arena pit room view carries this; a normal room clears
            # it so a stale match cannot keep offering player targets.
            self._state["arena"] = event.get("arena") or {}
            self._state["is_dungeon"] = event.get("is_dungeon", False)
            self._state["dungeon_floor"] = event.get("dungeon_floor") or 0
            # The room view's party_size is the first partied player's, not
            # this agent's: the stats event owns our own size (#1774).
            self._state["shelter"] = bool(event.get("shelter", False))
            self._state["wild"] = bool(event.get("wild", False))
            self._state["other_players"] = max(0, len(event["players"]) - 1)
        elif t == "stats":
            self._state["hp"] = event.get("hp", self._state["hp"])
            self._state["max_hp"] = event.get("max_hp", self._state["max_hp"]) or 1
            self._state["gold"] = event.get("gold", self._state["gold"])
            self._state["bank"] = int(event.get("bank", self._state["bank"]) or 0)
            self._state["score"] = event.get("score", self._state["score"])
            self._state["variety"] = event.get("variety", 1.0) or 1.0
            self._state["level"] = event.get("level", self._state["level"])
            self._state["xp"] = event.get("xp", self._state["xp"])
            self._state["xp_to_next"] = event.get(
                "xp_to_next", self._state["xp_to_next"]
            )
            self._state["party_size"] = event.get(
                "party_size", self._state["party_size"]
            )
            if self._state["party_size"] <= 1:
                # cmd_party_leave sends a stats event, not a party event; a
                # stale roster would keep counting old members as in-room
                # friendlies (#1906 review).
                self._state["party_info"] = None
            self._state["inv_names"] = event.get("inv", [])
            if "ammo" not in event:
                self._state["ammo_counts"] = None
            else:
                counts = {}
                for row in event.get("ammo") or []:
                    if not isinstance(row, dict):
                        continue
                    iid = row.get("id")
                    if not isinstance(iid, str) or not iid:
                        continue
                    # bool is an int subclass, but True must not read as one
                    # arrow and set a false effect flag.
                    count = row.get("count", 0)
                    if isinstance(count, bool):
                        count = 0
                    elif isinstance(count, str):
                        try:
                            count = int(count.strip())
                        except ValueError:
                            count = 0
                    elif not isinstance(count, int):
                        count = 0
                    counts[iid] = count
                self._state["ammo_counts"] = counts
            credits = event.get("gathered_units")
            if isinstance(credits, dict):
                self._state["gathered_units"] = dict(credits)
            # The name list truncates at 20 while the cap is 24, so
            # masks must use the server's own unit count (#191).
            if event.get("pack") is not None:
                self._state["pack_units"] = event["pack"]
            if event.get("pack_max") is not None:
                self._state["pack_max"] = event["pack_max"]
            self._state["equipped"] = event.get("equipped")
            self._state["armor"] = event.get("armor")
            self._state["offhand"] = event.get("offhand")
            self._state["defense"] = event.get("defense", 0)
            self._state["market_orders"] = event.get("market_orders", 0)
            self._state["market_slots"] = event.get(
                "market_slots", self._state.get("market_slots", 3)
            )
            if "companion" in event:
                self._state["companion"] = event.get("companion")
            # Quest flags ride along on every stats event (server's
            # stats_view always includes them now).
            if "quest_guard_active" in event:
                self._state["quest_guard_active"] = bool(event["quest_guard_active"])
            if "guard_charm_crafted" in event:
                self._state["guard_charm_crafted"] = bool(event["guard_charm_crafted"])
            if "quest_delver_active" in event:
                self._state["quest_delver_active"] = bool(event["quest_delver_active"])
            if "quest_delver_ready" in event:
                self._state["quest_delver_ready"] = bool(event["quest_delver_ready"])
            if "quest_remedy_active" in event:
                self._state["quest_remedy_active"] = bool(event["quest_remedy_active"])
            if "quest_remedy_ready" in event:
                self._state["quest_remedy_ready"] = bool(event["quest_remedy_ready"])
            if "quest_tonic_active" in event:
                self._state["quest_tonic_active"] = bool(event["quest_tonic_active"])
            if "quest_tonic_ready" in event:
                self._state["quest_tonic_ready"] = bool(event["quest_tonic_ready"])
            # Crafted buffs ride along on every stats event as a
            # {category: {amount, remaining}} dict (server's
            # stats_view always includes it now).
            buffs = event.get("buffs") or {}
            atk = buffs.get("attack") or {}
            dr = buffs.get("damage_reduction") or {}
            self._state["buff_attack_amount"] = (
                int(atk.get("amount", 0)) if atk.get("remaining", 0) > 0 else 0
            )
            self._state["buff_damage_reduction_amount"] = (
                int(dr.get("amount", 0)) if dr.get("remaining", 0) > 0 else 0
            )
            # The login snapshot is complete: reset() can stop waiting (#2387).
            self._login_settled.set()
        elif t == "combat":
            # Trainer signal only: last combat text (hits, deaths).
            # Reward still flows through score/xp/gold events.
            self._state["last_combat"] = event.get("text", "")
        elif t == "inventory":
            # Full (untruncated) pack list -- complements stats.inv's
            # 20-name cap for pack math (#191); slots ride along.
            items = event.get("items")
            if isinstance(items, list):
                self._state["inv_names"] = list(items)
            for slot in ("equipped", "armor", "offhand"):
                if event.get(slot) is not None:
                    self._state[slot] = event[slot]
        elif t == "score":
            # Covers assist payouts from other players' kills too --
            # those can arrive at any time, not just right after our
            # own action, which is why reward is accumulated here
            # rather than only diffed inside step().
            self._pending_reward += event.get("gained", 0.0) or 0.0
            self._state["score"] = event.get("total", self._state["score"])
        elif t == "market":
            self._market_replies += 1
            if self._settle_waiter is not None:
                self._settle_waiter.set()
            # Rows come off the wire: a malformed one must not reach the
            # observation build, which calls .get on every row (#2173). A
            # non-list container is just as malformed (#2217), and so is a
            # row whose price is not finite, which every book consumer
            # indexes without a guard.
            for key in ("orders", "bids"):
                rows = event.get(key)
                if not isinstance(rows, list):
                    event[key] = []
                    continue
                event[key] = [row for row in map(_market_row, rows) if row is not None]
            rows = event.get("history")
            if not isinstance(rows, list):
                event["history"] = []
            else:
                event["history"] = [row for row in rows if isinstance(row, dict)]
            self._market_snapshot_seq += 1
            self._state["market_state"] = event
            coffer = event.get("ge_coffer")
            if isinstance(coffer, dict):
                self._state["ge_coffer"] = dict(coffer)
            self._state["tax_rate"] = event.get("tax_rate", self._state["tax_rate"])
            self._state["tax_min"] = event.get("tax_min", self._state["tax_min"])
            # A list reply can predate a cancel sent after it was requested:
            # keep only ids this snapshot still lists. An id that is gone was
            # cancelled and can be forgotten; one still listed is in flight
            # and must stay skipped (#1903 review).
            live = set()
            for key in ("orders", "bids"):
                rows = event.get(key)
                if not isinstance(rows, list):
                    continue
                for row in rows:
                    if isinstance(row, dict) and row.get("id") is not None:
                        live.add(row["id"])
            self._cancelled_order_ids &= live
            if self._settle_waiter is not None:
                self._settle_waiter.set()
        elif t == "party":
            self._state["party_info"] = event
            members = event.get("members")
            if isinstance(members, list):
                # The roster is authoritative for the party size: a
                # membership change does not send a stats event, so the
                # stats mirror would stay stale (#1905).
                self._state["party_size"] = max(1, len(members))
        elif t == "guild":
            payload = event or {}
            self._state["guild_name"] = str(
                payload.get("name") or self._state["guild_name"]
            )
            members = payload.get("members")
            if not isinstance(members, list):
                members = []
            own = next(
                (
                    row
                    for row in members
                    if isinstance(row, dict)
                    and str(row.get("name") or "").lower() == self.name.lower()
                ),
                None,
            )
            if own is not None and own.get("rank"):
                self._state["guild_rank"] = str(own["rank"])
            elif str(payload.get("leader") or "").lower() == self.name.lower():
                self._state["guild_rank"] = "leader"
            self._state["guild_members"] = int(payload.get("member_count", 0) or 0)
            self._state["guild_vault_gold"] = int(payload.get("vault_gold", 0) or 0)
        elif t == "message":
            # The engine sends commission rows as data; older engines only
            # send the prose, so parse that as a fallback. The open-bounty
            # list stays stale until the next list call (fill/cancel treat
            # it as advisory).
            text = event.get("text", "")
            guild = str(self._state.get("guild_name") or "")
            rows = event.get("commissions")
            if rows is not None:
                if isinstance(rows, list):
                    rows = [
                        row for row in map(_commission_row, rows) if row is not None
                    ]
                else:
                    rows = []
                self._state["open_commissions"] = rows
            elif "Open commissions:" in text:
                self._state["open_commissions"] = _parse_commissions(text)
            elif "No open commissions" in text:
                self._state["open_commissions"] = []
            elif " invites you to join " in text:
                invited = _invited_to_guild(text)
                if invited:
                    self._state["guild_invite"] = invited
                    self._state["guild_invite_at"] = time.time()
            elif text.startswith("Guild ") and " founded." in text:
                self._state["guild_name"] = text[
                    len("Guild ") : text.index(" founded.")
                ]
                self._state["guild_rank"] = "leader"
                self._state["guild_members"] = 1
                self._state["guild_invite"] = ""
            elif text.startswith("You join "):
                self._state["guild_name"] = text[len("You join ") :].split(" as ")[0]
                self._state["guild_rank"] = "member"
                self._state["guild_invite"] = ""
                self._state["guild_members"] = max(
                    2, int(self._state.get("guild_members", 0) or 0)
                )
            elif guild and (
                text == f"You leave {guild}."
                or (
                    text.startswith(f"{guild} ")
                    and text.endswith((" is disbanded.", " is dissolved."))
                )
                or _kicked_from_guild(text, guild)
            ):
                # Anchored on the mirrored guild name: "You leave the party."
                # and chat prose like "Wolf: Foo is disbanded." are not guild
                # state (#1729). A disband reaches members as silence, so the
                # periodic guild_info call is what really notices it; these
                # texts just make the common paths immediate.
                self._clear_guild()
            elif guild and text.startswith(f"{guild} vault: "):
                try:
                    rest = text.split(" vault: ", 1)[1]
                    self._state["guild_vault_gold"] = int(rest.split(" gold")[0])
                except (IndexError, ValueError):
                    pass
            elif text.startswith(("You deposit ", "You withdraw ")) and (
                " The vault holds " in text
            ):
                # The server confirms a deposit or withdraw with
                # "You deposit N gold. The vault holds M gold."; anchoring on
                # "You " keeps chat and emote prose out of the mirror (#1729).
                try:
                    rest = text.split(" The vault holds ", 1)[1]
                    self._state["guild_vault_gold"] = int(rest.split(" gold")[0])
                except (IndexError, ValueError):
                    pass
            elif text.startswith("You buy ") and " for " in text:
                try:
                    self._buy_fill_price = float(
                        text.rsplit(" for ", 1)[1].split(" gold")[0]
                    )
                except (IndexError, ValueError):
                    pass
            elif text.startswith(("Your bid #", "Bid #")):
                self._note_bid_reply(text)
        elif t == "xp":
            self._pending_xp += event.get("gained", 0.0) or 0.0
            self._state["level"] = event.get("level", self._state["level"])
            self._state["xp"] = event.get("total", self._state["xp"])
            self._state["xp_to_next"] = event.get(
                "xp_to_next", self._state["xp_to_next"]
            )
        elif t == "level_up":
            self._pending_levels += 1
            self._state["level"] = event.get("level", self._state["level"])
            # The event carries the new caps, and a stats event may not
            # follow (only present contributors get one), so a stale max_hp
            # would make hp_frac exceed 1 (#1780).
            max_hp = event.get("max_hp")
            if max_hp:
                self._state["max_hp"] = max_hp
            attack = event.get("attack")
            if attack is not None:
                self._state["attack"] = attack
        elif t == "death":
            self._state["hp"] = self._state["max_hp"]
            self._state["deaths"] = self._state.get("deaths", 0) + 1
            self._pending_deaths += 1
            self._steps_since_death = 0
            self._pending_gold_lost += _as_float(event.get("gold_lost"))
            self._pending_gold_dropped += _as_float(event.get("gold_dropped"))
            self._pending_xp_lost += _as_float(event.get("xp_lost"))
        elif t == "error":
            text = event.get("text", "")
            if self._last_cancel_id is not None and (
                "No order #" in text or "Bids are managed" in text
            ):
                # The server refused the cancel, so the order is still
                # listed and must stay cancelable (#1971).
                self._cancelled_order_ids.discard(self._last_cancel_id)
                self._last_cancel_id = None
            if "Login rejected" in text or "already in use" in text:
                self._login_error = text
                self._login_settled.set()
            elif "disbanded recently" in text:
                # The server tombstones a disbanded name for thirty days, so
                # the next founding attempt needs a different one.
                self._state["guild_cycle"] = (
                    int(self._state.get("guild_cycle", 0) or 0) + 1
                )
            elif "not in a guild" in text and self._state.get("guild_name"):
                self._clear_guild()
            elif (
                text.startswith("You are already in ")
                and text.endswith(". Leave it first.")
                and not self._state.get("guild_name")
            ):
                # A reconnecting bot can be guilded on the server's side while
                # a fresh env knows nothing. Only the guild refusal has this
                # shape; the arena's "You are already in a match." and an
                # invite's "<name> is already in <guild>." must not be read
                # as a guild name.
                self._state["guild_name"] = text[
                    len("You are already in ") : -len(". Leave it first.")
                ]

    async def _send(self, cmd, **kwargs):
        if self.ws is None:
            # A failed reconnect leaves no socket behind. Raise the error the
            # trainers already retry on rather than an AttributeError from
            # the send itself, which reads like a bug in the caller.
            raise ConnectionError(f"{self.name}: no open socket for '{cmd}'")
        await self.ws.send(json.dumps({"cmd": cmd, **kwargs}))
        if cmd == "market_list":
            self._market_requests += 1

    async def _wait_for_input(self, event, timeout):
        """Wait for event or for the socket reader to end, at most timeout."""
        waiter = asyncio.ensure_future(event.wait())
        tasks = {waiter}
        reader = self._reader_task
        if reader is not None and not reader.done():
            tasks.add(reader)
        try:
            await asyncio.wait(
                tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            waiter.cancel()

    def _reader_ended(self):
        return self._socket_closed or (
            self._reader_task is not None and self._reader_task.done()
        )

    async def _wait_market_reply(self, target):
        """Wait for market reply `target` or the socket to end."""
        waiter = asyncio.Event()
        self._settle_waiter = waiter
        deadline = asyncio.get_running_loop().time() + self.connect_timeout
        try:
            while self._market_replies < target and not self._reader_ended():
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    return
                waiter.clear()
                await self._wait_for_input(waiter, remaining)
        finally:
            self._settle_waiter = None

    async def _settle_zero_delay(self):
        """Wait for the server to answer this step when step_delay is 0 (#2387).

        A market_list reply is a barrier: the server handles one
        connection's commands in order, so its reply arrives after every
        event the action produced. Replies are counted by request ordinal,
        so a stale reply from an earlier request cannot satisfy this wait.
        """
        target = self._market_requests + 1
        try:
            await self._send("market_list")
        except CONNECTION_ERRORS:
            return
        await self._wait_market_reply(target)

    async def _close_ws(self):
        """Drop the current socket, never hanging: cancel the reader, then
        close with a timeout; abandon the socket on any failure."""
        ws, self.ws = self.ws, None
        if self._reader_task:
            self._reader_task.cancel()
            self._reader_task = None
        if ws is None:
            return
        try:
            await asyncio.wait_for(ws.close(), self.close_timeout)
        except Exception:
            pass

    async def _walk_to(self, room):
        """Walk the exits from the current room to `room` after login.

        Best effort by design: returns False (having walked as far as the
        map allows) rather than raising, so an unreachable or blocked
        spawn_room degrades to the server's placement instead of losing the
        episode. A dead socket propagates, so the caller's reset retry
        reconnects and tries the walk again.

        Every hop re-reads the room and re-plans: a death mid-walk respawns
        at the start room, and following the old path from there walked the
        wrong way. The plan also avoids hostile transit rooms, since crossing
        one costs a tick of every resident's damage (#590).
        """
        walked = []
        here = self._state.get("room_id")
        if here:
            walked.append(here)
        blocked = hostile_room_ids()
        # Re-planning after a death can revisit rooms; bound the walk so a
        # respawn loop or an oscillating exit cannot spin forever.
        for _ in range(2 * max(1, len(srv.ROOMS))):
            if here == room:
                break
            path = reachable_path(srv.ROOMS, here, room, blocked=blocked)
            if not path:
                break
            await self._send(cmd="move", dir=path[0])
            moved_to = here
            for _ in range(WALK_SETTLE_TRIES):
                await asyncio.sleep(self.step_delay)
                moved_to = self._state.get("room_id")
                if moved_to != here:
                    break
            if moved_to == here:
                # The exit did not take (blocked, or refused): repeating the
                # same plan would send it forever.
                break
            here = moved_to
            if here:
                walked.append(here)
        self.walked_rooms = walked
        return here == room

    def _reset_episode_counters(self):
        """Clear per-episode reward state (#435).

        Split out of reset() so it is unit-testable without a socket:
        reset() connects, this just zeroes counters. Fresh-episode
        invariant: steps, steps_since_death, and every error/division
        counter are all 0, and the formation pulse is available again.
        """
        self._pending_reward = 0.0
        self._pending_xp = 0.0
        self._pending_levels = 0
        self._pending_deaths = 0
        self._pending_gold_lost = 0.0
        self._pending_gold_dropped = 0.0
        self._pending_xp_lost = 0.0
        # Commands queued by the last step of the old episode belong to it,
        # not to the fresh one (#1899).
        self._pending_market_list = False
        self._pending_arena = None
        # A cancel the old episode sent may never have reached the server;
        # the fresh episode must be able to cancel that order again (#1971).
        self._cancelled_order_ids.clear()
        self._last_cancel_id = None
        # No death yet this episode, so this equals steps (both start at
        # 0 and advance in lockstep until the first death resets it).
        # A bare 0 is ambiguous with "died this step", so disambiguate
        # via deaths_total: 0/0 means never died, 0/N means died this step.
        self._steps_since_death = 0
        # deaths_total is documented as "deaths so far this episode" and
        # 0/0 as episode start, so the death mirror starts over too (#1775).
        self._state["deaths"] = 0
        self._step_count = 0
        self.custom_reward_errors = 0
        if getattr(self, "_formula", None) is not None:
            self._formula.zero_divisions = 0
        self._last_formation_step = -(10**9)

    async def reset(self):
        await self._close_ws()
        self._login_error = None

        last_error = None
        for _ in range(max(1, self.connect_retries)):
            try:
                self.ws = await asyncio.wait_for(
                    websockets.connect(self.url), self.connect_timeout
                )
                break
            except Exception as e:
                last_error = e
                self.ws = None
        else:
            raise ConnectionError(
                f"{self.name}: connect failed after {self.connect_retries} tries: {last_error}"
            )

        self._socket_closed = False
        # A fresh connection starts with fresh barrier ordinals: a reply lost
        # with the old socket would otherwise leave every later zero-delay
        # step waiting for an ordinal that can never arrive (#2387 review).
        self._market_requests = 0
        self._market_replies = 0
        self._settle_waiter = None
        self._reader_task = asyncio.create_task(self._reader())
        await record_ws_rtt(self.telemetry, self.ws, agent_id=self.name)
        if not self._auth_token:
            self._auth_token = harness_auth_token(self.name)
        self._login_settled = asyncio.Event()
        await self._send(
            "login",
            name=self.name,
            protocol_version=PROTOCOL_VERSION,
            token=self._auth_token,
        )
        await self._send("stats")
        await self._send("market_list")
        # Wait for the initial snapshot instead of a fixed sleep: with
        # step_delay=0 the old sleep yielded once and the first step could
        # read state before the login frames landed (#2387). A rejected
        # login settles the wait too, so it still raises promptly.
        try:
            await asyncio.wait_for(self._login_settled.wait(), self.connect_timeout)
        except TimeoutError:
            pass
        if self._login_error:
            raise ConnectionError(f"{self.name}: {self._login_error}")
        if self.step_delay == 0:
            # The reset() market_list reply can trail stats, so wait for this
            # connection's own ordinal before building the first observation
            # and cached action mask (#2520).
            await self._wait_market_reply(self._market_requests)

        self._reset_episode_counters()
        self.walked_rooms = []
        if (
            self.spawn_room
            and self._state.get("room_id") != self.spawn_room
            and not await self._walk_to(self.spawn_room)
        ):
            # Not fatal, but never silent: a spread that quietly did nothing
            # is the #417 failure mode in miniature.
            print(
                f"[{self.name}] spawn_room {self.spawn_room} not reached "
                f"(from {self._state.get('room_id')}); staying put",
                flush=True,
            )
        return self._build_obs()

    async def step(self, action_idx):
        if isinstance(action_idx, bool) or not isinstance(action_idx, int):
            raise TypeError(
                f"{self.name}: action_idx must be int, got {type(action_idx).__name__}"
            )
        if not (0 <= action_idx < N_ACTIONS):
            raise ValueError(
                f"{self.name}: action index {action_idx} out of range (0..{N_ACTIONS-1})"
            )
        episode_done = False
        if self._pending_market_list:
            self._pending_market_list = False
            try:
                await self._send("market_list")
            except CONNECTION_ERRORS:
                episode_done = True
        pending_arena = self._pending_arena
        if pending_arena is not None:
            self._pending_arena = None
            try:
                await self._send("arena", **pending_arena)
            except CONNECTION_ERRORS:
                episode_done = True
        action = ACTIONS[action_idx]
        cmd = self._action_to_cmd(action)
        if cmd and cmd.get("cmd") == "market_cancel":
            self._last_cancel_id = cmd["id"]
        gold_before = self._state["gold"]
        room_before = self._state.get("room_id")
        inv_before = list(self._state["inv_names"] or [])
        credits_before = dict(self._state.get("gathered_units") or {})
        inv_value_before = inventory_value(inv_before, credits_before)
        flags_before = {
            k: bool(self._state.get(k))
            for _, akey, rkey in _QUEST_FLAG_SPECS
            for k in (akey, rkey)
        }
        party_before = self._state.get("party_size", 1)
        self._bid_fill_price = None
        self._buy_fill_price = None
        if cmd:
            try:
                await self._send(**cmd)
            except CONNECTION_ERRORS:
                if cmd.get("cmd") == "market_cancel":
                    # The cancel never reached the server, so the order is
                    # still ours to cancel (#1971).
                    self._cancelled_order_ids.discard(cmd["id"])
                # Either side can end the connection (server restart/kick,
                # clean handshake, dropped socket). End the episode instead
                # of crashing the whole farm process -- a trainer's
                # reset_with_retry picks it up from the done branch.
                episode_done = True
        if self.step_delay == 0 and self.ws is not None:
            await self._settle_zero_delay()
        else:
            await asyncio.sleep(self.step_delay)

        xp_gained = self._pending_xp
        levels_gained = self._pending_levels
        score_gain = self._pending_reward
        gold_delta = self._state["gold"] - gold_before
        inv_delta = (
            inventory_value(self._state["inv_names"], self._state.get("gathered_units"))
            - inv_value_before
        )
        signals = None
        room_changed = self._state.get("room_id") != room_before
        if self._has_custom_reward:
            # Read before the bump, so a step carrying a death reports 0.
            steps_since_death = self._steps_since_death
            signals = self._reward_signals(
                score_gain,
                xp_gained,
                levels_gained,
                gold_delta,
                inv_delta,
                deaths=self._pending_deaths,
                gold_lost=self._pending_gold_lost,
                gold_dropped=self._pending_gold_dropped,
                xp_lost=self._pending_xp_lost,
                steps_since_death=steps_since_death,
                party_before=party_before,
                room_changed=room_changed,
            )
        reward = self._compute_reward(
            self._pending_reward,
            xp_gained,
            levels_gained,
            gold_delta,
            inv_delta,
            party_before,
            signals,
            room_changed=room_changed,
        )
        self._pending_reward = 0.0
        self._pending_xp = 0.0
        self._pending_levels = 0
        self._pending_deaths = 0
        self._pending_gold_lost = 0.0
        self._pending_gold_dropped = 0.0
        self._pending_xp_lost = 0.0
        self._steps_since_death += 1
        self._step_count += 1
        self._maybe_advance_curriculum()
        truncated = (
            not episode_done
            and not self._socket_closed
            and self.max_steps is not None
            and self._step_count >= self.max_steps
        )
        flags_after = {
            k: bool(self._state.get(k))
            for _, akey, rkey in _QUEST_FLAG_SPECS
            for k in (akey, rkey)
        }
        qt = quest_transitions(flags_before, flags_after)
        guard_accepted = qt["guard_charm"]["accepted"]
        guard_turned = qt["guard_charm"]["turned_in"]
        guard_crafted = qt["guard_charm"]["became_ready"]
        delver_accepted = qt["delver"]["accepted"]
        delver_turned = qt["delver"]["turned_in"]
        delver_became_ready = qt["delver"]["became_ready"]
        remedy_accepted = qt["remedy"]["accepted"]
        remedy_turned = qt["remedy"]["turned_in"]
        remedy_became_ready = qt["remedy"]["became_ready"]
        tonic_accepted = qt["tonic"]["accepted"]
        tonic_turned = qt["tonic"]["turned_in"]
        tonic_became_ready = qt["tonic"]["became_ready"]
        quest_active_after = flags_after["quest_guard_active"]
        quest_crafted_after = flags_after["guard_charm_crafted"]
        delver_active_after = flags_after["quest_delver_active"]
        delver_ready_after = flags_after["quest_delver_ready"]
        remedy_active_after = flags_after["quest_remedy_active"]
        remedy_ready_after = flags_after["quest_remedy_ready"]
        tonic_active_after = flags_after["quest_tonic_active"]
        tonic_ready_after = flags_after["quest_tonic_ready"]
        next_obs = self._build_obs()
        # Reward vector (#162 Phase 1): raw per-step flows alongside (not
        # instead of) the mode reward. Social mirrors the allies term only
        # -- the one-shot formation bonus is excluded (a flow, not a flow
        # rate), and computing it here would double-apply its cooldown.
        # Novelty is always 0.0 from the env; trainers supply it.
        _allies = self._state.get("party_size", 1) - 1
        _social = (
            SOCIAL_PER_ALLY * _allies * diminish_factor(self._state.get("score", 0.0))
            if self._made_progress(
                score_gain,
                xp_gained,
                levels_gained,
                gold_delta,
                inv_delta,
                party_before,
                room_changed,
            )
            and self._state.get("other_players", 0) > 0
            and _allies > 0
            else 0.0
        )
        _quest_pts = sum(
            float(QUESTS[q]["reward_points"])
            for q, t in (
                ("guard_charm", guard_turned),
                ("delver", delver_turned),
                ("remedy", remedy_turned),
                ("tonic", tonic_turned),
            )
            if t
        )
        vector = reward_vector(
            score_gain,
            xp_gained + XP_LEVEL_BONUS * levels_gained,
            gold_delta,
            inv_delta,
            _social,
            _quest_pts,
            0.0,
        )
        info = {
            "action": action,
            "gold_delta": gold_delta,
            "reward_vector": vector,
            "goal": dict(self.goal or {}),
            "reward_mode": self.reward_mode,
            "curriculum_stage": self.curriculum_stage,
            "xp_gained": xp_gained,
            "levels_gained": levels_gained,
            "inv_delta": inv_delta,
            "tax_rate": self._state["tax_rate"],
            "tax_min": self._state["tax_min"],
            # Buy fill detected this step (or None): {"side": "buy", "cost": N}.
            "market_fill": self._detect_fill(action, gold_before, inv_before, cmd),
            # Our standing sell orders with exact after-tax net. Snapshot may
            # be stale until the next market_list; trainers should diff ids
            # across steps to spot completed sales.
            "own_orders": self._own_orders(),
            # Best list-over-merchant margin currently held (0 when nothing
            # sellable beats the merchant): trainers can attribute whether a
            # sell/post/hold step matched the opportunity.
            "flip_margin": max(
                [
                    (r["margin"] if r["margin"] is not None else 1)
                    for r in self._holdings()
                    if self._sellable(r)
                ],
                default=0,
            ),
            # Quest transitions this step, for reward shaping / logging.
            # accepted: False->True on quest_accept; turned_in: True->False
            # on quest_turn_in (reward lands via score/xp/gold events);
            # crafted_charm: charm flag flipped (or charm newly in inv).
            # Top-level keys are any-quest (backward compatible); by_quest
            # breaks them out per quest id for multi-quest shaping.
            "quest": {
                "accepted": (
                    guard_accepted
                    or delver_accepted
                    or remedy_accepted
                    or tonic_accepted
                ),
                "turned_in": (
                    guard_turned or delver_turned or remedy_turned or tonic_turned
                ),
                "crafted_charm": guard_crafted,
                "delver_became_ready": delver_became_ready,
                "active": (
                    quest_active_after
                    or delver_active_after
                    or remedy_active_after
                    or tonic_active_after
                ),
                "ready": (
                    quest_crafted_after
                    or delver_ready_after
                    or remedy_ready_after
                    or tonic_ready_after
                ),
                "stage": quest_stage(next_obs),
                "stage2": quest_stage(next_obs, "delver"),
                "stage3": quest_stage(next_obs, "remedy"),
                "stage4": quest_stage(next_obs, "tonic"),
                "by_quest": {
                    "guard_charm": {
                        "accepted": guard_accepted,
                        "turned_in": guard_turned,
                        "crafted_charm": guard_crafted,
                    },
                    "delver": {
                        "accepted": delver_accepted,
                        "turned_in": delver_turned,
                        "became_ready": delver_became_ready,
                    },
                    "remedy": {
                        "accepted": remedy_accepted,
                        "turned_in": remedy_turned,
                        "became_ready": remedy_became_ready,
                    },
                    "tonic": {
                        "accepted": tonic_accepted,
                        "turned_in": tonic_turned,
                        "became_ready": tonic_became_ready,
                    },
                },
            },
        }
        done = episode_done or self._socket_closed or truncated
        info["truncated"] = truncated
        info.update(self._version_info())
        info["action_mask"] = 1 if cmd is not None else 0
        if signals is not None:
            # Only present on a custom-reward run, so the default step info
            # stays exactly what it was. A formula author needs to see what
            # the formula actually read, and a trainer needs to see which
            # signals are live when a reward looks wrong.
            info["reward_signals"] = signals
            info["custom_reward_errors"] = self.custom_reward_errors
            info["zero_divisions"] = (
                self._formula.zero_divisions if self._formula else 0
            )
        return next_obs, reward, done, info

    def _version_info(self):
        """Protocol handshake status (pure, unit-testable)."""
        server = self._state.get("server_version")
        return {
            "protocol_version": PROTOCOL_VERSION,
            "server_version": server,
            "version_match": server in (None, PROTOCOL_VERSION),
        }

    def _compute_reward(
        self,
        score_gain,
        xp_gain,
        levels,
        gold_delta,
        inv_delta,
        party_before,
        signals=None,
        room_changed=False,
    ):
        """Step reward for the configured `reward_mode`, from accumulated
        event pendings and state diffs (pure function of its arguments plus
        the social/formation state -- no I/O, unit-testable).

        - "xp": raw XP plus XP_LEVEL_BONUS per level-up. Ignores gold,
          score, and social terms by design (pure combat/quest agent).
        - "econ": gold flow plus ECON_INV_LAMBDA times carried-value flow.
          Ignores XP and score by design (pure market/craft/loot agent).
        - "score" (default): server score gain plus group-play shaping.

        A custom formula or plugin reward hook (#68) replaces all of that
        outright; see _resolve_custom_reward.
        """
        if self._has_custom_reward:
            return self._resolve_custom_reward(
                signals,
                score_gain,
                xp_gain,
                levels,
                gold_delta,
                inv_delta,
                party_before,
                room_changed,
            )
        return self._mode_reward(
            score_gain,
            xp_gain,
            levels,
            gold_delta,
            inv_delta,
            party_before,
            room_changed,
        )

    def _made_progress(
        self,
        score_gain,
        xp_gain,
        levels,
        gold_delta,
        inv_delta,
        party_before,
        room_changed,
    ):
        """True when the step changed something worth shaping (#2410).

        A party standing still and spamming status or menu commands changes
        none of these, so the per-step social term used to pay for doing
        nothing.
        """
        if score_gain or xp_gain or levels or gold_delta or inv_delta or room_changed:
            return True
        return (
            party_before is not None
            and self._state.get("party_size", 1) != party_before
        )

    def _mode_reward(
        self,
        score_gain,
        xp_gain,
        levels,
        gold_delta,
        inv_delta,
        party_before,
        room_changed=False,
    ):
        """The reward_mode computation on its own, so the custom-reward
        fallback below can reach it without re-entering the dispatch."""
        if self.reward_mode == "xp":
            return xp_gain + XP_LEVEL_BONUS * levels
        if self.reward_mode == "econ":
            return gold_delta + ECON_INV_LAMBDA * inv_delta
        reward = score_gain
        # Social reward: only when the agent is grouped with other connected
        # players (party members are physically close by design, and
        # other_players > 0 means other bots/agents are in the world) and the
        # step actually changed something (#2410): standing in a party and
        # spamming status commands used to pay per step.
        # Scaled by the server's difficulty curve so it tracks the score
        # signal instead of dwarfing it late in a run, and by group size so
        # bigger parties pay more than duos.
        party_now = self._state.get("party_size", 1)
        if (
            self._made_progress(
                score_gain,
                xp_gain,
                levels,
                gold_delta,
                inv_delta,
                party_before,
                room_changed,
            )
            and self._state.get("other_players", 0) > 0
            and party_now > 1
        ):
            reward += (
                SOCIAL_PER_ALLY
                * (party_now - 1)
                * diminish_factor(self._state.get("score", 0.0))
            )
        # Formation bonus: joining/forming a party pays once per cooldown so
        # the act of grouping is discoverable through the reward trace.
        if party_now > 1 and party_before <= 1:
            if self._step_count - self._last_formation_step >= FORMATION_COOLDOWN_STEPS:
                reward += FORMATION_BONUS * diminish_factor(
                    self._state.get("score", 0.0)
                )
                self._last_formation_step = self._step_count
        return reward

    def _reward_signals(
        self,
        score_gain,
        xp_gain,
        levels,
        gold_delta,
        inv_delta,
        deaths,
        gold_lost,
        gold_dropped,
        xp_lost,
        steps_since_death,
        party_before=None,
        room_changed=False,
    ):
        """The per-step signal dict a custom reward sees (#68).

        `social` and `formation` are the exact terms the "score" mode would
        have paid, computed here so a formula can opt back into them rather
        than silently losing group-play shaping. Computing does not consume
        the formation cooldown; see _consume_formation_pulse. `formation`
        is a join pulse, so it needs the pre-step party size and pays
        nothing without it.
        """
        state = self._state
        social = 0.0
        if (
            self._made_progress(
                score_gain,
                xp_gain,
                levels,
                gold_delta,
                inv_delta,
                party_before,
                room_changed,
            )
            and state.get("other_players", 0) > 0
            and state.get("party_size", 1) > 1
        ):
            social = (
                SOCIAL_PER_ALLY
                * (state.get("party_size", 1) - 1)
                * diminish_factor(state.get("score", 0.0))
            )
        formation = 0.0
        if (
            party_before is not None
            and party_before <= 1
            and state.get("party_size", 1) > 1
            and self._step_count - self._last_formation_step >= FORMATION_COOLDOWN_STEPS
        ):
            formation = FORMATION_BONUS * diminish_factor(state.get("score", 0.0))
        max_hp = state.get("max_hp") or 0.0
        return {
            "score_delta": float(score_gain),
            "xp_delta": float(xp_gain),
            "level_delta": float(levels),
            "gold_delta": float(gold_delta),
            "inv_delta": float(inv_delta),
            "profit": float(gold_delta) + float(inv_delta),
            "deaths": float(deaths),
            "deaths_total": float(state.get("deaths", 0)),
            "gold_lost": float(gold_lost),
            "gold_dropped": float(gold_dropped),
            "xp_lost": float(xp_lost),
            "level": float(state.get("level", 1)),
            "hp_frac": float(state.get("hp", 0)) / max_hp if max_hp else 0.0,
            "party_size": float(state.get("party_size", 1)),
            "social": social,
            "formation": formation,
            "novelty": 0.0,
            "steps": float(self._step_count),
            "steps_since_death": float(steps_since_death),
        }

    def _resolve_custom_reward(
        self,
        signals,
        score_gain,
        xp_gain,
        levels,
        gold_delta,
        inv_delta,
        party_before,
        room_changed=False,
    ):
        """Resolve a custom reward (#68): plugin hook, then formula, then the
        mode reward.

        The fallback is the point. This runs inside step(), so a raising
        research hook or a non-finite formula would end an overnight run
        that has already invested hours; the step instead keeps the reward
        the mode would have given, and the failure is counted rather than
        swallowed. At most one error per step no matter how many stages
        fail (#435): a hook that raises and a formula that raises on the
        same step is one broken step, not two.
        """
        failures = []
        value, hook_error = self._call_reward_hook(signals)
        if hook_error is not None:
            failures.append(hook_error)
        from_formula = False
        if value is None and self._formula is not None:
            value, formula_error = self._evaluate_formula(signals)
            if formula_error is not None:
                failures.append(formula_error)
            from_formula = value is not None
        if value is not None:
            if math.isfinite(value):
                if failures:
                    self._note_custom_reward_error("; ".join(failures))
                if from_formula:
                    self._consume_formation_pulse(signals)
                return value
            failures.append(f"custom reward produced a non-finite value ({value!r})")
        if failures:
            self._note_custom_reward_error("; ".join(failures))
        return self._mode_reward(
            score_gain,
            xp_gain,
            levels,
            gold_delta,
            inv_delta,
            party_before,
            room_changed,
        )

    def _consume_formation_pulse(self, signals):
        """Move the formation cursor once a formula has been paid for it.

        `formation` is a pulse, not a level: score mode advances
        _last_formation_step when it pays (#68 review), so a formula naming
        `formation` has to advance it too or the term pays on every grouped
        step and the cooldown means nothing. Only a formula moves it -- the
        hook path is opaque, and there the hook's own return value, not the
        signal, is the reward.
        """
        if (
            self._formula is not None
            and "formation" in self._formula.signals_used
            and signals.get("formation")
        ):
            self._last_formation_step = self._step_count

    # The supervisor attaches a plugin's reward hook by plain assignment
    # (supervisor.py env.reward_fn = reward_hook), so this public name has to
    # be the one that reaches _reward_fn AND the _has_custom_reward gate.
    # Post-construction assignment is the point: the env is built first, the
    # slot's hook is only known once the plugin is built.
    @property
    def reward_fn(self):
        return self._reward_fn

    @reward_fn.setter
    def reward_fn(self, fn):
        self._reward_fn = fn
        self._has_custom_reward = self._formula is not None or fn is not None

    def _call_reward_hook(self, signals):
        """None means "no opinion", which is what the default plugin hook
        returns -- an exception here is a real failure, a None is not.

        Returns (value, error): the caller notes the error, so one step
        with several failing stages still counts once (#435).
        """
        if self._reward_fn is None:
            return None, None
        try:
            raw = self._reward_fn(signals)
            return (None if raw is None else float(raw)), None
        except Exception as e:  # noqa: BLE001 - a research hook must not end the run
            return None, f"reward hook raised {type(e).__name__}: {e}"

    def _evaluate_formula(self, signals):
        """Returns (value, error), same contract as _call_reward_hook."""
        if self._formula is None:
            return None, None
        try:
            return float(self._formula.evaluate(signals)), None
        except RewardFormulaError as e:
            return None, str(e)
        except Exception as e:  # noqa: BLE001 - a formula must not end the run
            # floor(1e308*1e308) raises OverflowError and ceil(nan) raises
            # ValueError inside FUNCTIONS, below any RewardFormulaError. This
            # is the same contract _call_reward_hook honors: an overnight run
            # keeps training on the mode reward instead of dying on step one.
            return None, f"reward formula raised {type(e).__name__}: {e}"

    def _note_custom_reward_error(self, message):
        self.custom_reward_errors += 1
        # Once is enough to be diagnosed; a per-step wall of the same line
        # would bury the training log it is corrupting.
        if self.custom_reward_errors == 1:
            print(
                f"Warning: {self.name}: custom reward fell back to "
                f"reward_mode={self.reward_mode!r}: {message}",
                flush=True,
            )

    def _is_me(self, name):
        """True when a server-side name is this player's, whatever its case.

        The server strips the login name and folds case when it matches
        identities (``_own_open_orders``), so every mirror comparison here
        must fold too or party, guild and own-order state desync (#2050).
        """
        return str(name or "").strip().lower() == self._name_lower

    def _allies_here(self, s):
        """Allies in this room besides us: party roster here plus a summoned
        companion, matching the server's should_flee count (#2537). Counting
        the whole party or every other player overstates friendly strength
        (#1906)."""
        in_room = {str(n).lower() for n in (s.get("player_names") or []) if n}
        party_size = max(1, int(s.get("party_size", 1) or 1))
        info = s.get("party_info") or {}
        members = info.get("members") if isinstance(info, dict) else None
        if isinstance(members, list):
            roster = {
                str(m.get("name") or "").lower()
                for m in members
                if isinstance(m, dict) and m.get("name")
            }
            allies = len((roster - {self._name_lower}) & in_room)
        else:
            allies = min(party_size - 1, max(0, len(in_room) - 1))
        companion = s.get("companion") or {}
        if isinstance(companion, dict) and companion.get("summoned"):
            allies += 1
        return allies

    def _book_index(self):
        """The current market book, folded once per snapshot (#2353)."""
        ms = self._state.get("market_state") or {}
        orders, bids = ms.get("orders"), ms.get("bids")
        stamp = (
            self._market_snapshot_seq,
            id(orders),
            id(bids),
            len(orders or ()),
            len(bids or ()),
        )
        if self._book is None or self._book.stamp != stamp:
            self._book = _BookIndex(
                orders, bids, self._is_me, self.name, self._market_snapshot_seq
            )
        return self._book

    def _own_orders(self):
        """Our standing sell orders with exact after-tax net, from the latest
        `market` snapshot. The item id lets trainers tell a fill (item gone)
        from a cancel or expiry (item back in the inventory)."""
        out = []
        for o in self._book_index().own_asks:
            price = o.get("price", 0)
            out.append(
                {
                    "id": o.get("id"),
                    "item": o.get("item"),
                    "price": price,
                    "net": market_net(price),
                }
            )
        return out

    def _holdings(self):
        """One row per inventory item: display name, id, merchant value, and
        market flip margin (None = unlisted, i.e. price discovery).

        Cached per observation in _build_obs; mappings read the table instead
        of re-scanning inventory x open orders on every mask evaluation."""
        return getattr(self, "_flip_table", [])

    def _sellable(self, row):
        """Keep rules shared by quicksell and speculate: never worn gear,
        never the quest charm, never a last healing herb, never bow arrows
        while running low."""
        s = self._state
        if row["name"] in {s.get("equipped"), s.get("armor"), s.get("offhand")} - {
            None
        }:
            return False
        if row["iid"] == QUEST_RESULT_ID:
            return False
        if _HEALING_HERB_ID and row["iid"] == _HEALING_HERB_ID:
            if sum(1 for r in self._holdings() if r["iid"] == _HEALING_HERB_ID) <= 1:
                return False
        if _is_ammo_name(row["name"]):
            equipped_iid = srv.find_item_by_name(
                list(srv.ITEM_DEFS), s.get("equipped") or ""
            )
            if equipped_iid and srv.ITEM_DEFS.get(equipped_iid, {}).get("ammo"):
                arrows = sum(1 for r in self._holdings() if _is_ammo_name(r["name"]))
                if arrows <= 5:
                    return False
        return True

    def _refresh_holdings(self):
        s = self._state
        book = self._book_index()
        credits = _credit_counts(s.get("gathered_units"))
        rows = []
        for name in s.get("inv_names") or []:
            iid = self._item_id(name)
            if not iid:
                continue
            gathered = credits.get(iid, 0) > 0
            if gathered:
                credits[iid] -= 1
            display = srv.ITEM_DEFS.get(iid, {}).get("name", iid)
            rows.append(
                {
                    "name": name,
                    "iid": iid,
                    "value": merchant_value(iid, gathered),
                    "margin": economy_rules.flip_margin(
                        book.ask(display),
                        merchant_value(iid, gathered),
                        TAX_RATE,
                        TAX_MINIMUM,
                    ),
                }
            )
        self._flip_table = rows

    def _note_bid_reply(self, text):
        """Track the server's answer to our standing bid (#2049).

        A swept bid reports the ask it paid; a resting bid reports its
        price. Gold alone cannot tell a sweep refund from an unrelated
        inflow landing in the same step, so the reply is the evidence.
        """
        if " fills immediately at " in text:
            try:
                self._bid_fill_price = float(
                    text.split(" fills immediately at ", 1)[1].split(" gold")[0]
                )
                return
            except ValueError:
                pass
        self._bid_fill_price = None

    def _detect_fill(self, action, gold_before, inv_before, cmd=None):
        """Heuristic fill detection for our own market_buy / market_buy_order:
        gold left the purse => we bought at gold_before - gold_after (bid
        fills include the sunk broker fee). A gain can be a new name or one
        more copy of an existing one, and the inventory list is capped at
        INV_NAMES_CAP display names, so at the cap a bought item can be
        invisible: a visible gain is evidence, its absence is not (#1608).
        A standing bid's fill reply wins over gold: an unrelated inflow can
        hide the spend entirely (#2049)."""
        if action != "market_buy" and action != "market_buy_order":
            return None
        after = self._state["inv_names"] or []
        spent = max(0.0, gold_before - self._state["gold"])
        gained = len(after) > len(inv_before) or set(after) - set(inv_before)
        # At the display cap a bought item can be invisible (#1608), but a
        # bid only escrows gold: no item is acquired, so leaving the purse
        # is not a fill and must not book a negative market P&L (#1904).
        if action == "market_buy_order":
            # The server's reply is the only sound evidence: a sweep refunds
            # price - ask, but an unrelated sale in the same step looks the
            # same in gold, and can even hide the spend (#1904, #1970, #2049).
            if self._bid_fill_price is not None:
                price = (cmd or {}).get("price")
                fee = broker_fee(float(price)) if price is not None else 0.0
                return {"side": "buy", "cost": self._bid_fill_price + fee}
            # Without the reply a visible item gain is still evidence; at
            # the display cap its absence is not (#1608).
            return {"side": "buy", "cost": spent} if gained and spent > 0 else None
        if self._buy_fill_price is not None:
            # The server's reply states the exact price; the gold delta cannot
            # recover it when an unrelated inflow lands in the same step
            # (#2171).
            return {"side": "buy", "cost": self._buy_fill_price}
        if spent <= 0:
            return None
        if gained or len(inv_before) >= INV_NAMES_CAP:
            return {"side": "buy", "cost": spent}
        return None

    async def close(self):
        await self._close_ws()

    def _first_inv_typed(self, item_type, exclude_equipped=True):
        """First inventory display name of a given item type (or None).

        Memoized per observation (cleared in _build_obs): mask computation
        calls this dozens of times per step for the same unchanged state."""
        if exclude_equipped and item_type in self._inv_type_cache:
            return self._inv_type_cache[item_type]
        for name in self._state["inv_names"] or []:
            iid = self._item_id(name)
            if not iid:
                continue
            if srv.ITEM_DEFS[iid].get("type") != item_type:
                continue
            # state["equipped"] is a display name (server stats_view), so
            # compare names, not ids (#229: id == name was never true).
            if exclude_equipped and name == self._state["equipped"]:
                continue
            if exclude_equipped:
                self._inv_type_cache[item_type] = name
            return name
        if exclude_equipped:
            self._inv_type_cache[item_type] = None
        return None

    def _first_ground_item(self):
        return (self._state["item_names"] or [None])[0]

    def _item_id(self, name):
        """Resolve a display name to an item id, memoized for this env.

        Same result as srv.find_item_by_name(srv.ITEM_DEFS, name); the memo
        only skips repeating the linear scan.
        """
        key = name or ""
        try:
            return self._item_ids[key]
        except KeyError:
            iid = ITEM_NAME_TO_ID.get(key)
            if iid is None:
                iid = srv.find_item_by_name(srv.ITEM_DEFS, key)
            self._item_ids[key] = iid
            return iid

    def _refresh_mask_cache(self):
        """Rebuild the action mask from the current state: the one owner of
        `_mask_cache` and the per-mask item-type cache."""
        self._inv_type_cache = {}
        self._mask_cache = [
            1 if self._plan_action(a)[0] is not None else 0 for a in ACTIONS
        ]

    def _mask(self):
        if getattr(self, "_mask_cache", None) is None:
            self._build_obs()
        return self._mask_cache

    def valid_action_mask(self):
        """1/0 per action in ACTIONS order: 1 when the action maps to a real
        command in the current state (never a guaranteed-error pick).

        Served from the per-observation cache refreshed by _build_obs
        (computed on demand before the first observation lands)."""
        return list(self._mask())

    def _curriculum_gated(self, action):
        """True when the action is locked below the current curriculum stage."""
        stage = self.curriculum_stage
        if stage >= 3:
            return False
        if stage < 1 and action in STAGE1_UNLOCK:
            return True
        if stage < 2 and action in STAGE2_UNLOCK:
            return True
        return stage < 3 and action in STAGE3_UNLOCK

    def _maybe_advance_curriculum(self):
        """Promote through score thresholds when curriculum_auto is on."""
        if not self.curriculum_auto:
            return
        th = CURRICULUM_THRESHOLDS
        if len(th) < 4:
            return  # misconfigured thresholds: stay put instead of crashing
        score = self._state.get("score", 0.0)
        while self.curriculum_stage < 3 and score >= th[self.curriculum_stage + 1]:
            self.curriculum_stage += 1

    def _guild_name(self):
        """Guild name for this bot, unique per founding attempt.

        The server rejects duplicates and tombstones a disbanded name for
        thirty days, so a fixed name would let the role found once and then
        fail forever after its own idle disband. The cycle counter moves the
        name forward on every disband, leave and "disbanded recently" refusal.
        """
        cycle = int(self._state.get("guild_cycle", 0) or 0)
        suffix = f" {cycle}" if cycle else ""
        base = "".join(ch for ch in f"{self.name} Co" if ch.isprintable())
        return (base[: 24 - len(suffix)] + suffix).strip()

    def _clear_guild(self):
        """Forget guild state the server no longer agrees with."""
        self._state["guild_name"] = ""
        self._state["guild_rank"] = ""
        self._state["guild_members"] = 0
        self._state["guild_vault_gold"] = 0
        self._state["guild_cycle"] = int(self._state.get("guild_cycle", 0) or 0) + 1

    def _plan_action(self, action):
        """(cmd, refresh_market) for one action: what it would do, with no
        state change. The mask predicate and the command path share it."""
        cmd = self._action_cmd(action)
        return cmd, cmd is not None and action in REFRESH_MARKET_ACTIONS

    def _action_to_cmd(self, action):
        """The command for one action, applying the market refresh it asks."""
        cmd, refresh_market = self._plan_action(action)
        if refresh_market:
            self._pending_market_list = True
        # Only the command path consumes an id: planning (the mask) must
        # stay pure, so a second cancel after this one skips it (#1903).
        if action == "market_cancel" and cmd is not None:
            self._cancelled_order_ids.add(cmd["id"])
        return cmd

    def _action_cmd(self, action):
        """The command one action maps to in the current state, or None.

        Pure command builder: reads state and memo caches only. The flags an
        action implies are added by _plan_action from REFRESH_MARKET_ACTIONS.
        """
        s = self._state
        if self._curriculum_gated(action):
            return None
        if action.startswith("move_"):
            # Only exits that actually exist here; walking into walls would
            # just bounce off a server error.
            if action[len("move_") :] in (s.get("exits") or []):
                return {"cmd": "move", "dir": action[len("move_") :]}
            return None
        if action == "rest":
            # Rest areas only, and only if we can pay the fee.
            if (
                srv.ROOMS.get(s.get("room_id"), {}).get("rest_area")
                and s.get("gold", 0) >= REST_COST
            ):
                return {"cmd": "rest"}
            return None
        if action == "heal":
            # Sister Maren's tile only, and only if we can pay her fee.
            if (
                HEALER_NAME in (s.get("npc_names") or [])
                and s.get("gold", 0) >= HEAL_COST
            ):
                return {"cmd": "heal"}
            return None
        if action == "attack":
            # Pick the weakest hostile we can actually beat, not the first
            # one in the room. Without this a level-1 agent walks into a
            # Rock Troll (90 hp / 12 atk) and dies in three rounds, which
            # dominated early death counts and made combat unlearnable.
            # Unknown names (dungeon guards) have no static stats, so they
            # stay attackable: dungeons are the intended hard content.
            defs_by_name = {
                npc.get("name"): npc for npc in (srv.WORLD.get("npcs") or {}).values()
            }
            player_atk = 3 + srv.LEVEL_ATK_PER_LEVEL * (max(1, s.get("level", 1)) - 1)
            equipped = s.get("equipped")
            if equipped:
                equipped_iid = self._item_id(equipped)
                if equipped_iid:
                    player_atk += srv.ITEM_DEFS[equipped_iid].get("damage", 0)
            player_atk += int(s.get("buff_attack_amount", 0) or 0)
            player_atk += min(
                int(s.get("other_players", 0) or 0),
                getattr(srv, "ALLY_ATTACK_BONUS_CAP", 0),
            ) * getattr(srv, "ALLY_ATTACK_BONUS_PER_PLAYER", 0)
            player_hp = max(1, min(s.get("hp", 1) or 1, s.get("max_hp", 1) or 1))
            player_avg = max(1.0, (1 + max(1, player_atk)) / 2.0)
            # Every hostile instance in the room swings each tick, and
            # MOB_EXTRA_SPAWNS stacks up to four copies of one template in a
            # wild room. Surviving against the single best target made a
            # four-wyrm room look winnable, so a respawned agent walked back
            # in and died again (gate seed 701: 321 deaths in 20 minutes).
            hostiles = []
            for name in s["npc_names"] or []:
                if name in NON_HOSTILE_NAMES:
                    continue
                spec = defs_by_name.get(name)
                if spec is None:
                    # Dungeon guards are dynamic; assume a mid-tier hostile
                    # instead of treating them as free kills.
                    spec = {"max_hp": 60, "attack": 8}
                hostiles.append(
                    (
                        name,
                        max(1, int(spec.get("max_hp", 1) or 1)),
                        max(1, int(spec.get("attack", 1) or 1)),
                    )
                )
            # In a pit the opponent is a player, not an NPC. The room view
            # carries the arena teams and live hp, so the other side is a
            # target too, or the arena role can never fight (#1730).
            arena = s.get("arena") or {}
            teams = arena.get("teams") or {}
            if arena.get("state") == "fighting" and teams:
                mine = next(
                    (
                        side
                        for side, names in teams.items()
                        if any(self._is_me(n) for n in names or [])
                    ),
                    None,
                )
                hp_by_name = arena.get("hp") or {}
                for side, names in teams.items():
                    if side == mine:
                        continue
                    for pname in names or []:
                        hp = hp_by_name.get(pname)
                        if self._is_me(pname) or not hp or hp <= 0:
                            continue
                        hostiles.append((pname, max(1, int(hp)), player_atk))
            if not hostiles:
                return None
            incoming_avg = sum(
                max(1.0, (1 + npc_atk) / 2.0) for _, _, npc_atk in hostiles
            )
            turns_to_die = math.ceil(player_hp / incoming_avg)
            best = None
            for name, npc_hp, _ in hostiles:
                turns_to_kill = math.ceil(npc_hp / player_avg)
                # One-turn safety margin: variance kills otherwise even fights.
                if turns_to_kill + 1 <= turns_to_die and (
                    best is None or turns_to_kill < best[0]
                ):
                    best = (turns_to_kill, name)
            if best is not None:
                return {"cmd": "attack", "target": best[1]}
            return None
        if action == "take":
            # Loose gold piles first (fungible, no merchant trip needed, and
            # gold ignores the pack cap), then the first ground item.
            if s.get("room_gold", 0) > 0:
                return {"cmd": "take", "item": "gold"}
            if pack_full(s):
                return None
            item = self._first_ground_item()
            if item:
                return {"cmd": "take", "item": item}
            return None
        if action == "drop":
            # Shed the cheapest sellable unit -- but only with a full pack,
            # mirroring the server rule (below the cap this always errors).
            if not pack_full(s):
                return None
            cands = sorted(
                (
                    (r["value"], r["name"])
                    for r in self._holdings()
                    if self._sellable(r)
                ),
                key=lambda t: t[0],
            )
            if not cands:
                return None
            return {"cmd": "drop", "item": cands[0][1]}
        if action == "look":
            return {"cmd": "look"}
        if action == "buy":
            # Need-aware, cheapest-first: a weapon when barehanded, a healing
            # herb when hurt or herb-less, arrows when the wielded bow runs
            # low. Merchant presence and gold still validated server-side.
            if MERCHANT_NAMES and not any(
                m in (s.get("npc_names") or []) for m in MERCHANT_NAMES
            ):
                return None
            if pack_full(s):
                return None
            gold = s.get("gold", 0)

            def _cheapest(pred):
                cands = [
                    (iid, MERCHANT_PRICES[iid]) for iid in MERCHANT_PRICES if pred(iid)
                ]
                return min(cands, key=lambda t: t[1], default=(None, None))

            if not s.get("equipped"):
                iid, price = _cheapest(
                    lambda i: srv.ITEM_DEFS.get(i, {}).get("type") == "weapon"
                )
                if iid and gold >= price:
                    return {"cmd": "buy", "item": srv.ITEM_DEFS[iid]["name"]}
            herbs = sum(
                1 for n in (s.get("inv_names") or []) if "healing herb" in n.lower()
            )
            iid, price = _cheapest(
                lambda i: srv.ITEM_DEFS.get(i, {}).get("type") == "consumable"
            )
            if (
                iid
                and gold >= price
                and (s.get("hp", 1) < s.get("max_hp", 1) or herbs == 0)
            ):
                return {"cmd": "buy", "item": srv.ITEM_DEFS[iid]["name"]}
            equipped_iid = srv.find_item_by_name(
                list(srv.ITEM_DEFS), s.get("equipped") or ""
            )
            if equipped_iid and srv.ITEM_DEFS.get(equipped_iid, {}).get("ammo"):
                arrows = sum(1 for n in (s.get("inv_names") or []) if _is_ammo_name(n))
                iid, price = _cheapest(lambda i: i in AMMO_IDS)
                if iid and arrows < 5 and gold >= price:
                    return {"cmd": "buy", "item": srv.ITEM_DEFS[iid]["name"]}
            return None
        if action == "buy_arrows":
            # Stock ammunition for bows (Oak Longbow consumes 1 arrow per
            # shot; attacking empty-handed errors). Merchant-gated like buy
            # (#194): without a merchant in view this always errors.
            # Pack-full buys bounce server-side; gold validated there.
            if MERCHANT_NAMES and not any(
                m in (s.get("npc_names") or []) for m in MERCHANT_NAMES
            ):
                return None
            if pack_full(s):
                return None
            arrow_iid = self._item_id("arrow")
            arrow_name = srv.ITEM_DEFS.get(arrow_iid, {}).get("name", "arrow")
            return {"cmd": "buy", "item": arrow_name}
        if action == "sell":
            # Quicksell the lowest-margin holding: when nothing carries a
            # market premium, merchant gold now beats waiting on a listing.
            # Keep rules: worn gear, the quest charm, a last healing herb,
            # and bow arrows while low never quicksell. Merchant-gated like
            # buy (#194): selling needs the merchant in the room.
            if MERCHANT_NAMES and not any(
                m in (s.get("npc_names") or []) for m in MERCHANT_NAMES
            ):
                return None
            cands = [r for r in self._holdings() if self._sellable(r)]
            if not cands:
                return None
            cands.sort(
                key=lambda r: (
                    r["margin"] if r["margin"] is not None else -1,
                    -r["value"],
                )
            )
            return {"cmd": "sell", "item": cands[0]["name"]}
        if action == "equip":
            # One action fills all three gear slots over successive steps:
            # weapon first, then armor, then offhand. The server routes each
            # piece by type, so a single generic command covers the full kit.
            if not s.get("equipped"):
                name = self._first_inv_typed("weapon")
                if name:
                    return {"cmd": "equip", "item": name}
            if not s.get("armor"):
                name = self._first_inv_typed("armor")
                if name:
                    return {"cmd": "equip", "item": name}
            if not s.get("offhand"):
                name = self._first_inv_typed("offhand")
                if name:
                    return {"cmd": "equip", "item": name}
            return None
        if action == "use":
            name = self._first_inv_typed("consumable")
            if name:
                return {"cmd": "use", "item": name}
            return None
        if action == "craft":
            # Pick the simplest craftable recipe we have mats for instead of
            # always emitting reinforced_leather (a guaranteed error most
            # steps). Missing mats -> None, so the model only sees this
            # action when it can actually do something.
            have = {}
            for name in s.get("inv_names") or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            for rid in _GENERIC_CRAFT_RECIPES:
                recipe = srv.RECIPES.get(rid)
                if not recipe:
                    continue
                need = recipe.get("inputs", {})
                if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                    return {"cmd": "craft", "recipe": rid}
            return None
        if action == "craft_charm":
            # Builds the Ancient Guardian Charm for the Town Guard quest
            # (1x Treant Bark + 1x Troll Hide + 1x Ectoplasm). Gate on mats
            # so the model doesn't waste steps on guaranteed-error crafts;
            # a missing-mat step becomes a no-op like other gated actions.
            have = {}
            for name in s["inv_names"] or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            need = getattr(
                srv,
                "QUEST_CHARM_INPUTS",
                {"treant_bark": 1, "troll_hide": 1, "ectoplasm": 1},
            )
            if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                return {"cmd": "craft", "recipe": "ancient_guardian_charm"}
            return None
        if action == "craft_iron":
            # Builds Iron Plate Armor (now an armor-slot piece: defense 3).
            # Same mat gating as craft_charm; reads the live recipe so
            # world.json stays the single source of truth.
            have = {}
            for name in s["inv_names"] or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            need = srv.RECIPES.get("iron_plate", {}).get(
                "inputs", {"iron_ore": 2, "wolf_pelt": 1}
            )
            if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                return {"cmd": "craft", "recipe": "iron_plate"}
            return None
        if action == "craft_arrows":
            # One Iron Ore produces five Arrows (recipe output_qty) through
            # the server's generic recipe system. Gate on ore so the agent
            # avoids guaranteed errors.
            if any(
                self._item_id(name) == "iron_ore" for name in (s["inv_names"] or [])
            ):
                return {"cmd": "craft", "recipe": "arrows"}
            return None
        if action == "craft_sharpening_oil":
            # 1x Iron Ore + 1x Wolf Pelt -> 1 Sharpening Oil (tier 2, attack +2)
            have = {}
            for name in s["inv_names"] or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            need = srv.RECIPES.get("sharpening_oil", {}).get(
                "inputs", {"iron_ore": 1, "wolf_pelt": 1}
            )
            if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                return {"cmd": "craft", "recipe": "sharpening_oil"}
            return None
        if action == "craft_fortitude_tonic":
            # 1x Iron Ore + 1x Mountain Berry + 1x Mountain Herb -> 1 Fortitude Tonic (tier 2, damage reduction +1)
            have = {}
            for name in s["inv_names"] or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            need = srv.RECIPES.get("fortitude_tonic", {}).get(
                "inputs", {"iron_ore": 1, "mountain_berry": 1, "mountain_herb": 1}
            )
            if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                return {"cmd": "craft", "recipe": "fortitude_tonic"}
            return None
        if action == "craft_greater_sharpening_oil":
            # 2x Iron Ore + 1x Serpent Scale -> 1 Greater Sharpening Oil (tier 3, attack +4)
            have = {}
            for name in s["inv_names"] or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            need = srv.RECIPES.get("greater_sharpening_oil", {}).get(
                "inputs", {"iron_ore": 2, "serpent_scale": 1}
            )
            if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                return {"cmd": "craft", "recipe": "greater_sharpening_oil"}
            return None
        if action == "craft_ironhide_draught":
            # 1x Troll Hide + 1x Iron Ore + 1x Ectoplasm -> 1 Ironhide Draught (tier 3, damage reduction +2)
            have = {}
            for name in s["inv_names"] or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            need = srv.RECIPES.get("ironhide_draught", {}).get(
                "inputs", {"troll_hide": 1, "iron_ore": 1, "ectoplasm": 1}
            )
            if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                return {"cmd": "craft", "recipe": "ironhide_draught"}
            return None
        if action == "craft_wardens_blade":
            # 1x Warden's Trophy + 2x Iron Ore + 1x Serpent Scale -> Warden's
            # Blade (tier 4, fixed damage 13, never scaling).
            have = {}
            for name in s["inv_names"] or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            need = srv.RECIPES.get("wardens_blade", {}).get(
                "inputs", {"warden_trophy": 1, "iron_ore": 2, "serpent_scale": 1}
            )
            if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                return {"cmd": "craft", "recipe": "wardens_blade"}
            return None
        if action == "craft_iron_arrow":
            # 1x Iron Ore -> 1 Iron Arrow (+1 bow damage). Same gating pattern.
            have = {}
            for name in s["inv_names"] or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            need = srv.RECIPES.get("iron_arrows", {}).get("inputs", {"iron_ore": 1})
            if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                return {"cmd": "craft", "recipe": "iron_arrows"}
            return None
        if action == "craft_steel_arrow":
            # 2x Iron Ore + 1x Serpent Scale + 1x Heron Feather -> Steel Arrow (+2).
            have = {}
            for name in s["inv_names"] or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            need = srv.RECIPES.get("steel_arrows", {}).get(
                "inputs", {"iron_ore": 2, "serpent_scale": 1, "heron_feather": 1}
            )
            if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                return {"cmd": "craft", "recipe": "steel_arrows"}
            return None
        if action == "craft_serpentbrand":
            # 2x Serpent Scale + 2x Iron Ore + 1x Resin -> Serpentbrand (10 dmg).
            have = {}
            for name in s["inv_names"] or []:
                iid = self._item_id(name)
                if iid:
                    have[iid] = have.get(iid, 0) + 1
            need = srv.RECIPES.get("serpentbrand", {}).get(
                "inputs", {"serpent_scale": 2, "iron_ore": 2, "resin": 1}
            )
            if all(have.get(iid, 0) >= qty for iid, qty in need.items()):
                return {"cmd": "craft", "recipe": "serpentbrand"}
            return None
        if action == "gather":
            # Only when the latest room snapshot shows nodes; the server
            # picks the first available one (a depleted pick just errors).
            # A full pack bounces server-side without consuming the node,
            # so skip it here too.
            if pack_full(s):
                return None
            if s.get("gatherables"):
                return {"cmd": "gather"}
            return None
        if action == "commission_post":
            # Real bounty, parameterized from state (#194): target the first
            # hostile in view (server matches substrings case-insensitively),
            # falling back to the server's own "rat" default when blind; 1
            # kill, escrow up to 10g of carried gold. MASKED when broke
            # (escrow<=0 -> server would reject a zero-reward post, #337)
            # and when away from the guild hall (post is presence-gated).
            # Never masked otherwise: affordability is priced in.
            if s.get("room_id") != getattr(srv, "GUILD_ROOM", "guild_hall"):
                return None
            hostiles = [
                n for n in (s.get("npc_names") or []) if n not in NON_HOSTILE_NAMES
            ]
            escrow = max(0, min(s.get("gold", 0), 10))
            if escrow <= 0:
                return None
            return {
                "cmd": "commission_post",
                "target": hostiles[0] if hostiles else "rat",
                "required_kills": 1,
                "reward_gold": escrow,
                "reward_xp": 0,
            }
        if action == "commission_list":
            return {"cmd": "commission_list"}
        if action == "commission_fill":
            # Fill the richest open bounty not posted by us (server still
            # verifies kills and rejects self-deals; its error is signal).
            # MASKED away from the guild hall (fill is presence-gated, #337).
            if s.get("room_id") != getattr(srv, "GUILD_ROOM", "guild_hall"):
                return None
            cands = [
                c
                for c in (s.get("open_commissions") or [])
                if not self._is_me(c["poster"])
            ]
            if not cands:
                return None
            best = max(cands, key=lambda c: (c["gold"] + c["xp"], -c["id"]))
            return {"cmd": "commission_fill", "commission_id": best["id"]}
        if action == "commission_cancel":
            # Cancel our own oldest open bounty, if the last listing showed one.
            mine = [
                c for c in (s.get("open_commissions") or []) if self._is_me(c["poster"])
            ]
            if not mine:
                return None
            return {
                "cmd": "commission_cancel",
                "commission_id": min(m["id"] for m in mine),
            }
        if action == "quest_accept":
            # Accept the Town Guard's guard_charm quest. The server requires
            # standing in the guard's room; sending it elsewhere just yields
            # an error (and a look-resync), which is itself a learning signal.
            return {"cmd": "quest", "action": "accept", "quest": "guard_charm"}
        if action == "quest_turn_in":
            # Turn in the crafted charm for the fixed XP + gold + score.
            # Likewise requires the guard's room; the server validates.
            return {"cmd": "quest", "action": "turn_in", "quest": "guard_charm"}
        if action == "quest2_accept":
            # Accept the Depth Delver quest (clear dungeon floors).
            return {"cmd": "quest", "action": "accept", "quest": "delver"}
        if action == "quest2_turn_in":
            # Turn in cleared floors for the fixed XP + gold + score.
            return {"cmd": "quest", "action": "turn_in", "quest": "delver"}
        if action == "quest3_accept":
            # Accept Sister Maren's remedy quest (bring 3 Healing Herbs).
            # Ungated like the other accepts: wrong-room errors are signal.
            return {"cmd": "quest", "action": "accept", "quest": "remedy"}
        if action == "quest3_turn_in":
            return {"cmd": "quest", "action": "turn_in", "quest": "remedy"}
        if action == "quest4_accept":
            # Accept Sister Maren's tonic quest (brew 1 Fortitude Tonic).
            return {"cmd": "quest", "action": "accept", "quest": "tonic"}
        if action == "quest4_turn_in":
            return {"cmd": "quest", "action": "turn_in", "quest": "tonic"}
        if action == "quest_list":
            # Read the unified quest catalog (what/where/state).
            return {"cmd": "quest", "action": "list"}
        if action == "market_post":
            # Speculate on the highest-margin holding: list only when the
            # market beats the merchant (margin > 0) or the item is unlisted
            # (nominal +1: first listings do price discovery). Stall cap
            # respected -- expand instead once full. Same keep rules as sell.
            # Priced, not zero (#194): undercut the best ask by 1 when the
            # book prices the item, else merchant value + 1.
            book = self._book_index()
            own_open = len(book.own_asks) + len(book.own_bids)
            if own_open >= s.get("market_slots", MARKET_SLOTS_BASE):
                return None
            cands = [
                (r["margin"] if r["margin"] is not None else 1, r["value"], r["name"])
                for r in self._holdings()
                if self._sellable(r)
            ]
            cands = [c for c in cands if c[0] > 0]
            if not cands:
                return None
            cands.sort(key=lambda c: (-c[0], -c[1]))
            best = next((r for r in self._holdings() if r["name"] == cands[0][2]), None)
            ask = (
                book.ask(srv.ITEM_DEFS.get(best["iid"], {}).get("name", best["iid"]))
                if best
                else None
            )
            price = max(1, ask - 1) if ask else max(1, cands[0][1] + 1)
            return {"cmd": "market_post", "item": cands[0][2], "price": price}
        if action == "market_buy":
            # A full pack bounces server-side (gold never charged), so skip.
            if pack_full(s):
                return None
            # Affordability-aware (#194): when the book is fresh enough to
            # verify, mask out guaranteed "No affordable orders" errors --
            # no non-own asks, or gold below the cheapest one. Blind (no
            # snapshot yet) still goes through; the server decides.
            ms = s.get("market_state") or {}
            if ms.get("orders") is not None:
                cheapest = self._book_index().cheapest_ask
                if cheapest is None or s.get("gold", 0) < cheapest:
                    return None
            return {"cmd": "market_buy"}
        if action == "market_buy_order":
            # Standing bid from the market room only (#158): escrow the bid
            # price plus the broker fee up front. Bid one below the most
            # overpriced non-own ask (never below merchant + 1) so resting
            # sellers compete downward; the server sweeps on create.
            if s.get("room_id") != "market":
                return None
            book = self._book_index()
            own_open = len(book.own_asks) + len(book.own_bids)
            if own_open >= s.get("market_slots", MARKET_SLOTS_BASE):
                return None
            others = book.others_asks
            if not others:
                return None
            top = max(others, key=lambda o: o.get("price", 0))
            iid = self._item_id(top.get("item", ""))
            if not iid:
                return None
            price = max(merchant_value(iid) + 1, top.get("price", 0) - 1)
            if s.get("gold", 0) < price + broker_fee(price):
                return None
            return {"cmd": "market_buy_order", "item": top.get("item"), "price": price}
        if action == "market_cancel":
            # Cancel our own cheapest standing order if we have any (asks
            # first; bids need the market room, like server-side). Skip ids
            # already cancelled this snapshot: the refresh reply is not
            # back yet, so a second cancel would repeat the first id and
            # error server-side (#1903).
            ms = s.get("market_state")
            cancelled = self._cancelled_order_ids
            book = self._book_index()
            if ms and ms.get("orders"):
                mine = [o for o in book.own_asks if o.get("id") not in cancelled]
                if mine:
                    cheapest = min(mine, key=lambda o: o.get("price", 0))
                    return {"cmd": "market_cancel", "id": cheapest["id"]}
            if s.get("room_id") == "market" and ms and ms.get("bids"):
                mine_b = [b for b in book.own_bids if b.get("id") not in cancelled]
                if mine_b:
                    cheapest = min(mine_b, key=lambda b: b.get("price", 0))
                    return {"cmd": "market_cancel", "id": cheapest["id"]}
            return None
        if action == "market_list":
            return {"cmd": "market_list"}
        if action in ("bank_deposit", "bank_withdraw"):
            if s.get("room_id") not in getattr(
                srv, "BANK_ROOMS", ("town_square", "market")
            ):
                return None
            purse = int(s.get("gold", 0) or 0)
            bank = int(s.get("bank", 0) or 0)
            if action == "bank_deposit":
                amount = min(purse - BANK_KEEP_PURSE, BANK_MOVE_STEP)
                if amount <= 0:
                    return None
                return {"cmd": "bank", "action": "deposit", "gold": amount}
            if bank <= 0 or purse >= BANK_KEEP_PURSE:
                return None
            return {
                "cmd": "bank",
                "action": "withdraw",
                "gold": min(bank, BANK_MOVE_STEP),
            }
        if action == "market_expand":
            # Buy +1 stall slot, but only when the stall is actually full
            # and the next slot is affordable (mirrors the server's doubling
            # price from the 50g base; the server has the final word).
            slots = s.get("market_slots", MARKET_SLOTS_BASE)
            book = self._book_index()
            own_open = len(book.own_asks) + len(book.own_bids)
            if own_open < slots:
                return None
            if s.get("gold", 0) >= market_slot_price(slots):
                return {"cmd": "market_expand"}
            return None
        if action == "party_invite":
            for pname in s.get("player_names") or []:
                if not self._is_me(pname):
                    return {"cmd": "party_invite", "target": pname}
            return None
        if action == "party_accept":
            # Ungated: no pending-invite state is tracked, so verifiability
            # fails open here (a stale accept just errors as signal).
            return {"cmd": "party_accept"}
        if action == "party_leave":
            # Deliberately ungated: membership isn't client-verifiable.
            # party_size comes from stats events, which lag membership
            # changes -- gating on it blocks the valid leave/info right
            # after joining (stale size 1), which is exactly how the live
            # env test broke. Partyless errors stay server-side signal.
            return {"cmd": "party_leave"}
        if action == "party_info":
            # Same reasoning: info must follow accept to observe the party,
            # and no snapshot tracks membership tightly enough to gate on.
            return {"cmd": "party_info"}
        if action.startswith("guild_"):
            guild = str(s.get("guild_name") or "")
            rank = str(s.get("guild_rank") or "")
            # The server gates charter, vault and disband on the guild hall;
            # a masked-off action must not be a guaranteed error pick.
            in_hall = s.get("room_id") == srv.GUILD_ROOM
            if action == "guild_create":
                if guild or not in_hall:
                    return None
                return {"cmd": "guild", "action": "create", "name": self._guild_name()}
            if action == "guild_info":
                # Always worth asking: this is how a fresh process learns it
                # is already guilded, and how a member notices a silent disband.
                return {"cmd": "guild", "action": "info"}
            if action == "guild_invite":
                if not guild or rank not in GUILD_OUTRANK:
                    return None
                for pname in s.get("player_names") or []:
                    if not self._is_me(pname):
                        return {"cmd": "guild", "action": "invite", "target": pname}
                return None
            if action == "guild_join":
                invite = str(s.get("guild_invite") or "")
                if guild or not invite:
                    return None
                age = time.time() - float(s.get("guild_invite_at", 0) or 0)
                if age > GUILD_INVITE_TTL_SECONDS:
                    return None
                return {"cmd": "guild", "action": "join", "name": invite}
            if action == "guild_deposit":
                if not guild or not in_hall:
                    return None
                spare = int(s.get("gold", 0) or 0) - GUILD_RESERVE_GOLD
                if spare <= 0:
                    return None
                return {
                    "cmd": "guild",
                    "action": "vault",
                    "op": "deposit",
                    "gold": spare,
                }
            if action == "guild_withdraw":
                if not guild or not in_hall or rank not in GUILD_OUTRANK:
                    return None
                if int(s.get("gold", 0) or 0) >= GUILD_RESERVE_GOLD:
                    return None
                if int(s.get("guild_vault_gold", 0) or 0) < GUILD_WITHDRAW_STEP:
                    return None
                return {
                    "cmd": "guild",
                    "action": "vault",
                    "op": "withdraw",
                    "gold": GUILD_WITHDRAW_STEP,
                }
            if action == "guild_disband":
                if not guild or not in_hall or s.get("guild_rank") != "leader":
                    return None
                return {"cmd": "guild", "action": "disband"}
            if action == "guild_leave":
                if not guild:
                    return None
                return {"cmd": "guild", "action": "leave"}
            return None
        if action == "flee":
            # Panic exit when badly wounded or outnumbered, mirroring the
            # server's own should_flee rule so the command is not rejected.
            hp = s.get("hp", 0)
            max_hp = s.get("max_hp", 1) or 1
            hostile_count = sum(
                1 for n in (s.get("npc_names") or []) if n not in NON_HOSTILE_NAMES
            )
            if hostile_count <= 0:
                return None
            threshold = getattr(srv, "FLEE_THRESHOLD", 0.25)
            if hp < max_hp * threshold:
                return {"cmd": "flee"}
            friendly = 1 + self._allies_here(s)
            if hostile_count > friendly:
                return {"cmd": "flee"}
            return None
        if action in (
            "companion_adopt",
            "companion_summon",
            "companion_dismiss",
            "companion_status",
        ):
            comp = s.get("companion") or {}
            if action == "companion_status":
                return {"cmd": "companion", "action": "status"}
            if action == "companion_dismiss":
                if comp and comp.get("summoned"):
                    return {"cmd": "companion", "action": "dismiss"}
                return None
            if action == "companion_summon":
                # A downed pet leaves the summoned set but still owns its slot,
                # so the server rejects a fresh summon until it recovers.
                if comp and not comp.get("summoned") and comp.get("hp", 0) > 0:
                    return {"cmd": "companion", "action": "summon"}
                return None
            # Adopt: use a deed already carried, else buy the cheap wolf pup
            # from the merchant so a combat role can acquire a companion
            # without depending on a boss drop.
            if comp:
                return None
            inv_ids = set()
            for name in s.get("inv_names") or []:
                iid = self._item_id(name)
                if iid:
                    inv_ids.add(iid)
            for iid, species in (
                ("wolf_pup", "wolf"),
                ("mule_deed", "mule"),
                ("sheep_deed", "sheep"),
            ):
                if iid in inv_ids:
                    return {"cmd": "companion", "action": "adopt", "species": species}
            if (
                MERCHANT_NAMES
                and any(m in (s.get("npc_names") or []) for m in MERCHANT_NAMES)
                and s.get("gold", 0) >= MERCHANT_PRICES.get("wolf_pup", 30)
                and not pack_full(s)
            ):
                return {
                    "cmd": "buy",
                    "item": srv.ITEM_DEFS.get("wolf_pup", {}).get("name", "Wolf Pup"),
                }
            return None
        return None

    def _build_obs(self):
        s = self._state
        # Match rooms get ids at runtime and have no fixed vocab bit. Arena
        # mode stages bouts in the guild hall, so reuse that one-hot slot.
        room_id = s["room_id"]
        if isinstance(room_id, str) and room_id.startswith("a_"):
            room_id = getattr(srv, "GUILD_ROOM", "guild_hall")
        room_onehot = [1.0 if rid == room_id else 0.0 for rid in ROOM_LIST]
        is_dungeon = 1.0 if s["is_dungeon"] else 0.0
        floor_norm = min(s["dungeon_floor"], 20) / 20.0

        exits_mask = [1.0 if d in s["exits"] else 0.0 for d in DIRECTIONS]
        npc_names = set(s["npc_names"])
        item_names = set(s["item_names"])
        inv_names = s["inv_names"] or []
        inv_name_set = set(inv_names)
        unknown_npcs = [n for n in s["npc_names"] if n not in NPC_NAMES_SET]
        npc_presence = [
            1.0 if NPC_ID_TO_NAME[nid] in npc_names else 0.0 for nid in NPC_LIST
        ]
        item_presence = [
            1.0 if ITEM_ID_TO_NAME[i] in item_names else 0.0 for i in ITEM_LIST
        ]

        inv_presence = [
            1.0 if ITEM_ID_TO_NAME[i] in inv_name_set else 0.0 for i in ITEM_LIST
        ]
        equipped_flag = 1.0 if s["equipped"] else 0.0
        inv_unknown = 1.0 if any(n not in ITEM_NAMES_SET for n in inv_names) else 0.0

        ms = s.get("market_state")
        market_norm = min(s["market_orders"], 20) / 20.0
        market_any = 1.0 if (ms and ms.get("orders")) else 0.0
        book = self._book_index()
        own_net = sum(market_net(o.get("price", 0)) for o in book.own_asks)

        # --- Disposition features: quicksell vs hold vs speculate ---
        # Best flip margin across sellable holdings (unknown-ask items count
        # +1 nominal: first listings do price discovery) and total merchant
        # value of everything carried. These let the policy learn *which*
        # disposition pays instead of acting blind.
        self._refresh_holdings()
        sellable = [r for r in self._flip_table if self._sellable(r)]
        best_margin = max(
            [(r["margin"] if r["margin"] is not None else 1) for r in sellable],
            default=0,
        )
        flip_margin_norm = min(max(0.0, best_margin) / 50.0, 1.0)
        inv_value_norm = min(sum(r["value"] for r in self._flip_table) / 200.0, 1.0)

        # --- Quest features: what the quest is + where we stand in it ---
        # Active/ready come straight from the server's stats event; the rest
        # are derived locally so the model sees *why* it can/can't progress.
        quest_active = 1.0 if s.get("quest_guard_active") else 0.0
        quest_ready = 1.0 if s.get("guard_charm_crafted") else 0.0
        inv_ids = set()
        for n in s["inv_names"] or []:
            iid = self._item_id(n)
            if iid:
                inv_ids.add(iid)
        quest_has_charm = 1.0 if QUEST_RESULT_ID in inv_ids else 0.0
        quest_mat_bark = 1.0 if "treant_bark" in inv_ids else 0.0
        quest_mat_hide = 1.0 if "troll_hide" in inv_ids else 0.0
        quest_mat_ecto = 1.0 if "ectoplasm" in inv_ids else 0.0
        quest_giver_here = 1.0 if QUEST_GIVER_NAME in (s["npc_names"] or []) else 0.0
        # Delver quest shares the giver/room, so its giver flag mirrors the
        # same presence check through its own key (same pattern, per quest).
        quest2_active = 1.0 if s.get("quest_delver_active") else 0.0
        quest2_ready = 1.0 if s.get("quest_delver_ready") else 0.0
        quest2_giver_here = quest_giver_here
        # Sister Maren's chains (#183): same active/ready/giver pattern.
        # quest3_* = remedy, quest4_* = tonic.
        quest3_active = 1.0 if s.get("quest_remedy_active") else 0.0
        quest3_ready = 1.0 if s.get("quest_remedy_ready") else 0.0
        quest3_giver_here = 1.0 if MAREN_NAME in (s.get("npc_names") or []) else 0.0
        quest4_active = 1.0 if s.get("quest_tonic_active") else 0.0
        quest4_ready = 1.0 if s.get("quest_tonic_ready") else 0.0
        quest4_giver_here = quest3_giver_here
        # Arrow count matters (bows eat one per shot), unlike other items
        # where binary presence suffices -- hence a scalar, not just the
        # inv_presence flag. Counts the whole ammo family (any variant
        # fires). ammo_best follows the server's shot gating, so a worn
        # weapon must declare an ammo family and that family must be
        # carried before any bonus is added. Effect flags use the same pick,
        # since the server fires only that arrow's ammo_effect.
        ammo_bonus = getattr(
            srv,
            "AMMO_BONUS",
            {
                "arrow": 0,
                "iron_arrow": 1,
                "steel_arrow": 2,
                "fire_arrow": 3,
                "blood_arrow": 4,
            },
        )
        held_bonus = [
            ammo_bonus.get(self._item_id(n), -1) for n in (s["inv_names"] or [])
        ]
        held_bonus = [b for b in held_bonus if b >= 0]
        # cmd_attack picks from the whole pack; stats.inv stops at 20 names,
        # so use the published counts when the snapshot has them (#1078).
        ammo_counts = s.get("ammo_counts")
        if ammo_counts is not None:
            carried_ids = {iid for iid, count in ammo_counts.items() if count > 0}
            arrows_held = sum(
                count
                for iid, count in ammo_counts.items()
                if iid in ammo_bonus and count > 0
            )
        else:
            carried_ids = inv_ids
            arrows_held = len(held_bonus)
        arrows_norm = min(arrows_held, 20) / 20.0
        equipped_id = self._item_id(s.get("equipped"))
        ammo_id = (
            srv.ITEM_DEFS.get(equipped_id, {}).get("ammo") if equipped_id else None
        )
        if not ammo_id:
            family = []
        elif ammo_id in ammo_bonus:
            family = [iid for iid in ammo_bonus if iid in carried_ids]
        else:
            family = [ammo_id] if ammo_id in carried_ids else []
        best = max(family, key=lambda iid: ammo_bonus.get(iid, 0)) if family else None
        ammo_best_norm = (
            ammo_bonus.get(best, 0) / max(1, max(ammo_bonus.values())) if best else 0.0
        )
        ammo_best_norm = min(max(ammo_best_norm, 0.0), 1.0)
        effect = (srv.ITEM_DEFS.get(best, {}).get("ammo_effect") or {}) if best else {}
        effect_kind = effect.get("kind") or "none"
        ammo_effect_flags = [
            1.0 if kind == effect_kind else 0.0 for kind in AMMO_EFFECT_KINDS
        ]
        defense_norm = min(float(s.get("defense", 0) or 0), 10.0) / 10.0

        # Adaptive descent-readiness hint (#335): own level + gear + healing
        # supplies + floor depth, minus personal death history. Observation
        # only -- the server never gates on it. Clamped to [0, 50] for a
        # bounded feature; owned-past inputs only (no fog-of-war leak).
        heal_count = sum(1 for n in (s["inv_names"] or []) if n in HEAL_ITEM_NAMES)
        adaptive = (
            float(s.get("level", 1))
            + float(s.get("defense", 0) or 0)
            + 2.0 * heal_count
            + (float(s.get("dungeon_floor", 0) or 0) if s.get("is_dungeon") else 0.0)
            - 3.0 * float(s.get("deaths", 0) or 0)
        )
        adaptive_norm = min(max(adaptive, 0.0), 50.0) / 50.0

        obs = {
            "room_onehot": room_onehot,
            "is_dungeon": is_dungeon,
            "floor_norm": floor_norm,
            "exits_mask": exits_mask,
            "npc_presence": npc_presence,
            "npc_unknown_count": min(len(unknown_npcs), 5) / 5.0,
            "item_presence": item_presence,
            "inv_presence": inv_presence,
            "equipped_flag": equipped_flag,
            "inv_unknown_flag": inv_unknown,
            "hp_frac": s["hp"] / max(1, s["max_hp"]),
            "gold_norm": min(s["gold"] / 200.0, 1.0),
            "score_norm": min(s["score"] / 100.0, 1.0),
            "variety": s["variety"],
            "allies_norm": min(self._allies_here(s), 5) / 5.0,
            "party_norm": min(s["party_size"], PARTY_MAX_MEMBERS) / PARTY_MAX_MEMBERS,
            "level_norm": min(s["level"], 20) / 20.0,
            "xp_progress": min(1.0, s["xp"] / max(1.0, s["xp_to_next"])),
            "market_norm": market_norm,
            "market_any": market_any,
            "tax_rate": s["tax_rate"],
            "tax_min_norm": s["tax_min"] / 10.0,
            "own_net_norm": min(own_net / 200.0, 1.0),
            "flip_margin_norm": flip_margin_norm,  # best list-over-merchant margin held
            "inv_value_norm": inv_value_norm,  # merchant payout for everything carried
            "quest_active": quest_active,
            "quest_ready": quest_ready,
            "quest_has_charm": quest_has_charm,
            "quest_mat_bark": quest_mat_bark,
            "quest_mat_hide": quest_mat_hide,
            "quest_mat_ecto": quest_mat_ecto,
            "quest_giver_here": quest_giver_here,
            "quest2_active": quest2_active,
            "quest2_ready": quest2_ready,
            "quest2_giver_here": quest2_giver_here,
            "quest3_active": quest3_active,
            "quest3_ready": quest3_ready,
            "quest3_giver_here": quest3_giver_here,
            "quest4_active": quest4_active,
            "quest4_ready": quest4_ready,
            "quest4_giver_here": quest4_giver_here,
            "arrows_norm": arrows_norm,
            "buff_attack": 1.0 if s.get("buff_attack_amount", 0) > 0 else 0.0,
            "buff_dr": 1.0 if s.get("buff_damage_reduction_amount", 0) > 0 else 0.0,
            "ammo_best_norm": ammo_best_norm,
            "ammo_effect_flags": ammo_effect_flags,
            "defense_norm": defense_norm,
            "adaptive_score": adaptive_norm,
            # Wild/indoor terrain flags (#424), orthogonal axes.
            "wild_flag": 1.0 if s.get("wild") else 0.0,
            "indoor_flag": 1.0 if s.get("shelter") else 0.0,
            "bank_norm": min(int(s.get("bank", 0) or 0) / 200.0, 1.0),
            # Not part of flatten_obs() -- handy for debugging/logging only:
            "room_id": s["room_id"],
            "score_raw": s["score"],
            "level": s["level"],
            "gold_raw": s["gold"],
            "bank_raw": s.get("bank", 0),
            "inv_names": list(s["inv_names"] or []),
            "quest_stage": quest_stage(
                {
                    "quest_active": quest_active,
                    "quest_ready": quest_ready,
                    "quest_has_charm": quest_has_charm,
                }
            ),
            "quest2_stage": quest_stage(
                {
                    "quest2_active": quest2_active,
                    "quest2_ready": quest2_ready,
                },
                "delver",
            ),
            "quest3_stage": quest_stage(
                {
                    "quest3_active": quest3_active,
                    "quest3_ready": quest3_ready,
                },
                "remedy",
            ),
            "quest4_stage": quest_stage(
                {
                    "quest4_active": quest4_active,
                    "quest4_ready": quest4_ready,
                },
                "tonic",
            ),
        }
        for kind, flag in zip(AMMO_EFFECT_KINDS, ammo_effect_flags, strict=False):
            obs["ammo_effect_" + kind] = flag
        # Refresh per-observation caches for the mask (holdings table is
        # already fresh from the disposition features above).
        self._refresh_mask_cache()
        return declared_obs(obs)


# ---------------------------------------------------------------------------
# Smoke-test / demo: a random agent, to prove the env works end to end and
# to show the minimum viable training loop shape.
# ---------------------------------------------------------------------------


async def _demo():
    env = TextMMOEnv(f"MLDemo{random.randint(1000,9999)}", max_steps=40)
    obs = await env.reset()
    print(
        f"Observation size: {len(flatten_obs(obs))} floats, {N_ACTIONS} actions: {ACTIONS}"
    )

    total_reward = 0.0
    done = False
    while not done:
        action = random.randrange(N_ACTIONS)
        obs, reward, done, info = await env.step(action)
        total_reward += reward
        if reward:
            print(
                f"  action={ACTIONS[action]:<16} reward={reward:+.3f}  room={obs['room_id']}  hp_frac={obs['hp_frac']:.2f}"
            )

    print(f"\nTotal reward over {env._step_count} random steps: {total_reward:.2f}")
    print(f"Final score: {obs['score_raw']:.2f}")
    await env.close()


if __name__ == "__main__":
    asyncio.run(_demo())

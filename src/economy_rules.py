"""Economy rules shared by the engine, the ML env, the balance harness and
the dashboard.

The values here are the defaults. The engine may override some of them at
runtime from server_config.json, so its call sites pass their live globals
into these formulas; agents and harnesses that import this module directly
get the defaults. Default arguments are captured when the module is imported,
so code that mutates a module-level value must pass it explicitly rather
than rely on the default. The formulas themselves live once, here, so a rules
change lands in one place instead of drifting between copies.
"""

import math
import re
from decimal import Decimal

# --- Market tax -----------------------------------------------------------

TAX_RATE = 0.10
# A flat floor, not rounding slack: at the measured 4g median price 10% rounds
# to 0 on most fills, so the floor is nearly all treasury income.
TAX_MINIMUM = 1


def market_tax(price, rate=TAX_RATE, minimum=TAX_MINIMUM):
    """Gold the treasury takes on a sale at `price`.

    Commercial half-up rounding, at least `minimum`, and never the whole
    price: a 1g trade pays out in full with no tax.
    """
    if price > 1:
        try:
            tax = int(price * rate + 0.5)
        except OverflowError:
            # Past the float range: the same rounding in exact decimal math,
            # so the 10% share stays 10% instead of collapsing to price - 1.
            tax = int(Decimal(price) * Decimal(str(rate)) + Decimal("0.5"))
        return min(price - 1, max(minimum, tax))
    return 0


def market_net(price, rate=TAX_RATE, minimum=TAX_MINIMUM):
    """Gold the seller actually receives for a sale at `price`."""
    return price - market_tax(price, rate, minimum)


def settle_sale(price, rate=TAX_RATE, minimum=TAX_MINIMUM):
    """(tax, seller payout) for one fill; tax + payout == price always."""
    tax = market_tax(price, rate, minimum)
    return tax, price - tax


# Market history row fields: the engine writes them and the balance harness
# reads them, so both sides name them from here.
HISTORY_PRICE = "price"
HISTORY_TAX = "tax"
HISTORY_PAYOUT = "payout"

# --- Bid management fees --------------------------------------------------

BROKER_FEE_PCT = 5.0
RELIST_FEE_PCT = 5.0


def broker_fee(value, pct=BROKER_FEE_PCT):
    """Sunk bid-management fee: percent of value, at least 1 gold."""
    try:
        return max(1, int(value * pct / 100 + 0.5))
    except OverflowError:
        # A price past the float range: the same percent in exact decimal
        # arithmetic, so a hostile listing cannot crash the caller (#1727).
        exact = Decimal(value) * Decimal(str(pct)) / 100 + Decimal("0.5")
        return max(1, int(exact))


# --- Stall slots ----------------------------------------------------------

MARKET_ORDER_SLOTS_BASE = 3
MARKET_SLOT_PRICE_BASE = 50
MARKET_SLOTS_MAX = 64


def market_slot_price(
    current_slots,
    base=MARKET_SLOT_PRICE_BASE,
    base_slots=MARKET_ORDER_SLOTS_BASE,
    max_slots=None,
):
    """Gold cost of the next stall slot: doubling from the base price.

    `max_slots` caps the count the way the engine caps a seller's slots; the
    env leaves it uncapped because it only prices slots a player already has.
    """
    slots = current_slots if max_slots is None else min(current_slots, max_slots)
    return base * (2 ** max(0, slots - base_slots))


# --- Merchant buyback -----------------------------------------------------

GATHER_BUYBACK_DIVISOR = 4


def merchant_sell_value(value, gathered=False, divisor=GATHER_BUYBACK_DIVISOR):
    """Gold a merchant pays for one unit of an item worth `value`.

    Only copies the player actually harvested carry the discount; loot,
    ground stock and bought copies settle at full value.
    """
    if gathered:
        value = max(1, (value or 1) // divisor)
    return value


# --- Market book ----------------------------------------------------------


def _same_identity(owner, exclude):
    """Case-folded offer identity, the way the server matches names (#2154).

    None excludes nobody: a missing owner field is not an identity.
    """
    if exclude is None:
        return False
    return str(owner or "").strip().lower() == str(exclude).strip().lower()


def _finite_price(row):
    """The row's price when it is a finite number, else None.

    A float must be finite: inf or nan would poison every min/max. An int
    is always finite and stays exact, however large, so a huge listing
    price still prices an item instead of vanishing (#1727).
    """
    value = row.get("price") if isinstance(row, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def best_ask(orders, item_name, exclude_seller=None):
    """Cheapest open ask for `item_name` from other sellers (None if none)."""
    asks = []
    for order in orders or []:
        if not isinstance(order, dict) or order.get("item") != item_name:
            continue
        if _same_identity(order.get("seller"), exclude_seller):
            continue
        price = _finite_price(order)
        if price is not None:
            asks.append(price)
    return min(asks) if asks else None


def best_bid(bids, item_name, exclude_buyer=None):
    """Highest open bid for `item_name` from other buyers (None if none)."""
    prices = []
    for bid in bids or []:
        if not isinstance(bid, dict) or bid.get("item") != item_name:
            continue
        if _same_identity(bid.get("buyer"), exclude_buyer):
            continue
        price = _finite_price(bid)
        if price is not None:
            prices.append(price)
    return max(prices) if prices else None


def flip_margin(ask, merchant, rate=TAX_RATE, minimum=TAX_MINIMUM):
    """Expected profit of listing at `ask` over a merchant sale: after-tax
    ask value minus merchant value. None when no comparable ask exists."""
    if ask is None:
        return None
    return market_net(ask, rate, minimum) - merchant


# --- GM command prices ----------------------------------------------------

GM_BUFF_COST_PER_MINUTE = 50
GM_BOSS_COST_PER_STRENGTH = 100
GM_BUFF_MULT = 2.0
GM_ANNOUNCE_COST = 25
GM_HEAL_COST_PER_HP = 2
GM_TELEPORT_COST = 50
GM_SLAY_COST_PER_HP = 1
GM_SLAY_MIN_COST = 10


def gm_buff_cost(minutes, per_minute=GM_BUFF_COST_PER_MINUTE):
    return minutes * per_minute


def gm_boss_cost(strength, per_strength=GM_BOSS_COST_PER_STRENGTH):
    return strength * per_strength


def gm_heal_cost(missing_hp, per_hp=GM_HEAL_COST_PER_HP):
    return missing_hp * per_hp


def gm_slay_cost(max_hp, per_hp=GM_SLAY_COST_PER_HP, minimum=GM_SLAY_MIN_COST):
    return max(minimum, (max_hp or 10) * per_hp)


# --- Commission rows ------------------------------------------------------
# Open-commission list lines used to be the only interface between the
# engine and agents: the engine formatted prose and the env parsed it back.
# Rows are exchanged as data now, and the line is only the human view. The
# parser stays for agents talking to an older engine.


def commission_row(
    commission_id, kills, target, reward_gold, reward_xp, multiplier, poster
):
    """One open-commission row: the numbers the engine pays and the text shows.

    A 0g offer stays 0g (never the 1g floor), and `rate` is the discounted
    multiplier already rounded the way the line displays it.
    """
    gold = max(1, int(reward_gold * multiplier)) if reward_gold > 0 else 0
    xp = max(0, int(reward_xp * multiplier))
    return {
        "id": int(commission_id),
        "kills": int(kills),
        "target": str(target).strip(),
        "gold": gold,
        "xp": xp,
        "rate": None if multiplier >= 1.0 else float(f"{multiplier:.1f}"),
        "poster": str(poster).strip(),
    }


def commission_line(row):
    """The human-readable line for a commission row."""
    rate = row.get("rate")
    tag = "" if rate is None else f" (your rate: x{rate:.1f})"
    return (
        f"#{row['id']}: slay {row['kills']}x {row['target']} \u2014 "
        f"reward {row['gold']}g + {row['xp']}xp{tag} "
        f"(posted by {row['poster']})"
    )


# Lines look like:
#   #12: slay 5x Giant Rat -- reward 25g + 50xp (posted by Alice)
# with an optional discounted-rate tag inserted before the poster:
#   #13: slay 5x Giant Rat -- reward 25g + 50xp (your rate: x0.5) (posted by Alice)
# Anchor on #id (not the reward-adjacent "(posted by"): the old pattern
# required the poster tag immediately after the reward, so discounted
# lines -- exactly the collusion-shaped traffic agents must see -- parsed
# to nothing and the bounties vanished from agent state (#191).
COMMISSION_RE = re.compile(
    r"#(\d+):\s*slay\s+(\d+)\s*x\s+(.+?)\s*[-\u2013\u2014]+\s*reward\s+(\d+)\s*g\s*\+\s*(\d+)\s*xp"
    r"(?:\s*\(\s*your rate:\s*x([\d.]+)\s*\))?\s*\(\s*posted by\s+([^)]+)\)",
    re.IGNORECASE,
)


def parse_commission_list(text):
    """Best-effort parse of an open-commission list; [] when unparsable."""
    out = []
    for m in COMMISSION_RE.finditer(text or ""):
        cid, kills, target, gold, xp, rate, poster = m.groups()
        out.append(
            {
                "id": int(cid),
                "kills": int(kills),
                "target": target.strip(),
                "gold": int(gold),
                "xp": int(xp),
                "rate": float(rate) if rate else None,
                "poster": poster.strip(),
            }
        )
    return out

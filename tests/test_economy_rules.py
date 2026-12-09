"""Economy rules tests: the shared formulas match the copies they replaced.

Run from the repo root:  python tests/test_economy_rules.py

The reference expressions below are the pre-refactor copies, kept live so the
move can be checked value by value: the engine, the ML env and the GM
handlers must agree with them on every input, and the dashboard's checked
mirror must agree with the module.
"""

import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

import economy_rules as rules  # noqa: E402


def old_market_tax(price, rate=0.10, minimum=1):
    # The expression server.py and ml_env.py each carried before the move.
    if price > 1:
        return min(price - 1, max(minimum, int(price * rate + 0.5)))
    return 0


def old_broker_fee(value, pct):
    # server._broker_fee and ml_env.broker_fee before the move.
    return max(1, int(value * pct / 100 + 0.5))


def old_slot_price_server(slots, base=50, base_slots=3, max_slots=64):
    # server.market_slot_price before the move.
    extra = max(0, min(slots, max_slots) - base_slots)
    return base * (2**extra)


def old_slot_price_env(slots, base=50, base_slots=3):
    # ml_env.market_slot_price before the move (no slot cap).
    return base * (2 ** max(0, slots - base_slots))


def old_merchant_value(value, gathered=False, divisor=4):
    # server.merchant_sell_value before the move.
    if gathered:
        value = max(1, (value or 1) // divisor)
    return value


def old_best_ask(orders, name, exclude_seller=None):
    asks = [
        o["price"]
        for o in orders or []
        if o.get("item") == name and o.get("seller") != exclude_seller
    ]
    return min(asks) if asks else None


def old_best_bid(bids, name, exclude_buyer=None):
    prices = [
        b["price"]
        for b in bids or []
        if b.get("item") == name and b.get("buyer") != exclude_buyer
    ]
    return max(prices) if prices else None


def test_defaults_unchanged():
    assert rules.TAX_RATE == 0.10
    assert rules.TAX_MINIMUM == 1
    assert rules.BROKER_FEE_PCT == 5.0
    assert rules.RELIST_FEE_PCT == 5.0
    assert rules.MARKET_ORDER_SLOTS_BASE == 3
    assert rules.MARKET_SLOT_PRICE_BASE == 50
    assert rules.MARKET_SLOTS_MAX == 64
    assert rules.GATHER_BUYBACK_DIVISOR == 4
    assert rules.GM_BUFF_COST_PER_MINUTE == 50
    assert rules.GM_BOSS_COST_PER_STRENGTH == 100
    assert rules.GM_BUFF_MULT == 2.0
    assert rules.GM_ANNOUNCE_COST == 25
    assert rules.GM_HEAL_COST_PER_HP == 2
    assert rules.GM_TELEPORT_COST == 50
    assert rules.GM_SLAY_COST_PER_HP == 1
    assert rules.GM_SLAY_MIN_COST == 10
    print("DEFAULTS_OK")


def test_tax_matches_old_copies():
    for rate in (0.0, 0.10, 0.25, 0.5):
        for minimum in (0, 1, 7, 100):
            for price in range(0, 301):
                want = old_market_tax(price, rate, minimum)
                got = rules.market_tax(price, rate, minimum)
                assert got == want, (price, rate, minimum, got, want)
                assert rules.market_net(price, rate, minimum) == price - want
                tax, payout = rules.settle_sale(price, rate, minimum)
                # The engine's conservation identity: tax + payout == price.
                assert tax == want and tax + payout == price
    # Floats are the price type the ML env passes from order payloads.
    assert rules.market_tax(4.0) == old_market_tax(4.0)
    assert rules.market_net(10.0) == 10.0 - old_market_tax(10.0)
    print("TAX_OK")


def test_broker_fee_matches_old_copies():
    for pct in (0.0, 2.0, 5.0, 7.5, 100.0):
        for value in range(0, 1001):
            assert rules.broker_fee(value, pct) == old_broker_fee(value, pct), (
                value,
                pct,
            )
    print("BROKER_OK")


def test_slot_price_matches_old_copies():
    for slots in range(0, 81):
        assert rules.market_slot_price(slots, 50, 3, 64) == old_slot_price_server(
            slots
        ), slots
        assert rules.market_slot_price(slots, 50, 3) == old_slot_price_env(slots), slots
        # The cap only bites past the engine's maximum slot count.
        if slots <= 64:
            assert rules.market_slot_price(slots, 50, 3, 64) == rules.market_slot_price(
                slots, 50, 3
            )
    print("SLOT_OK")


def test_merchant_value_matches_old_copy():
    for value in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 42, 100):
        for gathered in (False, True):
            assert rules.merchant_sell_value(value, gathered) == old_merchant_value(
                value, gathered
            ), (value, gathered)
    print("MERCHANT_OK")


def test_gm_costs_match_old_expressions():
    for minutes in range(1, 61):
        assert rules.gm_buff_cost(minutes) == minutes * 50
    for strength in range(1, 6):
        assert rules.gm_boss_cost(strength) == strength * 100
    for missing in range(0, 201):
        assert rules.gm_heal_cost(missing) == missing * 2
    for max_hp in (None, 0, 1, 9, 10, 11, 50, 120):
        want = max(10, (max_hp or 10) * 1)
        assert rules.gm_slay_cost(max_hp) == want, max_hp
    # The engine passes its live globals; the parameter must win over the default.
    assert rules.gm_buff_cost(2, 7) == 14
    assert rules.gm_boss_cost(2, 7) == 14
    assert rules.gm_heal_cost(2, 7) == 14
    assert rules.gm_slay_cost(12, 2, 30) == 30
    assert rules.gm_slay_cost(12, 2, 10) == 24
    print("GM_OK")


def test_market_book_matches_old_copies():
    orders = [
        {"item": "Rat Tail", "seller": "Alice", "price": 12},
        {"item": "Rat Tail", "seller": "Bob", "price": 7},
        {"item": "Rat Tail", "seller": "Cara", "price": 9},
        {"item": "Herb", "seller": "Bob", "price": 3},
    ]
    bids = [
        {"item": "Rat Tail", "buyer": "Alice", "price": 4},
        {"item": "Rat Tail", "buyer": "Dan", "price": 6},
    ]
    for exclude in (None, "Alice", "Bob", "Zed"):
        assert rules.best_ask(orders, "Rat Tail", exclude) == old_best_ask(
            orders, "Rat Tail", exclude
        )
        assert rules.best_bid(bids, "Rat Tail", exclude) == old_best_bid(
            bids, "Rat Tail", exclude
        )
    assert rules.best_ask([], "Rat Tail") is None
    assert rules.best_bid([], "Rat Tail") is None
    for ask in (None, 1, 4, 10, 99):
        merchant = old_merchant_value(3)
        # flip margin is after-tax ask minus merchant value
        if ask is None:
            assert rules.flip_margin(ask, merchant) is None
        else:
            assert (
                rules.flip_margin(ask, merchant)
                == (ask - old_market_tax(ask)) - merchant
            )
    print("BOOK_OK")


def test_commission_round_trip():
    plain = rules.commission_row(12, 5, "Giant Rat", 25, 50, 1.0, "Alice")
    assert plain == {
        "id": 12,
        "kills": 5,
        "target": "Giant Rat",
        "gold": 25,
        "xp": 50,
        "rate": None,
        "poster": "Alice",
    }
    assert rules.parse_commission_list(rules.commission_line(plain)) == [plain]
    disc = rules.commission_row(13, 5, "Giant Rat", 25, 50, 0.5, "Alice")
    assert disc["rate"] == 0.5
    assert rules.parse_commission_list(rules.commission_line(disc)) == [disc]
    # A fractional multiplier is stored as the one-decimal rate the line shows.
    frac = rules.commission_row(14, 2, "Bat", 10, 5, 0.75, "Bob")
    assert frac["rate"] == 0.8
    assert rules.parse_commission_list(rules.commission_line(frac)) == [frac]
    # A 0g offer stays 0g, never the 1g floor; a discount never mints xp.
    zero = rules.commission_row(15, 1, "Rat", 0, 10, 2.0, "Cara")
    assert zero["gold"] == 0 and zero["xp"] == 20
    assert rules.parse_commission_list("") == []
    print("COMMISSION_OK")


def test_dashboard_mirror_pinned():
    path = os.path.join(ROOT, "dashboard.html")
    with open(path, encoding="utf-8") as handle:
        html = handle.read()
    match = re.search(r"const GM_RULES = (\{.*?\});", html, re.S)
    assert match, "dashboard GM_RULES block missing"
    mirror = json.loads(match.group(1))
    assert mirror == {
        "buff_cost_per_minute": rules.GM_BUFF_COST_PER_MINUTE,
        "boss_cost_per_strength": rules.GM_BOSS_COST_PER_STRENGTH,
        "announce_cost": rules.GM_ANNOUNCE_COST,
        "teleport_cost": rules.GM_TELEPORT_COST,
        "heal_cost_per_hp": rules.GM_HEAL_COST_PER_HP,
        "slay_cost_per_hp": rules.GM_SLAY_COST_PER_HP,
        "slay_min_cost": rules.GM_SLAY_MIN_COST,
    }, mirror
    # The labels must read the mirror, not carry their own copy.
    assert "gmCostText(buffMin * GM_RULES.buff_cost_per_minute)" in html
    assert "gmCostText(bossStr * GM_RULES.boss_cost_per_strength)" in html
    assert "gmCostText(GM_RULES.announce_cost)" in html
    assert "gmCostText(GM_RULES.teleport_cost)" in html
    assert "GM_RULES.heal_cost_per_hp" in html
    assert "GM_RULES.slay_min_cost" in html
    assert "gmCostText(buffMin * 50)" not in html
    assert "gmCostText(bossStr * 100)" not in html
    # The selector labels are generated from the same mirror, not typed in.
    for old in (
        "World buff (50 tax/min)",
        "Spawn boss (100 tax/star)",
        "Announce (25 tax flat)",
        "Heal player (2 tax/HP)",
        "Teleport player (50 tax flat)",
        "Slay NPC (1 tax/HP, min 10)",
        "\u2605 (100 tax)",
    ):
        assert old not in html, old
    for expr in (
        "GM_RULES.buff_cost_per_minute} tax/min",
        "GM_RULES.boss_cost_per_strength} tax/star",
        "GM_RULES.announce_cost} tax flat",
        "GM_RULES.heal_cost_per_hp} tax/HP",
        "GM_RULES.teleport_cost} tax flat",
        "GM_RULES.slay_min_cost",
        "n * GM_RULES.boss_cost_per_strength} tax",
    ):
        assert expr in html, expr
    print("DASHBOARD_MIRROR_OK")


def main():
    test_defaults_unchanged()
    test_tax_matches_old_copies()
    test_broker_fee_matches_old_copies()
    test_slot_price_matches_old_copies()
    test_merchant_value_matches_old_copy()
    test_gm_costs_match_old_expressions()
    test_market_book_matches_old_copies()
    test_commission_round_trip()
    test_dashboard_mirror_pinned()
    print("ECONOMY_RULES_OK")


if __name__ == "__main__":
    main()

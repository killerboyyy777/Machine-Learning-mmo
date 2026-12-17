"""Conservation ledger checks (#1570): every item unit and coin is accounted.

Run from the repo root:  python tests/test_conservation_ledger.py

Each scenario rebases the ledger on its own setup, runs one real server flow,
and asserts created - consumed - destroyed == held for items and gold. A
transfer miscounted as a mint, a missing store or an uncounted burn shows up
as drift instead of balancing silently.
"""

import asyncio
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)
import server as srv

SENT = []


class FakeWS:
    remote_address = ("127.0.0.1", 1234)


async def _send(player, payload):
    SENT.append(payload)


async def _noop(*args, **kwargs):
    return None


def setup():
    srv.send = _send
    srv.award_points_to_name = _noop
    srv.award_xp = _noop
    srv.broadcast_room = _noop
    srv.broadcast_gm = _noop
    srv.sync_room = _noop
    srv.mark_scores_dirty = lambda *a, **k: None
    srv.mark_market_dirty = lambda *a, **k: None
    srv.mark_freight_dirty = lambda *a, **k: None
    srv.mark_guilds_dirty = lambda *a, **k: None
    srv.mark_companions_dirty = lambda *a, **k: None
    srv.save_claims = lambda *a, **k: True


def mkplayer(name, pid, room="town_square"):
    pl = srv.Player(ws=FakeWS(), id=pid, name=name, logged_in=True)
    pl.room = room
    srv.players[pid] = pl
    srv.add_member(pl)
    return pl


def unplayer(pl):
    """Bank the session and remove it, the way a disconnect settles it."""
    srv._bank_carried(pl)
    pl.gold = 0
    pl.inventory = []
    srv.remove_member(pl)
    srv.players.pop(pl.id, None)


def assert_balanced(label):
    snap = srv._ledger_snapshot()
    assert snap["items"]["drift"] == 0, (label, snap["items"])
    assert snap["gold"]["drift"] == 0, (label, snap["gold"])
    print(f"{label}_OK")


def test_gather():
    player = mkplayer("LedgerGather", 96001)
    node = next(
        n for n in srv.gather_nodes.values() if n["item"] not in srv.FIGHTER_MATERIALS
    )
    player.room = node["room"]
    srv._ledger_rebase()
    asyncio.run(srv.cmd_gather(player, {"node": node["id"]}))
    assert player.inventory, "gather delivered nothing"
    assert_balanced("LEDGER_GATHER")
    unplayer(player)


def test_shop_round_trip():
    player = mkplayer("LedgerShop", 96002)
    room, merchant = next(
        (rid, m)
        for rid in srv.ROOMS
        if (m := srv.find_merchant_in_room(rid)) and m.get("shop")
    )
    player.room = room
    iid = next(iter(merchant["shop"]))
    player.gold = 1000
    srv._ledger_rebase()
    asyncio.run(srv.cmd_buy(player, {"item": iid}))
    asyncio.run(srv.cmd_sell(player, {"item": iid}))
    assert_balanced("LEDGER_SHOP")
    unplayer(player)


def test_craft_start_cancel_and_finish():
    player = mkplayer("LedgerCraft", 96003)
    entry = srv.get_score_entry(player.name)
    recipe = srv.RECIPES["arrows"]
    for iid, qty in recipe["inputs"].items():
        player.inventory.extend([iid] * (qty * 2))
    srv._ledger_rebase()
    asyncio.run(srv._cmd_craft_start(player, {"recipe": "arrows"}))
    job = entry["craft_jobs"][0]
    asyncio.run(srv._cmd_craft_cancel(player, {"id": job["id"]}))
    assert_balanced("LEDGER_CRAFT_CANCEL")
    asyncio.run(srv._cmd_craft_start(player, {"recipe": "arrows"}))
    job = entry["craft_jobs"][0]
    entry["craft_jobs"] = [j for j in entry["craft_jobs"] if j is not job]
    asyncio.run(srv._finish_craft_job(entry, job, 10**12))
    assert_balanced("LEDGER_CRAFT_FINISH")
    unplayer(player)


def test_pack_drop_take():
    player = mkplayer("LedgerPack", 96004)
    iid = next(iter(srv.ITEM_DEFS))
    player.inventory = [iid] * srv.INVENTORY_CAP
    player.equipped = player.armor = player.offhand = None
    srv._ledger_rebase()
    asyncio.run(srv.cmd_drop(player, {"item": iid, "amount": 1}))
    asyncio.run(srv.cmd_take(player, {"item": iid}))
    assert_balanced("LEDGER_PACK")
    unplayer(player)


def test_consumable_use():
    player = mkplayer("LedgerUse", 96005)
    consumable = next(
        iid
        for iid, row in srv.ITEM_DEFS.items()
        if row.get("type") == "consumable"
        and (row.get("heal_amount") or row.get("buff"))
    )
    player.inventory = [consumable]
    player.hp = 1
    srv._ledger_rebase()
    asyncio.run(srv.cmd_use(player, {"item": consumable}))
    assert_balanced("LEDGER_USE")
    unplayer(player)


def test_death_split():
    player = mkplayer("LedgerDeath", 96006)
    wild = next(rid for rid, row in srv.ROOMS.items() if row.get("wild"))
    player.room = wild
    player.gold = 100
    player.inventory = [next(iter(srv.ITEM_DEFS))] * 10
    player.equipped = player.armor = player.offhand = None
    srv._ledger_rebase()
    asyncio.run(srv.respawn_player(player))
    assert_balanced("LEDGER_DEATH")
    unplayer(player)


def test_quest_turn_in():
    player = mkplayer("LedgerQuest", 96007)
    quest = srv.QUESTS["remedy"]
    player.room = quest["room"]
    entry = srv.get_score_entry(player.name)
    srv._set_quest_active(entry, "remedy", True)
    for iid, qty in quest["inputs"].items():
        player.inventory.extend([iid] * qty)
    srv._ledger_rebase()
    asyncio.run(srv.cmd_quest(player, {"action": "turn_in", "quest": "remedy"}))
    assert_balanced("LEDGER_QUEST")
    unplayer(player)


def test_market_ask_round_trip():
    player = mkplayer("LedgerMarket", 96008, room="market")
    iid = next(iter(srv.ITEM_DEFS))
    player.inventory = [iid]
    srv._ledger_rebase()
    asyncio.run(srv.cmd_market_post(player, {"item": iid, "price": 3}))
    order = srv.market_orders[-1]
    asyncio.run(srv.cmd_market_cancel(player, {"id": order["id"]}))
    assert_balanced("LEDGER_MARKET_ASK")
    unplayer(player)


def test_market_fill():
    player = mkplayer("LedgerBuyer", 96009, room="market")
    seller = mkplayer("LedgerSeller", 96010, room="market")
    iid = next(iter(srv.ITEM_DEFS))
    seller.inventory = [iid]
    player.gold = 30
    srv._ledger_rebase()
    asyncio.run(srv.cmd_market_post(seller, {"item": iid, "price": 3}))
    order = srv.market_orders[-1]
    asyncio.run(srv.cmd_market_buy(player, {"id": order["id"]}))
    assert_balanced("LEDGER_MARKET_FILL")
    unplayer(seller)
    unplayer(player)


def test_bank_round_trip():
    player = mkplayer("LedgerBank", 96011, room="town_square")
    player.gold = 50
    srv._ledger_rebase()
    asyncio.run(srv.cmd_bank(player, {"action": "deposit", "gold": 20}))
    asyncio.run(srv.cmd_bank(player, {"action": "withdraw", "gold": 5}))
    assert_balanced("LEDGER_BANK")
    unplayer(player)


def test_bank_interest():
    player = mkplayer("LedgerInterest", 96012)
    entry = srv.get_score_entry(player.name)
    entry["gold_bank"] = 1000
    entry["bank_interest_ts"] = 0
    source = srv.BANK_INTEREST_SOURCE
    try:
        for mode in (0, 1):
            srv.BANK_INTEREST_SOURCE = mode
            srv.tax_treasury = srv.TREASURY_RESERVE
            srv._last_bank_interest_ts = 0
            entry["gold_bank"] = 1000
            entry["bank_interest_ts"] = 0
            srv._ledger_rebase()
            asyncio.run(srv.tick_bank_interest(now=10**9, force=True))
            assert entry["gold_bank"] > 1000, "interest paid nothing"
            assert_balanced(f"LEDGER_INTEREST_{mode}")
    finally:
        srv.BANK_INTEREST_SOURCE = source
        entry["gold_bank"] = 0
        entry["bank_interest_ts"] = 0
    unplayer(player)


def test_gm_item_reward():
    player = mkplayer("LedgerGm", 96013)
    target = mkplayer("LedgerGranted", 96014)
    srv.tax_treasury = 500.0
    iid = next(iter(srv.ITEM_DEFS))
    srv._ledger_rebase()
    asyncio.run(srv.cmd_gm_reward(player, {"item": iid, "player": target.name}))
    assert_balanced("LEDGER_GM_ITEM")
    unplayer(target)
    unplayer(player)


def test_companion_deed():
    player = mkplayer("LedgerCompanion", 96015)
    iid, _, _ = srv.COMPANION_ADOPT_DEEDS["wolf"]
    player.inventory = [iid]
    srv._ledger_rebase()
    asyncio.run(srv.cmd_companion(player, {"action": "adopt", "species": "wolf"}))
    assert_balanced("LEDGER_COMPANION")
    store = srv._companion_store(player.name)
    if store is not None:
        store["companions"] = []
    unplayer(player)


def test_guild_vault_round_trip():
    player = mkplayer("LedgerGuild", 96016)
    record = {
        "id": 9601,
        "name": "Ledger Guild",
        "vault_gold": 0,
        "vault_items": [],
        "members": {player.name.lower(): {"rank": "leader"}},
        "audit": [],
    }
    srv.GUILDS[9601] = record
    srv.GUILD_BY_MEMBER[player.name.lower()] = 9601
    iid = next(iter(srv.ITEM_DEFS))
    player.inventory = [iid]
    player.gold = 20
    srv._ledger_rebase()
    asyncio.run(srv._guild_vault_deposit_item(player, record, iid))
    asyncio.run(srv._guild_vault_withdraw_item(player, record, iid))
    asyncio.run(srv._guild_vault_deposit_gold(player, record, "5"))
    asyncio.run(srv._guild_vault_withdraw_gold(player, record, "5"))
    assert_balanced("LEDGER_GUILD_VAULT")
    srv.GUILDS.pop(9601, None)
    srv.GUILD_BY_MEMBER.pop(player.name.lower(), None)
    unplayer(player)


def test_freight_round_trip():
    player = mkplayer("LedgerPoster", 96017)
    hauler = mkplayer("LedgerHauler", 96018)
    destination = "market"
    iid = next(iter(srv.ITEM_DEFS))
    player.inventory = [iid]
    player.gold = 50
    hauler.gold = 50
    srv._ledger_rebase()
    asyncio.run(
        srv._freight_post(
            player,
            {"destination": destination, "fee": 5, "items": [iid], "bonus": 2},
        )
    )
    rec = list(srv.FREIGHT.values())[-1]
    hauler.room = rec["origin"]
    asyncio.run(srv._freight_accept(hauler, {"id": rec["id"]}))
    hauler.room = destination
    asyncio.run(srv._freight_deliver(hauler, {"id": rec["id"]}))
    player.room = destination
    asyncio.run(srv._freight_claim(player, {"id": rec["id"]}))
    assert_balanced("LEDGER_FREIGHT")
    unplayer(hauler)
    unplayer(player)


def test_treasury_sink():
    player = mkplayer("LedgerTreasury", 96020)
    player.gold = 10
    srv.tax_treasury = srv.TREASURY_RESERVE + 100.0
    srv._ledger_rebase()
    player.gold -= 10
    srv._treasury_credit(10.0)
    assert srv.tax_treasury == srv.TREASURY_RESERVE + 100.0, "reserve absorbed past cap"
    assert_balanced("LEDGER_TREASURY_SINK")
    unplayer(player)


def test_disconnect_banks():
    player = mkplayer("LedgerOffline", 96019)
    player.gold = 25
    player.inventory = [next(iter(srv.ITEM_DEFS))] * 3
    srv._ledger_rebase()
    srv._bank_carried(player)
    player.gold = 0
    player.inventory = []
    assert_balanced("LEDGER_DISCONNECT")
    srv.remove_member(player)
    srv.players.pop(player.id, None)


def test_craft_instant_full_pack():
    player = mkplayer("LedgerInstant", 96021)
    recipe = srv.RECIPES["arrows"]
    for iid, qty in recipe["inputs"].items():
        player.inventory.extend([iid] * qty)
    filler = next(iter(srv.ITEM_DEFS))
    while len(player.inventory) < srv.INVENTORY_CAP:
        player.inventory.append(filler)
    player.equipped = player.armor = player.offhand = None
    srv._ledger_rebase()
    asyncio.run(srv.cmd_craft(player, {"recipe": "arrows"}))
    assert srv.get_score_entry(player.name).get("craft_pending"), "overflow was lost"
    assert_balanced("LEDGER_CRAFT_INSTANT")
    unplayer(player)


def test_craft_partial_cancel():
    player = mkplayer("LedgerPartial", 96022)
    entry = srv.get_score_entry(player.name)
    recipe = srv.RECIPES["arrows"]
    for iid, qty in recipe["inputs"].items():
        player.inventory.extend([iid] * (qty * 2))
    srv._ledger_rebase()
    asyncio.run(srv._cmd_craft_start(player, {"recipe": "arrows"}))
    job = entry["craft_jobs"][0]
    job["started_at"] -= srv.NPC_TICK_SECONDS * max(1, job["ticks_total"] // 2)
    asyncio.run(srv._cmd_craft_cancel(player, {"id": job["id"]}))
    assert_balanced("LEDGER_CRAFT_PARTIAL")
    unplayer(player)


def main():
    setup()
    test_gather()
    test_shop_round_trip()
    test_craft_start_cancel_and_finish()
    test_craft_instant_full_pack()
    test_craft_partial_cancel()
    test_pack_drop_take()
    test_consumable_use()
    test_death_split()
    test_quest_turn_in()
    test_market_ask_round_trip()
    test_market_fill()
    test_bank_round_trip()
    test_bank_interest()
    test_gm_item_reward()
    test_companion_deed()
    test_guild_vault_round_trip()
    test_freight_round_trip()
    test_treasury_sink()
    test_disconnect_banks()
    print("CONSERVATION_LEDGER_OK")


if __name__ == "__main__":
    main()

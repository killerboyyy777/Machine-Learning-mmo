"""Conservation ledger checks (#1570): every item unit and coin is accounted.

Run from the repo root:  python tests/test_conservation_ledger.py

Each scenario rebases the ledger on its own setup, runs one real server flow,
and asserts created - consumed - destroyed == held for items and gold. A
transfer miscounted as a mint, a missing store or an uncounted burn shows up
as drift instead of balancing silently.
"""

import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile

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
    assert iid in player.inventory, "shop buy delivered nothing"
    asyncio.run(srv.cmd_sell(player, {"item": iid}))
    assert iid not in player.inventory, "shop sell kept the item"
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
    assert not entry["craft_jobs"], "cancelled job stayed in escrow"
    assert_balanced("LEDGER_CRAFT_CANCEL")
    asyncio.run(srv._cmd_craft_start(player, {"recipe": "arrows"}))
    job = entry["craft_jobs"][0]
    entry["craft_jobs"] = [j for j in entry["craft_jobs"] if j is not job]
    asyncio.run(srv._finish_craft_job(entry, job, 10**12))
    assert player.inventory.count(recipe["result"]) or entry.get(
        "craft_pending"
    ), "craft finish delivered nothing"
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
    assert consumable not in player.inventory, "consumable was not spent"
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
    assert player.gold < 100, "death kept the whole purse"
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
    assert not any(
        iid in player.inventory for iid in quest["inputs"]
    ), "quest inputs were not consumed"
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
    assert order not in srv.market_orders, "cancelled ask stayed on the book"
    entry = srv.get_score_entry(player.name)
    assert iid in player.inventory or iid in (
        entry.get("item_bank") or []
    ), "cancelled ask returned nothing"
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
    assert player.gold < 30, "buyer paid nothing"
    assert iid in player.inventory, "buyer received nothing"
    assert seller.gold > 0, "seller was not paid"
    assert_balanced("LEDGER_MARKET_FILL")
    unplayer(seller)
    unplayer(player)


def test_bank_round_trip():
    player = mkplayer("LedgerBank", 96011, room="town_square")
    player.gold = 50
    srv._ledger_rebase()
    asyncio.run(srv.cmd_bank(player, {"action": "deposit", "gold": 20}))
    asyncio.run(srv.cmd_bank(player, {"action": "withdraw", "gold": 5}))
    assert player.gold == 35 and srv.get_score_entry(player.name)["gold_bank"] == 15, (
        player.gold,
        srv.get_score_entry(player.name)["gold_bank"],
    )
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
    assert iid in target.inventory, "GM reward delivered nothing"
    assert_balanced("LEDGER_GM_ITEM")
    unplayer(target)
    unplayer(player)


def test_companion_deed():
    player = mkplayer("LedgerCompanion", 96015)
    iid, _, _ = srv.COMPANION_ADOPT_DEEDS["wolf"]
    player.inventory = [iid]
    srv._ledger_rebase()
    asyncio.run(srv.cmd_companion(player, {"action": "adopt", "species": "wolf"}))
    assert iid not in player.inventory, "deed was not spent"
    store = srv._companion_store(player.name)
    assert store and store.get("companions"), "companion was not stored"
    assert_balanced("LEDGER_COMPANION")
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
    assert record["vault_items"] == [] and record["vault_gold"] == 0, record
    assert iid in player.inventory and player.gold == 20, (
        player.inventory,
        player.gold,
    )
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
    hauler_before = hauler.gold
    asyncio.run(srv._freight_deliver(hauler, {"id": rec["id"]}))
    assert hauler.gold > hauler_before, "hauler was not paid"
    player.room = destination
    asyncio.run(srv._freight_claim(player, {"id": rec["id"]}))
    assert iid in player.inventory, "package did not return to the poster"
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
    entry = srv.get_score_entry(player.name)
    assert entry["gold_bank"] >= 25, entry["gold_bank"]
    assert len(entry.get("item_bank") or []) >= 3, entry.get("item_bank")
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


def test_craft_exchange_is_atomic_at_awaits():
    """A sample taken inside a craft send must still see zero drift."""
    player = mkplayer("LedgerAtomic", 96023)
    entry = srv.get_score_entry(player.name)
    recipe = srv.RECIPES["arrows"]
    for iid, qty in recipe["inputs"].items():
        player.inventory.extend([iid] * qty)
    asyncio.run(srv._cmd_craft_start(player, {"recipe": "arrows"}))
    job = entry["craft_jobs"][0]
    srv._ledger_rebase()
    entry["craft_jobs"] = [j for j in entry["craft_jobs"] if j is not job]
    drifts = []
    original = srv.send

    async def sampling_send(sample_player, payload):
        snap = srv._ledger_snapshot()
        drifts.append((snap["items"]["drift"], snap["gold"]["drift"]))

    srv.send = sampling_send
    try:
        asyncio.run(srv._finish_craft_job(entry, job, 10**12))
    finally:
        srv.send = original
    assert drifts, "no await was sampled"
    assert all(items == 0 and gold == 0 for items, gold in drifts), drifts
    print("LEDGER_ATOMIC_FINISH_OK")
    unplayer(player)


def test_pending_delivery_is_atomic_at_await():
    """Delivered units must leave craft_pending before the hint can suspend."""
    player = mkplayer("LedgerPending", 96024)
    entry = srv.get_score_entry(player.name)
    entry["quest_guard_active"] = True
    entry["craft_pending"] = [
        {
            "id": 1,
            "result": srv.QUEST_CHARM_RESULT,
            "qty": 2,
            "kind": "output",
            "gathered": 0,
        }
    ]
    srv._ledger_rebase()
    drifts = []
    original = srv.send

    async def sampling_send(sample_player, payload):
        # The hint sends inside the delivery loop: by then the delivered
        # units must already be out of craft_pending.
        assert entry["craft_pending"] == [], entry["craft_pending"]
        snap = srv._ledger_snapshot()
        drifts.append((snap["items"]["drift"], snap["gold"]["drift"]))

    srv.send = sampling_send
    try:
        asyncio.run(srv._deliver_craft_pending(player))
    finally:
        srv.send = original
    assert drifts, "no await was sampled"
    assert all(items == 0 and gold == 0 for items, gold in drifts), drifts
    assert entry["craft_pending"] == [], entry["craft_pending"]
    assert player.inventory.count(srv.QUEST_CHARM_RESULT) == 2, player.inventory
    assert entry["guard_charm_crafted"] is True, "the charm hint did not run"
    entry["quest_guard_active"] = False
    print("LEDGER_ATOMIC_PENDING_OK")
    unplayer(player)


def test_failed_claim_save_leaves_no_drift():
    player = mkplayer("LedgerClaim", 96025)
    record = {
        "id": 9602,
        "name": "Ledger Claim Guild",
        "vault_gold": 0,
        "vault_items": [],
        "members": {player.name.lower(): {"rank": "leader"}},
        "audit": [],
    }
    srv.GUILDS[9602] = record
    srv.GUILD_BY_MEMBER[player.name.lower()] = 9602
    player.room = "town_square"
    player.gold = 100
    direction = next(iter(srv.ROOMS[player.room]["exits"]))
    gold_before = player.gold
    # At the reserve every coin of the fee is sunk, so a rollback that leaves
    # the sink counted is exactly the permanent drift this pins.
    srv.tax_treasury = srv.TREASURY_RESERVE
    treasury_before = srv.tax_treasury
    original = srv.save_claims
    srv.save_claims = lambda *a, **k: False
    srv._ledger_rebase()
    try:
        asyncio.run(
            srv._claim_send(
                player,
                {
                    "kind": "route",
                    "subject": player.room,
                    "value": direction,
                    "worth": 50,
                },
            )
        )
    finally:
        srv.save_claims = original
        srv.GUILDS.pop(9602, None)
        srv.GUILD_BY_MEMBER.pop(player.name.lower(), None)
    assert player.gold == gold_before, (player.gold, gold_before)
    assert srv.tax_treasury == treasury_before, (srv.tax_treasury, treasury_before)
    assert_balanced("LEDGER_CLAIM_ROLLBACK")
    unplayer(player)


def test_oversized_gold_does_not_crash():
    """#2337: a huge saved coin field must not stop startup in _held_gold."""
    name = "LedgerHugeGold"
    entry = srv.get_score_entry(name)
    gid = max(srv.GUILDS, default=0) + 1
    record = srv.new_guild_record(gid, "HugeVault", "Founder", 1.0)
    record["vault_gold"] = 10**400
    srv.GUILDS[gid] = record
    entry["gold_bank"] = 10**400
    try:
        held = srv._held_gold()
        assert isinstance(held, float) and held > 0, held
        snap = srv._ledger_snapshot()
        assert isinstance(snap["gold"]["drift"], float), snap["gold"]
        # The clamp names the oversized total once instead of staying silent
        # (#2436).
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            srv._held_gold_warned = False
            srv._held_gold()
            srv._held_gold()
        text = out.getvalue()
        assert text.count("Warning: world held gold") == 1, text
    finally:
        srv.GUILDS.pop(gid, None)
        srv.SCORES.pop(name.lower(), None)
    # The loaders bound the same fields, so the value never reaches the sum.
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert "gold_bank" not in srv._normalize_score_entry({"gold_bank": 10**400})
        assert srv._normalize_guild_record(gid, record)["vault_gold"] == 0
    text = out.getvalue()
    assert "Warning: scores gold_bank" in text, text
    assert "Warning: guilds vault_gold" in text, text
    print("LEDGER_OVERSIZED_GOLD_OK")


def test_stranded_fill_claims_from_backup():
    """#2515: a corrupt marker must not drop claims a fill sidecar already paid."""
    fill = {
        "version": srv.MARKET_FILL_VERSION,
        "seq": 1000,
        "buyer": "LedgerFillBuyer",
        "seller": "LedgerFillSeller",
        "item": "sword",
        "price": 100000,
        "refund": 0,
        "order": None,
        "bid": None,
    }
    claims = srv._market_fill_claims(fill)
    fill["claims"] = claims
    good = {
        "version": srv.SCORES_VERSION,
        "scores": {
            fill["seller"]: {
                "gold_bank": 90000,
                "recovery_claims": [claims["seller"]],
            },
            fill["buyer"]: {"recovery_claims": [claims["delivered"]]},
        },
    }
    torn = {
        "version": srv.SCORES_VERSION,
        "scores": {
            fill["seller"]: {"gold_bank": 90000, "recovery_claims": "torn"},
        },
    }
    saved = {
        "scores_file": srv.SCORES_FILE,
        "market_file": srv.MARKET_FILE,
        "scores": dict(srv.SCORES),
        "applied": dict(srv._RECOVERY_APPLIED),
        "recovered": srv._SCORES_RECOVERED_FROM_BACKUP,
        "blocked": srv.SCORES_FILE_BLOCKED,
        "rotation": srv._last_scores_backup_rotation,
        "tax_collected": srv.tax_collected_lifetime,
        "tax_sunk": srv.tax_sunk_lifetime,
        "treasury": srv.tax_treasury,
        "purge": srv._MARKET_BACKUP_PURGE,
        "dirty": srv._scores_dirty,
    }
    try:
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "scores.json")
            srv.SCORES_FILE = db
            srv.MARKET_FILE = os.path.join(tmp, "market.json")
            sidecar = srv._market_fill_sidecar(claims["seller"])
            srv.SCORES.clear()
            srv.SCORES_FILE_BLOCKED = False
            srv._SCORES_RECOVERED_FROM_BACKUP = False
            srv._RECOVERY_APPLIED.clear()
            with open(db, "w", encoding="utf-8") as f:
                json.dump(torn, f)
            with open(db + ".1", "w", encoding="utf-8") as f:
                json.dump({"version": True, "scores": {}}, f)
            with open(db + ".2", "w", encoding="utf-8") as f:
                json.dump(good, f)
            with open(sidecar, "w", encoding="utf-8") as f:
                json.dump(fill, f)

            srv.SCORES = srv.load_scores()
            assert srv._recovery_claimed(
                srv.SCORES[fill["seller"].lower()], claims["seller"]
            )
            assert srv._recovery_claimed(
                srv.SCORES[fill["buyer"].lower()], claims["delivered"]
            )
            srv._ledger_rebase()
            srv._replay_market_fills()
            srv._recovery_after_scores_save()
            seller = srv.get_score_entry(fill["seller"])
            buyer = srv.get_score_entry(fill["buyer"])
            assert seller["gold_bank"] == 90000, seller["gold_bank"]
            assert buyer.get("item_bank", []) == [], buyer.get("item_bank")
            assert srv.tax_collected_lifetime == saved["tax_collected"]
            assert srv.tax_sunk_lifetime == saved["tax_sunk"]
            assert_balanced("LEDGER_STRANDED_FILL_IDEMPOTENT")
            assert srv.save_scores() is True
            assert not os.path.exists(sidecar), "sidecar survived a claims-bearing save"
    finally:
        srv.SCORES_FILE = saved["scores_file"]
        srv.MARKET_FILE = saved["market_file"]
        srv.SCORES.clear()
        srv.SCORES.update(saved["scores"])
        srv._RECOVERY_APPLIED.clear()
        srv._RECOVERY_APPLIED.update(saved["applied"])
        srv._SCORES_RECOVERED_FROM_BACKUP = saved["recovered"]
        srv.SCORES_FILE_BLOCKED = saved["blocked"]
        srv._last_scores_backup_rotation = saved["rotation"]
        srv.tax_collected_lifetime = saved["tax_collected"]
        srv.tax_sunk_lifetime = saved["tax_sunk"]
        srv.tax_treasury = saved["treasury"]
        srv._MARKET_BACKUP_PURGE = saved["purge"]
        srv._scores_dirty = saved["dirty"]


def main():
    setup()
    test_gather()
    test_shop_round_trip()
    test_craft_start_cancel_and_finish()
    test_craft_instant_full_pack()
    test_craft_partial_cancel()
    test_craft_exchange_is_atomic_at_awaits()
    test_pending_delivery_is_atomic_at_await()
    test_failed_claim_save_leaves_no_drift()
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
    test_oversized_gold_does_not_crash()
    test_freight_round_trip()
    test_treasury_sink()
    test_disconnect_banks()
    test_stranded_fill_claims_from_backup()
    print("CONSERVATION_LEDGER_OK")


if __name__ == "__main__":
    main()

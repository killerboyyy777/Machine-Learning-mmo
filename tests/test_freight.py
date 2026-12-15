"""Freight keeps gold and goods conserved (#503).

Run from the repo root:  python tests/test_freight.py

Custody transfers at pickup and the package drops where the hauler dies, so
the two things this suite proves are: gold only ever moves between the sender,
the hauler and escrow, and an item in a package is the same item the sender
took out of their pack -- it is never duplicated and never vanishes.
"""

import asyncio
import os
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
import server as srv  # noqa: E402

SENT = []


async def _send(player, payload):
    SENT.append(payload)


async def _noop(*args, **kwargs):
    return None


srv.send = _send
srv.broadcast_room = _noop
srv.sync_room = _noop

_ITEMS = sorted(srv.ITEM_DEFS)
ITEM, OTHER = _ITEMS[0], _ITEMS[1]
ORIGIN = "market"
DEST = "smithy"


def _player(name, room, gold, inventory=(), pid=900):
    return srv.Player(
        ws=None,
        id=pid,
        name=name,
        logged_in=True,
        hp=20,
        max_hp=20,
        room=room,
        gold=gold,
        inventory=list(inventory),
    )


def _reset():
    srv.FREIGHT.clear()
    srv._freight_station_at = 0.0
    for key in srv.FREIGHT_STATS:
        srv.FREIGHT_STATS[key] = 0
    SENT.clear()


def _run(player, **msg):
    asyncio.run(srv.cmd_freight(player, msg))


def _only_contract():
    assert len(srv.FREIGHT) == 1, srv.FREIGHT
    return next(iter(srv.FREIGHT.values()))


# --- post, accept, deliver: gold is conserved, goods reach the receiver -------

_reset()
sender = _player("Sender", ORIGIN, 100, [ITEM, OTHER], pid=901)
hauler = _player("Hauler", ORIGIN, 50, [], pid=902)

_run(sender, action="post", destination=DEST, fee=20, items=[ITEM])
rec = _only_contract()
deposit = rec["deposit"]
assert rec["state"] == "open"
assert sender.gold == 80, sender.gold
assert ITEM not in sender.inventory
assert rec["items"] == [ITEM]
print("POST_TAKES_GOODS_OK")

_run(hauler, action="accept", id=rec["id"], contract_id=rec["id"])
assert rec["state"] == "carried"
assert hauler.gold == 50 - deposit, hauler.gold
assert rec["hauler"] == "hauler"
print("ACCEPT_TAKES_DEPOSIT_OK", deposit)

# A second hauler cannot take a contract that is already carried.
thief = _player("Thief", ORIGIN, 50, [], pid=903)
_run(thief, action="accept", id=rec["id"])
assert rec["hauler"] == "hauler", rec["hauler"]
print("NO_DOUBLE_ACCEPT_OK")

hauler.room = DEST
_run(hauler, action="deliver", id=rec["id"])
assert rec["state"] == "delivered", rec["state"]
assert hauler.gold == 50 + 20, hauler.gold
assert sender.gold == 80
assert sender.gold + hauler.gold == 150
print("DELIVER_PAYS_FEE_OK")

# The receiver claims the goods; the sender's gold never came back.
sender.room = DEST
_run(sender, action="claim", id=rec["id"])
assert ITEM in sender.inventory, sender.inventory
assert rec["id"] not in srv.FREIGHT
print("CLAIM_RETURNS_GOODS_OK")

# --- cancel before pickup returns everything ---------------------------------

_reset()
sender = _player("Sender", ORIGIN, 100, [ITEM], pid=901)
_run(sender, action="post", destination=DEST, fee=15, items=[ITEM])
rec = _only_contract()
_run(sender, action="cancel", id=rec["id"])
assert sender.gold == 100, sender.gold
assert ITEM in sender.inventory
assert rec["id"] not in srv.FREIGHT
print("CANCEL_RETURNS_ALL_OK")

# --- a hauler death drops the package and refunds the poster -----------------

_reset()
sender = _player("Sender", ORIGIN, 100, [ITEM], pid=901)
hauler = _player("Hauler", ORIGIN, 50, [], pid=902)
srv.players["Hauler"] = hauler
_run(sender, action="post", destination=DEST, fee=20, items=[ITEM])
rec = _only_contract()
_run(hauler, action="accept", id=rec["id"])
before = sum(1 for iid in srv._ground_items("deep_forest") if iid == ITEM)

srv._freight_release_on_death(hauler, "deep_forest")
after = sum(1 for iid in srv._ground_items("deep_forest") if iid == ITEM)
assert after == before + 1, (before, after)
assert rec["state"] == "lost"
assert rec["refund"] == 20 + rec["deposit"], rec["refund"]
assert "items" not in rec or not rec["items"]
print("DEATH_DROPS_PACKAGE_OK")

gold_before = sender.gold
_run(sender, action="claim", id=rec["id"])
assert sender.gold == gold_before + 20 + deposit, sender.gold
srv._remove_ground("deep_forest", ITEM)
srv.players.pop("Hauler", None)
print("LOSS_REFUNDS_POSTER_OK")

# --- a station consigns stock it already holds -------------------------------

_reset()
srv._add_ground(ORIGIN, ITEM)
srv._add_ground(ORIGIN, OTHER)
srv.tick_station_freight(time.time())
station = _only_contract()
assert station["poster_kind"] == "station", station
assert station["origin"] in srv.FREIGHT_STATION_ROOMS, station["origin"]
assert station["destination"] != station["origin"]
assert len(station["items"]) >= 1

hauler = _player("Hauler", station["origin"], 100, [], pid=902)
srv.players["Hauler"] = hauler
_run(hauler, action="accept", id=station["id"])
hauler.room = station["destination"]
gold_before = hauler.gold
units = len(station["items"])
_run(hauler, action="deliver", id=station["id"])
assert station["state"] == "delivered"
assert hauler.gold == 100 + station["fee"], hauler.gold
landed = sum(1 for iid in srv._ground_items(station["destination"]) if iid)
assert landed >= units, (landed, units)
print("STATION_CONSIGNMENT_DELIVERS_OK", station["fee"])

for iid in list(srv._ground_items(station["destination"])):
    srv._remove_ground(station["destination"], iid)
srv.players.pop("Hauler", None)

# --- a carried station contract takes no deposit, so a restart cannot eat it --
# Station rows that still hold units are ground stock and are never saved
# (#1400): a deposit taken at accept would die with the row (#1528).
_reset()
srv._add_ground(ORIGIN, ITEM)
srv.tick_station_freight(time.time())
station = _only_contract()
hauler = _player("Hauler", station["origin"], 100, [], pid=902)
srv.players["Hauler"] = hauler
_run(hauler, action="accept", id=station["id"])
assert station["state"] == "carried", station["state"]
assert station["deposit"] == 0, station["deposit"]
assert hauler.gold == 100, hauler.gold
saved = srv._freight_payload()
assert all(row["id"] != station["id"] for row in saved["contracts"]), saved
srv.players.pop("Hauler", None)
print("STATION_NO_DEPOSIT_OK")

# --- refusal paths -----------------------------------------------------------

_reset()
sender = _player("Sender", ORIGIN, 100, [ITEM], pid=901)
_run(sender, action="post", destination=DEST, fee=20, items=[ITEM])
rec = _only_contract()
_run(sender, action="accept", id=rec["id"])
assert rec["state"] == "open"
print("OWN_CONTRACT_REFUSED_OK")

far = _player("Far", "tannery", 100, [], pid=904)
_run(far, action="accept", id=rec["id"])
assert rec["state"] == "open"
print("WRONG_ROOM_REFUSED_OK")

poor = _player("Poor", ORIGIN, 0, [], pid=905)
_run(poor, action="post", destination=DEST, fee=5, items=[OTHER])
assert len(srv.FREIGHT) == 1
print("NO_GOLD_REFUSED_OK")

# --- the rush bonus returns on every terminal path where it was not earned --
# #713: fee+bonus are escrowed up front, but open expiry, carried expiry and
# hauler death all used to refund only the fee (and deposit), silently keeping
# the bonus. Each case posts WITH a bonus and checks the poster's own gold.

_reset()
sender = _player("Sender", ORIGIN, 100, [ITEM], pid=901)
_run(
    sender,
    action="post",
    destination=DEST,
    fee=20,
    bonus=5,
    bonus_seconds=1,
    items=[ITEM],
)
rec = _only_contract()
assert rec["bonus"] == 5, rec
assert sender.gold == 100 - 20 - 5, sender.gold
now = rec["expires_at"] + 1
srv._freight_station_at = now  # keep station consignments out of this probe
srv.prune_freight(now)
assert rec["state"] == "expired", rec["state"]
assert rec["refund"] == 20 + 5, rec["refund"]
gold_before = sender.gold
_run(sender, action="claim", id=rec["id"])
assert sender.gold == gold_before + 25, sender.gold
print("OPEN_EXPIRY_RETURNS_BONUS_OK")

_reset()
sender = _player("Sender", ORIGIN, 100, [ITEM], pid=901)
hauler = _player("Hauler", ORIGIN, 50, [], pid=902)
srv.players["Hauler"] = hauler
_run(
    sender,
    action="post",
    destination=DEST,
    fee=20,
    bonus=5,
    bonus_seconds=1,
    items=[ITEM],
)
rec = _only_contract()
_run(hauler, action="accept", id=rec["id"])
deposit = rec["deposit"]
now = rec["expires_at"] + 1
srv._freight_station_at = now
srv.prune_freight(now)
assert rec["state"] == "lost", rec["state"]
assert rec["refund"] == 20 + deposit + 5, rec["refund"]
gold_before = sender.gold
_run(sender, action="claim", id=rec["id"])
assert sender.gold == gold_before + 25 + deposit, sender.gold
for iid in list(srv._ground_items(hauler.room)):
    srv._remove_ground(hauler.room, iid)
srv.players.pop("Hauler", None)
print("CARRIED_EXPIRY_RETURNS_BONUS_OK")

_reset()
sender = _player("Sender", ORIGIN, 100, [ITEM], pid=901)
hauler = _player("Hauler", ORIGIN, 50, [], pid=902)
srv.players["Hauler"] = hauler
_run(
    sender,
    action="post",
    destination=DEST,
    fee=20,
    bonus=5,
    bonus_seconds=1,
    items=[ITEM],
)
rec = _only_contract()
_run(hauler, action="accept", id=rec["id"])
deposit = rec["deposit"]
srv._freight_release_on_death(hauler, "deep_forest")
assert rec["state"] == "lost", rec["state"]
assert rec["refund"] == 20 + deposit + 5, rec["refund"]
gold_before = sender.gold
_run(sender, action="claim", id=rec["id"])
assert sender.gold == gold_before + 25 + deposit, sender.gold
srv._remove_ground("deep_forest", ITEM)
srv.players.pop("Hauler", None)
print("DEATH_RETURNS_BONUS_OK")

# --- #905: a late bonus refund on a delivered row is flushed exactly once -----

_reset()
sender = _player("LateSender", ORIGIN, 100, [ITEM], pid=906)
hauler = _player("LateHauler", ORIGIN, 50, [], pid=907)
_run(
    sender,
    action="post",
    destination=DEST,
    fee=20,
    bonus=5,
    bonus_seconds=1,
    items=[ITEM],
)
rec = _only_contract()
_run(hauler, action="accept", id=rec["id"])
rec["bonus_until"] = time.time() - 1  # delivered after the rush window closed
hauler.room = DEST
_run(hauler, action="deliver", id=rec["id"])
assert rec["state"] == "delivered", rec["state"]
assert rec["refund"] == 5, rec["refund"]
assert sender.gold == 100 - 20 - 5, sender.gold
gold_before = sender.gold
assert srv._freight_flush_refunds(sender) == 5
assert sender.gold == gold_before + 5, sender.gold
assert rec["refund"] == 0, rec["refund"]
assert srv._freight_flush_refunds(sender) == 0
sender.room = DEST
_run(sender, action="claim", id=rec["id"])
assert sender.gold == gold_before + 5, sender.gold  # claim pays nothing twice
print("LATE_DELIVERY_REFUND_FLUSH_OK")

# --- #905: retention pays an unclaimed delivered refund before deleting -------

_reset()
sender = _player("RetentionSender", ORIGIN, 100, [ITEM], pid=908)
hauler = _player("RetentionHauler", ORIGIN, 50, [], pid=909)
srv.add_member(sender)  # an online poster is paid directly, not banked
_run(
    sender,
    action="post",
    destination=DEST,
    fee=20,
    bonus=5,
    bonus_seconds=1,
    items=[ITEM],
)
rec = _only_contract()
_run(hauler, action="accept", id=rec["id"])
rec["bonus_until"] = time.time() - 1
hauler.room = DEST
_run(hauler, action="deliver", id=rec["id"])
assert rec["refund"] == 5, rec["refund"]
now = rec["delivered_at"] + srv.FREIGHT_DELIVERED_RETENTION_SECONDS + 1
srv._freight_station_at = now  # keep station consignments out of this probe
gold_before = sender.gold
srv.prune_freight(now)
assert rec["id"] not in srv.FREIGHT, srv.FREIGHT
assert sender.gold == gold_before + 5, sender.gold
assert srv._freight_flush_refunds(sender) == 0  # already settled, never paid twice
for iid in list(srv._ground_items(DEST)):
    srv._remove_ground(DEST, iid)
srv.remove_member(sender)
print("PRUNE_PAYS_DELIVERED_REFUND_OK")

# --- #907: station freight never leaves a collectable death refund -----------

_reset()
srv._add_ground(ORIGIN, ITEM)
srv._add_ground(ORIGIN, OTHER)
srv.tick_station_freight(10000.0)
station = _only_contract()
assert station["poster_kind"] == "station", station
# The fake 10000.0 station clock is historical; give this contract a live
# deadline so the expiry guard from #906 does not reject the hauler.
station["expires_at"] = time.time() + 60
hauler = _player("StationHauler", station["origin"], 100, [], pid=910)
srv.players["StationHauler"] = hauler
_run(hauler, action="accept", id=station["id"])
srv._freight_release_on_death(hauler, "deep_forest")
assert station["state"] == "lost", station["state"]
assert station["refund"] == 0, station["refund"]
station["refund"] = 50  # even a stray station refund is not a player's to take
namesake = _player(station["poster"], ORIGIN, 500, [], pid=911)
gold_before = namesake.gold
_run(namesake, action="list")
assert namesake.gold == gold_before, namesake.gold
assert station["refund"] == 50, station["refund"]
for iid in list(srv._ground_items("deep_forest")):
    srv._remove_ground("deep_forest", iid)
srv.players.pop("StationHauler", None)
print("STATION_DEATH_NO_REFUND_OK")

# --- #1024: a station's namesake cannot cancel or claim its freight -----------

_reset()
for rid in srv.FREIGHT_STATION_ROOMS:
    for iid in list(srv._ground_items(rid)):
        srv._remove_ground(rid, iid)
srv._add_ground(ORIGIN, ITEM)
srv._add_ground(ORIGIN, OTHER)
srv.tick_station_freight(time.time())
station = _only_contract()
assert station["poster_kind"] == "station", station
namesake = _player(station["poster"], ORIGIN, 500, [], pid=912)
goods = list(station["items"])
gold0 = namesake.gold
SENT.clear()
_run(namesake, action="cancel", id=station["id"])
assert station["id"] in srv.FREIGHT, srv.FREIGHT
assert station["state"] == "open", station["state"]
assert station["items"] == goods, station["items"]
assert namesake.gold == gold0 and not namesake.inventory, namesake.gold
assert any(
    m.get("type") == "error" and "station freight" in m.get("text", "").lower()
    for m in SENT
), SENT
print("STATION_NAMESAKE_CANCEL_REFUSED_OK")

station["state"] = "expired"  # without the kind guard, claim would pay out here
SENT.clear()
_run(namesake, action="claim", id=station["id"])
assert station["id"] in srv.FREIGHT, srv.FREIGHT
assert namesake.gold == gold0 and not namesake.inventory, namesake.gold
assert any(
    m.get("type") == "error" and "station freight" in m.get("text", "").lower()
    for m in SENT
), SENT
print("STATION_NAMESAKE_CLAIM_REFUSED_OK")

# Positive control: the same name on a player contract can still be cancelled.
_reset()
real = _player(station["poster"], ORIGIN, 100, [ITEM], pid=913)
_run(real, action="post", destination=DEST, fee=15, items=[ITEM])
rec = _only_contract()
assert rec["poster_kind"] == "player", rec
_run(real, action="cancel", id=rec["id"])
assert rec["id"] not in srv.FREIGHT, srv.FREIGHT
assert ITEM in real.inventory, real.inventory
assert real.gold == 100, real.gold
print("PLAYER_NAMESAKE_CANCEL_OK")

# --- #1717: an expired carried contract goes to the real hauler, not a namesake
_reset()
poster = _player("Poster", ORIGIN, 100, [ITEM], pid=914)
lookalike = _player("Malice", ORIGIN, 50, [], pid=915)
hauler = _player("Alice", ORIGIN, 50, [], pid=916)
for p in (poster, lookalike, hauler):
    srv.players[p.id] = p
    srv.add_member(p)
try:
    _run(poster, action="post", destination=DEST, fee=10, items=[ITEM])
    rec = _only_contract()
    _run(hauler, action="accept", id=rec["id"])
    assert rec["state"] == "carried", rec["state"]
    hauler.room = DEST
    for rid in (ORIGIN, DEST):
        for iid in list(srv._ground_items(rid)):
            srv._remove_ground(rid, iid)
    rec["expires_at"] = time.time() - 1
    srv._freight_station_at = time.time()
    srv.prune_freight(time.time())
    assert rec["state"] == "lost", rec["state"]
    assert ITEM not in srv._ground_items(ORIGIN), srv._ground_items(ORIGIN)
    assert ITEM in srv._ground_items(DEST), srv._ground_items(DEST)
finally:
    for p in (poster, lookalike, hauler):
        srv.remove_member(p)
        srv.players.pop(p.id, None)
print("CARRIED_EXPIRY_EXACT_HAULER_OK")

# --- expired contracts are refused until the prune settles them ---------------
# #906: accept and deliver checked only state, so a contract past its expiry
# could still be acted on during the prune window.

_reset()
sender = _player("Sender", ORIGIN, 100, [ITEM], pid=901)
hauler = _player("Hauler", ORIGIN, 50, [], pid=902)
_run(sender, action="post", destination=DEST, fee=20, items=[ITEM])
rec = _only_contract()
rec["expires_at"] = time.time() - 1
_run(hauler, action="accept", id=rec["id"])
assert rec["state"] == "open", rec["state"]
assert rec["hauler"] is None, rec["hauler"]
assert hauler.gold == 50, hauler.gold
print("EXPIRED_ACCEPT_REFUSED_OK")

srv._freight_station_at = time.time()
srv.prune_freight(time.time())
assert rec["state"] == "expired", rec["state"]
assert rec["refund"] == 20, rec["refund"]
print("EXPIRED_ACCEPT_PRUNE_SETTLES_OK")

_reset()
sender = _player("Sender", ORIGIN, 100, [ITEM], pid=901)
hauler = _player("Hauler", ORIGIN, 50, [], pid=902)
srv.players["Hauler"] = hauler
_run(sender, action="post", destination=DEST, fee=20, items=[ITEM])
rec = _only_contract()
_run(hauler, action="accept", id=rec["id"])
deposit = rec["deposit"]
assert hauler.gold == 50 - deposit, hauler.gold
hauler.room = DEST
rec["expires_at"] = time.time() - 1
_run(hauler, action="deliver", id=rec["id"])
assert rec["state"] == "carried", rec["state"]
assert hauler.gold == 50 - deposit, hauler.gold
print("EXPIRED_DELIVER_REFUSED_OK")

srv._freight_station_at = time.time()
srv.prune_freight(time.time())
assert rec["state"] == "lost", rec["state"]
assert rec["refund"] == 20 + deposit, rec["refund"]
for iid in list(srv._ground_items(hauler.room)):
    srv._remove_ground(hauler.room, iid)
srv.players.pop("Hauler", None)
print("EXPIRED_DELIVER_PRUNE_SETTLES_OK")

# --- #1062: a genuine loss carries harvest credit to the floor pickup --------

LOST_IID = "iron_ore"
DISCOUNT = srv.merchant_sell_value(LOST_IID, gathered=True)
RETAIL = srv.merchant_sell_value(LOST_IID)


def _lost_credits(name):
    entry = srv.get_score_entry(name)
    return int(entry.get("gathered_units", {}).get(LOST_IID, 0) or 0)


def _lose_on_death(rec, hauler):
    srv._freight_release_on_death(hauler, "deep_forest")
    return "deep_forest"


def _lose_on_carried_expiry(rec, hauler):
    now = rec["expires_at"] + 1
    srv._freight_station_at = now
    srv.prune_freight(now)
    return hauler.room


def _lost_freight_buyback(label, lose):
    assert DISCOUNT < RETAIL, (DISCOUNT, RETAIL)
    _reset()
    node = srv.gather_nodes["iron_ore_node"]
    node_saved = (
        node["min_yield"],
        node["max_yield"],
        node["available"],
        node["respawn_at"],
    )
    rooms = ("market", "deep_forest")
    floors_saved = {rid: list(srv.room_items[rid]) for rid in rooms}
    stamps_saved = {rid: dict(srv.ground_added_at[rid]) for rid in rooms}
    poster = _player("LostPoster", "smithy", 20, [], pid=920)
    hauler = _player("LostHauler", "market", 10, [], pid=921)
    picker = _player("LostPicker", "market", 0, [], pid=922)
    for p in (poster, hauler, picker):
        srv.players[p.id] = p
        srv.add_member(p)
    try:
        node["min_yield"] = node["max_yield"] = 1
        node["available"] = True
        node["respawn_at"] = None
        asyncio.run(srv.cmd_gather(poster, {"node": LOST_IID}))
        assert poster.inventory == [LOST_IID], poster.inventory
        assert _lost_credits(poster.name) == 1, _lost_credits(poster.name)

        poster.room = "market"
        for rid in rooms:
            srv.room_items[rid] = []
            srv.ground_added_at[rid] = {}
        asyncio.run(
            srv.cmd_freight(
                poster,
                {
                    "action": "post",
                    "destination": "smithy",
                    "fee": 10,
                    "items": [LOST_IID],
                },
            )
        )
        rec = _only_contract()
        assert rec["gathered_items"] == [LOST_IID], rec
        assert _lost_credits(poster.name) == 0, _lost_credits(poster.name)
        asyncio.run(srv.cmd_freight(hauler, {"action": "accept", "id": rec["id"]}))

        drop_room = lose(rec, hauler)
        assert rec["state"] == "lost", rec["state"]
        assert rec["items"] == [], rec["items"]
        assert rec["gathered_items"] == [LOST_IID], rec
        assert srv._ground_items(drop_room).count(LOST_IID) == 1, srv._ground_items(
            drop_room
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "freight.json")
            assert srv.save_freight(path)
            loaded = srv.load_freight(path)
            loaded_gathered = loaded[rec["id"]]["gathered_items"]

        asyncio.run(srv.cmd_freight(poster, {"action": "claim", "id": rec["id"]}))
        assert poster.inventory == [], poster.inventory
        assert _lost_credits(poster.name) == 0, _lost_credits(poster.name)

        picker.room = drop_room
        asyncio.run(srv.cmd_take(picker, {"item": LOST_IID}))
        assert picker.inventory == [LOST_IID], picker.inventory

        picker.room = "market"
        gold_before = picker.gold
        asyncio.run(srv.cmd_sell(picker, {"item": LOST_IID}))
        assert picker.gold == gold_before + DISCOUNT, (
            picker.gold,
            gold_before,
            DISCOUNT,
        )
        assert loaded_gathered == [LOST_IID], loaded_gathered
        assert _lost_credits(picker.name) == 0, _lost_credits(picker.name)
        print(f"LOST_FREIGHT_BUYBACK_{label.upper()}_OK")
    finally:
        for p in (poster, hauler, picker):
            srv.remove_member(p)
            srv.players.pop(p.id, None)
            srv.SCORES.pop(p.name.lower(), None)
            srv.name_owners.pop(p.name.lower(), None)
        for rid in rooms:
            srv.room_items[rid] = floors_saved[rid]
            srv.ground_added_at[rid] = stamps_saved[rid]
        (
            node["min_yield"],
            node["max_yield"],
            node["available"],
            node["respawn_at"],
        ) = node_saved


_lost_freight_buyback("death", _lose_on_death)
_lost_freight_buyback("carried_expiry", _lose_on_carried_expiry)

# --- #1066: station freight carries a floor mark through to the receiver ----


def _station_freight_mark(label, deliver):
    assert DISCOUNT < RETAIL, (DISCOUNT, RETAIL)
    _reset()
    rooms = ("smithy", "market")
    station_saved = srv.FREIGHT_STATION_ROOMS
    rooms_saved = {rid: list(srv.room_items[rid]) for rid in rooms}
    stamps_saved = {rid: dict(srv.ground_added_at[rid]) for rid in rooms}
    marks_saved = {rid: srv.ground_gathered.get(rid) for rid in rooms}
    mark_list = isinstance(srv.ground_gathered["market"], list)
    origin_seed = list(srv.WORLD["room_items"].get(rooms[0], ()))
    seed_count = origin_seed.count(LOST_IID)
    assert seed_count >= 1, origin_seed
    hauler = _player("StationHauler", rooms[0], 50, [], pid=923)
    picker = _player("StationPicker", rooms[0], 0, [], pid=924)
    for p in (hauler, picker):
        srv.players[p.id] = p
        srv.add_member(p)
    try:
        srv.FREIGHT_STATION_ROOMS = rooms
        for rid in rooms:
            srv.ground_added_at[rid] = {}
        srv.room_items[rooms[0]] = list(origin_seed)
        srv.ground_gathered[rooms[0]] = [] if mark_list else {}
        srv.room_items[rooms[1]] = []
        srv.ground_gathered[rooms[1]] = [] if mark_list else {}
        srv._freight_drop_package(rooms[0], [LOST_IID], [LOST_IID])
        assert srv._ground_items(rooms[0]).count(LOST_IID) == seed_count + 1
        srv.tick_station_freight(time.time())
        rec = _only_contract()
        assert rec["gathered_items"] == [LOST_IID], rec
        if deliver:
            _run(hauler, action="accept", id=rec["id"])
            assert rec["state"] == "carried", rec["state"]
            hauler.room = rooms[1]
            _run(hauler, action="deliver", id=rec["id"])
            drop_room = rooms[1]
        else:
            now = rec["expires_at"] + 1
            srv._freight_station_at = now
            srv.prune_freight(now)
            drop_room = rooms[0]
        assert srv._ground_items(drop_room).count(LOST_IID) == seed_count + 1
        picker.room = drop_room
        asyncio.run(srv.cmd_take(picker, {"item": LOST_IID}))
        assert picker.inventory == [LOST_IID], picker.inventory
        picker.room = "market"
        gold_before = picker.gold
        asyncio.run(srv.cmd_sell(picker, {"item": LOST_IID}))
        assert picker.gold == gold_before + DISCOUNT, (
            picker.gold,
            gold_before,
            DISCOUNT,
        )
        print(f"STATION_FREIGHT_MARK_{label.upper()}_OK")
    finally:
        for p in (hauler, picker):
            srv.remove_member(p)
            srv.players.pop(p.id, None)
            srv.SCORES.pop(p.name.lower(), None)
            srv.name_owners.pop(p.name.lower(), None)
        for rid in rooms:
            srv.room_items[rid] = rooms_saved[rid]
            srv.ground_added_at[rid] = stamps_saved[rid]
            if marks_saved[rid] is None:
                srv.ground_gathered.pop(rid, None)
            else:
                srv.ground_gathered[rid] = marks_saved[rid]
        srv.FREIGHT_STATION_ROOMS = station_saved
        _reset()


def _terminal_rows_are_pruned():
    # #1174: a settled row must not occupy a board slot or survive a reload.
    saved = dict(srv.FREIGHT)
    try:
        srv.FREIGHT.clear()
        rec = {
            "id": 900001,
            "state": "expired",
            "poster": "Station",
            "poster_kind": "station",
            "origin": ORIGIN,
            "destination": DEST,
            "items": [],
            "gathered_items": [],
            "refund": 0,
        }
        srv.FREIGHT[rec["id"]] = rec
        srv.prune_freight(now=time.time() + 10**7)
        assert rec["id"] not in srv.FREIGHT
        assert srv._normalize_freight_record(rec) is None
        print("FREIGHT_TERMINAL_PRUNE_OK")
    finally:
        srv.FREIGHT.clear()
        srv.FREIGHT.update(saved)


_station_freight_mark("delivery", True)
_station_freight_mark("expiry", False)
_terminal_rows_are_pruned()

# --- #1401: gathered markers reserve credits instead of marking every unit ---


def _gathered_marker_reserved():
    _reset()
    poster = _player("MarkPoster", ORIGIN, 100, [ITEM, ITEM, ITEM], pid=925)
    srv.players[poster.id] = poster
    srv.add_member(poster)
    entry = srv.get_score_entry(poster.name)
    credits_saved = dict(entry.get("gathered_units") or {})
    try:
        entry["gathered_units"] = {ITEM: 1}
        _run(poster, action="post", destination=DEST, fee=10, items=[ITEM, ITEM, ITEM])
        rec = _only_contract()
        assert rec["gathered_items"] == [ITEM], rec["gathered_items"]
        _run(poster, action="cancel", id=rec["id"])
        assert entry["gathered_units"].get(ITEM, 0) == 1, entry["gathered_units"]
        print("FREIGHT_GATHERED_MARK_RESERVED_OK")
    finally:
        entry["gathered_units"] = credits_saved
        srv.remove_member(poster)
        srv.players.pop(poster.id, None)
        srv.SCORES.pop(poster.name.lower(), None)
        srv.name_owners.pop(poster.name.lower(), None)
        _reset()


# --- #1593: the reader keeps the newest rows, like the writer -------------


def _loader_keeps_newest_rows():
    saved = (
        dict(srv.FREIGHT),
        dict(srv.FREIGHT_STATS),
        srv._freight_counter,
        srv._freight_dirty,
    )
    _reset()
    try:
        sender = _player("TrimSender", ORIGIN, 100, [ITEM], pid=926)
        srv.players[sender.id] = sender
        _run(sender, action="post", destination=DEST, fee=10, items=[ITEM])
        template = srv._freight_payload()["contracts"][0]
        cap = srv.FREIGHT_MAX_CONTRACTS
        rows = [dict(template, id=row_id) for row_id in range(1, cap + 2)]
        loaded, recovery = srv._decode_freight({"contracts": rows}, "trim-test", None)
        # The trimmed row still holds escrow, so it is journaled rather than
        # silently discarded (#1713); the payload keeps the newest rows.
        assert isinstance(recovery, srv.durable_state.Recovery), recovery
        assert len(loaded) == cap, len(loaded)
        assert 1 not in loaded, min(loaded)  # the oldest row is trimmed
        assert cap + 1 in loaded, loaded.get(cap + 1)  # the newest row stays
        print("FREIGHT_LOAD_TRIM_OK")
    finally:
        srv.players.pop(926, None)
        srv.SCORES.pop("trimsender", None)
        srv.name_owners.pop("trimsender", None)
        freight, stats, counter, dirty = saved
        srv.FREIGHT.clear()
        srv.FREIGHT.update(freight)
        srv.FREIGHT_STATS.clear()
        srv.FREIGHT_STATS.update(stats)
        srv._freight_counter = counter
        srv._freight_dirty = dirty


def _recovery_keeps_large_escrow():
    # #1964: a fee up to FREIGHT_MAX_GOLD is legitimate and must be refunded.
    for fee in (999, 1000, 1001, 5000):
        row = {
            "fee": fee,
            "deposit": max(1, fee * srv.FREIGHT_DEPOSIT_PCT // 100),
            "bonus": 0,
            "refund": 0,
        }
        money = srv._freight_recovery_money(row)
        assert money["fee"] == fee, (fee, money)
        assert money["deposit"] == row["deposit"], (fee, money)
    # A lost contract refunds fee + deposit + bonus, past one field's bound.
    rich = {"fee": 100000, "deposit": 25000, "bonus": 100000, "refund": 225000}
    money = srv._freight_recovery_money(rich)
    assert money["refund"] == 225000, money
    # A row whose deposit does not match its fee still recovers nothing.
    assert srv._freight_recovery_money({"fee": 5000, "deposit": 1}) == {
        "fee": 0,
        "deposit": 0,
        "bonus": 0,
        "refund": 0,
    }
    # A non-numeric refund is untrusted but still yields every key, or
    # _recover_freight_row would raise KeyError on a terminal row.
    for forged in (None, "forged", True, 10**400):
        money = srv._freight_recovery_money(
            {"fee": 20, "deposit": 5, "bonus": 0, "refund": forged}
        )
        assert set(money) == {"fee", "deposit", "bonus", "refund"}, (forged, money)
        if forged == 10**400:
            assert money["fee"] == 20 and money["refund"] == 25, money
        else:
            assert money["fee"] == 0, (forged, money)
    print("FREIGHT_RECOVERY_ESCROW_OK")


_gathered_marker_reserved()
_loader_keeps_newest_rows()
_recovery_keeps_large_escrow()

print("FREIGHT_CONSERVATION_OK")

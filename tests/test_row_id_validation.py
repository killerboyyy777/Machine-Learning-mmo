"""Row IDs are ints, never bools or truncated floats (#2316).

Run from the repo root:  python tests/test_row_id_validation.py

A float ID truncates and a bool becomes 0 or 1, so a malformed request used
to act on a different order, contract or guild transfer. Each handler gets
1.9 and True for row #1 and must leave that row untouched.
"""

import asyncio
import itertools
import os
import sys
import time

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

import server as srv

INBOX = []
ITEM = sorted(srv.ITEM_DEFS)[0]


class FakeWS:
    remote_address = ("127.0.0.1", 1)


async def fake_send(player, payload):
    INBOX.append(payload)
    await asyncio.sleep(0)


async def noop(*args, **kwargs):
    return None


def mkplayer(name, pid, room="market", gold=100):
    pl = srv.Player(ws=FakeWS(), id=pid, name=name, logged_in=True)
    pl.room = room
    pl.gold = gold
    pl.inventory = []
    srv.players[pid] = pl
    srv.add_member(pl)
    srv.get_score_entry(name)
    return pl


def errors():
    return [
        m["text"] for m in INBOX if isinstance(m, dict) and m.get("type") == "error"
    ]


async def main():
    real_send = srv.send
    saved_orders = list(srv.market_orders)
    saved_bids = list(srv.market_bids)
    saved_freight = dict(srv.FREIGHT)
    saved_counter = srv._freight_counter
    saved_guilds = srv.GUILDS
    saved_transfers = srv.GUILD_TRANSFERS
    srv.send = fake_send
    srv.broadcast_room = noop
    srv.sync_room = noop
    try:
        # The helper itself: only real ints and canonical integer strings.
        assert srv._row_id(3) == 3
        assert srv._row_id("3") == 3
        assert srv._row_id(" -3 ") == -3
        for bad in (1.9, 1.0, True, False, "1.9", "01", "", None, "x"):
            assert srv._row_id(bad) is None, bad
        # A digit string past Python's int conversion limit is not a row (#2404).
        assert srv._row_id("9" * 5000) is None
        assert srv._row_id("-" + "9" * 5000) is None

        buyer = mkplayer("Buyer", 81001, gold=100)
        seller = mkplayer("Seller", 81002)

        # --- market buy ---
        for bad in (1.9, True):
            srv.market_orders[:] = [
                {"id": 1, "seller": "Seller", "item": ITEM, "price": 10, "ts": 0}
            ]
            buyer.gold = 100
            buyer.inventory = []
            INBOX.clear()
            await srv.cmd_market_buy(buyer, {"id": bad})
            assert errors(), (bad, INBOX)
            assert [o["id"] for o in srv.market_orders] == [1], bad
            assert buyer.gold == 100, (bad, buyer.gold)
            assert ITEM not in buyer.inventory, bad
        print("MARKET_BUY_ID_OK")

        # --- market cancel ---
        for bad in (1.9, True):
            srv.market_orders[:] = [
                {"id": 1, "seller": "Seller", "item": ITEM, "price": 10, "ts": 0}
            ]
            INBOX.clear()
            await srv.cmd_market_cancel(seller, {"id": bad})
            assert [o["id"] for o in srv.market_orders] == [1], (bad, INBOX)
        print("MARKET_CANCEL_ID_OK")

        # --- market bid modify ---
        for bad in (1.9, True):
            srv.market_bids[:] = [
                {"id": 1, "buyer": "Seller", "item": ITEM, "price": 10, "ts": 0}
            ]
            seller.gold = 1000
            INBOX.clear()
            await srv.cmd_market_buy_modify(seller, {"id": bad, "price": 20})
            assert srv.market_bids[0]["price"] == 10, (bad, srv.market_bids)
        print("MARKET_MODIFY_ID_OK")

        # --- freight actions all resolve through _freight_find ---
        srv.FREIGHT.clear()
        for bad in (1.9, True):
            srv.FREIGHT.clear()
            srv._freight_counter = itertools.count(1)
            buyer.inventory = [ITEM]
            await srv.cmd_freight(
                buyer,
                {"action": "post", "destination": "smithy", "fee": 10, "items": [ITEM]},
            )
            assert 1 in srv.FREIGHT, srv.FREIGHT
            INBOX.clear()
            await srv.cmd_freight(buyer, {"action": "cancel", "id": bad})
            assert 1 in srv.FREIGHT, (bad, INBOX)
        print("FREIGHT_ID_OK")

        # --- guild transfer accept ---
        srv.GUILDS = {}
        srv.GUILD_TRANSFERS = {}
        aria = mkplayer("Aria", 81003, room="guild_hall")

        def make_guild(name, rows):
            gid = max(srv.GUILDS) + 1 if srv.GUILDS else 1
            record = srv.new_guild_record(gid, name, rows[0][0])
            record["members"] = {
                key: {"rank": rank, "joined_ts": ts} for key, rank, ts in rows
            }
            srv.GUILDS[gid] = record
            srv._rebuild_guild_index()
            return record

        receiver = make_guild("Receiver", [("aria", "leader", 1)])
        source = make_guild("Source", [("dune", "leader", 2)])
        receiver["vault_gold"] = 0
        source["vault_gold"] = 100
        for bad in (1.9, True):
            srv.GUILD_TRANSFERS.clear()
            srv.GUILD_TRANSFERS[1] = {
                "id": 1,
                "from": source["id"],
                "to": receiver["id"],
                "from_key": str(source.get("name_key") or ""),
                "to_key": str(receiver.get("name_key") or ""),
                "amount": 10,
                "by": "Dune",
                "ts": time.time(),
            }
            INBOX.clear()
            await srv.cmd_guild(aria, {"action": "accept", "id": bad})
            assert 1 in srv.GUILD_TRANSFERS, (bad, INBOX)
            assert receiver["vault_gold"] == 0, (bad, receiver["vault_gold"])
        print("GUILD_TRANSFER_ID_OK")
    finally:
        srv.send = real_send
        srv.market_orders[:] = saved_orders
        srv.market_bids[:] = saved_bids
        srv.FREIGHT.clear()
        srv.FREIGHT.update(saved_freight)
        srv._freight_counter = saved_counter
        srv.GUILDS = saved_guilds
        srv.GUILD_TRANSFERS = saved_transfers


asyncio.run(main())
print("ROW_ID_VALIDATION_OK")

"""Grand Exchange tax-funded item sink (#156).

Run from the repo root:  python tests/test_ge_sink.py
Covers the funding split, reserve isolation, UTC daily quota, sink hooks,
conservation ledgers, GM/dashboard surfaces and parity golden.
"""

import asyncio
import atexit
import json
import os
import shutil
import sys
import tempfile
from collections import deque

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

_TEST_DATA_DIR = tempfile.mkdtemp(prefix="textmmo-ge-sink-")
os.environ["TEXTMMO_DATA_DIR"] = _TEST_DATA_DIR
atexit.register(shutil.rmtree, _TEST_DATA_DIR, True)

import server as srv  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeWS:
    remote_address = ("127.0.0.1", 1234)

    def __init__(self):
        self.inbox = []

    async def send(self, payload):
        self.inbox.append(json.loads(payload))


class GMInbox:
    def __init__(self):
        self.id = 900001
        self.name = "<gm-test>"
        self.outbound = deque(maxlen=64)
        self.outbound_bytes = 0
        self.outbound_event = asyncio.Event()
        self.ws = FakeWS()


def mkplayer(name, pid, gold=0, room="market"):
    ws = FakeWS()
    pl = srv.Player(ws=ws, id=pid, name=name, logged_in=True)
    pl.hp, pl.max_hp, pl.room = 20, 20, room
    pl.gold = gold
    srv.players[pid] = pl
    srv.add_member(pl)
    return pl


def unplayer(pl):
    srv.remove_member(pl)
    srv.players.pop(pl.id, None)


def give_item(pl, iid):
    srv._item_created(1, "test")
    pl.inventory.append(iid)


def reset_state():
    srv.market_orders.clear()
    srv.market_bids.clear()
    srv.market_history.clear()
    srv.GM_STREAMS.clear()
    srv.ge_coffer = {
        "version": srv.GE_COFFER_VERSION,
        "gold": 0.0,
        "day": "",
        "sunk_today": {},
        "sunk_lifetime": 0,
    }
    srv.tax_treasury = srv.TREASURY_RESERVE
    srv.tax_collected_lifetime = 0.0
    srv.tax_sunk_lifetime = 0.0
    srv._ledger_rebase()


def assert_conservation():
    ledger = srv._ledger_snapshot()
    assert ledger["gold"]["drift"] == 0.0, ledger["gold"]
    assert ledger["items"]["drift"] == 0.0, ledger["items"]


async def main():
    saved_treasury = srv.tax_treasury
    saved_collected = srv.tax_collected_lifetime
    saved_sunk = srv.tax_sunk_lifetime
    saved_coffer = dict(srv.ge_coffer)
    saved_orders = list(srv.market_orders)
    saved_bids = list(srv.market_bids)
    saved_history = list(srv.market_history)
    try:
        # --- Funding split and reserve isolation ---
        reset_state()
        assert "ge_coffer" not in srv.tables_payload()
        payer = mkplayer("TaxPayer", 900005)
        srv._gold_created(40, "test")
        payer.gold = 0
        credit = srv._treasury_credit(40.0)
        assert credit == 40.0
        assert srv.tax_treasury == srv.TREASURY_RESERVE
        assert srv.ge_coffer["gold"] == 0.0
        assert_conservation()
        srv._gold_created(40, "test")
        payer.gold = 0
        credit = srv._treasury_credit(40.0, coffer_share=srv.GE_COFFER_TAX_SPLIT)
        assert credit == 40.0
        assert srv.tax_treasury == srv.TREASURY_RESERVE
        assert srv.ge_coffer["gold"] == 20.0
        assert srv.tax_sunk_lifetime == 60.0
        assert srv.LEDGER_REASONS["gold"]["treasury_sink"]["destroyed"] == 60.0
        assert_conservation()
        unplayer(payer)
        # Bank interest and standing bounties draw on tax_treasury only.
        saver = mkplayer("Saver", 900010, room="town_square")
        entry = srv.get_score_entry(saver.name)
        entry["gold_bank"] = 1000
        try:
            await srv.tick_bank_interest(now=1_800_000.0, force=True)
            assert srv.ge_coffer["gold"] == 20.0
            assert entry["gold_bank"] == 1020
            assert srv.tax_treasury == srv.TREASURY_RESERVE - 20.0
        finally:
            entry["gold_bank"] = 0
            unplayer(saver)
        srv.tax_treasury = srv.TREASURY_RESERVE + 100.0
        target = next(srv.all_npcs())["name"]
        assert srv._standing_post("test", target, 1, 10, 1, 1_800_001.0)
        assert srv.tax_treasury == srv.TREASURY_RESERVE + 90.0
        assert srv.ge_coffer["gold"] == 20.0
        print("GE_COFFER_FUNDING_OK")

        # --- Sink fill on market_post: conservation, telemetry, surfaces ---
        reset_state()
        srv.ge_coffer["gold"] = 100.0
        srv._ledger_rebase()
        gm = GMInbox()
        srv.GM_STREAMS.add(gm)
        seller = mkplayer("CofferSeller", 900020)
        give_item(seller, "serpentbrand")
        score = srv.get_score_entry(seller.name)
        trades0 = score.get("trades_completed", 0)
        points0 = score.get("points", 0)
        xp0 = score.get("xp", 0)
        assert_conservation()
        await srv.cmd_market_post(seller, {"item": "Serpentbrand Blade", "price": 40})
        assert "serpentbrand" not in seller.inventory
        assert not srv.market_orders
        assert seller.gold == 36, seller.gold
        assert srv.ge_coffer["gold"] == 62.0, srv.ge_coffer
        assert srv.tax_treasury == srv.TREASURY_RESERVE
        assert srv.tax_sunk_lifetime == 2.0
        assert srv.LEDGER_REASONS["items"]["ge_sink"]["destroyed"] == 1
        assert not srv.market_history
        assert score.get("trades_completed", 0) == trades0
        assert score.get("points", 0) == points0
        assert score.get("xp", 0) == xp0
        assert srv.GE_COFFER_BUYER not in srv.SCORES
        assert_conservation()
        events = [json.loads(m) for m in gm.outbound]
        assert any(e.get("type") == "ge_sink" for e in events), events
        assert "ge_coffer" in srv.tables_payload()
        market_reply = FakeWS()
        await srv.cmd_market_list(FakePlayer(market_reply), {})
        listed = market_reply.inbox[-1]
        assert listed["ge_coffer"]["version"] == srv.GE_COFFER_VERSION
        assert listed["ge_coffer"]["gold"] == 62.0
        unplayer(seller)
        print("GE_SINK_POST_CONSERVATION_OK")

        # --- Sink hook in _sweep_crossed_orders on a resting ask ---
        reset_state()
        srv.ge_coffer["gold"] = 0.0
        srv._ledger_rebase()
        seller = mkplayer("RestSeller", 900030)
        give_item(seller, "wardens_blade")
        await srv.cmd_market_post(seller, {"item": "Warden's Blade", "price": 60})
        assert len(srv.market_orders) == 1
        # Once the coffer holds enough gold, a sweep buys the resting ask.
        srv.ge_coffer["gold"] = 60.0
        srv._ledger_rebase()
        await srv._sweep_crossed_orders("wardens_blade")
        assert not srv.market_orders
        assert seller.gold == 54, seller.gold
        assert_conservation()
        unplayer(seller)
        print("GE_SINK_SWEEP_OK")

        # --- UTC daily quota and player-to-player fallback ---
        reset_state()
        srv.ge_coffer["gold"] = 10000.0
        srv._ledger_rebase()
        sellers = []
        for i in range(srv.GE_COFFER_ITEM_QUOTA + 1):
            p = mkplayer(f"QuotaSeller{i}", 900100 + i)
            give_item(p, "relic_aegis")
            await srv.cmd_market_post(p, {"item": "Relic Aegis", "price": 70})
            sellers.append(p)
        sunk = sum(int(v or 0) for v in srv.ge_coffer["sunk_today"].values())
        assert sunk == srv.GE_COFFER_ITEM_QUOTA, srv.ge_coffer
        assert len(srv.market_orders) == 1
        srv._gold_created(100, "test")
        buyer = mkplayer("QuotaBuyer", 900200, gold=100)
        oid = srv.market_orders[0]["id"]
        await srv.cmd_market_buy(buyer, {"id": oid})
        assert "relic_aegis" in buyer.inventory
        assert srv.market_history[-1]["via"] == "ask"
        assert_conservation()
        # A new UTC day restores the quota.
        srv.ge_coffer["day"] = "2000-01-01"
        p = mkplayer("NextDaySeller", 900201)
        give_item(p, "relic_aegis")
        await srv.cmd_market_post(p, {"item": "Relic Aegis", "price": 70})
        assert srv.ge_coffer["sunk_today"]["relic_aegis"] == 1
        assert_conservation()
        for pl in sellers + [buyer, p]:
            unplayer(pl)
        print("GE_SINK_QUOTA_OK")

        # --- Crash recovery for a sink fill sidecar ---
        reset_state()
        srv.ge_coffer["gold"] = 100.0
        srv._ledger_rebase()
        seller = mkplayer("ReplaySeller", 900300)
        give_item(seller, "iron_plate")
        journal = srv._market_fill_begin(
            srv.GE_COFFER_BUYER,
            seller.name,
            "iron_plate",
            24,
            order={
                "id": 1,
                "seller": seller.name,
                "item": "iron_plate",
                "price": 24,
                "ts": 1.0,
            },
            via="sink",
        )
        assert journal and journal.get("sink")
        srv.market_orders.append(journal["order"])
        seller.inventory.remove("iron_plate")
        srv._replay_market_fill(journal["_path"], journal)
        assert srv.get_score_entry(seller.name)["gold_bank"] == 22
        assert srv.GE_COFFER_BUYER not in srv.SCORES
        assert srv.LEDGER_REASONS["items"]["ge_sink"]["destroyed"] == 1
        assert not srv.market_orders
        assert_conservation()
        unplayer(seller)
        print("GE_SINK_REPLAY_OK")

        # --- World tick parity golden still holds on the default path ---
        import subprocess

        proc = subprocess.run(
            [sys.executable, os.path.join(ROOT, "tests", "test_world_tick_parity.py")],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "WORLD_TICK_PARITY_OK" in proc.stdout
        print("GE_SINK_PARITY_OK")
    finally:
        srv.tax_treasury = saved_treasury
        srv.tax_collected_lifetime = saved_collected
        srv.tax_sunk_lifetime = saved_sunk
        srv.ge_coffer = saved_coffer
        srv.market_orders[:] = saved_orders
        srv.market_bids[:] = saved_bids
        srv.market_history[:] = saved_history
        srv.GM_STREAMS.clear()
    print("GE_SINK_OK")


class FakePlayer:
    def __init__(self, ws):
        self.ws = ws


if __name__ == "__main__":
    asyncio.run(main())

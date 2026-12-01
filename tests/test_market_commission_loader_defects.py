"""Market and commission loaders must reject unfillable rows (#1195, #1197).

Run from the repo root:  python tests/test_market_commission_loader_defects.py
"""

import asyncio
import json
import os
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
import server as srv  # noqa: E402

ITEM = sorted(srv.ITEM_DEFS)[0]
FUTURE = "1e100"
SENT = []


async def _send(player, payload):
    SENT.append(payload)


srv.send = _send

SAVED = {
    "scores": dict(srv.SCORES),
    "commissions": srv._commissions,
    "counter": srv._commission_counter,
    "dirty": srv._scores_dirty,
    "commissions_dirty": srv._commissions_dirty,
    "market_dirty": srv._market_dirty,
}


def _restore():
    srv.SCORES.clear()
    srv.SCORES.update(SAVED["scores"])
    srv._commissions = SAVED["commissions"]
    srv._commission_counter = SAVED["counter"]
    srv._scores_dirty = SAVED["dirty"]
    srv._commissions_dirty = SAVED["commissions_dirty"]
    srv._market_dirty = SAVED["market_dirty"]


def _write(path, payload):
    text = json.dumps(payload).replace('"1e100"', "1e100")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _commission(cid, **over):
    row = {
        "id": cid,
        "poster": "Poster",
        "target": "rat",
        "required_kills": 1,
        "reward_gold": 10,
        "reward_xp": 5,
        "escrow": 10,
        "status": "open",
        "created_ts": time.time(),
    }
    row.update(over)
    return row


def test_zero_kill_bounty(tmp):
    path = os.path.join(tmp, "commissions.json")
    zero = _commission(
        13,
        poster="ZeroPoster",
        required_kills=0,
        reward_gold=0,
        reward_xp=50,
        escrow=0,
        created_ts=1000,
    )
    _write(
        path,
        {
            "version": srv.COMMISSIONS_VERSION,
            "commissions": [_commission(12), zero],
        },
    )
    loaded = srv.load_commissions(path)
    assert set(loaded) == {12}, loaded
    srv._commissions = loaded
    filler = srv.Player(
        ws=None,
        id=9301,
        name="NoKillFiller",
        logged_in=True,
        hp=20,
        max_hp=20,
        room=srv.GUILD_ROOM,
        gold=10,
        inventory=[],
    )
    score_before = srv.get_score_entry("NoKillFiller")["score"]
    SENT.clear()
    asyncio.run(srv.cmd_commission_fill(filler, {"commission_id": 13}))
    assert any(p.get("type") == "error" for p in SENT), SENT
    assert srv.get_score_entry("NoKillFiller")["score"] == score_before
    assert filler.gold == 10, filler.gold
    print("COMMISSION_ZERO_KILL_REJECTED_OK")


def test_over_cap_bounty(tmp):
    path = os.path.join(tmp, "commissions.json")
    over = _commission(14, required_kills=srv.COMMISSION_MAX_KILLS + 1)
    _write(
        path,
        {"version": srv.COMMISSIONS_VERSION, "commissions": [over]},
    )
    assert srv.load_commissions(path) == {}
    print("COMMISSION_OVER_CAP_REJECTED_OK")


def test_future_market_rows(tmp):
    path = os.path.join(tmp, "market.json")
    now = time.time()
    _write(
        path,
        {
            "version": srv.MARKET_VERSION,
            "orders": [
                {
                    "id": 1,
                    "seller": "AskSeller",
                    "item": ITEM,
                    "price": 10,
                    "ts": now,
                },
                {
                    "id": 2,
                    "seller": "FutureSeller",
                    "item": ITEM,
                    "price": 10,
                    "ts": FUTURE,
                },
            ],
            "bids": [
                {
                    "id": 3,
                    "buyer": "BidBuyer",
                    "item": ITEM,
                    "price": 10,
                    "ts": now,
                },
                {
                    "id": 4,
                    "buyer": "FutureBuyer",
                    "item": ITEM,
                    "price": 10,
                    "ts": FUTURE,
                },
            ],
        },
    )
    orders, bids = srv.load_market(path)
    assert [row["id"] for row in orders] == [1], orders
    assert [row["id"] for row in bids] == [3], bids
    assert ITEM in srv.get_score_entry("FutureSeller").get("item_bank", [])
    assert srv.get_score_entry("FutureBuyer").get("gold_bank", 0) >= 10
    print("MARKET_FUTURE_TS_REJECTED_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_zero_kill_bounty(tmp)
            test_over_cap_bounty(tmp)
            test_future_market_rows(tmp)
    finally:
        _restore()
    print("ALL_MARKET_COMMISSION_DEFECTS_OK")


if __name__ == "__main__":
    main()

"""Market and commission loaders must reject unfillable rows (#1195, #1197).

Run from the repo root:  python tests/test_market_commission_loader_defects.py
"""

import asyncio
import contextlib
import io
import json
import os
import subprocess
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


CONFIG_ORDER_PROBE = r"""
import builtins
import json
import os

real_open = builtins.open
override = os.environ["PROBE_CONFIG"]


def patched(file, *args, **kwargs):
    if os.path.basename(str(file)) == "server_config.json":
        file = override
    return real_open(file, *args, **kwargs)


builtins.open = patched
import server as srv

print("PROBE " + json.dumps({
    "max_kills": srv.COMMISSION_MAX_KILLS,
    "loaded": sorted(srv._commissions),
    "bank": srv.SCORES.get("poster", {}).get("gold_bank", 0),
}))
"""


def test_commissions_load_after_config(tmp):
    # A fresh interpreter, because the order is import-time: the operator's
    # raised cap must be in effect before persisted bounties are validated.
    data = os.path.join(tmp, "data")
    os.makedirs(data)
    with open(os.path.join(ROOT, "server_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    config.setdefault("commissions", {})["COMMISSION_MAX_KILLS"] = 200
    config_path = os.path.join(tmp, "server_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f)
    row = _commission(21, required_kills=150, poster="Poster")
    with open(os.path.join(data, "commissions.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"version": srv.COMMISSIONS_VERSION, "commissions": [row]},
            f,
        )
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["TEXTMMO_DATA_DIR"] = data
    env["PROBE_CONFIG"] = config_path
    proc = subprocess.run(
        [sys.executable, "-c", CONFIG_ORDER_PROBE],
        cwd=tmp,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.startswith("PROBE ")]
    assert len(lines) == 1, proc.stdout
    info = json.loads(lines[0][len("PROBE ") :])
    assert info["max_kills"] == 200, info
    assert info["loaded"] == [21], info
    assert info["bank"] == 0, info
    print("COMMISSION_CONFIG_BEFORE_LOAD_OK")


def test_cli_config_before_commissions_load(tmp):
    # #1560: a cap raised only through --config must be in effect before the
    # import-time commissions load, or startup rejects (and refunds) persisted
    # bounties the operator's overlay allows.
    with open(os.path.join(ROOT, "server_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    config.setdefault("commissions", {})["COMMISSION_MAX_KILLS"] = 200
    config_path = os.path.join(tmp, "cli_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f)
    row = _commission(22, required_kills=150, poster="Poster")
    for index, flag in enumerate(
        (["--config", config_path], [f"--config={config_path}"])
    ):
        data = os.path.join(tmp, f"cli_data_{index}")
        os.makedirs(data)
        commissions_path = os.path.join(data, "commissions.json")
        with open(commissions_path, "w", encoding="utf-8") as f:
            json.dump(
                {"version": srv.COMMISSIONS_VERSION, "commissions": [row]},
                f,
            )
        env = dict(os.environ)
        env["TEXTMMO_DATA_DIR"] = data
        # --migrate-config exits before any listener, so startup state is all
        # the run exercises.
        proc = subprocess.run(
            [
                sys.executable,
                os.path.join(ROOT, "server.py"),
                *flag,
                "--migrate-config",
            ],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        with open(commissions_path, encoding="utf-8") as f:
            kept = json.load(f)["commissions"]
        assert [r["id"] for r in kept] == [22], (flag, kept)
    print("CLI_CONFIG_BEFORE_COMMISSIONS_LOAD_OK")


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


def test_commission_runtime_fields(tmp):
    """filled_ts and standing must be valid before a tick consumes them (#1691)."""
    path = os.path.join(tmp, "commissions.json")
    now = time.time()
    _write(
        path,
        {
            "version": srv.COMMISSIONS_VERSION,
            "commissions": [
                _commission(11, status="completed", escrow=0, filled_ts="junk"),
                _commission(12, standing=["not", "hashable"]),
                # A numeric string still breaks max(created_ts, filled_ts).
                _commission(13, status="completed", escrow=0, filled_ts="5"),
                # Family keys are longer than a player name and stay valid.
                _commission(14, standing="spike:greater_sharpening_oil"),
            ],
        },
    )
    saved = (srv._commissions, srv._last_commission_prune, srv._last_standing_tick)
    try:
        srv._commissions = srv.load_commissions(path)
        assert set(srv._commissions) == {14}, srv._commissions
        srv._last_commission_prune = 0.0
        srv._last_standing_tick = 0.0
        # Both ticks raised TypeError on every pass with these rows loaded.
        srv.prune_commissions(now)
        srv.tick_standing_bounties(now)
    finally:
        srv._commissions, srv._last_commission_prune, srv._last_standing_tick = saved
    print("COMMISSION_RUNTIME_FIELDS_OK")


def test_identical_duplicates_not_refunded(tmp):
    """A duplicate row pays out only when it differs from the kept row (#1712)."""
    market_path = os.path.join(tmp, "market.json")
    now = time.time()
    row = {"id": 501, "seller": "DupeSeller", "item": ITEM, "price": 10, "ts": now}
    _write(
        market_path,
        {"version": srv.MARKET_VERSION, "orders": [row, dict(row)], "bids": []},
    )
    srv.SCORES.pop("dupeseller", None)
    orders, _ = srv.load_market(market_path)
    assert [r["id"] for r in orders] == [501], orders
    assert srv.SCORES.get("dupeseller", {}).get("item_bank", []) == []
    other = dict(row)
    other["price"] = 11
    _write(
        market_path,
        {"version": srv.MARKET_VERSION, "orders": [row, other], "bids": []},
    )
    orders, _ = srv.load_market(market_path)
    assert [r["id"] for r in orders] == [501], orders
    assert ITEM in srv.get_score_entry("DupeSeller").get("item_bank", [])
    # Two identical invalid rows are one piece of escrow, refunded once.
    bad = {"id": 502, "seller": "BadSeller", "item": ITEM, "price": 0, "ts": now}
    _write(
        market_path,
        {"version": srv.MARKET_VERSION, "orders": [bad, dict(bad)], "bids": []},
    )
    srv.SCORES.pop("badseller", None)
    orders, _ = srv.load_market(market_path)
    assert orders == [], orders
    assert srv.get_score_entry("BadSeller").get("item_bank", []) == [ITEM]
    print("MARKET_DUPLICATE_REFUND_OK")

    commission_path = os.path.join(tmp, "commissions.json")
    open_row = _commission(601)
    _write(
        commission_path,
        {
            "version": srv.COMMISSIONS_VERSION,
            "commissions": [open_row, dict(open_row)],
        },
    )
    srv.SCORES.pop("poster", None)
    loaded = srv.load_commissions(commission_path)
    assert set(loaded) == {601}, loaded
    assert srv.SCORES.get("poster", {}).get("gold_bank", 0) == 0
    changed = dict(open_row)
    changed["status"] = "completed"
    _write(
        commission_path,
        {"version": srv.COMMISSIONS_VERSION, "commissions": [open_row, changed]},
    )
    srv.SCORES.pop("poster", None)
    loaded = srv.load_commissions(commission_path)
    assert set(loaded) == {601}, loaded
    assert srv.get_score_entry("Poster").get("gold_bank", 0) == 10
    # Two identical invalid rows are one escrow, refunded once.
    bad = _commission(602, reward_gold=0, reward_xp=0, escrow=10)
    _write(
        commission_path,
        {"version": srv.COMMISSIONS_VERSION, "commissions": [bad, dict(bad)]},
    )
    srv.SCORES.pop("poster", None)
    loaded = srv.load_commissions(commission_path)
    assert loaded == {}, loaded
    assert srv.get_score_entry("Poster").get("gold_bank", 0) == 10
    # An unhashable persisted id is rejected, not a startup crash.
    _write(
        market_path,
        {
            "version": srv.MARKET_VERSION,
            "orders": [
                {"id": [1], "seller": "BadId", "item": ITEM, "price": 10, "ts": now},
                {
                    "id": {"x": 1},
                    "seller": "BadId",
                    "item": ITEM,
                    "price": 10,
                    "ts": now,
                },
            ],
            "bids": [],
        },
    )
    orders, _ = srv.load_market(market_path)
    assert orders == [], orders
    _write(
        commission_path,
        {
            "version": srv.COMMISSIONS_VERSION,
            "commissions": [dict(_commission(701), id=[1])],
        },
    )
    assert srv.load_commissions(commission_path) == {}
    # A duplicate whose ts is a numeric string is still the same row.
    ts_row = {"id": 503, "seller": "TsSeller", "item": ITEM, "price": 10, "ts": "1000"}
    _write(
        market_path,
        {"version": srv.MARKET_VERSION, "orders": [ts_row, dict(ts_row)], "bids": []},
    )
    srv.SCORES.pop("tsseller", None)
    orders, _ = srv.load_market(market_path)
    assert [r["id"] for r in orders] == [503], orders
    assert srv.SCORES.get("tsseller", {}).get("item_bank", []) == []
    print("COMMISSION_DUPLICATE_REFUND_OK")


def test_market_refund_bound(tmp):
    """#2010: a rejected over-bound bid refunds at most MARKET_PRICE_MAX."""
    path = os.path.join(tmp, "market.json")
    _write(
        path,
        {
            "version": srv.MARKET_VERSION,
            "orders": [],
            "bids": [
                {
                    "id": 801,
                    "buyer": "HugeBidder",
                    "item": ITEM,
                    "price": 10**400,
                    "ts": time.time(),
                }
            ],
        },
    )
    srv.SCORES.pop("hugebidder", None)
    orders, bids = srv.load_market(path)
    assert bids == [], bids
    assert srv.get_score_entry("HugeBidder")["gold_bank"] == srv.MARKET_PRICE_MAX
    print("MARKET_REFUND_BOUND_OK")


def test_commission_refund_bound(tmp):
    """#2060: a bounty past the refund ceiling refunds at most the ceiling."""
    path = os.path.join(tmp, "commissions.json")
    over = _commission(
        802,
        poster="GoldPoster",
        reward_gold=srv.COMMISSION_REFUND_MAX_GOLD + 1,
        escrow=srv.COMMISSION_REFUND_MAX_GOLD + 1,
    )
    _write(path, {"version": srv.COMMISSIONS_VERSION, "commissions": [over]})
    srv.SCORES.pop("goldposter", None)
    assert srv.load_commissions(path) == {}
    assert (
        srv.get_score_entry("GoldPoster")["gold_bank"] == srv.COMMISSION_REFUND_MAX_GOLD
    )
    # A standing row refunds the treasury, which rounds the amount.
    standing = _commission(
        805,
        poster="Guild",
        standing="rat",
        reward_gold=10**400,
        escrow=10**400,
    )
    _write(path, {"version": srv.COMMISSIONS_VERSION, "commissions": [standing]})
    before = srv.tax_treasury + srv.tax_sunk_lifetime
    assert srv.load_commissions(path) == {}
    after = srv.tax_treasury + srv.tax_sunk_lifetime
    # The escrow is past the cap, so exactly the cap lands in the treasury or
    # the reserve sink. A no-op refund leaves the total unchanged (#2176).
    assert round(after - before, 2) == srv.COMMISSION_REFUND_MAX_GOLD, after - before
    # The treasury helper itself warns and returns on a past-double amount.
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        srv._treasury_refund(10**400)
    assert "not a usable number" in out.getvalue(), out.getvalue()
    print("COMMISSION_REFUND_BOUND_OK")


def test_commission_refund_after_a_raised_cap(tmp):
    """#2208: a cap raised for a post then lowered must refund the full escrow."""
    saved = srv.COMMISSION_MAX_GOLD
    path = os.path.join(tmp, "commissions.json")
    posted = 2 * 10**12
    row = _commission(807, poster="RaisedPoster", reward_gold=posted, escrow=posted)
    try:
        srv.COMMISSION_MAX_GOLD = 5 * 10**12
        assert srv._valid_commission_row(row, 807)
        srv.COMMISSION_MAX_GOLD = srv.COMMISSION_DEFAULT_MAX_GOLD
        _write(path, {"version": srv.COMMISSIONS_VERSION, "commissions": [row]})
        srv.SCORES.pop("raisedposter", None)
        assert srv.load_commissions(path) == {}
        assert srv.get_score_entry("RaisedPoster")["gold_bank"] == posted
    finally:
        srv.COMMISSION_MAX_GOLD = saved
    print("COMMISSION_RAISED_CAP_REFUND_OK")


def test_commission_refund_survives_a_lowered_cap(tmp):
    """#2148: lowering the knob must not erase escrow posted under the old one."""
    saved = srv.COMMISSION_MAX_GOLD
    path = os.path.join(tmp, "commissions.json")
    row = _commission(806, poster="CapPoster", reward_gold=100, escrow=100)
    try:
        for cap in (0, 50):
            srv.COMMISSION_MAX_GOLD = cap
            _write(path, {"version": srv.COMMISSIONS_VERSION, "commissions": [row]})
            srv.SCORES.pop("capposter", None)
            assert srv.load_commissions(path) == {}
            assert srv.get_score_entry("CapPoster")["gold_bank"] == 100, cap
    finally:
        srv.COMMISSION_MAX_GOLD = saved
    print("COMMISSION_LOWERED_CAP_REFUND_OK")


def test_commission_post_gold_cap(tmp):
    """#2060: the post path refuses a gold reward past the cap."""
    poster = srv.Player(
        ws=None,
        id=9310,
        name="RichPoster",
        logged_in=True,
        hp=20,
        max_hp=20,
        room=srv.GUILD_ROOM,
        gold=10**13,
        inventory=[],
    )
    srv.players[poster.id] = poster
    try:
        SENT.clear()
        asyncio.run(
            srv.cmd_commission_post(
                poster,
                {
                    "target": "rat",
                    "required_kills": 1,
                    "reward_gold": srv.COMMISSION_MAX_GOLD + 1,
                    "reward_xp": 0,
                },
            )
        )
        assert poster.gold == 10**13, poster.gold
        assert any(
            "capped" in p.get("text", "") for p in SENT if p.get("type") == "error"
        ), SENT
    finally:
        srv.players.pop(poster.id, None)
    print("COMMISSION_POST_GOLD_CAP_OK")


def test_commission_progress_shape(tmp):
    """A persisted progress map must not crash kill attribution (#2061)."""
    path = os.path.join(tmp, "commissions.json")
    _write(
        path,
        {
            "version": srv.COMMISSIONS_VERSION,
            "commissions": [
                _commission(803, poster="TornPoster", progress=["not", "a", "dict"]),
                _commission(804, poster="CountPoster", progress={"hunter": "junk"}),
            ],
        },
    )
    srv.SCORES.pop("tornposter", None)
    srv.SCORES.pop("countposter", None)
    assert srv.load_commissions(path) == {}
    assert srv.get_score_entry("TornPoster")["gold_bank"] == 10
    assert srv.get_score_entry("CountPoster")["gold_bank"] == 10
    saved = srv._commissions
    try:
        srv._commissions = {
            1: {
                "id": 1,
                "status": "open",
                "poster": "Someone",
                "target": "rat",
                "progress": ["bad"],
            },
            2: {
                "id": 2,
                "status": "open",
                "poster": "Someone",
                "target": "rat",
                "progress": {"hunter": "5"},
            },
        }
        srv._attribute_commission_progress("Hunter", "giant rat")
        assert srv._commissions[1]["progress"] == {"hunter": 1}
        assert srv._commissions[2]["progress"] == {"hunter": 1}
    finally:
        srv._commissions = saved
    print("COMMISSION_PROGRESS_SHAPE_OK")


def test_commission_sibling_sync(tmp):
    """A bad sibling progress count does not abort a fill (#2061)."""
    saved = srv._commissions
    filler = srv.Player(
        ws=None,
        id=9311,
        name="SibFiller",
        logged_in=True,
        hp=20,
        max_hp=20,
        room=srv.GUILD_ROOM,
        gold=0,
        inventory=[],
    )
    srv.players[filler.id] = filler
    now = time.time()
    srv.get_score_entry("SibFiller")["kills_by_npc"] = {"giant rat": [now]}
    srv._commissions = {
        900: {
            "id": 900,
            "poster": "SibPoster",
            "target": "rat",
            "required_kills": 1,
            "reward_gold": 10,
            "reward_xp": 0,
            "escrow": 10,
            "status": "open",
            "created_ts": now - 10,
        },
        901: {
            "id": 901,
            "poster": "OtherPoster",
            "target": "giant",
            "required_kills": 1,
            "reward_gold": 1,
            "reward_xp": 0,
            "escrow": 1,
            "status": "open",
            "created_ts": now - 10,
            "progress": {"sibfiller": "junk"},
        },
    }
    try:
        asyncio.run(srv.cmd_commission_fill(filler, {"commission_id": 900}))
        assert srv._commissions[900]["status"] == "completed", srv._commissions[900]
        assert srv._commissions[901]["progress"] == {"sibfiller": "junk"}
    finally:
        srv._commissions = saved
        srv.players.pop(filler.id, None)
    print("COMMISSION_SIBLING_SYNC_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_zero_kill_bounty(tmp)
            test_over_cap_bounty(tmp)
            test_commissions_load_after_config(tmp)
            test_cli_config_before_commissions_load(tmp)
            test_future_market_rows(tmp)
            test_commission_runtime_fields(tmp)
            test_identical_duplicates_not_refunded(tmp)
            test_market_refund_bound(tmp)
            test_commission_refund_bound(tmp)
            test_commission_refund_survives_a_lowered_cap(tmp)
            test_commission_refund_after_a_raised_cap(tmp)
            test_commission_post_gold_cap(tmp)
            test_commission_progress_shape(tmp)
            test_commission_sibling_sync(tmp)
    finally:
        _restore()
    print("ALL_MARKET_COMMISSION_DEFECTS_OK")


if __name__ == "__main__":
    main()

"""Score loader must sanitize fields used by scoring and command paths (#1192, #1201, #1202, #1203).

Run from the repo root:  python tests/test_score_loader_defects.py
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

HUGE = 10**400
INF = "1e9999"
FUTURE = "1e100"

SAVED = {
    "scores": dict(srv.SCORES),
    "file": srv.SCORES_FILE,
    "blocked": srv.SCORES_FILE_BLOCKED,
    "dirty": srv._scores_dirty,
    "counter": srv._commission_counter,
}


def _restore():
    srv.SCORES.clear()
    srv.SCORES.update(SAVED["scores"])
    srv.SCORES_FILE = SAVED["file"]
    srv.SCORES_FILE_BLOCKED = SAVED["blocked"]
    srv._scores_dirty = SAVED["dirty"]
    srv._commission_counter = SAVED["counter"]


def _write(path, scores):
    text = json.dumps({"version": srv.SCORES_VERSION, "scores": scores})
    text = text.replace('"1e9999"', "1e9999").replace('"1e100"', "1e100")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _load(tmp, scores):
    path = os.path.join(tmp, "scores.json")
    srv.SCORES_FILE = path
    _write(path, scores)
    srv.SCORES = srv.load_scores()
    return path


def test_kill_timestamps(tmp):
    now = time.time()
    _load(
        tmp,
        {
            "alice": {
                "kills_by_npc": {
                    "rat": ["123.0", True, HUGE, INF, now],
                }
            }
        },
    )
    log = srv.get_score_entry("Alice")["kills_by_npc"]["rat"]
    assert all(isinstance(ts, float) for ts in log), log
    assert srv.verified_npc_kills("Alice", "rat", 0) == 2, log
    consumed = srv.consume_npc_kills("Alice", "rat", 0, 2)
    assert len(consumed) == 2, consumed
    assert srv.verified_npc_kills("Alice", "rat", 0) == 0
    print("SCORE_KILL_TIMESTAMPS_OK")


def test_dungeon_future(tmp):
    _load(
        tmp,
        {
            "alice": {"dungeon_left_ts": FUTURE, "dungeon_reenter_delay": 60.0},
            "bob": {"dungeon_left_ts": FUTURE, "dungeon_reenter_delay": 60.0},
        },
    )
    for name in ("Alice", "Bob"):
        entry = srv.get_score_entry(name)
        wait = entry["dungeon_reenter_delay"] - (
            time.time() - entry.get("dungeon_left_ts", 0)
        )
        assert wait <= entry["dungeon_reenter_delay"] + 1, entry
    print("SCORE_DUNGEON_FUTURE_OK")


def test_history_signatures(tmp):
    _load(
        tmp,
        {
            "alice": {
                "history": [
                    ["move", "north"],
                    ["move", []],
                    {"bad": 1},
                    ["hit", {"nested": 1}],
                    ["gather", HUGE],
                    ["rest", "south"],
                ]
            }
        },
    )
    entry = srv.get_score_entry("Alice")
    assert all(
        isinstance(field, (str, int, float, bool))
        for sig in entry["history"]
        for field in sig
    ), entry["history"]
    assert isinstance(srv.compute_variety(entry), float)
    asyncio.run(srv.award_points_to_name("Alice", 5.0, "test"))
    print("SCORE_HISTORY_SIGNATURES_OK")


def test_market_slots_cap(tmp):
    _load(tmp, {"alice": {"market_slots": HUGE}})
    entry = srv.get_score_entry("Alice")
    assert entry.get("market_slots", 3) <= 64, entry
    price = srv.market_slot_price(entry.get("market_slots", 3))
    assert price < 10**30, price
    buyer = srv.Player(
        ws=None,
        id=9201,
        name="SlotBuyer",
        logged_in=True,
        hp=20,
        max_hp=20,
        room="market",
        gold=10,
        inventory=[],
    )
    asyncio.run(srv.cmd_market_expand(buyer, {}))
    assert buyer.gold == 10, buyer.gold
    print("SCORE_MARKET_SLOTS_CAP_OK")


def test_craft_job_limits(tmp):
    now = time.time()
    _load(
        tmp,
        {
            "alice": {
                "display_name": "Alice",
                "craft_jobs": [
                    {
                        "id": 1,
                        "recipe": "iron_plate",
                        "result": "iron_plate",
                        "output_qty": 10**9,
                        "ticks_total": HUGE,
                        "started_at": now - 1000,
                        "inputs": {"iron_ore": 10**9},
                        "gathered_inputs": {"iron_ore": 10**9},
                        "tier": 2,
                    },
                    {
                        "id": 2,
                        "result": "iron_plate",
                        "output_qty": 10**9,
                        "ticks_total": HUGE,
                        "started_at": now - 1000,
                        "inputs": {"iron_ore": 10**9},
                    },
                ],
                "craft_pending": [
                    {
                        "id": 3,
                        "result": "iron_plate",
                        "qty": 10**9,
                        "kind": "output",
                        "gathered": 0,
                    }
                ],
            }
        },
    )
    entry = srv.get_score_entry("Alice")
    for job in entry["craft_jobs"]:
        assert job["output_qty"] <= srv.INVENTORY_CAP, job
        assert job["ticks_total"] <= 100, job
        for key in ("inputs", "gathered_inputs"):
            for count in (job.get(key) or {}).values():
                assert count <= srv.INVENTORY_CAP, job
    assert entry["craft_jobs"][0]["result"] == srv.RECIPES["iron_plate"]["result"]
    assert "result" not in entry["craft_jobs"][1]
    assert entry["craft_pending"][0]["qty"] <= srv.INVENTORY_CAP
    asyncio.run(srv.tick_craft_jobs(now))
    final = srv.get_score_entry("Alice")
    assert final["craft_jobs"] == [], final["craft_jobs"]
    assert all(
        item.get("qty", 0) <= srv.INVENTORY_CAP for item in final["craft_pending"]
    ), final["craft_pending"]
    print("SCORE_CRAFT_JOB_LIMITS_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_kill_timestamps(tmp)
            test_dungeon_future(tmp)
            test_history_signatures(tmp)
            test_market_slots_cap(tmp)
            test_craft_job_limits(tmp)
    finally:
        _restore()
    print("ALL_SCORE_LOADER_DEFECTS_OK")


if __name__ == "__main__":
    main()

"""Score loader must sanitize fields used by scoring and command paths (#1192, #1201, #1202, #1203, #1204).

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
    # At the cap the expand is refused before any gold moves (#1599).
    entry = srv.get_score_entry("SlotBuyer")
    entry["market_slots"] = srv.MARKET_SLOTS_MAX
    buyer.gold = 10**40
    asyncio.run(srv.cmd_market_expand(buyer, {}))
    assert buyer.gold == 10**40, buyer.gold
    assert entry["market_slots"] == srv.MARKET_SLOTS_MAX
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


def test_canonical_job_round_trip(tmp):
    recipe = srv.RECIPES["iron_plate"]
    assert recipe["inputs"]["iron_ore"] == 2
    job = {
        "id": 7,
        "recipe": "iron_plate",
        "result": recipe["result"],
        "output_qty": srv._craft_output_qty(recipe),
        "ticks_total": srv._craft_ticks(recipe),
        "started_at": time.time(),
        "inputs": dict(recipe["inputs"]),
        "gathered_inputs": dict(recipe["inputs"]),
        "tier": recipe.get("tier", 0),
    }
    srv.SCORES_FILE = os.path.join(tmp, "scores.json")
    srv.SCORES = {"crafter": {"display_name": "Crafter", "craft_jobs": [job]}}
    assert srv.save_scores()
    srv.SCORES = srv.load_scores()
    loaded = srv.get_score_entry("Crafter")["craft_jobs"][0]
    assert loaded["inputs"] == recipe["inputs"], loaded["inputs"]
    assert loaded["gathered_inputs"] == recipe["inputs"], loaded["gathered_inputs"]
    assert loaded["inputs"]["iron_ore"] == 2, loaded["inputs"]
    print("SCORE_CRAFT_JOB_ROUND_TRIP_OK")


def test_history_scalar_preserved(tmp):
    _load(
        tmp,
        {
            "alice": {
                "history": [
                    ["hit", 3],
                    ["gather", 2.5],
                    ["move", "north"],
                ]
            }
        },
    )
    history = srv.get_score_entry("Alice")["history"]
    assert history[0] == ["hit", 3], history
    assert type(history[0][1]) is int, history
    assert type(history[1][1]) is float, history
    print("SCORE_HISTORY_SCALAR_OK")


def test_pending_recipe_cap(tmp):
    _load(
        tmp,
        {
            "alice": {
                "craft_pending": [
                    {
                        "id": 1,
                        "recipe": "iron_plate",
                        "result": "iron_plate",
                        "qty": 24,
                        "kind": "output",
                    },
                    {
                        "id": 2,
                        "recipe": "iron_plate",
                        "result": "iron_plate",
                        "qty": 1,
                        "kind": "output",
                    },
                ]
            }
        },
    )
    pending = srv.get_score_entry("Alice")["craft_pending"]
    assert pending[0]["qty"] <= 2, pending
    assert pending[1]["qty"] == 1, pending
    print("SCORE_PENDING_RECIPE_CAP_OK")


def test_pending_result_type(tmp):
    _load(
        tmp,
        {
            "alice": {
                "craft_pending": [
                    {"id": 1, "result": [1], "qty": 1, "kind": "output"},
                    {"id": 2, "result": "", "qty": 1, "kind": "output"},
                    {"id": 3, "result": {"item": "iron_plate"}, "qty": 1},
                    {"id": 4, "result": "iron_plate", "qty": 1, "kind": "output"},
                ]
            }
        },
    )
    pending = srv.get_score_entry("Alice")["craft_pending"]
    assert [row["id"] for row in pending] == [4], pending
    print("SCORE_PENDING_RESULT_TYPE_OK")


def test_invalid_job_view(tmp):
    view = srv._craft_job_view(
        {
            "id": 1,
            "ticks_total": HUGE,
            "started_at": float("inf"),
            "result": "iron_plate",
        },
        time.time(),
    )
    assert view["seconds_left"] == 0, view
    assert view["ready"] is False, view
    print("SCORE_INVALID_JOB_VIEW_OK")


def test_numeric_fields_normalized(tmp):
    # bool passes float() as 1.0, and gold had no normalizer at all, so both
    # survived a load and were rewritten (#2345, #2420).
    _load(
        tmp,
        {
            "alice": {
                "xp": True,
                "score": True,
                "tax_paid": False,
                "dungeon_reenter_delay": True,
                "gold": -1,
                "gold_bank": 5,
            },
            "bob": {"gold": INF, "gold_bank": 1},
            "carol": {"gold": float("nan"), "gold_bank": 0},
            "dave": {"gold": 12.9, "gold_bank": 0},
        },
    )
    for name in ("Alice", "Bob", "Carol", "Dave"):
        entry = srv.get_score_entry(name)
        for key in srv.SCORE_FLOAT_FIELDS:
            value = entry.get(key)
            assert not isinstance(value, bool), (name, key, entry)
            assert value is None or (
                isinstance(value, (int, float))
                and value == value
                and abs(value) != float("inf")
            ), (name, key, entry)
        gold = entry.get("gold")
        assert gold is None or (isinstance(gold, int) and gold >= 0), (name, gold)
    assert srv.get_score_entry("Alice")["gold_bank"] == 5
    assert srv.get_score_entry("Bob")["gold_bank"] == 1
    assert srv.get_score_entry("Dave")["gold"] == 12
    text = json.dumps({"version": srv.SCORES_VERSION, "scores": srv.SCORES})
    for token in ("NaN", "Infinity"):
        assert token not in text, text
    print("SCORE_NUMERIC_FIELDS_OK")


def test_non_object_primary_falls_back(tmp):
    path = os.path.join(tmp, "scores.json")
    srv.SCORES_FILE = path
    _write(path, ["not", "an", "object"])
    with open(path + ".1", "w", encoding="utf-8") as f:
        json.dump(
            {"version": srv.SCORES_VERSION, "scores": {"alice": {"score": 7.0}}}, f
        )
    try:
        srv.SCORES = srv.load_scores()
        assert srv.get_score_entry("Alice")["score"] == 7.0
    finally:
        os.remove(path + ".1")
    print("SCORE_NON_OBJECT_PRIMARY_FALLBACK_OK")


def test_history_keeps_newest(tmp):
    total = srv.SCORE_HISTORY_MAX + 50
    _load(tmp, {"alice": {"history": [["move", str(i)] for i in range(total)]}})
    history = srv.get_score_entry("Alice")["history"]
    assert len(history) == srv.SCORE_HISTORY_MAX, len(history)
    assert history[0] == ["move", "50"], history[0]
    assert history[-1] == ["move", str(total - 1)], history[-1]
    print("SCORE_HISTORY_NEWEST_OK")


def test_record_action_bounds_strings():
    name = "HistoryBoundProbe"
    saved = srv.SCORES.pop(name.lower(), None)
    try:
        entry = srv.get_score_entry(name)
        srv.record_action(name, ("attack", "x" * 900000))
        assert entry["history"][-1][0] == "attack"
        assert len(entry["history"][-1][1]) == 120, len(entry["history"][-1][1])
        for _ in range(srv.ACTION_WINDOW + 5):
            srv.record_action(name, ("move", "y" * 5000))
        assert len(entry["history"]) == srv.ACTION_WINDOW
        assert all(
            len(part) <= 120
            for row in entry["history"]
            for part in row
            if isinstance(part, str)
        )
    finally:
        srv.SCORES.pop(name.lower(), None)
        if saved is not None:
            srv.SCORES[name.lower()] = saved
    print("RECORD_ACTION_BOUND_OK")


def main():
    try:
        with tempfile.TemporaryDirectory() as tmp:
            test_kill_timestamps(tmp)
            test_dungeon_future(tmp)
            test_history_signatures(tmp)
            test_market_slots_cap(tmp)
            test_craft_job_limits(tmp)
            test_canonical_job_round_trip(tmp)
            test_history_scalar_preserved(tmp)
            test_pending_recipe_cap(tmp)
            test_pending_result_type(tmp)
            test_invalid_job_view(tmp)
            test_numeric_fields_normalized(tmp)
            test_non_object_primary_falls_back(tmp)
            test_history_keeps_newest(tmp)
            test_record_action_bounds_strings()
    finally:
        _restore()
    print("ALL_SCORE_LOADER_DEFECTS_OK")


if __name__ == "__main__":
    main()

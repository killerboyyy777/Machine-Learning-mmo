"""Balance gate harness unit tests (#537): no server, no torch.

Covers the evaluation half only, which is the half that must be trusted:
the conservation identity, treasury/market/combat metric math, threshold
resolution and profile overrides, the report schema, the PASS/FAIL exit
code of ``evaluate``, cross-run determinism, and the scenario matrix's
declared skips.

Run from the repo root:  python tests/test_balance_harness.py
"""

import asyncio
import contextlib
import copy
import io
import json
import math
import os
import sys
import tempfile
import urllib.error
from types import SimpleNamespace

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

import ml.balance as bal  # noqa: E402


def _player(name, deaths, level=1, wild_deaths=None, civ_deaths=None, kills=None):
    if wild_deaths is None and civ_deaths is None:
        civ_deaths = deaths // 2
    return {
        "name": name,
        "level": level,
        "deaths": deaths,
        "kills": deaths * 2 if kills is None else kills,
        "wild_deaths": (
            deaths - (civ_deaths or 0) if wild_deaths is None else wild_deaths
        ),
        "civ_deaths": civ_deaths or 0,
        "gold": 5,
    }


def make_samples(alive=8, final_deaths=(2, 2), craft_seq=(1,)):
    """Three samples: spawn, steady state, end. Two tracked players."""
    base = {
        "server": {"players_online": 2},
        "market": {
            "reserve": 500.0,
            "tax_effective_pct": 22.22,
            "trade_count": 0,
            "sunk_lifetime": 0.0,
            "orders": [],
            "bids": [],
            "history": [],
        },
        "quests": {"completions": {"wolf": 0}},
        "craft_history": [],
        "dungeon_clears": {"solo_clears": 0, "group_clears": 0},
        "scores": [],
        "npc_ai": {
            "since": 1000.0,
            "aggro_acquired": 5,
            "target_switched": 2,
            "target_cleared": 1,
            "leash_broken": 1,
            "flee_started": 2,
            "flee_succeeded": 1,
            "time_in_combat_s": 12.5,
        },
    }

    def sample(
        t, deaths, treasury, sunk, trades, orders=(), bids=(), history=(), craft=()
    ):
        state = copy.deepcopy(base)
        state["players"] = [
            _player("alpha", deaths[0]),
            _player("beta", deaths[1]),
        ]
        state["market"].update(
            market_treasury=treasury,
            treasury=treasury,
            sunk_lifetime=sunk,
            trade_count=trades,
            orders=list(orders),
            bids=list(bids),
            history=list(history),
        )
        state["craft_history"] = [{"seq": seq} for seq in craft]
        state["quests"] = {"completions": {"wolf": int(trades)}}
        return {
            "t": t,
            "alive": alive,
            "episodes": int(t // 100),
            "state": state,
            "tables": {"treasury": treasury, "treasury_lifetime": sunk},
        }

    book_ask = [{"item": "Wolf Pelt", "price": 110.0}]
    book_bid = [{"item": "Wolf Pelt", "price": 100.0}]
    trades = [{"buyer": "alpha", "seller": "beta", "item": "Wolf Pelt", "price": 100}]
    return [
        sample(0.0, (0, 0), 500.0, 0.0, 0),
        sample(1800.0, (1, 1), 500.0, 10.0, 6, book_ask, book_bid, trades),
        sample(
            2400.0,
            final_deaths,
            500.0,
            15.0,
            12,
            book_ask,
            book_bid,
            trades,
            craft=craft_seq,
        ),
    ]


LEDGER = {
    "items": {"created": 10, "consumed": 3, "destroyed": 1, "held": 6},
    "gold": {"created": 100, "consumed": 20, "destroyed": 10, "held": 70},
    "craft_input_loss": 0,
    "negative_inventory": 0,
    "craft_refunded_total": 3,
    "craft_escrowed_total": 5,
}

TELEMETRY = {"companion_damage_share_pct": 25.0}

# What the guild probe leaves in /api/state while its vault still holds gold
# and an item: deposit 6, withdraw 2, six audit entries, two members.
GUILD_PEAK = {
    "count": 1,
    "members_total": 2,
    "online_members": 2,
    "largest": 2,
    "vault_gold_total": 4,
    "vault_items_total": 1,
    "invites_pending": 0,
    "audit_entries": 6,
    "vault_gold_in_total": 6,
    "vault_gold_out_total": 2,
    "audit_entries_written": 6,
}
GUILD_PROBE = {
    "guild": "Probe Guild 700001234",
    "item": "Iron Ore",
    "steps": 15,
    "completed": True,
    "gold_conserved": True,
    "problems": [],
    "skipped": "",
    "error": "",
}

# What the arena probe leaves behind after two scripted matches (#656): the
# rating delta is a transfer, and no gold, item or death counter moved.
ARENA_PROBE = {
    "pairs_matched": True,
    "matches_completed": 2,
    "rating_delta_sum": 0.0,
    "rating_conserved": True,
    "gold_delta": 0.0,
    "items_delta": 0,
    "deaths_delta": 0,
    "civ_deaths_delta": 0,
    "wild_deaths_delta": 0,
    "determinism": True,
    "fingerprint": "0f1e2d3c4b5a6978",
    "fingerprint_second": "0f1e2d3c4b5a6978",
    "steps": 18,
    "problems": [],
    "skipped": False,
    "skip_reason": None,
    "error": None,
}

ARENA_SNAPSHOT = {
    "version": 1,
    "queues": {"1v1": 0, "2v2": 0},
    "live": [],
    "ladder": [],
    "ladder_size": 8,
    "ranked_size": 0,
    "provisional_size": 8,
    "min_matches": 5,
    "recent": [],
    "rating_clamps": 0,
}


def with_arena(samples, probe=None):
    """Attach the probe's ledger to the final sample, the way ``collect`` does.

    In place on purpose: the arena probe runs before the closing sample, so
    its rows share that timestamp and do not stretch the run's agent-hours.
    """
    samples[-1]["state"]["arena"] = dict(ARENA_SNAPSHOT)
    samples[-1]["state"]["arena_probe"] = dict(ARENA_PROBE if probe is None else probe)
    return samples


def with_guilds(samples, peak=None, probe=None, empty_after=False):
    """Add the probe's peak sample, the way ``collect`` does."""
    sample = copy.deepcopy(samples[-1])
    sample["t"] = round(sample["t"] + 10.0, 1)
    sample["state"]["guilds"] = dict(GUILD_PEAK if peak is None else peak)
    sample["state"]["guild_probe"] = dict(GUILD_PROBE if probe is None else probe)
    samples.append(sample)
    if empty_after:
        # The probe disbands, so the last sample always shows an empty world.
        final = copy.deepcopy(sample)
        final["t"] = round(sample["t"] + 10.0, 1)
        final["state"]["guilds"] = {
            "count": 0,
            "members_total": 0,
            "online_members": 0,
            "largest": 0,
            "vault_gold_total": 0,
            "vault_items_total": 0,
            "invites_pending": 0,
            "audit_entries": 0,
            "vault_gold_in_total": 6,
            "vault_gold_out_total": 6,
            "audit_entries_written": 8,
        }
        samples.append(final)
    return samples


def make_measurements(profile="smoke", seed=700, alive=8):
    samples = with_arena(with_guilds(make_samples(alive=alive)))
    telemetry = dict(TELEMETRY)
    telemetry.update(bal._telemetry(samples))
    return {
        "meta": {"profile": profile, "seed": seed, "agents": 10, "duration_s": 2400},
        "samples": samples,
        "derived": bal.derive(samples, LEDGER, telemetry),
    }


def _failing(report):
    return set(report["summary"]["failing"])


# --- conservation math ------------------------------------------------------


def test_conservation_identity():
    assert bal.conservation_drift(10, 3, 1, 6) == 0
    assert bal.conservation_drift(10, 3, 1, 7) == -1
    assert bal.conservation_drift(10, 3, 1, 5) == 1
    leaked = dict(
        LEDGER, items={"created": 10, "consumed": 3, "destroyed": 1, "held": 6.5}
    )
    derived = bal.derive(make_samples(), leaked, TELEMETRY)
    assert derived["conservation"]["items_drift"] == -0.5
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": derived},
        bal.load_thresholds(profile="smoke"),
        "smoke",
        700,
    )
    # -0.5 is as wrong as +0.5: the identity allows no drift either way.
    assert "conservation.items_drift" in _failing(report)
    # Both signs fail for gold too: a dropped mint is negative drift, and a
    # double-counted held store is positive. The band is symmetric.
    leaked = dict(
        LEDGER, gold={"created": 100, "consumed": 20, "destroyed": 10, "held": 71}
    )
    derived = bal.derive(make_samples(), leaked, TELEMETRY)
    assert derived["conservation"]["gold_drift"] == -1
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": derived},
        bal.load_thresholds(profile="smoke"),
        "smoke",
        700,
    )
    assert "conservation.gold_drift" in _failing(report)
    print("CONSERVATION_IDENTITY_OK")


# --- derive ---------------------------------------------------------------


def test_derive_metrics():
    derived = bal.derive(make_samples(), LEDGER, TELEMETRY)
    assert derived["treasury"]["reserve"] == 500.0
    assert derived["treasury"]["sunk_start"] == 0.0
    assert derived["treasury"]["sunk_end"] == 15.0
    assert derived["treasury"]["tax_effective_pct"] == 22.22
    assert derived["treasury"]["series"][-1] == {"t": 2400.0, "value": 500.0}
    assert derived["treasury"]["end_equals_reserve"] is True
    # Two players x 2400s = 1.333 agent-hours; four deaths => 3.0/h.
    assert derived["combat"]["deaths"] == 4
    assert abs(derived["combat"]["agent_hours"] - 1.333) < 0.01
    assert abs(derived["combat"]["deaths_per_hour"] - 3.0) < 0.01
    # Traffic splits evenly: two deaths in wild rooms, two in civilian ones.
    assert abs(derived["combat"]["wild_deaths_per_hour"] - 1.5) < 0.01
    assert abs(derived["combat"]["civ_deaths_per_hour"] - 1.5) < 0.01
    assert derived["combat"]["civ_death_share_pct"] == 50.0
    assert derived["combat"]["kills"] == 8
    assert derived["combat"]["deaths_per_kill"] == 0.5
    assert derived["combat"]["companion_damage_share_pct"] == 25.0
    # (ask 110, bid 100) => 9.52% spread; trade_count 0 -> 12.
    assert derived["market"]["median_spread_pct"] == 9.524
    assert derived["market"]["trade_volume"] == 12
    assert derived["market"]["wash_trades"] == 0
    assert derived["craft"]["completions"] == 1
    assert derived["craft"]["refund_excess"] == 0
    assert derived["progression"]["quest_completions"] == 12
    assert derived["liveness"]["min_alive"] == 8
    assert derived["liveness"]["final_alive"] == 8
    assert derived["determinism"]["fingerprint"]
    print("DERIVE_METRICS_OK")


def test_score_slope_from_leaderboard():
    # #1406: /api/state publishes leaderboard rows, not a total_score, so the
    # score board sum is the measurable source for the decline check.
    samples = make_samples()
    for index, sample in enumerate(samples):
        sample["state"]["scores"] = [
            {"name": "alpha", "level": 1, "score": 100.0 + index},
            {"name": "beta", "level": 1, "score": 50.0 + index},
        ]
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert abs(derived["stability"]["score_slope"] - 4.0 / 2400.0) < 1e-9, derived[
        "stability"
    ]
    assert bal._scale_score({"samples": samples}) == 154.0
    # An empty score board is no measurement, not a measured zero: the
    # stability band would otherwise fail a run that has no score rows.
    assert (
        bal.derive(make_samples(), LEDGER, TELEMETRY)["stability"]["score_slope"]
        is None
    )
    assert bal._scale_score({"samples": make_samples()}) is None

    measurements = make_measurements(profile="stability", alive=16)
    # The slope bands declare the stability profile's 24h horizon (#1492).
    measurements["meta"]["duration_s"] = bal.PROFILES["stability"]["duration_s"]
    for index, sample in enumerate(measurements["samples"]):
        sample["state"]["scores"] = [
            {"name": "alpha", "level": 1, "score": 100.0 - index}
        ]
    measurements["derived"] = bal.derive(
        measurements["samples"], LEDGER, bal._telemetry(measurements["samples"])
    )
    report = bal.evaluate_run(
        measurements, bal.load_thresholds(profile="stability"), "stability", 700
    )
    assert "stability.score_decline" in _failing(report), report["summary"]
    print("SCORE_SLOPE_OK")


def test_derive_without_players_does_not_crash():
    # A run whose samples carry no player roster (server restart mid-run,
    # bots all offline) must still derive; last_players defaults empty.
    samples = make_samples()
    for sample in samples:
        sample["state"]["players"] = []
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert derived["combat"]["deaths_per_hour"] is None
    assert derived["liveness"]["final_alive"] == 8
    print("DERIVE_NO_PLAYERS_OK")


def test_zone_deaths_accumulate_deltas():
    # Bot names are reused, so a run starts with lifetime counters already
    # on the books: only the growth inside the window may be scored.
    samples = make_samples()
    for index, sample in enumerate(samples):
        grew = 1 if index else 0
        for player in sample["state"]["players"]:
            player["deaths"] = 100 + grew
            player["wild_deaths"] = 60 + grew
            player["civ_deaths"] = 40
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert derived["combat"]["deaths"] == 2
    assert abs(derived["combat"]["wild_deaths_per_hour"] - 1.5) < 0.01
    assert derived["combat"]["civ_death_share_pct"] == 0.0
    print("ZONE_DEATH_DELTA_OK")


def test_missing_zone_counters_skip_not_fail():
    samples = make_samples()
    for sample in samples:
        for player in sample["state"]["players"]:
            player.pop("wild_deaths")
            player.pop("civ_deaths")
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert derived["combat"]["wild_deaths_per_hour"] is None
    assert derived["combat"]["civ_death_share_pct"] is None
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": derived},
        bal.load_thresholds(profile="smoke"),
        "smoke",
        700,
    )
    statuses = {c["id"]: c["status"] for c in report["checks"]}
    assert statuses["combat.civ_death_share"] == "skip"
    assert statuses["combat.wild_deaths_per_hour"] == "skip"
    print("ZONE_TELEMETRY_ABSENT_SKIP_OK")


def test_derive_without_ledger_skips_not_passes():
    derived = bal.derive(make_samples())
    assert derived["conservation"]["items_drift"] is None
    assert derived["craft"]["input_loss"] is None
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": derived},
        bal.load_thresholds(profile="smoke"),
        "smoke",
        700,
    )
    statuses = {c["id"]: c["status"] for c in report["checks"]}
    assert statuses["conservation.items_drift"] == "skip"
    assert statuses["conservation.gold_drift"] == "skip"
    # Absence of a ledger cannot turn the rest of the smoke gate green.
    assert "conservation.items_drift" not in _failing(report)
    print("NO_LEDGER_SKIP_OK")


def test_zero_craft_and_unexercised_sink():
    samples = make_samples(craft_seq=())
    for index, treasury in enumerate((0.0, 10.0, 17.0)):
        samples[index]["state"]["market"]["treasury"] = treasury
        samples[index]["state"]["market"]["sunk_lifetime"] = 0.0
        samples[index]["tables"]["treasury"] = treasury
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    # An empty feed is a measured zero, not missing data.
    assert derived["craft"]["completions"] == 0
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": derived},
        bal.load_thresholds(profile="smoke"),
        "smoke",
        700,
    )
    statuses = {c["id"]: c["status"] for c in report["checks"]}
    assert statuses["craft.completions"] == "pass"
    # Treasury never reached the reserve, so the sink path is untested.
    assert statuses["treasury.sink_grew"] == "skip"
    print("ZERO_CRAFT_SINK_SKIP_OK")


def test_wash_trade_detected():
    samples = make_samples()
    samples[-1]["state"]["market"]["history"] = [
        {"buyer": "alpha", "seller": "alpha", "item": "Wolf Pelt", "price": 5}
    ]
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert derived["market"]["wash_trades"] == 1
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": derived},
        bal.load_thresholds(profile="smoke"),
        "smoke",
        700,
    )
    assert "market.wash_trades" in _failing(report)
    print("WASH_TRADE_OK")


def test_wash_trades_accumulate_across_rolling_window():
    # Market history is a rolling window: a self-deal seen early must not
    # vanish when a later sample no longer carries it, and the same deal
    # seen again must not count twice. The two deals never share a sample,
    # so a per-sample max would report one.
    early = {
        "ts": 10.0,
        "buyer": "alpha",
        "seller": "alpha",
        "item": "Wolf Pelt",
        "price": 5,
    }
    late = {
        "ts": 20.0,
        "buyer": "beta",
        "seller": "beta",
        "item": "Wolf Pelt",
        "price": 5,
    }
    samples = make_samples()
    samples[0]["state"]["market"]["history"] = [early]
    samples[1]["state"]["market"]["history"] = [early]
    samples[2]["state"]["market"]["history"] = [late]
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert derived["market"]["wash_trades"] == 2
    print("WASH_TRADE_WINDOW_OK")


def test_derive_empty_samples_does_not_crash():
    # A dashboard outage right after preflight leaves no samples; the
    # report must still be writable instead of raising.
    derived = bal.derive([])
    assert derived["market"]["wash_trades"] == 0
    assert derived["craft"]["completions"] is None
    print("DERIVE_EMPTY_OK")


def test_craft_completions_baseline_existing_feed():
    # craft_history is the tail of a process-global feed, so entries in
    # the first sample predate the run and are not run completions.
    samples = make_samples()
    samples[0]["state"]["craft_history"] = [{"seq": s} for s in range(1, 21)]
    samples[1]["state"]["craft_history"] = [{"seq": s} for s in range(21, 41)]
    samples[2]["state"]["craft_history"] = [{"seq": s} for s in range(41, 61)]
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert derived["craft"]["completions"] == 40
    print("CRAFT_FEED_BASELINE_OK")


def test_craft_completions_rebase_on_restart():
    # #2120: a server restart resets the process-global sequence. The counter
    # must rebase instead of ignoring the new segment until it passes the old
    # maximum.
    samples = make_samples()
    samples[0]["state"]["craft_history"] = [{"seq": 20}]
    samples[1]["state"]["craft_history"] = [{"seq": 25}]
    samples[2]["state"]["craft_history"] = [{"seq": 2}]
    extra = copy.deepcopy(samples[2])
    extra["t"] = samples[2]["t"] + 60.0
    extra["state"]["craft_history"] = [{"seq": 4}]
    samples.append(extra)
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    # 20 -> 25 is 5. The restarted process counts from zero, so the seq 2
    # sample is 2 completions, then 2 -> 4 adds 2 more.
    assert derived["craft"]["completions"] == 9, derived["craft"]
    print("CRAFT_FEED_RESTART_OK")


def test_population_ratio_counts_collapse_to_zero():
    # #2118: /api/state lists only logged-in players, so 0 is a normal sample.
    # Dropping zeros made a run that lost every player report ratio 1.0.
    samples = make_samples()
    for sample, online in zip(samples, (4, 4, 0), strict=True):
        sample["state"]["players"] = [_player(f"p{i}", 0) for i in range(online)]
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert derived["stability"]["population_ratio"] == 0.0, derived["stability"]

    # Leading zeros are the pre-spawn window, not a collapse: skip only those.
    for sample, online in zip(samples, (0, 4, 4), strict=True):
        sample["state"]["players"] = [_player(f"p{i}", 0) for i in range(online)]
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert derived["stability"]["population_ratio"] == 1.0, derived["stability"]

    # The post-run closing sample has no logged-in players because the
    # conductor already tore the agents down; it is not a collapse.
    for sample, online in zip(samples, (4, 4, 0), strict=True):
        sample["state"]["players"] = [_player(f"p{i}", 0) for i in range(online)]
    samples[-1]["closing"] = True
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert derived["stability"]["population_ratio"] == 1.0, derived["stability"]

    # No player in any sample is not a pass either.
    for sample in samples:
        sample["state"]["players"] = []
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert derived["stability"]["population_ratio"] == 0.0, derived["stability"]
    print("POPULATION_RATIO_ZERO_OK")


def test_trimmed_history_keeps_wash_trade_fields():
    # #2112: derive() keys a wash trade on ts, tax and payout; trimming them
    # collapsed distinct self-trades into one.
    samples = make_samples()
    state = samples[-1]["state"]
    state["market"]["history"] = [
        {
            "ts": 1001,
            "buyer": "alpha",
            "seller": "alpha",
            "item": "Wolf Pelt",
            "price": 5,
            "tax": 0,
            "payout": 5,
        },
        {
            "ts": 1002,
            "buyer": "alpha",
            "seller": "alpha",
            "item": "Wolf Pelt",
            "price": 5,
            "tax": 0,
            "payout": 5,
        },
    ]
    trimmed = bal._trim_state(state)
    row = trimmed["market"]["history"][0]
    for field in ("ts", "tax", "payout"):
        assert row.get(field) is not None, (field, row)
    derived = bal.derive([{"t": 0.0, "state": trimmed}])
    assert derived["market"]["wash_trades"] == 2, derived["market"]
    print("TRIMMED_HISTORY_WASH_OK")


# --- evaluation / report schema -------------------------------------------


def test_evaluate_pass_and_schema():
    measurements = make_measurements()
    thresholds = bal.load_thresholds(profile="smoke")
    report = bal.evaluate_run(measurements, thresholds, "smoke", 700)
    assert report["verdict"] == "PASS", report["summary"]
    assert set(report) >= {"seed", "verdict", "checks", "scenarios", "summary"}
    assert report["summary"]["fail"] == 0
    ids = {check["id"] for check in report["checks"]}
    for expected in (
        "conservation.items_drift",
        "treasury.convergence",
        "treasury.reserve_floor",
        "treasury.reserve_ceiling",
        "combat.civ_deaths_per_hour",
        "combat.civ_death_share",
        "combat.wild_deaths_per_hour",
        "combat.deaths_per_kill",
        "craft.completions",
        "market.median_spread",
        "liveness.min_agents",
    ):
        assert expected in ids, expected
    for check in report["checks"]:
        assert set(check) >= {
            "id",
            "scenario",
            "metric",
            "op",
            "value",
            "limit",
            "status",
            "blocking",
            "provisional",
        }
        assert check["status"] in ("pass", "fail", "skip")

    profile = bal.evaluate_profile(
        [{"seed": 700, "measurements": measurements}], thresholds, "smoke"
    )
    assert profile["schema"] == bal.REPORT_SCHEMA
    assert profile["profile"] == "smoke"
    assert profile["provisional_thresholds"] is True
    assert profile["thresholds"]["treasury"]["band_pct_of_reserve"] == 10.0
    assert profile["seeds"] == [700]
    assert profile["summary"]["verdict"] == "PASS"
    assert profile["scenarios"]
    print("EVALUATE_PASS_SCHEMA_OK")


def test_evaluate_fail_paths():
    measurements = make_measurements()
    derived = copy.deepcopy(measurements["derived"])
    derived["combat"]["civ_death_share_pct"] = 99.0
    derived["market"]["median_spread_pct"] = 40.0
    derived["treasury"]["reserve"] = 1000.0
    broken = dict(measurements, derived=derived)
    report = bal.evaluate_run(
        broken, bal.load_thresholds(profile="smoke"), "smoke", 700
    )
    failing = _failing(report)
    assert report["verdict"] == "FAIL"
    assert {
        "combat.civ_death_share",
        "market.median_spread",
    } <= failing, failing
    # The treasury reserve is wrong but the run is too short to prove it
    # never converges, so the band is inconclusive rather than a failure.
    rows = {row["id"]: row for row in report["checks"]}
    assert rows["treasury.convergence"]["status"] == "skip", rows[
        "treasury.convergence"
    ]
    assert report["summary"]["fail"] == len(failing)
    print("EVALUATE_FAIL_OK")


def test_empty_run_cannot_pass_gate():
    empty = {"meta": {"profile": "smoke", "seed": 700}, "samples": [], "derived": {}}
    report = bal.evaluate_run(empty, bal.load_thresholds(profile="smoke"), "smoke", 700)
    assert report["verdict"] == "FAIL"
    failing = _failing(report)
    for scenario in ("combat", "craft", "market", "liveness"):
        assert f"coverage.{scenario}" in failing, (scenario, failing)
    # Economy's thresholds need a 30-minute window, so smoke records it as
    # observed/skipped instead of failing coverage on a 10-minute run.
    assert "coverage.economy" not in failing
    print("EMPTY_RUN_FAILS_OK")


def test_gate_coverage_guard():
    # Every scenario the gate claims to cover must fail on an empty run.
    # Without this, a scenario can silently drop out of coverage and the
    # gate passes on absence of evidence (#589).
    empty = {"meta": {"profile": "gate", "seed": 700}, "samples": [], "derived": {}}
    report = bal.evaluate_run(empty, bal.load_thresholds(profile="gate"), "gate", 700)
    failing = _failing(report)
    for scenario in bal.PROFILES["gate"]["coverage"]:
        assert f"coverage.{scenario}" in failing, (scenario, failing)
    # npc_ai_v2 landed with #536 and measures in the gate now; on an empty
    # run it is still skipped for lack of telemetry, and the guard names that.
    row = next(r for r in report["scenarios"] if r["name"] == "npc_ai_v2")
    assert row["status"] == "skipped"
    assert "no measurement" in row["reason"], row
    print("GATE_COVERAGE_GUARD_OK")


def test_horizon_band_boundary():
    measurements = make_measurements(profile="gate", alive=16)
    thresholds = bal.load_thresholds(profile="gate")
    # The treasury bands need their 30 minute convergence window: a 10 minute
    # horizon cannot exercise them, so they skip with a reason, not fail.
    measurements["meta"]["duration_s"] = 600
    short = bal.evaluate_run(measurements, thresholds, "gate", 700)
    rows = {row["id"]: row for row in short["checks"]}
    for check_id in (
        "treasury.convergence",
        "treasury.reserve_floor",
        "treasury.reserve_ceiling",
        "treasury.end_probe",
        "treasury.sink_grew",
        "treasury.not_monotonic",
    ):
        row = rows[check_id]
        assert row["status"] == "skip", row
        assert row["out_of_horizon"] is True, row
        assert row["blocking"] is False, row
        assert "1800s" in row["detail"] and "600s" in row["detail"], row

    # Inside the 4h gate horizon the same bands are scored normally.
    measurements["meta"]["duration_s"] = 14400
    long = bal.evaluate_run(measurements, thresholds, "gate", 700)
    rows = {row["id"]: row for row in long["checks"]}
    for check_id in (
        "treasury.convergence",
        "treasury.reserve_floor",
        "treasury.reserve_ceiling",
        "treasury.end_probe",
        "treasury.sink_grew",
        "treasury.not_monotonic",
    ):
        assert rows[check_id]["status"] == "pass", rows[check_id]
        assert "out_of_horizon" not in rows[check_id], rows[check_id]
    print("HORIZON_BAND_BOUNDARY_OK")


def test_horizon_coverage_boundary():
    # Mirrors the 6h bank-interest band (#1489): at 4h it is out of horizon
    # and its coverage row must not fail; at 12h the same band is scored.
    measurements = make_measurements(profile="gate", alive=16)
    thresholds = bal.load_thresholds(profile="gate")
    saved = dict(bal.CHECK_MIN_ELAPSED_S)
    try:
        for check in bal.CHECKS:
            if check[1] == "economy":
                bal.CHECK_MIN_ELAPSED_S[check[0]] = 21600.0
        measurements["meta"]["duration_s"] = 14400
        short = bal.evaluate_profile(
            [{"seed": 700, "measurements": measurements}], thresholds, "gate"
        )
        assert "coverage.economy" not in _failing(short), short["summary"]
        row = next(r for r in short["coverage"]["scenarios"] if r["name"] == "economy")
        assert row["status"] == "out_of_horizon", row
        assert row["min_elapsed_s"] == 21600.0, row

        measurements["meta"]["duration_s"] = 43200
        long = bal.evaluate_profile(
            [{"seed": 700, "measurements": measurements}], thresholds, "gate"
        )
        row = next(r for r in long["coverage"]["scenarios"] if r["name"] == "economy")
        assert row["status"] == "scored", row
        assert row["evaluated"] >= 1, row
        assert not row["out_of_horizon"], row
    finally:
        bal.CHECK_MIN_ELAPSED_S.clear()
        bal.CHECK_MIN_ELAPSED_S.update(saved)
    print("HORIZON_COVERAGE_BOUNDARY_OK")


def test_in_horizon_skip_still_blocks_coverage():
    # An empty 4h gate is inside the treasury horizon, so its skips are not
    # excused: the economy coverage row still fails.
    empty = {
        "meta": {"profile": "gate", "seed": 700, "duration_s": 14400},
        "samples": [],
        "derived": {},
    }
    report = bal.evaluate_run(empty, bal.load_thresholds(profile="gate"), "gate", 700)
    rows = {row["id"]: row for row in report["checks"]}
    assert rows["treasury.convergence"]["status"] == "skip", rows[
        "treasury.convergence"
    ]
    assert not rows["treasury.convergence"].get("out_of_horizon"), rows[
        "treasury.convergence"
    ]
    row = next(r for r in report["coverage"]["scenarios"] if r["name"] == "economy")
    assert row["status"] == "skipped", row
    assert "coverage.economy" in _failing(report), report["summary"]
    print("IN_HORIZON_SKIP_BLOCKS_COVERAGE_OK")


def test_stability_slope_below_horizon_is_not_a_coverage_failure():
    # The slope row is appended after the scenario rows are normally built;
    # excusing it must also excuse its scenario or coverage still fails.
    measurements = make_measurements(profile="stability", alive=16)
    measurements["meta"]["duration_s"] = 14400
    for index, sample in enumerate(measurements["samples"]):
        sample["state"]["scores"] = [
            {"name": "alpha", "level": 1, "score": 100.0 - index}
        ]
    measurements["derived"] = bal.derive(
        measurements["samples"], LEDGER, bal._telemetry(measurements["samples"])
    )
    report = bal.evaluate_run(
        measurements, bal.load_thresholds(profile="stability"), "stability", 700
    )
    rows = {row["id"]: row for row in report["checks"]}
    slope = rows["stability.score_decline"]
    assert slope["status"] == "skip", slope
    assert slope["out_of_horizon"] is True, slope
    assert slope["blocking"] is False, slope
    assert "coverage.progression" not in _failing(report), report["summary"]
    row = next(r for r in report["coverage"]["scenarios"] if r["name"] == "progression")
    assert row["status"] == "out_of_horizon", row
    print("STABILITY_SLOPE_BELOW_HORIZON_OK")


def test_stability_24h_scores_the_slope_bands():
    # The campaign H3 profile must score the same slope bands as stability:
    # a bad slope there is a false PASS if the block keys on the old name.
    measurements = make_measurements(profile="stability-24h", alive=16)
    measurements["meta"]["duration_s"] = bal.PROFILES["stability-24h"]["duration_s"]
    measurements["derived"]["stability"].update(
        economic_slope=-0.0005,
        level_slope=-0.0005,
        score_slope=-0.0005,
        population_ratio=0.75,
    )
    report = bal.evaluate_run(
        measurements,
        bal.load_thresholds(profile="stability-24h"),
        "stability-24h",
        700,
    )
    failing = _failing(report)
    for check_id in (
        "stability.economic_drift",
        "stability.level_decline",
        "stability.score_decline",
        "stability.population_vitality",
    ):
        assert check_id in failing, (check_id, failing)
    print("STABILITY_24H_SLOPES_OK")


def test_mixed_horizons_keep_a_long_run_failure():
    # One short and one long stored run: the long seed's failed band decides
    # the median instead of hiding behind the short seed's horizon skip.
    short = make_measurements(profile="gate", alive=16)
    short["meta"]["duration_s"] = 600
    long = make_measurements(profile="gate", alive=16)
    long["meta"]["duration_s"] = 14400
    # The long seed never converges: its own end is past the time limit.
    long["derived"]["treasury"]["series"] = [
        {"t": 0.0, "value": 400.0},
        {"t": 14400.0, "value": 440.0},
    ]
    report = bal.evaluate_profile(
        [
            {"seed": 700, "measurements": short},
            {"seed": 701, "measurements": long},
        ],
        bal.load_thresholds(profile="gate"),
        "gate",
    )
    rows = {row["id"]: row for row in report["checks"]}
    median = rows["treasury.convergence.median"]
    assert median["status"] == "fail", median
    assert median["blocking"] is True, median
    assert report["summary"]["verdict"] == "FAIL", report["summary"]
    print("MIXED_HORIZON_KEEPS_FAILURE_OK")


# --- 1.0 campaign profiles and index ---------------------------------------


def _campaign_args(tmp):
    return SimpleNamespace(
        url="ws://127.0.0.1:8765",
        http_url="http://127.0.0.1:8766",
        gm_url="ws://127.0.0.1:8767",
        sample_every=30.0,
        arrivals=5.0,
        lifetime=15,
        reward_mode="score",
        max_steps=500,
        step_timeout=30.0,
        run_dir=tmp,
        out_dir=tmp,
        out=None,
        commit="abc1234",
        thresholds=None,
        agents=None,
        duration=None,
    )


def _campaign_measurements(profile, seed):
    measurements = make_measurements(profile=profile, seed=seed, alive=16)
    measurements["meta"]["duration_s"] = bal.PROFILES[profile]["duration_s"]
    measurements["derived"]["acquisition"]["drop_rate"] = 0.5
    # A share the horizon model accepts at every campaign horizon.
    measurements["derived"]["combat"]["companion_damage_share_pct"] = 33.0
    if profile == "stability-24h":
        measurements["derived"]["stability"].update(
            economic_slope=0.001,
            level_slope=0.001,
            score_slope=0.001,
            population_ratio=1.0,
        )
    return measurements


def test_campaign_profiles():
    assert bal.PROFILES["determinism-1h"]["duration_s"] == 3600.0
    assert bal.PROFILES["determinism-1h"]["seeds"] == (700, 701)
    assert bal.PROFILES["determinism-1h"]["coverage"] == ("determinism",)
    assert bal.PROFILES["gate-12h"]["duration_s"] == 43200.0
    assert bal.PROFILES["gate-12h"]["seeds"] == (700, 701, 702, 703, 704)
    assert bal.PROFILES["gate-12h"]["coverage"] == bal.PROFILES["gate"]["coverage"]
    assert bal.PROFILES["stability-24h"]["duration_s"] == 86400.0
    assert bal.PROFILES["stability-24h"]["coverage"] == bal.PROFILES["gate"]["coverage"]
    # The slope floors are a not-declining floor, not a growth demand, and no
    # profile override moves them.
    assert bal.load_thresholds(profile="stability-24h")["stability"] == {
        "economic_slope_max": -1e-4,
        "level_slope_max": -1e-4,
        "score_slope_max": -1e-4,
        "min_population_ratio": 0.8,
    }
    assert bal.PROFILES["endurance-72h"]["duration_s"] == 259200.0
    assert bal.PROFILES["endurance-72h"]["seeds"] == (700,)
    assert set(bal.PROFILES["endurance-72h"]["coverage"]) == {
        "economy",
        "combat",
        "liveness",
    }
    for name, spec in bal.PROFILES.items():
        assert set(spec["coverage"]) <= set(spec["scenarios"]), name
    core = bal.CAMPAIGNS["core"]
    assert [horizon["id"] for horizon in core] == ["H0", "H1", "H2", "H3", "H4"]
    assert core[0]["repeats"] == 2
    assert {horizon["profile"] for horizon in core} == {
        "determinism-1h",
        "gate",
        "gate-12h",
        "stability-24h",
        "endurance-72h",
    }
    print("CAMPAIGN_PROFILES_OK")


def test_campaign_index():
    calls = []

    async def fake_collect(args, profile, seed):
        calls.append((profile, seed))
        return _campaign_measurements(profile, seed)

    original = bal.collect
    bal.collect = fake_collect
    try:
        with tempfile.TemporaryDirectory() as tmp:
            code = asyncio.run(bal._campaign(_campaign_args(tmp), "core"))
            assert code == 0
            with open(os.path.join(tmp, "campaign-core.json"), encoding="utf-8") as fh:
                index = json.load(fh)
            assert index["schema"] == bal.CAMPAIGN_SCHEMA
            assert index["campaign"] == "core"
            assert index["commit"] == "abc1234"
            assert index["config_hash"]
            assert index["verdict"] == "PASS"
            assert index["stopped_at"] is None
            assert [row["id"] for row in index["horizons"]] == [
                "H0",
                "H1",
                "H2",
                "H3",
                "H4",
            ]
            h0 = index["horizons"][0]
            assert h0["repeats"] == 2
            assert h0["seeds"] == [700, 701]
            assert [run["seed"] for run in h0["runs"]] == [700, 700, 701, 701]
            # Repeats share a seed but must never share a measurement file.
            assert len({run["measurements"] for run in h0["runs"]}) == 4
            for row in index["horizons"]:
                assert row["verdict"] == "PASS", row
                assert os.path.isfile(row["report"]), row
                for run in row["runs"]:
                    assert os.path.isfile(run["measurements"]), run
            # 4 determinism runs, then 3 + 5 + 3 + 1 gate-family runs.
            assert len(calls) == 16, calls
    finally:
        bal.collect = original
    print("CAMPAIGN_INDEX_OK")


def test_campaign_stops_after_a_failing_horizon():
    async def fake_collect(args, profile, seed):
        measurements = _campaign_measurements(profile, seed)
        if profile == "gate":
            measurements["derived"]["combat"]["civ_death_share_pct"] = 99.0
        return measurements

    original = bal.collect
    bal.collect = fake_collect
    try:
        with tempfile.TemporaryDirectory() as tmp:
            code = asyncio.run(bal._campaign(_campaign_args(tmp), "core"))
            assert code == 1
            with open(os.path.join(tmp, "campaign-core.json"), encoding="utf-8") as fh:
                index = json.load(fh)
            assert index["verdict"] == "FAIL"
            assert index["stopped_at"] == "H1"
            assert [row["status"] for row in index["horizons"]] == [
                "pass",
                "fail",
                "not_run",
                "not_run",
                "not_run",
            ]
    finally:
        bal.collect = original
    print("CAMPAIGN_STOPS_ON_FAILURE_OK")


def test_acquisition_telemetry_survives_trim_and_derive():
    # A counter added to /api/state must reach derive() through _trim_state;
    # the trim is the silent-drop site this test pins down.
    samples = make_samples()
    acquisition = {
        "sources": {
            "boss": {
                "earned": 3,
                "attempts": 6,
                "first_earn_at": 123.0,
                "first_earn_s": 45.0,
            },
            "craft": {
                "earned": 1,
                "attempts": 4,
                "first_earn_at": 200.0,
                "first_earn_s": 300.0,
            },
            "shop": {
                "earned": 1,
                "attempts": 2,
                "first_earn_at": 400.0,
                "first_earn_s": 900.0,
            },
            "adopt": {
                "earned": 2,
                "attempts": 3,
                "first_earn_at": 500.0,
                "first_earn_s": 1200.0,
            },
        },
        "adoptions": {"earned": 2, "gm": 0},
        "craft_cost_ratio": 0.92,
        "not_in_build": {"quest": "no quest rewards a companion deed"},
    }
    samples[-1]["state"]["acquisition"] = acquisition
    trimmed = bal._trim_state(samples[-1]["state"])
    assert trimmed["acquisition"] == acquisition
    telemetry = bal._telemetry(samples)
    assert telemetry["drop_rate"] == 0.5
    assert telemetry["craft_cost_ratio"] == 0.92
    assert telemetry["shop_time_to_earn_s"] == 900.0
    derived = bal.derive(samples, LEDGER, telemetry)
    assert derived["acquisition"]["drop_rate"] == 0.5
    assert derived["acquisition"]["sources"]["boss"]["earned"] == 3
    assert derived["acquisition"]["adoptions"]["gm"] == 0
    assert derived["acquisition"]["not_in_build"]["quest"]
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": derived},
        bal.load_thresholds(profile="gate"),
        "gate",
        700,
    )
    rows = {row["id"]: row for row in report["checks"]}
    assert "acquisition.drop_rate" not in rows
    assert ("acquisition", "acquisition.drop_rate") in bal.OBSERVATIONS
    assert "coverage.acquisition" not in _failing(report)
    print("ACQUISITION_TELEMETRY_OK")


def test_death_log_survives_trim_and_attributes_deaths():
    samples = make_samples()
    first = {
        "t": 100.1,
        "player": "alpha",
        "level": 4,
        "room": "wild_woods",
        "killer": "Dire Wolf",
        "killer_room": "wild_woods",
        "dmg": 12,
        "hp_before": 8,
    }
    second = dict(first, t=101.2, player="beta", room="old_town", killer="Guard")
    samples[0]["state"]["death_log"] = [first]
    samples[1]["state"]["death_log"] = [first, second]
    samples[2]["state"]["death_log"] = [first, second]

    trimmed = bal._trim_state(samples[1]["state"])
    assert trimmed["death_log"] == [first, second]
    telemetry = bal._telemetry(samples)
    assert telemetry["death_attribution"]["count"] == 2
    assert telemetry["death_attribution"]["by_room"] == {
        "old_town": 1,
        "wild_woods": 1,
    }
    assert telemetry["death_attribution"]["by_killer"] == {
        "Dire Wolf": 1,
        "Guard": 1,
    }
    derived = bal.derive(samples, LEDGER, telemetry)
    assert derived["combat"]["death_attribution"] == telemetry["death_attribution"]
    print("DEATH_LOG_ATTRIBUTION_OK")


def test_death_log_is_bounded_deduplicated_and_restart_safe():
    samples = make_samples()
    rows = [
        {
            "id": f"boot-a:{i}",
            "t": 1.0,
            "player": f"player-{i}",
            "room": "same_room" if i % 2 else "other_room",
            "killer": None if i % 2 else "Wolf",
        }
        for i in range(401)
    ]
    state = dict(samples[0]["state"], death_log=rows + ["not-an-event"])
    seen = set()
    first = bal._trim_state(state, seen)
    second = bal._trim_state(state, seen)
    assert len(first["death_log"]) == 399
    assert second["death_log"] == []
    assert first["death_log"][0]["id"] == "boot-a:2"
    assert first["death_log"][-1]["id"] == "boot-a:400"

    restarted = dict(samples[1])
    restarted["state"] = dict(
        samples[1]["state"],
        death_log=[
            {
                "id": "boot-b:1",
                "t": 1.0,
                "player": "player-0",
                "room": "same_room",
                "killer": None,
            }
        ],
    )
    samples = [
        {"state": {"death_log": [first["death_log"][0]]}},
        restarted,
    ]
    attribution = bal._death_attribution(samples)
    assert attribution["count"] == 2
    assert attribution["by_room"] == {"other_room": 1, "same_room": 1}
    assert attribution["by_killer"] == {"Wolf": 1, "unknown": 1}
    assert "events" not in attribution
    print("DEATH_LOG_BOUNDS_AND_IDS_OK")


def test_death_attribution_tie_order_is_stable():
    samples = [
        {
            "state": {
                "death_log": [
                    {"id": "1", "room": "z_room", "killer": "Wolf"},
                    {"id": "2", "room": "a_room", "killer": "Bear"},
                ]
            }
        }
    ]
    result = bal._death_attribution(samples)
    assert list(result["by_room"]) == ["a_room", "z_room"]
    assert list(result["by_killer"]) == ["Bear", "Wolf"]
    print("DEATH_ATTRIBUTION_TIE_ORDER_OK")


def test_npc_ai_telemetry_survives_trim_and_derive():
    # The same pin for the NPC AI v2 counters: they must reach derive() from
    # a sample state just like acquisition's do, or the gate measures zero.
    samples = make_samples()
    npc_ai = {
        "since": 1000.0,
        "aggro_acquired": 5,
        "target_switched": 2,
        "target_cleared": 1,
        "leash_broken": 1,
        "flee_started": 2,
        "flee_succeeded": 1,
        "time_in_combat_s": 12.5,
    }
    samples[-1]["state"]["npc_ai"] = npc_ai
    trimmed = bal._trim_state(samples[-1]["state"])
    assert trimmed["npc_ai"] == npc_ai
    telemetry = bal._telemetry(samples)
    assert telemetry["npc_ai"]["aggro_acquired"] == 5
    derived = bal.derive(samples, LEDGER, telemetry)
    npc_ai_v2 = derived["npc_ai_v2"]
    assert npc_ai_v2["telemetry_present"] is True
    assert npc_ai_v2["aggro_acquired"] == 5
    assert npc_ai_v2["leash_broken"] == 1
    assert npc_ai_v2["flee_delta"] == -1.0
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": derived},
        bal.load_thresholds(profile="gate"),
        "gate",
        700,
    )
    rows = {row["id"]: row for row in report["checks"]}
    assert rows["npc_ai_v2.telemetry_present"]["status"] == "pass"
    assert rows["npc_ai_v2.aggro_acquired"]["status"] == "pass"
    assert rows["npc_ai_v2.flee_consistency"]["status"] == "pass"
    assert "coverage.npc_ai_v2" not in _failing(report)
    print("NPC_AI_TELEMETRY_OK")


def test_guilds_telemetry_survives_trim_and_derive():
    # The same pin as acquisition, plus the peak rule: the probe disbands, so
    # the last sample is an empty world and must not be the one that counts.
    samples = with_guilds(make_samples(), empty_after=True)
    trimmed = bal._trim_state(samples[-2]["state"])
    assert trimmed["guilds"] == GUILD_PEAK
    assert trimmed["guild_probe"]["gold_conserved"] is True
    telemetry = bal._telemetry(samples)
    assert telemetry["guilds"]["count"] == 1
    assert telemetry["guilds"]["vault_gold_out_total"] == 2
    derived = bal.derive(samples, LEDGER, dict(TELEMETRY, **telemetry))
    guilds = derived["guilds"]
    assert guilds["count"] == 1
    assert guilds["members"] == 2
    assert guilds["vault_gold_in"] == 6
    assert guilds["vault_gold_out"] == 2
    assert guilds["vault_gold_held"] == 4
    assert guilds["vault_items"] == 1
    assert guilds["audit_entries"] == 6
    assert guilds["conservation_drift"] == 0
    assert guilds["gold_conserved"] is True
    assert guilds["skip_reason"] == ""
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": derived},
        bal.load_thresholds(profile="gate"),
        "gate",
        700,
    )
    rows = {row["id"]: row for row in report["checks"]}
    for check_id in (
        "guilds.count",
        "guilds.members",
        "guilds.vault_gold_in",
        "guilds.vault_gold_out",
        "guilds.vault_items",
        "guilds.audit_entries",
        "guilds.conservation",
        "guilds.gold_conserved",
    ):
        assert rows[check_id]["status"] == "pass", (check_id, rows[check_id])
    assert "coverage.guilds" not in _failing(report)
    print("GUILDS_TELEMETRY_OK")


def test_guild_telemetry_ignores_a_bot_founded_guild():
    # #688: on seed 700 a bot-founded one-member guild pair outranked the
    # probe on guild count while holding nothing, so the vault rows read zero
    # for a probe that had moved gold. The probe's own peak read decides.
    samples = with_guilds(make_samples())
    bot = {
        "count": 2,
        "members_total": 2,
        "online_members": 2,
        "largest": 1,
        "vault_gold_total": 0,
        "vault_items_total": 0,
        "invites_pending": 0,
        "audit_entries": 2,
        "vault_gold_in_total": 0,
        "vault_gold_out_total": 0,
        "audit_entries_written": 13,
    }
    hijack = copy.deepcopy(samples[0])
    hijack["t"] = 1621.5
    hijack["state"]["guilds"] = bot
    samples.insert(0, hijack)
    telemetry = bal._telemetry(samples)
    assert telemetry["guilds"]["count"] == 1, telemetry["guilds"]
    assert telemetry["guilds"]["vault_gold_in_total"] == 6
    derived = bal.derive(samples, LEDGER, dict(TELEMETRY, **telemetry))
    guilds = derived["guilds"]
    assert guilds["vault_gold_in"] == 6, guilds
    assert guilds["vault_gold_out"] == 2, guilds
    assert guilds["vault_items"] == 1, guilds
    assert guilds["audit_entries"] == 6, guilds
    # The retired rule picked the bot sample; nothing else explains the zero.
    assert bal._guild_telemetry([hijack])["guilds"]["count"] == 2
    print("GUILD_TELEMETRY_NO_HIJACK_OK")


def test_guild_absence_and_zero_world_fail_gate():
    # A covered scenario that ships but measures nothing must fail, never skip
    # (#589): null, an explicitly skipped probe, and a zero world all FAIL.
    thresholds = bal.load_thresholds(profile="gate")
    null = bal.derive(make_samples(), LEDGER, {})
    assert null["guilds"]["count"] is None
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": null}, thresholds, "gate", 700
    )
    failing = _failing(report)
    assert "coverage.guilds" in failing, failing
    row = next(r for r in report["scenarios"] if r["name"] == "guilds")
    assert row["status"] == "skipped", row

    # The probe reports the absent #588 surface; the gate still fails, and the
    # scenario says which ticket would land it.
    skip = bal.derive(
        make_samples(),
        LEDGER,
        {"guild_probe": {"skipped": "guilds not in this build"}},
    )
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": skip}, thresholds, "gate", 700
    )
    assert "coverage.guilds" in _failing(report)
    row = next(r for r in report["scenarios"] if r["name"] == "guilds")
    assert row["status"] == "skipped", row
    assert bal.GUILD_SURFACE_ISSUE in row["reason"], row

    # A chartered but empty world moves no gold: the floors fail, not skip.
    zero = dict(
        GUILD_PEAK,
        count=0,
        members_total=0,
        vault_gold_total=0,
        vault_items_total=0,
        vault_gold_in_total=0,
        vault_gold_out_total=0,
        audit_entries=0,
    )
    samples = with_guilds(make_samples(), peak=zero)
    telemetry = bal._telemetry(samples)
    derived = bal.derive(samples, LEDGER, dict(TELEMETRY, **telemetry))
    report = bal.evaluate_run(
        {"meta": {}, "samples": [], "derived": derived}, thresholds, "gate", 700
    )
    failing = _failing(report)
    for check_id in ("guilds.count", "guilds.vault_gold_in", "guilds.audit_entries"):
        assert check_id in failing, (check_id, failing)
    print("GUILDS_ABSENCE_FAILS_OK")


def test_probe_sample_recovery_never_raises():
    # #1407: the retry hits the same dead GM stream; it must degrade to a
    # minimal sample instead of losing the whole run. Fake probe modules keep
    # websockets out of sys.modules (test_import_has_no_heavy_deps).
    import types

    class Cond:
        def status(self):
            return {"registry": {"alive": 2}, "by_type": {"bot": {"episodes": 4}}}

    async def probe(*args, **kwargs):
        return {"state": {"market": {}}, "problems": []}

    def broken_gm(url):
        raise urllib.error.URLError("gm stream down")

    def fake_fetch(url, timeout=10.0):
        return {"market": {}, "players": [], "server": {"players_online": 1}}

    fake_guild = types.ModuleType("ml.guild_probe")
    fake_guild.run_guild_probe = probe
    fake_arena = types.ModuleType("ml.arena_probe")
    fake_arena.run_arena_probe = probe
    args = SimpleNamespace(url="ws://x", http_url="http://x", gm_url="ws://gm")
    saved = (bal._gm_snapshot, bal.fetch_state)
    saved_modules = (
        sys.modules.get("ml.guild_probe"),
        sys.modules.get("ml.arena_probe"),
    )
    bal._gm_snapshot = broken_gm
    bal.fetch_state = fake_fetch
    sys.modules["ml.guild_probe"] = fake_guild
    sys.modules["ml.arena_probe"] = fake_arena
    try:
        guild = asyncio.run(bal._guild_sample(args, Cond(), 700, 0.0))
        arena = asyncio.run(bal._arena_sample(args, Cond(), 700, 0.0))
    finally:
        bal._gm_snapshot, bal.fetch_state = saved
        for name, module in zip(
            ("ml.guild_probe", "ml.arena_probe"), saved_modules, strict=True
        ):
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    for sample in (guild, arena):
        assert sample["alive"] == 2
        assert sample["episodes"] == 4
        assert sample["tables"] == {}
    assert guild["state"]["guild_probe"]["problems"] == []
    assert arena["state"]["arena_probe"]["problems"] == []
    print("PROBE_SAMPLE_RECOVERY_OK")


def test_profile_overrides_and_threshold_file():
    short = make_measurements()
    short["meta"]["duration_s"] = 600
    # Smoke keeps the 30-minute convergence window (a 10-minute run cannot
    # reach it, so the check reports skip instead of a fake pass) and
    # tolerates zero craft completions in 10 minutes.
    smoke = bal.load_thresholds(profile="smoke")
    assert smoke["treasury"]["steady_after_s"] == 1800.0
    assert smoke["craft"]["min_completions"] == 0
    assert bal.load_thresholds(profile="gate")["craft"]["min_completions"] == 1
    # A stored override wins over the profile default.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "thresholds.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"combat": {"civ_death_share_pct_max": 99.0}}, fh)
        overridden = bal.load_thresholds(path, "smoke")
    assert overridden["combat"]["civ_death_share_pct_max"] == 99.0
    assert overridden["combat"]["deaths_per_kill_max"] == 1.5
    # A typo in a threshold path is an error, never a silent pass.
    try:
        bal.resolve_threshold(overridden, ("combat", "nope"))
        raise AssertionError("missing threshold must raise")
    except KeyError:
        print("THRESHOLD_OVERRIDE_OK")


def test_stability_thresholds_are_resolvable_and_flip_verdicts():
    profile = bal.load_thresholds(profile="stability")
    stability = profile["stability"]
    names = (
        "economic_slope_max",
        "level_slope_max",
        "score_slope_max",
        "min_population_ratio",
    )
    for name in names:
        assert bal.resolve_threshold(profile, ("stability", name)) == stability[name]
        assert name not in profile
    assert stability["min_population_ratio"] == 0.8

    measurements = make_measurements(profile="stability", alive=16)
    # The slope bands declare the stability profile's 24h horizon (#1492);
    # a shorter run reports them as out_of_horizon instead of failing.
    measurements["meta"]["duration_s"] = bal.PROFILES["stability"]["duration_s"]
    # A companion share the 24h horizon model accepts; this test is about the
    # stability limits, not the combat band.
    measurements["derived"]["combat"]["companion_damage_share_pct"] = 33.0
    measurements["derived"]["stability"].update(
        economic_slope=-0.0005,
        level_slope=-0.0005,
        score_slope=-0.0005,
        population_ratio=0.75,
    )
    ids = (
        "stability.economic_drift",
        "stability.level_decline",
        "stability.score_decline",
        "stability.population_vitality",
    )
    before = bal.evaluate_run(measurements, profile, "stability", 700)
    assert before["verdict"] == "FAIL"
    for check_id in ids:
        row = next(c for c in before["checks"] if c["id"] == check_id)
        assert row["status"] == "fail"
        assert not isinstance(row["limit"], tuple)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "thresholds.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "stability": {
                        "economic_slope_max": -0.001,
                        "level_slope_max": -0.001,
                        "score_slope_max": -0.001,
                        "min_population_ratio": 0.5,
                    }
                },
                fh,
            )
        relaxed = bal.load_thresholds(path, "stability")
    after = bal.evaluate_run(measurements, relaxed, "stability", 700)
    assert after["verdict"] == "PASS"
    assert not _failing(after)
    assert set(ids) <= _failing(before)
    assert bal.resolve_threshold(relaxed, ("stability", "min_population_ratio")) == 0.5
    print("STABILITY_THRESHOLDS_OK")


# --- determinism ----------------------------------------------------------


def test_determinism_repeats():
    measurements = make_measurements(profile="gate", alive=16)
    thresholds = bal.load_thresholds(profile="gate")
    # Without a repeat there is nothing to compare: the check is an explicit
    # skip, not a blocking verdict (#1492).
    single = bal.evaluate_profile(
        [{"seed": 700, "measurements": measurements}], thresholds, "gate"
    )
    det = [c for c in single["checks"] if c["id"] == "determinism.same_seed.700"]
    assert len(det) == 1 and det[0]["status"] == "skip", det
    assert det[0]["blocking"] is False, det
    assert det[0]["out_of_horizon"] is True, det
    assert "repeats" in det[0]["detail"], det
    short = bal.evaluate_profile(
        [
            {
                "seed": 700,
                "measurements": make_measurements(profile="determinism-1h", alive=16),
            }
        ],
        bal.load_thresholds(profile="determinism-1h"),
        "determinism-1h",
    )
    row = next(r for r in short["coverage"]["scenarios"] if r["name"] == "determinism")
    assert row["status"] == "out_of_horizon", row

    same = bal.evaluate_profile(
        [
            {"seed": 700, "measurements": measurements},
            {"seed": 700, "measurements": copy.deepcopy(measurements)},
        ],
        thresholds,
        "gate",
    )
    det = [c for c in same["checks"] if c["id"] == "determinism.same_seed.700"]
    assert len(det) == 1 and det[0]["status"] == "pass", det
    assert det[0]["blocking"] is True, det
    repeated = bal.evaluate_profile(
        [
            {
                "seed": 700,
                "measurements": make_measurements(profile="determinism-1h", alive=16),
            },
            {
                "seed": 700,
                "measurements": make_measurements(profile="determinism-1h", alive=16),
            },
        ],
        bal.load_thresholds(profile="determinism-1h"),
        "determinism-1h",
    )
    row = next(
        r for r in repeated["coverage"]["scenarios"] if r["name"] == "determinism"
    )
    assert row["status"] == "scored", row
    det = [c for c in repeated["checks"] if c["id"] == "determinism.same_seed.700"]
    assert len(det) == 1 and det[0]["blocking"] is False, det
    assert det[0]["out_of_scope"].startswith("#1561"), det

    other = copy.deepcopy(measurements)
    other["derived"]["determinism"]["fingerprint"] = "different"
    different = bal.evaluate_profile(
        [
            {"seed": 700, "measurements": measurements},
            {"seed": 700, "measurements": other},
        ],
        thresholds,
        "gate",
    )
    assert "determinism.same_seed.700" in _failing(different)
    assert different["summary"]["verdict"] == "FAIL"

    # #1405: a repeat with no recorded fingerprint is not evidence of
    # determinism; the blocking check must never pass on {None}.
    blank = make_measurements(profile="gate", alive=16)
    blank["derived"]["determinism"].pop("fingerprint")
    details = []
    for entries in (
        [
            {"seed": 700, "measurements": blank},
            {"seed": 700, "measurements": copy.deepcopy(blank)},
        ],
        [
            {"seed": 700, "measurements": measurements},
            {"seed": 700, "measurements": copy.deepcopy(blank)},
        ],
    ):
        no_fp = bal.evaluate_profile(entries, thresholds, "gate")
        det = [c for c in no_fp["checks"] if c["id"] == "determinism.same_seed.700"]
        assert len(det) == 1 and det[0]["status"] == "fail", det
        details.append(det[0]["detail"])
    assert details[0] == "no fingerprint recorded across 2 runs", details
    assert "1 of 2 runs recorded no fingerprint" in details[1], details
    print("DETERMINISM_OK")


# --- multi-seed decision rule ---------------------------------------------


def _gate_entry(seed, wild, civ):
    measurements = make_measurements(profile="gate", seed=seed, alive=16)
    measurements["derived"]["combat"]["wild_deaths_per_hour"] = wild
    measurements["derived"]["combat"]["civ_deaths_per_hour"] = civ
    measurements["derived"]["acquisition"]["drop_rate"] = 1.0
    # npc_ai_v2 measures in the gate now (#589): give each seed a passing
    # telemetry block or the coverage guard fails it on absence of evidence.
    measurements["derived"]["npc_ai_v2"] = {
        "telemetry_present": True,
        "since": 1000.0,
        "aggro_acquired": 5,
        "target_switched": 2,
        "target_cleared": 1,
        "leash_broken": 1,
        "flee_started": 2,
        "flee_succeeded": 1,
        "flee_delta": -1.0,
        "time_in_combat_s": 12.5,
    }
    return {"seed": seed, "measurements": measurements}


def test_median_seed_decides_profile():
    # The 2026-11-03 shape: seed 701 is quiet, the other two are not.
    report = bal.evaluate_profile(
        [
            _gate_entry(700, 1.102, 1.089),
            _gate_entry(701, 0.301, 0.388),
            _gate_entry(702, 3.534, 1.228),
        ],
        bal.load_thresholds(profile="gate"),
        "gate",
    )
    rows = {check["id"]: check for check in report["checks"]}
    assert report["summary"]["verdict"] == "PASS", report["summary"]
    assert report["summary"]["blocking_fail"] == 0
    for check_id, value in (
        ("combat.wild_deaths_per_hour", 1.102),
        ("combat.civ_deaths_per_hour", 1.089),
    ):
        median_row = rows[f"{check_id}.median"]
        assert median_row["status"] == "pass", median_row
        assert median_row["blocking"] is True
        assert median_row["value"] == value
        assert "median across seeds 700, 701, 702" in median_row["detail"]
        assert rows[f"{check_id}.worst_seed"]["status"] == "pass"
        quiet = [
            check
            for check in report["checks"]
            if check["id"] == check_id and check.get("seed") == 701
        ]
        # The quiet seed stays visible as failed evidence, never as a veto.
        assert len(quiet) == 1 and quiet[0]["status"] == "fail", quiet
        assert quiet[0]["blocking"] is False
        for run in report["runs"]:
            for check in run["checks"]:
                if check["id"] == check_id:
                    assert check["blocking"] is False
    json.dumps(report)
    print("MEDIAN_AGGREGATION_OK")


def test_worst_seed_guard_fails_profile():
    report = bal.evaluate_profile(
        [
            _gate_entry(700, 1.102, 1.089),
            _gate_entry(701, 0.2, 0.388),
            _gate_entry(702, 3.534, 1.228),
        ],
        bal.load_thresholds(profile="gate"),
        "gate",
    )
    rows = {check["id"]: check for check in report["checks"]}
    assert report["summary"]["verdict"] == "FAIL"
    assert rows["combat.wild_deaths_per_hour.median"]["status"] == "pass"
    guard = rows["combat.wild_deaths_per_hour.worst_seed"]
    assert guard["status"] == "fail", guard
    assert guard["blocking"] is True
    assert guard["value"] == 0.2
    assert guard["seed"] == 701
    assert "worst seed 701" in guard["detail"]
    assert "combat.wild_deaths_per_hour.worst_seed" in report["summary"]["failing"]
    # The civilian floor is well above the guard, so it stays green.
    assert rows["combat.civ_deaths_per_hour.worst_seed"]["status"] == "pass"
    print("WORST_SEED_GUARD_OK")


def test_death_free_seed_can_veto_gate():
    # #928: a seed with zero deaths reports no rate, but must still veto.
    report = bal.evaluate_profile(
        [
            _gate_entry(700, 1.0, 1.0),
            _gate_entry(701, None, 1.0),
            _gate_entry(702, 1.0, 1.0),
        ],
        bal.load_thresholds(profile="gate"),
        "gate",
    )
    rows = {row["id"]: row for row in report["checks"]}
    guard = rows["combat.wild_deaths_per_hour.worst_seed"]
    assert guard["status"] == "fail", guard
    assert guard["value"] == 0.0
    assert guard["seed"] == 701
    assert "worst seed 701" in guard["detail"]
    assert guard["id"] in report["summary"]["failing"]
    assert report["summary"]["verdict"] == "FAIL"
    assert rows["combat.wild_deaths_per_hour.median"]["value"] == 1.0
    print("DEATH_FREE_SEED_GUARD_OK")


# --- repeat measurement files ---------------------------------------------


def test_run_repeats_write_distinct_measurement_files():
    # #899: repeats expand the seed list, but a filename keyed only by seed
    # let the last repeat overwrite the earlier determinism evidence.
    seeds = [700, 701, 702] * 2
    collected = []

    async def fake_collect(args, profile, seed):
        collected.append(seed)
        return make_measurements(profile=profile, seed=seed)

    original = bal.collect
    original_verdict = bal._print_verdict
    bal.collect = fake_collect
    bal._print_verdict = lambda report: None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                thresholds=None,
                baseline=None,
                save_measurements=True,
                out_dir=tmp,
                out=None,
            )
            asyncio.run(bal._run(args, "gate", seeds))

            assert collected == seeds
            names = sorted(os.listdir(tmp))
            assert names == sorted(
                [
                    "balance_report.json",
                    "measurements-gate-700-r1.json",
                    "measurements-gate-700.json",
                    "measurements-gate-701-r1.json",
                    "measurements-gate-701.json",
                    "measurements-gate-702-r1.json",
                    "measurements-gate-702.json",
                ]
            ), names
            # Report entries stay keyed only by seed; the suffix is disk-only.
            with open(os.path.join(tmp, "balance_report.json"), encoding="utf-8") as fh:
                report = json.load(fh)
            assert report["seeds"] == seeds
            for seed in (700, 701, 702):
                for name in (
                    f"measurements-gate-{seed}.json",
                    f"measurements-gate-{seed}-r1.json",
                ):
                    with open(os.path.join(tmp, name), encoding="utf-8") as fh:
                        assert json.load(fh)["meta"]["seed"] == seed
    finally:
        bal.collect = original
        bal._print_verdict = original_verdict
    print("REPEAT_MEASUREMENT_FILES_OK")


# --- CLI ------------------------------------------------------------------


def _write_measurements(tmp, measurements):
    path = os.path.join(tmp, "measurements.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(measurements, fh)
    return path


def test_cli_exit_codes():
    with tempfile.TemporaryDirectory() as tmp:
        passing = _write_measurements(tmp, make_measurements())
        out = os.path.join(tmp, "report.json")
        code = bal.main(["evaluate", "--measurements", passing, "--out", out])
        assert code == 0, code
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        assert report["schema"] == bal.REPORT_SCHEMA
        assert report["summary"]["verdict"] == "PASS"

        broken = make_measurements()
        broken["derived"]["combat"]["civ_death_share_pct"] = 99.0
        failing = _write_measurements(tmp, broken)
        code = bal.main(["evaluate", "--measurements", failing])
        assert code == 1, code

        missing = os.path.join(tmp, "missing.json")
        with open(missing, "w", encoding="utf-8") as fh:
            json.dump({"meta": {}}, fh)
        assert bal.main(["evaluate", "--measurements", missing]) == 2
        assert (
            bal.main(["evaluate", "--measurements", passing, "--profile", "nope"]) == 2
        )
        assert bal.main(["matrix"]) == 0
    print("CLI_EXIT_CODES_OK")


def test_evaluate_input_errors():
    with tempfile.TemporaryDirectory() as tmp:
        missing = os.path.join(tmp, "missing.json")
        corrupt = os.path.join(tmp, "corrupt.json")
        with open(corrupt, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        passing = _write_measurements(tmp, make_measurements())

        cases = [
            ["evaluate", "--measurements", missing],
            ["evaluate", "--measurements", corrupt],
            ["evaluate", "--measurements", passing, "--baseline", missing],
            ["evaluate", "--measurements", passing, "--thresholds", missing],
            ["evaluate", "--measurements", passing, "--thresholds", corrupt],
        ]
        for argv in cases:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = bal.main(argv)
            assert code == 2, (argv, code)
            diag = err.getvalue()
            assert "[balance]" in diag, (argv, diag)
            assert "Traceback" not in diag, (argv, diag)
    print("EVALUATE_INPUT_ERRORS_OK")


def test_evaluate_rejects_wrong_field_types():
    # #929: key presence alone lets a corrupt field crash the scorer.
    with tempfile.TemporaryDirectory() as tmp:
        for field, bad in (("meta", []), ("samples", {}), ("derived", "oops")):
            measurements = make_measurements()
            measurements[field] = bad
            path = _write_measurements(tmp, measurements)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = bal.main(["evaluate", "--measurements", path])
            assert code == 2, (field, code)
            diag = err.getvalue()
            assert "[balance]" in diag, (field, diag)
            assert "Traceback" not in diag, (field, diag)
    print("EVALUATE_FIELD_TYPES_OK")


def test_baseline_comparison():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "baseline.json")
        # The shape of the committed v0.10.0 baseline: derived blocks with
        # market/players/soak, no native samples.
        baseline = {
            "meta": {
                "name": "v0.10.0 economy baseline",
                "master_sha": "08f7453",
                "seed": 700,
                "duration_s": 3600.0,
                "agents": 20,
            },
            "derived": {
                "market": {
                    "treasury": 700.0,
                    "sunk_lifetime": 35.0,
                    "trade_count": 33,
                    "tax_effective_pct": 22.22,
                },
                "players": {"deaths": 917},
                "soak": {"alive": 20},
            },
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(baseline, fh)
        measurements = make_measurements()
        report = bal.evaluate_profile(
            [{"seed": 700, "measurements": measurements}],
            bal.load_thresholds(profile="smoke"),
            "smoke",
            baseline=bal._load_baseline(path),
        )
        # #1408: a native capture stores this build's derived block, so the
        # distilled path is absent and the current path must be read.
        native_path = os.path.join(tmp, "native-baseline.json")
        with open(native_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "schema": bal.BASELINE_SCHEMA,
                    "derived": copy.deepcopy(measurements["derived"]),
                },
                fh,
            )
        native = bal.compare_baseline(
            {"measurements": measurements}, bal._load_baseline(native_path)
        )
    native_rows = {row["metric"]: row for row in native["deltas"]}
    assert set(native_rows) == {row[0] for row in bal.BASELINE_METRICS}
    for row in native_rows.values():
        assert row["baseline"] == row["current"], row
        assert row["delta_pct"] == (0.0 if row["current"] else None), row
    block = report["baseline"]
    assert block["meta"]["master_sha"] == "08f7453"
    rows = {row["metric"]: row for row in block["deltas"]}
    assert rows["treasury.end"]["baseline"] == 700.0
    assert rows["treasury.end"]["current"] == 500.0
    assert rows["market.trade_count"]["baseline"] == 33
    assert rows["combat.deaths"]["baseline"] == 917
    assert rows["liveness.final_alive"]["current"] == 8
    print("BASELINE_COMPARE_OK")


# --- matrix ---------------------------------------------------------------


def test_matrix_catalog():
    gate = bal.PROFILES["gate"]
    assert gate["duration_s"] == 14400.0
    assert gate["agents"] == 20
    assert gate["seeds"] == (700, 701, 702)
    smoke = bal.PROFILES["smoke"]
    assert smoke["duration_s"] == 600.0
    assert smoke["agents"] == 10
    # Declared scenarios are never dropped; landed ones leave the unlanded
    # placeholder catalog and move into gate coverage.
    assert "npc_ai_v2" in bal.SCENARIOS
    assert "npc_ai_v2" in bal.PROFILES["gate"]["coverage"]
    assert "unlanded" not in bal.SCENARIOS["npc_ai_v2"]
    assert "unlanded" not in bal.SCENARIOS["acquisition"]
    # Acquisition is observation-only now: its vacuous drop-rate floor was
    # retired, so it is reported but no longer demanded as coverage.
    assert "acquisition" in bal.PROFILES["gate"]["scenarios"]
    assert "acquisition" not in bal.PROFILES["gate"]["coverage"]
    assert ("acquisition", "acquisition.drop_rate") in bal.OBSERVATIONS
    assert bal.SCENARIOS["progression"]["observed_only"]
    thresholds = bal.load_thresholds(profile="gate")
    assert thresholds["liveness"]["min_agents"] == 16
    assert thresholds["combat"]["civ_deaths_per_hour_min"] == 0.5
    assert thresholds["combat"]["civ_death_share_pct_max"] == 50.0
    assert thresholds["combat"]["wild_deaths_per_hour_min"] == 0.5
    assert (
        thresholds["combat"]["companion_damage_share_expected_saturation_pct"] == 43.0
    )
    assert thresholds["combat"]["companion_damage_share_expected_half_hours"] == 2.88
    assert thresholds["combat"]["companion_damage_share_residual_min"] == -9.0
    assert thresholds["combat"]["companion_damage_share_residual_max"] == 9.0
    assert thresholds["combat"]["companion_damage_share_pct_max"] == 50.0
    assert thresholds["treasury"]["max_t10_s"] == 10800.0
    assert thresholds["treasury"]["band_pct_of_reserve"] == 10.0
    assert thresholds["bank"]["max_treasury_delta_excess"] == 0
    check_ids = {check[0] for check in bal.CHECKS}
    assert {
        "treasury.reserve_floor",
        "treasury.reserve_ceiling",
        "treasury.end_probe",
        "bank.treasury_no_mint",
    } <= check_ids
    assert "treasury.end_equals_reserve" not in check_ids
    assert thresholds["treasury"]["end_probe_pct"] == 25.0
    assert "combat.deaths_per_hour" not in {check[0] for check in bal.CHECKS}
    assert ("combat", "combat.deaths_per_hour") in bal.OBSERVATIONS
    assert ("economy", "treasury.band_pct") in bal.OBSERVATIONS
    assert bal.WORST_SEED_DEATHS_PER_HOUR_MIN == 0.25
    assert set(bal.WORST_SEED_GUARD_IDS) == {
        "combat.wild_deaths_per_hour",
        "combat.civ_deaths_per_hour",
    }
    assert thresholds["combat"]["deaths_per_kill_max"] == 1.5
    assert thresholds["market"]["max_median_spread_pct"] == 25.0
    print("MATRIX_CATALOG_OK")


def test_committed_baseline_is_readable():
    path = os.path.join(os.path.dirname(ROOT), "balance", "baseline-08f7453.json")
    assert os.path.isfile(path), "the reference baseline must stay committed"
    with open(path, encoding="utf-8") as fh:
        baseline = json.load(fh)
    assert baseline["meta"]["master_sha"] == "08f7453"
    assert baseline["meta"]["seed"] == 700
    assert baseline["derived"]["market"]["reserve"] == 500.0
    print("COMMITTED_BASELINE_OK")


def test_import_has_no_heavy_deps():
    assert "torch" not in sys.modules
    assert "websockets" not in sys.modules
    print("NO_HEAVY_DEPS_OK")


def test_oversized_numbers_are_bad_samples():
    # #1135: an oversized JSON integer must be skipped, not abort a report.
    assert bal._num(10**400) is None
    samples = make_samples()
    samples[0]["state"]["market"]["reserve"] = 10**400
    samples[0]["state"]["players"][0]["gold"] = 10**400
    derived = bal.derive(samples, LEDGER, TELEMETRY)
    assert math.isfinite(derived["treasury"]["reserve"]), derived["treasury"]
    assert math.isfinite(derived["treasury"]["tax_effective_pct"])

    with tempfile.TemporaryDirectory() as tmp:
        measurements = make_measurements()
        measurements["derived"]["treasury"]["reserve"] = 10**400
        measurements["derived"]["conservation"]["gold_drift"] = 10**400
        path = _write_measurements(tmp, measurements)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = bal.main(["evaluate", "--measurements", path])
        assert code in (0, 1), code
        assert "Traceback" not in err.getvalue(), err.getvalue()
    print("BALANCE_OVERSIZED_OK")


# --- bank interest (#1489) --------------------------------------------------


def bank_sample(
    t,
    total,
    treasury,
    funding,
    ticks,
    paid,
    paid_treasury,
    paid_mint,
    cap=500,
    accounts=1,
    seconds=21600,
    collected=0.0,
    sunk=0.0,
):
    """One sample carrying the bank block the server publishes."""
    return {
        "t": t,
        "alive": 8,
        "episodes": int(t // 100),
        "state": {
            "bank": {
                "total": total,
                "players": [{"name": "alpha", "bank": total}],
                "interest_seconds": seconds,
                "interest_cap": cap,
                "funding": funding,
                "interest_ticks": ticks,
                "interest_paid": paid,
                "interest_paid_treasury": paid_treasury,
                "interest_paid_mint": paid_mint,
            },
            "market": {
                "treasury": treasury,
                "collected_lifetime": collected,
                "sunk_lifetime": sunk,
                "reserve": 500.0,
                "tax_effective_pct": 20.0,
                "trade_count": 0,
                "orders": [],
                "bids": [],
                "history": [],
            },
            "scores": [
                {"name": f"account{i}", "level": 1, "score": 0.0}
                for i in range(accounts)
            ],
            "players": [],
            "quests": {"completions": {}},
        },
        "tables": {"treasury": treasury, "treasury_lifetime": collected},
    }


def bank_measurements(rows, duration=43200):
    samples = [
        bank_sample(**row) if isinstance(row, dict) else bank_sample(*row)
        for row in rows
    ]
    return {
        "meta": {
            "profile": "gate-12h",
            "seed": 700,
            "agents": 20,
            "duration_s": duration,
        },
        "samples": samples,
        "derived": bal.derive(samples, LEDGER, TELEMETRY),
    }


def _rows(report):
    return {row["id"]: row for row in report["checks"]}


BANK_BAND_IDS = (
    "bank.paid",
    "bank.source_drift",
    "bank.mint_on_treasury",
    "bank.cap_excess",
    "bank.treasury_negative",
    "bank.treasury_gap",
    "bank.treasury_no_mint",
)


def test_bank_state_survives_trim():
    state = {
        "bank": {
            "total": 1234,
            "players": [{"name": "alpha", "purse": 10, "bank": 1234}],
            "interest_seconds": 21600,
            "interest_cap": 500,
            "funding": "treasury",
            "interest_ticks": 2,
            "interest_paid": 250,
            "interest_paid_treasury": 250,
            "interest_paid_mint": 0,
            "last_tick": 123.0,
        },
        "market": {},
    }
    trimmed = bal._trim_state(state)
    assert trimmed["bank"]["total"] == 1234, trimmed["bank"]
    assert trimmed["bank"]["players"] == [{"name": "alpha", "bank": 1234}]
    assert trimmed["bank"]["interest_seconds"] == 21600
    assert trimmed["bank"]["interest_cap"] == 500
    assert trimmed["bank"]["funding"] == "treasury"
    assert trimmed["bank"]["interest_paid"] == 250
    # last_tick is a wall-clock gauge with no derivation use.
    assert "last_tick" not in trimmed["bank"], trimmed["bank"]
    print("BANK_TRIM_OK")


def test_bank_interest_scores_at_twelve_hours():
    measurements = bank_measurements(
        [
            dict(
                t=0.0,
                total=1000,
                treasury=500.0,
                funding="treasury",
                ticks=0,
                paid=0,
                paid_treasury=0,
                paid_mint=0,
                collected=0.0,
            ),
            dict(
                t=1800.0,
                total=1200,
                treasury=500.0,
                funding="treasury",
                ticks=1,
                paid=100,
                paid_treasury=100,
                paid_mint=0,
                collected=100.0,
            ),
            # 250 paid out, treasury fell 20, so 230 of un-sunk income was
            # banked over the run.
            dict(
                t=43200.0,
                total=1400,
                treasury=480.0,
                funding="treasury",
                ticks=2,
                paid=250,
                paid_treasury=250,
                paid_mint=0,
                collected=230.0,
            ),
        ]
    )
    bank = measurements["derived"]["bank"]
    assert bank["paid"] == 250, bank
    assert bank["paid_treasury"] == 250, bank
    assert bank["paid_mint"] == 0, bank
    assert bank["ticks"] == 2, bank
    assert bank["source_drift"] == 0, bank
    assert bank["mint_on_treasury"] == 0, bank
    assert bank["treasury_min"] == 480.0, bank
    assert bank["treasury_banked"] == 230.0, bank
    assert bank["treasury_delta"] == -20.0, bank
    assert bank["treasury_gap"] == 0.0, bank
    assert measurements["derived"]["economy"]["interest_paid"] == 250
    report = bal.evaluate_run(
        measurements, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    rows = _rows(report)
    for check_id in BANK_BAND_IDS:
        assert rows[check_id]["status"] == "pass", rows[check_id]
    print("BANK_INTEREST_TWELVE_HOUR_OK")


def test_bank_interest_bands_fail_on_broken_payment():
    # No tranche ever paid: the loop is unexercised, not merely quiet.
    unpaid = bank_measurements(
        [
            (0.0, 1000, 500.0, "treasury", 0, 0, 0, 0),
            (43200.0, 1000, 500.0, "treasury", 0, 0, 0, 0),
        ]
    )
    report = bal.evaluate_run(
        unpaid, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.paid"]["status"] == "fail", _rows(report)["bank.paid"]

    # The bank credit disagrees with the source debit.
    drift = bank_measurements(
        [
            (0.0, 1000, 500.0, "treasury", 0, 0, 0, 0),
            (43200.0, 1100, 480.0, "treasury", 1, 100, 50, 0),
        ]
    )
    report = bal.evaluate_run(
        drift, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.source_drift"]["status"] == "fail"

    # Funding treasury must never mint.
    minted = bank_measurements(
        [
            (0.0, 1000, 500.0, "treasury", 0, 0, 0, 0),
            (43200.0, 1100, 500.0, "treasury", 1, 100, 0, 100),
        ]
    )
    report = bal.evaluate_run(
        minted, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.mint_on_treasury"]["status"] == "fail"

    # A payout the cap cannot explain (one account, one tick, 600 > 500).
    runaway = bank_measurements(
        [
            (0.0, 1000, 500.0, "treasury", 0, 0, 0, 0),
            (43200.0, 1600, 200.0, "treasury", 1, 600, 600, 0),
        ]
    )
    report = bal.evaluate_run(
        runaway, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.cap_excess"]["status"] == "fail"

    # A treasury sample below zero fails the floor.
    negative = bank_measurements(
        [
            (0.0, 1000, 10.0, "treasury", 0, 0, 0, 0),
            (43200.0, 1100, -5.0, "treasury", 1, 100, 100, 0),
        ]
    )
    report = bal.evaluate_run(
        negative, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.treasury_negative"]["status"] == "fail"
    print("BANK_INTEREST_BROKEN_PAYMENT_OK")


def test_bank_treasury_identity():
    # The treasury debit is fully explained by un-sunk income minus the net
    # treasury change: 250 collected, 100 sunk, treasury 500 -> 550.
    taxed = bank_measurements(
        [
            dict(
                t=0.0,
                total=1000,
                treasury=500.0,
                funding="treasury",
                ticks=0,
                paid=0,
                paid_treasury=0,
                paid_mint=0,
                collected=0.0,
                sunk=0.0,
            ),
            dict(
                t=43200.0,
                total=1100,
                treasury=550.0,
                funding="treasury",
                ticks=1,
                paid=100,
                paid_treasury=100,
                paid_mint=0,
                collected=250.0,
                sunk=100.0,
            ),
        ]
    )
    bank = taxed["derived"]["bank"]
    assert bank["treasury_banked"] == 150.0, bank
    assert bank["treasury_delta"] == 50.0, bank
    assert bank["treasury_gap"] == 0.0, bank
    report = bal.evaluate_run(
        taxed, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.treasury_gap"]["status"] == "pass", _rows(report)[
        "bank.treasury_gap"
    ]

    # Interest credited but never debited: treasury and reserve unchanged.
    missing = bank_measurements(
        [
            dict(
                t=0.0,
                total=1000,
                treasury=500.0,
                funding="treasury",
                ticks=0,
                paid=0,
                paid_treasury=0,
                paid_mint=0,
            ),
            dict(
                t=43200.0,
                total=1100,
                treasury=500.0,
                funding="treasury",
                ticks=1,
                paid=100,
                paid_treasury=100,
                paid_mint=0,
            ),
        ]
    )
    report = bal.evaluate_run(
        missing, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.treasury_gap"]["status"] == "fail", _rows(report)[
        "bank.treasury_gap"
    ]

    # Counter rounding within the one-gold margin still passes.
    rounded = bank_measurements(
        [
            dict(
                t=0.0,
                total=1000,
                treasury=500.0,
                funding="treasury",
                ticks=0,
                paid=0,
                paid_treasury=0,
                paid_mint=0,
            ),
            dict(
                t=43200.0,
                total=1100,
                treasury=400.5,
                funding="treasury",
                ticks=1,
                paid=100,
                paid_treasury=100,
                paid_mint=0,
            ),
        ]
    )
    report = bal.evaluate_run(
        rounded, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.treasury_gap"]["status"] == "pass", _rows(report)[
        "bank.treasury_gap"
    ]

    # Treasury grew by half a gold with a one-gold bank payment that went to
    # the bank, not the treasury: the one-gold margin lets treasury_gap pass
    # (0.5), so only the no-mint identity catches the growth.
    minted = bank_measurements(
        [
            dict(
                t=0.0,
                total=1000,
                treasury=500.0,
                funding="mint",
                ticks=0,
                paid=0,
                paid_treasury=0,
                paid_mint=0,
            ),
            dict(
                t=43200.0,
                total=1000,
                treasury=500.5,
                funding="mint",
                ticks=1,
                paid=1,
                paid_treasury=0,
                paid_mint=1,
            ),
        ]
    )
    report = bal.evaluate_run(
        minted, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.treasury_gap"]["status"] == "pass", _rows(report)[
        "bank.treasury_gap"
    ]
    assert _rows(report)["bank.treasury_no_mint"]["status"] == "fail", _rows(report)[
        "bank.treasury_no_mint"
    ]
    assert (
        _rows(report)["bank.treasury_no_mint"]["metric"] == "bank.treasury_delta_excess"
    )
    assert _rows(report)["bank.treasury_no_mint"]["value"] == 0.5
    print("BANK_TREASURY_IDENTITY_OK")


def test_bank_interest_mint_run_is_labelled():
    measurements = bank_measurements(
        [
            (0.0, 1000, 500.0, "mint", 0, 0, 0, 0),
            (43200.0, 1200, 500.0, "mint", 1, 200, 0, 200),
        ]
    )
    bank = measurements["derived"]["bank"]
    assert bank["mint_run"] is True, bank
    assert bank["funding"] == "mint", bank
    assert bank["source_drift"] == 0, bank
    report = bal.evaluate_run(
        measurements, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    rows = _rows(report)
    # The minted payout is not charged against the treasury.
    assert rows["bank.mint_on_treasury"]["status"] == "skip", rows[
        "bank.mint_on_treasury"
    ]
    assert rows["treasury.convergence"]["status"] == "skip", rows[
        "treasury.convergence"
    ]
    assert rows["treasury.convergence"]["mint_run"] is True, rows[
        "treasury.convergence"
    ]
    print("BANK_INTEREST_MINT_LABEL_OK")


def test_bank_interest_horizon_and_restart():
    # The 6h tranche interval is not a horizon: a 6h run can end just before
    # its first payment, so every bank band skips until 12h.
    six_hours = bank_measurements(
        [
            (0.0, 1000, 500.0, "treasury", 0, 0, 0, 0),
            (21600.0, 1400, 480.0, "treasury", 2, 250, 250, 0),
        ],
        duration=21600,
    )
    report = bal.evaluate_run(
        six_hours, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    rows = _rows(report)
    for check_id in BANK_BAND_IDS:
        assert rows[check_id]["status"] == "skip", rows[check_id]
        assert rows[check_id]["out_of_horizon"] is True, rows[check_id]
        assert rows[check_id]["blocking"] is False, rows[check_id]

    # At 12h a zero payment is a real failure, not a horizon skip.
    twelve_hours = bank_measurements(
        [
            (0.0, 1000, 500.0, "treasury", 0, 0, 0, 0),
            (43200.0, 1000, 500.0, "treasury", 0, 0, 0, 0),
        ]
    )
    report = bal.evaluate_run(
        twelve_hours, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.paid"]["status"] == "fail", _rows(report)["bank.paid"]

    # A counter drop is a server restart: measure the post-restart segment and
    # record the restart instead of reporting a negative payment.
    restart = bank_measurements(
        [
            (0.0, 1000, 500.0, "treasury", 3, 300, 300, 0),
            (1800.0, 1500, 400.0, "treasury", 6, 500, 500, 0),
            (3600.0, 1200, 450.0, "treasury", 1, 100, 100, 0),
            (43200.0, 1600, 380.0, "treasury", 2, 250, 250, 0),
        ]
    )
    bank = restart["derived"]["bank"]
    assert bank["restarts"] == 1, bank
    assert bank["paid"] == 150, bank
    assert bank["paid_treasury"] == 150, bank
    assert bank["segment_s"] == 39600.0, bank

    # A restart before the first interest tick leaves the bank counters at
    # zero; the reserve counters still drop, so the reloaded treasury is not
    # read as income against a stale base.
    early_restart = bank_measurements(
        [
            dict(
                t=0.0,
                total=1000,
                treasury=400.0,
                funding="treasury",
                ticks=0,
                paid=0,
                paid_treasury=0,
                paid_mint=0,
                collected=300.0,
            ),
            dict(
                t=1800.0,
                total=1000,
                treasury=420.0,
                funding="treasury",
                ticks=0,
                paid=0,
                paid_treasury=0,
                paid_mint=0,
                collected=5.0,
            ),
            dict(
                t=45000.0,
                total=1100,
                treasury=320.0,
                funding="treasury",
                ticks=1,
                paid=100,
                paid_treasury=100,
                paid_mint=0,
                collected=20.0,
            ),
        ],
        duration=45000,
    )
    assert early_restart["derived"]["bank"]["restarts"] == 1, early_restart["derived"][
        "bank"
    ]
    report = bal.evaluate_run(
        early_restart, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    assert _rows(report)["bank.treasury_gap"]["status"] == "pass", _rows(report)[
        "bank.treasury_gap"
    ]

    # A restart near the end leaves less than 12h of continuous evidence: the
    # bands skip instead of failing on the short tail.
    late_restart = bank_measurements(
        [
            (0.0, 1000, 500.0, "treasury", 5, 500, 500, 0),
            (42500.0, 1500, 400.0, "treasury", 6, 600, 600, 0),
            (43200.0, 1500, 400.0, "treasury", 0, 0, 0, 0),
        ]
    )
    report = bal.evaluate_run(
        late_restart, bal.load_thresholds(profile="gate-12h"), "gate-12h", 700
    )
    rows = _rows(report)
    for check_id in BANK_BAND_IDS:
        assert rows[check_id]["status"] == "skip", rows[check_id]
        assert rows[check_id]["out_of_horizon"] is True, rows[check_id]
    print("BANK_INTEREST_HORIZON_RESTART_OK")


def test_bank_wall_clock_gauges_leave_the_fingerprint():
    tables = {
        "bank": {
            "last_tick": 123.0,
            "interest_ticks": 2,
            "interest_paid": 300,
            "interest_paid_treasury": 300,
            "interest_paid_mint": 0,
            "total": 1000,
        }
    }
    view, gauges = bal._split_wall_clock(tables)
    assert view == {"bank": {"total": 1000}}, view
    assert gauges["bank.interest_paid"] == 300, gauges
    assert gauges["bank.interest_ticks"] == 2, gauges
    print("BANK_WALL_CLOCK_FINGERPRINT_OK")


def test_npc_and_acquisition_wall_clock_gauges_leave_the_fingerprint():
    tables = {
        "npc_ai": {"since": 10.0, "time_in_combat_s": 6.015, "aggro_acquired": 3},
        "acquisition": {
            "sources": {
                "shop": {
                    "earned": 1,
                    "attempts": 2,
                    "first_earn_at": 11.0,
                    "first_earn_s": 3.8,
                }
            }
        },
    }
    view, gauges = bal._split_wall_clock(tables)
    assert view == {
        "npc_ai": {"aggro_acquired": 3},
        "acquisition": {"sources": {"shop": {"earned": 1, "attempts": 2}}},
    }, view
    assert gauges["npc_ai.time_in_combat_s"] == 6.015, gauges
    assert gauges["acquisition.sources.first_earn_s"] == {"shop": 3.8}, gauges
    shifted = {
        "npc_ai": {"since": 99.0, "time_in_combat_s": 1.0, "aggro_acquired": 3},
        "acquisition": {
            "sources": {
                "shop": {
                    "earned": 1,
                    "attempts": 2,
                    "first_earn_at": 99.0,
                    "first_earn_s": 9.9,
                }
            }
        },
    }
    assert bal.fingerprint(tables, [4]) == bal.fingerprint(shifted, [4])
    moved = copy.deepcopy(tables)
    moved["npc_ai"]["aggro_acquired"] = 4
    assert bal.fingerprint(tables, [4]) != bal.fingerprint(moved, [4])
    print("NPC_ACQUISITION_WALL_CLOCK_FINGERPRINT_OK")


def test_companion_damage_band_is_horizon_aware():
    thresholds = bal.load_thresholds(profile="gate")

    def scored(duration, share, seed=700):
        measurements = make_measurements(profile="gate", alive=16)
        measurements["meta"]["duration_s"] = duration
        measurements["derived"]["combat"]["companion_damage_share_pct"] = share
        report = bal.evaluate_run(measurements, thresholds, "gate", seed)
        return {row["id"]: row for row in report["checks"]}

    # The model reproduces the old 4h band: expected 24.93, tolerance 9.
    rows = scored(14400, 24.0)
    assert rows["combat.companion_damage_share"]["status"] == "pass", rows[
        "combat.companion_damage_share"
    ]
    # A 12h seed at 34.95 is inside the horizon model (expected 34.63) even
    # though the old flat 34 ceiling failed it.
    rows = scored(43200, 34.949)
    assert rows["combat.companion_damage_share"]["status"] == "pass", rows[
        "combat.companion_damage_share"
    ]
    # The same number at 4h is a regression.
    rows = scored(14400, 34.949)
    assert rows["combat.companion_damage_share"]["status"] == "fail"
    # The hard dominance ceiling is independent of the horizon model.
    rows = scored(43200, 51.0)
    assert rows["combat.companion_damage_share_ceiling"]["status"] == "fail", rows[
        "combat.companion_damage_share_ceiling"
    ]
    # It has no minimum horizon: a 1h run at 51 percent still fails it while
    # the calibrated band is out of horizon.
    rows = scored(3600, 51.0)
    assert rows["combat.companion_damage_share_ceiling"]["status"] == "fail"
    assert rows["combat.companion_damage_share"]["status"] == "skip"
    # Below 4h the startup transient is out of horizon, not scored.
    rows = scored(3600, 25.0)
    assert rows["combat.companion_damage_share"]["status"] == "skip", rows[
        "combat.companion_damage_share"
    ]
    assert rows["combat.companion_damage_share"]["out_of_horizon"] is True
    # A measurement without a declared duration cannot pick a horizon, so it
    # skips rather than scoring against the last sample time.
    no_duration = make_measurements(profile="gate", alive=16)
    no_duration["meta"].pop("duration_s")
    no_duration["derived"]["combat"]["companion_damage_share_pct"] = 11.0
    report = bal.evaluate_run(no_duration, thresholds, "gate", 700)
    rows = {row["id"]: row for row in report["checks"]}
    assert rows["combat.companion_damage_share"]["status"] == "skip", rows[
        "combat.companion_damage_share"
    ]

    # One seed about two sd below the curve still fails alone while the
    # median seed passes, as before.
    runs = []
    for seed, share in ((700, 15.5), (701, 24.0), (702, 25.0)):
        measurements = make_measurements(profile="gate", alive=16)
        measurements["meta"]["duration_s"] = 14400
        measurements["derived"]["combat"]["companion_damage_share_pct"] = share
        runs.append({"seed": seed, "measurements": measurements})
    report = bal.evaluate_profile(runs, thresholds, "gate")
    rows = {row["id"]: row for row in report["checks"]}
    statuses = [
        row["status"]
        for row in report["checks"]
        if row["id"] == "combat.companion_damage_share"
    ]
    assert statuses.count("fail") == 1, statuses
    assert rows["combat.companion_damage_share.median"]["status"] == "pass"
    assert rows["combat.companion_damage_share.median"]["value"] == -1.0
    # All seeds above the curve: the median fails too.
    for index, share in enumerate((36.0, 37.0, 38.0)):
        runs[index]["measurements"]["derived"]["combat"][
            "companion_damage_share_pct"
        ] = share
    report = bal.evaluate_profile(runs, thresholds, "gate")
    rows = {row["id"]: row for row in report["checks"]}
    assert rows["combat.companion_damage_share.median"]["status"] == "fail"
    print("COMPANION_HORIZON_OK")


def test_companion_damage_hourly_bins():
    def sample(t, player=None, companion=None):
        state = {}
        if player is not None:
            state["combat"] = {"player_damage": player, "companion_damage": companion}
        return {"t": float(t), "alive": 8, "state": state}

    samples = [
        sample(0, 0, 0),
        sample(1800, 40, 20),
        sample(3600, 100, 50),
        sample(5400, 200, 100),
        # A sample without the combat block is skipped, not a zero bin.
        sample(9000),
        sample(7200, 300, 150),
        sample(10800, 400, 350),
        # A partial hour is dropped.
        sample(12600, 500, 400),
    ]
    derived = bal.derive(samples, {}, {})
    bins = derived["combat"]["damage_hourly"]
    assert [b["hour"] for b in bins] == [1, 2, 3], bins
    assert [b["start_t"] for b in bins] == [0.0, 3600.0, 7200.0], bins
    assert [b["duration_s"] for b in bins] == [3600.0, 3600.0, 3600.0], bins
    assert [b["share_pct"] for b in bins] == [33.333, 33.333, 66.667], bins
    assert derived["combat"]["companion_damage_share_pct"] == 44.444
    # A counter restart starts a new segment instead of a negative bin.
    samples.append(sample(14400, 10, 5))
    derived = bal.derive(samples, {}, {})
    assert len(derived["combat"]["damage_hourly"]) == 3
    print("COMPANION_HOURLY_BINS_OK")


def test_civ_death_share_limit_is_fifty():
    thresholds = bal.load_thresholds(profile="gate")
    for share, status in ((20.19, "pass"), (51.0, "fail")):
        measurements = make_measurements(profile="gate", alive=16)
        measurements["meta"]["duration_s"] = 14400
        measurements["derived"]["combat"]["civ_death_share_pct"] = share
        report = bal.evaluate_run(measurements, thresholds, "gate", 700)
        rows = {row["id"]: row for row in report["checks"]}
        assert rows["combat.civ_death_share"]["status"] == status, (share, rows)
    print("CIV_DEATH_SHARE_OK")


def _treasury_measurements(series, reserve=500.0, interest=None, duration=14400):
    measurements = make_measurements(profile="gate", alive=16)
    measurements["meta"]["duration_s"] = duration
    measurements["derived"]["treasury"].update(
        series=series,
        reserve=reserve,
        end_value=series[-1]["value"],
        end_equals_reserve=series[-1]["value"] == reserve,
    )
    if interest is not None:
        measurements["derived"]["bank"]["paid"] = interest
    return measurements


def _treasury_rows(measurements, thresholds=None):
    report = bal.evaluate_run(
        measurements, thresholds or bal.load_thresholds(profile="gate"), "gate", 700
    )
    return {row["id"]: row for row in report["checks"]}, report


def test_treasury_reserve_band_replaces_the_instant_reading():
    fast = _treasury_measurements(
        [
            {"t": 0.0, "value": 400.0},
            {"t": 9000.0, "value": 500.0},
            {"t": 10000.0, "value": 500.0},
        ]
    )
    rows, report = _treasury_rows(fast)
    assert rows["treasury.convergence"]["status"] == "pass", rows[
        "treasury.convergence"
    ]
    assert rows["treasury.convergence"]["value"] == 9000.0
    assert rows["treasury.reserve_floor"]["status"] == "pass", rows[
        "treasury.reserve_floor"
    ]
    assert rows["treasury.reserve_ceiling"]["status"] == "pass"
    assert report["verdict"] == "PASS", report["summary"]

    # The 14 stored 4h runs oscillate 24 gold below the reserve (4.8 percent).
    oscillating = _treasury_measurements(
        [
            {"t": 0.0, "value": 500.0},
            {"t": 5000.0, "value": 476.0},
            {"t": 9000.0, "value": 476.0},
        ]
    )
    rows, _ = _treasury_rows(oscillating)
    assert rows["treasury.reserve_floor"]["status"] == "pass", rows[
        "treasury.reserve_floor"
    ]
    # A dip that recovers by the end still fails: the floor scans the whole
    # post-convergence window, not the last sample.
    dip_then_recover = _treasury_measurements(
        [
            {"t": 0.0, "value": 500.0},
            {"t": 5000.0, "value": 380.0},
            {"t": 9000.0, "value": 500.0},
        ]
    )
    rows, _ = _treasury_rows(dip_then_recover)
    assert rows["treasury.reserve_floor"]["status"] == "fail", rows[
        "treasury.reserve_floor"
    ]

    # A 12h seed dips to 401 after paying 147 interest: the floor is the band
    # plus what was paid, so the dip is explained.
    interest = _treasury_measurements(
        [
            {"t": 0.0, "value": 500.0},
            {"t": 5000.0, "value": 401.0},
            {"t": 9000.0, "value": 425.0},
        ],
        interest=147.0,
    )
    rows, _ = _treasury_rows(interest)
    assert rows["treasury.reserve_floor"]["status"] == "pass", rows[
        "treasury.reserve_floor"
    ]
    # The end balance is a non-blocking probe, not a verdict.
    assert rows["treasury.end_probe"]["status"] == "pass"
    assert rows["treasury.end_probe"]["blocking"] is False
    # The same dip without the interest debit is a real loss.
    uncredited = copy.deepcopy(interest)
    uncredited["derived"]["bank"]["paid"] = 0.0
    uncredited["derived"]["bank"]["paid_treasury"] = 0.0
    rows, _ = _treasury_rows(uncredited)
    assert rows["treasury.reserve_floor"]["status"] == "fail", rows[
        "treasury.reserve_floor"
    ]

    # A balance that climbs above the band after convergence is a mint.
    minted = _treasury_measurements(
        [{"t": 0.0, "value": 500.0}, {"t": 9000.0, "value": 560.0}]
    )
    rows, _ = _treasury_rows(minted)
    assert rows["treasury.reserve_ceiling"]["status"] == "fail", rows[
        "treasury.reserve_ceiling"
    ]

    # Late convergence past the limit fails.
    slow = _treasury_measurements(
        [{"t": 0.0, "value": 400.0}, {"t": 11000.0, "value": 460.0}]
    )
    rows, _ = _treasury_rows(slow)
    assert rows["treasury.convergence"]["status"] == "fail"

    # Never converges: the time band fails at the run's own end instead of
    # skipping, and the reserve band has no window to score.
    never = _treasury_measurements(
        [{"t": 0.0, "value": 400.0}, {"t": 14400.0, "value": 440.0}]
    )
    rows, _ = _treasury_rows(never)
    assert rows["treasury.convergence"]["status"] == "fail", rows[
        "treasury.convergence"
    ]
    assert rows["treasury.convergence"]["value"] == 14400.0
    assert rows["treasury.reserve_floor"]["status"] == "skip"

    # A truncated series must not hide behind a shorter last sample: the
    # declared horizon is past the time limit, so convergence fails.
    truncated = _treasury_measurements(
        [{"t": 0.0, "value": 400.0}, {"t": 10800.0, "value": 430.0}]
    )
    rows, _ = _treasury_rows(truncated)
    assert rows["treasury.convergence"]["status"] == "fail", rows[
        "treasury.convergence"
    ]
    assert rows["treasury.convergence"]["value"] == 14400.0

    # A run ending exactly at the limit without converging also fails: the
    # reported value is one second past the limit so "<=" cannot pass it.
    exact = _treasury_measurements(
        [{"t": 0.0, "value": 400.0}, {"t": 10800.0, "value": 430.0}],
        duration=10800,
    )
    rows, _ = _treasury_rows(exact)
    assert rows["treasury.convergence"]["status"] == "fail", rows[
        "treasury.convergence"
    ]
    assert rows["treasury.convergence"]["value"] == 10801.0
    print("TREASURY_RESERVE_BAND_OK")


def test_stability_slopes_are_a_floor_decided_on_the_median():
    thresholds = bal.load_thresholds(profile="stability-24h")
    runs = []
    for seed, slope in ((700, -0.0005), (701, 0.0), (702, 0.0002)):
        measurements = make_measurements(profile="stability-24h", alive=16)
        measurements["meta"]["duration_s"] = 86400
        measurements["derived"]["stability"].update(
            economic_slope=slope,
            level_slope=slope,
            score_slope=slope,
            population_ratio=1.0,
        )
        runs.append({"seed": seed, "measurements": measurements})
    report = bal.evaluate_profile(runs, thresholds, "stability-24h")
    rows = {row["id"]: row for row in report["checks"]}
    # Median 0.0 is not declining. The old +1e-4 override demanded growth.
    for check_id in (
        "stability.economic_drift",
        "stability.level_decline",
        "stability.score_decline",
    ):
        per_seed = [row for row in report["checks"] if row["id"] == check_id]
        assert [row["blocking"] for row in per_seed] == [False] * 3, per_seed
        assert rows[f"{check_id}.median"]["status"] == "pass", rows[
            f"{check_id}.median"
        ]
    runs[1]["measurements"]["derived"]["stability"]["economic_slope"] = -0.0005
    report = bal.evaluate_profile(runs, thresholds, "stability-24h")
    rows = {row["id"]: row for row in report["checks"]}
    assert rows["stability.economic_drift.median"]["status"] == "fail"
    print("STABILITY_MEDIAN_OK")


def _craft_sample(t, block):
    return {"t": t, "tables": {"craft": dict(block)}}


def test_craft_ledger_identity_and_restart_segment():
    start = {
        "taken": 10,
        "completed": 4,
        "burned": 1,
        "refunded": 3,
        "negative_inventory": 0,
        "in_flight": 2,
    }
    end = {
        "taken": 20,
        "completed": 12,
        "burned": 2,
        "refunded": 4,
        "negative_inventory": 0,
        "in_flight": 2,
    }
    ledger = bal._ledger([_craft_sample(0, start), _craft_sample(10, end)])
    assert ledger["craft_input_loss"] == 0, ledger
    assert ledger["craft_refund_excess"] == 0, ledger
    assert ledger["craft_escrowed_total"] == 10
    leaked = dict(end, completed=11)
    ledger = bal._ledger([_craft_sample(0, start), _craft_sample(10, leaked)])
    assert ledger["craft_input_loss"] == 1, ledger
    # Escrow carried into the window may come back without reading as excess.
    carried = dict(end, refunded=15)
    ledger = bal._ledger([_craft_sample(0, start), _craft_sample(10, carried)])
    assert ledger["craft_refund_excess"] == 0, ledger
    # With no carried escrow the same refund is a real excess.
    no_carry = dict(start, in_flight=0)
    ledger = bal._ledger(
        [_craft_sample(0, no_carry), _craft_sample(10, dict(end, refunded=15))]
    )
    assert ledger["craft_refund_excess"] == 2, ledger
    # A take that is still in flight is not a loss.
    opened = dict(start, taken=11, in_flight=3)
    ledger = bal._ledger([_craft_sample(0, start), _craft_sample(10, opened)])
    assert ledger["craft_input_loss"] == 0, ledger
    # A carried job that finishes: the in-flight delta must cancel its inputs.
    carried_start = dict(start, completed=0, in_flight=2)
    carried_end = dict(carried_start, completed=2, in_flight=0)
    ledger = bal._ledger(
        [_craft_sample(0, carried_start), _craft_sample(10, carried_end)]
    )
    assert ledger["craft_input_loss"] == 0, ledger
    # A server restart resets the counters; the post-restart segment is used.
    restart = dict(start, taken=0, completed=0, burned=0, refunded=0, in_flight=2)
    later = dict(restart, taken=1, completed=2, in_flight=1)
    ledger = bal._ledger(
        [_craft_sample(0, start), _craft_sample(10, restart), _craft_sample(20, later)]
    )
    assert ledger["craft_escrowed_total"] == 1, ledger
    assert ledger["craft_input_loss"] == 0, ledger
    # A partial block is no measurement, never a false loss.
    partial = {k: v for k, v in end.items() if k != "in_flight"}
    assert bal._ledger([_craft_sample(0, start), _craft_sample(10, partial)]) == {}
    print("CRAFT_LEDGER_OK")


def _gm_ledger_sample(t, items, gold):
    return {"t": t, "tables": {"ledger": {"items": items, "gold": gold}}}


def _ledger_block(created, consumed, destroyed, held):
    return {
        "created": created,
        "consumed": consumed,
        "destroyed": destroyed,
        "held": held,
    }


def test_gm_ledger_window_and_restart_segment():
    rows = [
        _gm_ledger_sample(
            0, _ledger_block(10, 3, 1, 6), _ledger_block(100, 20, 10, 70)
        ),
        _gm_ledger_sample(
            60, _ledger_block(15, 3, 1, 11), _ledger_block(110, 20, 10, 80)
        ),
    ]
    ledger = bal._ledger(rows)
    assert ledger["items_drift"] == 0, ledger
    assert ledger["gold_drift"] == 0, ledger
    # -0.5 is as wrong as +0.5, and gold drifts the other way.
    leaked = list(rows)
    leaked[-1] = _gm_ledger_sample(
        60, _ledger_block(15, 5, 1, 10), _ledger_block(110, 20, 10, 81)
    )
    ledger = bal._ledger(leaked)
    assert ledger["items_drift"] == -1, ledger
    assert ledger["gold_drift"] == -1, ledger
    # A restart resets the counters and re-bases held; only the segment after
    # the reset is scored, so the pre-restart window cannot poison it.
    restarted = rows + [
        _gm_ledger_sample(120, _ledger_block(2, 0, 0, 2), _ledger_block(5, 0, 0, 5)),
        _gm_ledger_sample(180, _ledger_block(4, 1, 0, 3), _ledger_block(9, 1, 0, 8)),
    ]
    ledger = bal._ledger(restarted)
    assert ledger["items_drift"] == 0, ledger
    assert ledger["gold_drift"] == 0, ledger
    # The drift reaches the conservation rows the gate scores.
    derived = bal.derive(make_samples(), bal._ledger(rows), TELEMETRY)
    assert derived["conservation"]["items_drift"] == 0
    assert derived["conservation"]["gold_drift"] == 0
    # A present but incomplete craft block drops only the craft identity; the
    # complete ledger blocks still measure (#2307).
    partial = [
        {
            "t": 0,
            "tables": {
                "ledger": rows[0]["tables"]["ledger"],
                "craft": {
                    "taken": 1,
                    "completed": 0,
                    "burned": 0,
                    "refunded": 0,
                    "in_flight": 0,
                },
            },
        },
        {
            "t": 60,
            "tables": {
                "ledger": rows[1]["tables"]["ledger"],
                "craft": {"taken": 2},
            },
        },
    ]
    ledger = bal._ledger(partial)
    assert ledger["items_drift"] == 0, ledger
    assert ledger["gold_drift"] == 0, ledger
    assert (
        "craft_input_loss" not in ledger and "craft_escrowed_total" not in ledger
    ), ledger
    # One sample is no window, and no ledger stays a skip.
    assert bal._ledger(rows[:1]) == {}
    assert bal._ledger([{"t": 0, "tables": {}}]) == {}
    print("GM_LEDGER_OK")


def test_guild_probe_completed_is_the_blocking_row():
    measurements = make_measurements(profile="gate", alive=16)
    measurements["meta"]["duration_s"] = 14400
    report = bal.evaluate_run(
        measurements, bal.load_thresholds(profile="gate"), "gate", 700
    )
    rows = {row["id"]: row for row in report["checks"]}
    assert rows["guilds.probe_completed"]["status"] == "pass", rows[
        "guilds.probe_completed"
    ]
    # The six probe readings stay in the report as non-blocking invariants.
    for check_id in (
        "guilds.count",
        "guilds.members",
        "guilds.vault_gold_in",
        "guilds.vault_gold_out",
        "guilds.vault_items",
        "guilds.audit_entries",
    ):
        assert rows[check_id]["blocking"] is False, rows[check_id]
    broken = copy.deepcopy(measurements)
    broken["samples"][-1]["state"]["guild_probe"] = {
        "skipped": "not in this build",
        "completed": False,
    }
    broken["derived"] = bal.derive(
        broken["samples"], LEDGER, bal._telemetry(broken["samples"])
    )
    report = bal.evaluate_run(broken, bal.load_thresholds(profile="gate"), "gate", 700)
    rows = {row["id"]: row for row in report["checks"]}
    assert rows["guilds.probe_completed"]["status"] == "fail", rows[
        "guilds.probe_completed"
    ]
    # A completed probe over an empty snapshot is a contradiction, not a pass.
    empty_world = copy.deepcopy(measurements)
    empty_world["samples"][-1]["state"]["guilds"] = {
        "count": 0,
        "members_total": 0,
        "vault_gold_total": 0,
        "vault_items_total": 0,
        "audit_entries": 0,
        "vault_gold_in_total": 0,
        "vault_gold_out_total": 0,
    }
    empty_world["derived"] = bal.derive(
        empty_world["samples"], LEDGER, bal._telemetry(empty_world["samples"])
    )
    report = bal.evaluate_run(
        empty_world, bal.load_thresholds(profile="gate"), "gate", 700
    )
    rows = {row["id"]: row for row in report["checks"]}
    assert rows["guilds.probe_completed"]["status"] == "fail", rows[
        "guilds.probe_completed"
    ]
    # Another player's guild in the world must not stand in for the charter
    # the probe itself failed to capture.
    missed = copy.deepcopy(measurements)
    missed["samples"][0]["state"]["guilds"] = dict(GUILD_PEAK)
    missed["samples"][-1]["state"]["guilds"] = {
        "count": 0,
        "members_total": 0,
        "vault_gold_total": 0,
        "vault_items_total": 0,
        "audit_entries": 0,
        "vault_gold_in_total": 0,
        "vault_gold_out_total": 0,
    }
    missed["derived"] = bal.derive(
        missed["samples"], LEDGER, bal._telemetry(missed["samples"])
    )
    assert missed["derived"]["guilds"]["count"] == 1
    report = bal.evaluate_run(missed, bal.load_thresholds(profile="gate"), "gate", 700)
    rows = {row["id"]: row for row in report["checks"]}
    assert rows["guilds.probe_completed"]["status"] == "fail", rows[
        "guilds.probe_completed"
    ]
    print("GUILD_PROBE_COMPLETED_OK")


def main():
    test_conservation_identity()
    test_derive_metrics()
    test_score_slope_from_leaderboard()
    test_derive_without_players_does_not_crash()
    test_zone_deaths_accumulate_deltas()
    test_missing_zone_counters_skip_not_fail()
    test_derive_without_ledger_skips_not_passes()
    test_wash_trade_detected()
    test_wash_trades_accumulate_across_rolling_window()
    test_derive_empty_samples_does_not_crash()
    test_craft_completions_baseline_existing_feed()
    test_craft_completions_rebase_on_restart()
    test_population_ratio_counts_collapse_to_zero()
    test_trimmed_history_keeps_wash_trade_fields()
    test_zero_craft_and_unexercised_sink()
    test_evaluate_pass_and_schema()
    test_evaluate_fail_paths()
    test_empty_run_cannot_pass_gate()
    test_gate_coverage_guard()
    test_horizon_band_boundary()
    test_horizon_coverage_boundary()
    test_in_horizon_skip_still_blocks_coverage()
    test_bank_state_survives_trim()
    test_bank_interest_scores_at_twelve_hours()
    test_bank_interest_bands_fail_on_broken_payment()
    test_bank_treasury_identity()
    test_bank_interest_mint_run_is_labelled()
    test_bank_interest_horizon_and_restart()
    test_bank_wall_clock_gauges_leave_the_fingerprint()
    test_npc_and_acquisition_wall_clock_gauges_leave_the_fingerprint()
    test_stability_slope_below_horizon_is_not_a_coverage_failure()
    test_stability_24h_scores_the_slope_bands()
    test_companion_damage_band_is_horizon_aware()
    test_companion_damage_hourly_bins()
    test_civ_death_share_limit_is_fifty()
    test_treasury_reserve_band_replaces_the_instant_reading()
    test_stability_slopes_are_a_floor_decided_on_the_median()
    test_craft_ledger_identity_and_restart_segment()
    test_gm_ledger_window_and_restart_segment()
    test_guild_probe_completed_is_the_blocking_row()
    test_mixed_horizons_keep_a_long_run_failure()
    test_campaign_profiles()
    test_campaign_index()
    test_campaign_stops_after_a_failing_horizon()
    test_acquisition_telemetry_survives_trim_and_derive()
    test_death_log_survives_trim_and_attributes_deaths()
    test_death_log_is_bounded_deduplicated_and_restart_safe()
    test_death_attribution_tie_order_is_stable()
    test_npc_ai_telemetry_survives_trim_and_derive()
    test_guilds_telemetry_survives_trim_and_derive()
    test_guild_telemetry_ignores_a_bot_founded_guild()
    test_guild_absence_and_zero_world_fail_gate()
    test_probe_sample_recovery_never_raises()
    test_profile_overrides_and_threshold_file()
    test_stability_thresholds_are_resolvable_and_flip_verdicts()
    test_determinism_repeats()
    test_median_seed_decides_profile()
    test_worst_seed_guard_fails_profile()
    test_death_free_seed_can_veto_gate()
    test_run_repeats_write_distinct_measurement_files()
    test_cli_exit_codes()
    test_evaluate_input_errors()
    test_evaluate_rejects_wrong_field_types()
    test_oversized_numbers_are_bad_samples()
    test_baseline_comparison()
    test_matrix_catalog()
    test_committed_baseline_is_readable()
    test_import_has_no_heavy_deps()
    print("BALANCE_HARNESS_OK")


if __name__ == "__main__":
    main()

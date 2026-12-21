"""Balance gate harness (#537): scenario matrix + explicit PASS/FAIL thresholds.

The nightly soak (``ml/conductor/soak.py``) answers "are agents still
alive?". This harness answers "is the game balanced enough to release?":
it runs a mixed-agent profile against a live server, samples the dashboard
(``/api/state``) and the loopback GM stream (``gm_tables``), derives the
balance metrics, scores them against provisional thresholds, and writes
``balance/balance_report.json``. A failing check exits nonzero, so a CI
job or the release checklist can gate on it. The nightly soak is untouched.

Usage::

    # Offline: the matrix, what each scenario needs, what is skipped and why
    python src/ml/balance.py matrix

    # PR smoke (10 min, 10 agents; server must already be up, see README)
    python src/ml/balance.py run --profile smoke

    # Release gate (4h x 20 agents x seeds 700/701/702)
    python src/ml/balance.py run --profile gate

    # 1.0 campaign: the core horizon set, indexed into one file
    python src/ml/balance.py campaign --set core --commit "$(git rev-parse --short HEAD)"

    # Re-score stored measurements, comparing against the v0.10.0 baseline
    python src/ml/balance.py evaluate --measurements balance/measurements-gate-700.json \
        --baseline balance/baseline-08f7453.json

    # Capture a baseline (default: 08f7453, seed 700, 1h, 20 agents)
    python src/ml/balance.py baseline --seed 700 --commit 8f7453 \
        --out balance/baseline-08f7453.json

    # Opt-in scale evidence: one rank vs four ranks at the same seed
    python src/ml/balance.py scale-evidence \
        --single balance/measurements-smoke-700.json \
        --multi balance/measurements-smoke-700-r1.json \
        --single-ranks 1 --multi-ranks 4 --multi-total-steps 2000 \
        --single-actual-steps 500 --multi-actual-steps 500

    Both actual step counts are required. A report without them is marked
    incomplete instead of treating the requested budget as observed execution.

Override the thresholds without editing code with ``--thresholds FILE``, a
JSON object deep-merged over :data:`DEFAULT_THRESHOLDS`; profile overrides
in :data:`PROFILES` only relax checks a shorter profile cannot exercise.

A multi-seed profile is decided on the median seed: each thresholded metric
is scored once against the median of its per-seed values, and the per-seed
rows stay in the report as non-blocking evidence. The two combat death-rate
floors also keep a hard worst-seed guard at
:data:`WORST_SEED_DEATHS_PER_HOUR_MIN` so a quiet seed cannot be averaged
away.

A band declares the minimum run duration it needs in
:data:`CHECK_MIN_ELAPSED_S`. Below that horizon it is an ``out_of_horizon``
skip with the reason recorded, never a coverage failure; a skip inside the
horizon still fails coverage. The report's ``coverage`` block lists, per
declared scenario, what the run's horizon could exercise, and ``matrix``
prints each band's minimum.
"""

import argparse
import asyncio
import calendar
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from itertools import pairwise

# ``python src/ml/balance.py`` puts src/ml/ on sys.path, not the repo root; the
# conductor/plugins imports below expect the root (same as soak.py).
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

REPORT_SCHEMA = "balance_report/v1"
BASELINE_SCHEMA = "balance_baseline/v1"
SCALE_EVIDENCE_SCHEMA = "ml_distributed_scale_evidence/v1"
CAMPAIGN_SCHEMA = "balance_campaign/v1"

# The reference capture from issue #537 section 1. Later runs compare
# against the stored file, never against a freshly run scenario.
DEFAULT_BASELINE = "balance/baseline-08f7453.json"
DEFAULT_REFERENCE_COMMIT = "08f7453"

# Startup ramp: waves spawn over the first minute, so the liveness floor is
# read after this window (the final sample still counts on its own).
LIVENESS_WARMUP_S = 60.0

# Provisional thresholds: defaults from issue #537 section 4. Keep them
# here (not scattered through the checks) so the owner can tune one block.
DEFAULT_THRESHOLDS = {
    "conservation": {
        "max_items_drift": 0.0,
        "max_gold_drift": 0.0,
    },
    "treasury": {
        # Convergence is scored as the time to reach the band, not the
        # deviation at one fixed instant: the treasury sits on the reserve
        # long before 1800s, so an instantaneous reading was always 0.
        # Once converged, the treasury may dip by this band plus interest
        # paid (a tranche is a legitimate debit the reserve cannot absorb)
        # and may not climb above the band. The 14 stored 4h gate runs read
        # 4.8 percent below and 6.8 above; the 12h seeds read 19.8 below
        # with 147 interest paid, so 10 percent plus interest covers both.
        "band_pct_of_reserve": 10.0,
        "max_t10_s": 10800.0,
        "steady_after_s": 1800.0,
        # Non-blocking end-balance probe: 2.5 times the 10 percent band, so a
        # normal interest dip is recorded as evidence without gating, while
        # a collapse stays visible in the report.
        "end_probe_pct": 25.0,
    },
    "bank": {
        # A 6h tranche means a 12h seed pays at least once; a zero payment is
        # a loop that never ran, not a quiet world.
        "min_paid": 1,
        # The bank credit and the source debit are the same integer gold; one
        # gold of slack covers a sample taken between the credit and the read.
        "max_source_drift": 1,
        # Funding 0 is a transfer and must never mint.
        "max_mint_on_treasury": 0,
        # Per account and per tick a payout cannot exceed the cap.
        "max_cap_excess": 0,
        # One-sided identity: interest from the treasury never exceeds the
        # un-sunk treasury income minus the net treasury change. Other
        # treasury outflows only widen the margin; one gold absorbs counter
        # rounding. The campaign calibrates it against a live 12h run.
        "max_treasury_gap": 1,
        # The treasury can only grow by what the market banked into it, so a
        # positive delta-minus-banked is an unexplained mint. The 12h seeds
        # read -1395, -1968 and -1591.
        "max_treasury_delta_excess": 0,
    },
    "combat": {
        # Civilian rooms are most of the map and the normal hunting ground, so
        # their share of deaths is high by construction; the share check only
        # guards against wild zones going inert. What #538 actually promises is
        # that civ zones still kill at a nonzero rate, just less often and with
        # no item scatter -- the rate floor below is that promise.
        "civ_deaths_per_hour_min": 0.5,
        # Observed 10.4 to 20.2 across the 14-seed review; a 95 limit could
        # only fire after the wild floor was already inert.
        "civ_death_share_pct_max": 50.0,
        "wild_deaths_per_hour_min": 0.5,
        "deaths_per_kill_max": 1.5,
        # Companion damage share grows with run length because companions are
        # adopted through the run: 6 active at hour 1 to 19 at hour 11, while
        # the mean companion level only moves 1.0 to 1.8 and no damage code
        # changed since v0.50.0. A flat interval calibrated on 4h runs fails
        # 12h seeds. The expected curve is a saturating fit anchored on both
        # horizons (mean 25.05 at 4h, 34.71 at 12h):
        #   expected(h) = 43.0 * h / (h + 2.88)
        # At 4h it is exactly 25.0, so the +/-9 tolerance reproduces the old
        # band exactly, [16, 34], and yields [25.68, 43.68] at 12h. It caps at
        # 43.0, the observed late-hour plateau (41 to 43.5 at hour 12). The 1h
        # startup transient is excluded by the 4h minimum horizon.
        "companion_damage_share_expected_saturation_pct": 43.0,
        "companion_damage_share_expected_half_hours": 2.88,
        "companion_damage_share_residual_min": -9.0,
        "companion_damage_share_residual_max": 9.0,
        # Hard dominance guard, independent of the horizon model: companions
        # must never out-damage the whole player population.
        "companion_damage_share_pct_max": 50.0,
    },
    "craft": {
        "max_input_loss": 0.0,
        "max_refund_excess": 0.0,
        "max_negative_inventory": 0,
        "min_completions": 1,
    },
    "market": {
        "max_median_spread_pct": 25.0,
        "min_trade_volume": 1,
        "max_wash_trades": 0,
    },
    "guilds": {
        # Probe floors, not balance floors: each seed founds a charter and
        # moves gold through the vault, so a zero here means the measurement
        # broke, not that the world was quiet.
        "min_guilds": 1,
        "min_members": 2,
        "min_vault_gold_in": 1,
        "min_vault_gold_out": 1,
        "min_vault_items": 1,
        "min_audit_entries": 6,
        "max_conservation_drift": 0.0,
    },
    "arena": {
        # Probe floors, not balance floors: the probe drives two scripted
        # matches per seed, so a zero count means the probe could not make
        # the arena work, not that the world was quiet. A match moves no
        # value, so the deltas are hard zeros rather than bands.
        "min_matches": 2,
        "max_gold_delta": 0.0,
        "max_items_delta": 0,
        "max_deaths": 0,
    },
    "liveness": {
        "min_agents": 10,
    },
    "stability": {
        "economic_slope_max": -1e-4,
        "level_slope_max": -1e-4,
        "score_slope_max": -1e-4,
        "min_population_ratio": 0.8,
    },
    "determinism": {
        "enabled": True,
    },
    "npc_ai_v2": {
        "min_aggro_acquired": 1,
        "max_flee_delta": 0.0,
    },
}

# The median seed decides a multi-seed profile, but the combat death-rate
# floors need a floor no single seed may fall below: averaging away an inert
# world would make the gate green on a run that never fought.
WORST_SEED_DEATHS_PER_HOUR_MIN = 0.25
WORST_SEED_GUARD_IDS = (
    "combat.wild_deaths_per_hour",
    "combat.civ_deaths_per_hour",
)

# Scenario catalog. ``unlanded`` is a hard skip: the measurement does not
# exist yet, so the scenario is reported and never silently counted as
# passing. ``observed_only`` scenarios collect what the server exposes and
# carry no thresholds (they feed the release-notes table instead).

# The guild probe can only skip against a server built before its surface; the
# gate guard turns that skip into a failure while this build ships the verb.
GUILD_SURFACE_ISSUE = "#588"

SCENARIOS = {
    "economy": {
        "title": "Sources vs sinks, treasury convergence, market sink",
        "issue": "#537",
    },
    "combat": {
        "title": "Deaths/hour, attacks-to-kill, potion use, companion share",
        "issue": "#537",
    },
    "craft": {
        "title": "Throughput, cancel/refund, escrow conservation",
        "issue": "#501",
    },
    "market": {
        "title": "Spread, volume, price drift, wash trades",
        "issue": "#537",
    },
    "liveness": {
        "title": "Alive agents through the run (after the spawn ramp)",
        "issue": "#537",
    },
    "determinism": {
        "title": "Same seed -> identical fingerprints",
        "issue": "#537",
        # One run cannot compare fingerprints; evaluate_profile adds the check
        # once a seed has two runs, so a single-run report has no band to score.
        "cross_run": "same-seed comparison needs two runs; evaluate_profile scores it",
    },
    "acquisition": {
        "title": "Drop rate, craft cost, shop price vs time-to-earn",
        "issue": "#532",
    },
    "guilds": {
        "title": "Charter, membership, vault movement, audit log",
        "issue": "#588",
    },
    "arena": {
        "title": "Pairing, rating transfer, no value moved, no deaths",
        "issue": "#656",
    },
    "progression": {
        "title": "XP/hour, level curve, quest completion rate",
        "issue": "#537",
        "observed_only": "server exposes score, not xp; quest completions "
        "and the level curve are recorded, xp/hour is not measurable",
    },
    "party": {
        "title": "Solo vs party, aggro tanking, downed/revive spend",
        "issue": "#537",
        "observed_only": "dungeon solo/group clears are recorded; aggro "
        "attribution and revive spend are not exposed",
    },
    "npc_ai_v2": {
        "title": "Aggro/leash/flee rates, deaths per room",
        "issue": "#536",
    },
}

PROFILES = {
    "smoke": {
        "description": "PR smoke: economy + craft + combat on a fresh world",
        "duration_s": 600.0,
        "agents": 10,
        "min_agents": 8,
        "seeds": (700,),
        "slots": (
            "linear",
            "hunter",
            "gather",
            "dungeon",
            "market",
            "crafter",
        ),
        "scenarios": ("economy", "combat", "craft", "market", "liveness"),
        # 10 minutes is shorter than the treasury convergence window, so
        # economy records observations without a coverage requirement here.
        "coverage": ("combat", "craft", "market", "liveness"),
        "threshold_overrides": {
            # 10 minutes cannot exercise a 30-minute convergence window or
            # guarantee recipe inputs are found; the counts are reported,
            # the gate reads them over 4 hours.
            "craft": {"min_completions": 0},
        },
    },
    "gate": {
        "description": "Release gate: full matrix, 4h, seeds 700/701/702; "
        "median seed decides with a 0.25/h worst-seed guard",
        "duration_s": 14400.0,
        "agents": 20,
        "min_agents": 16,
        "seeds": (700, 701, 702),
        "slots": (
            "linear",
            "hunter",
            "gather",
            "dungeon",
            "market",
            "commissioner",
            "crafter",
            "quester",
            "party_leader",
        ),
        "scenarios": (
            "economy",
            "combat",
            "craft",
            "acquisition",
            "progression",
            "party",
            "market",
            "determinism",
            "liveness",
            "guilds",
            "arena",
            "npc_ai_v2",
        ),
        "coverage": (
            "economy",
            "combat",
            "craft",
            "guilds",
            "arena",
            "market",
            "liveness",
            "npc_ai_v2",
        ),
        "threshold_overrides": {},
    },
    "stability": {
        "description": "Stability: 24h, 20 agents, seeds 700/701/702",
        "duration_s": 86400.0,
        "agents": 20,
        "min_agents": 16,
        "stability_bands": True,
        "seeds": (700, 701, 702),
        "slots": (
            "linear",
            "hunter",
            "gather",
            "dungeon",
            "market",
            "commissioner",
            "crafter",
            "quester",
            "party_leader",
        ),
        "scenarios": (
            "economy",
            "combat",
            "craft",
            "market",
            "liveness",
            "determinism",
            "acquisition",
            "progression",
            "party",
            "npc_ai_v2",
        ),
        "coverage": ("economy", "combat", "craft", "market", "liveness", "progression"),
        # The slope floors stay at the default -1e-4: a stable world may hold
        # its level, it does not have to grow. The median seed decides.
        "threshold_overrides": {},
    },
    # 1.0 campaign horizons (#1492). Each profile is one horizon; the
    # campaign subcommand runs the named set and indexes their reports.
    "determinism-1h": {
        "description": "H0 determinism: 1h, 20 agents, seeds 700/701; the "
        "campaign runs two repeats per seed",
        "duration_s": 3600.0,
        "agents": 20,
        "min_agents": 16,
        "seeds": (700, 701),
        "slots": (
            "linear",
            "hunter",
            "gather",
            "dungeon",
            "market",
            "commissioner",
            "crafter",
            "quester",
            "party_leader",
        ),
        "scenarios": ("determinism",),
        "coverage": ("determinism",),
        "threshold_overrides": {},
        # A live run does not control the command/tick interleaving and the
        # fingerprint includes the episode count, so exact same-seed equality
        # is recorded as an observation, not a gate (#1561). Determinism is
        # promised for a replay under a fixed interleaving.
        "out_of_scope": {
            "determinism": "#1561: live same-seed fingerprint equality is not "
            "promised; the world is deterministic only under a fixed "
            "command/tick interleaving, and the fingerprint includes the "
            "episode count",
        },
    },
    "gate-12h": {
        "description": "H2 extended gate: full matrix, 12h, seeds 700-704",
        "duration_s": 43200.0,
        "agents": 20,
        "min_agents": 16,
        "seeds": (700, 701, 702, 703, 704),
        "slots": (
            "linear",
            "hunter",
            "gather",
            "dungeon",
            "market",
            "commissioner",
            "crafter",
            "quester",
            "party_leader",
        ),
        # Same matrix as gate. A band that declares a 6h or 24h minimum is
        # scored here and reported out of horizon by the 4h gate.
        "scenarios": (
            "economy",
            "combat",
            "craft",
            "acquisition",
            "progression",
            "party",
            "market",
            "determinism",
            "liveness",
            "guilds",
            "arena",
            "npc_ai_v2",
        ),
        "coverage": (
            "economy",
            "combat",
            "craft",
            "guilds",
            "arena",
            "market",
            "liveness",
            "npc_ai_v2",
        ),
        "threshold_overrides": {},
    },
    "stability-24h": {
        "description": "H3 stability: full matrix plus stability slopes, "
        "24h, seeds 700/701/702",
        "duration_s": 86400.0,
        "agents": 20,
        "min_agents": 16,
        "stability_bands": True,
        "seeds": (700, 701, 702),
        "slots": (
            "linear",
            "hunter",
            "gather",
            "dungeon",
            "market",
            "commissioner",
            "crafter",
            "quester",
            "party_leader",
        ),
        "scenarios": (
            "economy",
            "combat",
            "craft",
            "acquisition",
            "progression",
            "party",
            "market",
            "determinism",
            "liveness",
            "guilds",
            "arena",
            "npc_ai_v2",
        ),
        "coverage": (
            "economy",
            "combat",
            "craft",
            "guilds",
            "arena",
            "market",
            "liveness",
            "npc_ai_v2",
        ),
        "threshold_overrides": {},
    },
    "endurance-72h": {
        "description": "H4 endurance: 72h, 20 agents, seed 700; liveness, "
        "conservation, economy and combat",
        "duration_s": 259200.0,
        "agents": 20,
        "min_agents": 16,
        "seeds": (700,),
        "slots": (
            "linear",
            "hunter",
            "gather",
            "dungeon",
            "market",
            "commissioner",
            "crafter",
            "quester",
            "party_leader",
        ),
        "scenarios": ("economy", "combat", "liveness"),
        "coverage": ("economy", "combat", "liveness"),
        "threshold_overrides": {},
    },
    "baseline": {
        "description": "Reference capture: 1h, 20 agents, seed 700 (issue #537 section 1)",
        "duration_s": 3600.0,
        "agents": 20,
        "min_agents": 16,
        "seeds": (700,),
        "slots": (
            "linear",
            "hunter",
            "gather",
            "dungeon",
            "market",
            "commissioner",
        ),
        "scenarios": ("economy", "combat", "craft", "market", "liveness"),
        "coverage": ("economy", "combat", "craft", "market", "liveness"),
        "threshold_overrides": {},
    },
}

# Named horizon sets for the campaign subcommand (#1492). Order is the run
# order; a failing horizon stops the set, so a 72h endurance run never follows
# a failed 4h gate.
CAMPAIGNS = {
    "core": (
        {"id": "H0", "profile": "determinism-1h", "repeats": 2},
        {"id": "H1", "profile": "gate"},
        {"id": "H2", "profile": "gate-12h"},
        {"id": "H3", "profile": "stability-24h"},
        {"id": "H4", "profile": "endurance-72h"},
    ),
}

# (id, scenario, metric, op, threshold path, blocking)
# op: "==", "<=", ">=", "in" (inclusive band, threshold path is a pair),
# "is" (boolean identity). Every threshold path resolves inside the merged
# thresholds dict; nothing numeric lives in this table.
CHECKS = (
    (
        "conservation.items_drift",
        "economy",
        "conservation.items_drift",
        "<=",
        ("conservation", "max_items_drift"),
        True,
    ),
    (
        "conservation.gold_drift",
        "economy",
        "conservation.gold_drift",
        "<=",
        ("conservation", "max_gold_drift"),
        True,
    ),
    (
        "treasury.convergence",
        "economy",
        "treasury.t10_s",
        "<=",
        ("treasury", "max_t10_s"),
        True,
    ),
    (
        "treasury.reserve_floor",
        "economy",
        "treasury.converged_floor_excess_pct",
        "<=",
        ("treasury", "band_pct_of_reserve"),
        True,
    ),
    (
        "treasury.reserve_ceiling",
        "economy",
        "treasury.converged_ceiling_pct",
        "<=",
        ("treasury", "band_pct_of_reserve"),
        True,
    ),
    # Evidence, not a gate: the end balance is one instant of an oscillating
    # series, so it is recorded with a generous limit and never blocks.
    (
        "treasury.end_probe",
        "economy",
        "treasury.end_band_pct",
        "<=",
        ("treasury", "end_probe_pct"),
        False,
    ),
    ("treasury.sink_grew", "economy", "treasury.sink_grew", "is", True, True),
    (
        "treasury.not_monotonic",
        "economy",
        "treasury.monotonic_climb",
        "is",
        False,
        True,
    ),
    (
        "bank.paid",
        "economy",
        "economy.interest_paid",
        ">=",
        ("bank", "min_paid"),
        True,
    ),
    (
        "bank.source_drift",
        "economy",
        "bank.source_drift",
        "<=",
        ("bank", "max_source_drift"),
        True,
    ),
    (
        "bank.mint_on_treasury",
        "economy",
        "bank.mint_on_treasury",
        "<=",
        ("bank", "max_mint_on_treasury"),
        True,
    ),
    (
        "bank.cap_excess",
        "economy",
        "bank.cap_excess",
        "<=",
        ("bank", "max_cap_excess"),
        True,
    ),
    (
        "bank.treasury_negative",
        "economy",
        "bank.treasury_negative",
        "is",
        False,
        True,
    ),
    (
        "bank.treasury_gap",
        "economy",
        "bank.treasury_gap",
        "<=",
        ("bank", "max_treasury_gap"),
        True,
    ),
    (
        "bank.treasury_no_mint",
        "economy",
        "bank.treasury_delta_excess",
        "<=",
        ("bank", "max_treasury_delta_excess"),
        True,
    ),
    (
        "combat.civ_deaths_per_hour",
        "combat",
        "combat.civ_deaths_per_hour",
        ">=",
        ("combat", "civ_deaths_per_hour_min"),
        True,
    ),
    (
        "combat.civ_death_share",
        "combat",
        "combat.civ_death_share_pct",
        "<=",
        ("combat", "civ_death_share_pct_max"),
        True,
    ),
    (
        "combat.wild_deaths_per_hour",
        "combat",
        "combat.wild_deaths_per_hour",
        ">=",
        ("combat", "wild_deaths_per_hour_min"),
        True,
    ),
    (
        "combat.deaths_per_kill",
        "combat",
        "combat.deaths_per_kill",
        "<=",
        ("combat", "deaths_per_kill_max"),
        True,
    ),
    (
        "combat.companion_damage_share",
        "combat",
        "combat.companion_damage_share_residual_pct",
        "in",
        (
            "combat",
            "companion_damage_share_residual_min",
            "combat",
            "companion_damage_share_residual_max",
        ),
        True,
    ),
    (
        "combat.companion_damage_share_ceiling",
        "combat",
        "combat.companion_damage_share_pct",
        "<=",
        ("combat", "companion_damage_share_pct_max"),
        True,
    ),
    (
        "craft.input_loss",
        "craft",
        "craft.input_loss",
        "<=",
        ("craft", "max_input_loss"),
        True,
    ),
    (
        "craft.refund_excess",
        "craft",
        "craft.refund_excess",
        "<=",
        ("craft", "max_refund_excess"),
        True,
    ),
    (
        "craft.negative_inventory",
        "craft",
        "craft.negative_inventory",
        "<=",
        ("craft", "max_negative_inventory"),
        True,
    ),
    (
        "craft.completions",
        "craft",
        "craft.completions",
        ">=",
        ("craft", "min_completions"),
        True,
    ),
    (
        "market.median_spread",
        "market",
        "market.median_spread_pct",
        "<=",
        ("market", "max_median_spread_pct"),
        True,
    ),
    (
        "market.trade_volume",
        "market",
        "market.trade_volume",
        ">=",
        ("market", "min_trade_volume"),
        True,
    ),
    (
        "market.wash_trades",
        "market",
        "market.wash_trades",
        "<=",
        ("market", "max_wash_trades"),
        True,
    ),
    # Guild probe invariants. The scripted charter moves exactly the gold and
    # item it plans to, so these readings sit on their limits by construction;
    # they are kept as non-blocking evidence. One blocking boolean says the
    # probe finished, and the two identities below still catch leaked value.
    (
        "guilds.count",
        "guilds",
        "guilds.count",
        ">=",
        ("guilds", "min_guilds"),
        False,
    ),
    (
        "guilds.members",
        "guilds",
        "guilds.members",
        ">=",
        ("guilds", "min_members"),
        False,
    ),
    (
        "guilds.vault_gold_in",
        "guilds",
        "guilds.vault_gold_in",
        ">=",
        ("guilds", "min_vault_gold_in"),
        False,
    ),
    (
        "guilds.vault_gold_out",
        "guilds",
        "guilds.vault_gold_out",
        ">=",
        ("guilds", "min_vault_gold_out"),
        False,
    ),
    (
        "guilds.vault_items",
        "guilds",
        "guilds.vault_items",
        ">=",
        ("guilds", "min_vault_items"),
        False,
    ),
    (
        "guilds.audit_entries",
        "guilds",
        "guilds.audit_entries",
        ">=",
        ("guilds", "min_audit_entries"),
        False,
    ),
    ("guilds.probe_completed", "guilds", "guilds.probe_completed", "is", True, True),
    (
        "guilds.conservation",
        "guilds",
        "guilds.conservation_drift",
        "<=",
        ("guilds", "max_conservation_drift"),
        True,
    ),
    ("guilds.gold_conserved", "guilds", "guilds.gold_conserved", "is", True, True),
    # Arena (#656): the probe drives real matches, so every row below is a
    # direct reading of what a match did, not an inference from world totals.
    ("arena.pairs_matched", "arena", "arena.pairs_matched", "is", True, True),
    (
        "arena.matches_completed",
        "arena",
        "arena.matches_completed",
        ">=",
        ("arena", "min_matches"),
        True,
    ),
    ("arena.rating_conserved", "arena", "arena.rating_conserved", "is", True, True),
    (
        "arena.gold_delta",
        "arena",
        "arena.gold_delta",
        "<=",
        ("arena", "max_gold_delta"),
        True,
    ),
    (
        "arena.items_delta",
        "arena",
        "arena.items_delta",
        "<=",
        ("arena", "max_items_delta"),
        True,
    ),
    (
        "arena.civ_deaths",
        "arena",
        "arena.civ_deaths_delta",
        "<=",
        ("arena", "max_deaths"),
        True,
    ),
    (
        "arena.wild_deaths",
        "arena",
        "arena.wild_deaths_delta",
        "<=",
        ("arena", "max_deaths"),
        True,
    ),
    ("arena.determinism", "arena", "arena.determinism", "is", True, True),
    # The server-owned season (#66): real matches must land in the record,
    # and a scratch rotation must close, bracket and freeze a season.
    ("arena.season_recorded", "arena", "arena.season_recorded", "is", True, True),
    ("arena.season_conserved", "arena", "arena.season_conserved", "is", True, True),
    ("arena.season_rotated", "arena", "arena.season_rotated", "is", True, True),
    ("arena.season_bracketed", "arena", "arena.season_bracketed", "is", True, True),
    ("arena.season_immutable", "arena", "arena.season_immutable", "is", True, True),
    (
        "liveness.min_agents",
        "liveness",
        "liveness.min_alive",
        ">=",
        ("liveness", "min_agents"),
        True,
    ),
    (
        "npc_ai_v2.telemetry_present",
        "npc_ai_v2",
        "npc_ai_v2.telemetry_present",
        "is",
        True,
        True,
    ),
    (
        "npc_ai_v2.aggro_acquired",
        "npc_ai_v2",
        "npc_ai_v2.aggro_acquired",
        ">=",
        ("npc_ai_v2", "min_aggro_acquired"),
        True,
    ),
    (
        "npc_ai_v2.flee_consistency",
        "npc_ai_v2",
        "npc_ai_v2.flee_delta",
        "<=",
        ("npc_ai_v2", "max_flee_delta"),
        True,
    ),
)

# The stability slopes are the same kind of band as CHECKS, but only the
# stability profiles declare them. Keeping them in one table means the median
# seed rule, the horizon skip and the report schema apply unchanged.
STABILITY_CHECKS = (
    (
        "stability.economic_drift",
        "economy",
        "stability.economic_slope",
        ">=",
        ("stability", "economic_slope_max"),
        True,
    ),
    (
        "stability.level_decline",
        "progression",
        "stability.level_slope",
        ">=",
        ("stability", "level_slope_max"),
        True,
    ),
    (
        "stability.score_decline",
        "progression",
        "stability.score_slope",
        ">=",
        ("stability", "score_slope_max"),
        True,
    ),
    (
        "stability.population_vitality",
        "liveness",
        "stability.population_ratio",
        ">=",
        ("stability", "min_population_ratio"),
        True,
    ),
)

# Minimum run duration each band needs before it can be scored (#1492). Below
# its horizon a band is an ``out_of_horizon`` skip with the reason recorded,
# never a coverage failure; a skip inside the horizon still fails coverage.
# Durations are mechanical, not statistical: the treasury band needs its
# convergence window, and the stability slopes need the stability profile's
# 24h series. Bands absent from this table need no minimum. Never raise a
# minimum to hide a flaky band: fix the band instead.
CHECK_MIN_ELAPSED_S = {
    "treasury.convergence": 1800.0,
    "treasury.reserve_floor": 1800.0,
    "treasury.reserve_ceiling": 1800.0,
    "treasury.end_probe": 1800.0,
    "treasury.sink_grew": 1800.0,
    "treasury.not_monotonic": 1800.0,
    # The bank pays one tranche every 6h on a wall-clock loop, so a 6h run can
    # end just before its first payment. Only a 12h window is guaranteed to
    # contain one (#1489).
    "bank.paid": 43200.0,
    "bank.source_drift": 43200.0,
    "bank.mint_on_treasury": 43200.0,
    "bank.cap_excess": 43200.0,
    "bank.treasury_negative": 43200.0,
    "bank.treasury_gap": 43200.0,
    "bank.treasury_no_mint": 43200.0,
    # The companion share model is anchored on the 4h and 12h gate horizons;
    # the first hour is a startup transient with few companions adopted. The
    # 50 percent dominance ceiling has no minimum: it is a hard cap.
    "combat.companion_damage_share": 14400.0,
    "stability.economic_drift": 86400.0,
    "stability.level_decline": 86400.0,
    "stability.score_decline": 86400.0,
    "stability.population_vitality": 86400.0,
}

# Metrics that are recorded but have no threshold in issue #537 section 4.
OBSERVATIONS = (
    ("economy", "economy.tax_effective_pct"),
    ("economy", "economy.sunk_lifetime"),
    ("economy", "treasury.band_pct"),
    ("combat", "combat.deaths"),
    ("combat", "combat.deaths_per_hour"),
    ("combat", "combat.attacks_to_kill"),
    ("combat", "combat.potions_per_hour"),
    ("craft", "craft.completions"),
    ("progression", "progression.quest_completions"),
    ("progression", "progression.level_counts"),
    ("party", "party.solo_clears"),
    ("party", "party.group_clears"),
    ("party", "party.revive_gold_per_hour"),
    ("acquisition", "acquisition.drop_rate"),
    ("acquisition", "acquisition.craft_cost_ratio"),
    ("acquisition", "acquisition.shop_time_to_earn_s"),
    ("determinism", "determinism.fingerprint"),
    ("arena", "arena.ladder_size"),
    ("arena", "arena.steps"),
    ("arena", "arena.season_played"),
    ("arena", "arena.season_bouts"),
    ("arena", "arena.seasons_closed"),
    ("arena", "arena.season_durable"),
)

REQUIRED_MEASUREMENT_FIELDS = ("meta", "samples", "derived")


def _deep_merge(base, override):
    """Recursive dict merge; later values win, unknown keys are kept."""
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_thresholds(path=None, profile=None):
    """Defaults <- profile overrides <- JSON file (last wins)."""
    thresholds = _deep_merge(DEFAULT_THRESHOLDS, {})
    spec = PROFILES.get(profile or "", {})
    thresholds = _deep_merge(thresholds, spec.get("threshold_overrides", {}))
    if profile in PROFILES:
        thresholds = _deep_merge(
            thresholds, {"liveness": {"min_agents": PROFILES[profile]["min_agents"]}}
        )
    if path:
        with open(path, encoding="utf-8") as fh:
            thresholds = _deep_merge(thresholds, json.load(fh))
    return thresholds


def resolve_threshold(thresholds, path):
    """Fail loudly on a typo: a missing threshold must never pass a gate."""
    node = thresholds
    for key in path:
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"threshold not configured: {'.'.join(path)}")
        node = node[key]
    return node


def _slope(series):
    if len(series) < 2:
        return 0.0
    t_start, y_start = series[0]
    t_end, y_end = series[-1]
    if t_end == t_start:
        return 0.0
    return (y_end - y_start) / (t_end - t_start)


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _state(sample):
    return sample.get("state") or {}


def _market(sample):
    return _state(sample).get("market") or {}


def _total_score(state):
    """World score: the explicit total when present, else the score board sum.

    /api/state publishes per-player leaderboard rows, not a total, so summing
    the already-trimmed ``scores`` list is the only measurable source.
    """
    total = _num(state.get("total_score"))
    if total is not None:
        return total
    scores = state.get("scores")
    if not isinstance(scores, list) or not scores:
        return None
    return sum(_num(row.get("score")) or 0.0 for row in scores if isinstance(row, dict))


def _first_number(values):
    for value in values:
        number = _num(value)
        if number is not None:
            return number
    return None


def _median(values):
    clean = [v for v in values if v is not None]
    return round(statistics.median(clean), 3) if clean else None


def conservation_drift(created, consumed, destroyed, held):
    """The issue #537 identity: created - consumed - destroyed == held.

    ``held`` is inventory + ground + escrow (and, for gold, banked and
    treasury). Exact zero is the only correct answer; anything else is a
    duping or deletion bug, not a rounding error.
    """
    return round(float(created) - float(consumed) - float(destroyed) - float(held), 6)


def _ledger_drift(ledger, kind):
    precomputed = _num(ledger.get(f"{kind}_drift"))
    if precomputed is not None:
        return precomputed
    block = ledger.get(kind) or {}
    values = [
        _num(block.get(key)) for key in ("created", "consumed", "destroyed", "held")
    ]
    if any(value is None for value in values):
        return None
    return conservation_drift(*values)


def _refund_excess(ledger):
    precomputed = _num(ledger.get("craft_refund_excess"))
    if precomputed is not None:
        return precomputed
    refunded = _num(ledger.get("craft_refunded_total"))
    escrowed = _num(ledger.get("craft_escrowed_total"))
    if refunded is None or escrowed is None:
        return None
    return round(max(0.0, refunded - escrowed), 6)


def _guild_telemetry(samples):
    """The probe's own snapshot plus its client-side ledger.

    Not the last sample: the probe disbands its charter, so the final read
    always shows an empty guild world. Not the sample with the most guilds
    either (#688): a bot that founds a throwaway guild outranks the probe on
    that count while holding nothing, so a probe that moved gold reported
    zero movement. The probe's peak read was taken while its own vault held
    gold and an item, so that read is the measurement; the peak scan stays as
    the fallback for a run whose probe left no snapshot. ``guild_probe`` is
    client-side evidence -- the server publishes vault totals, never the
    per-op purse deltas the conservation identity needs.
    """
    best, best_key, probe, probe_guilds, probe_key = {}, None, {}, {}, None
    for sample in samples:
        state = sample.get("state") or {}
        guilds = state.get("guilds")
        if not isinstance(guilds, dict) or not guilds:
            guilds = (sample.get("tables") or {}).get("guilds")
        candidate = state.get("guild_probe")
        has_probe = isinstance(candidate, dict) and bool(candidate)
        if isinstance(guilds, dict) and guilds:
            key = (
                _num(guilds.get("count")) or 0.0,
                _num(guilds.get("members_total")) or 0.0,
                _num(guilds.get("audit_entries_written")) or 0.0,
            )
            if best_key is None or key >= best_key:
                best, best_key = guilds, key
            # A probe sample read after the charter disbanded carries the
            # probe block and an empty guild world; only a read that still
            # saw a guild can be the measurement.
            if has_probe and key[0] >= 1.0:
                read_key = (_num(guilds.get("audit_entries_written")) or 0.0,)
                if probe_key is None or read_key >= probe_key:
                    probe_guilds, probe_key = guilds, read_key
        if has_probe:
            probe = candidate
    return {
        "guilds": probe_guilds or best,
        "probe_guilds": probe_guilds,
        "guild_probe": probe,
    }


def _arena_telemetry(samples):
    """The probe sample's ledger plus the server's arena slice.

    Unlike guilds there is no peak to pick: the probe fights its own
    scripted match and reports what happened, so the last sample carrying
    ``arena_probe`` is the measurement. The ladder and queues beside it
    come from the same snapshot the gate reads for everything else.
    """
    probe, snapshot = {}, {}
    for sample in samples:
        state = sample.get("state") or {}
        candidate = state.get("arena_probe")
        if isinstance(candidate, dict) and candidate:
            probe = candidate
            snapshot = state.get("arena") or {}
    return {"arena": snapshot, "arena_probe": probe}


def _vault_drift(stats):
    """vault_gold_in_total - vault_gold_out_total - vault_gold_total."""
    gold_in = _num(stats.get("vault_gold_in_total"))
    gold_out = _num(stats.get("vault_gold_out_total"))
    held = _num(stats.get("vault_gold_total"))
    if gold_in is None or gold_out is None or held is None:
        return None
    return round(gold_in - gold_out - held, 3)


def _probe_completed(guild_stats, probe):
    """The probe finished and its peak snapshot shows the charter it drove.

    A completed probe over an empty snapshot is a contradiction, not a pass:
    the six charter readings stay non-blocking evidence, so this boolean
    carries their minimum.
    """
    raw = probe.get("completed")
    if raw is None:
        return None
    if not raw:
        return False
    count = _num(guild_stats.get("count")) or 0.0
    gold_in = _num(guild_stats.get("vault_gold_in_total")) or 0.0
    return count >= 1 and gold_in >= 1


def _guild_skip_reason(probe):
    if probe.get("skipped"):
        return f"{GUILD_SURFACE_ISSUE} {probe['skipped']}"
    if probe.get("error"):
        return f"guild probe failed: {probe['error']}"
    return ""


def _arena_skip_reason(probe):
    if probe.get("skipped"):
        return f"#656 {probe.get('skip_reason') or 'arena probe skipped'}"
    if probe.get("error"):
        return f"arena probe failed: {probe['error']}"
    return ""


def _death_attribution(samples):
    """Summarize process-respawn deaths; arena match deaths are not in DEATH_LOG."""
    events, seen = [], set()
    for sample in samples:
        state = sample.get("state") or {}
        for event in state.get("death_log") or []:
            if not isinstance(event, dict):
                continue
            key = event.get("id") or json.dumps(
                event, sort_keys=True, separators=(",", ":")
            )
            if key in seen:
                continue
            seen.add(key)
            events.append(event)

    def counts(field):
        result = {}
        for event in events:
            value = event.get(field) or "unknown"
            result[value] = result.get(value, 0) + 1
        return dict(sorted(result.items(), key=lambda item: (-item[1], str(item[0]))))

    return {
        "count": len(events),
        "by_room": counts("room"),
        "by_killer": counts("killer"),
    }


def _telemetry(samples):
    """Combine sampled counters with deduplicated process-respawn death evidence.

    Companion and other lifetime counters come from the last sample. Death-log
    events are accumulated across samples because the server exposes a rolling
    window; arena match deaths bypass respawn_player and are not included.
    """
    if not samples:
        return {}
    sample = samples[-1]
    state = sample.get("state") or {}
    tables = sample.get("tables") or {}
    acquisition = state.get("acquisition")
    if not isinstance(acquisition, dict):
        acquisition = tables.get("acquisition")
    if not isinstance(acquisition, dict):
        acquisition = {}
    npc_ai = state.get("npc_ai")
    if not isinstance(npc_ai, dict):
        npc_ai = tables.get("npc_ai")
    if not isinstance(npc_ai, dict):
        npc_ai = {}
    sources = acquisition.get("sources") or {}
    boss = sources.get("boss") or {}
    attempts = _num(boss.get("attempts"))
    earned = _num(boss.get("earned"))
    drop_rate = None
    if attempts and earned is not None:
        drop_rate = round(earned / attempts, 4)
    shop = sources.get("shop") or {}
    guilds = _guild_telemetry(samples)
    arena = _arena_telemetry(samples)
    return {
        "drop_rate": drop_rate,
        "death_attribution": _death_attribution(samples),
        "craft_cost_ratio": _num(acquisition.get("craft_cost_ratio")),
        "shop_time_to_earn_s": _num(shop.get("first_earn_s")),
        "acquisition": acquisition,
        "guilds": guilds["guilds"],
        "probe_guilds": guilds["probe_guilds"],
        "guild_probe": guilds["guild_probe"],
        "arena": arena["arena"],
        "arena_probe": arena["arena_probe"],
        "npc_ai": npc_ai,
    }


def _ledger_window(rows, kind):
    """Conservation drift of one kind over the sampled window.

    Each row is a gm_tables ledger block: created, consumed and destroyed are
    process-lifetime counters, held is a gauge read from the live stores. A
    counter drop means a restart or rebase, so only the segment after the
    last one is scored. None when fewer than two usable samples exist.
    """
    series = []
    for row in rows:
        block = row.get(kind)
        if not isinstance(block, dict):
            continue
        values = {}
        for key in ("created", "consumed", "destroyed", "held"):
            value = _num(block.get(key))
            if value is None:
                break
            values[key] = value
        if len(values) == 4:
            values["rebases"] = int(_num(row.get("rebases")) or 0)
            series.append(values)
    if len(series) < 2:
        return None
    base = series[0]
    for previous, current in pairwise(series):
        # A rebase (restart or reload) resets the counters, so only the
        # segment after it is scored. The counter drop is the fallback for a
        # server that predates the rebase count.
        if current["rebases"] > previous["rebases"] or any(
            current[key] < previous[key] for key in ("created", "consumed", "destroyed")
        ):
            base = current
    end = series[-1]
    return round(
        (end["created"] - base["created"])
        - (end["consumed"] - base["consumed"])
        - (end["destroyed"] - base["destroyed"])
        - (end["held"] - base["held"]),
        6,
    )


def _ledger(samples):
    """Ledger deltas from the gm_tables blocks.

    The craft block feeds the craft identity; the item/gold block feeds the
    two conservation bands. Counters are process-lifetime and reset on
    restart, so each measurement segments at the last reset, the way the bank
    measurement does. Returns {} when no pair of samples carries the block:
    an absent ledger stays a skip, never a pass.
    """
    rows = []
    full_rows = []
    for sample in samples:
        tables = sample.get("tables") or {}
        block = tables.get("craft")
        if isinstance(block, dict) and block:
            rows.append(block)
        ledger = tables.get("ledger")
        if isinstance(ledger, dict) and ledger:
            full_rows.append(ledger)
    result = {}
    for kind in ("items", "gold"):
        drift = _ledger_window(full_rows, kind)
        if drift is not None:
            result[f"{kind}_drift"] = drift
    if len(rows) < 2:
        return result
    counters = ("taken", "completed", "burned", "refunded", "negative_inventory")
    base = rows[0]
    for previous, current in pairwise(rows):
        if any(
            previous.get(key) is not None
            and current.get(key) is not None
            and current[key] < previous[key]
            for key in counters
        ):
            base = current
    end = rows[-1]

    def delta(key):
        start, finish = base.get(key), end.get(key)
        if start is None or finish is None:
            return None
        return finish - start

    taken = delta("taken")
    completed = delta("completed")
    burned = delta("burned")
    refunded = delta("refunded")
    overdraw = delta("negative_inventory")
    if None in (taken, completed, burned, refunded, overdraw):
        return result
    if base.get("in_flight") is None or end.get("in_flight") is None:
        return result
    in_flight_start = int(base["in_flight"])
    in_flight = int(end["in_flight"]) - in_flight_start
    result.update(
        {
            "craft_input_loss": taken - completed - burned - refunded - in_flight,
            # Escrow carried into the window may legitimately come back, so the
            # excess is measured against what this window could refund. That can
            # mask an over-refund of the same size while carried escrow is in
            # flight; the input-loss term still catches the mismatch.
            "craft_refund_excess": max(0, refunded - taken - in_flight_start),
            "negative_inventory": overdraw,
            "craft_refunded_total": refunded,
            "craft_escrowed_total": taken,
        }
    )
    return result


def _bank_measurement(rows):
    """Interest paid and its conservation identity from the bank samples.

    ``paid`` is the lifetime counter delta, not a bank-balance delta: a
    deposit, a bid refund or a market payout also raises a bank balance, so
    only the tick's own counter proves what interest credited. The counters
    reset on a server restart, so a drop starts a new segment and the run
    records the restart instead of reporting a negative payment.
    """
    block = {
        "funding": None,
        "mint_run": False,
        "ticks": None,
        "paid": None,
        "paid_treasury": None,
        "paid_mint": None,
        "source_drift": None,
        "mint_on_treasury": None,
        "cap_max": None,
        "accounts_max": None,
        "cap_excess": None,
        "total_end": None,
        "total_max": None,
        "treasury_min": None,
        "treasury_banked": None,
        "treasury_delta": None,
        "treasury_gap": None,
        "restarts": 0,
        "segment_s": None,
    }
    if not rows:
        return block
    # Every one of these resets on a server restart. The reserve counters are
    # included so a restart before the first interest tick is still seen: the
    # reloaded treasury must not read as income against a stale base.
    resettable = ("ticks", "paid", "paid_treasury", "paid_mint", "collected", "sunk")
    base = rows[0]
    restarts = 0
    for previous, current in pairwise(rows):
        if any(
            previous[key] is not None
            and current[key] is not None
            and current[key] < previous[key]
            for key in resettable
        ):
            restarts += 1
            base = current
    end = rows[-1]
    fundings = sorted({str(row["funding"]) for row in rows if row["funding"]})
    funding = fundings[0] if len(fundings) == 1 else ("mixed" if fundings else None)

    def delta(key):
        start, finish = base.get(key), end.get(key)
        if start is None or finish is None or finish < start:
            return None
        return round(finish - start, 3)

    ticks = delta("ticks")
    paid = delta("paid")
    paid_treasury = delta("paid_treasury")
    paid_mint = delta("paid_mint")
    caps = [row["cap"] for row in rows if row["cap"] is not None]
    cap = max(caps) if caps else None
    accounts_max = max(row["accounts"] for row in rows)
    source_drift = None
    if paid is not None and paid_treasury is not None and paid_mint is not None:
        source_drift = round(paid - paid_treasury - paid_mint, 3)
    cap_excess = None
    if paid is not None and ticks is not None and cap is not None and accounts_max:
        cap_excess = round(paid - cap * ticks * accounts_max, 3)
    totals = [row["total"] for row in rows if row["total"] is not None]
    treasuries = [row["treasury"] for row in rows if row["treasury"] is not None]

    def span(key):
        start, finish = base.get(key), end.get(key)
        if start is None or finish is None:
            return None
        return round(finish - start, 3)

    # Interest is a treasury debit and the only one the reserve counters can
    # account for: treasury = start + (collected - sunk) - interest - other
    # outflows. Taxes and the reserve sink cancel exactly, so the residual
    # below is interest plus any other outflow, and can never be smaller than
    # the interest paid.
    treasury_banked = None
    collected, sunk = span("collected"), span("sunk")
    if collected is not None and sunk is not None:
        treasury_banked = round(collected - sunk, 3)
    treasury_delta = span("treasury")
    treasury_gap = None
    if (
        paid_treasury is not None
        and treasury_banked is not None
        and treasury_delta is not None
    ):
        treasury_gap = round(paid_treasury - (treasury_banked - treasury_delta), 3)
    block.update(
        funding=funding,
        mint_run=funding == "mint",
        ticks=ticks,
        paid=paid,
        paid_treasury=paid_treasury,
        paid_mint=paid_mint,
        source_drift=source_drift,
        mint_on_treasury=paid_mint if funding == "treasury" else None,
        cap_max=cap,
        accounts_max=accounts_max,
        cap_excess=cap_excess,
        total_end=totals[-1] if totals else None,
        total_max=max(totals) if totals else None,
        treasury_min=min(treasuries) if treasuries else None,
        treasury_banked=treasury_banked,
        treasury_delta=treasury_delta,
        treasury_gap=treasury_gap,
        restarts=restarts,
        segment_s=round(end["t"] - base["t"], 1),
    )
    return block


def derive(samples, ledger=None, telemetry=None):
    """Fold raw samples into the metric contract the checks consume.

    ``samples`` are ``{"t", "state", "tables", "alive", "episodes"}`` rows
    produced by :func:`collect` (or a stored measurement file); a row sampled
    after the run was torn down may also carry ``"closing": True``.
    ``ledger`` and ``telemetry`` come from the server probe's gm_tables blocks;
    when absent, the checks that need them are skipped, never passed.
    """
    samples = sorted(
        (s for s in samples if _num(s.get("t")) is not None), key=lambda s: s["t"]
    )
    ledger = ledger or {}
    telemetry = telemetry or {}
    acquisition_stats = telemetry.get("acquisition") or {}
    guild_stats = telemetry.get("guilds") or {}
    probe_guild_stats = telemetry.get("probe_guilds") or {}
    guild_probe = telemetry.get("guild_probe") or {}
    arena_stats = telemetry.get("arena") or {}
    arena_probe = telemetry.get("arena_probe") or {}
    season_probe = arena_probe.get("season") or {}
    # The dashboard exposes cumulative player/companion damage in a
    # "combat" block. Prefer that to a separately probed telemetry file so
    # the share is measured even when the harness probes only snapshots.
    if telemetry.get("companion_damage_share_pct") is None and samples:
        combat_stats = (samples[-1].get("state") or {}).get("combat") or {}
        player_dmg = _num(combat_stats.get("player_damage")) or 0.0
        companion_dmg = _num(combat_stats.get("companion_damage")) or 0.0
        total_dmg = player_dmg + companion_dmg
        if total_dmg > 0:
            telemetry = dict(
                telemetry,
                companion_damage_share_pct=round(companion_dmg / total_dmg * 100.0, 3),
            )

    treasury_series = []
    reserve = None
    sunk = []
    tax_pct = None
    trade_counts = []
    bank_rows = []
    death_tracking = {}
    damage_prev = None
    damage_bins = []
    deaths = 0.0
    last_players = []
    wild_deaths = 0.0
    civ_deaths = 0.0
    kills = 0.0
    agent_seconds = 0.0
    alive_samples = []
    episode_samples = []
    final_tables = {}
    craft_max_seq = None
    craft_completions = 0
    craft_feed_present = False
    wash_deals = set()
    quest_totals = []
    solo_clears = []
    group_clears = []
    spreads = []
    stability_avg_levels = []
    stability_total_scores = []
    stability_economy = []
    stability_agents = []

    previous_t = None
    from economy_rules import HISTORY_PAYOUT, HISTORY_PRICE, HISTORY_TAX

    for sample in samples:
        t = _num(sample.get("t")) or 0.0
        state = _state(sample)
        tables = sample.get("tables") or {}
        market = _market(sample)
        combat_now = state.get("combat") or {}
        player_damage = _num(combat_now.get("player_damage"))
        companion_damage = _num(combat_now.get("companion_damage"))
        if player_damage is not None and companion_damage is not None:
            if damage_prev is None or (
                player_damage < damage_prev[1] or companion_damage < damage_prev[2]
            ):
                # A counter restart starts a new comparable segment.
                damage_prev = (t, player_damage, companion_damage)
            elif t - damage_prev[0] >= 3600.0:
                hour_player = player_damage - damage_prev[1]
                hour_companion = companion_damage - damage_prev[2]
                hour_total = hour_player + hour_companion
                damage_bins.append(
                    {
                        "hour": len(damage_bins) + 1,
                        "start_t": round(damage_prev[0], 1),
                        "t": round(t, 1),
                        "duration_s": round(t - damage_prev[0], 1),
                        "player": round(hour_player, 3),
                        "companion": round(hour_companion, 3),
                        "share_pct": (
                            round(hour_companion / hour_total * 100.0, 3)
                            if hour_total > 0
                            else None
                        ),
                    }
                )
                damage_prev = (t, player_damage, companion_damage)
        if tables and "error" not in tables:
            final_tables = tables

        treasury = _first_number((tables.get("treasury"), market.get("treasury")))
        if treasury is not None:
            treasury_series.append({"t": round(t, 1), "value": treasury})
        bank = state.get("bank")
        if isinstance(bank, dict) and bank:
            bank_rows.append(
                {
                    "t": round(t, 1),
                    "total": _num(bank.get("total")),
                    "accounts": len(state.get("scores") or []),
                    "cap": _num(bank.get("interest_cap")),
                    "funding": bank.get("funding"),
                    "ticks": _num(bank.get("interest_ticks")),
                    "paid": _num(bank.get("interest_paid")),
                    "paid_treasury": _num(bank.get("interest_paid_treasury")),
                    "paid_mint": _num(bank.get("interest_paid_mint")),
                    # Same payload as the bank counters: /api/state carries the
                    # treasury and both reserve counters, so the conservation
                    # identity never pairs a state read with an older GM read.
                    "treasury": _first_number(
                        (market.get("treasury"), tables.get("treasury"))
                    ),
                    "collected": _num(market.get("collected_lifetime")),
                    "sunk": _num(market.get("sunk_lifetime")),
                }
            )
        if reserve is None:
            reserve = _num(market.get("reserve"))
        value = _num(market.get("sunk_lifetime"))
        if value is not None:
            sunk.append(value)
        if tax_pct is None:
            tax_pct = _num(market.get("tax_effective_pct"))
        trade_count = _num(market.get("trade_count"))
        if trade_count is not None:
            trade_counts.append(trade_count)

        players = state.get("players") or []
        if players:
            last_players = players
        online = len(players)
        # Closing samples are taken after the conductor tears the agents
        # down; their zero online count is not a population collapse. The
        # registry can still report them alive, so only the marker tells.
        if not sample.get("closing"):
            stability_agents.append((t, online))
        alive = _num(sample.get("alive"))
        if alive is not None:
            alive_samples.append((t, alive))
        episodes = _num(sample.get("episodes"))
        if episodes is not None:
            episode_samples.append(episodes)

        if previous_t is not None:
            agent_seconds += max(0.0, t - previous_t) * online
        for player in players:
            name = player.get("name")
            current = _num(player.get("deaths"))
            if name is None or current is None:
                continue
            wild = _num(player.get("wild_deaths")) or 0.0
            civ = _num(player.get("civ_deaths")) or 0.0
            player_kills = _num(player.get("kills")) or 0.0
            previous = death_tracking.get(name)
            if previous is not None:
                deaths += max(0.0, current - previous["deaths"])
                wild_deaths += max(0.0, wild - previous["wild_deaths"])
                civ_deaths += max(0.0, civ - previous["civ_deaths"])
                kills += max(0.0, player_kills - previous["kills"])
            death_tracking[name] = {
                "deaths": current,
                "wild_deaths": wild,
                "civ_deaths": civ,
                "kills": player_kills,
            }
        previous_t = t

        online_players = [p for p in players if p.get("level") is not None]
        if online_players:
            avg_level = sum(_num(p.get("level")) or 0 for p in online_players) / len(
                online_players
            )
            stability_avg_levels.append((t, avg_level))

        total_score = _total_score(state)
        if total_score is not None:
            stability_total_scores.append((t, total_score))

        total_gold = sum(_num(p.get("gold")) or 0 for p in players)
        stability_economy.append((t, total_gold))

        history = state.get("craft_history")
        if history is not None:
            craft_feed_present = True
            seqs = [s for s in (_num(e.get("seq")) for e in history) if s is not None]
            sample_max = max(seqs) if seqs else 0
            if craft_max_seq is None:
                # The feed is process-global, so the first sample is the
                # baseline, not a run completion.
                craft_max_seq = sample_max
            elif sample_max < craft_max_seq:
                # The sequence restarted with the server process. It counts
                # from zero, so sample_max is exactly the completions already
                # made in the new process; count them and keep counting
                # growth (#2120).
                craft_completions += int(sample_max)
                craft_max_seq = sample_max
            elif sample_max > craft_max_seq:
                craft_completions += int(sample_max - craft_max_seq)
                craft_max_seq = sample_max
        quests = state.get("quests") or {}
        completions = quests.get("completions") or {}
        if isinstance(completions, dict):
            quest_totals.append(sum(_num(v) or 0 for v in completions.values()))
        clears = state.get("dungeon_clears") or {}
        solo = _num(clears.get("solo_clears"))
        group = _num(clears.get("group_clears"))
        if solo is not None:
            solo_clears.append(solo)
        if group is not None:
            group_clears.append(group)

        asks, bids = {}, {}
        for order in market.get("orders") or []:
            price, item = _num(order.get("price")), order.get("item")
            if price is not None and item:
                asks.setdefault(item, []).append(price)
        for bid in market.get("bids") or []:
            price, item = _num(bid.get("price")), bid.get("item")
            if price is not None and item:
                bids.setdefault(item, []).append(price)
        for item in set(asks) & set(bids):
            best_ask, best_bid = min(asks[item]), max(bids[item])
            mid = (best_ask + best_bid) / 2.0
            if mid > 0:
                spreads.append((best_ask - best_bid) / mid * 100.0)
        for trade in market.get("history") or []:
            buyer = trade.get("buyer")
            if not buyer or buyer != trade.get("seller"):
                continue
            # The history is a rolling window, so identify a trade by its
            # fields: a deal seen again in a later sample is the same deal.
            wash_deals.add(
                (
                    trade.get("ts"),
                    buyer,
                    trade.get("item"),
                    trade.get(HISTORY_PRICE),
                    trade.get(HISTORY_TAX),
                    trade.get(HISTORY_PAYOUT),
                )
            )

    def delta(series):
        return round(series[-1] - series[0], 3) if len(series) >= 2 else None

    trade_volume = delta(trade_counts)
    if trade_volume is None and len(samples) >= 2:
        histories = [
            len(_market(s).get("history") or []) for s in (samples[0], samples[-1])
        ]
        trade_volume = max(0, histories[-1] - histories[0]) if histories else None

    deaths_per_hour = None
    wild_deaths_per_hour = None
    civ_deaths_per_hour = None
    civ_death_share_pct = None
    deaths_per_kill = None
    if agent_seconds > 0:
        agent_hours = agent_seconds / 3600.0
        deaths_per_hour = round(deaths / agent_hours, 3)
        if wild_deaths + civ_deaths > 0:
            wild_deaths_per_hour = round(wild_deaths / agent_hours, 3)
            civ_deaths_per_hour = round(civ_deaths / agent_hours, 3)
            if deaths > 0:
                civ_death_share_pct = round(civ_deaths / deaths * 100.0, 3)
    if kills > 0:
        deaths_per_kill = round(deaths / kills, 3)

    if not craft_feed_present:
        # No feed in any sample: missing data, not a measured zero.
        craft_completions = None
    wash_trades = len(wash_deals)

    level_counts = {}
    for player in last_players:
        level = player.get("level")
        if level is not None:
            level_counts[str(level)] = level_counts.get(str(level), 0) + 1

    telemetry_deaths = _num(telemetry.get("deaths_per_hour"))
    if telemetry_deaths is not None:
        deaths_per_hour = telemetry_deaths

    population_ratio = 1.0
    if stability_agents:
        # /api/state lists only logged-in players, so zero online is a normal
        # sample. Keep zeros after the first populated one, or a run that loses
        # every player reports ratio 1.0 and passes the gate (#2118).
        agent_counts = [a for _, a in stability_agents]
        while agent_counts and agent_counts[0] == 0:
            agent_counts.pop(0)
        if agent_counts:
            population_ratio = min(agent_counts) / max(agent_counts)
        else:
            # Sampled, but no player ever showed up: not a pass.
            population_ratio = 0.0

    npc_ai_stats = telemetry.get("npc_ai") or {}
    npc_ai_since = _num(npc_ai_stats.get("since"))
    npc_ai_flee_started = _num(npc_ai_stats.get("flee_started"))
    npc_ai_flee_succeeded = _num(npc_ai_stats.get("flee_succeeded"))
    npc_ai_flee_delta = None
    if npc_ai_flee_started is not None and npc_ai_flee_succeeded is not None:
        npc_ai_flee_delta = round(npc_ai_flee_succeeded - npc_ai_flee_started, 3)

    bank = _bank_measurement(bank_rows)
    treasury_end = _num(treasury_series[-1]["value"]) if treasury_series else None
    reserve_num = _num(reserve)
    end_equals_reserve = None
    if treasury_end is not None and reserve_num is not None:
        end_equals_reserve = abs(treasury_end - reserve_num) < 1e-9

    return {
        "treasury": {
            "reserve": reserve,
            "series": treasury_series,
            "sunk_start": sunk[0] if sunk else None,
            "sunk_end": sunk[-1] if sunk else None,
            "tax_effective_pct": tax_pct,
            "end_value": treasury_end,
            "end_equals_reserve": end_equals_reserve,
        },
        "bank": bank,
        "economy": {
            "tax_effective_pct": tax_pct,
            "sunk_lifetime": sunk[-1] if sunk else None,
            "interest_paid": bank["paid"],
        },
        "combat": {
            "deaths": round(deaths, 3),
            "kills": round(kills, 3),
            "death_attribution": telemetry.get("death_attribution") or {},
            "agent_hours": round(agent_seconds / 3600.0, 3),
            "deaths_per_hour": deaths_per_hour,
            "deaths_per_kill": deaths_per_kill,
            "wild_deaths_per_hour": wild_deaths_per_hour,
            "civ_deaths_per_hour": civ_deaths_per_hour,
            "civ_death_share_pct": civ_death_share_pct,
            "companion_damage_share_pct": _num(
                telemetry.get("companion_damage_share_pct")
            ),
            "damage_hourly": damage_bins,
            "attacks_to_kill": _num(telemetry.get("attacks_to_kill")),
            "potions_per_hour": _num(telemetry.get("potions_per_hour")),
        },
        "craft": {
            "completions": craft_completions,
            "input_loss": _num(ledger.get("craft_input_loss")),
            "refund_excess": _refund_excess(ledger),
            "negative_inventory": _num(ledger.get("negative_inventory")),
            "refunded_total": _num(ledger.get("craft_refunded_total")),
            "escrowed_total": _num(ledger.get("craft_escrowed_total")),
        },
        "market": {
            "median_spread_pct": _median(spreads),
            "spread_samples": [round(s, 3) for s in spreads],
            "trade_volume": trade_volume,
            "wash_trades": wash_trades,
        },
        "conservation": {
            "items_drift": _ledger_drift(ledger, "items"),
            "gold_drift": _ledger_drift(ledger, "gold"),
        },
        "progression": {
            "quest_completions": delta(quest_totals),
            "level_counts": level_counts,
        },
        "party": {
            "solo_clears": delta(solo_clears),
            "group_clears": delta(group_clears),
            "revive_gold_per_hour": _num(telemetry.get("revive_gold_per_hour")),
        },
        "acquisition": {
            "drop_rate": _num(telemetry.get("drop_rate")),
            "craft_cost_ratio": _num(telemetry.get("craft_cost_ratio")),
            "shop_time_to_earn_s": _num(telemetry.get("shop_time_to_earn_s")),
            "sources": acquisition_stats.get("sources") or {},
            "adoptions": acquisition_stats.get("adoptions") or {},
            "not_in_build": acquisition_stats.get("not_in_build") or {},
        },
        "npc_ai_v2": {
            "telemetry_present": bool(npc_ai_since and npc_ai_since > 0),
            "since": npc_ai_since,
            "aggro_acquired": _num(npc_ai_stats.get("aggro_acquired")),
            "target_switched": _num(npc_ai_stats.get("target_switched")),
            "target_cleared": _num(npc_ai_stats.get("target_cleared")),
            "leash_broken": _num(npc_ai_stats.get("leash_broken")),
            "flee_started": npc_ai_flee_started,
            "flee_succeeded": npc_ai_flee_succeeded,
            "flee_delta": npc_ai_flee_delta,
            "time_in_combat_s": _num(npc_ai_stats.get("time_in_combat_s")),
        },
        "guilds": {
            "count": _num(guild_stats.get("count")),
            "members": _num(guild_stats.get("members_total")),
            "audit_entries": _num(guild_stats.get("audit_entries")),
            "audit_entries_written": _num(guild_stats.get("audit_entries_written")),
            "vault_gold_in": _num(guild_stats.get("vault_gold_in_total")),
            "vault_gold_out": _num(guild_stats.get("vault_gold_out_total")),
            "vault_gold_held": _num(guild_stats.get("vault_gold_total")),
            "vault_items": _num(guild_stats.get("vault_items_total")),
            "invites_pending": _num(guild_stats.get("invites_pending")),
            "conservation_drift": _vault_drift(guild_stats),
            "gold_conserved": guild_probe.get("gold_conserved"),
            "probe_completed": _probe_completed(probe_guild_stats, guild_probe),
            "steps": _num(guild_probe.get("steps")),
            "skip_reason": _guild_skip_reason(guild_probe),
        },
        "arena": {
            "pairs_matched": arena_probe.get("pairs_matched"),
            "matches_completed": _num(arena_probe.get("matches_completed")),
            "rating_delta_sum": _num(arena_probe.get("rating_delta_sum")),
            "rating_conserved": arena_probe.get("rating_conserved"),
            "gold_delta": _num(arena_probe.get("gold_delta")),
            "items_delta": _num(arena_probe.get("items_delta")),
            "deaths_delta": _num(arena_probe.get("deaths_delta")),
            "civ_deaths_delta": _num(arena_probe.get("civ_deaths_delta")),
            "wild_deaths_delta": _num(arena_probe.get("wild_deaths_delta")),
            "determinism": arena_probe.get("determinism"),
            "fingerprint": arena_probe.get("fingerprint") or "",
            "fingerprint_second": arena_probe.get("fingerprint_second") or "",
            "seasons_closed": _num(season_probe.get("seasons")),
            "season_played": _num(season_probe.get("season")),
            "season_bouts": _num(season_probe.get("bouts")),
            "season_recorded": season_probe.get("recorded"),
            "season_conserved": season_probe.get("conserved"),
            "season_rotated": season_probe.get("rotated"),
            "season_bracketed": season_probe.get("bracketed"),
            "season_immutable": season_probe.get("immutable"),
            "season_durable": season_probe.get("durable"),
            "ladder_size": _num(arena_stats.get("ladder_size")),
            "queues": arena_stats.get("queues") or {},
            "rating_clamps": _num(arena_stats.get("rating_clamps")),
            "steps": _num(arena_probe.get("steps")),
            "skip_reason": _arena_skip_reason(arena_probe),
        },
        "liveness": {
            "min_alive": _min_alive(alive_samples),
            "final_alive": int(alive_samples[-1][1]) if alive_samples else None,
            "episodes": int(episode_samples[-1]) if episode_samples else None,
        },
        "determinism": {
            "final_tables": final_tables,
            "episodes": int(episode_samples[-1]) if episode_samples else None,
            "fingerprint": fingerprint(final_tables, episode_samples[-1:]),
            "wall_clock": wall_clock_tables(final_tables),
        },
        "stability": {
            "economic_slope": _slope(stability_economy) if stability_economy else None,
            "level_slope": (
                _slope(stability_avg_levels) if stability_avg_levels else None
            ),
            "score_slope": (
                _slope(stability_total_scores) if stability_total_scores else None
            ),
            "population_ratio": population_ratio,
        },
    }


# The reproducibility fingerprint lives in ml.world_digest so the replay
# driver hashes the exact same simulation view as the gate (#1561).
from ml.world_digest import (  # noqa: E402
    ACQUISITION_WALL_CLOCK_KEYS as ACQUISITION_WALL_CLOCK_KEYS,
    WALL_CLOCK_TABLE_PATHS as WALL_CLOCK_TABLE_PATHS,
    _split_wall_clock as _split_wall_clock,
    fingerprint,
    simulation_tables as simulation_tables,
    wall_clock_tables,
)


# Evidence layer for the distributed scale gate. It records comparisons
# beside the release measurements; it adds no gate check and asserts no
# absolute timing.
SCALE_TOLERANCE_PCT = 5.0


def per_agent_steps(total, ranks):
    """Per-rank budget, matching distributed.step_budget without importing torch."""
    if isinstance(ranks, bool) or not isinstance(ranks, int) or ranks <= 0:
        raise ValueError(f"ranks must be a positive integer, got {ranks!r}")
    if total is None or total <= 0:
        return None
    return total if ranks <= 1 else total // ranks


def _elapsed_seconds(meta):
    """Wall-clock span of a recorded run from its UTC meta timestamps."""
    try:
        start = time.strptime(meta["started_at_utc"], "%Y-%m-%dT%H:%M:%SZ")
        finish = time.strptime(meta["finished_at_utc"], "%Y-%m-%dT%H:%M:%SZ")
    except (KeyError, TypeError, ValueError):
        return None
    seconds = calendar.timegm(finish) - calendar.timegm(start)
    return seconds if seconds > 0 else None


def _scale_score(measurements):
    for sample in reversed(measurements.get("samples") or []):
        value = _total_score(sample.get("state") or {})
        if value is not None:
            return value
    return None


def scale_run(measurements, ranks, total_steps=None, actual_steps=None):
    """Normalize one balance measurement into a scale-evidence run row."""
    meta = measurements.get("meta") or {}
    derived = measurements.get("derived") or {}
    determinism = derived.get("determinism") or {}
    liveness = derived.get("liveness") or {}
    requested = meta.get("max_steps") if total_steps is None else total_steps
    return {
        "seed": meta.get("seed"),
        "ranks": ranks,
        "budget_per_agent": per_agent_steps(requested, ranks),
        "steps_per_agent": _num(actual_steps),
        "fingerprint": determinism.get("fingerprint"),
        "episodes": _num(determinism.get("episodes")),
        "score": _scale_score(measurements),
        "survival": _num(liveness.get("final_alive")),
        "elapsed_s": _elapsed_seconds(meta),
    }


def _within_tolerance(single, multi, tolerance_pct):
    """Relative gap test for two observations, or None if either is missing."""
    if single is None or multi is None:
        return None
    base = max(abs(single), abs(multi))
    if base == 0:
        return single == multi
    return abs(single - multi) / base * 100.0 <= tolerance_pct


def distributed_scale_evidence(single, multi, tolerance_pct=SCALE_TOLERANCE_PCT):
    """Compare one-rank and multi-rank fixed-seed runs at equal step budget.

    Both inputs come from :func:`scale_run`. Determinism, step budget and
    throughput are recorded as evidence, never as gate checks. The throughput
    ratio is for human review; no absolute timing value is asserted.
    """
    if single["seed"] is not None and multi["seed"] is not None:
        if single["seed"] != multi["seed"]:
            raise ValueError("scale evidence needs both runs on the same seed")

    budget = single["budget_per_agent"]
    multi_budget = multi["budget_per_agent"]
    budget_match = budget is not None and budget == multi_budget
    observed_single = single["steps_per_agent"]
    observed_multi = multi["steps_per_agent"]
    missing = [
        name
        for name, value in (("single", observed_single), ("multi", observed_multi))
        if value is None
    ]
    steps_match = None
    if not missing:
        steps_match = observed_single == observed_multi == budget == multi_budget
    if steps_match is True:
        reason = None
    elif missing:
        reason = "missing actual per-agent steps: " + ", ".join(missing)
    elif budget is None or multi_budget is None:
        reason = "no requested per-agent budget to compare against"
    else:
        reason = "observed per-agent steps differ from the requested budget"

    fingerprints = {
        "single": single["fingerprint"],
        "multi": multi["fingerprint"],
    }
    fingerprint_match = None
    if fingerprints["single"] and fingerprints["multi"]:
        fingerprint_match = fingerprints["single"] == fingerprints["multi"]

    deltas = {}
    within = {}
    for field in ("episodes", "score", "survival"):
        left, right = single[field], multi[field]
        deltas[field] = None if left is None or right is None else right - left
        within[field] = _within_tolerance(left, right, tolerance_pct)

    def _rate(run):
        if run["elapsed_s"] is None or run["episodes"] is None:
            return None
        return round(run["episodes"] / run["elapsed_s"], 6)

    rates = {"single": _rate(single), "multi": _rate(multi)}
    ratio = None
    if rates["single"] and rates["multi"]:
        ratio = round(rates["multi"] / rates["single"], 4)

    return {
        "schema": SCALE_EVIDENCE_SCHEMA,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": single["seed"],
        "tolerance_pct": tolerance_pct,
        "runs": {"single": single, "multi": multi},
        "determinism": {
            "fingerprint_match": fingerprint_match,
            "fingerprints": fingerprints,
            "within_tolerance": within,
            "deltas": deltas,
        },
        "step_budget": {
            "match": budget_match,
            "observed_match": steps_match,
            "complete": steps_match is True,
            "reason": reason,
            "per_agent": {
                "single": budget,
                "multi": multi["budget_per_agent"],
            },
            "observed": {
                "single": single["steps_per_agent"],
                "multi": multi["steps_per_agent"],
            },
        },
        "throughput": {
            "single_episodes_per_s": rates["single"],
            "multi_episodes_per_s": rates["multi"],
            "multi_over_single": ratio,
            "informational": True,
        },
        "accepted_nondeterminism": [
            "Wall-clock gauges are excluded from the fingerprint and kept as evidence.",
            "Asynchronous environment scheduling can shift episode, score and "
            "survival counts; compare those within tolerance_pct.",
            "Throughput is a wall-clock comparison for review, not a gate check.",
        ],
    }


def _min_alive(samples):
    """Liveness floor after the spawn ramp; a run shorter than the ramp
    falls back to its lowest sample rather than reporting nothing."""
    if not samples:
        return None
    steady = [value for t, value in samples if t >= LIVENESS_WARMUP_S]
    return int(min(steady if steady else [value for _, value in samples]))


def _treasury_points(measurements, thresholds):
    derived = measurements.get("derived") or {}
    series = (derived.get("treasury") or {}).get("series") or []
    steady = _num(resolve_threshold(thresholds, ("treasury", "steady_after_s"))) or 0.0
    return [p for p in series if (_num(p.get("t")) or 0.0) >= steady], steady


def _companion_share_expected(measurements, thresholds):
    """Expected companion damage share for this run's horizon.

    A saturating curve anchored on the 4h and 12h gate means. It reproduces
    the old 4h band inside the residual tolerance and caps at the observed
    late-hour plateau instead of extrapolating a linear climb.
    """
    duration = _num((measurements.get("meta") or {}).get("duration_s"))
    saturation = _num(
        resolve_threshold(
            thresholds, ("combat", "companion_damage_share_expected_saturation_pct")
        )
    )
    half = _num(
        resolve_threshold(
            thresholds, ("combat", "companion_damage_share_expected_half_hours")
        )
    )
    if duration is None or saturation is None or half is None:
        return None
    hours = duration / 3600.0
    if hours <= 0 or hours + half <= 0:
        return None
    return round(saturation * hours / (hours + half), 3)


def _treasury_band_reading(measurements, thresholds):
    """t10 and the post-convergence spread of the treasury around the reserve.

    ``floor_pct`` and ``ceiling_pct`` are the largest deviations below and
    above the reserve after the first sample inside the band, in percent of the
    reserve. ``last_t`` is the final sample time, so a run that never enters
    the band can report that it did not converge by its own end.
    """
    treasury = (measurements.get("derived") or {}).get("treasury") or {}
    reserve = _num(treasury.get("reserve"))
    band = _num(resolve_threshold(thresholds, ("treasury", "band_pct_of_reserve")))
    points = [
        (t, value)
        for t, value in (
            (_num(point.get("t")), _num(point.get("value")))
            for point in treasury.get("series") or []
        )
        if t is not None and value is not None
    ]
    if not points or not reserve or reserve <= 0 or band is None:
        return None
    steady = _num(resolve_threshold(thresholds, ("treasury", "steady_after_s"))) or 0.0
    t10 = next(
        (t for t, value in points if abs(value - reserve) / reserve * 100.0 <= band),
        None,
    )
    if t10 is None:
        return {
            "t10": None,
            "last_t": points[-1][0],
            "floor_pct": None,
            "ceiling_pct": None,
        }
    # The warm-up window is excluded even when the treasury starts inside the
    # band, so a spawn transient cannot tighten or excuse the reading.
    after = [value for t, value in points if t >= max(t10, steady)]
    if not after:
        after = [value for t, value in points if t >= t10]
    floor = max(0.0, max((reserve - value) / reserve * 100.0 for value in after))
    ceiling = max(0.0, max((value - reserve) / reserve * 100.0 for value in after))
    return {
        "t10": round(t10, 1),
        "last_t": points[-1][0],
        "floor_pct": round(floor, 3),
        "ceiling_pct": round(ceiling, 3),
    }


def _metric(measurements, thresholds, name):
    derived = measurements.get("derived") or {}
    treasury = derived.get("treasury") or {}
    bank = derived.get("bank") or {}
    economy = derived.get("economy") or {}
    combat = derived.get("combat") or {}
    craft = derived.get("craft") or {}
    market = derived.get("market") or {}
    conservation = derived.get("conservation") or {}
    liveness = derived.get("liveness") or {}
    progression = derived.get("progression") or {}
    party = derived.get("party") or {}
    acquisition = derived.get("acquisition") or {}
    guilds = derived.get("guilds") or {}
    npc_ai_v2 = derived.get("npc_ai_v2") or {}
    determinism = derived.get("determinism") or {}
    stability = derived.get("stability") or {}

    if name == "conservation.items_drift":
        value = conservation.get("items_drift")
        return abs(value) if value is not None else None
    if name == "conservation.gold_drift":
        value = conservation.get("gold_drift")
        return abs(value) if value is not None else None
    if name == "treasury.band_pct":
        if bank.get("mint_run"):
            # A mint-funded run inflates the bank instead of draining the
            # treasury, so its treasury distance is not evidence about the
            # interest sink (#1489).
            return None
        points, _ = _treasury_points(measurements, thresholds)
        reserve = _num(treasury.get("reserve"))
        if not points or not reserve:
            return None
        return round(abs(points[-1]["value"] - reserve) / reserve * 100.0, 3)
    if name in (
        "treasury.t10_s",
        "treasury.converged_floor_excess_pct",
        "treasury.converged_ceiling_pct",
    ):
        if bank.get("mint_run"):
            return None
        reading = _treasury_band_reading(measurements, thresholds)
        if reading is None:
            return None
        if name == "treasury.t10_s":
            if reading["t10"] is not None:
                return reading["t10"]
            # Never inside the band. Past the time limit that is a failure;
            # a shorter run is inconclusive, so it skips instead. The horizon
            # counts even when the series was truncated before it.
            limit = _num(resolve_threshold(thresholds, ("treasury", "max_t10_s")))
            horizon = _num((measurements.get("meta") or {}).get("duration_s"))
            seen = max(reading["last_t"], horizon or 0.0)
            if limit is None or seen < limit:
                return None
            # At exactly the limit, returning the limit would still satisfy
            # "<=", so report one second past it.
            return round(max(seen, limit + 1.0), 1)
        if reading["t10"] is None:
            return None
        if name == "treasury.converged_ceiling_pct":
            return reading["ceiling_pct"]
        reserve = _num(treasury.get("reserve"))
        paid = _num(bank.get("paid_treasury"))
        if paid is None:
            paid = _num(bank.get("paid")) or 0.0
        # Interest is the one treasury debit the reserve cannot absorb, so it
        # widens the floor by exactly what was paid.
        return round(reading["floor_pct"] - paid / reserve * 100.0, 3)
    if name == "treasury.end_band_pct":
        end = _num(treasury.get("end_value"))
        reserve = _num(treasury.get("reserve"))
        if end is None or not reserve:
            return None
        return round(abs(end - reserve) / reserve * 100.0, 3)
    if name == "treasury.sink_grew":
        start, end = _num(treasury.get("sunk_start")), _num(treasury.get("sunk_end"))
        if start is None or end is None:
            return None
        reserve = _num(treasury.get("reserve"))
        values = [p["value"] for p in treasury.get("series") or []]
        if reserve and values and max(values) < reserve:
            # The reserve cap was never reached, so no inflow could sink:
            # skipping says "untested", which is not the same as "grew".
            return None
        return bool(end > start)
    if name == "treasury.monotonic_climb":
        points, _ = _treasury_points(measurements, thresholds)
        values = [p["value"] for p in points]
        if len(values) < 2:
            return None
        return all(later > earlier for earlier, later in pairwise(values))
    if name == "combat.deaths_per_hour":
        return combat.get("deaths_per_hour")
    if name == "combat.deaths_per_kill":
        return combat.get("deaths_per_kill")
    if name == "combat.wild_deaths_per_hour":
        return combat.get("wild_deaths_per_hour")
    if name == "combat.civ_deaths_per_hour":
        return combat.get("civ_deaths_per_hour")
    if name == "combat.civ_death_share_pct":
        return combat.get("civ_death_share_pct")
    if name == "combat.companion_damage_share_pct":
        return combat.get("companion_damage_share_pct")
    if name == "combat.companion_damage_share_residual_pct":
        share = _num(combat.get("companion_damage_share_pct"))
        expected = _companion_share_expected(measurements, thresholds)
        if share is None or expected is None:
            return None
        return round(share - expected, 3)
    if name == "combat.deaths":
        return combat.get("deaths")
    if name == "combat.attacks_to_kill":
        return combat.get("attacks_to_kill")
    if name == "combat.potions_per_hour":
        return combat.get("potions_per_hour")
    if name == "craft.completions":
        return craft.get("completions")
    if name == "craft.input_loss":
        return craft.get("input_loss")
    if name == "craft.refund_excess":
        return craft.get("refund_excess")
    if name == "craft.negative_inventory":
        return craft.get("negative_inventory")
    if name == "market.median_spread_pct":
        return market.get("median_spread_pct")
    if name == "market.trade_volume":
        return market.get("trade_volume")
    if name == "market.wash_trades":
        return market.get("wash_trades")
    if name == "liveness.min_alive":
        return liveness.get("min_alive")
    if name == "liveness.final_alive":
        return liveness.get("final_alive")
    if name == "determinism.same_seed_match":
        return determinism.get("same_seed_match")
    if name == "determinism.fingerprint":
        return determinism.get("fingerprint")
    if name == "progression.quest_completions":
        return progression.get("quest_completions")
    if name == "progression.level_counts":
        return progression.get("level_counts") or None
    if name == "party.solo_clears":
        return party.get("solo_clears")
    if name == "party.group_clears":
        return party.get("group_clears")
    if name == "party.revive_gold_per_hour":
        return party.get("revive_gold_per_hour")
    if name == "acquisition.drop_rate":
        return acquisition.get("drop_rate")
    if name == "acquisition.craft_cost_ratio":
        return acquisition.get("craft_cost_ratio")
    if name == "acquisition.shop_time_to_earn_s":
        return acquisition.get("shop_time_to_earn_s")
    if name == "guilds.count":
        return guilds.get("count")
    if name == "guilds.members":
        return guilds.get("members")
    if name == "guilds.vault_gold_in":
        return guilds.get("vault_gold_in")
    if name == "guilds.vault_gold_out":
        return guilds.get("vault_gold_out")
    if name == "guilds.vault_items":
        return guilds.get("vault_items")
    if name == "guilds.audit_entries":
        return guilds.get("audit_entries")
    if name == "guilds.conservation_drift":
        value = guilds.get("conservation_drift")
        return abs(value) if value is not None else None
    if name == "guilds.gold_conserved":
        return guilds.get("gold_conserved")
    if name == "guilds.probe_completed":
        return guilds.get("probe_completed")
    if name.startswith("arena."):
        arena = derived.get("arena") or {}
        field = name.split(".", 1)[1]
        value = arena.get(field)
        # Drift is a magnitude: gold leaving the fighters' purses is as much
        # a broken promise as gold appearing in them.
        if field in ("gold_delta", "items_delta"):
            return abs(value) if value is not None else None
        return value
    if name == "economy.interest_paid":
        return bank.get("paid")
    if name == "bank.source_drift":
        value = bank.get("source_drift")
        return abs(value) if value is not None else None
    if name == "bank.mint_on_treasury":
        return bank.get("mint_on_treasury")
    if name == "bank.cap_excess":
        return bank.get("cap_excess")
    if name == "bank.treasury_negative":
        minimum = bank.get("treasury_min")
        return None if minimum is None else minimum < 0
    if name == "bank.treasury_gap":
        return bank.get("treasury_gap")
    if name == "bank.treasury_delta_excess":
        delta = _num(bank.get("treasury_delta"))
        banked = _num(bank.get("treasury_banked"))
        if delta is None or banked is None:
            return None
        return round(delta - banked, 3)
    if name == "npc_ai_v2.telemetry_present":
        # Absent block is None (so the scenario is a skipped coverage gap),
        # not False: an empty run must fail coverage.npc_ai_v2, not a
        # telemetry check with no data behind it.
        if not npc_ai_v2:
            return None
        return bool(npc_ai_v2.get("telemetry_present"))
    if name == "npc_ai_v2.aggro_acquired":
        return npc_ai_v2.get("aggro_acquired")
    if name == "npc_ai_v2.flee_delta":
        return npc_ai_v2.get("flee_delta")
    if name == "stability.economic_slope":
        return stability.get("economic_slope")
    if name == "stability.level_slope":
        return stability.get("level_slope")
    if name == "stability.score_slope":
        return stability.get("score_slope")
    if name == "stability.population_ratio":
        return stability.get("population_ratio")
    if name == "economy.tax_effective_pct":
        return economy.get("tax_effective_pct")
    if name == "economy.sunk_lifetime":
        return economy.get("sunk_lifetime")
    return None


def _in_band(value, limits):
    low, high = limits
    return low <= value <= high


def _comparable_float(value):
    """Float for comparisons, saturated when a large integer cannot convert."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _passes(value, op, limit):
    if op == "is":
        return bool(value) is bool(limit)
    if op == "in":
        return _in_band(_comparable_float(value), limit)
    if op == "==":
        return math.isclose(
            _comparable_float(value), _comparable_float(limit), abs_tol=1e-9
        )
    if op == "<=":
        return _comparable_float(value) <= _comparable_float(limit)
    if op == ">=":
        return _comparable_float(value) >= _comparable_float(limit)
    raise ValueError(f"unknown check op: {op}")


def _limit_for(check, thresholds):
    _, _, _, op, limit_spec, _ = check
    if op == "is":
        return limit_spec
    if op == "in":
        return [
            resolve_threshold(thresholds, limit_spec[:2]),
            resolve_threshold(thresholds, limit_spec[2:]),
        ]
    return resolve_threshold(thresholds, limit_spec)


def _check_row(check, measurements, thresholds, horizon_s=None):
    check_id, scenario, metric_name, op, _, blocking = check
    if horizon_s is not None and _min_elapsed_s(check) > horizon_s:
        return _out_of_horizon_row(check, thresholds, horizon_s)
    value = _metric(measurements, thresholds, metric_name)
    row = {
        "id": check_id,
        "scenario": scenario,
        "metric": metric_name,
        "op": op,
        "value": value,
        "blocking": blocking,
        "provisional": True,
    }
    row["limit"] = _limit_for(check, thresholds)

    if value is None:
        row["status"] = "skip"
        bank_block = (measurements.get("derived") or {}).get("bank") or {}
        if metric_name.startswith("treasury.") and bank_block.get("mint_run"):
            row["mint_run"] = True
            row["detail"] = (
                "mint funding: interest inflates the bank instead of draining "
                "the treasury, so this band is not evidence for the run (#1489)"
            )
        else:
            row["detail"] = (
                f"no measurement for {metric_name} in this run; "
                "see the scenario reason"
            )
        return row
    try:
        ok = _passes(value, op, row["limit"])
    except (TypeError, ValueError) as exc:
        row["status"] = "fail"
        row["detail"] = f"cannot evaluate: {exc}"
        return row
    row["status"] = "pass" if ok else "fail"
    if not ok:
        row["detail"] = f"{metric_name}={value!r} violates {op} {row['limit']!r}"
        if metric_name == "economy.interest_paid":
            bank_block = (measurements.get("derived") or {}).get("bank") or {}
            row["detail"] += (
                f" (ticks={bank_block.get('ticks')!r}, "
                f"paid_treasury={bank_block.get('paid_treasury')!r}, "
                f"paid_mint={bank_block.get('paid_mint')!r})"
            )
        if metric_name == "combat.companion_damage_share_residual_pct":
            share = ((measurements.get("derived") or {}).get("combat") or {}).get(
                "companion_damage_share_pct"
            )
            row["detail"] += (
                f" (share={share!r}, "
                f"expected={_companion_share_expected(measurements, thresholds)!r})"
            )
    return row


def _out_of_profile_row(check, profile, thresholds, suffix=""):
    check_id, scenario, metric_name, op, _, _ = check
    return {
        "id": f"{check_id}{suffix}",
        "scenario": scenario,
        "metric": metric_name,
        "op": op,
        "value": None,
        "limit": _limit_for(check, thresholds),
        "blocking": False,
        "provisional": False,
        "status": "skip",
        "detail": f"scenario {scenario} is not in profile {profile} scenarios",
        "out_of_profile": True,
    }


def _min_elapsed_s(check):
    """Minimum run duration a band needs; 0 when it needs none."""
    return CHECK_MIN_ELAPSED_S.get(check[0], 0.0)


def _horizon_out(check_id, horizon_s):
    """True when a band's minimum duration is beyond this horizon."""
    return CHECK_MIN_ELAPSED_S.get(check_id, 0.0) > horizon_s


def _run_horizon_s(measurements, profile):
    """Declared horizon of one run: its own duration, else the profile's."""
    meta = measurements.get("meta") or {}
    duration = _num(meta.get("duration_s"))
    if duration is None:
        duration = PROFILES[profile]["duration_s"]
    return duration


def _out_of_horizon_row(check, thresholds, horizon_s, suffix=""):
    check_id, scenario, metric_name, op, _, _ = check
    need = _min_elapsed_s(check)
    return {
        "id": f"{check_id}{suffix}",
        "scenario": scenario,
        "metric": metric_name,
        "op": op,
        "value": None,
        "limit": _limit_for(check, thresholds),
        "blocking": False,
        "provisional": False,
        "status": "skip",
        "out_of_horizon": True,
        "min_elapsed_s": need,
        "horizon_s": horizon_s,
        "detail": (
            f"band needs {need:.0f}s of run time; this horizon is {horizon_s:.0f}s"
        ),
    }


def _coverage_rows(profile, checks, horizon_s):
    """Per declared coverage scenario: scored, out of horizon, or still skipped."""
    rows = []
    for name in PROFILES[profile].get("coverage", ()):
        own = [
            check
            for check in checks
            if check["scenario"] == name and not check["id"].startswith("coverage.")
        ]
        evaluated = [check for check in own if check["status"] in ("pass", "fail")]
        out = [check for check in own if check.get("out_of_horizon")]
        needed = [check.get("min_elapsed_s", 0.0) for check in own]
        if evaluated:
            status = "scored"
            reason = ""
        elif own and len(out) == len(own):
            status = "out_of_horizon"
            reason = out[0].get("detail", "")
        elif not own and SCENARIOS.get(name, {}).get("cross_run"):
            status = "out_of_horizon"
            reason = SCENARIOS[name]["cross_run"]
        else:
            status = "skipped"
            reason = (
                own[0].get("detail", "no evaluable measurement")
                if own
                else "no measurable data in this run"
            )
        rows.append(
            {
                "name": name,
                "horizon_s": horizon_s,
                "min_elapsed_s": max(needed) if needed else 0.0,
                "status": status,
                "checks": len(own),
                "evaluated": len(evaluated),
                "failing": [
                    check["id"] for check in evaluated if check["status"] == "fail"
                ],
                "out_of_horizon": [check["id"] for check in out],
                "reason": reason,
            }
        )
    return rows


def _median_across(values, op):
    if op == "is":
        # Identity checks are boolean, so the median seed rule is a strict
        # majority: an even split between a healthy and an unhealthy seed
        # must not pass.
        return 2 * sum(1 for value in values if value) > len(values)
    return statistics.median(values)


def _guard_seed_rows(check, seed_rows):
    """A seed with no deaths has no rate; count it as zero for the guards (#928)."""
    for row in seed_rows:
        if check[0] in WORST_SEED_GUARD_IDS and (
            row["value"] is None or row["status"] == "skip"
        ):
            yield {**row, "value": 0.0}
        elif row["status"] != "skip" and row["value"] is not None:
            yield row


def _median_row(check, seed_rows, thresholds, seeds):
    check_id, scenario, metric_name, op, _, blocking = check
    values = [row["value"] for row in _guard_seed_rows(check, seed_rows)]
    row = {
        "id": f"{check_id}.median",
        "scenario": scenario,
        "metric": metric_name,
        "op": op,
        "value": None,
        "limit": _limit_for(check, thresholds),
        "blocking": blocking,
        "provisional": True,
        "seed": None,
    }
    if not values:
        row["status"] = "skip"
        row["detail"] = f"no seed of {seeds} produced a measurement for {metric_name}"
        return row
    value = _median_across(values, op)
    ok = _passes(value, op, row["limit"])
    row["value"] = value
    row["status"] = "pass" if ok else "fail"
    row["detail"] = (
        f"median across seeds {seeds}: {metric_name}={value!r} "
        f"{'satisfies' if ok else 'violates'} {op} {row['limit']!r}"
    )
    return row


def _worst_seed_row(check, seed_rows, seeds):
    check_id, scenario, metric_name, _, _, _ = check
    observed = list(_guard_seed_rows(check, seed_rows))
    row = {
        "id": f"{check_id}.worst_seed",
        "scenario": scenario,
        "metric": metric_name,
        "op": ">=",
        "value": None,
        "limit": WORST_SEED_DEATHS_PER_HOUR_MIN,
        "blocking": True,
        "provisional": True,
        "seed": None,
    }
    if not observed:
        row["status"] = "skip"
        row["detail"] = (
            f"no seed of {seeds} produced {metric_name}; " "worst-seed guard cannot run"
        )
        return row
    worst = min(observed, key=lambda item: item["value"])
    ok = worst["value"] >= WORST_SEED_DEATHS_PER_HOUR_MIN
    row["value"] = worst["value"]
    row["seed"] = worst.get("seed")
    row["status"] = "pass" if ok else "fail"
    row["detail"] = (
        f"worst seed {worst.get('seed')}: {metric_name}={worst['value']!r} "
        f"{'meets' if ok else 'violates'} floor "
        f">= {WORST_SEED_DEATHS_PER_HOUR_MIN}"
    )
    return row


def _aggregate_rows(runs, thresholds, profile, horizon_s):
    """One median-of-seeds row per thresholded metric, plus the guard rows."""
    all_seeds = ", ".join(dict.fromkeys(str(run["seed"]) for run in runs))
    scenarios = PROFILES[profile]["scenarios"]
    rows = []
    for check in _checks_for(profile):
        # Aggregate a band only over the runs whose horizon reaches it: a
        # short seed must not veto a long one, and a long seed's failure must
        # not hide behind a short seed's out-of-horizon skip.
        own = [
            {**row, "seed": run["seed"]}
            for run in runs
            for row in run["checks"]
            if row["id"] == check[0] and _min_elapsed_s(check) <= run["horizon_s"]
        ]
        seeds = ", ".join(dict.fromkeys(str(row["seed"]) for row in own))
        # A median of unscoped checks would still block the profile verdict.
        if check[1] not in scenarios:
            rows.append(
                {
                    **_out_of_profile_row(check, profile, thresholds, ".median"),
                    "seed": None,
                }
            )
            continue
        if (
            runs
            and not own
            and all(_min_elapsed_s(check) > run["horizon_s"] for run in runs)
        ):
            rows.append(
                {
                    **_out_of_horizon_row(check, thresholds, horizon_s, ".median"),
                    "seed": None,
                }
            )
            continue
        rows.append(_median_row(check, own, thresholds, seeds or all_seeds))
        if check[0] in WORST_SEED_GUARD_IDS:
            rows.append(_worst_seed_row(check, own, seeds or all_seeds))
    return rows


def _scenario_rows(profile, checks, derived):
    rows = []
    for name in PROFILES[profile]["scenarios"]:
        spec = SCENARIOS.get(name, {})
        own = [c for c in checks if c["scenario"] == name]
        row = {"name": name, "title": spec.get("title", ""), "issue": spec.get("issue")}
        if spec.get("unlanded"):
            row.update(
                status="skipped", reason=spec["unlanded"], evaluated=0, checks=len(own)
            )
            rows.append(row)
            continue
        evaluated = [c for c in own if c["status"] in ("pass", "fail")]
        observed = [metric for scenario, metric in OBSERVATIONS if scenario == name]
        has_data = any(
            _metric({"derived": derived}, DEFAULT_THRESHOLDS, m) is not None
            for m in observed
        )
        out = [c for c in own if c.get("out_of_horizon")]
        if own and len(out) == len(own):
            row.update(
                status="out_of_horizon",
                reason=out[0].get("detail", ""),
                evaluated=0,
                checks=len(own),
            )
        elif not own and spec.get("cross_run"):
            row.update(
                status="out_of_horizon",
                reason=spec["cross_run"],
                evaluated=0,
                checks=0,
            )
        elif evaluated:
            row.update(
                status="ran", reason="", evaluated=len(evaluated), checks=len(own)
            )
        elif has_data:
            row.update(
                status="observed",
                reason="thresholds not evaluable in this run; observations recorded",
                evaluated=0,
                checks=len(own),
            )
        elif own:
            # A probe records why it produced nothing (absent verb, crash);
            # that reason is the useful one, not the generic check detail.
            block = derived.get(name)
            hint = block.get("skip_reason") if isinstance(block, dict) else None
            row.update(
                status="skipped",
                reason=hint or own[0].get("detail", "no evaluable measurement"),
                evaluated=0,
                checks=len(own),
            )
        else:
            row.update(
                status="skipped",
                reason="no measurable data in this run",
                evaluated=0,
                checks=0,
            )
        rows.append(row)
    return rows


def _checks_for(profile):
    """The bands a profile declares: the shared table plus stability slopes."""
    if PROFILES[profile].get("stability_bands"):
        return CHECKS + STABILITY_CHECKS
    return CHECKS


def evaluate_run(measurements, thresholds, profile="smoke", seed=None):
    """Score one run. Pure: no server, no clock beyond the report stamp."""
    scenarios_for_profile = PROFILES[profile]["scenarios"]
    horizon_s = _run_horizon_s(measurements, profile)
    checks = []
    for check in _checks_for(profile):
        if check[1] in scenarios_for_profile:
            checks.append(_check_row(check, measurements, thresholds, horizon_s))
        else:
            checks.append(_out_of_profile_row(check, profile, thresholds))
    derived = measurements.get("derived") or {}
    coverage = PROFILES[profile].get("coverage", ())

    # A counter restart starts a new bank measurement segment, so a band that
    # needs 12h of continuous run time cannot be scored on a shorter tail: it
    # becomes an out-of-horizon skip instead of a false zero-payment failure.
    bank = derived.get("bank") or {}
    segment_s = _num(bank.get("segment_s"))
    if bank.get("restarts") and segment_s is not None:
        for row in checks:
            if row["id"].startswith("bank.") and _horizon_out(row["id"], segment_s):
                need = CHECK_MIN_ELAPSED_S[row["id"]]
                row.update(
                    status="skip",
                    blocking=False,
                    provisional=False,
                    out_of_horizon=True,
                    min_elapsed_s=need,
                    horizon_s=segment_s,
                    detail=f"band needs {need:.0f}s of continuous run time; "
                    f"the last counter restart leaves {segment_s:.0f}s",
                )

    # Scenario rows are built after the stability bands exist: a slope that
    # was just excused as out of horizon must not leave its scenario looking
    # unevaluated and fail coverage (#1492).
    scenarios = _scenario_rows(profile, checks, derived)

    # A coverage scenario with no evaluable check is a failed gate:
    # otherwise an empty run would pass with every check skipped. Scenarios
    # whose thresholds need a longer window (or telemetry this build does
    # not expose) record observations instead and are listed as skipped.
    for row in scenarios:
        if row["name"] not in coverage:
            continue
        if row["status"] == "out_of_horizon":
            checks.append(
                {
                    "id": f"coverage.{row['name']}",
                    "scenario": row["name"],
                    "metric": row["name"],
                    "op": "coverage",
                    "value": None,
                    "limit": "evaluable measurement",
                    "blocking": False,
                    "provisional": False,
                    "status": "skip",
                    "out_of_horizon": True,
                    "horizon_s": horizon_s,
                    "detail": f"scenario {row['name']} is out of horizon: "
                    f"{row['reason']}",
                }
            )
            continue
        if row["status"] != "skipped" or row.get("evaluated"):
            continue
        checks.append(
            {
                "id": f"coverage.{row['name']}",
                "scenario": row["name"],
                "metric": row["name"],
                "op": "coverage",
                "value": None,
                "limit": "evaluable measurement",
                "blocking": True,
                "provisional": False,
                "status": "fail",
                "detail": f"scenario {row['name']} produced no evaluable "
                "measurement; the gate cannot pass on absence of evidence",
            }
        )

    summary = _summarize(checks)
    return {
        "seed": seed,
        "horizon_s": horizon_s,
        "verdict": "FAIL" if summary["blocking_fail"] else "PASS",
        "checks": checks,
        "scenarios": scenarios,
        "coverage": {
            "horizon_s": horizon_s,
            "scenarios": _coverage_rows(profile, checks, horizon_s),
        },
        "summary": summary,
    }


def _summarize(checks):
    failures = [c for c in checks if c["status"] == "fail"]
    skipped = [c for c in checks if c["status"] == "skip"]
    passed = [c for c in checks if c["status"] == "pass"]
    blocking = [c for c in failures if c.get("blocking", True)]
    return {
        "pass": len(passed),
        "fail": len(failures),
        "skip": len(skipped),
        "blocking_fail": len(blocking),
        "failing": [c["id"] for c in failures],
        "skipped": [c["id"] for c in skipped],
    }


def _determinism_checks(measurements_by_run, runs, out_of_scope=None):
    """One same-seed fingerprint check per seed (skipped without repeats).

    ``out_of_scope`` records why a profile keeps the result as a non-blocking
    observation instead of a gate (#1561).
    """
    by_seed = {}
    for entry, run in zip(measurements_by_run, runs, strict=False):
        measurements = entry.get("measurements", entry)
        seed = run["seed"]
        by_seed.setdefault(seed, []).append(
            (measurements.get("derived") or {}).get("determinism") or {}
        )
    checks = []
    for seed, fingerprints in by_seed.items():
        real = [fp.get("fingerprint") for fp in fingerprints if fp.get("fingerprint")]
        unique = set(real)
        missing = len(fingerprints) - len(real)
        # A replay controls the command/tick interleaving, so equality there
        # is promised even when the profile keeps live equality as an
        # observation (#1561).
        replay = any(fp.get("replay_mode") for fp in fingerprints)
        if len(fingerprints) < 2:
            status = "skip"
            detail = (
                "single run for this seed; rerun with --repeats 2 to "
                "compare fingerprints"
            )
        elif not unique:
            status = "fail"
            detail = f"no fingerprint recorded across {len(fingerprints)} runs"
        elif missing:
            status = "fail"
            detail = (
                f"{missing} of {len(fingerprints)} runs recorded no "
                f"fingerprint ({len(unique)} distinct)"
            )
        else:
            status = "pass" if len(unique) == 1 else "fail"
            detail = (
                f"{len(unique)} distinct fingerprint(s) across "
                f"{len(fingerprints)} runs"
            )
        row = {
            "id": f"determinism.same_seed.{seed}",
            "scenario": "determinism",
            "metric": "determinism.same_seed_match",
            "op": "is",
            "value": status == "pass",
            "limit": True,
            # A single run cannot prove determinism: without a repeat the
            # check is an explicit skip, not a blocking verdict (#1492).
            "blocking": len(fingerprints) >= 2 and (replay or not out_of_scope),
            "provisional": True,
            "status": status,
            "detail": detail,
        }
        if replay:
            row["replay"] = True
            row["detail"] = detail + " in replay mode"
        if out_of_scope and not replay:
            row["out_of_scope"] = out_of_scope
        if len(fingerprints) < 2:
            row.update(
                out_of_horizon=True,
                min_repeats=2,
                repeats=len(fingerprints),
            )
        checks.append(row)
    return checks


# --- replay determinism (#1561) ------------------------------------------
# A replay drives a fresh server from a recorded command/tick trace one tick
# at a time, so the comparison is exact: same trace in, same fingerprint out.


def replay_runs(trace_path, repeats=2, timeout=300.0, verbose=False):
    """Run one trace in fresh server processes; return (trace, results).

    Each repeat gets its own data directory, so no saved state can leak
    between them, and the server's replay driver feeds the recorded
    commands at their recorded ticks under a logical clock. Each result is
    the replay driver's JSON: final fingerprint, per-tick digests and tables.
    """
    from ml.tick_trace import TraceError, load_trace

    trace = load_trace(trace_path)
    try:
        seed = int(float(trace.get("seed") or 0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise TraceError(f"trace has a bad seed: {trace.get('seed')!r}") from exc
    results = []
    for index in range(max(1, repeats)):
        with tempfile.TemporaryDirectory(prefix="replay-") as tmp:
            out = os.path.join(tmp, "replay.json")
            data_dir = os.path.join(tmp, "data")
            os.makedirs(data_dir, exist_ok=True)
            child_env = dict(os.environ)
            # A record path inherited from the parent would make the child
            # play and record at once, truncating the trace it is reading.
            child_env.pop("TEXTMMO_REPLAY_RECORD", None)
            child_env.update(
                TEXTMMO_DATA_DIR=data_dir,
                TEXTMMO_GM_SEED=str(seed),
                TEXTMMO_REPLAY_PLAY=os.path.abspath(trace_path),
                TEXTMMO_REPLAY_OUT=out,
                TEXTMMO_LOG_FILE=os.path.join(tmp, "server.log"),
            )
            cmd = [
                sys.executable,
                os.path.join(_ROOT, "server.py"),
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--http-host",
                "127.0.0.1",
                "--http-port",
                "0",
                "--gm-port",
                "0",
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=_ROOT,
                env=child_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + timeout
                result = None
                while time.monotonic() < deadline:
                    if os.path.exists(out):
                        try:
                            with open(out, encoding="utf-8") as handle:
                                result = json.load(handle)
                            break
                        except ValueError:
                            pass  # still being written
                    if proc.poll() is not None:
                        break
                    time.sleep(0.05)
                if result is None:
                    log = os.path.join(tmp, "server.log")
                    tail = ""
                    if os.path.exists(log):
                        with open(log, encoding="utf-8", errors="replace") as handle:
                            tail = handle.read()[-2000:]
                    raise HarnessError(
                        f"replay {index} produced no result (exit {proc.poll()}): "
                        f"{tail}"
                    )
                results.append(result)
                if verbose:
                    print(
                        f"[balance] replay {index} fingerprint="
                        f"{result.get('fingerprint')} ticks={result.get('ticks')}",
                        flush=True,
                    )
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
    return trace, results


def _replay_value(result):
    """Compared value: the whole per-tick digest list, not just the last one.

    A mid-run divergence that reconverges would leave the final digest equal,
    so the check has to cover every tick. None when the replay produced no
    ticks, so the check reports a missing fingerprint instead of a pass.
    """
    if not result.get("digests"):
        return None
    payload = json.dumps(
        {
            "digests": result.get("digests"),
            "fingerprint": result.get("fingerprint"),
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def replay_check(trace_path, repeats=2, timeout=300.0, profile="determinism-1h"):
    """Score a trace with the same determinism check the balance gate uses."""
    trace, results = replay_runs(trace_path, repeats, timeout)
    fingerprints = [result.get("fingerprint") for result in results]
    values = [_replay_value(result) for result in results]
    seed = trace.get("seed", 0)
    entries = [
        {
            "seed": seed,
            "measurements": {
                "derived": {
                    "determinism": {
                        "fingerprint": value,
                        "replay_mode": True,
                    }
                }
            },
        }
        for value in values
    ]
    runs = [{"seed": seed} for _ in fingerprints]
    out_of_scope = (PROFILES.get(profile, {}).get("out_of_scope") or {}).get(
        "determinism"
    )
    checks = _determinism_checks(entries, runs, out_of_scope)
    return trace, fingerprints, checks[0] if checks else None


def cmd_replay(args):
    """CLI: replay one trace and print the determinism check row."""
    from ml.tick_trace import TraceError

    try:
        trace, fingerprints, check = replay_check(
            args.trace, args.repeats, args.timeout, args.profile
        )
    except (HarnessError, TraceError, ValueError, OverflowError) as exc:
        print(f"[balance] replay failed: {exc}", file=sys.stderr)
        return 2
    print(
        f"[balance] replay seed={trace.get('seed')} repeats={len(fingerprints)} "
        f"fingerprints={','.join(str(v) for v in fingerprints)}",
        flush=True,
    )
    if check is None:
        print("[balance] replay recorded no fingerprint", file=sys.stderr)
        return 1
    print(
        f"[balance] {check['id']}: {check['status'].upper()} "
        f"blocking={check['blocking']} {check['detail']}",
        flush=True,
    )
    return 0 if check["status"] == "pass" else 1


def evaluate_profile(measurements_by_run, thresholds, profile, baseline=None):
    """Score every run and add the cross-run determinism check."""
    runs = []
    for entry in measurements_by_run:
        measurements = entry.get("measurements", entry)
        seed = entry.get("seed", (measurements.get("meta") or {}).get("seed"))
        runs.append(evaluate_run(measurements, thresholds, profile, seed))

    determinism_on = bool((thresholds.get("determinism") or {}).get("enabled", True))
    if runs and determinism_on and "determinism" in PROFILES[profile]["scenarios"]:
        repeat_checks = _determinism_checks(
            measurements_by_run,
            runs,
            (PROFILES[profile].get("out_of_scope") or {}).get("determinism"),
        )
        for index, run in enumerate(runs):
            seed = run["seed"]
            own = [
                check
                for check in repeat_checks
                if check["id"] == f"determinism.same_seed.{seed}"
            ]
            # One repeat check per seed, on the first run that seed appears
            # in; duplicating it per repeat would double-count the verdict.
            if own and not any(
                check["id"] == own[0]["id"]
                for earlier in runs[:index]
                for check in earlier["checks"]
            ):
                run["checks"].extend(own)
                run["summary"] = _summarize(run["checks"])
                run["verdict"] = "FAIL" if run["summary"]["blocking_fail"] else "PASS"

    all_checks = []
    # The profile verdict is decided on the medians and the worst-seed guard;
    # a single quiet seed no longer vetoes the gate, so its threshold rows stay
    # in the report as non-blocking evidence.
    per_seed_ids = {check[0] for check in _checks_for(profile)}
    for run in runs:
        for check in run["checks"]:
            if check["id"] in per_seed_ids:
                check["blocking"] = False
        run["summary"] = _summarize(run["checks"])
        run["verdict"] = "FAIL" if run["summary"]["blocking_fail"] else "PASS"
        for check in run["checks"]:
            all_checks.append({**check, "seed": run["seed"]})
    horizons = [run["horizon_s"] for run in runs if run.get("horizon_s") is not None]
    horizon_s = min(horizons) if horizons else PROFILES[profile]["duration_s"]
    all_checks.extend(_aggregate_rows(runs, thresholds, profile, horizon_s))
    summary = _summarize(all_checks)
    summary["verdict"] = "FAIL" if summary["blocking_fail"] else "PASS"
    first_derived = (
        (measurements_by_run[0].get("measurements", measurements_by_run[0])).get(
            "derived", {}
        )
        if measurements_by_run
        else {}
    )
    report = {
        "schema": REPORT_SCHEMA,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile": profile,
        "provisional_thresholds": True,
        "horizon_s": horizon_s,
        "thresholds": thresholds,
        "seeds": [run["seed"] for run in runs],
        "runs": runs,
        "checks": all_checks,
        "scenarios": _scenario_rows(profile, all_checks, first_derived),
        "coverage": {
            "horizon_s": horizon_s,
            "scenarios": _coverage_rows(profile, all_checks, horizon_s),
        },
        "summary": summary,
    }
    if baseline and measurements_by_run:
        report["baseline"] = compare_baseline(measurements_by_run[0], baseline)
    return report


def _get_path(node, path):
    current = node
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


BASELINE_METRICS = (
    ("treasury.end", ("treasury", "series"), ("market", "treasury")),
    ("market.sunk_lifetime", ("economy", "sunk_lifetime"), ("market", "sunk_lifetime")),
    ("market.trade_count", ("market", "trade_volume"), ("market", "trade_count")),
    (
        "economy.tax_effective_pct",
        ("economy", "tax_effective_pct"),
        ("market", "tax_effective_pct"),
    ),
    ("combat.deaths", ("combat", "deaths"), ("players", "deaths")),
    ("liveness.final_alive", ("liveness", "final_alive"), ("soak", "alive")),
)


def _metric_value(derived, path):
    """Headline metric at path; the treasury series resolves to its last point."""
    if path == ("treasury", "series"):
        points = _get_path(derived, path) or []
        return points[-1]["value"] if points else None
    return _get_path(derived, path)


def compare_baseline(measurement_entry, baseline):
    """Delta of the headline metrics against a stored baseline file.

    The baseline file may be a native capture (:data:`BASELINE_SCHEMA`) or
    the hand-distilled v0.10.0 file already in ``balance/``; both paths are
    tried. Deltas are informational -- the thresholds decide PASS/FAIL.
    """
    measurements = measurement_entry.get("measurements", measurement_entry)
    derived = measurements.get("derived") or {}
    base_derived = baseline.get("derived") or {}
    rows = []
    for label, current_path, baseline_path in BASELINE_METRICS:
        current = _metric_value(derived, current_path)
        # A native baseline stores this build's derived block, so the
        # distilled path is absent and the current path is the one it has.
        base = _metric_value(base_derived, baseline_path)
        if base is None:
            base = _metric_value(base_derived, current_path)
        delta_pct = None
        if (
            isinstance(current, (int, float))
            and isinstance(base, (int, float))
            and base
        ):
            delta_pct = round((current - base) / base * 100.0, 2)
        rows.append(
            {
                "metric": label,
                "current": current,
                "baseline": base,
                "delta_pct": delta_pct,
            }
        )
    return {
        "path": baseline.get("_path", ""),
        "schema": baseline.get("schema", "distilled/v0"),
        "meta": {
            key: (baseline.get("meta") or {}).get(key)
            for key in ("name", "master_sha", "seed", "duration_s", "agents")
        },
        "deltas": rows,
    }


class HarnessError(RuntimeError):
    """Preflight/collection failure: not a balance verdict, a broken harness."""


def fetch_state(http_url, timeout=10.0):
    url = http_url.rstrip("/") + "/api/state"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _trim_state(state, seen_death_ids=None):
    """Keep only derivation inputs and newly observed death-log rows."""
    market = state.get("market") or {}
    bank = state.get("bank") or {}
    quests = state.get("quests") or {}
    death_log = []
    for entry in (state.get("death_log") or [])[-400:]:
        if not isinstance(entry, dict):
            continue
        event = {
            key: entry.get(key)
            for key in (
                "t",
                "player",
                "level",
                "room",
                "killer",
                "killer_room",
                "dmg",
                "hp_before",
            )
        }
        if "id" in entry:
            event["id"] = entry["id"]
        if seen_death_ids is not None:
            key = event.get("id") or json.dumps(
                event, sort_keys=True, separators=(",", ":")
            )
            if key in seen_death_ids:
                continue
            seen_death_ids.add(key)
        death_log.append(event)
    return {
        "server": {"players_online": (state.get("server") or {}).get("players_online")},
        "combat": {
            "player_damage": (state.get("combat") or {}).get("player_damage"),
            "companion_damage": (state.get("combat") or {}).get("companion_damage"),
        },
        "acquisition": state.get("acquisition") or {},
        "npc_ai": state.get("npc_ai") or {},
        "death_log": death_log,
        # Client-side evidence from the guild probe: the server publishes vault
        # totals, never the per-op purse deltas the conservation identity needs.
        "guilds": state.get("guilds") or {},
        "guild_probe": state.get("guild_probe") or {},
        # Arena rows the gate reads: the server slice for the ladder and
        # queues, and the probe's ledger for what its own match did.
        "arena": state.get("arena") or {},
        "arena_probe": state.get("arena_probe") or {},
        "market": {
            "treasury": market.get("treasury"),
            "collected_lifetime": market.get("collected_lifetime"),
            "reserve": market.get("reserve"),
            "sunk_lifetime": market.get("sunk_lifetime"),
            "tax_effective_pct": market.get("tax_effective_pct"),
            "trade_count": market.get("trade_count"),
            "orders": [
                {"item": o.get("item"), "price": o.get("price")}
                for o in (market.get("orders") or [])[:200]
            ],
            "bids": [
                {"item": b.get("item"), "price": b.get("price")}
                for b in (market.get("bids") or [])[:200]
            ],
            "history": [
                {
                    "ts": h.get("ts"),
                    "buyer": h.get("buyer"),
                    "seller": h.get("seller"),
                    "item": h.get("item"),
                    "price": h.get("price"),
                    # derive() keys wash trades on these too; without them
                    # distinct self-trades collapse into one (#2112).
                    "tax": h.get("tax"),
                    "payout": h.get("payout"),
                }
                for h in (market.get("history") or [])[-50:]
            ],
        },
        # The bank counters are what tells interest apart from a deposit or a
        # refund; the balances alone cannot.
        "bank": {
            "total": bank.get("total"),
            "players": [
                {"name": p.get("name"), "bank": p.get("bank")}
                for p in (bank.get("players") or [])
            ],
            "interest_seconds": bank.get("interest_seconds"),
            "interest_cap": bank.get("interest_cap"),
            "funding": bank.get("funding"),
            "interest_ticks": bank.get("interest_ticks"),
            "interest_paid": bank.get("interest_paid"),
            "interest_paid_treasury": bank.get("interest_paid_treasury"),
            "interest_paid_mint": bank.get("interest_paid_mint"),
        },
        "players": [
            {
                "name": p.get("name"),
                "level": p.get("level"),
                "deaths": p.get("deaths"),
                "kills": p.get("kills"),
                "wild_deaths": p.get("wild_deaths"),
                "civ_deaths": p.get("civ_deaths"),
                "gold": p.get("gold"),
                "companion": (
                    {
                        "species": (p.get("companion") or {}).get("species"),
                        "level": (p.get("companion") or {}).get("level"),
                    }
                    if p.get("companion")
                    else None
                ),
            }
            for p in (state.get("players") or [])
        ],
        "quests": {"completions": quests.get("completions") or {}},
        "craft_history": [
            {"seq": c.get("seq")} for c in (state.get("craft_history") or [])[-20:]
        ],
        "dungeon_clears": {
            "solo_clears": (state.get("dungeon_clears") or {}).get("solo_clears"),
            "group_clears": (state.get("dungeon_clears") or {}).get("group_clears"),
        },
        "scores": [
            {"name": s.get("name"), "level": s.get("level"), "score": s.get("score")}
            for s in (state.get("scores") or [])
        ],
        "total_score": state.get("total_score"),
    }


def _gm_snapshot(gm_url):
    from ml.conductor.soak import gm_tables_snapshot

    return gm_tables_snapshot(gm_url)


async def _sample(cond, http_url, gm_url, started, state=None, seen_death_ids=None):
    if state is None:
        state = await asyncio.to_thread(fetch_state, http_url)
    tables = await _gm_snapshot(gm_url)
    status = cond.status()
    by_type = status.get("by_type") or {}
    episodes = sum(int(cell.get("episodes", 0)) for cell in by_type.values())
    return {
        "t": round(time.time() - started, 1),
        "alive": int(status["registry"]["alive"]),
        "episodes": episodes,
        "state": _trim_state(state, seen_death_ids),
        "tables": tables,
    }


def _minimal_sample(cond, state, started, seen_death_ids):
    """Last-resort sample: conductor counters plus the state already in hand.

    Used when both the probe snapshot and the GM stream are down, so a
    multi-hour run keeps its gathered samples instead of raising them away.
    """
    status = cond.status()
    by_type = status.get("by_type") or {}
    return {
        "t": round(time.time() - started, 1),
        "alive": int(status["registry"]["alive"]),
        "episodes": sum(int(cell.get("episodes", 0)) for cell in by_type.values()),
        "state": _trim_state(state, seen_death_ids),
        "tables": {},
    }


async def _sample_with_recovery(
    cond, http_url, gm_url, started, state, seen_death_ids=None
):
    """Retry a sample without the probe snapshot, then degrade to minimal.

    The retry can hit the same failing GM stream; losing it must not lose
    the whole measurement.
    """
    try:
        return await _sample(
            cond, http_url, gm_url, started, seen_death_ids=seen_death_ids
        )
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"[balance] fallback sample failed: {exc}", flush=True)
        return _minimal_sample(cond, state, started, seen_death_ids)


async def _sample_loop(
    cond, http_url, gm_url, interval, stop, started, seen_death_ids=None
):
    samples = []
    while not stop.is_set():
        try:
            sample = await _sample(
                cond, http_url, gm_url, started, seen_death_ids=seen_death_ids
            )
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"[balance] sample failed: {type(exc).__name__}: {exc}", flush=True)
        else:
            if stop.is_set():
                # Teardown started while this sample was in flight, so its
                # empty player list is not a collapse.
                sample["closing"] = True
            samples.append(sample)
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except TimeoutError:
            pass
    return samples


async def _guild_sample(args, cond, seed, started, seen_death_ids=None):
    """Run the guild probe and turn it into one sample of the run.

    The probe's peak /api/state read lands here, so the guild rows travel the
    same trim -> telemetry -> derive path as every other counter. A probe that
    raises leaves no snapshot behind: the scenario then has no measurement and
    the gate fails it instead of scoring an empty world.
    """
    from ml.guild_probe import run_guild_probe

    try:
        probe = await run_guild_probe(args.url, args.http_url, seed, fetch_state)
    except Exception as exc:  # noqa: BLE001 - a probe crash must fail the gate
        probe = {"error": f"{type(exc).__name__}: {exc}", "completed": False}
    for problem in probe.get("problems") or []:
        print(f"[balance] guild probe problem: {problem}", flush=True)
    print(
        f"[balance] guild probe: guild={probe.get('guild')} steps={probe.get('steps')} "
        f"gold_conserved={probe.get('gold_conserved')} "
        f"skipped={probe.get('skipped') or '-'} error={probe.get('error') or '-'}",
        flush=True,
    )
    snapshot = probe.pop("state", None)
    if not isinstance(snapshot, dict) or not snapshot:
        snapshot = await asyncio.to_thread(fetch_state, args.http_url)
    snapshot = dict(snapshot)
    snapshot["guild_probe"] = probe
    try:
        return await _sample(
            cond,
            args.http_url,
            args.gm_url,
            started,
            state=snapshot,
            seen_death_ids=seen_death_ids,
        )
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"[balance] guild sample failed: {exc}", flush=True)
        return await _sample_with_recovery(
            cond, args.http_url, args.gm_url, started, snapshot, seen_death_ids
        )


async def _arena_sample(args, cond, seed, started, seen_death_ids=None):
    """Run the arena probe and turn it into one sample of the run.

    Same route as the guild sample: the probe's last /api/state read is the
    snapshot, and its ledger rides along as ``arena_probe`` so the arena
    rows travel trim -> telemetry -> derive like every other counter. A
    probe that raises leaves no ledger behind, and the arena checks fail
    with that reason instead of scoring an empty arena as a pass.
    """
    from ml.arena_probe import run_arena_probe

    try:
        probe = await run_arena_probe(args.url, args.http_url, seed, fetch_state)
    except Exception as exc:  # noqa: BLE001 - a probe crash must fail the gate
        probe = {"error": f"{type(exc).__name__}: {exc}"}
    for problem in probe.get("problems") or []:
        print(f"[balance] arena probe problem: {problem}", flush=True)
    print(
        f"[balance] arena probe: pairs={probe.get('pairs_matched')} "
        f"matches={probe.get('matches_completed')} "
        f"rating_conserved={probe.get('rating_conserved')} "
        f"determinism={probe.get('determinism')} "
        f"skipped={probe.get('skipped') or '-'} error={probe.get('error') or '-'}",
        flush=True,
    )
    snapshot = probe.pop("state", None)
    if not isinstance(snapshot, dict) or not snapshot:
        snapshot = await asyncio.to_thread(fetch_state, args.http_url)
    snapshot = dict(snapshot)
    snapshot["arena_probe"] = probe
    try:
        return await _sample(
            cond,
            args.http_url,
            args.gm_url,
            started,
            state=snapshot,
            seen_death_ids=seen_death_ids,
        )
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"[balance] arena sample failed: {exc}", flush=True)
        return await _sample_with_recovery(
            cond, args.http_url, args.gm_url, started, snapshot, seen_death_ids
        )


def _slots(profile, args):
    from ml.plugins import parse_slot

    slots = []
    for spec in PROFILES[profile]["slots"]:
        slot = parse_slot(spec)
        slot["env"].setdefault("reward_mode", args.reward_mode)
        slot["env"].setdefault("max_steps", args.max_steps)
        slot.setdefault("step_timeout", args.step_timeout)
        slots.append(slot)
    return slots


def _run_provenance(commit=None):
    """Commit and config hash for a run or campaign index, best effort.

    A campaign without provenance is not evidence, so the index records both
    fields even when they come back empty; the caller's commit wins over git.
    """
    try:
        from ml.versioning import checkpoint_version

        version = checkpoint_version(0, 0)
    except Exception:  # noqa: BLE001 - provenance must never break a run
        version = {}
    return {
        "commit": commit or version.get("git_sha") or "",
        "config_hash": version.get("config_hash") or "",
    }


async def collect(args, profile, seed):
    """Run one profile/seed against a live server and return measurements."""
    from ml.conductor import Conductor
    from ml.runlog import seed_everything

    spec = PROFILES[profile]
    if args.sample_every <= 0:
        raise HarnessError("--sample-every must be greater than zero")
    try:
        await asyncio.to_thread(fetch_state, args.http_url)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise HarnessError(
            f"dashboard {args.http_url}/api/state unreachable ({exc}); "
            "start the server first (see README, Balance gate)"
        ) from exc

    seed_everything(seed)
    base_dir = os.path.join(args.run_dir, f"{profile}-{seed}-{int(time.time())}")
    cond = Conductor(
        base_dir,
        max_agents=args.agents or spec["agents"],
        arrivals_per_minute=args.arrivals,
        mean_lifetime_episodes=args.lifetime,
        runners=_slots(profile, args),
        url=args.url,
        resume=False,
        reset="all",
    )
    duration = args.duration or spec["duration_s"]
    stop = asyncio.Event()
    started = time.time()
    seen_death_ids = set()
    print(
        f"[balance] {profile} seed={seed} {args.agents or spec['agents']} agents "
        f"for {duration:.0f}s",
        flush=True,
    )
    sampler = asyncio.create_task(
        _sample_loop(
            cond,
            args.http_url,
            args.gm_url,
            args.sample_every,
            stop,
            started,
            seen_death_ids,
        )
    )
    try:
        await cond.run(duration_seconds=duration, wave_size=10, wave_delay=1.0)
    finally:
        stop.set()
    samples = await sampler
    # Everything below is sampled after cond.run() tore the agents down. The
    # rows still carry the final counters, but their empty player list must
    # not read as a population collapse (#2118).
    if "guilds" in spec["scenarios"]:
        sample = await _guild_sample(args, cond, seed, started, seen_death_ids)
        sample["closing"] = True
        samples.append(sample)
    if "arena" in spec["scenarios"]:
        sample = await _arena_sample(args, cond, seed, started, seen_death_ids)
        sample["closing"] = True
        samples.append(sample)
    try:
        sample = await _sample(
            cond, args.http_url, args.gm_url, started, seen_death_ids=seen_death_ids
        )
        sample["closing"] = True
        samples.append(sample)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"[balance] final sample failed: {exc}", flush=True)

    status = cond.status()
    provenance = _run_provenance(args.commit)
    measurements = {
        "meta": {
            "profile": profile,
            "seed": seed,
            "agents": args.agents or spec["agents"],
            "duration_s": duration,
            "max_steps": args.max_steps,
            "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "finished_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "slots": list(spec["slots"]),
            "url": args.url,
            "dashboard": args.http_url,
            "gm_url": args.gm_url,
            "seed_money_env": os.environ.get("TEXTMMO_GM_SEED"),
            "commit": provenance["commit"],
            "config_hash": provenance["config_hash"],
            "python": sys.version.split()[0],
        },
        "samples": samples,
        "derived": derive(samples, _ledger(samples), _telemetry(samples)),
        "conductor": {
            "alive": status["registry"]["alive"],
            "by_type": status.get("by_type") or {},
        },
    }
    return measurements


def _write_json(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False, default=str)
        fh.write("\n")


def _print_verdict(report):
    summary = report["summary"]
    print(
        f"[balance] {report['profile']} seeds={report['seeds']}: "
        f"{summary['verdict']} "
        f"(pass={summary['pass']} fail={summary['fail']} skip={summary['skip']})",
        flush=True,
    )
    for check in report["checks"]:
        if check["status"] == "fail":
            print(f"[balance]   FAIL {check['id']}: {check.get('detail', '')}")
    for scenario in report["scenarios"]:
        if scenario["status"] == "out_of_horizon":
            print(
                f"[balance]   OUT_OF_HORIZON {scenario['name']}: "
                f"{scenario['reason']}"
            )
        elif scenario["status"] == "skipped":
            print(f"[balance]   SKIP {scenario['name']}: {scenario['reason']}")


def _load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _load_baseline(path):
    baseline = _load_json(path)
    baseline["_path"] = path
    return baseline


def cmd_matrix(args):
    print(f"{'scenario':<14} {'status':<9} detail")
    for name, spec in SCENARIOS.items():
        status = (
            "unlanded"
            if spec.get("unlanded")
            else ("observed" if spec.get("observed_only") else "gate")
        )
        detail = spec.get("unlanded") or spec.get("observed_only") or spec["title"]
        print(f"{name:<14} {status:<9} {detail}")
    for name, spec in PROFILES.items():
        print(
            f"\nprofile {name}: {spec['description']}\n"
            f"  duration={spec['duration_s']:.0f}s agents={spec['agents']} "
            f"min_agents={spec['min_agents']} seeds={spec['seeds']}\n"
            f"  scenarios={', '.join(spec['scenarios'])}"
        )
    print("\nbands (minimum run duration before a band is scored):")
    listed = set()
    for check in CHECKS:
        listed.add(check[0])
        print(f"  {check[0]:<38} {check[1]:<14} {_min_elapsed_s(check):.0f}s")
    # The stability rows are appended by evaluate_run, not listed in CHECKS.
    for check_id, need in CHECK_MIN_ELAPSED_S.items():
        if check_id not in listed:
            print(f"  {check_id:<38} {'stability':<14} {need:.0f}s")
    print(
        f"\nbaseline: {DEFAULT_BASELINE} (reference commit {DEFAULT_REFERENCE_COMMIT})"
    )
    return 0


def cmd_scale_evidence(args):
    """Write a machine-readable one-rank vs multi-rank comparison."""
    try:
        single = _load_json(args.single)
        multi = _load_json(args.multi)
    except (OSError, ValueError) as exc:
        print(f"[balance] cannot load scale measurements: {exc}", file=sys.stderr)
        return 2
    for label, measurements in (("single", single), ("multi", multi)):
        for field in REQUIRED_MEASUREMENT_FIELDS:
            if field not in measurements:
                print(f"[balance] {label} file missing {field!r}", file=sys.stderr)
                return 2
    try:
        report = distributed_scale_evidence(
            scale_run(
                single,
                args.single_ranks,
                args.single_total_steps,
                args.single_actual_steps,
            ),
            scale_run(
                multi,
                args.multi_ranks,
                args.multi_total_steps,
                args.multi_actual_steps,
            ),
        )
    except ValueError as exc:
        print(f"[balance] scale evidence: {exc}", file=sys.stderr)
        return 2
    determinism = report["determinism"]
    step_budget = report["step_budget"]
    print(
        f"[balance] scale evidence seed={report['seed']} "
        f"fingerprint_match={determinism['fingerprint_match']} "
        f"step_budget_match={step_budget['match']} "
        f"step_budget_complete={step_budget['complete']} "
        f"observed_match={step_budget['observed_match']} "
        f"throughput_ratio={report['throughput']['multi_over_single']}",
        flush=True,
    )
    _write_json(args.out, report)
    print(f"[balance] scale evidence: {args.out}")
    if not step_budget["complete"]:
        print(
            f"[balance] scale evidence incomplete: {step_budget['reason']}",
            file=sys.stderr,
        )
        return 2
    return 0


def cmd_evaluate(args):
    try:
        measurements = _load_json(args.measurements)
    except (OSError, ValueError) as exc:
        print(f"[balance] cannot load measurements: {exc}", file=sys.stderr)
        return 2
    for field in REQUIRED_MEASUREMENT_FIELDS:
        if field not in measurements:
            print(f"[balance] measurement file missing {field!r}", file=sys.stderr)
            return 2
    for field, expected in (
        ("meta", dict),
        ("samples", list),
        ("derived", dict),
    ):
        if not isinstance(measurements[field], expected):
            print(
                f"[balance] measurement field {field!r} must be {expected.__name__}",
                file=sys.stderr,
            )
            return 2
    profile = args.profile or (measurements.get("meta") or {}).get("profile") or "smoke"
    if profile not in PROFILES:
        print(f"[balance] unknown profile {profile!r}", file=sys.stderr)
        return 2
    try:
        thresholds = load_thresholds(args.thresholds, profile)
        baseline = _load_baseline(args.baseline) if args.baseline else None
    except (OSError, ValueError) as exc:
        print(f"[balance] cannot load thresholds or baseline: {exc}", file=sys.stderr)
        return 2
    report = evaluate_profile(
        [
            {
                "seed": (measurements.get("meta") or {}).get("seed"),
                "measurements": measurements,
            }
        ],
        thresholds,
        profile,
        baseline=baseline,
    )
    _print_verdict(report)
    if args.out:
        _write_json(args.out, report)
        print(f"[balance] report: {args.out}")
    return 0 if report["summary"]["verdict"] == "PASS" else 1


async def _run(args, profile, seeds):
    thresholds = load_thresholds(args.thresholds, profile)
    baseline = _load_baseline(args.baseline) if args.baseline else None
    entries = []
    seen = {}
    for seed in seeds:
        measurements = await collect(args, profile, seed)
        entries.append({"seed": seed, "measurements": measurements})
        if args.save_measurements:
            # Repeats share a seed but carry different evidence (#899): keep
            # the first path unchanged and suffix later ones, or the last
            # repeat silently overwrites earlier determinism runs.
            occurrence = seen.get(seed, 0)
            seen[seed] = occurrence + 1
            suffix = "" if occurrence == 0 else f"-r{occurrence}"
            path = os.path.join(
                args.out_dir, f"measurements-{profile}-{seed}{suffix}.json"
            )
            _write_json(path, measurements)
            print(f"[balance] measurements: {path}")
    report = evaluate_profile(entries, thresholds, profile, baseline=baseline)
    _print_verdict(report)
    out = args.out or os.path.join(args.out_dir, "balance_report.json")
    _write_json(out, report)
    print(f"[balance] report: {out}")
    return 0 if report["summary"]["verdict"] == "PASS" else 1


async def _campaign(args, campaign):
    """Run one named horizon set and write a single campaign index.

    Each horizon keeps its measurement files and its own balance report, so a
    verdict can be re-scored later. A failing horizon stops the set: a 72h
    endurance run must not follow a failed 4h gate.
    """
    horizons = []
    stopped_at = None
    for horizon in CAMPAIGNS[campaign]:
        if stopped_at:
            horizons.append(
                {
                    "id": horizon["id"],
                    "profile": horizon["profile"],
                    "status": "not_run",
                }
            )
            continue
        profile = horizon["profile"]
        spec = PROFILES[profile]
        repeats = horizon.get("repeats", 1)
        thresholds = load_thresholds(args.thresholds, profile)
        entries = []
        runs = []
        seen = {}
        for seed in spec["seeds"]:
            for _repeat in range(repeats):
                measurements = await collect(args, profile, seed)
                occurrence = seen.get(seed, 0)
                seen[seed] = occurrence + 1
                suffix = "" if occurrence == 0 else f"-r{occurrence}"
                path = os.path.join(
                    args.out_dir, f"measurements-{profile}-{seed}{suffix}.json"
                )
                _write_json(path, measurements)
                entries.append({"seed": seed, "measurements": measurements})
                runs.append({"seed": seed, "repeat": occurrence, "measurements": path})
        report = evaluate_profile(entries, thresholds, profile)
        report_path = os.path.join(
            args.out_dir, f"campaign-{campaign}-{horizon['id']}-{profile}.json"
        )
        _write_json(report_path, report)
        summary = report["summary"]
        horizons.append(
            {
                "id": horizon["id"],
                "profile": profile,
                # The effective values, so the index agrees with the
                # measurement files even under --duration/--agents.
                "duration_s": args.duration or spec["duration_s"],
                "agents": args.agents or spec["agents"],
                "seeds": list(spec["seeds"]),
                "repeats": repeats,
                "runs": runs,
                "report": report_path,
                "verdict": summary["verdict"],
                "blocking_fail": summary["blocking_fail"],
                "status": "pass" if summary["verdict"] == "PASS" else "fail",
            }
        )
        print(
            f"[balance] campaign {campaign} {horizon['id']} {profile}: "
            f"{summary['verdict']} (blocking_fail={summary['blocking_fail']})",
            flush=True,
        )
        if summary["verdict"] != "PASS":
            stopped_at = horizon["id"]

    provenance = _run_provenance(args.commit)
    index = {
        "schema": CAMPAIGN_SCHEMA,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign": campaign,
        "commit": provenance["commit"],
        "config_hash": provenance["config_hash"],
        "verdict": (
            "FAIL" if any(row.get("status") == "fail" for row in horizons) else "PASS"
        ),
        "stopped_at": stopped_at,
        "horizons": horizons,
    }
    path = args.out or os.path.join(args.out_dir, f"campaign-{campaign}.json")
    _write_json(path, index)
    print(f"[balance] campaign index: {path}")
    return 0 if index["verdict"] == "PASS" else 1


async def _capture_baseline(args):
    thresholds = load_thresholds(args.thresholds, "baseline")
    measurements = await collect(args, "baseline", args.seed)
    report = evaluate_profile(
        [{"seed": args.seed, "measurements": measurements}], thresholds, "baseline"
    )
    _print_verdict(report)
    if args.save_measurements:
        path = os.path.join(args.out_dir, f"measurements-baseline-{args.seed}.json")
        _write_json(path, measurements)
        print(f"[balance] measurements: {path}")
    meta = dict(measurements["meta"])
    label = args.commit or "unknown"
    meta["name"] = f"v0.11.0 balance baseline ({label})"
    meta["baseline_commit"] = args.commit
    payload = {
        "schema": BASELINE_SCHEMA,
        "meta": meta,
        "thresholds": thresholds,
        "derived": measurements["derived"],
        "verdict": report["summary"],
    }
    _write_json(args.out, payload)
    print(f"[balance] baseline: {args.out}")
    return 0


def cmd_run(args):
    spec = PROFILES[args.profile]
    seeds = tuple(args.seeds.split(",")) if args.seeds else spec["seeds"]
    seeds = [int(seed) for seed in seeds]
    if args.repeats > 1:
        seeds = seeds * args.repeats
    if args.baseline is None and os.path.isfile(DEFAULT_BASELINE):
        args.baseline = DEFAULT_BASELINE
    if args.baseline and not os.path.isfile(args.baseline):
        print(f"[balance] baseline not found: {args.baseline}", file=sys.stderr)
        return 2
    try:
        return asyncio.run(_run(args, args.profile, seeds))
    except HarnessError as exc:
        print(f"[balance] harness error: {exc}", file=sys.stderr)
        return 2


def cmd_campaign(args):
    try:
        return asyncio.run(_campaign(args, args.set))
    except HarnessError as exc:
        print(f"[balance] harness error: {exc}", file=sys.stderr)
        return 2


def cmd_baseline(args):
    try:
        return asyncio.run(_capture_baseline(args))
    except HarnessError as exc:
        print(f"[balance] harness error: {exc}", file=sys.stderr)
        return 2


def _add_connection_args(parser):
    parser.add_argument("--url", default="ws://127.0.0.1:8765")
    parser.add_argument("--http-url", default="http://127.0.0.1:8766")
    parser.add_argument("--gm-url", default="ws://127.0.0.1:8767")
    parser.add_argument("--sample-every", type=float, default=30.0)
    parser.add_argument("--arrivals", type=float, default=5.0)
    parser.add_argument("--lifetime", type=int, default=15)
    parser.add_argument(
        "--reward-mode", default="score", choices=("score", "xp", "econ")
    )
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--step-timeout", type=float, default=30.0)
    parser.add_argument(
        "--run-dir",
        default=os.path.join("soak_run", "balance"),
        help="conductor state dir (gitignored)",
    )


def _add_run_args(parser, profile):
    defaults = PROFILES[profile]
    _add_connection_args(parser)
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help=f"seconds (default {defaults['duration_s']:.0f})",
    )
    parser.add_argument(
        "--agents",
        type=int,
        default=None,
        help=f"concurrent agents (default {defaults['agents']})",
    )
    parser.add_argument("--seed", type=int, default=defaults["seeds"][0])
    parser.add_argument(
        "--seeds", default=None, help="comma-separated seeds (default from the profile)"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="repeat every seed N times for the determinism check",
    )
    parser.add_argument(
        "--thresholds",
        default=None,
        help="JSON object deep-merged over the provisional defaults",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help=f"baseline file for the comparison block "
        f"(default {DEFAULT_BASELINE} when present)",
    )
    parser.add_argument(
        "--commit", default=None, help="commit under test (recorded in meta)"
    )
    parser.add_argument("--out-dir", default="balance")
    parser.add_argument("--save-measurements", action="store_true")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Balance gate harness (#537): scenario matrix, "
        "provisional thresholds, PASS/FAIL report."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("matrix", help="list scenarios, profiles and skips")

    evaluate = sub.add_parser("evaluate", help="score a stored measurement file")
    evaluate.add_argument("--measurements", required=True)
    evaluate.add_argument("--profile", default=None)
    evaluate.add_argument("--thresholds", default=None)
    evaluate.add_argument("--baseline", default=None)
    evaluate.add_argument("--out", default=None)

    run = sub.add_parser("run", help="run a profile against a live server")
    run.add_argument(
        "--profile",
        default="smoke",
        choices=tuple(name for name in PROFILES if name != "baseline"),
    )
    _add_run_args(run, "smoke")
    run.add_argument(
        "--out",
        default=None,
        help="report path (default <out-dir>/balance_report.json)",
    )

    campaign = sub.add_parser(
        "campaign", help="run a named horizon set and index its reports"
    )
    campaign.add_argument("--set", default="core", choices=tuple(CAMPAIGNS))
    _add_connection_args(campaign)
    campaign.add_argument(
        "--agents", type=int, default=None, help="override every horizon"
    )
    campaign.add_argument(
        "--duration",
        type=float,
        default=None,
        help="override every horizon (diagnostics only)",
    )
    campaign.add_argument(
        "--thresholds",
        default=None,
        help="JSON object deep-merged over the provisional defaults",
    )
    campaign.add_argument(
        "--commit", default=None, help="commit under test (recorded in the index)"
    )
    campaign.add_argument("--out-dir", default="balance")
    campaign.add_argument(
        "--out", default=None, help="index path (default <out-dir>/campaign-<set>.json)"
    )

    baseline = sub.add_parser("baseline", help="capture a reference baseline")
    baseline.set_defaults(profile="baseline")
    _add_run_args(baseline, "baseline")
    baseline.add_argument("--out", default=DEFAULT_BASELINE)

    scale = sub.add_parser(
        "scale-evidence",
        help="compare one-rank and multi-rank fixed-seed measurements (opt-in)",
    )
    scale.add_argument("--single", required=True, help="one-rank measurements JSON")
    scale.add_argument("--multi", required=True, help="multi-rank measurements JSON")
    scale.add_argument("--single-ranks", type=int, default=1)
    scale.add_argument("--multi-ranks", type=int, default=2)
    scale.add_argument(
        "--single-total-steps",
        type=int,
        default=None,
        help="one-rank total step budget (default: meta.max_steps)",
    )
    scale.add_argument(
        "--multi-total-steps",
        type=int,
        default=None,
        help="multi-rank total step budget, split by --multi-ranks "
        "(default: meta.max_steps)",
    )
    scale.add_argument(
        "--single-actual-steps",
        type=int,
        default=None,
        help="observed one-rank steps per agent (required for complete evidence)",
    )
    scale.add_argument(
        "--multi-actual-steps",
        type=int,
        default=None,
        help="observed multi-rank steps per agent (required for complete evidence)",
    )
    scale.add_argument("--out", default="balance/distributed-scale-evidence.json")

    replay = sub.add_parser(
        "replay",
        help="replay a recorded tick trace in fresh servers and check "
        "same-seed equality",
    )
    replay.add_argument("--trace", required=True, help="recorded trace JSONL file")
    replay.add_argument("--repeats", type=int, default=2, help="fresh runs to compare")
    replay.add_argument(
        "--timeout", type=float, default=300.0, help="seconds per replay run"
    )
    replay.add_argument(
        "--profile",
        default="determinism-1h",
        choices=tuple(name for name in PROFILES if name != "baseline"),
        help="profile whose determinism scope applies",
    )

    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "matrix":
        return cmd_matrix(args)
    if args.command == "evaluate":
        return cmd_evaluate(args)
    if args.command == "scale-evidence":
        return cmd_scale_evidence(args)
    if args.command == "replay":
        return cmd_replay(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "campaign":
        return cmd_campaign(args)
    if args.command == "baseline":
        return cmd_baseline(args)
    raise SystemExit(f"unknown command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())

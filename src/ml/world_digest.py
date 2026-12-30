"""Simulation-only world fingerprints, shared by the gate and replay (#1561).

gm_tables carries gauges read from time.time() in the server. Two identical
runs in separate processes disagree on those gauges, so the reproducibility
fingerprint hashes the simulation view only. The gauges stay available as
evidence; they are never fed to the hash.
"""

import copy
import hashlib
import json

WALL_CLOCK_TABLE_PATHS = (
    ("bank", "last_tick"),
    ("bank", "interest_ticks"),
    ("bank", "interest_paid"),
    ("bank", "interest_paid_treasury"),
    ("bank", "interest_paid_mint"),
    ("npc_ai", "since"),
    ("npc_ai", "time_in_combat_s"),
    ("intel", "since"),
    ("intel", "ages"),
)
ACQUISITION_WALL_CLOCK_KEYS = ("first_earn_at", "first_earn_s")
# Process-lifetime instrumentation, not simulation state: the item/gold
# ledger counters depend on how much economy traffic the process saw, so
# they stay out of the reproducibility fingerprint (#1570). They ride with
# the gauges as evidence.
INSTRUMENTATION_TABLE_PATHS = (("ledger",), ("ge_coffer",))


def _split_wall_clock(tables):
    """Return (simulation view, wall-clock gauges) for one gm_tables snapshot."""
    state = copy.deepcopy(tables or {})
    gauges = {}
    for path in WALL_CLOCK_TABLE_PATHS + INSTRUMENTATION_TABLE_PATHS:
        parent = state
        for key in path[:-1]:
            parent = parent.get(key) if isinstance(parent, dict) else None
        if isinstance(parent, dict) and path[-1] in parent:
            gauges[".".join(path)] = parent.pop(path[-1])
    sources = state.get("acquisition")
    if isinstance(sources, dict):
        for key in ACQUISITION_WALL_CLOCK_KEYS:
            values = {}
            for name, row in (sources.get("sources") or {}).items():
                if isinstance(row, dict) and key in row:
                    values[name] = row.pop(key)
            if values:
                gauges[f"acquisition.sources.{key}"] = values
    return state, gauges


def simulation_tables(tables):
    """Copy of a gm_tables snapshot with wall-clock gauges removed."""
    return _split_wall_clock(tables)[0]


def wall_clock_tables(tables):
    """Wall-clock gauges separated out of a gm_tables snapshot."""
    return _split_wall_clock(tables)[1]


def fingerprint(tables, episodes):
    """Hash simulation state only; wall-clock gauges cannot change the digest."""
    payload = json.dumps(
        {"tables": simulation_tables(tables), "episodes": episodes or []},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

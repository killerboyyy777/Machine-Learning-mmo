"""Snapshot API contract for the canonical dashboard (issue #207).

Consumer-driven: every key/shape dashboard.html reads from GET /api/state
(plus /api/activity/stream event fields) is pinned here. Server evolution
must stay additive -- required keys present with JSON scalar/container
types, extra keys always allowed. Run from the repo root:
    python tests/test_snapshot_contract.py
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)
import server as srv


def need(d, keys, where):
    missing = [k for k in keys if k not in d]
    assert not missing, f"{where} missing keys: {missing}"


s = srv.world_snapshot()

# --- top level: additive subset, extras allowed ---
need(
    s,
    {
        "server",
        "rooms",
        "players",
        "scores",
        "activity",
        "market",
        "buffs",
        "bosses",
        "dungeons",
        "quests",
        "recipes",
        "commissions",
        "guilds",
        "catalog",
        "history",
        "craft_history",
        "commission_history",
        "intel",
    },
    "snapshot",
)

# --- server block: header stats, ports, uptime ticker seed ---
need(
    s["server"],
    {"ws_port", "gm_port", "uptime", "start_ts", "players_online", "connections"},
    "server",
)
assert isinstance(s["server"]["start_ts"], (int, float))

# --- rooms: all 43 (32 map + guild_hall + 6 wilds + 4 wild-interior chain rooms), map + drawer fields, shelter bool ---
assert len(s["rooms"]) == 43, f"room count {len(s['rooms'])}"
for r in s["rooms"]:
    need(
        r,
        {"id", "name", "exits", "players", "npcs", "items", "gold", "shelter", "wild"},
        f"room {r.get('id')}",
    )
    assert isinstance(r["shelter"], bool), f"room {r['id']} shelter not bool"
    assert isinstance(r["wild"], bool), f"room {r['id']} wild not bool"
    for p in r["players"]:
        need(p, {"name", "level"}, f"room {r['id']} player")

# --- market block + orders + fills ---
need(
    s["market"],
    {
        "treasury",
        "collected_lifetime",
        "tax_rate",
        "tax_min",
        "trade_count",
        "orders",
        "history",
        "rules",
    },
    "market",
)
need(
    s["market"]["rules"],
    {
        "order_ttl_s",
        "time_skew_s",
        "slots_base",
        "slot_price_base",
        "slots_max",
        "price_max",
        "history_size",
    },
    "market.rules",
)
for o in s["market"]["orders"]:
    need(o, {"id", "seller", "item", "price", "ts"}, "order")
for h in s["market"]["history"]:
    need(h, {"time", "ts", "buyer", "seller", "item", "price", "tax", "payout"}, "fill")

# --- buffs / bosses / dungeons ---
need(s["buffs"], {"xp", "gold"}, "buffs")
for b in s["bosses"]:
    need(b, {"name", "room", "hp", "max_hp", "attack"}, "boss")
for d in s["dungeons"]:
    need(d, {"id", "party", "max_floor_reached", "floors"}, "dungeon")

# --- quests: catalog + live counts + turn-in feed ---
need(
    s["quests"],
    {"catalog", "active", "completions", "turnins_last_min", "recent_turnins"},
    "quests",
)
assert s["quests"]["catalog"], "quest catalog empty"
for c in s["quests"]["catalog"]:
    need(
        c,
        {"id", "giver_name", "room", "reward_xp", "reward_gold"},
        f"quest {c.get('id')}",
    )
for t in s["quests"]["recent_turnins"]:
    need(t, {"t", "name", "qid"}, "turn-in")

# --- history rings (#333): bounded, seq-ordered, newest last ---
assert len(s["craft_history"]) <= 20, len(s["craft_history"])
for c in s["craft_history"]:
    need(c, {"seq", "t", "name", "recipe", "result"}, "craft")
assert [c["seq"] for c in s["craft_history"]] == sorted(
    c["seq"] for c in s["craft_history"]
), "craft ring out of order"
assert len(s["commission_history"]) <= 20, len(s["commission_history"])
for c in s["commission_history"]:
    need(c, {"seq", "t", "id", "poster", "status"}, "commission event")
    if c["status"] == "cancelled":
        need(c, {"offered_gold", "offered_xp", "refund", "forfeit"}, "cancel event")
    else:
        need(c, {"gold", "xp"}, "fill event")
assert [c["seq"] for c in s["commission_history"]] == sorted(
    c["seq"] for c in s["commission_history"]
), "commission ring out of order"

# --- recipes: browser fields, names resolved ---
assert s["recipes"], "recipe list empty"
for r in s["recipes"]:
    need(
        r,
        {"id", "result", "result_qty", "inputs", "tier", "category"},
        f"recipe {r.get('id')}",
    )
    for i in r["inputs"]:
        need(i, {"item", "qty"}, f"recipe {r['id']} input")

# --- commissions board (cap 100, newest first not required) ---
assert isinstance(s["commissions"], list)
for c in s["commissions"]:
    need(
        c,
        {
            "id",
            "poster",
            "target",
            "required_kills",
            "reward_gold",
            "reward_xp",
            "status",
            "filled_by",
            "created_ts",
            "progress",
        },
        f"commission {c.get('id')}",
    )
    need(c["progress"], {"leader", "kills", "required"}, "progress")
assert len(s["commissions"]) <= 100, "commissions snapshot uncapped"

# --- catalog datalists ---
need(s["catalog"], {"players", "items", "rooms"}, "catalog")

# --- guilds (#588): aggregate counters + the audit feed, and nothing
# guild-private: per-guild vaults, rosters and audit bodies stay behind
# `guild info` because /api/state has no auth ---
need(
    s["guilds"],
    {
        "count",
        "members_total",
        "online_members",
        "largest",
        "vault_gold_total",
        "vault_items_total",
        "invites_pending",
        "audit_entries",
        "audit_entries_written",
        "vault_gold_in_total",
        "vault_gold_out_total",
        "history",
    },
    "guilds",
)
for key in (
    "count",
    "members_total",
    "online_members",
    "largest",
    "vault_gold_total",
    "vault_items_total",
    "invites_pending",
    "audit_entries",
    "audit_entries_written",
    "vault_gold_in_total",
    "vault_gold_out_total",
):
    assert isinstance(s["guilds"][key], int), f"guilds.{key} not an int"
    assert s["guilds"][key] >= 0, f"guilds.{key} is negative"
assert isinstance(s["guilds"]["history"], list), "guilds.history is not a list"
assert len(s["guilds"]["history"]) <= 20, len(s["guilds"]["history"])
for line in s["guilds"]["history"]:
    assert isinstance(line, str), f"guild history line {line!r} is not a string"

# --- intel pool (#504): counters and age gauges only. Rows, observers and
# anything per-player stay out: /api/state has no auth ---
need(s["intel"], {"since", "counters", "ages"}, "intel")
need(
    s["intel"]["counters"],
    {
        "observations_logged",
        "observations_refused",
        "queries_served",
        "cache_hits",
        "cache_misses",
        "entries_evicted",
        "entries_expired",
    },
    "intel.counters",
)
need(s["intel"]["ages"], {"oldest_age_s", "median_age_s"}, "intel.ages")
assert isinstance(s["intel"]["since"], (int, float)), "intel.since is not a number"
for key, value in s["intel"]["counters"].items():
    assert isinstance(value, int), f"intel.counters.{key} is not an int"
    assert value >= 0, f"intel.counters.{key} is negative"

# --- arena block (#654) and its read-only tournament view (#1322) ---
need(
    s["arena"],
    {
        "queues",
        "live",
        "ladder",
        "ladder_size",
        "ranked_size",
        "provisional_size",
        "min_matches",
        "recent",
        "rating_clamps",
        "tournaments",
    },
    "arena",
)
need(
    s["arena"]["tournaments"],
    {
        "version",
        "season",
        "season_matches",
        "season_limit",
        "clamps",
        "standings",
        "standings_size",
        "past_seasons",
        "past_season_count",
        "brackets",
        "bracket_count",
        "match_count",
    },
    "arena.tournaments",
)
assert isinstance(s["arena"]["tournaments"]["standings"], list)
assert isinstance(s["arena"]["tournaments"]["brackets"], list)

# --- history samples (may be empty on fresh boot) ---
for h in s["history"]:
    need(h, {"ts", "players_online", "top_scores", "market_orders"}, "history sample")

# --- live activity entry shape, seeded then cleaned up ---
n_log = len(srv.command_log)
n_per = len(srv.track_log.get("contractprobe", []))
had_score = "contractprobe" in {k.lower() for k in srv.SCORES}
try:
    srv.log_command("ContractProbe", "look", {})
    entry = srv.command_log[-1]
    need(entry, {"seq", "time", "name", "cmd", "detail", "level"}, "activity entry")
    assert isinstance(entry["seq"], int) and entry["seq"] > 0
    # Same dicts feed the SSE stream: JSON-serializable as one frame.
    import json as _json

    frame = f"id: {entry['seq']}\ndata: {_json.dumps(entry)}\n\n"
    assert frame.startswith("id: ")
finally:
    while len(srv.command_log) > n_log:
        srv.command_log.pop()
    per = srv.track_log.get("contractprobe", [])
    while len(per) > n_per:
        per.pop()
    if not had_score:
        for k in [k for k in srv.SCORES if k.lower() == "contractprobe"]:
            del srv.SCORES[k]

# --- players/scores entries, if anyone is online ---
for p in s["players"]:
    need(
        p,
        {
            "name",
            "level",
            "score",
            "kills",
            "deaths",
            "gold",
            "hp",
            "max_hp",
            "room",
            "last_action",
            "recent_actions",
        },
        f"player {p.get('name')}",
    )
for e in s["scores"]:
    need(e, {"name", "score", "level"}, "score entry")

print("SNAPSHOT_CONTRACT_OK")

"""Small Text MMO Engine 0.5 - instanced party dungeons, parties, player
market with GM treasury, leveling, repeatable quests, gathering nodes,
crafted buffs, ammo variants, and escrowed player commissions.

Protocol is plain JSON over WebSocket. See README.md for the full list.
"""

import asyncio
import bisect
import copy
import glob
import hashlib
import hmac
import ipaddress
import itertools
import json
import math
import os
import queue
import random
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unicodedata
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from os.path import abspath, dirname, join

import websockets

import config_schema
import durable_state
import economy_rules
from protocol import PROTOCOL_VERSION
from ml import pet_breeding
from ml import root_paths
from ml.league import expected_score
from ml.modes import (
    BaseMode,
    ModeContext,
    isolate,
    load_config as load_mode_config,
    migrate_config as migrate_mode_config,
    select as select_mode,
)
from ml.modes import tournament as arena_tournament
from ml.tick_trace import (
    LogicalClock,
    TraceError,
    TraceWriter,
    events_by_tick,
    last_tick,
    load_trace,
)
from ml.world_digest import fingerprint, simulation_tables

# Mutable state must not land in site-packages for a wheel install.
DATA_DIR = abspath(os.environ.get("TEXTMMO_DATA_DIR") or os.getcwd())

# The open handle is the lock; the OS releases it when the process exits.
_DATA_LOCK = None


def _acquire_data_lock():
    """Hold an exclusive lock on the data dir for this process's lifetime.

    Two servers on one dir each keep their own copy of the state in memory
    and the later save replaces the other's files (#2339). A non-blocking
    lock makes the second process refuse instead.
    """
    global _DATA_LOCK
    if _DATA_LOCK is not None:
        # One process, one lock: a restart inside the same process keeps it.
        return True
    try:
        handle = open(join(DATA_DIR, ".server.lock"), "a+b")
    except OSError as exc:
        print(f"Could not start server: cannot open data dir lock ({exc})")
        return False
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        print(f"Could not start server: another server holds the lock on {DATA_DIR}")
        return False
    _DATA_LOCK = handle
    return True


# Every persisted state file goes through this registry: one dirty set, one
# read/normalize/write/rotate policy, and one settlement step at open.
DURABLE = durable_state.Durable()

WORLD_FILE = join(dirname(abspath(__file__)), "world.json")
SCORES_FILE = join(DATA_DIR, "scores.json")
COMPANIONS_FILE = join(DATA_DIR, "companions.json")
# Guilds keep their own file: scores.json is a 5s flush of ephemeral entries
# with a short TTL, while a guild and its vault must survive a rollback.
GUILDS_FILE = join(DATA_DIR, "guilds.json")
# Intel keeps one too: bot-cadence appends must never rewrite the vault file.
INTEL_FILE = join(DATA_DIR, "intel.json")
FREIGHT_FILE = join(DATA_DIR, "freight.json")
# Arena ratings keep one too: a ladder is durable, while scores.json evicts
# entries on a TTL and a rating must outlive the session that earned it.
ARENA_FILE = join(DATA_DIR, "arena.json")
# The arena season record: the server drives it from rated matches and
# publishes the read-only view. The file format belongs to
# ml.modes.tournament, which owns migration and the newer-version guard.
TOURNAMENT_FILE = join(DATA_DIR, "arena_tournaments.json")
SEASON = None
# Escrowed listings, bids and bounties outlive a score flush, so they get
# versioned files like the vault does.
MARKET_FILE = join(DATA_DIR, "market.json")
COMMISSIONS_FILE = join(DATA_DIR, "commissions.json")
# The bank interest clock and per-account payout stamps survive a restart:
# resetting the clock on every boot would pay interest early, and a thin
# treasury must rotate between savers instead of paying by insertion order.
BANK_FILE = join(DATA_DIR, "bank.json")
BANK_VERSION = 1
MARKET_VERSION = 1
COMMISSIONS_VERSION = 1

NPC_TICK_SECONDS = 3
# Deterministic replay (#1561): opt-in record and play paths. The default
# server reads neither, so the live game path is unchanged. A replay drives
# the same world_tick one tick at a time under a logical clock, injecting
# each recorded command at the tick it was dispatched on.
REPLAY_RECORD_PATH = os.environ.get("TEXTMMO_REPLAY_RECORD") or None
REPLAY_PLAY_PATH = os.environ.get("TEXTMMO_REPLAY_PLAY") or None
REPLAY_OUT_PATH = os.environ.get("TEXTMMO_REPLAY_OUT") or None
# Index of the world tick currently running; only replay and recording read
# it, so a live server computes the same value it always did.
WORLD_TICK = 0
_replay_writer = None
_replay_clock = None
_replay_real_time = time.time
# Mob spawn cap (#337 headroom): extra concurrent instances per HOSTILE
# template. Old behavior = 0 (one live instance per template, cap near
# floor); 1 doubles the hostile population. Friendlies (guard, merchant,
# healer) never duplicate. All combat/respawn paths are id-keyed, so extra
# instances just work; name-targeting hits the first alive match.
MOB_EXTRA_SPAWNS = 1
COMPANION_SAVE_SECONDS = 5.0
COMPANION_MAX_PLAYERS = 5000
# Offline stores older than this are reaped, so the bounded table cannot stay
# full forever and starve adoption, breeding and GM grants (#1411).
COMPANION_OFFLINE_REAP_SECONDS = 30 * 86400
# The pet only rides the owner's swing, so its contribution is uptime: five
# minutes out per downing left it riding ~20% of swings and the gate measured
# 8.2% companion damage share against a 20% floor (#590).
COMPANION_DOWNED_SECONDS = 60
COMPANION_TIME_SKEW_SECONDS = 300
# A downed pet retreats, then comes back whole. It used to return at 25% hp,
# which died to the next hit; once the civilian rooms were lethal enough to
# hold the gate civ floor, that turned every pet into a near-permanent
# blackout and the companion damage share collapsed to 7% (#590).
COMPANION_RETURN_HEAL_FRAC = 1.0
COMPANION_REVIVE_GOLD_PER_MINUTE = 10
# A pet soaking a quarter of every hostile attack kept players alive that the
# gate's death floors need: at 0.25 the four-hour civ and wild rates sat near
# 0.35/agent-hour against a 0.5 floor (#590). The pet still pulls some heat.
COMPANION_AGGRO_SHARE = 0.10
COMPANION_ASSIST_WINDOW_SECONDS = 5.0
COMPANION_ATTACK_COOLDOWN = 0.65
# The pet rides the owner's own attack swing: it hits the same hostile once
# per owner swing, for at most this fraction of that swing's damage, and it
# never free-attacks on its own clock -- the failure that no per-mob% ceiling
# or lifetime owner budget could hold (#590). The gate divides by the whole
# server's player damage while only some agents own a pet, so the share is
# S*k/(1+S*k) for k = pet owners' slice of player damage (0.144 measured at
# four hours on seed 700); 2.4 lands that near 23% rather than S/(1+S).
COMPANION_ASSIST_SWING_FRAC = 2.4
# Level-1 owners swing for 1-3 and int(1 * S) floors to 0, so flooring every
# swing starves the pet under the gate's 20% band; it banks the remainder
# instead. The cap bounds what a pause can carry into the next swing to
# roughly one strike, so a downed or idle spell cannot fund a burst.
COMPANION_ASSIST_SWING_CREDIT_CAP = 8.0
# Companion progression (#533): the companion earns a share of the owner's XP
# award through the same closed-form curve as the player, capped at COMPANION_LEVEL_CAP.
COMPANION_XP_SHARE = 0.25
COMPANION_LEVEL_CAP = 10
# Companion passives (#533): wolf pack_fervor, mule carry_beast, sheep gentle_blessing.
# The assist caps one hit by a roll of randint(1, 7 * this). At 1.10 that roll
# tops out at 7 (mean 4) and binds before the swing credit does, so raising
# COMPANION_ASSIST_SWING_FRAC alone stopped buying damage (#590).
COMPANION_WOLF_ATTACK_MULT = 1.30
COMPANION_WOLF_XP_MULT = 1.10
COMPANION_MULE_CARRY_BONUS = 2
COMPANION_MULE_GATHER_YIELD_BONUS = 1
COMPANION_SHEPHERD_HEAL_MULT = 1.20
# A breeding offer carries no debit and no offspring. Both the queue and each
# target's inbox are bounded, and an unanswered offer dies on its own clock.
BREED_OFFER_TTL_SECONDS = 60.0
BREED_OFFER_MAX = 32
BREED_OFFER_MAX_PER_TARGET = 4
# One journal entry holds both file payloads, so startup can replay a breed
# whose debit and offspring write were split by a crash (#1285).
BREED_JOURNAL_VERSION = 1
BREED_JOURNAL_FILE = join(DATA_DIR, "breeding_journal.json")
BREED_JOURNAL_MAX_ENTRIES = 16
BREED_JOURNAL_ORDER = "scores_first"
# Lifetime lineage lives beside the bounded recovery entries in the same atomic
# write, so a done transition and its aggregate cannot split across a crash.
LINEAGE_SUMMARY_VERSION = 1
# The parents and owner_depth maps are keyed by player name and otherwise
# only grow; this keeps a long-lived journal bounded (#2254).
LINEAGE_SUMMARY_MAX_NAMES = 4096
BREED_OFFERS = {}

DRONELANG_MAX_CHARS = 2000
DRONELANG_MAX_RULES = 32
DRONELANG_MAX_VISITS = 200
# Parsed scripts are cached by source text: a summoned companion runs its
# script every world tick, but the text only changes through the companion
# command. Bounded because the text comes from players.
DRONELANG_RULE_CACHE_MAX = 256
# tick_mod must count companion ticks, not wall-clock seconds: a real-time
# clock fires scripts at arbitrary points in the AI loop (#909).
DRONELANG_TICK = 0

DRONELANG_PREDICATES = frozenset(
    {
        "always",
        "companion_hp_below",
        "owner_hp_below",
        "owner_in_combat",
        "owner_has_item",
        "sees_hostile",
        "has_target",
        "room_is",
        "room_not",
        "exit_exists",
        "tick_mod",
    }
)

DRONELANG_ACTIONS = frozenset(
    {
        "follow",
        "assist",
        "attack",
        "gather",
        "rest",
        "say",
        "emote",
        "idle",
    }
)

DRONELANG_ACTION_TARGET_REQUIRED = frozenset({"attack", "gather", "say", "emote"})
DRONELANG_ACTION_TARGET_FORBIDDEN = frozenset({"follow", "assist", "rest", "idle"})

HOST = "0.0.0.0"
PORT = 8765
# GM stream bind: loopback-only by default (no auth -- see SECURITY.md).
# Compose sets TEXTMMO_GM_HOST=0.0.0.0 so the `soak` service can reach
# ws://server:8767 inside the docker network (#71); the GM port is NOT
# published to the host by default, so the loopback-only posture holds
# for non-compose runs unchanged.
GM_HOST = os.environ.get("TEXTMMO_GM_HOST") or "127.0.0.1"
GM_PORT = 8767

HP_REGEN_AMOUNT = 2
HP_REGEN_SECONDS = 10
HP_REGEN_DAMAGE_WINDOW = 15
# Zonal respawn differential. The old civ-slower-than-wild split (#538) left
# both death floors short, so civ was sped up first. The v0.19 gate then
# blocked on wild (0.401/hour against a 0.5 floor) with no gameplay change
# since v0.18, so wild is now sped up past civ (#754). Multipliers apply when
# the kill schedules the respawn; the floor itself is never moved.
CIV_NPC_RESPAWN_MULT = 0.5
WILD_NPC_RESPAWN_MULT = 0.4
# Recent-action ring used by variety scoring; unbounded history would let an
# old playstyle keep counting after the player switched.
ACTION_WINDOW = 20
MIN_HISTORY_FOR_VARIETY = 5
MIN_VARIETY = 0.2
DIFFICULTY_K = 50.0
# Income-side tuning (#334): discovery is a fixed reward per NEW room and was
# the largest single income source for exploration-heavy (gather-loop) bots,
# so it is lowered to keep playstyles convergent rather than exploration
# dominating. Gather node score is tuned in world.json (node "score" field).
DISCOVERY_POINTS = 2
DISCOVERY_XP = 2
DEATH_PENALTY = 5.0
DEATH_GOLD_DROP_PCT = 40
DEATH_GOLD_LOST_PCT = 10
DEATH_SCORE_PER_GOLD_LOST = (
    0.1  # extra score penalty per gold removed on death (floor: DEATH_PENALTY)
)
# Item drops on death are ZONE-GATED (#334): safe lands keep the gold-only
# rule; a #157 risk zone additionally scatters DEATH_ITEM_DROP_PCT% of the
# unequipped inventory as floor piles. The dropped items' FLOOR value (the
# static "value" field, never the market price) feeds the wealth-scaled
# score penalty so price swings cannot move the punishment.
DEATH_ITEM_DROP_PCT = 100
# XP loss on death (#334): percentual of total XP, so higher level = more
# absolute loss, and dropping below a level threshold levels down naturally
# (no separate de-level system, no cap on levels lost). Calibrated against
# time-to-recover (see tuning pass report): 5/10/15% brackets measured at
# ~6.5 XP/min safe-grind rate give level-10 recovery of 58/115/173 min and
# level-20 worst-case 57/114/170 hours; 10%+ becomes "deletion not
# punishment" at the high end, so 5% is the locked default.
XP_LOSS_PCT = 5.0
# Training-mode damage dampening (#416a): trainees take a configured
# fraction of incoming NPC damage. Flag-gated and training-side only --
# the default 1.0 leaves civilian runs exactly untouched. Set below 1.0
# (via server_config.json or --config) for training runs where the
# ~14:1 death:kill ratio would otherwise drown every learning signal.
FLEE_THRESHOLD = 0.25
# Flee odds (#436). Escape is a percentile roll, not a guarantee: deeper
# floors and lower levels make it harder, and a sealed (uncleared) floor costs
# a penalty. The roll draws from the world RNG stream (random), the same one
# combat and shuffles use, so a seeded run reproduces it but fleeing shifts
# what later rolls see. Scalars only so server_config.json can override them.
FLEE_BASE_PCT = 90
FLEE_PER_FLOOR_PCT = 4
FLEE_PER_LEVEL_PCT = 5
FLEE_SEALED_PENALTY_PCT = 25
FLEE_BOSS_PCT = 15
_FLEE_RNG = random
TRAINING_DAMAGE_FRACTION = 1.0


def _training_damage(amount):
    if TRAINING_DAMAGE_FRACTION >= 1.0:
        return amount
    return max(0, round(amount * TRAINING_DAMAGE_FRACTION))


ALLY_ATTACK_BONUS_PER_PLAYER = 1
ALLY_ATTACK_BONUS_CAP = 3
TEAMWORK_BONUS_PER_EXTRA_CONTRIBUTOR = 0.2
TEAMWORK_BONUS_CAP_CONTRIBUTORS = 3


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


MAX_TOTAL_CONNECTIONS = max(1, _env_int("TEXTMMO_MAX_CONNECTIONS", 1000))
# One peer must not reserve the whole pool. The default is far above a local
# bot farm's connection count, so only a single abusive peer is capped.
MAX_PEER_CONNECTIONS = max(1, _env_int("TEXTMMO_MAX_PEER_CONNECTIONS", 256))
# A connection that never logs in holds a player slot, task, writer and
# socket forever, so the game port closes it after this long. The first
# well-formed command earns one more window; a logged-in session is exempt.
LOGIN_TIMEOUT = max(1, _env_int("TEXTMMO_LOGIN_TIMEOUT", 120))
LOGIN_TIMEOUT_TEXT = "Login timed out."
# WebSocket liveness bounds (#1578, #1584). Pings keep an idle client that
# answers them, and drop one that went silent. A TCP connection that never
# finishes the handshake costs a file descriptor for at most the open timeout.
WS_PING_INTERVAL = 20
WS_PING_TIMEOUT = 20
WS_OPEN_TIMEOUT = 5
MAX_PLAYERS_PER_ROOM = _env_int("TEXTMMO_MAX_ROOM_PLAYERS", 12)
OUTBOUND_QUEUE_MAX = _env_int("TEXTMMO_OUTBOUND_QUEUE", 64)
# The entry cap alone let one unread connection hold 64 near-1 MiB frames
# (#2342). The queue is also bounded by total bytes, dropping its oldest
# entries first, exactly like the entry cap.
OUTBOUND_BYTES_MAX = max(4096, _env_int("TEXTMMO_OUTBOUND_BYTES", 1 << 20))
# A command name is a short identifier; the longest registered one is under
# 20 characters. Refusing a longer one keeps unknown-command replies small.
MAX_CMD_LEN = 64
AUTH_TOKEN_REQUIRED = str(
    os.environ.get("TEXTMMO_REQUIRE_TOKEN", "")
).strip().lower() in ("1", "true", "yes", "on")
# Client-chosen login tokens are passwords, so a bound one must not be a
# one-character guess. Server-issued tokens are far longer (#2399).
MIN_CLIENT_TOKEN_LEN = 16
# Online guessing is throttled per connection and per peer: each bad token
# backs off exponentially and a burst locks the peer out (#2399).
LOGIN_FAILURE_DELAY = 0.25
LOGIN_FAILURE_DELAY_MAX = 4.0
LOGIN_FAILURE_BURST = 20
LOGIN_LOCKOUT_SECONDS = 30.0
# An account that predates token binding has progress but no stored hash, so an
# offered token has nothing to be compared against and proves nothing. The
# default refuses the login; a server that never issued tokens can restore the
# old claim path deliberately (#647).
ALLOW_LEGACY_TOKEN_CLAIM = str(
    os.environ.get("TEXTMMO_ALLOW_LEGACY_TOKEN_CLAIM", "")
).strip().lower() in ("1", "true", "yes", "on")
SNAPSHOT_REFRESH_SECONDS = 1.0
TASK_RESTART_DELAY = 2.0
# How long shutdown waits for connection handlers to finish banking before
# the final save (#1588).
SHUTDOWN_CONNECTION_TIMEOUT = 5.0

# One untrusted frame can overflow the C decoder's recursion limit, exceed
# the int-string digit limit, or carry NaN/Infinity that would reach handlers
# as floats. All three must cost one error frame, not a traceback.
JSON_MAX_DEPTH = 64
JSON_MAX_INT_DIGITS = 1000


def _reject_json_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def _parse_json_int(text):
    if len(text.lstrip("-")) > JSON_MAX_INT_DIGITS:
        raise ValueError("integer too large")
    return int(text)


def _json_shape_ok(value):
    stack = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > JSON_MAX_DEPTH:
            return False
        if isinstance(node, dict):
            stack.extend((v, depth + 1) for v in node.values())
        elif isinstance(node, list):
            stack.extend((v, depth + 1) for v in node)
        elif isinstance(node, float) and not math.isfinite(node):
            return False
    return True


def safe_json_loads(raw):
    """Decode one peer frame; hostile shapes raise ValueError/RecursionError."""
    value = json.loads(
        raw, parse_constant=_reject_json_constant, parse_int=_parse_json_int
    )
    if not _json_shape_ok(value):
        raise ValueError("JSON nesting too deep")
    return value


DUNGEON_ENTRANCE_ROOM = "graveyard"
DUNGEON_ENTRANCE_DIR = "enter"
DUNGEON_BASE_HP = 20
DUNGEON_BASE_ATK = 4
DUNGEON_HP_GROWTH = 0.35
DUNGEON_ATK_GROWTH = 0.5
# Long-term bound: one deep-diving party must not accumulate floor objects
# (plus per-floor ITEM_DEFS registrations) without limit. At the cap the
# stairs simply crumble; guards already outscale players well before it.
DUNGEON_MAX_FLOOR = 50
# The last floor is home to a fixed boss instead of formula guards. Its
# stats are deliberately off-formula (the x1.35/x1.5 curve would be absurd
# at floor 50) and it respawns slowly so its trophy stays prestigious.
WARDEN_HP = 350
WARDEN_ATK = 28
WARDEN_GOLD = 150
WARDEN_RESPAWN_SECONDS = 600
PARTY_MAX_MEMBERS = 4
# Party invites unanswered after 5 minutes are stale (longer than any real
# accept delay, shorter than a session).
PARTY_INVITE_TTL_SECONDS = 300
# Leaving a party whose dungeon instance still exists stamps a re-entry
# delay on the leaver (#195.2): without it, leave (instance deleted) +
# re-enter mints a fresh Floor 1 on demand, evading dungeon scaling to
# farm the safest floor forever. A cleared floor has no live guards left,
# so the stamp cannot depend on them (#2170). 60s breaks the loop's cadence
# while a legit regroup barely notices it.
DUNGEON_REENTER_DELAY_SECONDS = 60
# Escalating re-entry delay (#335/#343): each consecutive dungeon death
# lengthens the next re-entry wait by this many seconds on top of the base
# DUNGEON_REENTER_DELAY_SECONDS. Clearing a floor resets the streak.
DUNGEON_REENTER_DELAY_GROWTH_SECONDS = 60
# Cap on the escalating re-entry delay (#351): the streak math above is
# unbounded, and long delays read as a soft ban rather than a breather.
# 600s keeps deep-streak waits punitive without deleting a session.
DUNGEON_REENTER_DELAY_MAX_SECONDS = 600
# Dungeon clear rewards (convergence tuning): delving is the best lategame
# income source on this map, so deep floors pay steeply. Death still stings
# (flat penalty + gold loss + XP loss are untouched) -- only the upside
# moves. Clear score scales 30/40/50 for floors 1/2/3 (was 20/25/30).
DUNGEON_CLEAR_BASE_PTS = 20
DUNGEON_CLEAR_PTS_PER_FLOOR = 15
DUNGEON_CLEAR_BASE_XP = 25
DUNGEON_CLEAR_XP_PER_FLOOR = 20

# Optional, default-off floor-content factory (#67). A plan built by
# ml.dungeon_generator is turned into a callable and installed here by an
# operator who wants generated floors. None keeps this generator unchanged.
# The Warden floor never consults it. See Dungeon._build_floor.
DUNGEON_FLOOR_FACTORY = None


def _register_dungeon_shard(iid):
    """Register an on-demand relic id; return whether it is a shard id."""
    if not isinstance(iid, str) or not iid.startswith("dungeon_shard_"):
        return False
    suffix = iid[len("dungeon_shard_") :]
    if not suffix.isdigit():
        return False
    depth = int(suffix)
    ITEM_DEFS.setdefault(
        iid,
        {
            "name": f"Dungeon Relic +{2 + depth * 4}",
            "type": "junk",
            "value": 3 + depth * 6,
        },
    )
    return True


def _sanitize_floor_params(builtin, override):
    """Merge a generator override into built-in params without unsafe values."""
    params = dict(builtin)
    if not isinstance(override, dict):
        return params
    for key, kind, low, high in (
        ("hp", int, 1, 100000),
        ("atk", int, 1, 100000),
        ("count", int, 1, 8),
        ("gold", int, 0, 100000),
        ("respawn_seconds", int, 1, 100000),
    ):
        if key not in override:
            continue
        try:
            value = kind(override[key])
        except (TypeError, ValueError):
            continue
        if low <= value <= high:
            params[key] = value
    loot = override.get("loot")
    if isinstance(loot, (list, tuple)) and loot:
        clean = []
        for iid in loot:
            item = str(iid)
            if item in ITEM_DEFS or _register_dungeon_shard(item):
                clean.append(item)
        if clean:
            params["loot"] = clean
    name = override.get("name")
    if isinstance(name, str) and name:
        params["name"] = name
    return params


# Defaults live in economy_rules; these globals stay the runtime source so
# server_config.json can override them.
TAX_RATE = economy_rules.TAX_RATE
# The 1g floor is load-bearing, not rounding slack: a measured 2h window had a
# median trade price of 4g, so 10% would round to 0 on ~87% of fills and the
# floor was the tax on 99.4% of them (21.9% realized vs 10% nominal). It stays
# because it is the whole of treasury income at this price scale; the realized
# rate is published next to the nominal one (market.tax_effective_pct) instead
# of pretending 10% is what the market pays.
TAX_MINIMUM = economy_rules.TAX_MINIMUM
# Treasury sink (#403). The soak ratcheted one way (+37k over 8h) because tax
# and fees were the only inflows and nothing spent them fast enough. The
# treasury is a budget with a working reserve, not a vault: every coin above
# the reserve is removed from circulation, so the balance converges to the
# reserve instead of climbing. Guild standing bounties spend the reserve, which
# is the outflow the reserve exists to fund.
TREASURY_RESERVE = 500.0

# Grand Exchange item sink (#156). The coffer takes a declared share of the
# market tax that the reserve sink would otherwise destroy, so it never draws
# on TREASURY_RESERVE, which funds bank interest and standing bounties.
GE_COFFER_VERSION = 1
GE_COFFER_TAX_SPLIT = 0.5
GE_COFFER_DAILY_QUOTA = 20
GE_COFFER_ITEM_QUOTA = 5
GE_SINK_ITEMS = frozenset(
    ("iron_plate", "serpentbrand", "relic_aegis", "wardens_blade")
)
GE_COFFER_BUYER = "<ge-coffer>"

# Bank vs purse (#153). The purse carries the death risk; the bank does not.
# Funding 0 pays interest only from available treasury gold, so the feature
# adds no faucet. Funding 1 mints, and stays opt-in for an operator who has
# measured the sink and wants an inflationary payout.
BANK_INTEREST_SECONDS = 21600
BANK_INTEREST_TRANCHE_SIZE = 10000
BANK_INTEREST_RATES = [2.0, 1.0, 0.5]
BANK_INTEREST_CAP = 500
BANK_INTEREST_SOURCE = 0
BANK_ROOMS = frozenset({"town_square", "market"})

# Player-market stall slots: each seller may hold this many open orders.
# Extra slots are bought with `market_expand` for gold (fee -> treasury):
# the n-th extra slot costs MARKET_SLOT_PRICE_BASE * 2**(n-1), so expanding
# is cheap early and a real late-game gold sink.
MARKET_ORDER_SLOTS_BASE = economy_rules.MARKET_ORDER_SLOTS_BASE
MARKET_SLOT_PRICE_BASE = economy_rules.MARKET_SLOT_PRICE_BASE
MARKET_SLOTS_MAX = economy_rules.MARKET_SLOTS_MAX
# Stale market listings: shelves, not storage. A day is generous for a live
# game and bounds forgotten listings. An expired ask or bid leaves the market
# and its property returns to the owner: pack or purse when online, item or
# gold bank when offline.
MARKET_ORDER_TTL_SECONDS = 86400
MARKET_TIME_SKEW_SECONDS = 300
# The broker fee and the sale tax are priced in floating point, so an
# unbounded price overflows before the gold check. Far above any real price.
MARKET_PRICE_MAX = 10**12
# Every coin store is an integer, but the ledger sums them into a float for its
# drift report. A persisted field past this bound is not a real balance (#2337),
# and the summed ledger saturates far below float range.
COIN_FIELD_MAX = 10**15
COIN_TOTAL_MAX = 10**30

# Starting purse for brand-new characters (#258): 0 starting gold plus
# unprovoked attrition forms a circular poverty trap (nothing affordable
# -> barehanded income only -> death drops strip trickles -> still broke).
# 10g breaks the trap -- cheapest market orders (2g) and merchant herbs
# (5g) become reachable -- while keeping the 15g sword gate earned.
# Granted once per score entry (see cmd_login), never topped up.
STARTING_GOLD = 10
# Login handle bound: longer (or control-char) names are rejected before
# get_score_entry()/log_command can mint SCORES keys from client input.
MAX_NAME_LEN = 24


def name_key(name):
    """Identity key for a player or guild name.

    NFKC folds lookalike spellings onto one form (fullwidth vs ASCII,
    decomposed vs composed, ligatures) and casefold folds case the way
    Unicode compares (sharp s to ss, final sigma to sigma) where lower()
    keeps them apart (#2343). The display name stays as typed.
    """
    return unicodedata.normalize("NFKC", str(name or "")).casefold()


def display_name(name):
    """The canonical spelling stored and shown for a name: NFC, stripped."""
    return unicodedata.normalize("NFC", str(name or "")).strip()


# Commission bounds (also overridable via server_config.json "commissions").
# XP is minted, not escrowed: 500 ~= 10x the richest quest payout (guard,
# 50 XP), so one bounty can never exceed ~an hour of top-end grinding; the
# poster's 10% coordination cut then stays <= 50 XP by construction (#189).
COMMISSION_MAX_XP = 500
# Gold is real escrow, but the loader trusts a persisted amount and a fill
# pays it out, so a corrupted row could mint an arbitrary purse (#2060).
# Same order as MARKET_PRICE_MAX, the other player-escrowed purse.
COMMISSION_DEFAULT_MAX_GOLD = 10**12
COMMISSION_MAX_GOLD = COMMISSION_DEFAULT_MAX_GOLD
# A persisted escrow can be larger than the current cap: an operator may
# raise the knob, post a bounty, then lower it. The schema maximum is the
# largest escrow a post could ever hold, so the loader refunds up to that
# instead of the shipped default (#2148, #2208).
COMMISSION_REFUND_MAX_GOLD = config_schema.field_spec(
    "server", "commissions", "COMMISSION_MAX_GOLD"
)["max"]
# Open bounties hold real escrow and are never pruned, so an unfillable
# bounty (required_kills:999999 against a 2000-entry kill log) locks its
# escrow forever and pollutes the list. 100 kills ~= a long grinding
# session; anything above is grief-shaped, not a real bounty.
COMMISSION_MAX_KILLS = 100
# Per-bounty progress is a display-only map keyed by hunter name and persisted
# with the bounty, so every matching kill by a new name grows it forever. The
# dashboard only shows the leader; keep the best-evidenced hunters like the
# trust table (#2236). Fill verification reads kill timestamps, not this map.
COMMISSION_PROGRESS_CAP = 64
# Max open bounties per poster: open listings hold real escrow and are
# never pruned, so without a cap one poster grows the table (and fragments
# escrow) without bound. Five is plenty -- post, fill-or-cancel, post again.
COMMISSION_MAX_OPEN_PER_POSTER = 5
# Distinct-filler history per poster is append-only; cap it, evicting the
# least-frequent pairs first (count-1 pairs pay full rate either way, so
# eviction is behavior-preserving where it matters).
COMMISSION_COLLAB_CAP = 200
# Terminal commissions older than this are pruned. Open bounties hold real
# escrow and are never pruned.
COMMISSION_TERMINAL_STATUSES = ("completed", "cancelled", "expired")
COMMISSION_TTL_SECONDS = 3600
# Freight contracts (#503): custody passes to the hauler at pickup, so the
# sender is discharged and can log off. The package drops where the hauler
# dies, like any carried item, and the deposit is what stops "accept and never
# run" from being the best move.
FREIGHT_VERSION = 1
FREIGHT_TTL_SECONDS = 7200
FREIGHT_DEPOSIT_PCT = 25
FREIGHT_MAX_OPEN_PER_POSTER = 3
FREIGHT_MAX_PACKAGE_UNITS = 6
FREIGHT_MAX_CONTRACTS = 300
FREIGHT_DELIVERED_RETENTION_SECONDS = 86400
FREIGHT_BONUS_DEFAULT_SECONDS = 1800
FREIGHT_TIME_SKEW_SECONDS = 300
FREIGHT_MAX_GOLD = 100000
# NPC stations trade with each other and post their own consignments. The
# goods are real items already lying at the origin station, so a station
# contract creates no items; only the fee is minted, on delivery, as payment
# for work done -- the same faucet quests use. Station freight never enters a
# player's escrow, so an expired one returns its goods and costs nobody.
FREIGHT_STATION_INTERVAL_SECONDS = 180
FREIGHT_STATION_ROOMS = (
    "market",
    "salt_docks",
    "chandlery",
    "artisan_row",
    "smithy",
    "tannery",
)
FREIGHT_STATION_MAX_OPEN = 4
FREIGHT_STATION_MAX_UNITS = 3
FREIGHT_STATION_FEE_PER_UNIT = 6
FREIGHT_STATION_FEE_MIN = 8

# --- Adventurers Guild hub (#337) -------------------------------------------
# Post/fill are presence-gated to GUILD_ROOM; list/cancel stay global.
GUILD_ROOM = "guild_hall"
GUILD_POSTER = "Adventurers Guild"
# Standing-bounty families posted from the tax treasury. Payouts are NET of
# expected death drain: each kill risks ~0.29 deaths (overnight measured)
# at ~6g average penalty, so per-kill payouts default >= 2g.
BOUNTY_OVERPOP_ENABLED = True
# None derives the ceiling from MOB_EXTRA_SPAWNS: a hostile template holds at
# most 1 + MOB_EXTRA_SPAWNS instances, so the old fixed 6 could never fire
# under the shipped config (#2413). An explicit int still overrides.
BOUNTY_OVERPOP_THRESHOLD = None
BOUNTY_OVERPOP_KILLS = 3
BOUNTY_OVERPOP_PAYOUT_GOLD = 8
BOUNTY_OVERPOP_PAYOUT_XP = 10
# A row with banked kills survives an empty species only while a hunter could
# still turn those kills in: past this window the log is stale, the row
# expires and the family can post again instead of stalling forever (#2465).
OVERPOP_PROGRESS_GRACE_S = 3600
BOUNTY_PRICESPIKE_ENABLED = True
BOUNTY_PRICESPIKE_MULT = 3.0  # best ask >= MULT x merchant price
BOUNTY_PRICESPIKE_KILLS = 3
BOUNTY_PRICESPIKE_PAYOUT_GOLD = 9
BOUNTY_PRICESPIKE_PAYOUT_XP = 12
BOUNTY_UNDELVED_ENABLED = True
BOUNTY_UNDELVED_KILLS = 2
BOUNTY_UNDELVED_PAYOUT_GOLD = 12
BOUNTY_UNDELVED_PAYOUT_XP = 15
STANDING_TICK_SECONDS = 60

# --- Player guilds (#588) ---------------------------------------------------
# Stays 1 even though the record gained `permissions`: the loader treats an
# unknown version as unreadable and refuses the whole file, so bumping would
# make a rolled-back server drop every guild instead of ignoring one key.
GUILD_VERSION = 1
GUILD_MAX_MEMBERS = 20
GUILD_MAX_GUILDS = 200
GUILD_AUDIT_CAP = 500
# The newest timestamp time.localtime can render on every platform (9999-12-31).
GUILD_AUDIT_TS_MAX = 253402300799.0
# Above this a JSON number stops being exact in a browser, so an audit seq
# beyond it is corrupt data rather than a real counter (#1402).
GUILD_AUDIT_SEQ_MAX = 2**53 - 1
GUILD_AUDIT_SHOW_DEFAULT = 10
GUILD_AUDIT_SHOW_MAX = 50
GUILD_INVITE_TTL_SECONDS = 300
GUILD_VAULT_ITEM_CAP = 64
GUILD_OFFICER_DAILY_GOLD = 100
GUILD_OFFICER_DAILY_ITEMS = 3
GUILD_NAME_MIN = 3
GUILD_NAME_MAX = MAX_NAME_LEN
GUILD_TOMBSTONE_CAP = 200
GUILD_TIME_SKEW_SECONDS = 300
GUILD_SAVE_SECONDS = 5.0

# --- Shared intel pool (#504) -----------------------------------------------
INTEL_VERSION = 1
INTEL_TTL_SECONDS = 21600
INTEL_MAX_ENTRIES = 4000
INTEL_MAX_PER_GUILD = 200
INTEL_MAX_PER_OBSERVER = 24
INTEL_COALESCE_SECONDS = 300
INTEL_LIVE_SECONDS = 60
INTEL_SAVE_SECONDS = 5.0
# Read-side bounds. The bucket edges at 300s and 1800s are labels, not caps:
# they say how much to trust a row, they never drop one.
INTEL_FRESH_SECONDS = 300
INTEL_RECENT_SECONDS = 1800
INTEL_QUERY_DEFAULT_N = 10
INTEL_QUERY_MAX_N = 50
INTEL_QUERY_DEFAULT_MAX_AGE = 1800
INTEL_QUERY_CACHE_MAX = 64

# Unverified claim channel (#627). Default-off: the verified intel store keeps
# its no-lies stance and the balance gate sees no new behavior. A claim costs
# gold so noise is not free, and it never grants a bonus to sender or reader.
CLAIMS_ENABLED = os.environ.get("TEXTMMO_CLAIMS", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
CLAIM_FILE = join(DATA_DIR, "claims.json")
CLAIM_VERSION = 1
TRUST_FILE = join(DATA_DIR, "trust.json")
TRUST_VERSION = 1
CLAIM_KINDS = ("route", "price", "loot")
CLAIM_KIND_HINT = "Claim kinds: route, price, loot."
CLAIM_NO_GUILD = "You are not in a guild. Join one to share claims."
CLAIM_SEND_FEE_PCT = 5.0
# The sunk fee is priced in floating point by _broker_fee, so an unbounded
# worth can overflow before the gold check. Cap it to the claim channel.
CLAIM_SEND_WORTH_MAX = 10**12
CLAIM_TTL_SECONDS = 21600
CLAIM_MAX_ENTRIES = 2000
# One claim is a sentence, not a payload: the entry cap alone would let 2000
# rows hold gigabytes, and every send rewrites the file (#1806).
CLAIM_VALUE_MAX = 200
CLAIM_SUBJECT_MAX = 64
CLAIM_QUERY_DEFAULT_N = 10
CLAIM_QUERY_MAX_N = 50
# Private RNG: enabling claims must not shift the global world stream (#627).
CLAIM_SEED_SALT = 0xA27
# Breeding likewise keeps its own stream (#1290). A breed must also replay from
# its parents after a restart, so its seed is a digest of this salt and the
# parent data instead of a single process-wide sequence.
BREED_SEED_SALT = 0xBEEF

XP_BASE = 100
XP_GROWTH = 1.5
LEVEL_HP_PER_LEVEL = 5
LEVEL_ATK_PER_LEVEL = 1

# ---------------------------------------------------------------------------
# Optional config file: server_config.json overrides any of the above
# constants.  Delete a key (or the whole file) to fall back to the default.
# ---------------------------------------------------------------------------
_FROZEN = bool(getattr(sys, "frozen", False))


def _config_beside_code():
    """True only for a source checkout, where src/ is the config home.

    A wheel install sits in site-packages, which pip replaces on upgrade, and
    a frozen bundle re-extracts on every start: neither is a destination for
    an edit (#2110).
    """
    if _FROZEN:
        return False
    root = root_paths.repo_root()
    if not os.path.isfile(join(root, "pyproject.toml")):
        return False
    return os.path.normcase(abspath(__file__)) == os.path.normcase(
        abspath(join(root, "src", "server.py"))
    )


def _config_file(relative):
    """The config path this process reads and the editor writes.

    Only a source checkout keeps the config beside the code. A frozen bundle
    re-extracts into a new directory on every start, and a wheel install is
    replaced by the next pip upgrade, so both ship a template: edits go to
    the persistent data dir (the runtime hook sets it for a bundle), seeded
    from the template on first run.
    """
    bundled = join(dirname(abspath(__file__)), relative)
    if _config_beside_code():
        return bundled
    persistent = join(DATA_DIR, relative)
    if not os.path.exists(persistent) and os.path.isfile(bundled):
        # Seed once. A unique temp name keeps concurrent first imports (the
        # training farm starts children) from replacing each other's file, and
        # a lost race is fine because the winner wrote the same bytes.
        tmp = f"{persistent}.{os.getpid()}.tmp"
        try:
            os.makedirs(dirname(persistent), exist_ok=True)
            with open(bundled, "rb") as source, open(tmp, "wb") as target:
                target.write(source.read())
                target.flush()
                os.fsync(target.fileno())
            os.replace(tmp, persistent)
            durable_state.fsync_dir(dirname(persistent))
        except OSError as exc:
            # A read-only data dir still starts on defaults; the editor then
            # reports the write failure instead of the package being edited.
            try:
                os.remove(tmp)
            except OSError:
                pass
            if not os.path.exists(persistent):
                print(
                    f"Warning: could not seed {persistent} ({exc}); "
                    "using code defaults"
                )
    return persistent


CONFIG_FILE = _config_file("server_config.json")


def _apply_config(required=False):
    """Load server_config.json and override schema-backed global constants.

    The 1.0 contract is strict: a malformed file, an unknown key, a misplaced
    key or an out-of-range value raises config_schema.ConfigError instead of
    warning and running on the default. The token gate is TEXTMMO_REQUIRE_TOKEN
    only; the old AUTH_TOKEN_REQUIRED file key is retired.

    The implicit default file stays optional; an explicit --config must exist
    (#1696), or a typo would silently start the server on the defaults.
    """
    if not os.path.isfile(CONFIG_FILE):
        if required:
            raise config_schema.ConfigError(f"{CONFIG_FILE}: file not found")
        return
    try:
        with open(CONFIG_FILE, encoding="utf-8") as f:
            cfg = json.load(f)
    except (ValueError, RecursionError, OSError, UnicodeDecodeError) as e:
        # json.load raises plain ValueError for an integer literal past the
        # digit limit and RecursionError for deep nesting, not only
        # JSONDecodeError (#2105).
        raise config_schema.ConfigError(
            f"{os.path.basename(CONFIG_FILE)}: could not load ({e})"
        ) from e
    g = globals()
    # Materialize first: a file that fails halfway must not leave the
    # process with half of its overrides applied.
    label = os.path.basename(CONFIG_FILE)
    resolved = {}
    for entry, value in list(config_schema.entries("server", cfg, label)):
        if entry.name not in g:
            raise config_schema.ConfigError(
                f"{os.path.basename(CONFIG_FILE)}: {entry.name} is in the "
                f"schema but not a server global"
            )
        # The knob's bounds are the loader's bounds too: an arbitrary
        # global used to accept any coercible value, so a hand-edited
        # zero room cap could lock out every login (#981).
        resolved[entry.name] = entry.coerce(value, g[entry.name])
    # Each knob of a pair is in bounds alone, so only a cross check catches
    # a pair that makes every value invalid (#2359).
    name_min = resolved.get("GUILD_NAME_MIN", g["GUILD_NAME_MIN"])
    name_max = resolved.get("GUILD_NAME_MAX", g["GUILD_NAME_MAX"])
    if name_min > name_max:
        raise config_schema.ConfigError(
            f"{label}: GUILD_NAME_MIN ({name_min}) must not exceed "
            f"GUILD_NAME_MAX ({name_max})"
        )
    for name, value in resolved.items():
        g[name] = value
    print(f"Config loaded from {os.path.basename(CONFIG_FILE)}")


def _apply_config_or_exit(required=False):
    try:
        _apply_config(required=required)
    except config_schema.ConfigError as exc:
        print(f"Could not start server: {exc}")
        raise SystemExit(2) from None


def _argv_config_path(argv):
    """The --config value from raw argv, before the real parser runs.

    Applied at the module bottom, before any state loader validates persisted
    rows, so a cap raised only on the command line still covers them (#1560).
    A throwaway parser matches argparse's own spellings: --config path,
    --config=path, abbreviations, and the last occurrence winning.
    """
    import argparse

    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config")
    known, _ = probe.parse_known_args(argv)
    return known.config


def _argv_mode_config_path(argv):
    """The --mode-config value from raw argv, for --migrate-config."""
    import argparse

    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--mode-config")
    known, _ = probe.parse_known_args(argv)
    return known.mode_config


# NOTE: _apply_config() is CALLED once at the bottom of the module (after
# QUESTS), not here: every overridable global must exist before the single
# apply pass, or whole config sections silently miss (#251).

GM_BUFF_COST_PER_MINUTE = economy_rules.GM_BUFF_COST_PER_MINUTE
GM_BOSS_COST_PER_STRENGTH = economy_rules.GM_BOSS_COST_PER_STRENGTH
GM_BUFF_MULT = economy_rules.GM_BUFF_MULT
GM_ANNOUNCE_COST = economy_rules.GM_ANNOUNCE_COST
GM_HEAL_COST_PER_HP = economy_rules.GM_HEAL_COST_PER_HP
GM_TELEPORT_COST = economy_rules.GM_TELEPORT_COST
GM_SLAY_COST_PER_HP = economy_rules.GM_SLAY_COST_PER_HP
GM_SLAY_MIN_COST = economy_rules.GM_SLAY_MIN_COST
GM_CMD_COOLDOWN_SECONDS = 1.0


def xp_to_next(level):
    return round(XP_BASE * XP_GROWTH ** (level - 1))


def total_xp_to_level(level):
    """Cumulative XP required to reach a level (exclusive of progress within it).

    Sum of the rounded per-level thresholds, matching exactly the thresholds
    award_xp() enforces when it levels a character up. Using the closed form
    here drifts from that sum (e.g. level 5: 812.5 vs 813) and would make
    de-leveling disagree with leveling."""
    if level <= 1:
        return 0.0
    return float(sum(xp_to_next(i) for i in range(1, level)))


def total_xp(entry):
    """A character's total accumulated XP (level progress plus current bar)."""
    return total_xp_to_level(entry.get("level", 1)) + entry.get("xp", 0.0)


def apply_xp_loss(entry, pct):
    """Remove pct% of total XP, recomputing level/xp/xp_to_next downward.

    Returns the list of levels dropped (empty when nothing was lost)."""
    before = total_xp(entry)
    if before <= 0 or pct <= 0:
        return []
    lost = before * pct / 100.0
    new_total = max(0.0, before - lost)
    levels_lost = []
    while entry["level"] > 1 and new_total < total_xp_to_level(entry["level"]) - 1e-9:
        entry["level"] -= 1
        levels_lost.append(entry["level"])
    entry["xp"] = max(0.0, new_total - total_xp_to_level(entry["level"]))
    entry["xp_to_next"] = xp_to_next(entry["level"])
    mark_scores_dirty()
    return levels_lost


# ---------------------------------------------------------------------------
# World data
# ---------------------------------------------------------------------------

with open(WORLD_FILE, encoding="utf-8") as f:
    WORLD = json.load(f)

ROOMS = WORLD["rooms"]
ITEM_DEFS = WORLD["items"]
START_ROOM = WORLD["start_room"]

# Archetype defaults (#536) live here, not in world.json, so an absent key is
# baseline and world data cannot move a default by accident. A template names
# a preset with `archetype`; npc_archetypes carries only sparse overrides.
NPC_ARCHETYPE_DEFAULTS = {
    "archetype": None,
    "aggro_radius": 0,
    "leash_radius": 0,
    "leash_heal": True,
    "flee_below_pct": 0,
    "flee_to": None,
    "patrol": [],
    "pack": 0,
    "retaliate_only": False,
    "prefer": "random",
}

NPC_STATES = ("IDLE", "AGGRO", "CHASING", "LEASHING", "FLEEING")

# Owner ruling (#536 design section 14.3): one global flee cap, not a
# per-archetype table, so a stray 90 in world data cannot make a mob run at
# nearly full health. Clamped on read.
NPC_FLEE_PCT_CAP = 35

# A hostile may never enter one of these unless it is that mob's own
# spawn_room (section 14.4 is spawn-aware). Rooms where a mob already stands
# are never a violation and nothing here evicts them.
NPC_SHELTER_ROOMS = frozenset(
    rid for rid, room in ROOMS.items() if room.get("shelter") or rid == START_ROOM
)


def _npc_archetype(npc):
    """Resolved archetype fields: defaults, then the preset, then the npc.

    npcs copy their template, so a template key reaches the live npc and wins
    over its preset. The flee cap is applied last on every read.
    """
    cfg = dict(NPC_ARCHETYPE_DEFAULTS)
    preset = WORLD.get("npc_archetypes", {}).get(npc.get("archetype"))
    if preset:
        cfg.update(preset)
    cfg.update({key: npc[key] for key in NPC_ARCHETYPE_DEFAULTS if key in npc})
    try:
        pct = int(cfg.get("flee_below_pct") or 0)
    except (TypeError, ValueError):
        pct = 0
    cfg["flee_below_pct"] = max(0, min(NPC_FLEE_PCT_CAP, pct))
    return cfg


# The dungeon entrance is a dynamic exit on the graveyard (the ML env rebuilds
# its action space from these rooms on import, so it sees "enter" too).
ROOMS[DUNGEON_ENTRANCE_ROOM].setdefault("exits", {}).setdefault(
    DUNGEON_ENTRANCE_DIR, "dungeon_entrance"
)

# Ground piles grow without bound on a long-lived server (#975). Persistent
# rooms keep only the newest GROUND_ITEM_CAP drops; tracked drops older than
# GROUND_ITEM_TTL_SECONDS lose their slot, with their item value left on the
# floor as gold. Dungeon floors die with their instance and need no sweep.
GROUND_ITEM_CAP = 200
GROUND_ITEM_TTL_SECONDS = 6 * 3600
# A floor gold pile is one integer, but its amount still has no ceiling:
# overflow goes to the GM bank rather than growing the broadcast forever.
GROUND_GOLD_CAP = 100000

# room_id -> list of item ids currently lying on the ground (static rooms)
room_items = {rid: list(WORLD.get("room_items", {}).get(rid, [])) for rid in ROOMS}
# room_id -> {item id: [drop times]}, one stamp per unit on the ground.
ground_added_at = {rid: {} for rid in ROOMS}
# room_id -> [bool], one marker per ground unit at that index. Dungeon floors
# share the index space with their instanced items list.
ground_gathered = {rid: [] for rid in ROOMS}

# Loose gold lying on the ground (death drops), room_id -> amount. Dungeon
# rooms default to 0 via .get and vanish with their instance if destroyed.
room_gold = {rid: 0 for rid in ROOMS}

# Gathering nodes have their own respawn timers and do not share ground loot
# state. This keeps safe harvesting independent from NPC respawns. They tick
# on the same npc_ai_loop as NPC enemies (NPC_TICK_SECONDS), so nodes respawn
# about as fast as npc enemies.
gather_nodes = {
    node_id: {**node, "id": node_id, "available": True, "respawn_at": None}
    for node_id, node in WORLD.get("gather_nodes", {}).items()
}

# Room index over `npcs`, ordered by creation so room views and snapshots keep
# the same roster order as a filtered scan of npcs.values().
_npcs_by_room = {}
_npc_room_orders = {}
_npc_index_seq = 0
_npc_index_source = None


def _npc_index_insert(npc):
    global _npc_index_seq
    global _npc_index_source
    room = npc.get("room")
    if room is None:
        return
    key = id(npc)
    order = _npc_room_orders.get(key)
    if order is None:
        order = _npc_index_seq
        _npc_index_seq += 1
        _npc_room_orders[key] = order
    orders, rows = _npcs_by_room.setdefault(room, ([], []))
    pos = bisect.bisect_left(orders, order)
    orders.insert(pos, order)
    rows.insert(pos, npc)
    _npc_index_source = (id(npcs), len(npcs))


def _npc_index_remove(npc, room=None):
    global _npc_index_source
    room = npc.get("room") if room is None else room
    if room is None:
        return
    entry = _npcs_by_room.get(room)
    if entry is None:
        return
    orders, rows = entry
    order = _npc_room_orders.get(id(npc))
    if order is None:
        return
    pos = bisect.bisect_left(orders, order)
    while pos < len(rows) and orders[pos] == order and rows[pos] is not npc:
        pos += 1
    if pos < len(rows) and rows[pos] is npc:
        del orders[pos]
        del rows[pos]
    if not orders:
        del _npcs_by_room[room]
    _npc_index_source = (id(npcs), len(npcs))


def _npc_index_move(npc, origin, dest):
    if origin == dest:
        return
    _npc_index_remove(npc, origin)
    npc["room"] = dest
    _npc_index_insert(npc)


def _npc_index_rebuild():
    global _npc_index_seq
    global _npc_index_source
    _npcs_by_room.clear()
    _npc_room_orders.clear()
    _npc_index_seq = 0
    for npc in npcs.values():
        _npc_index_insert(npc)
    _npc_index_source = (id(npcs), len(npcs))


def _npc_index_sync():
    if (id(npcs), len(npcs)) != _npc_index_source:
        _npc_index_rebuild()


class _NPCIndex(dict):
    """NPC store that keeps the room index current on insert and removal."""

    def __setitem__(self, key, value):
        old = self.get(key)
        if old is not None:
            _npc_index_remove(old)
        super().__setitem__(key, value)
        _npc_index_insert(value)

    def __delitem__(self, key):
        old = self.get(key)
        super().__delitem__(key)
        if old is not None:
            _npc_index_remove(old)

    def pop(self, key, *default):
        old = self.get(key)
        result = super().pop(key, *default)
        if old is not None:
            _npc_index_remove(old)
        return result

    def clear(self):
        for old in self.values():
            _npc_index_remove(old)
        super().clear()

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value


# npc_id -> live npc state (mutable copy of the template)
npcs = _NPCIndex()
for nid, tmpl in WORLD["npcs"].items():
    npcs[nid] = {
        **tmpl,
        "id": nid,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
        "state": "IDLE",
        "spawn_room": tmpl["room"],
        "target": None,
    }

COMPANIONS = WORLD.get("companions", {})

# Deed each species consumes on adoption: (item id, refusal wording, species label).
COMPANION_ADOPT_DEEDS = {
    "wolf": ("wolf_pup", "a wolf pup", "wolf"),
    "mule": ("mule_deed", "a mule deed", "pack mule"),
    "sheep": ("sheep_deed", "a sheep deed", "sheep"),
}

COMPANION_ITEMS = frozenset(iid for iid, _, _ in COMPANION_ADOPT_DEEDS.values())

# Lifetime acquisition counters (#589). Process globals, never SCORES: the
# score file survives a restart, and these must reset with the world.
ACQUISITION_STATS = {
    "sources": {
        name: {"earned": 0, "attempts": 0, "first_earn_at": None}
        for name in ("boss", "craft", "shop", "adopt")
    },
    "adoptions": {"earned": 0, "gm": 0},
}

ACQUISITION_NOT_IN_BUILD = {
    "quest": "no quest rewards a companion deed (world.json item table)"
}

# Lifetime NPC AI v2 counters (#589). Process globals like ACQUISITION_STATS:
# they reset with the world and never touch SCORES. `since` is the epoch of the
# first event (or the first measured combat tick), so a mid-run server restart
# cannot silently clamp deltas to zero.
NPC_AI_STATS = {
    "since": 0.0,
    "aggro_acquired": 0,
    "target_switched": 0,
    "target_cleared": 0,
    "leash_broken": 0,
    "flee_started": 0,
    "flee_succeeded": 0,
    "time_in_combat_s": 0.0,
}

# The events the #536 state machine may emit, minus the ones this spec does not
# count: "leash_returned" fires when a leash walk reaches home but is not one of
# the #589 counters, so it is intentionally dropped here.
NPC_AI_EVENT_KEYS = frozenset(
    (
        "aggro_acquired",
        "target_switched",
        "target_cleared",
        "leash_broken",
        "flee_started",
        "flee_succeeded",
    )
)


def _npc_ai_note(event):
    if event in NPC_AI_EVENT_KEYS:
        if NPC_AI_STATS["since"] == 0.0:
            NPC_AI_STATS["since"] = time.time()
        NPC_AI_STATS[event] += 1


def _npc_ai_engaged_time(npcs, elapsed):
    """Player-facing combat seconds for one inter-tick window, elapsed * engaged.

    Only npcs whose state machine is actively fighting (AGGRO or CHASING)
    contribute, so the measure tracks real fight activity rather than roam or
    leash-walk time; dead npcs are skipped. Accrues into the stats directly;
    the tick loop calls this for each window and reads nothing back.
    """
    if elapsed <= 0:
        return 0.0
    engaged = sum(
        1
        for npc in npcs
        if npc.get("alive") and npc.get("state") in ("AGGRO", "CHASING")
    )
    if not engaged:
        return 0.0
    if NPC_AI_STATS["since"] == 0.0:
        NPC_AI_STATS["since"] = time.time()
    NPC_AI_STATS["time_in_combat_s"] += engaged * elapsed
    return engaged * elapsed


def _npc_ai_snapshot():
    stats = dict(NPC_AI_STATS)
    stats["time_in_combat_s"] = round(stats["time_in_combat_s"], 3)
    return stats


# Ambient NPC expression (#320). Flavor only: no state, loot, progress or
# protocol change. Counters are process globals like NPC_AI_STATS, so a restart
# clears them and SCORES never sees them. The cap is derived from the outbound
# queue so one tick cannot bury a client in chat.
NPC_BARK_PREFIX = "[ambient] "
NPC_BARK_MAX_PER_TICK = max(1, OUTBOUND_QUEUE_MAX // 8)
NPC_BARK_COOLDOWN_S = 12.0
# Dungeon guard ids carry an instance number, so the cooldown map would grow
# with every run if it never dropped old ids.
NPC_BARK_TRACK_CAP = 512
NPC_VOICE_DEFAULT = {"temper": "even", "edge": "hush"}
NPC_VOICES = WORLD.get("npc_voice", {})
NPC_BARK_STATS = {
    "emitted": 0,
    "phase": 0,
    "by_state": {state: 0 for state in NPC_STATES},
    "by_voice": {},
}
_NPC_BARK_LAST = {}
# The message event is additive. Generated text must never satisfy a branch in
# ml_env.py's message handler (commissions, guild invite/founding, vault).
_BARK_RESERVED = (
    "Open commissions",
    "No open commissions",
    " invites you to join ",
    "Guild ",
    " founded.",
    "You join ",
    "You leave ",
    " is disbanded.",
    " is dissolved.",
    " removes you from ",
    " vault: ",
    " The vault holds ",
)
_BARK_MOTIFS = {
    "IDLE": ("linger", "listen", "drift"),
    "AGGRO": ("bristle", "brace", "snarl"),
    "CHASING": ("press", "pursue", "surge"),
    "LEASHING": ("relent", "turn", "withdraw"),
    "FLEEING": ("scatter", "retreat", "bolt"),
}
_BARK_TEMPER = {
    "even": ("softly", "slowly", "quietly"),
    "low": ("gravely", "roughly", "lowly"),
    "clipped": ("briefly", "sharply", "dryly"),
    "brisk": ("quickly", "keenly", "lightly"),
}
_BARK_EDGE = {
    "hush": ("hmm", "ah", "shh"),
    "hiss": ("sss", "tsk", "hah"),
    "click": ("tik", "kak", "hk"),
    "gasp": ("ha", "eh", "oh"),
}
_BARK_JOINS = (", ", " ", "... ")
_BARK_AROUSAL = {"IDLE": 0, "LEASHING": 1, "AGGRO": 2, "CHASING": 3, "FLEEING": 2}


def _npc_voice(npc):
    voice = dict(NPC_VOICE_DEFAULT)
    preset = NPC_VOICES.get(npc.get("archetype"))
    if isinstance(preset, dict):
        voice.update(preset)
    own = npc.get("voice")
    if isinstance(own, dict):
        voice.update(own)
    return voice


def _bark_seed(npc, phase):
    key = f"{npc.get('id', '?')}:{phase}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def _bark_inflect(word, arousal):
    if arousal >= 3:
        return word[:-1] + "ing" if word.endswith("e") else word + "ing"
    if arousal == 2:
        return word if word.endswith("s") else word + "s"
    return word


def _npc_bark(npc, phase):
    """Compose one short bark from live state and per-entity voice traits."""
    state = npc.get("state") if npc.get("state") in NPC_STATES else "IDLE"
    try:
        ratio = float(npc.get("hp", 1)) / max(1.0, float(npc.get("max_hp", 1)))
    except (TypeError, ValueError):
        ratio = 1.0
    arousal = min(3, _BARK_AROUSAL[state] + (1 if ratio < 0.35 else 0))
    rng = random.Random(_bark_seed(npc, phase))
    voice = _npc_voice(npc)
    temper = str(voice.get("temper", "even"))
    edge = str(voice.get("edge", "hush"))
    word = _bark_inflect(rng.choice(_BARK_MOTIFS[state]), arousal)
    tone = rng.choice(_BARK_TEMPER.get(temper, _BARK_TEMPER["even"]))
    particle = rng.choice(_BARK_EDGE.get(edge, _BARK_EDGE["hush"]))
    parts = (str(npc.get("name") or "Something"), word, tone, particle)
    text = NPC_BARK_PREFIX + rng.choice(_BARK_JOINS).join(parts) + "."
    if any(reserved in text for reserved in _BARK_RESERVED):
        return NPC_BARK_PREFIX + "hmm."
    return text


def _note_npc_bark(npc):
    NPC_BARK_STATS["emitted"] += 1
    state = npc.get("state") if npc.get("state") in NPC_STATES else "IDLE"
    NPC_BARK_STATS["by_state"][state] += 1
    temper = str(_npc_voice(npc).get("temper", "even"))
    by_voice = NPC_BARK_STATS["by_voice"]
    by_voice[temper] = by_voice.get(temper, 0) + 1


def _npc_bark_due(npc_id, now):
    last = _NPC_BARK_LAST.get(npc_id)
    if last is not None:
        if now - last < NPC_BARK_COOLDOWN_S:
            return False
    elif len(_NPC_BARK_LAST) >= NPC_BARK_TRACK_CAP:
        stale = [
            key
            for key, stamp in _NPC_BARK_LAST.items()
            if now - stamp >= NPC_BARK_COOLDOWN_S
        ]
        if not stale:
            return False
        for key in stale:
            del _NPC_BARK_LAST[key]
    _NPC_BARK_LAST[npc_id] = now
    return True


async def _emit_npc_ambient(now):
    """At most NPC_BARK_MAX_PER_TICK additive messages in one world tick."""
    emitted = 0
    occupied = {}
    for npc in list(all_npcs()):
        if emitted >= NPC_BARK_MAX_PER_TICK:
            break
        room = npc["room"]
        has_players = occupied.get(room)
        if has_players is None:
            has_players = bool(players_in_room(room))
            occupied[room] = has_players
        if not npc.get("alive", False) or not has_players:
            continue
        if not _npc_bark_due(npc["id"], now):
            continue
        NPC_BARK_STATS["phase"] += 1
        text = _npc_bark(npc, NPC_BARK_STATS["phase"])
        await broadcast_room(npc["room"], {"type": "message", "text": text})
        _note_npc_bark(npc)
        emitted += 1
    return emitted


def _note_acquisition(source, earned=False, attempts=0):
    stats = ACQUISITION_STATS["sources"][source]
    stats["attempts"] += attempts
    if earned:
        stats["earned"] += 1
        if stats["first_earn_at"] is None:
            stats["first_earn_at"] = time.time()


def _sync_extra_spawns():
    """Rebuild hostile extra-spawn instances from MOB_EXTRA_SPAWNS.

    Called after every _apply_config() pass (module bottom + --config
    re-apply): without this, an operator MOB_EXTRA_SPAWNS value would
    silently miss because npcs builds at import before the config pass.
    Startup-only: never call mid-game (it drops live extra instances).
    """
    for xid in [nid for nid in npcs if "__x" in nid]:
        del npcs[xid]
    want = max(0, int(MOB_EXTRA_SPAWNS))
    if want > 0:
        for nid, tmpl in WORLD["npcs"].items():
            if tmpl.get("hostile") and ROOMS.get(tmpl.get("room"), {}).get("wild"):
                for i in range(1, want + 1):
                    xid = f"{nid}__x{i}"
                    npcs[xid] = {
                        **tmpl,
                        "id": xid,
                        "alive": True,
                        "respawn_at": None,
                        "contributors": {},
                        "state": "IDLE",
                        "spawn_room": tmpl["room"],
                        "target": None,
                    }
    _npc_index_rebuild()


RECIPES = WORLD.get("recipes", {})

# Combat-only crafting inputs. They never come from a gather node, so a
# character that never fights cannot supply endgame recipes from safe rooms.
FIGHTER_MATERIALS = frozenset(
    {
        "rat_tail",
        "wolf_pelt",
        "treant_bark",
        "troll_hide",
        "ectoplasm",
        "serpent_scale",
        "warden_trophy",
        "glacier_core",
        "abyssal_heart",
    }
)

# Tier 1 keeps the old flat reward of 8. Higher tiers pay for their larger
# material cost, and a recipe pays a bonus the first time a character makes it.
CRAFT_SCORE_BASE = 4
CRAFT_SCORE_PER_TIER = 4
CRAFT_DISCOVERY_BONUS = 10
CRAFT_MAX_TIER = 6


def _iname(iid):
    """Display name for an item id, raw id fallback.

    Canonical unregistered-id-safe resolver: dynamic ids (e.g.
    dungeon_shard_N) can precede their ITEM_DEFS registration, so view
    builders must use this instead of direct ITEM_DEFS[iid]["name"]
    indexing, which raises KeyError."""
    return ITEM_DEFS.get(iid, {}).get("name", iid)


# Dashboard recipe browser view: static, precomputed once (additive
# snapshot key, read-only). Names resolved here so the client needs no
# item-def lookup table.
RECIPE_VIEWS = [
    {
        "id": rid,
        "result": _iname(rec.get("result", rid)),
        "result_qty": rec.get("output_qty", 1),
        "inputs": [
            {"item": _iname(iid), "qty": qty}
            for iid, qty in (rec.get("inputs") or {}).items()
        ],
        "tier": rec.get("tier", 0),
        "category": rec.get("category", ""),
    }
    for rid, rec in RECIPES.items()
]


def validate_world(data):
    """Check world.json cross-references; return a list of error strings.

    Bad node/NPC/recipe references used to surface as confusing room-wide
    runtime errors. Fail fast at startup instead, so broken data is fixed
    where it lives rather than debugged from player symptoms.
    """

    errors = []
    rooms = data.get("rooms") or {}
    items = data.get("items") or {}

    def _known_item(iid):
        # Dungeon shards register on demand when their floor is first built
        # (ITEM_DEFS.setdefault in _build_floor), so dungeon_shard_{n} ids
        # are valid before floor n exists.
        return iid in items or (
            isinstance(iid, str)
            and iid.startswith("dungeon_shard_")
            and iid[len("dungeon_shard_") :].isdigit()
        )

    if not rooms:
        return ["no rooms defined"]
    start = data.get("start_room")
    if start not in rooms:
        errors.append(f"start_room {start!r} is not a room")
    regions = data.get("regions")
    if regions is None:
        regions = {}
    elif not isinstance(regions, dict):
        errors.append("regions must be an object")
        regions = {}
    for key, label in regions.items():
        if not isinstance(key, str) or not key:
            errors.append(f"region {key!r} needs a string id")
            continue
        if not isinstance(label, str) or not label:
            errors.append(f"region {key!r} needs a display name")
    territory = data.get("territory")
    if territory is None:
        territory = {}
    elif not isinstance(territory, dict):
        errors.append("territory must be an object")
        territory = {}
    radius = territory.get("density_radius", 2)
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 1:
        errors.append("territory density_radius must be a positive integer")
    for rid, room in rooms.items():
        if "region" in room:
            region = room["region"]
            if not isinstance(region, str) or not region:
                errors.append(f"room {rid!r} has invalid region {region!r}")
            elif regions and region not in regions:
                errors.append(f"room {rid!r} has unknown region {region!r}")
        if "density" in room:
            density = room["density"]
            if isinstance(density, bool) or not isinstance(density, int) or density < 1:
                errors.append(f"room {rid!r} has invalid density {density!r}")
        for direction, dest in (room.get("exits") or {}).items():
            if dest not in rooms and dest != "dungeon_entrance":
                errors.append(
                    f"room {rid!r} exit {direction!r} points at unknown room {dest!r}"
                )
    for rid, ids in (data.get("room_items") or {}).items():
        if rid not in rooms:
            errors.append(f"room_items for unknown room {rid!r}")
        for iid in ids or []:
            if not _known_item(iid):
                errors.append(f"room {rid!r} holds unknown item {iid!r}")
            elif iid in FIGHTER_MATERIALS:
                errors.append(f"room {rid!r} holds fighter-only item {iid!r}")
    for nid, node in (data.get("gather_nodes") or {}).items():
        if node.get("room") not in rooms:
            errors.append(
                f"gather node {nid!r} sits in unknown room {node.get('room')!r}"
            )
        if not _known_item(node.get("item")):
            errors.append(
                f"gather node {nid!r} yields unknown item {node.get('item')!r}"
            )
        elif node.get("item") in FIGHTER_MATERIALS:
            errors.append(
                f"gather node {nid!r} yields fighter-only item {node.get('item')!r}"
            )
    for nid, npc in (data.get("npcs") or {}).items():
        if npc.get("room") not in rooms:
            errors.append(f"npc {nid!r} sits in unknown room {npc.get('room')!r}")
    for cid, spec in (data.get("companions") or {}).items():
        if not isinstance(spec, dict):
            errors.append(f"companion {cid!r} must be an object")
            continue
        for key in (
            "name",
            "base_hp",
            "base_attack",
            "base_defense",
            "hp_per_level",
            "attack_per_level",
            "defense_per_level",
            "passive",
            "acquisition",
        ):
            if key not in spec:
                errors.append(f"companion {cid!r} missing {key!r}")
    for rname, rec in (data.get("recipes") or {}).items():
        rec = rec if isinstance(rec, dict) else {}
        if not _known_item(rec.get("result")):
            errors.append(
                f"recipe {rname!r} produces unknown item {rec.get('result')!r}"
            )
        for iid in rec.get("inputs") or {}:
            if not _known_item(iid):
                errors.append(f"recipe {rname!r} needs unknown item {iid!r}")
    return errors


_WORLD_ERRORS = validate_world(WORLD)
if _WORLD_ERRORS:
    print("world.json failed validation:")
    for _e in _WORLD_ERRORS:
        print(f"  - {_e}")
    sys.exit(
        f"Refusing to start with invalid world data ({len(_WORLD_ERRORS)} errors)."
    )

_id_counter = itertools.count(1)

# ---------------------------------------------------------------------------
# Parties + instanced dungeons + commissions
# ---------------------------------------------------------------------------


@dataclass
class DungeonFloor:
    guards: list = field(default_factory=list)
    items: list = field(default_factory=list)
    cleared: bool = False
    # Lower-cased names that damaged guards on this floor. Fed by every
    # dungeon kill before its per-NPC dict is wiped, so floor-clear credit
    # (and delver progress) can require contribution (#195.3).
    contributors: set = field(default_factory=set)
    # Clear rewards (floors counter, score, XP, clear log) fire once per
    # floor instance: guard respawns re-arm `cleared` for the exits, but
    # must not re-mint rewards (#373).
    clear_rewarded: bool = False


class Dungeon:
    """One private staircase owned by a party, capped at DUNGEON_MAX_FLOOR
    (the stairs crumble below). Floors are built lazily the first time
    anyone walks onto them."""

    def __init__(self, party_id):
        self.id = next(_id_counter)
        self.party_id = party_id
        self.floors = {}

    def room_id(self, floor_no):
        return f"d_{self.id}_f{floor_no}"

    def floor(self, floor_no):
        floor_no = min(floor_no, DUNGEON_MAX_FLOOR)
        if floor_no not in self.floors:
            self.floors[floor_no] = self._build_floor(floor_no)
        return self.floors[floor_no]

    def _build_floor(self, floor_no):
        f = DungeonFloor()
        n = floor_no
        room_id = self.room_id(n)
        if n >= DUNGEON_MAX_FLOOR:
            # The last floor belongs to the Warden: a single fixed boss whose
            # trophy is crafted into the Warden's Blade (fixed damage, never
            # scaling). No formula guards and no scaling relics down here.
            f.guards.append(
                {
                    "id": f"dg_{self.id}_{n}_warden",
                    "name": "The Warden of the Deep",
                    "room": room_id,
                    "hp": WARDEN_HP,
                    "max_hp": WARDEN_HP,
                    "attack": WARDEN_ATK,
                    "hostile": True,
                    "behavior": "idle",
                    "loot": ["warden_trophy"],
                    "gold": WARDEN_GOLD,
                    "respawn_seconds": WARDEN_RESPAWN_SECONDS,
                    "alive": True,
                    "respawn_at": None,
                    "contributors": {},
                    "state": "IDLE",
                    "spawn_room": room_id,
                    "target": None,
                    "dungeon_id": self.id,
                }
            )
            return f
        shard = f"dungeon_shard_{n}"
        # Relic items are registered on demand so loot scales with depth
        # without pre-generating thousands of floors at startup.
        ITEM_DEFS.setdefault(
            shard,
            {"name": f"Dungeon Relic +{2 + n * 4}", "type": "junk", "value": 3 + n * 6},
        )
        builtin = {
            "hp": round(DUNGEON_BASE_HP * (1 + DUNGEON_HP_GROWTH) ** (n - 1)),
            "atk": round(DUNGEON_BASE_ATK * (1 + DUNGEON_ATK_GROWTH) ** (n - 1)),
            "count": min(1 + (n - 1) // 2, 4),
            "gold": round(3 * (1 + DUNGEON_HP_GROWTH) ** (n - 1)),
            "loot": [shard],
            "respawn_seconds": 20 + n * 10,
            "name": f"Dungeon Guard {n}-{{k}}",
        }
        params = builtin
        if DUNGEON_FLOOR_FACTORY is not None:
            try:
                params = _sanitize_floor_params(
                    builtin, DUNGEON_FLOOR_FACTORY(self.id, n, builtin)
                )
            except Exception:  # noqa: BLE001 - a bad generator must not wedge a floor
                params = builtin
        for k in range(params["count"]):
            try:
                guard_name = params["name"].format(n=n, k=k)
            except (KeyError, ValueError, IndexError, AttributeError):
                guard_name = f"Dungeon Guard {n}-{k}"
            f.guards.append(
                {
                    "id": f"dg_{self.id}_{n}_{k}",
                    "name": guard_name,
                    "room": room_id,
                    "hp": params["hp"],
                    "max_hp": params["hp"],
                    "attack": params["atk"],
                    "hostile": True,
                    "behavior": "idle",
                    "loot": list(params["loot"]),
                    "gold": params["gold"],
                    "respawn_seconds": params["respawn_seconds"],
                    "alive": True,
                    "respawn_at": None,
                    "contributors": {},
                    "state": "IDLE",
                    "spawn_room": room_id,
                    "target": None,
                    "dungeon_id": self.id,
                }
            )
        return f


@dataclass
class Party:
    id: int
    leader_id: int
    member_ids: set = field(default_factory=set)
    dungeon_id: int = None


parties = {}
dungeons = {}
_commissions = {}
_party_counter = itertools.count(1)
_pending_party_invites = (
    {}
)  # invitee player.id -> {"party", "ts", "inviter"} (invitation)
_commission_counter = itertools.count(1)

# Group-vs-solo dungeon clear log (#335): one record per floor clear, kept
# bounded for the dashboard's party-exception panel. contributors counts the
# credited clearers (1 = solo, >1 = supported group).
DUNGEON_CLEAR_LOG_CAP = 200
dungeon_clear_log = []

# (COMMISSION_TTL_SECONDS lives with the other commission tunables above
# _apply_config so server_config.json -- and --config overlays -- can set it.)
_last_commission_prune = 0.0
_last_standing_tick = 0.0


def _throttle_waiting(now, last, interval):
    """True while an in-memory throttle must still wait.

    A backward wall-clock step makes now < last; treating that as fresh
    would freeze the timer until wall time catches up, so it runs instead
    (#2344). Persisted timestamps stay on wall time.
    """
    return now >= last and now - last < interval


def prune_commissions(now=None):
    """Drop old terminal commissions so the table can't grow forever."""
    global _last_commission_prune
    now = now if now is not None else time.time()
    if _throttle_waiting(now, _last_commission_prune, 60):
        return 0
    _last_commission_prune = now
    due = []
    for cid, c in list(_commissions.items()):
        if c.get("status") not in COMMISSION_TERMINAL_STATUSES:
            continue
        latest = max(c.get("created_ts", now), c.get("filled_ts", 0) or 0)
        if now - latest > COMMISSION_TTL_SECONDS:
            due.append((cid, c))
    if not due:
        return 0
    for cid, _c in due:
        del _commissions[cid]
    rows = [c for _cid, c in due]
    # A terminal row that still holds escrow lost its payout leg to a crash.
    # The journal and its claims keep the refund from repeating or vanishing
    # when the two files save apart (#1830).
    recovery = _journaled_recovery(
        "commissions",
        COMMISSIONS_FILE,
        {"version": COMMISSIONS_VERSION, "commissions": list(_commissions.values())},
        rows,
        lambda claims: _settle_commission_rows(rows, claims),
        write=lambda: _save_commission_rows(
            COMMISSIONS_FILE, list(_commissions.values())
        ),
    )
    # A failed clean write stays pending in the store and pays on the next
    # save, so the rows do not come back either way.
    _COMMISSIONS_STORE.settle_recovery(recovery)
    mark_commissions_dirty()
    return len(due)


_last_market_prune = 0.0
_last_invite_prune = 0.0


async def prune_market_orders(now=None):
    """Expire stale market listings (MARKET_ORDER_TTL_SECONDS).

    Both sides expire the same way: the row leaves the market and its
    property returns to the owner, into the pack or purse when online and
    into the item or gold bank when offline. A stale ask used to stay
    buyable forever while a stale bid was refunded (#1596).
    """
    global _last_market_prune
    now = now if now is not None else time.time()
    if _throttle_waiting(now, _last_market_prune, 60):
        return 0
    _last_market_prune = now
    pruned = 0
    expired_asks = [
        o
        for o in list(market_orders)
        if now - o.get("ts", now) > MARKET_ORDER_TTL_SECONDS
    ]
    if expired_asks:
        for o in expired_asks:
            market_orders.remove(o)
        # A failed journal write stays pending in the store and returns the
        # items on the next save, so the rows do not come back either way.
        banked = []
        if _settle_ask_returns(expired_asks, banked):
            for o in expired_asks:
                seller = _online_player(o.get("seller", ""))
                if seller is None:
                    continue
                name = ITEM_DEFS.get(o["item"], {}).get("name", o["item"])
                where = (
                    "waiting in your item bank (pack full)"
                    if o["item"] in banked
                    else "back in your pack"
                )
                await send(
                    seller,
                    {
                        "type": "message",
                        "text": (
                            f"Your market order #{o['id']} ({name}) expired "
                            f"after a day unfilled; the item is {where}."
                        ),
                    },
                )
                await send(seller, stats_view(seller))
        pruned += len(expired_asks)
    expired = [
        b
        for b in list(market_bids)
        if now - b.get("ts", now) > MARKET_ORDER_TTL_SECONDS
    ]
    if expired:
        for b in expired:
            market_bids.remove(b)
        # A failed journal write stays pending in the store and pays on the
        # next save, so the rows do not come back either way.
        if _settle_bid_refunds(expired):
            for b in expired:
                buyer = _online_player(b.get("buyer", ""))
                if buyer is not None:
                    await send(
                        buyer,
                        {
                            "type": "message",
                            "text": f"Your bid #{b['id']} expired after a day unfilled; {b['price']} gold escrow is refunded.",
                        },
                    )
                    await send(buyer, stats_view(buyer))
        pruned += len(expired)
    if pruned:
        mark_market_dirty()
    return pruned


def prune_invites(now=None):
    """Drop unanswered party and guild invites past their TTLs."""
    global _last_invite_prune
    now = now if now is not None else time.time()
    if _throttle_waiting(now, _last_invite_prune, 60):
        return 0
    _last_invite_prune = now
    pruned = 0
    for pid, inv in list(_pending_party_invites.items()):
        if now - (inv or {}).get("ts", now) > PARTY_INVITE_TTL_SECONDS:
            del _pending_party_invites[pid]
            pruned += 1
    for name_key, inv in list(_pending_guild_invites.items()):
        if now - _guild_ts((inv or {}).get("ts")) > GUILD_INVITE_TTL_SECONDS:
            del _pending_guild_invites[name_key]
            pruned += 1
    return pruned


def dungeon_for_room(room_id):
    if isinstance(room_id, str) and room_id.startswith("d_"):
        parts = room_id.split("_")
        if len(parts) >= 3 and parts[2].startswith("f"):
            try:
                return dungeons.get(int(parts[1]))
            except ValueError:
                return None
    return None


def floor_from_room(room_id):
    if isinstance(room_id, str) and room_id.startswith("d_"):
        parts = room_id.split("_")
        if len(parts) >= 3 and parts[2].startswith("f"):
            try:
                return int(parts[2][1:])
            except ValueError:
                return None
    return None


def all_npcs():
    yield from npcs.values()
    for d in dungeons.values():
        for f in d.floors.values():
            yield from f.guards


# Live NPC indexes (static world NPCs live in `npcs`; dungeon guards live in
# per-instance floor objects). This helper is how command/AI code sees every
# NPC in a room regardless of where it lives.
def npcs_in_room(room_id):
    d = dungeon_for_room(room_id)
    if d:
        f = d.floors.get(floor_from_room(room_id))
        return [g for g in (f.guards if f else []) if g["alive"]]
    _npc_index_sync()
    _, rows = _npcs_by_room.get(room_id, ([], []))
    return [n for n in rows if n["alive"]]


def _party_size_in_room(room_id):
    for p in players_in_room(room_id):
        if p.party_id and p.party_id in parties:
            return len(parties[p.party_id].member_ids)
    return 1


def _ground_items(room_id):
    d = dungeon_for_room(room_id)
    if d:
        f = d.floors.get(floor_from_room(room_id))
        return f.items if f else []
    return room_items[room_id]


def _add_floor_gold(room_id, amount):
    """Cap a floor pile; overflow enters the treasury through the reserve sink (#975, #1054)."""
    if amount <= 0:
        return
    pile = room_gold.get(room_id, 0) + amount
    room_gold[room_id] = min(pile, GROUND_GOLD_CAP)
    if pile > GROUND_GOLD_CAP:
        _treasury_credit(pile - GROUND_GOLD_CAP)


def _ground_value_to_floor(room_id, iid, gathered=False):
    """Leave an evicted item's value in the room's gold pile, never delete it."""
    try:
        if gathered:
            value = merchant_sell_value(iid, gathered=True)
        else:
            value = max(0, int(ITEM_DEFS.get(iid, {}).get("value", 0) or 0))
    except (TypeError, ValueError, OverflowError):
        value = 0
    _item_destroyed(1, "ground_expired")
    if value:
        _gold_created(value, "ground_value")
        _add_floor_gold(room_id, value)


def _pop_ground_stamp(room_id, iid):
    stamps = ground_added_at.get(room_id, {})
    times = stamps.get(iid, [])
    if times:
        times.pop(0)
        if not times:
            del stamps[iid]


def _ground_marks(room_id, ground=None):
    marks = ground_gathered.setdefault(room_id, [])
    if ground is None:
        ground = _ground_items(room_id)
    # WORLD seeds hold a floor slot without a marker, so backfill unmarked
    # entries before touching a marker by index.
    if len(marks) < len(ground):
        marks.extend([False] * (len(ground) - len(marks)))
    return marks


def _pop_ground_mark(room_id, index, ground=None):
    marks = _ground_marks(room_id, ground)
    if index < len(marks):
        return marks.pop(index)
    return False


def _mark_ground_gathered(room_id, iid):
    ground = _ground_items(room_id)
    marks = _ground_marks(room_id, ground)
    for index in range(len(ground) - 1, -1, -1):
        if ground[index] == iid:
            marks[index] = True
            return


def _add_ground(room_id, iid, gathered=False):
    d = dungeon_for_room(room_id)
    ground = d.floor(floor_from_room(room_id)).items if d else room_items[room_id]
    marks = _ground_marks(room_id, ground)
    if len(ground) >= GROUND_ITEM_CAP:
        evicted = ground.pop(0)
        evicted_gathered = marks.pop(0)
        _ground_value_to_floor(room_id, evicted, evicted_gathered)
        if d is None:
            _pop_ground_stamp(room_id, evicted)
    ground.append(iid)
    marks.append(bool(gathered))
    if d is None:
        ground_added_at.setdefault(room_id, {}).setdefault(iid, []).append(time.time())


def _remove_ground(room_id, iid):
    ground = _ground_items(room_id)
    if iid in ground:
        index = ground.index(iid)
        ground.pop(index)
        _pop_ground_stamp(room_id, iid)
        return _pop_ground_mark(room_id, index, ground)
    return False


def prune_ground_items(now=None):
    """Expire tracked drops in persistent rooms, preserving their value (#975)."""
    now = time.time() if now is None else now
    expired = 0
    for room_id, stamps in list(ground_added_at.items()):
        for iid, times in list(stamps.items()):
            for dropped_at in list(times):
                if now - dropped_at < GROUND_ITEM_TTL_SECONDS:
                    continue
                times.remove(dropped_at)
                ground = room_items.get(room_id, ())
                if iid in ground:
                    index = ground.index(iid)
                    ground.pop(index)
                    gathered = _pop_ground_mark(room_id, index, ground)
                    _ground_value_to_floor(room_id, iid, gathered)
                    expired += 1
            if not times:
                del stamps[iid]
    return expired


def gather_nodes_in_room(room_id):
    return [n for n in gather_nodes.values() if n["room"] == room_id and n["available"]]


def _room_is_risk(room_id):
    """True when a surface room risks carried items on death.

    Two independent flags feed it: "risk" (#157 risk zones) and "wild" (#424).
    Wild implies risk automatically, so a wild tile drops your pack however
    sheltered it looks -- the two flags are orthogonal and a room may be both
    (the indoor-B gates inside the wild spans are shelter AND wild).

    Dungeon floors are in neither set; they keep the gold-only death rule.
    """
    room = ROOMS.get(room_id)
    if not room:
        return False
    return bool(room.get("risk") or room.get("wild"))


# ---------------------------------------------------------------------------
# Scoring system
# ---------------------------------------------------------------------------

SCORES_VERSION = 1
SCORES_FILE_BLOCKED = False
_SCORES_RECOVERED_FROM_BACKUP = False
SCORES_BLOCKED_WARNING_SECONDS = 3600
_scores_blocked_warning_at = 0.0
# Backups rotate on an interval, not on every save: a burst of failed writes
# must not push every known-good copy out of the retention window (#1091).
SCORES_BACKUP_GENERATIONS = 3
SCORES_BACKUP_ROTATE_SECONDS = 300
_last_scores_backup_rotation = 0.0


def _atomic_json_write(path, payload, generations=1):
    """One atomic write policy, with the historical one-generation default.

    The name stays so existing callers and probes can still patch it.
    """
    return durable_state.atomic_write(path, payload, generations)


def _store_json_write(path, payload, generations, json_kwargs=None):
    """Adapter writer that keeps the _atomic_json_write seam patchable."""
    if json_kwargs:
        return durable_state.atomic_write(path, payload, generations, json_kwargs)
    return _atomic_json_write(path, payload, generations)


# A decoder that rejects rows cleans them from the source file before their
# escrow is paid into SCORES. A crash in between used to lose the payout: the
# row was gone and the in-memory credit never reached scores.json (#1485).
# Each recovery writes a sidecar beside the source first and pays with a claim
# id recorded in the credited score entries. The sidecar lives until a scores
# save persists the claim, and a restart replays it; a claim already present
# in a score entry is never paid twice.
RECOVERY_SUFFIX = ".recovery"
RECOVERY_VERSION = 1
RECOVERY_CLAIMS_KEY = "recovery_claims"
RECOVERY_CLAIMS_MAX = 32
# Batch claim -> (sidecar path, row claims) for settlements waiting on the
# next scores save.
_RECOVERY_APPLIED = {}
# Row claims of a batch being settled right now, before _RECOVERY_APPLIED has
# its entry. A trim must treat them as pending too (#1590).
_RECOVERY_SETTLING = set()


def _recovery_sidecar(path, claim):
    return f"{path}{RECOVERY_SUFFIX}.{claim}"


def _recovery_sidecars(path):
    return sorted(glob.glob(glob.escape(path) + RECOVERY_SUFFIX + ".*"))


def _recovery_batch(path, store, rows):
    blob = json.dumps(
        [os.path.abspath(path), store, rows],
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _recovery_claims(store, rows):
    """One id per row, stable across restarts and distinct for equal rows."""
    seen = {}
    claims = []
    for row in rows:
        key = json.dumps(row, sort_keys=True, separators=(",", ":"), default=str)
        count = seen.get(key, 0)
        seen[key] = count + 1
        blob = f"{store}:{count}:{key}"
        claims.append(hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16])
    return claims


def _file_digest(path):
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _source_digest(path):
    """File digest, a sentinel for a missing file, or None when unreadable."""
    digest = _file_digest(path)
    if digest is None and not os.path.exists(path):
        return "missing"
    return digest


def _recovery_begin(entry):
    payload = dict(entry)
    payload["version"] = RECOVERY_VERSION
    payload["seq"] = time.time_ns()
    sidecar = _recovery_sidecar(entry["path"], entry["claim"])
    return _atomic_json_write(sidecar, payload, generations=0)


def _recovery_clear(path):
    """Remove a settled sidecar; False while it is still on disk."""
    try:
        os.remove(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def _saved_recovery_claims():
    """Claims present in the scores file that was just written."""
    try:
        with open(SCORES_FILE, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, RecursionError):
        return None
    entries = data.get("scores") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        return None
    found = set()
    for entry in entries.values():
        claims = entry.get(RECOVERY_CLAIMS_KEY) if isinstance(entry, dict) else None
        if isinstance(claims, list):
            found.update(claim for claim in claims if isinstance(claim, str))
    return found


def _recovery_after_scores_save():
    """Drop the sidecars whose claims the saved scores payload now holds."""
    # The bank clock waits on this save too, whether or not a sidecar exists.
    _release_bank_clock()
    if not _RECOVERY_APPLIED:
        return
    saved = _saved_recovery_claims()
    if saved is None:
        # An unreadable file keeps every sidecar: a later save retries.
        return
    for batch, (sidecar, claims) in list(_RECOVERY_APPLIED.items()):
        if not all(claim in saved for claim in claims):
            continue
        if _market_row_saved(sidecar):
            # The market save has not dropped the sold row yet, so a crash
            # would restore it and sell it again. Retry after that save.
            continue
        if not _recovery_clear(sidecar):
            # Still on disk: keep the batch pending so the claim cap cannot
            # evict a claim its sidecar would pay again, and retry next save.
            continue
        del _RECOVERY_APPLIED[batch]


def _recovery_claimed(entry, claim):
    claims = entry.get(RECOVERY_CLAIMS_KEY)
    return isinstance(claims, list) and claim in claims


def _recovery_pending():
    """Row claims whose journal sidecar has not been cleared yet.

    _RECOVERY_SETTLING holds the claims of a batch being paid right now: its
    sidecar exists on disk but the batch is registered in _RECOVERY_APPLIED
    only after settle returns (#1590).
    """
    pending = set(_RECOVERY_SETTLING)
    for _sidecar, claims in _RECOVERY_APPLIED.values():
        pending.update(claims)
    return pending


def _recovery_settle_begin(claims):
    _RECOVERY_SETTLING.update(claims)


def _recovery_settle_end(claims):
    _RECOVERY_SETTLING.difference_update(claims)


def _recovery_record(entry, claim):
    claims = entry.get(RECOVERY_CLAIMS_KEY)
    if not isinstance(claims, list):
        claims = entry[RECOVERY_CLAIMS_KEY] = []
    if claim in claims:
        return
    claims.append(claim)
    while len(claims) > RECOVERY_CLAIMS_MAX:
        pending = _recovery_pending()
        for index, old in enumerate(claims[:-1]):
            if old not in pending:
                del claims[index]
                break
        else:
            # Every recorded claim still waits on a scores save. Dropping one
            # would let its sidecar pay it again on the next start (#1590).
            break


def _recovery_unclaimed(entries, claim):
    """False when this claim was already paid into one of the entries."""
    return not any(_recovery_claimed(entry, claim) for entry in entries)


def _journaled_recovery(store, path, payload, rows, settle, write=None):
    """A recovery whose payout survives a crash between cleanup and flush.

    settle(claims) returns the claims it paid or found already paid; claims
    for rows with nothing durable to pay (a station's ground drop) are left
    out, so their sidecar is not pinned forever.
    write cleans the source file; its payload is journaled so a restart can
    finish that cleanup before the store opens.
    """
    claim = _recovery_batch(path, store, rows)
    claims = _recovery_claims(store, rows)
    entry = {
        "store": store,
        "path": path,
        "payload": payload,
        "rows": rows,
        "claim": claim,
        "claims": claims,
    }
    sidecar = _recovery_sidecar(path, claim)

    def clean():
        before = _source_digest(path)
        if before is None:
            return False
        entry["before"] = before
        if not _recovery_begin(entry):
            return False
        if write is not None:
            return write()
        return _atomic_json_write(path, payload, generations=0)

    def pay():
        _recovery_settle_begin(claims)
        try:
            satisfied = settle(claims)
        finally:
            _recovery_settle_end(claims)
        _recovery_mark_applied(claim, sidecar, satisfied)

    return durable_state.Recovery(path=path, write=clean, settle=pay)


def _recovery_mark_applied(claim, sidecar, satisfied):
    """Keep the sidecar until every claim it actually paid is on disk."""
    if not satisfied and claim not in _RECOVERY_APPLIED:
        _recovery_clear(sidecar)
        return
    kept_sidecar, kept = _RECOVERY_APPLIED.get(claim, (sidecar, set()))
    _RECOVERY_APPLIED[claim] = (kept_sidecar, kept | satisfied)


def _finite_number(value):
    """Oversized integers and non-finite doubles are not usable persisted numbers."""
    if isinstance(value, bool):
        # bool is an int subclass: True would pass as 1.0 and grant progress.
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _finite_int(value, minimum=None, maximum=None):
    """Bounded integer from a persisted field, or None when it is unusable."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number = value
    else:
        number = _finite_number(value)
        if number is None:
            return None
        number = int(number)
    if minimum is not None and number < minimum:
        return None
    if maximum is not None and number > maximum:
        return None
    return number


COIN_FIELDS = frozenset({"gold", "gold_bank"})


def _warn_coin(store, field, value, action):
    """Name a rejected persisted coin value, with a short prefix of it."""
    print(
        f"Warning: {store} {field} {str(value)[:20]!r} is not a usable coin "
        f"amount; {action}",
        flush=True,
    )


def _row_id(value):
    """A table row ID: a real int or its canonical decimal string, else None.

    bool is an int subclass and a float truncates, so int() would silently
    address a different row than the caller named (#2316).
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit() or (text[:1] == "-" and text[1:].isdigit()):
            try:
                number = int(text)
            except ValueError:
                # A digit string past Python's int conversion limit is not a
                # row ID; converting it raises instead of addressing a row
                # (#2404).
                return None
            if str(number) == text:
                return number
    return None


def _client_int(value, minimum=None, maximum=None):
    """A bounded int from a client field, never a bool or a truncated float.

    _finite_int truncates 1.9 and accepts True, which is tolerable for a
    stored row but not for a request that names an amount (#2338).
    """
    number = _row_id(value)
    if number is None:
        return None
    if minimum is not None and number < minimum:
        return None
    if maximum is not None and number > maximum:
        return None
    return number


# No character reaches level 1000 on the XP curve, and xp_to_next overflows
# a float not long after it, so a higher stored level is corrupt data (#1130).
SCORE_LEVEL_MAX = 1000
SCORE_TIME_SKEW_SECONDS = 300
SCORE_HISTORY_MAX = 200
SCORE_SIGNATURE_MAX = 8
CRAFT_SAVE_MAX_UNITS = 24
# A finished or refunded craft row waits here for pack space, each holding up
# to CRAFT_SAVE_MAX_UNITS units. The writer merges a matching row or banks the
# overflow past this many rows, so one entry cannot grow without bound.
CRAFT_PENDING_MAX = 16
QUEST_CHARM_RESULT = "ancient_guardian_charm"
# Delivering one of these runs a quest hook that bank delivery cannot (#938),
# so the cap keeps their rows pending and banks ordinary rows instead.
CRAFT_PENDING_KEEP_RESULTS = frozenset({QUEST_CHARM_RESULT})
CRAFT_SAVE_MAX_TICKS = 100
CRAFT_SAVE_DEFAULT_TICKS = 5
SCORE_INT_FIELDS = {
    "level": (1, SCORE_LEVEL_MAX),
    "gold": (0, None),
    "gold_bank": (0, COIN_FIELD_MAX),
    "breeding_gold_spent": (0, None),
    "kills": (0, None),
    "deaths": (0, None),
    "trades_completed": (0, None),
    "craft_job_seq": (0, None),
    "dungeon_floors_cleared": (0, None),
    "dungeon_death_streak": (0, None),
    "quest_delver_baseline": (0, None),
    "quest_guard_completions": (0, None),
    "quest_delver_completions": (0, None),
    "quest_remedy_completions": (0, None),
    "quest_tonic_completions": (0, None),
    "crafts_total": (0, None),
    "market_slots": (0, MARKET_SLOTS_MAX),
    "wild_deaths": (0, None),
    "civ_deaths": (0, None),
}
SCORE_FLOAT_FIELDS = ("xp", "score", "tax_paid", "dungeon_reenter_delay")
SCORE_TIMESTAMP_FIELDS = ("last_seen", "dungeon_left_ts")
SCORE_BOOL_FIELDS = (
    "quest_guard_active",
    "guard_charm_crafted",
    "quest_delver_active",
    "quest_remedy_active",
    "quest_tonic_active",
    "starting_purse_claimed",
    "auth_token_unconfirmed",
)
SCORE_STRING_FIELDS = ("display_name", "auth_token")
SCORE_STRING_LIST_FIELDS = (
    "rooms_visited",
    "item_bank",
    "craft_discoveries",
    "breeding_tx_ids",
    RECOVERY_CLAIMS_KEY,
)
SCORE_COUNT_MAPPINGS = (
    "crafts_by_recipe",
    "crafts_tier",
    "collab_fills",
    "gathered_units",
)


def _normalize_score_counts(mapping):
    clean = {}
    for key, value in mapping.items():
        count = _finite_int(value, minimum=0)
        if count is not None:
            clean[str(key)] = count
    return clean


def _normalize_score_job(job):
    row = dict(job)
    recipe = (
        RECIPES.get(row.get("recipe")) if isinstance(row.get("recipe"), str) else None
    )
    qty_cap = CRAFT_SAVE_MAX_UNITS
    ticks_cap = CRAFT_SAVE_MAX_TICKS
    if recipe is not None:
        expected = _finite_int(recipe.get("output_qty", 1), minimum=1, maximum=qty_cap)
        qty_cap = 1 if expected is None else expected
        expected_ticks = _finite_int(
            recipe.get("ticks", CRAFT_SAVE_DEFAULT_TICKS),
            minimum=1,
            maximum=ticks_cap,
        )
        ticks_cap = ticks_cap if expected_ticks is None else expected_ticks
    ticks = _finite_int(row.get("ticks_total"), minimum=1, maximum=ticks_cap)
    row["ticks_total"] = 1 if ticks is None else ticks
    started = _finite_number(row.get("started_at"))
    row["started_at"] = 0.0 if started is None else started
    qty = _finite_int(row.get("output_qty"), minimum=1, maximum=qty_cap)
    row["output_qty"] = 1 if qty is None else qty
    if recipe is not None:
        row["result"] = recipe.get("result")
    else:
        # Without a recipe there is no proof the output was paid for.
        row.pop("result", None)
    for key in ("inputs", "gathered_inputs"):
        raw = row.get(key)
        if not isinstance(raw, dict):
            row.pop(key, None)
            continue
        allowed = recipe.get("inputs") if recipe is not None else None
        clean = {}
        for iid, count in raw.items():
            if allowed is not None and iid not in allowed:
                continue
            cap = CRAFT_SAVE_MAX_UNITS
            if allowed is not None:
                expected = _finite_int(
                    allowed.get(iid), minimum=0, maximum=CRAFT_SAVE_MAX_UNITS
                )
                cap = CRAFT_SAVE_MAX_UNITS if expected is None else expected
            value = _finite_int(count, minimum=0, maximum=cap)
            if value is not None and value > 0:
                clean[str(iid)] = value
        row[key] = clean
    return row


def _normalize_score_pending(item):
    row = dict(item)
    result = row.get("result")
    if not isinstance(result, str) or not result:
        # Delivery appends the result to the inventory and formats it, so a
        # non-string value errors on every login and is never consumed (#1833).
        return None
    cap = CRAFT_SAVE_MAX_UNITS
    rid = row.get("recipe")
    recipe = RECIPES.get(rid) if isinstance(rid, str) else None
    if recipe is not None:
        counts = [
            _finite_int(value, minimum=0, maximum=cap)
            for value in (
                recipe.get("output_qty", 1),
                *(recipe.get("inputs") or {}).values(),
            )
        ]
        counts = [value for value in counts if value is not None]
        if counts:
            cap = max(counts)
    qty = _finite_int(row.get("qty"), minimum=1)
    if qty is None:
        row.pop("qty", None)
    else:
        row["qty"] = min(qty, cap)
    gathered = _finite_int(row.get("gathered"), minimum=0)
    if gathered is None:
        row.pop("gathered", None)
    else:
        row["gathered"] = gathered
    return row


def _cap_craft_pending(entry):
    """Bound the pending rows on load the way the writer does.

    Quest-hook results stay pending, then the newest rows fill the rest. The
    overflow goes to the item bank with its harvest credit, because bank
    delivery cannot run the hook a pending delivery does (#938).
    """
    pending = entry.get("craft_pending")
    if not isinstance(pending, list) or len(pending) <= CRAFT_PENDING_MAX:
        return
    kept = {
        index
        for index, row in enumerate(pending)
        if isinstance(row, dict) and row.get("result") in CRAFT_PENDING_KEEP_RESULTS
    }
    for index in range(len(pending) - 1, -1, -1):
        if len(kept) >= CRAFT_PENDING_MAX:
            break
        kept.add(index)
    entry["craft_pending"] = [row for index, row in enumerate(pending) if index in kept]
    bank = entry.get("item_bank")
    if not isinstance(bank, list):
        bank = entry["item_bank"] = []
    credits = entry.get("gathered_units")
    if not isinstance(credits, dict):
        credits = entry["gathered_units"] = {}
    for index, row in enumerate(pending):
        if index in kept or not isinstance(row, dict):
            continue
        result = row.get("result")
        if not isinstance(result, str):
            continue
        qty = _finite_int(row.get("qty"), minimum=1, maximum=CRAFT_SAVE_MAX_UNITS) or 1
        bank.extend([result] * qty)
        gathered = _finite_int(row.get("gathered"), minimum=0) or 0
        credit = gathered if row.get("kind") == "output" else min(gathered, qty)
        if credit:
            have = _finite_int(credits.get(result), minimum=0) or 0
            credits[result] = have + credit


def _normalize_score_signature(sig):
    if not isinstance(sig, (list, tuple)) or len(sig) > SCORE_SIGNATURE_MAX:
        return None
    clean = []
    for item in sig:
        if isinstance(item, bool):
            clean.append(item)
        elif isinstance(item, str):
            clean.append(item[:120])
        else:
            if _finite_number(item) is None:
                return None
            clean.append(item)
    return clean


def _normalize_score_entry(entry):
    """Keep usable fields and drop the ones that would break a game path."""
    if not isinstance(entry, dict):
        return None
    norm = dict(entry)
    norm.pop("xp_to_next", None)
    for key, (minimum, maximum) in SCORE_INT_FIELDS.items():
        if key in norm:
            value = _finite_int(norm[key], minimum=minimum, maximum=maximum)
            if value is None:
                if key in COIN_FIELDS:
                    _warn_coin("scores", key, norm[key], "dropped")
                norm.pop(key)
            else:
                norm[key] = value
    for key in SCORE_FLOAT_FIELDS:
        if key in norm:
            value = _finite_number(norm[key])
            if value is None:
                norm.pop(key)
            else:
                norm[key] = max(0.0, value)
    for key in SCORE_TIMESTAMP_FIELDS:
        if key in norm:
            value = _finite_number(norm[key])
            if value is None:
                norm.pop(key)
            else:
                if (
                    key == "dungeon_left_ts"
                    and value > time.time() + SCORE_TIME_SKEW_SECONDS
                ):
                    value = 0.0
                norm[key] = value
    for key in SCORE_BOOL_FIELDS:
        if key in norm and not isinstance(norm[key], bool):
            norm.pop(key)
    for key in SCORE_STRING_FIELDS:
        if key in norm and not isinstance(norm[key], str):
            norm.pop(key)
    for key in SCORE_STRING_LIST_FIELDS:
        if key in norm:
            value = norm[key]
            norm[key] = (
                [item for item in value if isinstance(item, str)]
                if isinstance(value, list)
                else []
            )
    if "history" in norm:
        history = norm["history"]
        norm["history"] = (
            [
                clean
                for sig in history[-SCORE_HISTORY_MAX:]
                if (clean := _normalize_score_signature(sig)) is not None
            ]
            if isinstance(history, list)
            else []
        )
    for key, normalizer in (
        ("craft_jobs", _normalize_score_job),
        ("craft_pending", _normalize_score_pending),
    ):
        if key in norm:
            value = norm[key]
            norm[key] = (
                [
                    clean
                    for row in value
                    if isinstance(row, dict) and (clean := normalizer(row)) is not None
                ]
                if isinstance(value, list)
                else []
            )
    _cap_craft_pending(norm)
    for key in SCORE_COUNT_MAPPINGS:
        if key in norm:
            value = norm[key]
            norm[key] = (
                _normalize_score_counts(value) if isinstance(value, dict) else {}
            )
    if "craft_profitability" in norm:
        profit = norm["craft_profitability"]
        norm["craft_profitability"] = (
            {
                str(name): number
                for name, raw in profit.items()
                if (number := _finite_number(raw)) is not None
            }
            if isinstance(profit, dict)
            else {}
        )
    if "collab_seen" in norm:
        # A commission fill indexes this by filler name; a persisted list or
        # string crashed it after the row was already marked complete (#2166).
        seen = norm["collab_seen"]
        norm["collab_seen"] = (
            {
                str(name): number
                for name, raw in seen.items()
                if (number := _finite_number(raw)) is not None
            }
            if isinstance(seen, dict)
            else {}
        )
    if "kills_by_npc" in norm:
        kills = norm["kills_by_npc"]
        if isinstance(kills, dict):
            clean = {}
            for name, times in kills.items():
                if isinstance(times, list):
                    stamps = []
                    for ts in times:
                        if isinstance(ts, bool):
                            continue
                        number = _finite_number(ts)
                        if number is not None:
                            stamps.append(number)
                    clean[str(name)] = stamps
            norm["kills_by_npc"] = clean
        else:
            norm["kills_by_npc"] = {}
    return norm


def _torn_collection(data, key, kind, source):
    """True when a versioned envelope carries key with the wrong type (#1587).

    A missing key is a legacy file and stays empty. A present null or wrong
    type is a torn write: decoding it as empty would let the next save copy
    the damage over the readable backup. Scores already did this with RETRY
    (#1385, #1525); every store follows the same rule now.
    """
    if "version" not in data or key not in data or isinstance(data.get(key), kind):
        return False
    print(
        f"Warning: {os.path.basename(source)} {key} has the wrong type; "
        "trying backup"
    )
    return True


def _score_backup_ready(path, after=0):
    """True when open() would load a generation after `after`.

    The scan follows open()'s order: a candidate it would abort on (not an
    object, or a newer version) hides every later generation, while one it
    would retry on (a corrupt marker, a torn table or entry) does not.
    Promising past an abort would turn one torn field into an empty, blocked
    table (#2146).
    """
    for index in range(after + 1, SCORES_BACKUP_GENERATIONS + 1):
        try:
            with open(f"{path}.{index}", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError, RecursionError):
            continue
        if not isinstance(data, dict):
            return False
        if not durable_state.version_supported(data.get("version"), (SCORES_VERSION,)):
            if durable_state.version_newer(data.get("version"), (SCORES_VERSION,)):
                return False
            continue
        entries = data.get("scores")
        if not isinstance(entries, dict):
            continue
        if any(
            isinstance(entry, dict) and _torn_score_fields(entry)
            for entry in entries.values()
        ):
            continue
        return True
    return False


def _score_generation(source, path):
    """The generation number of a scores candidate, or None if it is not one."""
    source_abs = os.path.abspath(source)
    if source_abs == os.path.abspath(path):
        return 0
    prefix = os.path.abspath(path) + "."
    if not source_abs.startswith(prefix):
        return None
    suffix = source_abs[len(prefix) :]
    return int(suffix) if suffix.isdigit() else None


def _torn_score_fields(entry):
    """The entry's property fields whose persisted type is wrong."""
    torn = []
    for key in ("item_bank", RECOVERY_CLAIMS_KEY, "craft_jobs", "craft_pending"):
        if key not in entry:
            continue
        value = entry[key]
        bad = not isinstance(value, list)
        if not bad and key in ("item_bank", RECOVERY_CLAIMS_KEY):
            bad = any(not isinstance(item, str) for item in value)
        if bad:
            torn.append(key)
    return torn


def _torn_score_entry(entry, source, path):
    """True when an entry carries a property field with the wrong type.

    Decoding it as empty would let the next save persist the loss: a dropped
    recovery claim lets a fill sidecar pay the delivered item again (#2019).
    A retry is worth it only when open() would load a later generation, and a
    later generation on disk is an older snapshot, whichever generation is
    torn (#2146). Without one the field is dropped and the rest of the entry
    survives, so a torn entry never costs the whole table.
    """
    torn = _torn_score_fields(entry)
    if not torn:
        return False
    generation = _score_generation(source, path)
    retry = generation is not None and _score_backup_ready(path, after=generation)
    for key in torn:
        print(
            f"Warning: {os.path.basename(source)} entry {key} has the wrong "
            f"type; {'trying backup' if retry else 'dropping it'}"
        )
    return retry


def _backup_table(path, versions, generations=1):
    """The newest readable backup's mapping, or None when open() would not load one.

    A retry for a torn row is worth it only when a later generation can be
    read: durable_state falls back to an empty state when every candidate
    fails, which would cost the whole file instead of one field. A missing or
    non-integer marker is corruption that tries the next generation, not an
    abort (#2340).
    """
    for index in range(1, generations + 1):
        try:
            with open(f"{path}.{index}", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError, RecursionError):
            continue
        if not isinstance(data, dict):
            return None
        version = data.get("version")
        if not durable_state.version_supported(version, versions):
            if durable_state.version_newer(version, versions):
                return None
            continue
        return data
    return None


def _is_number(value):
    return _finite_number(value) is not None


def _is_int(value):
    return _finite_int(value) is not None


def _is_text(value):
    return isinstance(value, str)


def _is_optional_text(value):
    return value is None or isinstance(value, str)


def _wrong_typed(row, checks):
    """The first field whose persisted value the loader cannot use, or None.

    checks pairs a field name with the predicate the decoder applies. A value
    that fails it is silently dropped or defaulted today, and the next save
    persists that loss.
    """
    if not isinstance(row, dict):
        return None
    for key, usable in checks:
        if key in row and not usable(row[key]):
            return key
    return None


def _torn_row(source, path, field, versions, label=""):
    """Warn about a wrong-typed field and say whether to retry the backup.

    Decoding it to a default returns a healthy state that the next save
    writes over the readable backup, so retry when the primary is the source
    and a later generation can be read (#2418). Otherwise the caller drops
    the field or row and the warning says so.
    """
    retry = os.path.abspath(source) == os.path.abspath(path) and (
        _backup_table(path, versions) is not None
    )
    where = f"{label} {field}".strip()
    print(
        f"Warning: {os.path.basename(source)} {where} has the wrong type; "
        f"{'trying backup' if retry else 'dropping it'}"
    )
    return retry


def _decode_scores(data, source, path):
    entries = data.get("scores")
    if not isinstance(entries, dict):
        # A torn primary must not hide a good backup (#1385).
        print(f"Warning: {os.path.basename(source)} entries are not an object")
        return durable_state.RETRY
    loaded = {}
    for key, entry in entries.items():
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            print(
                f"Warning: {os.path.basename(source)} skipped invalid entry {ascii(key)}"
            )
            continue
        folded = name_key(key)
        if folded in loaded:
            # ascii(), not repr: a cp1252 console cannot encode every name
            # character and a warning must never raise (#2343).
            print(
                f"Warning: {os.path.basename(source)} duplicate score key "
                f"{ascii(folded)} from {ascii(key)}; last entry wins"
            )
        if _torn_score_entry(entry, source, path):
            return durable_state.RETRY
        normal = _normalize_score_entry(entry)
        if normal is not None:
            loaded[folded] = normal
    return loaded, None


def _set_scores_blocked(value):
    global SCORES_FILE_BLOCKED
    SCORES_FILE_BLOCKED = value


def _set_scores_recovered(value):
    global _SCORES_RECOVERED_FROM_BACKUP
    _SCORES_RECOVERED_FROM_BACKUP = value


def _set_scores_dirty(value):
    global _scores_dirty
    _scores_dirty = value


def _warn_scores_blocked():
    global _scores_blocked_warning_at
    now = time.time()
    if now - _scores_blocked_warning_at >= SCORES_BLOCKED_WARNING_SECONDS:
        _scores_blocked_warning_at = now
        print(
            "Warning: scores.json is blocked by an unsupported version; "
            "score saves are disabled",
            flush=True,
        )


def _reset_scores_warning():
    global _scores_blocked_warning_at
    _scores_blocked_warning_at = 0.0


_scores_rotation_at = 0.0


def _scores_backup_generations():
    global _last_scores_backup_rotation, _scores_rotation_at
    if _SCORES_RECOVERED_FROM_BACKUP:
        # The primary is still corrupt after a backup recovery. Rotating it
        # into .1 would destroy the only readable copy before the new primary
        # lands.
        return 0
    now = time.time()
    if not _throttle_waiting(
        now, _last_scores_backup_rotation, SCORES_BACKUP_ROTATE_SECONDS
    ):
        # The rotation runs before the final replace, so consume the window
        # when it is handed out: a failed save must not rotate the surviving
        # backups again on retry (#1777).
        _scores_rotation_at = now
        _last_scores_backup_rotation = now
        return SCORES_BACKUP_GENERATIONS
    return 0


def _scores_backup_rotated():
    global _last_scores_backup_rotation
    _last_scores_backup_rotation = _scores_rotation_at


_SCORES_STORE = DURABLE.register(
    durable_state.Adapter(
        name="scores",
        path=lambda: SCORES_FILE,
        decode=_decode_scores,
        encode=lambda: {"version": SCORES_VERSION, "scores": SCORES},
        empty=dict,
        versions=(SCORES_VERSION,),
        read_generations=lambda: SCORES_BACKUP_GENERATIONS,
        quiet_read_errors=True,
        blocked=durable_state.Ref(lambda: SCORES_FILE_BLOCKED, _set_scores_blocked),
        recovered=durable_state.Ref(
            lambda: _SCORES_RECOVERED_FROM_BACKUP, _set_scores_recovered
        ),
        dirty=durable_state.Ref(lambda: _scores_dirty, _set_scores_dirty),
        clear_blocked_on_open=True,
        reset_recovered_on_open=True,
        generations=_scores_backup_generations,
        rotation_committed=_scores_backup_rotated,
        write=_store_json_write,
        on_opened=_reset_scores_warning,
        on_blocked_save=_warn_scores_blocked,
        on_saved=_recovery_after_scores_save,
    )
)


# Keys whose entry already went through get_score_entry's default backfill,
# mapped to the entry object itself. Owned here beside the loader: a reload
# clears it, a pruned key is dropped, and an identity mismatch re-runs the
# backfill after an entry is replaced (#2253).
_SCORE_ENTRIES_READY = {}


def load_scores():
    _SCORE_ENTRIES_READY.clear()
    return _SCORES_STORE.open().state


def save_scores():
    # Serialization failures report False like I/O errors; callers must not
    # clear-dirty on failure (#373).
    return _SCORES_STORE.save()


SCORES = load_scores()
SCORES_SAVE_SECONDS = 5.0
_scores_dirty = False

# Long-term bounds: fresh-name bot farming must not grow SCORES (and
# scores.json) without limit. Entries untouched for TTL_SECONDS are evicted;
# if the table still exceeds ENTRY_MAX, the stalest go first. Online players
# and entries owed banked gold or banked items are never evicted.
SCORE_ENTRY_MAX = 2000
SCORE_ENTRY_TTL_SECONDS = 7 * 24 * 3600
# An evicted entry keeps its name's token as a stub so no stranger can claim
# the name; progress, bank and history still expire. The stub map has its own
# cap, so the stalest identity eventually falls off too.
IDENTITY_KEEP_MAX = SCORE_ENTRY_MAX
IDENTITY_STUB_KEYS = frozenset(
    {"auth_token", "auth_token_unconfirmed", "display_name", "last_seen"}
)
_last_score_prune = 0.0


def mark_scores_dirty():
    DURABLE.mark_dirty("scores")


def _identity_stub(entry):
    """True for the token-only stub an evicted entry leaves behind."""
    return (
        isinstance(entry, dict)
        and "auth_token" in entry
        and set(entry) <= IDENTITY_STUB_KEYS
    )


def _keep_identity(entry):
    """The stub that keeps a name claimed after its progress expires."""
    stub = {
        "auth_token": entry["auth_token"],
        "last_seen": entry.get("last_seen", 0),
    }
    if entry.get("auth_token_unconfirmed"):
        stub["auth_token_unconfirmed"] = True
    if isinstance(entry.get("display_name"), str):
        stub["display_name"] = entry["display_name"]
    return stub


def _bound_identity_stubs():
    """Drop the stalest stubs past the cap: the identity map stays bounded."""
    stubs = sorted(
        (key for key, entry in SCORES.items() if _identity_stub(entry)),
        key=lambda key: SCORES[key].get("last_seen", 0),
    )
    for key in stubs[: max(0, len(stubs) - IDENTITY_KEEP_MAX)]:
        del SCORES[key]
        _SCORE_ENTRIES_READY.pop(key, None)
        mark_scores_dirty()


def prune_score_entries(now=None):
    """Evict stale score entries plus their track/score history.

    A named entry is not deleted outright. Its token stays as a bounded
    identity stub, because a full delete would let anyone claim the name with
    a new token after seven idle days. The stub keeps no progress, bank or
    history, and the stub map is capped, so only the stalest identity is ever
    released.
    """
    global _last_score_prune
    now = now if now is not None else time.time()
    if _throttle_waiting(now, _last_score_prune, 60):
        return 0
    _last_score_prune = now
    online = {name_key(p.name) for p in players.values() if p.logged_in and p.name}
    evicted = 0
    progress = [key for key in SCORES if not _identity_stub(SCORES[key])]
    for key in sorted(progress, key=lambda k: SCORES[k].get("last_seen", 0)):
        entry = SCORES[key]
        if len(progress) - evicted <= SCORE_ENTRY_MAX:
            if (now - entry.get("last_seen", now)) <= SCORE_ENTRY_TTL_SECONDS:
                continue
        if key in online:
            continue
        if (
            entry.get("gold_bank", 0)
            or entry.get("item_bank")
            or entry.get("craft_jobs")
            or entry.get("craft_pending")
        ):
            continue
        if entry.get("auth_token"):
            SCORES[key] = _keep_identity(entry)
        else:
            del SCORES[key]
        _SCORE_ENTRIES_READY.pop(key, None)
        track_log.pop(key, None)
        _score_history.pop(key, None)
        evicted += 1
        mark_scores_dirty()
    _bound_identity_stubs()
    return evicted


async def scores_save_loop():
    await DURABLE.save_loop("scores", SCORES_SAVE_SECONDS, prune_score_entries)


COMPANION_VERSION = 2
COMPANION_LOADABLE_VERSIONS = (2,)
COMPANION_MAX_PER_PLAYER = 8
COMPANION_PASSIVE_NAMES = frozenset(
    str(spec.get("passive") or "")
    for spec in COMPANIONS.values()
    if isinstance(spec, dict) and spec.get("passive")
)


def _normalize_companion_record(rec):
    if not isinstance(rec, dict):
        return None
    species = str(rec.get("species") or "")
    spec = COMPANIONS.get(species)
    if not isinstance(spec, dict):
        return None
    try:
        level = int(rec.get("level", 1) or 1)
    except (TypeError, ValueError, OverflowError):
        level = 1
    # A hand-edited row used to keep a level the XP loop could never reduce.
    level = max(1, min(COMPANION_LEVEL_CAP, level))
    max_hp = int(spec.get("base_hp", 20)) + (level - 1) * int(
        spec.get("hp_per_level", 0)
    )
    max_hp = max(1, max_hp)
    try:
        hp = float(rec.get("hp", max_hp))
    except (TypeError, ValueError, OverflowError):
        hp = float(max_hp)
    if not math.isfinite(hp):
        return None
    hp = max(0, min(max_hp, int(hp)))
    try:
        xp = float(rec.get("xp", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        xp = 0.0
    try:
        downed_until = float(rec.get("downed_until", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        downed_until = 0.0
    try:
        acquired_at = float(rec.get("acquired_at", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        acquired_at = 0.0
    if not all(math.isfinite(v) for v in (xp, downed_until, acquired_at)):
        return None
    # XP is only ever earned, so a negative save cannot describe real progress.
    xp = max(0.0, xp)
    if (
        downed_until
        > time.time() + COMPANION_DOWNED_SECONDS + COMPANION_TIME_SKEW_SECONDS
    ):
        downed_until = 0.0
    if hp > 0:
        downed_until = 0.0
    elif downed_until <= 0:
        downed_until = time.time() + COMPANION_DOWNED_SECONDS
    name = str(rec.get("name") or spec.get("name") or species).strip()[:40]
    script = str(rec.get("script") or "")[:2000]
    traits = pet_breeding.normalize_traits(rec.get("traits"), COMPANION_PASSIVE_NAMES)
    caps = pet_breeding.normalize_caps(rec.get("caps"))
    return {
        "species": species,
        "name": name or species,
        "level": level,
        "xp": xp,
        "hp": hp,
        "downed_until": downed_until,
        "script": script,
        "acquired_at": acquired_at,
        "traits": traits,
        "caps": caps,
        "breed_tx": str(rec.get("breed_tx") or "")[:32],
    }


COMPANION_FILE_BLOCKED = False
_COMPANIONS_RECOVERED_FROM_BACKUP = False

# Persisted row scalars: a value that fails its predicate is dropped or
# defaulted by the decoder, which the next save would then persist.
_COMPANION_RECORD_SCALARS = (
    ("level", _is_int),
    ("xp", _is_number),
    ("hp", _is_number),
    ("downed_until", _is_number),
    ("acquired_at", _is_number),
)
_COMPANION_ROW_SCALARS = (
    ("active", _is_int),
    ("updated_at", _is_number),
)


def _decode_companions(data, source, path):
    raw_players = data.get("players")
    if _torn_collection(data, "players", dict, source):
        return durable_state.RETRY
    if not isinstance(raw_players, dict):
        return {}, None
    loaded = {}
    for key, row in raw_players.items():
        if len(loaded) >= COMPANION_MAX_PLAYERS:
            break
        if not isinstance(row, dict):
            continue
        if "companions" in row and not isinstance(row["companions"], list):
            # A torn roster would load as empty and the next save would
            # persist that over the readable backup (#2020). A retry is only
            # worth it when a later generation can be read; otherwise the
            # row is dropped so the rest of the file survives.
            retry = os.path.abspath(source) == os.path.abspath(path) and (
                _backup_table(path, COMPANION_LOADABLE_VERSIONS) is not None
            )
            print(
                f"Warning: {os.path.basename(source)} player {key!r} companions "
                f"has the wrong type; {'trying backup' if retry else 'dropping it'}"
            )
            if retry:
                return durable_state.RETRY
            continue
        raw_companions = row.get("companions")
        if not isinstance(raw_companions, list):
            continue
        records = []
        for rec in raw_companions[:COMPANION_MAX_PER_PLAYER]:
            torn = _wrong_typed(rec, _COMPANION_RECORD_SCALARS)
            if torn is not None and _torn_row(
                source, path, torn, COMPANION_LOADABLE_VERSIONS, "companion"
            ):
                return durable_state.RETRY
            norm = _normalize_companion_record(rec)
            if norm is not None:
                records.append(norm)
        if not records:
            continue
        torn = _wrong_typed(row, _COMPANION_ROW_SCALARS)
        if torn is not None and _torn_row(
            source, path, torn, COMPANION_LOADABLE_VERSIONS, f"player {key!r}"
        ):
            return durable_state.RETRY
        try:
            active = int(row.get("active", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            active = 0
        active = max(0, min(active, len(records) - 1))
        try:
            updated_at = float(row.get("updated_at", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            updated_at = 0.0
        if not math.isfinite(updated_at):
            updated_at = 0.0
        folded = str(key).lower()
        if folded in loaded:
            print(
                f"Warning: {os.path.basename(source)} duplicate companion key "
                f"{folded!r} from {key!r}; keeping the first entry"
            )
            continue
        loaded[folded] = {
            "companions": records,
            "active": active,
            "updated_at": updated_at,
        }
    return loaded, None


def _set_companions_blocked(value):
    global COMPANION_FILE_BLOCKED
    COMPANION_FILE_BLOCKED = value


def _set_companions_recovered(value):
    global _COMPANIONS_RECOVERED_FROM_BACKUP
    _COMPANIONS_RECOVERED_FROM_BACKUP = value


def _set_companions_dirty(value):
    global _companions_dirty
    _companions_dirty = value


def _companion_generations():
    # The primary is still corrupt after a backup recovery. Rotating it into
    # .1 would destroy the only readable copy before the new primary lands.
    return 0 if _COMPANIONS_RECOVERED_FROM_BACKUP else 1


_COMPANIONS_STORE = DURABLE.register(
    durable_state.Adapter(
        name="companions",
        path=lambda: COMPANIONS_FILE,
        decode=_decode_companions,
        encode=lambda: {
            "version": COMPANION_VERSION,
            "players": COMPANION_PLAYERS,
        },
        empty=dict,
        versions=COMPANION_LOADABLE_VERSIONS,
        blocked=durable_state.Ref(
            lambda: COMPANION_FILE_BLOCKED, _set_companions_blocked
        ),
        recovered=durable_state.Ref(
            lambda: _COMPANIONS_RECOVERED_FROM_BACKUP, _set_companions_recovered
        ),
        dirty=durable_state.Ref(lambda: _companions_dirty, _set_companions_dirty),
        reset_recovered_on_open=True,
        open_blocks_default_path_only=True,
        blocked_save_scope="default",
        generations=_companion_generations,
        write=_store_json_write,
    )
)


def load_companions(path=None):
    return _COMPANIONS_STORE.open(path).state


def save_companions(path=None):
    return _COMPANIONS_STORE.save(path)


COMPANION_PLAYERS = load_companions()
_companions_dirty = False


def mark_companions_dirty():
    DURABLE.mark_dirty("companions")


async def companions_save_loop():
    await DURABLE.save_loop("companions", COMPANION_SAVE_SECONDS, expire_breed_offers)


BREED_JOURNAL_FILE_BLOCKED = False


def _set_breed_journal_blocked(value):
    global BREED_JOURNAL_FILE_BLOCKED
    BREED_JOURNAL_FILE_BLOCKED = value


def _decode_breeding_journal(data, source, path):
    return data, None


def _write_breeding_journal_file(path, payload, generations, json_kwargs):
    return _atomic_json_write(path, payload, generations)


# The journal is a write-ahead log with its own commit protocol, so it gets no
# rotation and every save supplies its payload. It still shares the module's
# version gate, blocked flag, dirty policy and atomic writer.
_BREED_JOURNAL_STORE = DURABLE.register(
    durable_state.Adapter(
        name="breeding_journal",
        path=lambda: BREED_JOURNAL_FILE,
        decode=_decode_breeding_journal,
        empty=lambda: None,
        versions=(BREED_JOURNAL_VERSION,),
        # A journal never rotates, so it has no backup generation to read.
        read_generations=lambda: 0,
        quiet_read_errors=True,
        blocked=durable_state.Ref(
            lambda: BREED_JOURNAL_FILE_BLOCKED, _set_breed_journal_blocked
        ),
        generations=lambda: 0,
        write=_write_breeding_journal_file,
        quiet_bad_version=lambda: BREED_JOURNAL_FILE_BLOCKED,
    )
)


def _load_breeding_journal_payload():
    # A foreign version stays on disk untouched: a rollback must still be able
    # to read its pending breeds.
    return _BREED_JOURNAL_STORE.open().state


def _load_breeding_journal():
    payload = _load_breeding_journal_payload()
    if payload is None:
        return []
    raw = payload.get("entries")
    if not isinstance(raw, list):
        return []
    return [
        entry
        for entry in raw
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
        # Settlement calls get_score_entry on both names, which needs a
        # string; a malformed row must not abort startup (#1832).
        and isinstance(entry.get("sender"), str)
        and isinstance(entry.get("target"), str)
    ]


def _breeding_journal_full(entries=None):
    entries = entries if entries is not None else _load_breeding_journal()
    pending = sum(1 for entry in entries if entry.get("state") != "done")
    return pending >= BREED_JOURNAL_MAX_ENTRIES


def _new_lineage_summary():
    return {
        "version": LINEAGE_SUMMARY_VERSION,
        "breeds": 0,
        "max_depth": 0,
        "depth": {},
        "parents": {},
        "owner_depth": {},
    }


def _trim_lineage_names(mapping, limit=None):
    """Keep the best-evidenced names, dropping the tail once over the cap."""
    limit = LINEAGE_SUMMARY_MAX_NAMES if limit is None else limit
    if len(mapping) <= limit:
        return mapping
    kept = sorted(mapping.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return dict(kept)


def _normalize_lineage_summary(raw):
    if not isinstance(raw, dict) or raw.get("version") != LINEAGE_SUMMARY_VERSION:
        return None
    breeds = _finite_int(raw.get("breeds"), minimum=0)
    max_depth = _finite_int(raw.get("max_depth"), minimum=0)
    depth = raw.get("depth")
    parents = raw.get("parents")
    owner_depth = raw.get("owner_depth")
    if breeds is None or max_depth is None:
        return None
    if not all(isinstance(part, dict) for part in (depth, parents, owner_depth)):
        return None
    clean_depth = {}
    for level, count in depth.items():
        key = _finite_int(level, minimum=1)
        value = _finite_int(count, minimum=1)
        if key is not None and value is not None:
            clean_depth[str(key)] = value
    clean_parents = {}
    for name, count in parents.items():
        value = _finite_int(count, minimum=1)
        if isinstance(name, str) and name and value is not None:
            clean_parents[name] = value
    clean_owners = {}
    for name, level in owner_depth.items():
        value = _finite_int(level, minimum=1)
        if isinstance(name, str) and value is not None:
            clean_owners[name] = value
    return {
        "version": LINEAGE_SUMMARY_VERSION,
        "breeds": breeds,
        "max_depth": max_depth,
        "depth": clean_depth,
        "parents": _trim_lineage_names(clean_parents),
        "owner_depth": _trim_lineage_names(clean_owners),
    }


def _lineage_sort_key(entry):
    return (
        _finite_number(entry.get("created_at")) or 0,
        str(entry.get("id") or ""),
    )


def _lineage_apply(summary, sender, target):
    # Depth is the sender's chain length. The target has no accumulated chain
    # of its own; only the offspring owner carries one forward.
    depth = 1 + max(
        summary["owner_depth"].get(sender, 0),
        summary["owner_depth"].get(target, 0),
    )
    summary["breeds"] += 1
    summary["owner_depth"][sender] = max(summary["owner_depth"].get(sender, 0), depth)
    key = str(depth)
    summary["depth"][key] = summary["depth"].get(key, 0) + 1
    summary["max_depth"] = max(summary["max_depth"], depth)
    for parent in (sender, target):
        if parent:
            summary["parents"][parent] = summary["parents"].get(parent, 0) + 1
    summary["parents"] = _trim_lineage_names(summary["parents"])
    summary["owner_depth"] = _trim_lineage_names(summary["owner_depth"])


def _lineage_fact(entry):
    when = _finite_number(entry.get("created_at"))
    return {
        "id": str(entry.get("id") or ""),
        "created_at": 0.0 if when is None else when,
        "sender": str(entry.get("sender") or "").strip().lower(),
        "target": str(entry.get("target") or "").strip().lower(),
    }


def _entry_lineage_fact(entry):
    txid = str(entry.get("id") or "")
    child = entry.get("child")
    if not txid or not isinstance(child, dict):
        return None
    if str(child.get("breed_tx") or "") != txid:
        return None
    return _lineage_fact(entry)


def _accumulate_lineage(summary, entry):
    fact = _entry_lineage_fact(entry)
    if fact is None:
        return False
    _lineage_apply(summary, fact["sender"], fact["target"])
    return True


def _normalize_lineage_facts(raw):
    if not isinstance(raw, list):
        return []
    facts = []
    for item in raw:
        if not isinstance(item, dict) or not str(item.get("id") or ""):
            continue
        fact = _lineage_fact(item)
        facts.append(fact)
    return facts


def _lineage_copy(summary):
    return {
        "version": LINEAGE_SUMMARY_VERSION,
        "breeds": summary["breeds"],
        "max_depth": summary["max_depth"],
        "depth": dict(summary["depth"]),
        "parents": dict(summary["parents"]),
        "owner_depth": dict(summary["owner_depth"]),
    }


def _lineage_state(payload):
    entries = payload.get("entries", []) if payload is not None else []
    if payload is None:
        return _new_lineage_summary(), [], []
    for section in ("lineage_base", "lineage"):
        raw = payload.get(section)
        if not isinstance(raw, dict):
            continue
        version = raw.get("version")
        if isinstance(version, int) and version > LINEAGE_SUMMARY_VERSION:
            # A newer build owns this summary; resetting it here would
            # overwrite its lineage on the next breeding write (#2390).
            # The block persists until an operator repairs the file, so warn
            # on the transition only instead of on every snapshot (#2491).
            if not BREED_JOURNAL_FILE_BLOCKED:
                print(
                    f"Warning: {os.path.basename(BREED_JOURNAL_FILE)} {section} "
                    f"version {version} is newer than supported "
                    f"({LINEAGE_SUMMARY_VERSION}); leaving the file untouched"
                )
            _set_breed_journal_blocked(True)
            return _new_lineage_summary(), None, entries
    if "lineage_base" in payload:
        base = _normalize_lineage_summary(payload.get("lineage_base"))
        facts = _normalize_lineage_facts(payload.get("lineage_rows"))
        return (base if base is not None else _new_lineage_summary()), facts, entries
    if "lineage_rows" in payload:
        # Journals written before rows were folded stored the whole history in
        # both fields, so the summary cannot be replayed on top of the rows.
        facts = _normalize_lineage_facts(payload.get("lineage_rows"))
        return _new_lineage_summary(), facts, entries
    base = _normalize_lineage_summary(payload.get("lineage"))
    if base is None:
        base = _new_lineage_summary()
    return base, None, entries


def _lineage_with_window(base, entries, facts=None):
    """Lifetime history plus the bounded done rows, in their original time order.

    Folded rows keep a compact record of who bred whom and when. Replaying those
    records before the retained rows lets a breed that finishes after a newer
    one still take its depth from the earlier chain.
    """
    summary = _lineage_copy(base)
    if not facts:
        for entry in sorted(_done_lineage_entries(entries), key=_lineage_sort_key):
            _accumulate_lineage(summary, entry)
        return summary
    rows = list(facts)
    for entry in _done_lineage_entries(entries):
        fact = _entry_lineage_fact(entry)
        if fact is not None:
            rows.append(fact)
    for row in sorted(rows, key=_lineage_sort_key):
        _lineage_apply(summary, row["sender"], row["target"])
    return summary


def _done_lineage_entries(entries):
    return [
        entry
        for entry in entries
        if isinstance(entry, dict) and entry.get("state") == "done"
    ]


def _lineage_snapshot_from_summary(summary):
    depth_counts = {int(level): count for level, count in summary["depth"].items()}
    return {
        "breeds": summary["breeds"],
        "parents": len(summary["parents"]),
        "max_depth": summary["max_depth"],
        "depth": [
            {"depth": level, "offspring": depth_counts[level]}
            for level in sorted(depth_counts)
        ],
        "prolific": [
            {"parent": name, "offspring": count}
            for name, count in sorted(
                summary["parents"].items(), key=lambda item: (-item[1], item[0])
            )[:10]
        ],
    }


def _write_breeding_journal(entries):
    pending = [entry for entry in entries if entry.get("state") != "done"]
    # Each begin/finish cycle puts the newest done row first in the file, so
    # sort before slicing or the newest row would be pruned into the summary.
    done = sorted(_done_lineage_entries(entries), key=_lineage_sort_key)
    # A pending entry is the only copy of an unapplied delta. begin_breeding_journal
    # refuses new work at the bound instead of dropping one here.
    room = BREED_JOURNAL_MAX_ENTRIES - len(pending)
    kept_done = done[-room:] if room > 0 else []
    if done and done[-1] not in kept_done:
        # The newest settled row carries the newest treasury snapshot, and
        # the restore reads it by creation time. A journal full of old
        # pending rows must not prune it (#1963).
        kept_done.append(done[-1])
    pruned_done = [entry for entry in done if entry not in kept_done]
    kept = pending + kept_done
    payload = _load_breeding_journal_payload()
    if BREED_JOURNAL_FILE_BLOCKED:
        return False
    base, facts, _ = _lineage_state(payload)
    result = {
        "version": BREED_JOURNAL_VERSION,
        "entries": kept,
    }
    if facts is None:
        # Journals written before compact rows existed only have the summary.
        # Keep their folding rule; their folded rows cannot be replayed.
        for entry in sorted(pruned_done, key=_lineage_sort_key):
            _accumulate_lineage(base, entry)
        result["lineage"] = base
    else:
        facts.extend(_lineage_fact(entry) for entry in pruned_done)
        facts.sort(key=_lineage_sort_key)
        # Rows older than the oldest retained entry can never be replayed
        # before a kept entry, so fold them into the summary once and drop
        # them. Without this the row log grows forever and the whole file is
        # rewritten twice per breed.
        window = sorted(kept, key=_lineage_sort_key)
        cutoff = _lineage_sort_key(window[0]) if window else None
        if cutoff is None:
            fold, facts = facts, []
        else:
            fold = [row for row in facts if _lineage_sort_key(row) < cutoff]
            facts = [row for row in facts if _lineage_sort_key(row) >= cutoff]
        for row in fold:
            _lineage_apply(base, row["sender"], row["target"])
        result["lineage"] = _lineage_with_window(base, [], facts)
        result["lineage_base"] = base
        result["lineage_rows"] = facts
    return _BREED_JOURNAL_STORE.save(payload=result)


def _treasury_preview(amount):
    if amount <= 0:
        return (tax_treasury, tax_collected_lifetime, tax_sunk_lifetime)
    collected = round(tax_collected_lifetime + amount, 2)
    banked = min(amount, max(0.0, TREASURY_RESERVE - tax_treasury))
    sunk = round(amount - banked, 2)
    return (
        round(tax_treasury + banked, 2) if banked else tax_treasury,
        collected,
        round(tax_sunk_lifetime + sunk, 2) if sunk else tax_sunk_lifetime,
    )


def begin_breeding_journal(
    txid, sender, target, sender_cost, target_cost, treasury_after, child, order
):
    """Record the mutation delta before either file is written."""
    entry = {
        "id": txid,
        "state": "pending",
        "created_at": time.time(),
        "order": order,
        "sender": sender.lower(),
        "target": target.lower(),
        "sender_cost": sender_cost,
        "target_cost": target_cost,
        "treasury": {
            "tax_treasury": treasury_after[0],
            "tax_collected_lifetime": treasury_after[1],
            "tax_sunk_lifetime": treasury_after[2],
        },
        "child": child,
    }
    entries = _load_breeding_journal()
    if _breeding_journal_full(entries):
        return None
    entries.append(entry)
    if not _write_breeding_journal(entries):
        return None
    return entry


def _treasury_keys():
    return ("tax_treasury", "tax_collected_lifetime", "tax_sunk_lifetime")


def _apply_treasury_snapshot(snapshot):
    if not isinstance(snapshot, dict):
        return
    for key in _treasury_keys():
        value = _finite_number(snapshot.get(key))
        if value is not None:
            globals()[key] = value


def apply_breeding_delta(entry):
    """Apply one breed delta to live state. Each side applies at most once."""
    txid = entry.get("id")
    sender = entry.get("sender")
    target = entry.get("target")
    if not txid or not sender or not target:
        return False
    for name, cost in (
        (sender, entry.get("sender_cost")),
        (target, entry.get("target_cost")),
    ):
        if not isinstance(cost, int) or cost <= 0:
            return False
        score = get_score_entry(name)
        ids = score.setdefault("breeding_tx_ids", [])
        if not isinstance(ids, list):
            ids = score["breeding_tx_ids"] = []
        if txid not in ids:
            ids.append(txid)
            if len(ids) > 32:
                del ids[0]
            score["breeding_gold_spent"] = score.get("breeding_gold_spent", 0) + cost
    store = _companion_store(sender, create=True)
    if store is None:
        return False
    records = store.setdefault("companions", [])
    if not any(rec.get("breed_tx") == txid for rec in records if isinstance(rec, dict)):
        child = _normalize_companion_record(entry.get("child"))
        if child is None or child.get("breed_tx") != txid:
            return False
        records.append(child)
        store["updated_at"] = time.time()
    _apply_treasury_snapshot(entry.get("treasury"))
    mark_scores_dirty()
    mark_companions_dirty()
    return True


def commit_breeding_journal(entry_id, order=None):
    """Write current state to both files. Try both even if one writer fails."""
    entries = _load_breeding_journal()
    entry = next((row for row in entries if row.get("id") == entry_id), None)
    if entry is None:
        return False
    order = order or entry.get("order") or "scores_first"
    scores_payload = {"version": SCORES_VERSION, "scores": SCORES}
    companions_payload = {"version": COMPANION_VERSION, "players": COMPANION_PLAYERS}
    # A blocked file keeps its on-disk bytes. The pending entry waits for a
    # restart that can read the blocked version.
    if SCORES_FILE_BLOCKED or COMPANION_FILE_BLOCKED:
        print(
            "Warning: a breeding state file is blocked by an unsupported "
            "version; its journal entry stays pending",
            flush=True,
        )

    def write_scores():
        return _SCORES_STORE.save(payload=scores_payload)

    def write_companions():
        return _COMPANIONS_STORE.save(payload=companions_payload)

    # The stores run the same generation, block and on_saved steps as every
    # other save, so a breed cannot rotate the scores backup at breed speed,
    # skip the recovery cleanup, or leave the dirty flags behind (#1586).
    if order == "companions_first":
        companions_ok = write_companions()
        scores_ok = write_scores()
    else:
        scores_ok = write_scores()
        companions_ok = write_companions()
    return scores_ok and companions_ok


def finish_breeding_journal(entry_id, done=True):
    entries = _load_breeding_journal()
    for entry in entries:
        if entry.get("id") == entry_id:
            entry["state"] = "done" if done else "pending"
            return _write_breeding_journal(entries)
    return False


def _newest_breeding_treasury(entries):
    """Pick the latest cumulative snapshot; pending rows are stored before done ones."""
    newest = None
    newest_at = None
    for entry in entries:
        snapshot = entry.get("treasury")
        if not isinstance(snapshot, dict):
            continue
        when = _finite_number(entry.get("created_at"))
        when = float("-inf") if when is None else when
        if newest is None or when >= newest_at:
            newest, newest_at = snapshot, when
    return newest


def reconcile_breeding_journal():
    """Replay pending deltas onto current state so a restart keeps both sides."""
    global _scores_dirty, _companions_dirty
    entries = _load_breeding_journal()
    replayed = 0
    failed = 0
    for entry in entries:
        if entry.get("state") != "pending" or not apply_breeding_delta(entry):
            continue
        if not commit_breeding_journal(entry["id"]):
            failed += 1
            continue
        entry["state"] = "done"
        replayed += 1
    # A later breed can be done while an older one stays pending. Each snapshot
    # is cumulative, so replaying the old one must not undo the later credit.
    newest = _newest_breeding_treasury(entries)
    if newest is not None:
        _apply_treasury_snapshot(newest)
    if replayed:
        _write_breeding_journal(entries)
    if replayed and not failed:
        _scores_dirty = False
        _companions_dirty = False
    return replayed


GUILD_RANKS = ("leader", "officer", "member")

GUILD_VERB_MIN_RANK = {
    "invite": "officer",
    "kick": "officer",
    "promote": "leader",
    "demote": "leader",
    "disband": "leader",
    "deposit": "member",
    "withdraw": "officer",
}

# Every verb a guild can re-rank, and the rank it needs when the guild has not
# said otherwise (#600). A guild stores overrides only, so a record written
# before this existed behaves exactly as it did. `permissions` and the audit
# are deliberately absent: a guild must not be able to let a member rewrite the
# permission table or silence the log. `disband` is absent for a different
# reason: it pays the caller the whole vault, so re-ranking it would hand the
# treasury to whoever can type the command.
#
# These live here, above load_guilds, because the loader normalises records at
# import time and used to call a helper defined six thousand lines below it.
GUILD_PERMISSION_VERBS = tuple(
    verb for verb in GUILD_VERB_MIN_RANK if verb != "disband"
) + ("transfer",)
GUILD_PERMISSION_DEFAULTS = dict(GUILD_VERB_MIN_RANK, transfer="leader")
GUILD_TRANSFER_TTL_SECONDS = 3600
GUILD_TRANSFER_MAX_PENDING = 20
# One guild cannot fill another's queue (or its audit log) on its own; the
# queue cap alone would let a single sender take every slot.
GUILD_TRANSFER_MAX_PER_PAIR = 3
# A proposal also writes a row into the target's audit log, so the per-pair cap
# bounds one actor, not the aggregate: founding a guild is free, and enough
# throwaway guilds can push a real vault history out of the 500-row log. Bound
# the rows written per day, per pair and per target.
GUILD_TRANSFER_INCOMING_WINDOW_SECONDS = 86400
GUILD_TRANSFER_MAX_INCOMING_PER_PAIR = 10
GUILD_TRANSFER_MAX_INCOMING_PER_TARGET = 20


def _guild_permissions(guild):
    """The guild's own overrides, filtered to verbs and ranks that exist."""
    out = {}
    raw = guild.get("permissions") if isinstance(guild, dict) else None
    if isinstance(raw, dict):
        for verb, rank in raw.items():
            if verb in GUILD_PERMISSION_VERBS and rank in GUILD_RANKS:
                out[verb] = rank
    return out


def new_guild_record(guild_id, name, founder, created_ts=None):
    ts = time.time() if created_ts is None else float(created_ts)
    name = str(name).strip()
    founder = str(founder).strip()
    return {
        "id": int(guild_id),
        "name": name,
        "name_key": name_key(name),
        "founder": founder,
        "created_ts": ts,
        "members": {name_key(founder): {"rank": "leader", "joined_ts": ts}},
        "vault_gold": 0,
        "vault_items": [],
        "vault_gathered": {},
        "audit": [],
        "permissions": {},
        "withdrawn_today": {"day": "", "gold": 0, "items": 0},
    }


def _guild_audit_trim(entries):
    """Newest GUILD_AUDIT_CAP rows with a bounded int seq; the rest is junk."""
    if not isinstance(entries, list):
        return []
    rows = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        seq = _finite_int(entry.get("seq", 0), minimum=0, maximum=GUILD_AUDIT_SEQ_MAX)
        if seq is None:
            continue
        entry["seq"] = seq
        # One unrepresentable row used to make 'guild audit' raise forever
        # (#1709). A timestamp outside localtime's range becomes 0.
        ts = _finite_number(entry.get("ts", 0) or 0)
        entry["ts"] = 0.0 if ts is None or not 0 <= ts <= GUILD_AUDIT_TS_MAX else ts
        rows.append(entry)
    return rows[-GUILD_AUDIT_CAP:]


def _normalize_guild_record(guild_id, rec):
    if not isinstance(rec, dict):
        return None
    name = str(rec.get("name") or "").strip()
    if not name:
        return None
    created_ts = _finite_number(rec.get("created_ts", 0) or 0)
    if created_ts is None:
        created_ts = 0.0
    members = {}
    raw_members = rec.get("members")
    if isinstance(raw_members, dict):
        for key, row in raw_members.items():
            if not isinstance(row, dict):
                continue
            rank = str(row.get("rank") or "member")
            if rank not in GUILD_RANKS:
                rank = "member"
            joined_ts = _finite_number(row.get("joined_ts", 0) or 0)
            if joined_ts is None:
                joined_ts = 0.0
            members[name_key(key)] = {"rank": rank, "joined_ts": joined_ts}
    vault_gold = _finite_int(
        rec.get("vault_gold", 0) or 0, minimum=0, maximum=COIN_FIELD_MAX
    )
    if vault_gold is None:
        _warn_coin("guilds", "vault_gold", rec.get("vault_gold"), "set to 0")
        vault_gold = 0
    raw_items = rec.get("vault_items")
    vault_items = (
        [i for i in raw_items if isinstance(i, str)]
        if isinstance(raw_items, list)
        else []
    )
    # Harvest provenance per vault stack: a saved marker never exceeds the
    # units actually in the vault (#1708).
    vault_gathered = {}
    raw_gathered = rec.get("vault_gathered")
    if isinstance(raw_gathered, dict):
        for iid, count in raw_gathered.items():
            if not isinstance(iid, str):
                continue
            kept = _finite_int(count, minimum=0)
            if kept:
                vault_gathered[iid] = min(kept, vault_items.count(iid))
    audit = _guild_audit_trim(rec.get("audit"))
    withdrawn = rec.get("withdrawn_today")
    if not isinstance(withdrawn, dict):
        withdrawn = {}
    withdrawn_gold = _finite_int(withdrawn.get("gold", 0) or 0, minimum=0)
    if withdrawn_gold is None:
        withdrawn_gold = 0
    withdrawn_items = _finite_int(withdrawn.get("items", 0) or 0, minimum=0)
    if withdrawn_items is None:
        withdrawn_items = 0
    return {
        "id": int(guild_id),
        "name": name,
        "name_key": name_key(name),
        "founder": str(rec.get("founder") or "").strip(),
        "created_ts": created_ts,
        "members": members,
        "vault_gold": vault_gold,
        "vault_items": vault_items,
        "vault_gathered": vault_gathered,
        "audit": audit,
        "permissions": _guild_permissions({"permissions": rec.get("permissions")}),
        "withdrawn_today": {
            "day": str(withdrawn.get("day") or ""),
            "gold": withdrawn_gold,
            "items": withdrawn_items,
        },
    }


def _rebuild_guild_index():
    # Membership lives in the guild record; this index is derived state,
    # rebuilt from the records and never persisted on its own.
    GUILD_BY_MEMBER.clear()
    for guild_id in sorted(GUILDS):
        for member_key in GUILDS[guild_id].get("members") or {}:
            GUILD_BY_MEMBER.setdefault(member_key, guild_id)


GUILDS_FILE_BLOCKED = False
_GUILDS_RECOVERED_FROM_BACKUP = False
GUILD_ID_COLLISIONS = 0
_GUILDS_PENDING_CLEANUP = None


FREIGHT_FILE_BLOCKED = False
_FREIGHT_RECOVERED_FROM_BACKUP = False
FREIGHT = {}
FREIGHT_STAT_KEYS = (
    "posted",
    "accepted",
    "delivered",
    "cancelled",
    "expired",
    "lost",
    "deposits_forfeited",
    "fee_paid",
    "station_posted",
    "station_fee_paid",
    "bonus_paid",
)
FREIGHT_STATS = {key: 0 for key in FREIGHT_STAT_KEYS}
_freight_counter = itertools.count(1)
_freight_dirty = False
_freight_station_at = 0.0
FREIGHT_DUPLICATE_IDS = 0
_FREIGHT_PENDING_CLEANUP = None

FREIGHT_FIELDS = (
    "id",
    "poster",
    "poster_kind",
    "hauler",
    "origin",
    "destination",
    "items",
    "fee",
    "deposit",
    "bonus",
    "bonus_until",
    "posted_at",
    "expires_at",
    "state",
    "refund",
    "delivered_at",
    "lost_at",
    "gathered_items",
)


def _freight_identity(name):
    """Login, guild and market keys are lower; freight must match (#977)."""
    return str(name or "").strip().lower()


def _normalize_freight_record(row):
    if not isinstance(row, dict):
        return None
    rec = {key: row.get(key) for key in FREIGHT_FIELDS}
    # Migrate rows saved before identities were normalized: mixed-case keys
    # used to lock a relogged poster out of their own contract.
    rec["poster"] = _freight_identity(rec.get("poster"))
    if rec.get("hauler") is not None:
        rec["hauler"] = _freight_identity(rec["hauler"])
    # Station consignments have no player wallet behind them, so the kind has
    # to survive a save/load or a restart would refund them to nobody.
    rec["poster_kind"] = "station" if row.get("poster_kind") == "station" else "player"
    rec["id"] = _finite_int(rec.get("id") or 0)
    if rec["id"] is None or rec["id"] <= 0:
        return None
    for key in ("fee", "deposit", "bonus"):
        value = _finite_int(rec.get(key) or 0, minimum=0, maximum=FREIGHT_MAX_GOLD)
        if value is None:
            return None
        rec[key] = value
    # A lost contract refunds fee + deposit + bonus, so the refund bound is
    # that sum, not one field's bound (#1964).
    refund = _finite_int(
        rec.get("refund") or 0,
        minimum=0,
        maximum=rec["fee"] + rec["deposit"] + rec["bonus"],
    )
    if refund is None:
        return None
    rec["refund"] = refund
    for key in ("bonus_until", "posted_at", "expires_at", "delivered_at", "lost_at"):
        value = _finite_number(rec.get(key) or 0)
        if value is None:
            return None
        rec[key] = value
    now = time.time()
    deadline_cap = now + FREIGHT_TTL_SECONDS + FREIGHT_TIME_SKEW_SECONDS
    if (
        rec["posted_at"] > now + FREIGHT_TIME_SKEW_SECONDS
        or rec["expires_at"] > deadline_cap
        or rec["bonus_until"] > deadline_cap
    ):
        return None
    items = rec.get("items")
    if not isinstance(items, list):
        return None
    # The post path caps a package at FREIGHT_MAX_PACKAGE_UNITS, and the claim
    # pays every unit, so a persisted row can never legitimately hold more
    # (#2062).
    rec["items"] = [str(iid) for iid in items if isinstance(iid, str)][
        :FREIGHT_MAX_PACKAGE_UNITS
    ]
    gathered = rec.get("gathered_items")
    # A genuine loss drops the units before claim, so items is empty while the
    # marker still describes units that left the poster's pack as harvests.
    keep_empty = rec["state"] in ("lost", "expired")
    rec["gathered_items"] = (
        [
            iid
            for iid in gathered
            if isinstance(iid, str) and (iid in rec["items"] or keep_empty)
        ]
        if isinstance(gathered, list)
        else []
    )
    # Empty items belong to a terminal row with a refund owed to an offline
    # poster, or to a station delivery whose goods landed on arrival.
    if not rec["items"] and not (
        (rec["state"] in ("lost", "expired") and rec["refund"] > 0)
        or (rec["state"] == "delivered" and rec["poster_kind"] == "station")
    ):
        return None
    if rec.get("state") not in ("open", "carried", "delivered", "expired", "lost"):
        return None
    escrow = rec["fee"] + rec["deposit"] + rec["bonus"]
    if rec["state"] in ("open", "carried"):
        allowed = 0
    elif rec["state"] == "expired":
        allowed = rec["fee"] + rec["bonus"]
    elif rec["state"] == "delivered":
        allowed = rec["bonus"]
    else:
        allowed = escrow
    if rec["refund"] > allowed:
        return None
    for key in ("poster", "origin", "destination"):
        if not isinstance(rec.get(key), str) or not rec[key]:
            return None
    if rec.get("hauler") is not None and not isinstance(rec["hauler"], str):
        rec["hauler"] = None
    return rec


def _save_freight_rows(path, rows, stats):
    return _atomic_json_write(
        path,
        {"version": FREIGHT_VERSION, "contracts": rows, "stats": stats},
        generations=0,
    )


def _distinct_recovery(rows, retained):
    """Only the first copy of a persisted row can be paid out (#1239)."""
    chosen = []
    for row in rows:
        key = row.get("id") if isinstance(row, dict) else None
        if key is not None:
            try:
                if row == retained.get(key):
                    continue
            except TypeError:
                # An unhashable persisted id cannot be a retained key.
                pass
        if row in chosen:
            continue
        chosen.append(row)
    return chosen


def _freight_recovery_money(row):
    """Escrow a rejected row could have held, or zero when it cannot be trusted."""
    # A contract may be posted with a fee up to FREIGHT_MAX_GOLD, so the
    # recovery bound must match it or legitimate escrow is forfeited (#1964).
    money = {
        key: _finite_int(row.get(key), minimum=0, maximum=FREIGHT_MAX_GOLD)
        for key in ("fee", "deposit", "bonus")
    }
    if any(value is None for value in money.values()):
        return {key: 0 for key in ("fee", "deposit", "bonus", "refund")}
    # A lost contract refunds fee + deposit + bonus, past one field's bound.
    refund = _finite_int(row.get("refund"), minimum=0)
    if refund is None:
        return {key: 0 for key in ("fee", "deposit", "bonus", "refund")}
    money["refund"] = min(refund, money["fee"] + money["deposit"] + money["bonus"])
    expected = max(1, money["fee"] * FREIGHT_DEPOSIT_PCT // 100) if money["fee"] else 0
    if money["deposit"] != expected:
        return {key: 0 for key in money}
    return money


def _recover_freight_row(row, claim=None):
    """Bank goods and escrow a rejected row still owes, not what it claims."""
    if not isinstance(row, dict):
        # Nothing durable to keep, so the caller settles no claim for it and
        # the sidecar can retire instead of waiting for claim "0" (#2147).
        return None
    raw_items = row.get("items")
    items = (
        [
            iid
            for iid in raw_items[:FREIGHT_MAX_PACKAGE_UNITS]
            if isinstance(iid, str) and iid
        ]
        if isinstance(raw_items, list)
        else []
    )
    raw_gathered = row.get("gathered_items")
    gathered = (
        [iid for iid in raw_gathered if isinstance(iid, str)]
        if isinstance(raw_gathered, list)
        else []
    )
    if row.get("poster_kind") == "station":
        # A station took these units off the origin floor, so a rejected row
        # puts them back there instead of banking goods nobody owns (#1386).
        origin = row.get("origin")
        if isinstance(origin, str) and origin in ROOMS:
            _freight_drop_package(origin, items, gathered)
        # The ground is not persisted, so there is no durable claim to keep.
        return None
    poster = _freight_identity(row.get("poster"))
    if not poster:
        return None
    state = row.get("state")
    if state not in ("open", "carried", "delivered", "expired", "lost"):
        state = "open"
    money = _freight_recovery_money(row)
    entry = get_score_entry(poster)
    held = None
    if state == "carried":
        hauler = _freight_identity(row.get("hauler"))
        if hauler and hauler != poster:
            held = get_score_entry(hauler)
    entries = [entry] if held is None else [entry, held]
    if claim is not None and not _recovery_unclaimed(entries, claim):
        return claim
    if items:
        entry.setdefault("item_bank", []).extend(items)
        for iid in items:
            if iid in gathered:
                gathered.remove(iid)
                _credit_gathered(poster, iid, 1)
    # Each branch mirrors the settlement the same state would have reached if
    # the row had stayed loaded. Delivered already paid the hauler, and a loss
    # forfeits the deposit, so neither pays it out twice.
    if state in ("open", "carried"):
        owed = money["fee"] + money["bonus"]
    elif state == "expired":
        owed = min(money["refund"], money["fee"] + money["bonus"])
    elif state == "delivered":
        owed = min(money["refund"], money["bonus"])
    else:
        owed = min(money["refund"], money["fee"] + money["deposit"] + money["bonus"])
    if held is not None:
        held["gold_bank"] = held.get("gold_bank", 0) + money["deposit"]
    if owed:
        entry["gold_bank"] = entry.get("gold_bank", 0) + owed
    if claim is not None:
        for target in entries:
            _recovery_record(target, claim)
    mark_scores_dirty()
    return claim


def _settle_freight_rows(rows, claims=None):
    satisfied = set()
    for index, row in enumerate(rows):
        claim = claims[index] if claims is not None else None
        done = _recover_freight_row(row, claim)
        if done is not None:
            satisfied.add(done)
    mark_freight_dirty()
    return satisfied


def _decode_freight(data, source, path):
    global _freight_counter, FREIGHT_DUPLICATE_IDS
    # Check before stats: a torn envelope must not leak counters from a file
    # that is never loaded (#1587).
    if _torn_collection(data, "contracts", list, source):
        return durable_state.RETRY
    stats = data.get("stats")
    if isinstance(stats, dict):
        for key in FREIGHT_STAT_KEYS:
            value = _finite_int(stats.get(key), minimum=0)
            if value is not None:
                FREIGHT_STATS[key] = value
    raw = data.get("contracts")
    if not isinstance(raw, list):
        return {}, None
    loaded = {}
    rejected = []
    duplicates = []
    # Rows past the cap are dropped from memory, but they still hold goods and
    # escrow. They go through the same journal as rejected rows instead of
    # vanishing (#1713).
    kept_start = max(0, len(raw) - FREIGHT_MAX_CONTRACTS)
    over_cap = raw[:kept_start]
    if over_cap:
        print(
            f"Warning: {os.path.basename(source)} has more than "
            f"{FREIGHT_MAX_CONTRACTS} freight contracts; recovering the oldest"
        )
    for row in raw[kept_start:]:
        rec = _normalize_freight_record(row)
        if rec is None:
            rejected.append(row)
            continue
        if rec["poster_kind"] == "station" and rec["items"]:
            # Station packages are ground stock and the ground is not saved:
            # a reload re-seeds their origin, so keeping a package that still
            # holds units would duplicate them (#1400).
            mark_freight_dirty()
            continue
        if rec["id"] in loaded:
            # First row wins. The later row is cleaned from disk and its goods
            # and escrow are banked, so neither contract disappears silently.
            duplicates.append(rec)
            continue
        loaded[rec["id"]] = rec
    if duplicates:
        FREIGHT_DUPLICATE_IDS += len(duplicates)
        print(
            f"Warning: {os.path.basename(source)} has duplicate freight "
            f"contract ids; keeping the first row and recovering the rest"
        )
    recovery = None
    if rejected or duplicates or over_cap:
        # A dropped row whose id is still live is a stale copy of the kept
        # property, so it is discarded instead of refunded (#1713). The id can
        # be raw garbage here, which has no kept row and stays journaled.
        dropped = []
        for row in over_cap:
            try:
                retained = isinstance(row, dict) and row.get("id") in loaded
            except TypeError:
                retained = False
            if not retained:
                dropped.append(row)
        # One journal row per distinct state: _recovery_claims makes equal
        # rows distinct by occurrence, so a duplicated rejected row would pay
        # its escrow twice (#1778).
        rows = _distinct_recovery(rejected + dropped + duplicates, loaded)
        clean_rows = list(loaded.values())
        clean_stats = dict(FREIGHT_STATS)
        # The rejected rows are journaled before they leave disk and their
        # payout carries a claim, so a crash cannot lose or repeat it (#1485).
        recovery = _journaled_recovery(
            "freight",
            source,
            {
                "version": FREIGHT_VERSION,
                "contracts": clean_rows,
                "stats": clean_stats,
            },
            rows,
            lambda claims: _settle_freight_rows(rows, claims),
            write=lambda: _save_freight_rows(source, clean_rows, clean_stats),
        )
    _freight_counter = itertools.count(max(loaded) + 1 if loaded else 1)
    return loaded, recovery


def _set_freight_blocked(value):
    global FREIGHT_FILE_BLOCKED
    FREIGHT_FILE_BLOCKED = value


def _set_freight_recovered(value):
    global _FREIGHT_RECOVERED_FROM_BACKUP
    _FREIGHT_RECOVERED_FROM_BACKUP = value


def _set_freight_dirty(value):
    global _freight_dirty
    _freight_dirty = value


def _set_freight_pending(value):
    global _FREIGHT_PENDING_CLEANUP
    _FREIGHT_PENDING_CLEANUP = value


def _freight_generations():
    # The primary is still corrupt after a backup recovery. Rotating it into
    # .1 would destroy the only readable copy before the new primary lands.
    return 0 if _FREIGHT_RECOVERED_FROM_BACKUP else 1


def _freight_payload():
    return {
        "version": FREIGHT_VERSION,
        # A station consignment that still holds units is ground stock, and
        # the ground is not persisted: saving it would duplicate it on the
        # next load (#1400). Terminal station rows hold none and stay.
        "contracts": [
            rec
            for rec in FREIGHT.values()
            if not (rec.get("poster_kind") == "station" and rec.get("items"))
        ][-FREIGHT_MAX_CONTRACTS:],
        "stats": FREIGHT_STATS,
    }


_FREIGHT_STORE = DURABLE.register(
    durable_state.Adapter(
        name="freight",
        path=lambda: FREIGHT_FILE,
        decode=_decode_freight,
        encode=_freight_payload,
        empty=dict,
        versions=(FREIGHT_VERSION,),
        blocked=durable_state.Ref(lambda: FREIGHT_FILE_BLOCKED, _set_freight_blocked),
        recovered=durable_state.Ref(
            lambda: _FREIGHT_RECOVERED_FROM_BACKUP, _set_freight_recovered
        ),
        dirty=durable_state.Ref(lambda: _freight_dirty, _set_freight_dirty),
        pending=durable_state.Ref(
            lambda: _FREIGHT_PENDING_CLEANUP, _set_freight_pending
        ),
        generations=_freight_generations,
        clear_dirty_on_save=True,
        json_kwargs={"separators": (",", ":")},
    )
)


def load_freight(path=None):
    return _FREIGHT_STORE.open(path).state


def save_freight(path=None):
    return _FREIGHT_STORE.save(path)


def mark_freight_dirty():
    DURABLE.mark_dirty("freight")


async def freight_save_loop():
    await DURABLE.save_loop("freight", 30)


GUILD_TRANSFERS = {}
# Offers made in the last day, per target guild: what has been written to their
# queue and their audit, which the wait cap above does not limit.
GUILD_TRANSFER_INCOMING = {}
_guild_transfer_ids = itertools.count(1)
GUILD_TRANSFERS_COMPLETED = 0
GUILD_TRANSFERS_EXPIRED = 0
GUILD_GOLD_TRANSFERRED = 0


def _valid_guild_transfer(row, tid):
    if not isinstance(row, dict) or row.get("id") != tid:
        return False
    for key in ("from", "to", "amount"):
        value = row.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            return False
    if not all(isinstance(row.get(key), str) for key in ("from_key", "to_key", "by")):
        return False
    ts = row.get("ts")
    return (
        isinstance(ts, (int, float))
        and not isinstance(ts, bool)
        and _finite_number(ts) is not None
    )


def _guild_recovery_owner(record):
    """Leader key, or the founder when no leader is recorded (#1234).

    The guild name identifies the vault, not a player account, so it is never
    used as an owner.
    """
    members = record.get("members")
    if isinstance(members, dict):
        leaders = sorted(
            str(key).strip().lower()
            for key, row in members.items()
            if isinstance(row, dict)
            and row.get("rank") == "leader"
            and str(key).strip()
        )
        if leaders:
            return leaders[0]
    return str(record.get("founder") or "").strip().lower() or None


def _recover_duplicate_guild(record, claim=None):
    """Bank a colliding guild's vault so its stored property stays reachable."""
    owner = _guild_recovery_owner(record)
    if not owner:
        return None
    entry = get_score_entry(owner)
    if claim is not None and _recovery_claimed(entry, claim):
        return claim
    gold = _finite_int(record.get("vault_gold"), minimum=0)
    if gold:
        entry["gold_bank"] = entry.get("gold_bank", 0) + gold
    items = record.get("vault_items")
    if isinstance(items, list):
        entry.setdefault("item_bank", []).extend(
            iid for iid in items if isinstance(iid, str) and iid
        )
    if claim is not None:
        _recovery_record(entry, claim)
    mark_scores_dirty()
    return claim


def _settle_guild_rows(rows, claims=None):
    satisfied = set()
    for index, record in enumerate(rows):
        claim = claims[index] if claims is not None else None
        done = _recover_duplicate_guild(record, claim)
        if done is not None:
            satisfied.add(done)
    return satisfied


def _reset_guild_transfers():
    global GUILD_TRANSFERS, GUILD_TRANSFER_INCOMING, _guild_transfer_ids
    global GUILD_TRANSFERS_COMPLETED, GUILD_TRANSFERS_EXPIRED, GUILD_GOLD_TRANSFERRED
    GUILD_TRANSFERS = {}
    GUILD_TRANSFER_INCOMING = {}
    GUILD_TRANSFERS_COMPLETED = 0
    GUILD_TRANSFERS_EXPIRED = 0
    GUILD_GOLD_TRANSFERRED = 0
    _guild_transfer_ids = itertools.count(1)


def _decode_guilds(data, source, path):
    global GUILD_ID_COLLISIONS, _guild_transfer_ids
    global GUILD_TRANSFERS_COMPLETED, GUILD_TRANSFERS_EXPIRED, GUILD_GOLD_TRANSFERRED
    if _torn_collection(data, "guilds", dict, source):
        return durable_state.RETRY
    # Every collection of the envelope is checked, not just the main one: a
    # torn secondary would load empty and the next save would persist it
    # over the readable backup (#1967).
    if _torn_collection(data, "tombstones", list, source):
        return durable_state.RETRY
    if _torn_collection(data, "transfers", dict, source):
        return durable_state.RETRY
    if _torn_collection(data, "transfer_stats", dict, source):
        return durable_state.RETRY
    if _torn_collection(data, "transfer_incoming", dict, source):
        return durable_state.RETRY
    guilds = {}
    duplicates = []
    torn_members = []
    raw_guilds = data.get("guilds")
    if isinstance(raw_guilds, dict):
        for key, rec in raw_guilds.items():
            try:
                guild_id = int(key)
            except (TypeError, ValueError):
                continue
            record = _normalize_guild_record(guild_id, rec)
            if record is None:
                continue
            if (
                isinstance(rec, dict)
                and "members" in rec
                and not isinstance(rec["members"], dict)
            ):
                # Kept, it would be a guild nobody can invite to or open, with
                # its vault locked forever. Bank that vault like a duplicate
                # row's and free the slot (#2023), but only when an owner
                # resolves: deleting the row would delete the vault with it.
                if _guild_recovery_owner(record):
                    torn_members.append(record)
                    continue
                if guild_id in guilds:
                    print(
                        f"Warning: {os.path.basename(source)} guild {guild_id} has a "
                        "torn members map, no founder and a kept id; its vault "
                        "cannot be returned"
                    )
                    continue
                print(
                    f"Warning: {os.path.basename(source)} guild {guild_id} has a "
                    "torn members map and no founder; keeping its vault"
                )
                guilds[guild_id] = record
                continue
            if guild_id in guilds:
                # The first key wins. The later record is cleaned from
                # disk and its vault is banked to a real player.
                duplicates.append(record)
                continue
            guilds[guild_id] = record
    if duplicates:
        GUILD_ID_COLLISIONS += len(duplicates)
        print(
            f"Warning: {os.path.basename(source)} has guild keys that "
            f"normalize to the same id; keeping the first row and banking the rest"
        )
    if torn_members:
        print(
            f"Warning: {os.path.basename(source)} has guild rows with a torn "
            "members map; banking their vaults"
        )
    raw_tombstones = data.get("tombstones")
    tombstones = []
    if isinstance(raw_tombstones, list):
        now = time.time()
        for row in raw_tombstones:
            if not isinstance(row, dict):
                continue
            key = row.get("name_key")
            if not isinstance(key, str) or not key.strip():
                continue
            ts = _finite_number(row.get("disbanded_ts"))
            if ts is None or ts > now + GUILD_TIME_SKEW_SECONDS:
                continue
            tombstones.append(
                {
                    "name": str(row.get("name") or key),
                    "name_key": key.strip().lower(),
                    "disbanded_ts": ts,
                }
            )
    raw_transfers = data.get("transfers")
    if isinstance(raw_transfers, dict):
        for key, row in raw_transfers.items():
            try:
                tid = int(key)
            except (TypeError, ValueError):
                continue
            if _valid_guild_transfer(row, tid):
                GUILD_TRANSFERS[tid] = row
        _guild_transfer_ids = itertools.count(max(GUILD_TRANSFERS, default=0) + 1)
    raw_incoming = data.get("transfer_incoming")
    if isinstance(raw_incoming, dict):
        now = time.time()
        for key, rows in raw_incoming.items():
            try:
                gid = int(key)
            except (TypeError, ValueError):
                continue
            if not isinstance(rows, list):
                continue
            kept = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                ts = _finite_number(row.get("ts"))
                source_id = row.get("from")
                if (
                    ts is None
                    or ts > now + GUILD_TIME_SKEW_SECONDS
                    or not isinstance(source_id, int)
                    or isinstance(source_id, bool)
                    or source_id <= 0
                ):
                    continue
                clean = dict(row)
                clean["ts"] = ts
                kept.append(clean)
            if kept:
                GUILD_TRANSFER_INCOMING[gid] = kept
    stats = data.get("transfer_stats")
    if isinstance(stats, dict):
        for name in ("completed", "expired"):
            value = stats.get(name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                continue
            if name == "completed":
                GUILD_TRANSFERS_COMPLETED = value
            else:
                GUILD_TRANSFERS_EXPIRED = value
        gold = stats.get("gold_transferred")
        if isinstance(gold, (int, float)) and not isinstance(gold, bool) and gold >= 0:
            GUILD_GOLD_TRANSFERRED = gold
    recovery = None
    if duplicates or torn_members:
        clean = dict(data)
        clean["guilds"] = {str(gid): rec for gid, rec in guilds.items()}
        # An identical row is the same persisted vault, not a second one.
        rows = _distinct_recovery(duplicates + torn_members, guilds)
        recovery = _journaled_recovery(
            "guilds",
            source,
            clean,
            rows,
            lambda claims: _settle_guild_rows(rows, claims),
            write=lambda: _atomic_json_write(source, clean, generations=0),
        )
    return (guilds, tombstones), recovery


def _set_guilds_blocked(value):
    global GUILDS_FILE_BLOCKED
    GUILDS_FILE_BLOCKED = value


def _set_guilds_recovered(value):
    global _GUILDS_RECOVERED_FROM_BACKUP
    _GUILDS_RECOVERED_FROM_BACKUP = value


def _set_guilds_dirty(value):
    global _guilds_dirty
    _guilds_dirty = value


def _set_guilds_pending(value):
    global _GUILDS_PENDING_CLEANUP
    _GUILDS_PENDING_CLEANUP = value


def _guild_generations():
    return 0 if _GUILDS_RECOVERED_FROM_BACKUP else 1


def _guilds_payload():
    return {
        "version": GUILD_VERSION,
        "guilds": GUILDS,
        "tombstones": GUILD_TOMBSTONES,
        "transfers": GUILD_TRANSFERS,
        "transfer_incoming": GUILD_TRANSFER_INCOMING,
        "transfer_stats": {
            "completed": GUILD_TRANSFERS_COMPLETED,
            "expired": GUILD_TRANSFERS_EXPIRED,
            "gold_transferred": GUILD_GOLD_TRANSFERRED,
        },
    }


_GUILDS_BACKUP_PURGE = False


def _guilds_saved():
    """Purge the pre-dissolve backup once a save replaced the primary.

    A save rotates the previous primary into .1, where open would restore a
    disbanded guild and pay its vault a second time (#1885). A failed first
    save leaves the flag set, so the save loop's retry purges after it lands.
    """
    global _GUILDS_BACKUP_PURGE
    if _GUILDS_BACKUP_PURGE and _GUILDS_STORE.purge_backup():
        _GUILDS_BACKUP_PURGE = False


_GUILDS_STORE = DURABLE.register(
    durable_state.Adapter(
        name="guilds",
        path=lambda: GUILDS_FILE,
        decode=_decode_guilds,
        encode=_guilds_payload,
        empty=lambda: ({}, []),
        versions=(GUILD_VERSION,),
        blocked=durable_state.Ref(lambda: GUILDS_FILE_BLOCKED, _set_guilds_blocked),
        recovered=durable_state.Ref(
            lambda: _GUILDS_RECOVERED_FROM_BACKUP, _set_guilds_recovered
        ),
        dirty=durable_state.Ref(lambda: _guilds_dirty, _set_guilds_dirty),
        pending=durable_state.Ref(lambda: _GUILDS_PENDING_CLEANUP, _set_guilds_pending),
        generations=_guild_generations,
        on_open_start=_reset_guild_transfers,
        on_saved=_guilds_saved,
    )
)


def load_guilds(path=None):
    return _GUILDS_STORE.open(path).state


def save_guilds(path=None):
    return _GUILDS_STORE.save(path)


GUILD_BY_MEMBER = {}

_guilds_dirty = False


def mark_guilds_dirty():
    DURABLE.mark_dirty("guilds")


async def guilds_save_loop():
    await DURABLE.save_loop("guilds", GUILD_SAVE_SECONDS)


GUILD_VAULT_GOLD_IN_TOTAL = 0
GUILD_VAULT_GOLD_OUT_TOTAL = 0
GUILD_AUDIT_ENTRIES_WRITTEN = 0
guild_feed = deque(maxlen=50)
_pending_guild_invites = {}


def guild_telemetry():
    _guild_transfer_prune()
    online = {name_key(p.name) for p in players.values() if p.logged_in and p.name}
    members_total = 0
    online_members = 0
    largest = 0
    vault_gold_total = 0
    vault_items_total = 0
    audit_entries = 0
    for record in GUILDS.values():
        members = record.get("members") or {}
        members_total += len(members)
        online_members += sum(1 for key in members if key in online)
        largest = max(largest, len(members))
        vault_gold_total += int(record.get("vault_gold", 0) or 0)
        vault_items_total += len(record.get("vault_items") or [])
        audit_entries += len(record.get("audit") or [])
    return {
        "count": len(GUILDS),
        "members_total": members_total,
        "online_members": online_members,
        "largest": largest,
        "vault_gold_total": vault_gold_total,
        "vault_items_total": vault_items_total,
        "invites_pending": len(_pending_guild_invites),
        "audit_entries": audit_entries,
        "vault_gold_in_total": GUILD_VAULT_GOLD_IN_TOTAL,
        "vault_gold_out_total": GUILD_VAULT_GOLD_OUT_TOTAL,
        "audit_entries_written": GUILD_AUDIT_ENTRIES_WRITTEN,
        "transfers_pending": len(GUILD_TRANSFERS),
        "transfers_completed": GUILD_TRANSFERS_COMPLETED,
        "transfers_expired": GUILD_TRANSFERS_EXPIRED,
        "gold_transferred": GUILD_GOLD_TRANSFERRED,
        "permissions_customised": sum(
            1 for record in GUILDS.values() if _guild_permissions(record)
        ),
    }


# --- Shared intel pool (#504) -----------------------------------------------
# Verified sightings a guild's members log from their own room. A row is
# scoped to the guild that holds it and never carries an observer identity
# out: /api/state has no auth, so only aggregates leave through it.
INTEL_KINDS = ("hostile", "npc_death", "player_death", "node", "traffic")
INTEL_VALUES = {
    "hostile": ("alive",),
    "npc_death": (None,),
    "player_death": (None,),
    "node": ("ready",),
    "traffic": ("0", "1-3", "4-8", "9-12", "13+"),
}
INTEL_SUBJECT_KINDS = frozenset({"hostile", "npc_death", "node"})
# Death notes come from the death paths only: a member reporting a kill would
# let the pool mint the evidence it is supposed to record.
INTEL_SERVER_KINDS = frozenset({"npc_death", "player_death"})
INTEL_SOURCES = frozenset({"sensor"})
INTEL_NO_GUILD = "You are not in a guild. Join one to share intel."
INTEL_KIND_HINT = "Use hostile, npc_death, player_death, node, or traffic."

INTEL_STATS = {
    "observations_logged": 0,
    "observations_refused": 0,
    "queries_served": 0,
    "cache_hits": 0,
    "cache_misses": 0,
    "entries_evicted": 0,
    "entries_expired": 0,
}


def _intel_age_key(row):
    return (row["ts"], row["seq"])


def _normalize_intel_row(rec):
    """One stored row, or None when it cannot be served as intel.

    Tolerant like _normalize_guild_record: missing optional fields take
    defaults and unknown keys are dropped, while a row whose room, kind,
    value or source is not recognized is discarded rather than repaired.
    """
    if not isinstance(rec, dict):
        return None
    now = time.time()
    seq = _finite_int(rec.get("seq"))
    ts = _finite_number(rec.get("ts"))
    if seq is None or ts is None:
        return None
    # A NaN timestamp fails the chained compare, so it is dropped like a
    # future one instead of sorting into every age gauge as zero.
    if seq <= 0 or not 0 < ts <= now:
        return None
    room = str(rec.get("room") or "")
    if room not in ROOMS:
        return None
    kind = str(rec.get("kind") or "")
    if kind not in INTEL_KINDS:
        return None
    value = rec.get("value")
    if value is not None:
        value = str(value)
    if value not in INTEL_VALUES[kind]:
        return None
    subject = rec.get("subject")
    subject = str(subject).strip() if subject is not None else None
    if kind in INTEL_SUBJECT_KINDS:
        if not subject:
            return None
    else:
        subject = None  # these kinds carry no subject, so a name cannot leak
    guild = _finite_int(rec.get("guild"))
    if guild is None or guild <= 0:
        return None
    observer = str(rec.get("observer") or "").strip().lower()
    if not observer:
        return None
    source = str(rec.get("source") or "")
    if source not in INTEL_SOURCES:
        return None
    confidence = _finite_int(rec.get("confidence", 0), minimum=0)
    confidence = 0 if confidence is None else min(100, confidence)
    repeats = _finite_int(rec.get("repeats", 1), minimum=1)
    repeats = 1 if repeats is None else repeats
    first_ts = _finite_number(rec.get("first_ts", ts))
    first_ts = ts if first_ts is None else first_ts
    if not 0 < first_ts <= ts:
        first_ts = ts
    return {
        "seq": seq,
        "ts": ts,
        "guild": guild,
        "observer": observer,
        "room": room,
        "kind": kind,
        "subject": subject,
        "value": value,
        "confidence": confidence,
        "source": source,
        "repeats": repeats,
        "first_ts": first_ts,
    }


def _intel_over_cap(rows, field, cap):
    """Seqs of the oldest rows that put each `field` group over `cap`."""
    groups = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row)
    drop = set()
    for group in groups.values():
        excess = len(group) - cap
        if excess > 0:
            for row in sorted(group, key=_intel_age_key)[:excess]:
                drop.add(row["seq"])
    return drop


def _intel_prune(rows, now=None):
    """Drop rows past INTEL_TTL_SECONDS in place; returns how many expired."""
    now = time.time() if now is None else now
    keep = [r for r in rows if now - r["ts"] <= INTEL_TTL_SECONDS]
    expired = len(rows) - len(keep)
    rows[:] = keep
    return expired


def _intel_compact(rows):
    """Enforce the observer, guild and world caps in place; returns evictions.

    World eviction drops the oldest row of the guild holding the most rows
    (tie: lowest id), so no guild can push another guild's rows out.
    """
    before = len(rows)
    drop = _intel_over_cap(rows, "observer", INTEL_MAX_PER_OBSERVER)
    drop |= _intel_over_cap(
        [r for r in rows if r["seq"] not in drop], "guild", INTEL_MAX_PER_GUILD
    )
    kept = [r for r in rows if r["seq"] not in drop]
    while len(kept) > INTEL_MAX_ENTRIES:
        per_guild = {}
        for row in kept:
            per_guild.setdefault(row["guild"], []).append(row)
        gid = min(per_guild, key=lambda g: (-len(per_guild[g]), g))
        drop.add(min(per_guild[gid], key=_intel_age_key)["seq"])
        kept = [r for r in kept if r["seq"] not in drop]
    rows[:] = kept
    return before - len(kept)


def _intel_append(guild, observer, room, kind, subject, value, now=None):
    """Record one observation, coalescing a repeat inside the window.

    A repeat of the same (guild, observer, room, kind, subject) refreshes the
    stored row instead of appending, so a bot re-scanning its own room cannot
    spend its guild's share on duplicates. Returns the row, or None when the
    payload is not recordable.
    """
    global INTEL_SEQ
    now = time.time() if now is None else now
    try:
        guild = int(guild)
    except (TypeError, ValueError):
        return None
    observer = str(observer or "").strip().lower()
    room = str(room or "")
    if guild <= 0 or not observer or room not in ROOMS:
        return None
    if kind not in INTEL_KINDS:
        return None
    if value is not None:
        value = str(value)
    if value not in INTEL_VALUES[kind]:
        return None
    subject = str(subject).strip() if subject is not None else None
    if kind in INTEL_SUBJECT_KINDS:
        if not subject:
            return None
    else:
        subject = None
    matches = [
        r
        for r in INTEL_ROWS
        if r["guild"] == guild
        and r["observer"] == observer
        and r["room"] == room
        and r["kind"] == kind
        and r["subject"] == subject
        and now - r["ts"] <= INTEL_COALESCE_SECONDS
    ]
    row = max(matches, key=_intel_age_key) if matches else None
    if row is None:
        INTEL_SEQ += 1
        # v1 stores only what the server itself read: sensor rows at 100.
        row = {
            "seq": INTEL_SEQ,
            "ts": now,
            "guild": guild,
            "observer": observer,
            "room": room,
            "kind": kind,
            "subject": subject,
            "value": value,
            "confidence": 100,
            "source": "sensor",
            "repeats": 1,
            "first_ts": now,
        }
        INTEL_ROWS.append(row)
    else:
        row["ts"] = now
        row["value"] = value
        row["confidence"] = 100
        row["repeats"] += 1
    INTEL_STATS["observations_logged"] += 1
    INTEL_STATS["entries_expired"] += _intel_prune(INTEL_ROWS, now)
    INTEL_STATS["entries_evicted"] += _intel_compact(INTEL_ROWS)
    mark_intel_dirty()
    return row


def _intel_drop_guild(guild):
    """Drop one guild's whole pool: a recharter can reuse its id."""
    before = len(INTEL_ROWS)
    INTEL_ROWS[:] = [r for r in INTEL_ROWS if r["guild"] != guild]
    dropped = before - len(INTEL_ROWS)
    if dropped:
        mark_intel_dirty()
        if save_intel():
            # The save rotates the dead rows into .1; purge so a recovery
            # cannot hand them to a rechartered id (#1886).
            _INTEL_STORE.purge_backup()
    return dropped


def _intel_snapshot():
    """Counters and age gauges for /api/state and the GM tables.

    `since` is the process start epoch: a restart zeroes the counters, so a
    harness that groups samples across one would compute a negative delta
    (npc-ai-v2-design.md section 8).
    """
    now = time.time()
    ages = sorted(max(0.0, now - row["ts"]) for row in INTEL_ROWS)
    median = None
    if ages:
        middle = len(ages) // 2
        median = ages[middle]
        if not len(ages) % 2:
            median = (ages[middle - 1] + ages[middle]) / 2
    return {
        "since": START_TIME,
        "counters": dict(INTEL_STATS),
        "ages": {
            "oldest_age_s": round(ages[-1], 1) if ages else None,
            "median_age_s": round(median, 1) if median is not None else None,
        },
    }


INTEL_FILE_BLOCKED = False
_INTEL_RECOVERED_FROM_BACKUP = False

# A stored row's persisted scalars. _normalize_intel_row drops or defaults a
# value that fails here, and the next save would persist that.
_INTEL_ROW_SCALARS = (
    ("seq", _is_int),
    ("ts", _is_number),
    ("guild", _is_int),
    ("confidence", _is_int),
    ("repeats", _is_int),
    ("first_ts", _is_number),
    ("room", _is_text),
    ("kind", _is_text),
    ("observer", _is_text),
    ("source", _is_text),
    ("value", _is_optional_text),
)


def _decode_intel(data, source, path):
    """(rows, seq) normalized from intel.json.

    A file whose version is not INTEL_VERSION is rejected by the store before
    this runs, and the store leaves it untouched and blocks saving, so a
    rollback can still read what a newer build wrote.
    """
    if _torn_collection(data, "observations", list, source):
        return durable_state.RETRY
    rows = []
    seen = set()
    raw_rows = data.get("observations")
    if isinstance(raw_rows, list):
        for rec in raw_rows:
            torn = _wrong_typed(rec, _INTEL_ROW_SCALARS)
            if torn is not None and _torn_row(
                source, path, torn, (INTEL_VERSION,), "intel row"
            ):
                return durable_state.RETRY
            row = _normalize_intel_row(rec)
            if row is None or row["seq"] in seen:
                continue
            seen.add(row["seq"])
            rows.append(row)
    file_seq = _finite_int(data.get("seq", 0), minimum=0)
    if file_seq is None:
        file_seq = 0
    seq = max([file_seq] + [row["seq"] for row in rows])
    # Load-time trimming moves no counters: a restart must not read as a
    # cap event or an expiry in the telemetry deltas.
    _intel_prune(rows)
    _intel_compact(rows)
    return (rows, seq), None


def _set_intel_blocked(value):
    global INTEL_FILE_BLOCKED
    INTEL_FILE_BLOCKED = value


def _set_intel_recovered(value):
    global _INTEL_RECOVERED_FROM_BACKUP
    _INTEL_RECOVERED_FROM_BACKUP = value


def _set_intel_dirty(value):
    global _intel_dirty
    _intel_dirty = value


def _intel_generations():
    return 0 if _INTEL_RECOVERED_FROM_BACKUP else 1


_INTEL_STORE = DURABLE.register(
    durable_state.Adapter(
        name="intel",
        path=lambda: INTEL_FILE,
        decode=_decode_intel,
        encode=lambda: {
            "version": INTEL_VERSION,
            "seq": INTEL_SEQ,
            "observations": INTEL_ROWS,
        },
        empty=lambda: ([], 0),
        versions=(INTEL_VERSION,),
        blocked=durable_state.Ref(lambda: INTEL_FILE_BLOCKED, _set_intel_blocked),
        recovered=durable_state.Ref(
            lambda: _INTEL_RECOVERED_FROM_BACKUP, _set_intel_recovered
        ),
        dirty=durable_state.Ref(lambda: _intel_dirty, _set_intel_dirty),
        blocked_save_scope="default",
        generations=_intel_generations,
    )
)


def load_intel(path=None):
    return _INTEL_STORE.open(path).state


def save_intel(path=None):
    return _INTEL_STORE.save(path)


# Filled by the load at the module bottom, after _apply_config(), so the
# first prune and compact use the configured caps rather than the defaults.
INTEL_ROWS = []
INTEL_SEQ = 0

# Read memo: filter tuple -> {"built": epoch, "rows": [row, ...]}. It holds
# row references, so an age is always recomputed from `ts` and a coalesce is
# visible without a rebuild. Every pool mutation goes through
# mark_intel_dirty(), which drops the whole memo, so a hit cannot serve a row
# the pool has since evicted; the INTEL_LIVE_SECONDS bound is the backstop
# for anything that mutates INTEL_ROWS without passing through it.
INTEL_QUERY_CACHE = {}

_intel_dirty = False


def mark_intel_dirty():
    DURABLE.mark_dirty("intel")
    INTEL_QUERY_CACHE.clear()


def _intel_before_save():
    expired = _intel_prune(INTEL_ROWS)
    INTEL_STATS["entries_expired"] += expired
    if expired:
        mark_intel_dirty()


async def intel_save_loop():
    await DURABLE.save_loop("intel", INTEL_SAVE_SECONDS, _intel_before_save)


def get_score_entry(name):
    key = name_key(name)
    entry = SCORES.get(key)
    if entry is None:
        entry = SCORES[key] = {}
    entry["last_seen"] = time.time()
    if _SCORE_ENTRIES_READY.get(key) is entry:
        # The defaults were filled once for this exact entry; only the
        # threshold derived from the stored level can go stale (#2253).
        entry["xp_to_next"] = xp_to_next(entry.get("level", 1))
        return entry
    entry.setdefault("display_name", name)
    entry.setdefault("score", 0.0)
    entry.setdefault("history", [])  # recent (cmd, arg) signatures, most-recent last
    entry.setdefault("rooms_visited", [])
    entry.setdefault("kills", 0)
    entry.setdefault("deaths", 0)
    entry.setdefault("level", 1)
    entry.setdefault("xp", 0.0)
    # Derived from the stored level: a value saved under an older XP curve
    # would otherwise keep the old threshold after XP_BASE/GROWTH change.
    entry["xp_to_next"] = xp_to_next(entry["level"])
    entry.setdefault("gold_bank", 0)  # safe bank balance, credited offline too
    bank = entry["gold_bank"]
    if not isinstance(bank, int) or isinstance(bank, bool) or bank < 0:
        entry["gold_bank"] = 0
        mark_scores_dirty()
    entry.setdefault("item_bank", [])  # items won while offline/pack-full
    entry.setdefault("trades_completed", 0)  # player-market trades (buy+sell)
    entry.setdefault("craft_jobs", [])  # running tick-based craft jobs (#501)
    entry.setdefault("craft_job_seq", 0)
    entry.setdefault("craft_pending", [])  # finished output waiting for pack space
    entry.setdefault("tax_paid", 0.0)  # market tax they bore (seller side)
    entry.setdefault(
        "market_slots", MARKET_ORDER_SLOTS_BASE
    )  # open sell-order cap (expandable)
    entry.setdefault("dungeon_floors_cleared", 0)
    entry.setdefault("dungeon_death_streak", 0)
    entry.setdefault("dungeon_reenter_delay", DUNGEON_REENTER_DELAY_SECONDS)
    entry.setdefault("quest_guard_active", False)
    entry.setdefault("guard_charm_crafted", False)
    entry.setdefault("quest_delver_active", False)
    entry.setdefault("quest_delver_baseline", 0)
    entry.setdefault("quest_guard_completions", 0)
    entry.setdefault("quest_delver_completions", 0)
    entry.setdefault("quest_remedy_active", False)
    entry.setdefault("quest_tonic_active", False)
    entry.setdefault("quest_remedy_completions", 0)
    entry.setdefault("quest_tonic_completions", 0)
    entry.setdefault("crafts_total", 0)
    entry.setdefault("crafts_by_recipe", {})
    entry.setdefault("craft_discoveries", [])
    entry.setdefault("crafts_tier", {})
    entry.setdefault("craft_profitability", {})
    entry.setdefault(
        "kills_by_npc", {}
    )  # lower npc name -> [kill timestamps] for commission verification
    entry.setdefault(
        "collab_fills", {}
    )  # filler_name -> count (poster tracks how many times this filler collected)
    _SCORE_ENTRIES_READY[key] = entry
    return entry


def record_action(name, signature):
    """Log one performance-relevant action for variety tracking."""
    # The loader truncates each string to 120 chars; do it at ingestion too so
    # a 1 MB client argument is never held or persisted (#1688).
    clean = _normalize_score_signature(signature)
    if clean is None:
        return
    entry = get_score_entry(name)
    hist = entry["history"]
    hist.append(clean)
    if len(hist) > ACTION_WINDOW:
        del hist[0]


# Cap per NPC-name kill timestamp log (commission verification window).
COMMISSION_KILL_LOG_CAP = 2000


def record_npc_kill(name, npc_name):
    """Log one killing blow for commission verification."""
    entry = get_score_entry(name)
    log = entry.setdefault("kills_by_npc", {})
    key = (npc_name or "").lower()
    tss = log.setdefault(key, [])
    tss.append(time.time())
    if len(tss) > COMMISSION_KILL_LOG_CAP:
        del tss[:-COMMISSION_KILL_LOG_CAP]
    mark_scores_dirty()
    _attribute_commission_progress(name, key)


def _prune_commission_progress(progress, cap=None):
    """Keep the best-evidenced hunters in a display-only progress map.

    The map is keyed by names that may never return, so a busy bounty must not
    grow it without bound. Verification never reads it, so dropping the tail
    changes no payout. The name is the tie-break for determinism.
    """
    cap = COMMISSION_PROGRESS_CAP if cap is None else cap
    if not isinstance(progress, dict) or len(progress) <= cap:
        return progress
    ranked = sorted(progress.items(), key=lambda item: (-item[1], item[0]))[:cap]
    progress.clear()
    progress.update(ranked)
    return progress


def _attribute_commission_progress(name, npc_key):
    """Credit one kill toward every open matching bounty (#325).

    Display-only: fill-time verification (timestamps since posting)
    stays authoritative. Same substring rule as verification, and the
    poster's own kills never attribute (self-fills are rejected, so
    counting them would show progress toward an unfillable bounty).
    One kill credits every matching open bounty, mirroring verification
    before timestamps are consumed. Bounded scan: open bounties only,
    one dict probe each -- linear in open count, negligible next to the
    combat and snapshot work already done per kill at bot counts.
    """
    hunter = (name or "").lower()
    if not hunter or not npc_key:
        return
    changed = False
    for c in _commissions.values():
        if c.get("status") != "open":
            continue
        if str(c.get("poster", "")).lower() == hunter:
            continue
        if str(c.get("target", "")).lower() not in npc_key:
            continue
        prog = c.get("progress")
        if not isinstance(prog, dict):
            prog = c["progress"] = {}
        count = prog.get(hunter, 0)
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            count = 0
        prog[hunter] = count + 1
        _prune_commission_progress(prog)
        changed = True
    if changed:
        mark_commissions_dirty()


def verified_npc_kills(name, target, since_ts):
    """Kills of NPCs matching `target` (same substring rules as attacking)
    credited to `name` at or after `since_ts`."""
    entry = get_score_entry(name)
    log = entry.get("kills_by_npc", {})
    frag = (target or "").lower()
    if not frag:
        return 0
    return sum(
        1 for key, tss in log.items() if frag in key for ts in tss if ts >= since_ts
    )


def consume_npc_kills(name, target, since_ts, count):
    """Remove the oldest `count` verified kill timestamps (same matching
    as verified_npc_kills) so one kill can satisfy exactly one bounty
    fill instead of unlimited repeat fills (#189). Returns the NPC keys
    of the consumed kills so sibling bounties can sync displayed
    progress by the targets those kills actually fed (#963)."""
    entry = get_score_entry(name)
    log = entry.get("kills_by_npc", {})
    frag = (target or "").lower()
    if not frag or count <= 0:
        return 0
    hits = sorted(
        (ts, key)
        for key, tss in log.items()
        if frag in key
        for ts in tss
        if ts >= since_ts
    )
    used = hits[: max(0, count)]
    for _, key in used:
        tss = log.get(key, [])
        for i, ts in enumerate(tss):
            if ts >= since_ts:
                del tss[i]
                break
    if used:
        mark_scores_dirty()
    return [key for _, key in used]


def collusion_multiplier(poster_name, filler_name):
    """Scale commission rewards to penalize repeated poster+filler pairs.

    First fill between two names pays full reward; each subsequent fill
    between the same pair halves the effective gold and XP.  Strangers
    always get full value, so legitimate cross-player bounties are
    unaffected.  The floor is 10 % so that even serial collaborators
    still get *something* (avoiding feel-bad zero-reward completions).
    The escrow remainder (posted gold minus reduced payout) is sunk to
    the treasury as an additional collusion deterrent."""
    # Case-normalized: score entries are keyed by lower-cased name, so
    # "Alice" and "alice" are the same economic actor. Exact-case keys
    # here would let case variants reset the collusion curve for free.
    poster = get_score_entry(poster_name)
    prev = poster.get("collab_fills", {}).get((filler_name or "").lower(), 0)
    return max(0.1, 1.0 / (1 + prev))


def compute_variety(entry):
    hist = entry["history"]
    if len(hist) < MIN_HISTORY_FOR_VARIETY:
        return 1.0
    unique = len({tuple(a) for a in hist})
    variety = unique / len(hist)
    return max(MIN_VARIETY, variety)


def compute_diminish(entry):
    # A hand-edited config can bypass the schema floor; keep the denominator
    # positive so an award to a score-0 account cannot divide by zero.
    k = max(DIFFICULTY_K, 1e-9)
    return k / (k + entry["score"])


async def award_points_to_name(name, base_points, reason):
    """Core scoring function, keyed by character name."""
    entry = get_score_entry(name)
    variety = compute_variety(entry)
    diminish = compute_diminish(entry)
    gained = base_points * variety * diminish
    entry["score"] += gained
    record_score_point(name, entry["score"])
    mark_scores_dirty()
    for p in players_by_name.get(name.lower(), ()):
        if p.logged_in:
            await send(
                p,
                {
                    "type": "score",
                    "gained": round(gained, 2),
                    "total": round(entry["score"], 2),
                    "variety": round(variety, 2),
                    "reason": reason,
                },
            )
    return gained


async def award_points(player, base_points, reason):
    """Convenience wrapper for the common case."""
    return await award_points_to_name(player.name, base_points, reason)


async def apply_death_penalty(player, gold_lost=0):
    """Score penalty scales with wealth lost: a flat floor for broke
    characters, plus per gold removed (dropped pile + vanished + the floor
    value of any items scattered in a risk zone)."""
    entry = get_score_entry(player.name)
    entry["deaths"] += 1

    # Track deaths by zone type for balance monitoring. A dungeon floor is an
    # instanced room id, absent from ROOMS, so it needs the same check the
    # death path already uses (#2278).
    room = ROOMS.get(player.room, {})
    is_wild = bool(room.get("wild", False) or dungeon_for_room(player.room))
    if is_wild:
        entry["wild_deaths"] = entry.get("wild_deaths", 0) + 1
    else:
        entry["civ_deaths"] = entry.get("civ_deaths", 0) + 1

    penalty = DEATH_PENALTY + DEATH_SCORE_PER_GOLD_LOST * max(0, gold_lost)
    applied = min(penalty, max(0.0, entry["score"]))
    entry["score"] = max(0.0, entry["score"] - penalty)
    record_score_point(player.name, entry["score"])
    mark_scores_dirty()
    await send(
        player,
        {
            "type": "score",
            "gained": -round(applied, 2),
            "total": round(entry["score"], 2),
            "variety": None,
            "reason": "died",
        },
    )
    # The mode seam scores the same death on its own ledger, so it needs the
    # number the engine actually applied rather than recomputing it.
    return applied


# ---------------------------------------------------------------------------
# Buffs (GM-triggered world events)
# ---------------------------------------------------------------------------

buffs = {"xp": 0.0, "gold": 0.0}


def _buff_active(kind):
    return time.time() < buffs.get(kind, 0.0)


def _buff_mult(kind):
    return GM_BUFF_MULT if _buff_active(kind) else 1.0


def sync_player_level(player):
    """Bring a freshly-logged-in player's stats in line with persisted level."""
    if not player.name:
        return
    entry = get_score_entry(player.name)
    player.max_hp = 20 + LEVEL_HP_PER_LEVEL * (entry["level"] - 1)
    player.base_attack = 3 + LEVEL_ATK_PER_LEVEL * (entry["level"] - 1)
    player.hp = player.max_hp


async def _apply_level_up(entry, levels):
    # Heal only the gained max HP, not to full (#195.4): a full heal
    # applied mid-combat (XP lands before retaliation resolves) negates
    # incoming damage for free, once per level. Out of combat the
    # difference is one rest tick. Login sync still fully heals.
    for p in players_by_name.get(entry["display_name"].lower(), ()):
        if not p.logged_in:
            continue
        for _new_level in levels:
            p.max_hp += LEVEL_HP_PER_LEVEL
            p.base_attack += LEVEL_ATK_PER_LEVEL
        p.hp = min(p.max_hp, p.hp + LEVEL_HP_PER_LEVEL * len(levels))
        await send(
            p,
            {
                "type": "level_up",
                "level": entry["level"],
                "max_hp": p.max_hp,
                "attack": p.base_attack,
                "text": f"You reach level {entry['level']}! +{LEVEL_HP_PER_LEVEL} max HP, "
                f"+{LEVEL_ATK_PER_LEVEL} attack, and you feel refreshed.",
            },
        )
        await broadcast_room(
            p.room,
            {"type": "message", "text": f"{p.name} reaches level {entry['level']}!"},
            exclude=p,
        )
        vlog(f"{p.name} reached level {entry['level']}")


async def award_xp(name, amount, reason):
    """Award XP (works offline). Runs the closed-form level curve.

    Gains scale by the same variety x diminish curve as score (#195.6):
    without it, repeat-loop XP farms level unboundedly while score floors
    under grind decay. The reported gain is the diminished value.
    """
    if amount <= 0:
        return []
    amount *= _buff_mult("xp")
    entry = get_score_entry(name)
    amount *= compute_variety(entry) * compute_diminish(entry)
    entry["xp"] += amount
    leveled = []
    while entry["xp"] >= entry["xp_to_next"]:
        entry["xp"] -= entry["xp_to_next"]
        entry["level"] += 1
        entry["xp_to_next"] = xp_to_next(entry["level"])
        leveled.append(entry["level"])
    mark_scores_dirty()
    if leveled:
        await _apply_level_up(entry, leveled)
    for p in players_by_name.get(name.lower(), ()):
        if p.logged_in:
            await send(
                p,
                {
                    "type": "xp",
                    "gained": round(amount, 2),
                    "total": round(entry["xp"], 2),
                    "level": entry["level"],
                    "xp_to_next": entry["xp_to_next"],
                    "reason": reason,
                },
            )
    for p in players_by_name.get(name.lower(), ()):
        if p.logged_in:
            _companion_award_xp(p, amount, reason)
            break
    return leveled


# ---------------------------------------------------------------------------
# Player state
# ---------------------------------------------------------------------------


def _player_buff_amount(player, category):
    value = player.active_buffs.get(category, {})
    # remaining == 0 is the buff's last action: the tick runs before the
    # handler, so the command that reaches 0 still applies it (#1597).
    return int(value.get("amount", 0)) if value.get("remaining", 0) >= 0 else 0


def _command_ticks_buffs(cmd, msg):
    """Pure gate for buff consumption (unit-testable without dispatch)."""
    spec = COMMANDS.get(cmd)
    if spec is None:
        return True
    policy = spec.ticks_buffs
    return policy(msg or {}) if callable(policy) else policy


def _tick_player_buffs(player):
    """Advance action-based crafted buffs once for an accepted command.

    A buff covers the command that takes remaining to 0 and is removed on the
    next one, so duration N covers N commands (#1597).
    """
    expired = []
    for category, value in player.active_buffs.items():
        value["remaining"] = int(value.get("remaining", 0)) - 1
        if value["remaining"] < 0:
            expired.append(category)
    for category in expired:
        del player.active_buffs[category]


# Arrow families: a bow declaring "arrow" accepts any member, best first.
AMMO_BONUS = {
    "arrow": 0,
    "iron_arrow": 1,
    "steel_arrow": 2,
    "fire_arrow": 3,
    "blood_arrow": 4,
}


def _tick_npc_burn(npc):
    """Apply one burn tick, capped below the kill threshold.

    The cmd_attack kill block owns loot, gold and credit; a world-loop tick
    cannot reuse it safely, so burn chips but never finishes a target.
    """
    burn = npc.get("burn")
    if not burn or burn.get("remaining", 0) <= 0:
        return 0
    amount = max(0, int(burn.get("amount", 0)))
    if amount <= 0:
        burn["remaining"] = 0
        return 0
    dealt = min(amount, max(0, npc["hp"] - 1))
    npc["hp"] -= dealt
    burn["remaining"] -= 1
    return dealt


# Carry cap: pack load counts every inventory unit except worn gear and up
# to AMMO_EXEMPT_COUNT arrows (quivers ride free). At the cap, take/gather/
# buy/market_buy refuse with a "pack full" error (gold is never charged on
# rejection); craft, quest/commission rewards, and GM grants always go
# through. `drop` exists solely to shed load, so it only works at the cap.
INVENTORY_CAP = 24
AMMO_EXEMPT_COUNT = 5


def _pack_units(inventory, equipped=None, armor=None, offhand=None):
    """Pack load for one inventory and its worn slots."""
    units = len(inventory)
    for slot in (equipped, armor, offhand):
        if slot and slot in inventory:
            units -= 1
    arrows = sum(1 for iid in inventory if iid in AMMO_BONUS)
    return max(0, units - min(arrows, AMMO_EXEMPT_COUNT))


def _inventory_units(player):
    """Pack load in units after exemptions."""
    return _pack_units(player.inventory, player.equipped, player.armor, player.offhand)


def _inventory_units_after(player, iid, add=False):
    """Pack load if one iid joined (add) or left the pack (#2382)."""
    inventory = list(player.inventory)
    if add:
        inventory.append(iid)
    else:
        inventory.remove(iid)
    return _pack_units(
        inventory,
        player.equipped if player.equipped in inventory else None,
        player.armor if player.armor in inventory else None,
        player.offhand if player.offhand in inventory else None,
    )


def _unequipped_inventory(player):
    """Return inventory items not consumed by active equipment slots."""
    items = list(player.inventory)
    for slot in (player.equipped, player.armor, player.offhand):
        if slot and slot in items:
            items.remove(slot)
    return items


def _pack_full(player):
    return _inventory_units(player) >= _inventory_cap(player)


def _inventory_room(player):
    return max(0, _inventory_cap(player) - _inventory_units(player))


def _pack_full_error(player=None):
    return f"Your pack is full ({_inventory_cap(player)} units). Drop something first."


def _deliver_item_or_bank(player, iid):
    """Hand one item back to its owner: pack first, item bank when full."""
    if not _pack_full(player):
        player.inventory.append(iid)
        return True
    get_score_entry(player.name).setdefault("item_bank", []).append(iid)
    mark_scores_dirty()
    return False


def _spend_gathered(player, iid, qty=1):
    """Spend harvest credits for units that leave the pack."""
    credits = _gather_credits(player.name)
    left = int(credits.get(iid, 0) or 0)
    if left > 0:
        credits[iid] = max(0, min(left - qty, player.inventory.count(iid)))
        mark_scores_dirty()


def _shed_to_ground(player, room_id, iid):
    """Move one pack unit to the floor, carrying its harvest credit with it."""
    gathered = int(_gather_credits(player.name).get(iid, 0) or 0) > 0
    player.inventory.remove(iid)
    _spend_gathered(player, iid)
    _add_ground(room_id, iid, gathered)


def _inventory_cap(player):
    """Pack capacity with the active companion's mule bonus (#533)."""
    cap = INVENTORY_CAP
    if _companion_species(player) == "mule":
        rec = _companion_active(player.name)
        potency = _companion_trait(rec, "carry_beast")
        cap += int(round(COMPANION_MULE_CARRY_BONUS * potency))
    return cap


def _gather_yield_bonus(player):
    """Extra harvest units from the active companion's mule bonus (#533)."""
    if _companion_species(player) == "mule":
        rec = _companion_active(player.name)
        potency = _companion_trait(rec, "carry_beast")
        return int(round(COMPANION_MULE_GATHER_YIELD_BONUS * potency))
    return 0


def _player_defense(player):
    """Damage reduction from worn gear (armor + offhand slots)."""
    total = 0
    for slot in (player.armor, player.offhand):
        if slot and slot in ITEM_DEFS:
            total += int(ITEM_DEFS[slot].get("defense", 0))
    return total


def adaptive_score(player, entry=None):
    """Advisory descent-readiness hint (#335): own level + gear + healing
    supplies, plus floor depth, minus personal death history. Observation
    and snapshot only -- nothing in the server gates on it.

    A snapshot that already resolved the score entry passes it in; the
    hint then costs no second full entry init per player per refresh.
    """
    entry = entry if entry is not None else get_score_entry(player.name)
    heals = sum(
        1
        for iid in player.inventory
        if ITEM_DEFS.get(iid, {}).get("heal_amount", 0) > 0
    )
    floor = floor_from_room(player.room) if dungeon_for_room(player.room) else 0
    return (
        entry.get("level", 1)
        + _player_defense(player)
        + 2 * heals
        + (floor or 0)
        - 3 * entry.get("deaths", 0)
    )


def _player_damage_reduction(player):
    """Total incoming-damage reduction: worn gear plus active buffs."""
    return _player_defense(player) + _player_buff_amount(player, "damage_reduction")


def _incoming_damage(roll, victim):
    """One landed hit after gear and buffs, never zero.

    A hit that lands always costs something: a starter mob rolling 1-3 into
    3-4 defense made every level-1 agent unkillable outside the frontier
    (#590). Every hostile path shares this floor (#1598, #1600).
    """
    return max(1, roll - _player_damage_reduction(victim))


@dataclass
class Player:
    ws: object = None
    id: int = 0
    name: str = ""
    logged_in: bool = False
    hp: int = 20
    max_hp: int = 20
    base_attack: int = 3
    gold: int = 0
    inventory: list = field(default_factory=list)
    equipped: object = None
    armor: object = None
    offhand: object = None
    room: str = START_ROOM
    party_id: int = None
    active_buffs: dict = field(default_factory=dict)
    outbound: deque = field(default_factory=lambda: deque(maxlen=OUTBOUND_QUEUE_MAX))
    outbound_event: object = None
    last_damage_ts: float = 0.0
    last_regen_ts: float = 0.0
    # Game-mode seam (#66): the ruleset this session runs under and its
    # private ledger. Session-scoped like room and party_id -- nothing
    # serialises Player, so neither reaches clients or scores.json.
    mode: object = None
    mode_store: dict = field(default_factory=dict)
    # Arena match this session is fighting in (#652), 0 when not in one.
    # Session-scoped like mode: a match never outlives the connection.
    arena_match: int = 0
    arena_team: int = 0
    # Match this session is watching (#654), 0 when not spectating. A watcher
    # never enters match.players, so no scoring or seating path can see them.
    arena_watch: int = 0
    arena_spectating: bool = False
    # Delivered fill claims whose item this session put in the pack (#2012).
    # The disconnect bank records them even after the item was consumed, but
    # never one that was not handed over.
    pack_fill_claims: set = field(default_factory=set)
    # A server-issued login token still waiting for its welcome frame to
    # reach the socket (#2398): (scores key, token hash, welcome text). The
    # writer clears it after a successful send, which is what makes a
    # tokenless reclaim safe only when the welcome never arrived.
    token_ack: object = None
    # Bad-token attempts on this connection, feeding the login backoff (#2399).
    login_failures: int = 0
    # Bytes currently queued in outbound, kept beside the deque so the
    # byte cap in send() costs no scan (#2342).
    outbound_bytes: int = 0

    def __post_init__(self):
        if self.outbound_event is None:
            try:
                self.outbound_event = asyncio.Event()
            except RuntimeError:
                self.outbound_event = None
        self.recent_rooms = deque(maxlen=3)

    @property
    def attack(self):
        bonus = 0
        if self.equipped and self.equipped in ITEM_DEFS:
            bonus += ITEM_DEFS[self.equipped].get("damage", 0)
        # An arena match seats both teams in one room, so an opponent is not
        # an ally (#2279).
        match = match_for_player(self)
        allies = len(
            [
                p
                for p in players_in_room(self.room)
                if p is not self
                and (match is None or match.team_of(p.id) == self.arena_team)
            ]
        )
        bonus += min(allies, ALLY_ATTACK_BONUS_CAP) * ALLY_ATTACK_BONUS_PER_PLAYER
        bonus += _player_buff_amount(self, "attack")
        return self.base_attack + bonus


players = {}
# peer address -> live connections, so one peer cannot take every slot.
_peer_connections = {}
name_owners = {}  # lower name -> pid
room_members = {}  # room_id -> set of pid
players_by_name = {}  # lower name -> list of Player
# Live handle_connection tasks, joined at shutdown before the final save so a
# disconnect's bank deposit is not lost (#1588).
_connection_tasks = set()


def add_member(player):
    room_members.setdefault(player.room, set()).add(player.id)
    if player.name:
        players_by_name.setdefault(player.name.lower(), [])
        if player not in players_by_name[player.name.lower()]:
            players_by_name[player.name.lower()].append(player)


def remove_member(player):
    if player.room in room_members:
        room_members[player.room].discard(player.id)
        if not room_members[player.room]:
            del room_members[player.room]
    if player.name:
        key = player.name.lower()
        lst = players_by_name.get(key, [])
        if player in lst:
            lst.remove(player)
        if not lst:
            players_by_name.pop(key, None)


# --- Game modes (#474, #66) ------------------------------------------------
# The engine owns transport, the world sim and persistence; a mode owns one
# ruleset layered on top and sees the engine only through ModeContext. Every
# BaseMode hook is passthrough, so calling all of them changes nothing until a
# mode overrides one -- which is what makes this seam provable by parity.
DEFAULT_MODE = BaseMode()
_MODE_WORLD_VIEW = None


def _mode_world_view():
    """Frozen room facts a mode may read, built once.

    Room topology is fixed after load (instanced rooms live outside ROOMS).
    The contract owns freezing, so build one context and keep its world view:
    re-freezing 43 rooms per tick per player would be pure churn.
    """
    global _MODE_WORLD_VIEW
    if _MODE_WORLD_VIEW is None:
        _MODE_WORLD_VIEW = ModeContext(
            world={
                "start_room": START_ROOM,
                "rooms": {
                    rid: {
                        "name": room.get("name", rid),
                        "wild": bool(room.get("wild", False)),
                        "shelter": bool(room.get("shelter", False)),
                        "exits": dict(room.get("exits") or {}),
                    }
                    for rid, room in ROOMS.items()
                },
            },
            mode_state={},
        ).world
    return _MODE_WORLD_VIEW


def player_mode(player):
    """The ruleset this player runs under; base mode until one claims them."""
    return getattr(player, "mode", None) or DEFAULT_MODE


def mode_context(player, mode=None):
    """This session's mode context, with its ledger seeded once.

    A mode seeds its ledger through initial_state(); the store is keyed by
    mode name, so "key absent" is the fresh signal and an emptied ledger
    stays emptied instead of being re-seeded under the mode's feet.
    """
    mode = mode or player_mode(player)
    fresh = mode.name not in player.mode_store
    ledger = isolate(player.mode_store, mode.name)
    if fresh:
        ledger.update(mode.initial_state())
    return ModeContext(world=_mode_world_view(), mode_state=ledger)


def mode_room_ok(room_id):
    """Can a mode place a session in this room?

    Static rooms live in ROOMS; instanced ones (dungeons today, arena match
    rooms next) deliberately do not, because ml/ml_env enumerates ROOMS as
    the static world. A plain membership test would bounce a mode's own room
    back to the lobby, so instances count when they are live.
    """
    return (
        room_id in ROOMS
        or dungeon_for_room(room_id) is not None
        or match_for_room(room_id) is not None
    )


def _mode_call(player, hook, fn, default=None):
    """Run one mode hook; a broken mode must not take the engine with it.

    The seam is the boundary where untrusted ruleset code meets the world.
    A raising hook would otherwise escape into npc_ai_loop -- the same loop
    that regenerates HP, respawns NPCs and prunes the market -- and take the
    tick away from every other player. Contained here, a bad mode costs its
    own character one hook and leaves a line naming mode, hook and player.
    """
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - a bad mode must not end the tick
        print(
            f"[modes] {player_mode(player).name} {hook} failed"
            f" for {player.name}: {type(e).__name__}: {e}",
            flush=True,
        )
        return default


def mode_on_login(player):
    def run():
        mode = player_mode(player)
        return mode.on_login(mode_context(player, mode), player.name)

    return _mode_call(player, "on_login", run)


def mode_on_respawn(player):
    def run():
        mode = player_mode(player)
        return mode.on_respawn(mode_context(player, mode), player.name)

    return _mode_call(player, "on_respawn", run)


def mode_award_kill(player, victim, points, xp):
    """Score a kill on the mode's ledger, never on the engine's score entry."""

    def run():
        mode = player_mode(player)
        ctx = mode_context(player, mode)
        m_points, m_xp = mode.score_kill(ctx, player.name, victim, points, xp)
        # Engine totals go in their own sub-dict: a mode may call a key
        # "score" or "points" and still never see the engine write to it.
        # Awarding nothing writes nothing, so a passthrough mode leaves an
        # empty ledger rather than rows of zeros.
        if m_points or m_xp:
            engine = ctx.mode_state.setdefault("_engine", {})
            engine["points"] = engine.get("points", 0.0) + float(m_points or 0.0)
            engine["xp"] = engine.get("xp", 0.0) + float(m_xp or 0.0)
        mode.on_kill(ctx, player.name, victim)

    _mode_call(player, "score_kill", run)


def mode_note_death(player, base_penalty):
    """Mode-side death cost and side effects, alongside apply_death_penalty."""

    def run():
        mode = player_mode(player)
        ctx = mode_context(player, mode)
        penalty = mode.score_death(ctx, player.name, base_penalty)
        if penalty:
            engine = ctx.mode_state.setdefault("_engine", {})
            engine["penalty"] = engine.get("penalty", 0.0) + float(penalty)
        mode.on_death(ctx, player.name)

    _mode_call(player, "score_death", run)


def mode_tick(player):
    mode = player_mode(player)
    # BaseMode.on_tick is a documented passthrough. Login already seeded the
    # ledger through mode_on_login, so running a no-op hook every tick only
    # builds a context per session per heartbeat.
    if getattr(type(mode), "on_tick", None) is BaseMode.on_tick:
        return

    def run():
        mode.on_tick(mode_context(player, mode), player.name)

    _mode_call(player, "on_tick", run)


def _flee_success_pct(floor_no, level, cleared, is_boss=False):
    """Escape chance in percent: deeper and underleveled are harder (#436).

    A sealed (uncleared) floor is fleeable but harder -- flee replaces the old
    absolute seal, so it never returns a hard "no way out" for a live dungeon.
    The Warden floor is deliberately desperate but still possible.
    """
    if is_boss:
        return max(1, min(100, int(FLEE_BOSS_PCT)))
    pct = FLEE_BASE_PCT - (max(1, int(floor_no)) - 1) * FLEE_PER_FLOOR_PCT
    pct += (max(1, int(level)) - 1) * FLEE_PER_LEVEL_PCT
    if not cleared:
        pct -= FLEE_SEALED_PENALTY_PCT
    return max(0, min(100, int(pct)))


def _flee_roll(pct, rng=None):
    chooser = rng if rng is not None else _FLEE_RNG
    return chooser.randint(1, 100) <= pct


def _flee_odds_for_player(player):
    """Current dungeon flee chance for the risk readout, or None off-instance."""
    d = dungeon_for_room(player.room)
    if d is None:
        return None
    floor_no = floor_from_room(player.room)
    floor = d.floors.get(floor_no) if floor_no else None
    level = SCORES.get(name_key(player.name), {}).get("level", 1)
    return _flee_success_pct(
        floor_no or 1,
        level,
        bool(floor and floor.cleared),
        bool(floor_no and floor_no >= DUNGEON_MAX_FLOOR),
    )


async def _flee_dungeon(player, d):
    """Roll to flee up toward the entrance, at odds set by depth and level.

    A failed roll costs the turn and one free enemy attack; it never moves the
    player. A success on an uncleared floor bypasses the normal "up" seal by
    moving straight through the dungeon's own helper, so flee replaces the
    seal instead of duplicating it. Instanced rooms are not ROOMS keys, so the
    floor-1 path still goes through cmd_move (the #661 instanced-room fix).
    """
    floor_no = floor_from_room(player.room)
    floor = d.floors.get(floor_no) if floor_no else None
    level = SCORES.get(name_key(player.name), {}).get("level", 1)
    cleared = bool(floor and floor.cleared)
    is_boss = bool(floor_no and floor_no >= DUNGEON_MAX_FLOOR)
    odds = _flee_success_pct(floor_no or 1, level, cleared, is_boss)
    if not _flee_roll(odds):
        await send(
            player,
            {
                "type": "message",
                "text": f"You stumble trying to flee (odds {odds}%) and take a free swing.",
            },
        )
        hostiles = [n for n in npcs_in_room(player.room) if n.get("hostile")]
        if hostiles:
            npc = hostiles[0]
            intent = _npc_swing(npc, player, "AGGRO")
            if intent is not None:
                await npc_apply(
                    npc,
                    intent,
                    {"targets": [player], "companions": []},
                    time.time(),
                )
        return False
    await send(player, {"type": "message", "text": f"You flee up! (odds {odds}%)"})
    if floor_no and floor_no > 1:
        if not _dungeon_move(player, d, floor_no - 1):
            await send(player, {"type": "error", "text": "That floor is too crowded."})
            return False
        await send(player, room_view(player.room))
        await send(player, stats_view(player))
    else:
        await cmd_move(player, {"dir": "up"})
    return True


async def cmd_flee(player, msg):
    """Emergency escape from hostile rooms."""
    room_id = player.room
    # A match owns the answer before the world does: the pit has no exits, so
    # "no hostiles here" or a danger check would only mislead.
    if match_for_room(room_id):
        await send(player, {"type": "error", "text": "There is no way out!"})
        return
    hostiles = [n for n in npcs_in_room(room_id) if n.get("hostile")]
    if not hostiles:
        await send(
            player,
            {"type": "error", "text": "There are no hostiles here to flee from."},
        )
        return

    # Flee Trigger check (redundant if called by agent, but good for manual cmd)
    companions = _summoned_companions_in_room(room_id)
    my_allies = 0
    if player.party_id:
        party_members = parties.get(player.party_id, Party(0, 0)).member_ids
        my_allies = len(
            [
                p
                for p in players_in_room(room_id)
                if p.id in party_members and p is not player
            ]
        )
        my_companions = len(
            [rec for owner, rec in companions if owner.id in party_members]
        )
    else:
        my_allies = 0
        my_companions = len([rec for owner, rec in companions if owner == player])

    total_friendly = 1 + my_allies + my_companions

    should_flee = (player.hp < player.max_hp * FLEE_THRESHOLD) or (
        len(hostiles) > total_friendly
    )

    if not should_flee:
        await send(
            player, {"type": "error", "text": "You are not in enough danger to flee."}
        )
        return

    d = dungeon_for_room(room_id)
    if d:
        await _flee_dungeon(player, d)
        return

    exits = ROOMS[room_id].get("exits", {})
    if not exits:
        await send(player, {"type": "error", "text": "There is no way out!"})
        return

    best_exit = None
    min_hostiles = float("inf")
    exit_dirs = list(exits.keys())
    random.shuffle(exit_dirs)

    for direction in exit_dirs:
        dest = exits[direction]
        if dest not in ROOMS:
            continue
        # Avoid returning to recent rooms to prevent loops
        if dest in player.recent_rooms:
            continue
        dest_hostiles = len([n for n in npcs_in_room(dest) if n.get("hostile")])
        if dest_hostiles < len(hostiles):
            best_exit = direction
            break
        if dest_hostiles < min_hostiles:
            min_hostiles = dest_hostiles
            best_exit = direction

    if not best_exit:
        await send(player, {"type": "error", "text": "No safe exits found."})
        return

    await send(player, {"type": "message", "text": f"You panic and flee {best_exit}!"})
    await cmd_move(player, {"dir": best_exit})


market_orders = []
market_bids = []
MARKET_HISTORY_SIZE = 50
market_history = []
MARKET_SAVE_SECONDS = 5.0
COMMISSIONS_SAVE_SECONDS = 5.0


# --- Unverified claims and per-receiver trust (#627) -------------------------
CLAIM_ROWS = []
CLAIM_SEQ = 0
TRUST_ROWS = {}
# trust.json is keyed by player name and outlives the players it names; these
# caps keep it bounded while keeping the best-evidenced rows (#2236).
TRUST_RECEIVER_CAP = 4096
TRUST_SOURCE_CAP = 64
_REPORTED_OUTCOMES = set()


def _valid_claim_row(row, seen):
    if not isinstance(row, dict):
        return False
    cid = row.get("id")
    if isinstance(cid, bool) or not isinstance(cid, int) or cid <= 0 or cid in seen:
        return False
    sender = row.get("sender")
    if not isinstance(sender, str) or not sender or len(sender) > MAX_NAME_LEN:
        return False
    room = row.get("room")
    if row.get("kind") not in CLAIM_KINDS or not isinstance(room, str):
        return False
    if room not in ROOMS:
        return False
    value = row.get("value")
    if not isinstance(value, str) or not value or len(value) > CLAIM_VALUE_MAX:
        return False
    subject = row.get("subject")
    if subject is not None and (
        not isinstance(subject, str) or not subject or len(subject) > CLAIM_SUBJECT_MAX
    ):
        return False
    ts = _finite_number(row.get("ts"))
    if ts is None or ts > time.time() + SCORE_TIME_SKEW_SECONDS:
        return False
    cost = _finite_int(row.get("cost"), minimum=1)
    nonce = _finite_int(row.get("nonce"), minimum=0)
    if cost is None or nonce is None:
        return False
    row["ts"] = ts
    row["cost"] = cost
    row["nonce"] = nonce
    row["subject"] = subject if subject else None
    return True


def _claim_torn(row):
    """The first scalar field a claim row cannot load, or None."""
    return _wrong_typed(
        row,
        (
            ("id", lambda value: _finite_int(value, minimum=1) is not None),
            ("sender", _is_text),
            ("room", _is_text),
            ("kind", _is_text),
            ("value", _is_text),
            ("subject", _is_optional_text),
            ("ts", _is_number),
            ("cost", lambda value: _finite_int(value, minimum=1) is not None),
            ("nonce", lambda value: _finite_int(value, minimum=0) is not None),
        ),
    )


def _decode_claims(data, source, path):
    rows = []
    seen = set()
    raw = data.get("claims")
    if _torn_collection(data, "claims", list, source):
        return durable_state.RETRY
    if isinstance(raw, list):
        for row in raw:
            torn = _claim_torn(row)
            if torn is not None and _torn_row(
                source, path, torn, (CLAIM_VERSION,), "claim"
            ):
                return durable_state.RETRY
            if not _valid_claim_row(row, seen):
                continue
            seen.add(row["id"])
            rows.append(row)
    seq = _finite_int(data.get("seq", 0), minimum=0)
    if seq is None:
        seq = 0
    seq = max([seq] + [row["id"] for row in rows])
    return (rows[-CLAIM_MAX_ENTRIES:], seq), None


_CLAIMS_RECOVERED_FROM_BACKUP = False


def _set_claims_recovered(value):
    global _CLAIMS_RECOVERED_FROM_BACKUP
    _CLAIMS_RECOVERED_FROM_BACKUP = value


def _claims_generations():
    # The primary is still corrupt after a backup recovery. Rotating it into
    # .1 would destroy the only readable copy before the new primary lands.
    return 0 if _CLAIMS_RECOVERED_FROM_BACKUP else 1


_CLAIMS_STORE = DURABLE.register(
    durable_state.Adapter(
        name="claims",
        path=lambda: CLAIM_FILE,
        decode=_decode_claims,
        encode=lambda: {
            "version": CLAIM_VERSION,
            "seq": CLAIM_SEQ,
            "claims": CLAIM_ROWS,
        },
        empty=lambda: ([], 0),
        versions=(CLAIM_VERSION,),
        shape_falls_back=True,
        recovered=durable_state.Ref(
            lambda: _CLAIMS_RECOVERED_FROM_BACKUP, _set_claims_recovered
        ),
        generations=_claims_generations,
    )
)


def load_claims(path=None):
    return _CLAIMS_STORE.open(path).state


def save_claims(path=None):
    return _CLAIMS_STORE.save(path)


def _claim_drop_guild(guild):
    """Drop one guild's claims: a recharter can reuse its id (#1805)."""
    before = len(CLAIM_ROWS)
    CLAIM_ROWS[:] = [row for row in CLAIM_ROWS if row.get("guild") != guild]
    dropped = before - len(CLAIM_ROWS)
    if dropped:
        if save_claims():
            # The save rotates the dead rows into .1; purge so a recovery
            # cannot hand them to a rechartered id (#1886).
            _CLAIMS_STORE.purge_backup()
        else:
            # The rows are gone for this run; the next send rewrites the file.
            print(
                "Warning: claims could not be saved after a guild dissolved",
                flush=True,
            )
    return dropped


def _valid_trust_receiver(receiver, record):
    if not isinstance(receiver, str) or not receiver or not isinstance(record, dict):
        return False
    for row in record.values():
        if not isinstance(row, dict):
            return False
        honest = _finite_int(row.get("honest"), minimum=0)
        total = _finite_int(row.get("total"), minimum=0)
        if honest is None or total is None or honest > total:
            return False
    return True


def _valid_reported_outcomes(raw):
    if not isinstance(raw, list):
        return set()
    loaded = set()
    for entry in raw:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            continue
        receiver, cid = entry
        if not isinstance(receiver, str) or len(receiver) > MAX_NAME_LEN:
            continue
        cid = _finite_int(cid, minimum=1)
        key = receiver.strip().lower()
        if cid is None or not key:
            continue
        loaded.add((key, cid))
    return loaded


def _prune_reported_outcomes():
    """Drop reports for claims that no longer exist; claim ids never reuse.

    The set is persisted in trust.json, so a pair whose claim was evicted or
    dissolved could never be reported again and would grow the file forever
    (#1887).
    """
    live = {row.get("id") for row in CLAIM_ROWS if isinstance(row, dict)}
    stale = {key for key in _REPORTED_OUTCOMES if key[1] not in live}
    _REPORTED_OUTCOMES.difference_update(stale)
    return len(stale)


def _prune_trust_rows(store=None, receivers=None, sources=None):
    """Drop the least-evidenced trust rows past the caps (#2236).

    The table is keyed by names that may never return, so a flood of new names
    must not grow memory or the file without bound. Rows with the highest
    claim totals survive; the name is the tie-break for determinism.
    """
    store = TRUST_ROWS if store is None else store
    receivers = TRUST_RECEIVER_CAP if receivers is None else receivers
    sources = TRUST_SOURCE_CAP if sources is None else sources
    dropped = 0
    for receiver in list(store):
        rows = store[receiver]
        if not isinstance(rows, dict) or len(rows) <= sources:
            continue
        ranked = sorted(
            rows.items(), key=lambda item: (-(item[1].get("total", 0)), item[0])
        )[:sources]
        dropped += len(rows) - len(ranked)
        store[receiver] = dict(ranked)
    if len(store) > receivers:
        ranked = sorted(
            store.items(),
            key=lambda item: (
                -sum(row.get("total", 0) for row in item[1].values()),
                item[0],
            ),
        )[:receivers]
        dropped += len(store) - len(ranked)
        store.clear()
        store.update(ranked)
    return dropped


def _decode_trust(data, source, path):
    raw = data.get("receivers")
    if _torn_collection(data, "receivers", dict, source):
        return durable_state.RETRY
    # A torn reported set would load empty and the next save would write it
    # back, losing every duplicate-report guard (#1967).
    if _torn_collection(data, "reported", list, source):
        return durable_state.RETRY
    if not isinstance(raw, dict):
        return {}, None
    loaded = {}
    for receiver, record in raw.items():
        torn = None
        if isinstance(record, dict):
            for row in record.values():
                torn = _wrong_typed(row, (("honest", _is_int), ("total", _is_int)))
                if torn is not None:
                    break
        if torn is not None and _torn_row(
            source, path, torn, (TRUST_VERSION,), f"receiver {receiver!r}"
        ):
            return durable_state.RETRY
        if not _valid_trust_receiver(receiver, record):
            continue
        key = str(receiver).strip().lower()
        if not key:
            continue
        loaded[key] = {
            str(source_name)
            .strip()
            .lower(): {
                "honest": int(row["honest"]),
                "total": int(row["total"]),
            }
            for source_name, row in record.items()
            if isinstance(source_name, str) and source_name.strip()
        }
    _prune_trust_rows(loaded)
    _REPORTED_OUTCOMES.clear()
    _REPORTED_OUTCOMES.update(_valid_reported_outcomes(data.get("reported")))
    return loaded, None


_TRUST_RECOVERED_FROM_BACKUP = False


def _set_trust_recovered(value):
    global _TRUST_RECOVERED_FROM_BACKUP
    _TRUST_RECOVERED_FROM_BACKUP = value


def _trust_generations():
    # The primary is still corrupt after a backup recovery. Rotating it into
    # .1 would destroy the only readable copy before the new primary lands.
    return 0 if _TRUST_RECOVERED_FROM_BACKUP else 1


_TRUST_STORE = DURABLE.register(
    durable_state.Adapter(
        name="trust",
        path=lambda: TRUST_FILE,
        decode=_decode_trust,
        encode=lambda: {
            "version": TRUST_VERSION,
            "receivers": TRUST_ROWS,
            "reported": [
                [receiver, cid] for receiver, cid in sorted(_REPORTED_OUTCOMES)
            ],
        },
        empty=dict,
        versions=(TRUST_VERSION,),
        shape_falls_back=True,
        recovered=durable_state.Ref(
            lambda: _TRUST_RECOVERED_FROM_BACKUP, _set_trust_recovered
        ),
        generations=_trust_generations,
    )
)


def load_trust(path=None):
    return _TRUST_STORE.open(path).state


def save_trust(path=None):
    _prune_reported_outcomes()
    _prune_trust_rows()
    return _TRUST_STORE.save(path)


def _trust_update(receiver, source, honest, trust=None):
    store = TRUST_ROWS if trust is None else trust
    receiver_key = str(receiver or "").strip().lower()
    source_key = str(source or "").strip().lower()
    if not receiver_key or not source_key:
        return None
    row = store.setdefault(receiver_key, {}).setdefault(
        source_key, {"honest": 0, "total": 0}
    )
    row["total"] += 1
    if honest:
        row["honest"] += 1
    return row


def _trust_score(receiver, source, trust=None):
    store = TRUST_ROWS if trust is None else trust
    row = store.get(str(receiver or "").strip().lower(), {}).get(
        str(source or "").strip().lower()
    )
    if row is None or row.get("total", 0) <= 0:
        return None
    return row["honest"] / row["total"]


def _valid_market_row(row, owner_key, seen):
    if not isinstance(row, dict):
        return False
    oid = row.get("id")
    if isinstance(oid, bool) or not isinstance(oid, int) or oid <= 0 or oid in seen:
        return False
    owner = row.get(owner_key)
    if not isinstance(owner, str) or not owner or len(owner) > MAX_NAME_LEN:
        return False
    iid = row.get("item")
    if not isinstance(iid, str) or not iid:
        return False
    price = row.get("price")
    if isinstance(price, bool) or not isinstance(price, int) or price <= 0:
        return False
    if price > MARKET_PRICE_MAX:
        # The loader is the second entry point for the price. Unbounded, it
        # mints escrow the command path would refuse (#1969).
        return False
    ts = _finite_number(row.get("ts"))
    if ts is None or ts > time.time() + MARKET_TIME_SKEW_SECONDS:
        return False
    row["ts"] = ts
    return True


def _refund_market_row(row, owner_key, claim=None, banked=None):
    """Return escrow from a row that cannot be restored, banking it offline."""
    if not isinstance(row, dict):
        return None
    owner = row.get(owner_key)
    if not isinstance(owner, str) or not owner:
        return None
    entry = get_score_entry(owner)
    if claim is not None and _recovery_claimed(entry, claim):
        return claim
    applied = False
    if owner_key == "seller":
        iid = row.get("item")
        if isinstance(iid, str) and iid:
            seller = _online_player(owner)
            if seller is not None:
                if not _deliver_item_or_bank(seller, iid) and banked is not None:
                    banked.append(iid)
            else:
                entry.setdefault("item_bank", []).append(iid)
            if row.get("gathered"):
                _credit_gathered(owner, iid, 1)
            mark_scores_dirty()
            applied = True
    else:
        price = row.get("price")
        if isinstance(price, int) and not isinstance(price, bool) and price > 0:
            # The loader rejects a row priced past MARKET_PRICE_MAX (#1969),
            # and the command path never escrows more than that, so paying
            # its face value would mint gold a corrupted row never held
            # (#2010).
            entry["gold_bank"] = entry.get("gold_bank", 0) + min(
                price, MARKET_PRICE_MAX
            )
            mark_scores_dirty()
            applied = True
    if not applied:
        return None
    if claim is not None:
        _recovery_record(entry, claim)
    return claim


def _save_market_rows(path, orders, bids):
    return _atomic_json_write(
        path,
        {"version": MARKET_VERSION, "orders": orders, "bids": bids},
        _market_generations(),
    )


def _settle_market_rows(recovery_rows, claims=None, banked=None):
    _market_backup_stale()
    satisfied = set()
    for index, (row, owner_key) in enumerate(recovery_rows):
        claim = claims[index] if claims is not None else None
        done = _refund_market_row(row, owner_key, claim, banked)
        if done is not None:
            satisfied.add(done)
    mark_market_dirty()
    return satisfied


def _settle_bid_rows(rows, claims=None):
    """Refund bid escrow once, to the purse when the buyer is online (#1829)."""
    _market_backup_stale()
    satisfied = set()
    for index, row in enumerate(rows):
        bid = row.get("row") if isinstance(row, dict) else None
        if not isinstance(bid, dict):
            continue
        claim = claims[index] if claims is not None else None
        entry = get_score_entry(str(bid.get("buyer", "")))
        if claim is not None and _recovery_claimed(entry, claim):
            satisfied.add(claim)
            continue
        price = bid.get("price")
        if not isinstance(price, int) or isinstance(price, bool) or price <= 0:
            continue
        price = min(price, MARKET_PRICE_MAX)
        buyer = _online_player(bid.get("buyer", ""))
        if buyer is not None:
            buyer.gold += price
        else:
            entry["gold_bank"] = entry.get("gold_bank", 0) + price
        if claim is not None:
            _recovery_record(entry, claim)
            satisfied.add(claim)
        mark_scores_dirty()
    mark_market_dirty()
    return satisfied


def _settle_bid_refunds(bids):
    """Refund bid escrow through the market recovery journal (#1829).

    A bid leaves market.json while its refund lands in scores.json, and the
    two save apart. The refund carries a claim recorded in the buyer's score
    entry, and the sidecar stays until that entry is on disk, so a restart
    cannot pay the same escrow twice. False when the journal cannot be written.
    """
    rows = [{"row": bid, "owner": "buyer"} for bid in bids]
    recovery = _journaled_recovery(
        "market",
        MARKET_FILE,
        {"version": MARKET_VERSION, "orders": market_orders, "bids": market_bids},
        rows,
        lambda claims: _settle_bid_rows(rows, claims),
        write=lambda: _save_market_rows(MARKET_FILE, market_orders, market_bids),
    )
    return _MARKET_STORE.settle_recovery(recovery)


def _settle_ask_returns(asks, banked=None):
    """Return ask items through the market recovery journal (#1873).

    An ask leaves market.json while its item lands in the seller's pack or
    item bank, and the two save apart. The return carries a claim recorded in
    the seller's score entry, and the sidecar stays until that entry is on
    disk, so a restart cannot return the item twice. False when the journal
    cannot be written.
    """
    rows = [{"row": ask, "owner": "seller"} for ask in asks]
    recovery = _journaled_recovery(
        "market",
        MARKET_FILE,
        {"version": MARKET_VERSION, "orders": market_orders, "bids": market_bids},
        rows,
        lambda claims: _settle_market_rows(
            [(ask, "seller") for ask in asks], claims, banked
        ),
        write=lambda: _save_market_rows(MARKET_FILE, market_orders, market_bids),
    )
    return _MARKET_STORE.settle_recovery(recovery)


def _decode_market(data, source, path):
    global _id_counter
    orders, bids = [], []
    seen = set()
    kept = {}
    invalid = []
    duplicates = []
    for key, owner_key, target in (
        ("orders", "seller", orders),
        ("bids", "buyer", bids),
    ):
        rows = data.get(key)
        if _torn_collection(data, key, list, source):
            return durable_state.RETRY
        if not isinstance(rows, list):
            continue
        for row in rows:
            oid = row.get("id") if isinstance(row, dict) else None
            if isinstance(oid, int) and not isinstance(oid, bool) and oid in seen:
                # The kept row was normalized, so compare like with like.
                ts = _finite_number(row.get("ts"))
                if ts is not None:
                    row["ts"] = ts
                duplicates.append((row, owner_key))
                continue
            if not _valid_market_row(row, owner_key, seen):
                invalid.append((row, owner_key))
                continue
            seen.add(row["id"])
            kept[row["id"]] = row
            target.append(row)
    # An identical copy is the same escrowed property as the kept row, so
    # only a colliding row that differs may be refunded (#1712).
    recovery_rows = []
    for row, owner_key in invalid + duplicates:
        oid = row.get("id") if isinstance(row, dict) else None
        if isinstance(oid, int) and not isinstance(oid, bool) and row == kept.get(oid):
            continue
        if any(row == other for other, _ in recovery_rows):
            continue
        recovery_rows.append((row, owner_key))
    recovery = None
    if recovery_rows:
        # The rows are journaled before the clean write and their refund
        # carries a claim, so a crash cannot lose or repeat it (#1485). A
        # failed write holds the rows and blocks market saves until it lands.
        recovery = _journaled_recovery(
            "market",
            path,
            {"version": MARKET_VERSION, "orders": orders, "bids": bids},
            [{"row": row, "owner": owner_key} for row, owner_key in recovery_rows],
            lambda claims: _settle_market_rows(recovery_rows, claims),
            write=lambda: _save_market_rows(path, orders, bids),
        )
    if seen:
        current = next(_id_counter)
        _id_counter = itertools.count(max(current, max(seen)) + 1)
    return (orders, bids), recovery


def _set_market_dirty(value):
    global _market_dirty
    _market_dirty = value


def _set_market_pending(value):
    global _MARKET_PENDING_CLEANUP
    _MARKET_PENDING_CLEANUP = value


_MARKET_RECOVERED_FROM_BACKUP = False


def _set_market_recovered(value):
    global _MARKET_RECOVERED_FROM_BACKUP
    _MARKET_RECOVERED_FROM_BACKUP = value


def _market_generations():
    # The primary is still corrupt after a backup recovery. Rotating it into
    # .1 would destroy the only readable copy before the new primary lands.
    return 0 if _MARKET_RECOVERED_FROM_BACKUP else 1


_MARKET_BACKUP_PURGE = False


def _market_backup_stale():
    """Mark the rotated copy stale after a market row was settled.

    A sold ask or refunded bid leaves the primary, but the previous
    generation still holds it, and a recovery from that backup would pay
    the row a second time (#2163).
    """
    global _MARKET_BACKUP_PURGE
    _MARKET_BACKUP_PURGE = True


def _market_saved():
    global _MARKET_BACKUP_PURGE
    if _MARKET_BACKUP_PURGE and _MARKET_STORE.purge_backup():
        _MARKET_BACKUP_PURGE = False


_MARKET_STORE = DURABLE.register(
    durable_state.Adapter(
        name="market",
        path=lambda: MARKET_FILE,
        decode=_decode_market,
        encode=lambda: {
            "version": MARKET_VERSION,
            "orders": market_orders,
            "bids": market_bids,
        },
        empty=lambda: ([], []),
        versions=(MARKET_VERSION,),
        shape_falls_back=True,
        dirty=durable_state.Ref(lambda: _market_dirty, _set_market_dirty),
        pending=durable_state.Ref(lambda: _MARKET_PENDING_CLEANUP, _set_market_pending),
        on_saved=_market_saved,
        recovered=durable_state.Ref(
            lambda: _MARKET_RECOVERED_FROM_BACKUP, _set_market_recovered
        ),
        generations=_market_generations,
        block_on_pending_failure=False,
        warn_pending_once=True,
    )
)


def load_market(path=None):
    return _MARKET_STORE.open(path).state


def save_market(path=None):
    return _MARKET_STORE.save(path)


def _valid_commission_row(row, cid):
    if not isinstance(row, dict) or row.get("id") != cid:
        return False
    if not all(
        isinstance(row.get(key), str) and row[key] for key in ("poster", "target")
    ):
        return False
    for key in ("required_kills", "reward_gold", "reward_xp", "escrow"):
        value = row.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return False
    if not 1 <= row["required_kills"] <= COMMISSION_MAX_KILLS:
        return False
    if row["reward_xp"] > COMMISSION_MAX_XP:
        return False
    if row["reward_gold"] > COMMISSION_MAX_GOLD or row["escrow"] > COMMISSION_MAX_GOLD:
        return False
    # A persisted progress map is read by kill attribution, the sibling sync
    # and the dashboard snapshot; a list or a non-numeric count crashes the
    # first two (#2061). Keep only real hunter -> count pairs.
    progress = row.get("progress")
    if progress is not None:
        if not isinstance(progress, dict):
            return False
        for hunter, count in progress.items():
            if not isinstance(hunter, str):
                return False
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                return False
    if row.get("status") not in ("open", *COMMISSION_TERMINAL_STATUSES):
        return False
    if row["status"] == "open":
        if row["reward_gold"] <= 0 and row["reward_xp"] <= 0:
            return False
        if row["escrow"] != row["reward_gold"]:
            return False
    # prune_commissions does max(created_ts, filled_ts), so anything but a
    # real number here kills the NPC tick loop after load (#1691).
    filled_ts = row.get("filled_ts")
    if filled_ts is not None and filled_ts != 0:
        if isinstance(filled_ts, bool) or not isinstance(filled_ts, (int, float)):
            return False
        filled = _finite_number(filled_ts)
        if filled is None or filled < 0:
            return False
    # tick_standing_bounties puts standing in a set, so a list is unhashable
    # and crashes the same loop (#1691). Family keys vary in length, so only
    # the type is checked.
    standing = row.get("standing")
    if standing:
        if not isinstance(standing, str):
            return False
    ts = row.get("created_ts")
    return (
        isinstance(ts, (int, float))
        and not isinstance(ts, bool)
        and _finite_number(ts) is not None
    )


def _refund_commission_row(row, claim=None):
    """Bank prepaid gold from a bounty row that cannot be restored."""
    if not isinstance(row, dict):
        return None
    poster = row.get("poster")
    escrow = row.get("escrow")
    if not isinstance(poster, str) or not poster:
        return None
    if not isinstance(escrow, int) or isinstance(escrow, bool) or escrow <= 0:
        return None
    # A lowered knob must not erase escrow that was valid when the bounty was
    # posted: refund up to the largest escrow a post could ever hold (#2148,
    # #2208).
    refund_bound = COMMISSION_REFUND_MAX_GOLD
    if escrow > refund_bound:
        # A corrupted row can leave escrow past the bound. The excess was
        # never real escrow the command path could hold, so say what is
        # dropped instead of minting it.
        print(
            f"Warning: commission #{row.get('id')} escrow {str(escrow)[:40]} is "
            f"past the refund bound; refunding {refund_bound}",
            flush=True,
        )
        escrow = refund_bound
    if row.get("standing"):
        # A standing bounty was funded by the treasury, not a player, so its
        # escrow goes back there and there is no durable claim to keep.
        _treasury_refund(escrow)
        return None
    entry = get_score_entry(poster)
    if claim is not None and _recovery_claimed(entry, claim):
        return claim
    entry["gold_bank"] = entry.get("gold_bank", 0) + escrow
    if claim is not None:
        _recovery_record(entry, claim)
    mark_scores_dirty()
    return claim


def _save_commission_rows(path, rows):
    return _atomic_json_write(
        path,
        {"version": COMMISSIONS_VERSION, "commissions": rows},
        _commissions_generations(),
    )


def _settle_commission_rows(recovery_rows, claims=None):
    _commissions_backup_stale()
    satisfied = set()
    for index, row in enumerate(recovery_rows):
        claim = claims[index] if claims is not None else None
        done = _refund_commission_row(row, claim)
        if done is not None:
            satisfied.add(done)
    mark_commissions_dirty()
    return satisfied


def _reset_commission_counter():
    global _commission_counter
    _commission_counter = itertools.count(1)


def _decode_commissions(data, source, path):
    global _commission_counter
    rows = data.get("commissions")
    if _torn_collection(data, "commissions", list, source):
        return durable_state.RETRY
    if not isinstance(rows, list):
        return {}, None
    loaded = {}
    invalid = []
    duplicates = []
    for row in rows:
        cid = row.get("id") if isinstance(row, dict) else None
        if isinstance(cid, int) and not isinstance(cid, bool) and cid in loaded:
            duplicates.append(row)
            continue
        if (
            isinstance(cid, bool)
            or not isinstance(cid, int)
            or not _valid_commission_row(row, cid)
        ):
            invalid.append(row)
            continue
        if row["status"] != "open" and row["escrow"] > 0:
            # A terminal row that still holds escrow was saved between the
            # status flip and the payout; journal the refund instead of
            # loading it and pruning the gold later (#1830).
            invalid.append(row)
            continue
        _prune_commission_progress(row.get("progress"))
        loaded[cid] = row
    # An identical copy is the same escrowed gold as the kept row, so only a
    # colliding row that differs may be refunded (#1712).
    recovery_rows = _distinct_recovery(invalid + duplicates, loaded)
    recovery = None
    if recovery_rows:
        clean = list(loaded.values())
        recovery = _journaled_recovery(
            "commissions",
            path,
            {"version": COMMISSIONS_VERSION, "commissions": clean},
            recovery_rows,
            lambda claims: _settle_commission_rows(recovery_rows, claims),
            write=lambda: _save_commission_rows(path, clean),
        )
    _commission_counter = itertools.count(max(loaded, default=0) + 1)
    return loaded, recovery


def _set_commissions_dirty(value):
    global _commissions_dirty
    _commissions_dirty = value


def _set_commissions_pending(value):
    global _COMMISSIONS_PENDING_CLEANUP
    _COMMISSIONS_PENDING_CLEANUP = value


_COMMISSIONS_RECOVERED_FROM_BACKUP = False


def _set_commissions_recovered(value):
    global _COMMISSIONS_RECOVERED_FROM_BACKUP
    _COMMISSIONS_RECOVERED_FROM_BACKUP = value


def _commissions_generations():
    # The primary is still corrupt after a backup recovery. Rotating it into
    # .1 would destroy the only readable copy before the new primary lands.
    return 0 if _COMMISSIONS_RECOVERED_FROM_BACKUP else 1


_COMMISSIONS_BACKUP_PURGE = False


def _commissions_backup_stale():
    """Mark the rotated copy stale after a commission paid out.

    The previous generation can still hold an open row that was filled,
    cancelled or expired, and a recovery from that backup would pay its
    escrow again (#2164).
    """
    global _COMMISSIONS_BACKUP_PURGE
    _COMMISSIONS_BACKUP_PURGE = True


def _commissions_saved():
    global _COMMISSIONS_BACKUP_PURGE
    if _COMMISSIONS_BACKUP_PURGE and _COMMISSIONS_STORE.purge_backup():
        _COMMISSIONS_BACKUP_PURGE = False


_COMMISSIONS_STORE = DURABLE.register(
    durable_state.Adapter(
        name="commissions",
        path=lambda: COMMISSIONS_FILE,
        decode=_decode_commissions,
        encode=lambda: {
            "version": COMMISSIONS_VERSION,
            "commissions": list(_commissions.values()),
        },
        empty=dict,
        versions=(COMMISSIONS_VERSION,),
        shape_falls_back=True,
        on_saved=_commissions_saved,
        dirty=durable_state.Ref(lambda: _commissions_dirty, _set_commissions_dirty),
        pending=durable_state.Ref(
            lambda: _COMMISSIONS_PENDING_CLEANUP, _set_commissions_pending
        ),
        recovered=durable_state.Ref(
            lambda: _COMMISSIONS_RECOVERED_FROM_BACKUP, _set_commissions_recovered
        ),
        generations=_commissions_generations,
        block_on_pending_failure=False,
        warn_pending_once=True,
        on_open_start=_reset_commission_counter,
    )
)


def load_commissions(path=None):
    return _COMMISSIONS_STORE.open(path).state


def save_commissions(path=None):
    return _COMMISSIONS_STORE.save(path)


_MARKET_PENDING_CLEANUP = None
_COMMISSIONS_PENDING_CLEANUP = None
_market_dirty = False
_commissions_dirty = False


def mark_market_dirty():
    DURABLE.mark_dirty("market")


def mark_commissions_dirty():
    DURABLE.mark_dirty("commissions")


async def market_save_loop():
    def retry_purge():
        # A failed backup purge must not wait for unrelated market activity:
        # a save rotates the settled rows out of .1 anyway.
        if _MARKET_BACKUP_PURGE:
            mark_market_dirty()

    await DURABLE.save_loop("market", MARKET_SAVE_SECONDS, retry_purge)


async def commissions_save_loop():
    def retry_purge():
        # Same retry as the market: a failed purge leaves the flag set.
        if _COMMISSIONS_BACKUP_PURGE:
            mark_commissions_dirty()

    await DURABLE.save_loop("commissions", COMMISSIONS_SAVE_SECONDS, retry_purge)


# Commissions load after the config pass at the module bottom: the loader
# validates persisted bounties against COMMISSION_MAX_*, and the defaults
# would reject rows the operator's server_config.json allows (#1526).
_commissions = {}

# A bad seed used to raise at import and take the whole server down, so it
# falls back to 0 like every other numeric env var (#1413).
WORLD_SEED = _finite_number(os.environ.get("TEXTMMO_GM_SEED", 0) or 0)
if WORLD_SEED is None:
    print("Warning: TEXTMMO_GM_SEED is not a finite number; using 0", flush=True)
    WORLD_SEED = 0.0
tax_treasury = float(WORLD_SEED)
tax_collected_lifetime = 0.0
tax_sunk_lifetime = 0.0  # gross inflow removed by the reserve sink (#403)
ge_coffer = {
    "version": GE_COFFER_VERSION,
    "gold": 0.0,
    "day": "",
    "sunk_today": {},
    "sunk_lifetime": 0,
}
BANK_SAVE_SECONDS = 30.0
_BANK_FILE_BLOCKED = False
_BANK_RECOVERED_FROM_BACKUP = False
_bank_dirty = False


def mark_bank_dirty():
    DURABLE.mark_dirty("bank")


def _set_bank_blocked(value):
    global _BANK_FILE_BLOCKED
    _BANK_FILE_BLOCKED = value


def _set_bank_recovered(value):
    global _BANK_RECOVERED_FROM_BACKUP
    _BANK_RECOVERED_FROM_BACKUP = value


def _bank_generations():
    # The primary is still corrupt after a backup recovery. Rotating it into
    # .1 would destroy the only readable copy before the new primary lands.
    return 0 if _BANK_RECOVERED_FROM_BACKUP else 1


def _set_bank_dirty(value):
    global _bank_dirty
    _bank_dirty = value


def _decode_bank(data, source, path):
    raw = data.get("last_interest_ts")
    saved = _finite_number(raw)
    if "last_interest_ts" in data and saved is None:
        if _torn_row(source, path, "last_interest_ts", (BANK_VERSION,)):
            return durable_state.RETRY
    return (saved if saved is not None and saved > 0 else 0.0), None


def _bank_payload():
    """The bank file: the interest clock, never ahead of the saved credits."""
    clock = _bank_clock_saved if _bank_clock_pending else _last_bank_interest_ts
    return {"version": BANK_VERSION, "last_interest_ts": round(clock, 3)}


_BANK_STORE = DURABLE.register(
    durable_state.Adapter(
        name="bank",
        path=lambda: BANK_FILE,
        decode=_decode_bank,
        encode=_bank_payload,
        empty=lambda: 0.0,
        versions=(BANK_VERSION,),
        blocked=durable_state.Ref(lambda: _BANK_FILE_BLOCKED, _set_bank_blocked),
        recovered=durable_state.Ref(
            lambda: _BANK_RECOVERED_FROM_BACKUP, _set_bank_recovered
        ),
        generations=_bank_generations,
        dirty=durable_state.Ref(lambda: _bank_dirty, _set_bank_dirty),
        clear_dirty_on_save=True,
    )
)


def load_bank(path=None):
    return _BANK_STORE.open(path).state


def save_bank(path=None):
    return _BANK_STORE.save(path)


async def bank_save_loop():
    await DURABLE.save_loop("bank", BANK_SAVE_SECONDS)


# A saved clock in the future would lock interest out until it passed, so a
# clock that moved backwards caps at now. A missing file starts the clock now,
# exactly like a fresh server.
_saved_bank_ts = load_bank()


def _bank_clock(saved, now=None, stamps=()):
    """The interest clock to start from, never ahead of what was paid.

    The saved clock lives in bank.json and the payout stamps in scores.json,
    and the two files save apart. A clock ahead of every stamp means the last
    payout's credit did not reach disk, so starting from the stamps pays it
    once instead of skipping a period that was never paid (#1781).
    """
    now = time.time() if now is None else now
    if saved <= 0:
        # No bank file: a fresh server, so the clock starts now.
        return now
    # A stamp from the future is no payment record (clock rollback or a
    # corrupt value) and must not mask a real older one.
    newest = max((stamp for stamp in stamps if 0 < stamp <= now), default=None)
    clock = min(saved, now)
    return min(clock, newest) if newest is not None else clock


def _bank_payout_stamps():
    """Saved per-account payout stamps."""
    for entry in SCORES.values():
        if not isinstance(entry, dict):
            continue
        stamp = _finite_number(entry.get("bank_interest_ts", 0))
        if stamp is not None and stamp > 0:
            yield stamp


_last_bank_interest_ts = _bank_clock(_saved_bank_ts, stamps=_bank_payout_stamps())
# A paid tick may not persist its clock before the scores save that carries the
# credit, or a crash between the two files skips the period (#1781).
# _bank_clock_saved is the last clock backed by a scores save; while
# _bank_clock_pending is set, bank.json keeps writing it.
_bank_clock_pending = 0.0
_bank_clock_saved = _last_bank_interest_ts


def _release_bank_clock():
    """Let a paid tick's clock reach bank.json once scores holds its credits."""
    global _bank_clock_pending, _bank_clock_saved
    if not _bank_clock_pending:
        return
    _bank_clock_saved = _bank_clock_pending
    _bank_clock_pending = 0.0
    mark_bank_dirty()


# Lifetime interest accounting since process start (#1489). A sampled bank
# balance cannot tell interest from a deposit or any other bank credit, so the
# tick records what it paid and which source funded it.
_bank_interest_ticks = 0
_bank_interest_paid = 0
_bank_interest_paid_treasury = 0
_bank_interest_paid_mint = 0

# Claim and trust state is separate from intel: a newer version loads empty
# and blocks saves until an operator moves the file aside.
CLAIM_RNG = random.Random(int(float(WORLD_SEED)) + CLAIM_SEED_SALT)
CLAIM_ROWS, CLAIM_SEQ = load_claims()
TRUST_ROWS = load_trust()

# Standing-bid (buy order) fees (#158): broker fee on bid creation, relist
# fee on bid modify, both as a percent of the (new) bid value, sunk to the
# GM treasury. Config-overridable like every other economy knob.
BROKER_FEE_PCT = economy_rules.BROKER_FEE_PCT
RELIST_FEE_PCT = economy_rules.RELIST_FEE_PCT


def _broker_fee(value, pct):
    """Sunk bid-management fee: percent of value, at least 1 gold."""
    return economy_rules.broker_fee(value, pct)


def _bounded_price(value):
    """A non-negative int price the fee float math can handle, or None.

    int(value * pct / 100) overflows for an int past the double range, which
    used to surface as "command failed on that input" (#1720).
    """
    return _finite_int(value, minimum=0, maximum=MARKET_PRICE_MAX)


def item_suggested_price(iid):
    return ITEM_DEFS.get(iid, {}).get("value", 1) or 1


def market_slot_price(current_slots):
    """Gold cost of the next stall slot: doubling from the base price."""
    return economy_rules.market_slot_price(
        current_slots,
        MARKET_SLOT_PRICE_BASE,
        MARKET_ORDER_SLOTS_BASE,
        MARKET_SLOTS_MAX,
    )


def _market_order_dict(order):
    iid = order["item"]
    return {
        "id": order["id"],
        "seller": order["seller"],
        "item": ITEM_DEFS.get(iid, {}).get("name", iid),
        "price": order["price"],
        "ts": order.get("ts", 0),
    }


def _market_bid_dict(bid):
    iid = bid["item"]
    return {
        "id": bid["id"],
        "buyer": bid["buyer"],
        "item": ITEM_DEFS.get(iid, {}).get("name", iid),
        "price": bid["price"],
        "ts": bid.get("ts", 0),
    }


def _own_open_orders(name):
    """Asks + bids resting for one identity (shared stall slots, #158)."""
    low = str(name or "").lower()
    return sum(
        1 for o in market_orders if str(o.get("seller", "")).lower() == low
    ) + sum(1 for b in market_bids if str(b.get("buyer", "")).lower() == low)


def _online_player(name):
    for p in players_by_name.get(str(name or "").lower(), ()):
        if p.logged_in:
            return p
    return None


COMPANION_SUMMONED = set()
COMPANION_TARGETS = {}
COMPANION_LAST_ATTACK = {}
DAMAGE_STATS = {"player": 0, "companion": 0}
# Who last hurt a player, and every death this process has seen. The gate's
# death floors are an aggregate; without the killer and the room there is no
# way to tell a one-tick wild stack from a slow bleed in the town square.
LAST_HIT = {}
DEATH_LOG = []
DEATH_LOG_CAP = 400
DEATH_LOG_INSTANCE = f"{os.getpid()}-{time.time_ns()}"
DEATH_LOG_SEQ = 0


def _companion_store(name, create=False):
    key = str(name or "").lower()
    if not key:
        return None
    store = COMPANION_PLAYERS.get(key)
    if store is None and create:
        if len(COMPANION_PLAYERS) >= COMPANION_MAX_PLAYERS:
            return None
        store = {"companions": [], "active": 0, "updated_at": time.time()}
        COMPANION_PLAYERS[key] = store
    return store


def _companion_active(name):
    store = _companion_store(name)
    if not store:
        return None
    records = store.get("companions") or []
    if not records:
        return None
    try:
        active = int(store.get("active", 0) or 0)
    except (TypeError, ValueError):
        active = 0
    if active < 0 or active >= len(records):
        active = 0
    return records[active]


reconcile_breeding_journal()


def _companion_max_hp(rec):
    spec = COMPANIONS.get(rec.get("species"), {}) if rec else {}
    return max(
        1,
        int(spec.get("base_hp", 20))
        + (int(rec.get("level", 1) or 1) - 1) * int(spec.get("hp_per_level", 0)),
    )


def _companion_attack_power(rec):
    spec = COMPANIONS.get(rec.get("species"), {}) if rec else {}
    return max(
        1,
        int(spec.get("base_attack", 1))
        + (int(rec.get("level", 1) or 1) - 1) * int(spec.get("attack_per_level", 0)),
    )


def _companion_defense(rec):
    spec = COMPANIONS.get(rec.get("species"), {}) if rec else {}
    return max(
        0,
        int(spec.get("base_defense", 0))
        + (int(rec.get("level", 1) or 1) - 1) * int(spec.get("defense_per_level", 0)),
    )


def _companion_is_downed(rec, now=None):
    if not rec:
        return False
    now = now if now is not None else time.time()
    return rec.get("hp", 0) <= 0 or rec.get("downed_until", 0) > now


def _companion_revive_cost(rec, now=None):
    if not _companion_is_downed(rec, now):
        return 0
    now = now if now is not None else time.time()
    deadline = _finite_number(rec.get("downed_until", 0) or 0)
    remaining = max(0.0, (deadline or 0.0) - now)
    remaining = min(
        remaining, float(COMPANION_DOWNED_SECONDS + COMPANION_TIME_SKEW_SECONDS)
    )
    seconds = int(remaining)
    if remaining > seconds:
        seconds += 1
    minutes = max(1, (seconds + 59) // 60)
    return minutes * COMPANION_REVIVE_GOLD_PER_MINUTE


def _companion_heal(rec, fraction):
    rec["hp"] = max(1, int(_companion_max_hp(rec) * fraction + 0.999))
    rec["downed_until"] = 0.0
    mark_companions_dirty()


def _companion_award_xp(owner, amount, reason=None):
    """Companion earns COMPANION_XP_SHARE of the owner's award (#533).

    Runs the player's closed-form level curve against the companion's own xp,
    capped at COMPANION_LEVEL_CAP, then applies the per-level stat bump. No
    extra grind economy: the share is a fraction of an award that already
    happened, not a new source of progress.
    """
    if not owner or amount is None or amount <= 0:
        return []
    rec = _companion_active(owner.name)
    if rec is None:
        return []
    share = float(amount) * COMPANION_XP_SHARE * _companion_xp_mult(rec)
    if share <= 0:
        return []
    xp = float(rec.get("xp") or 0)
    level = int(rec.get("level") or 1)
    xp += share
    needed = xp_to_next(level)
    leveled = []
    while level < COMPANION_LEVEL_CAP and xp >= needed:
        xp -= needed
        level += 1
        needed = xp_to_next(level)
        leveled.append(level)
    # Save XP even if no level-up occurred
    rec["xp"] = xp
    if leveled:
        rec["level"] = level
        mark_companions_dirty()
        vlog(f"{owner.name}'s companion reached level {level} ({reason or 'xp'})")
    else:
        mark_companions_dirty()
    return leveled


def _companion_trait(rec, name):
    """Passive potency from the record; a pet saved before v2 is full strength."""
    if not rec:
        return 1.0
    traits = rec.get("traits")
    value = traits.get(name, 1.0) if isinstance(traits, dict) else 1.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 1.0
    if not math.isfinite(value):
        return 1.0
    return min(1.0, max(0.0, float(value)))


def _companion_attack_mult(rec):
    """Wolf pack_fervor: the pack hits harder while the wolf is engaged (#533)."""
    species = str(rec.get("species") or "")
    passive = COMPANIONS.get(species, {}).get("passive")
    if passive == "pack_fervor":
        return 1.0 + (COMPANION_WOLF_ATTACK_MULT - 1.0) * _companion_trait(
            rec, "pack_fervor"
        )
    return 1.0


def _companion_xp_mult(rec):
    """Wolf pack_fervor: companion earns a harder combat XP curve share (#533)."""
    species = str(rec.get("species") or "")
    passive = COMPANIONS.get(species, {}).get("passive")
    if passive == "pack_fervor":
        return 1.0 + (COMPANION_WOLF_XP_MULT - 1.0) * _companion_trait(
            rec, "pack_fervor"
        )
    return 1.0


def _companion_species(player):
    """Active companion species for a player, or None when none is summoned (#533)."""
    if not player or not player.name:
        return None
    rec = _companion_active(player.name)
    if rec is None:
        return None
    return str(rec.get("species") or "")


def _companion_heal_mult(player):
    """Sheep gentle_blessing: heal and buff effect lasts 20% longer (#533)."""
    if _companion_species(player) == "sheep":
        rec = _companion_active(player.name)
        return 1.0 + (COMPANION_SHEPHERD_HEAL_MULT - 1.0) * _companion_trait(
            rec, "gentle_blessing"
        )
    return 1.0


def _summoned_companion(name):
    key = str(name or "").lower()
    if key not in COMPANION_SUMMONED:
        return None
    rec = _companion_active(key)
    if rec is None or _companion_is_downed(rec):
        return None
    return rec


def _summoned_companions_in_room(room_id):
    out = []
    for key in list(COMPANION_SUMMONED):
        owner = _online_player(key)
        if not owner or owner.room != room_id:
            continue
        rec = _summoned_companion(key)
        if rec is not None:
            out.append((owner, rec))
    return out


def _companion_status_payload(owner):
    now = time.time()
    rec = _companion_active(owner.name)
    if rec is None:
        return {"type": "companion", "has_companion": False}
    max_hp = _companion_max_hp(rec)
    downed = _companion_is_downed(rec, now)
    summoned = _summoned_companion(owner.name) is not None
    return {
        "type": "companion",
        "has_companion": True,
        "species": rec.get("species"),
        "name": rec.get("name"),
        "level": rec.get("level", 1),
        "xp": rec.get("xp", 0),
        "hp": rec.get("hp", 0),
        "max_hp": max_hp,
        "attack": _companion_attack_power(rec),
        "defense": _companion_defense(rec),
        "passive": COMPANIONS.get(rec.get("species"), {}).get("passive"),
        "summoned": summoned,
        "downed": downed,
        "downed_until": rec.get("downed_until", 0) if downed else 0,
        "revive_cost": _companion_revive_cost(rec, now),
        "room": owner.room if summoned else None,
        "script": rec.get("script", ""),
        "dronelang_error": rec.get("_dronelang_error", ""),
    }


def _companion_script_state(rec):
    """Read-only DroneLang state (#535): none, active, or error."""
    if not str(rec.get("script") or "").strip():
        return "none"
    if rec.get("_dronelang_error"):
        return "error"
    return "active"


def _companion_view(player):
    """Owner-facing companion sheet, or None when none is active (#535)."""
    if not player or not player.name:
        return None
    rec = _companion_active(player.name)
    if rec is None:
        return None
    species = str(rec.get("species") or "")
    return {
        "name": rec.get("name", ""),
        "species": species,
        "level": int(rec.get("level") or 1),
        "hp": int(rec.get("hp") or 0),
        "max_hp": _companion_max_hp(rec),
        "attack": _companion_attack_power(rec),
        "defense": _companion_defense(rec),
        "passive": COMPANIONS.get(species, {}).get("passive"),
        "script_state": _companion_script_state(rec),
        "summoned": _summoned_companion(player.name) is not None,
    }


def _companion_retaliate(owner, npc_id, now=None):
    """Stamp the hostile that just hit the owner or their companion."""
    if not npc_id:
        return
    COMPANION_TARGETS[str(owner.name or "").lower()] = (
        npc_id,
        now if now is not None else time.time(),
    )


def _companion_assist_target(owner):
    """Hostile this owner has engaged, or None.

    Assist is owner-initiated (#544 owner call A): cmd_attack and retaliation
    stamp COMPANION_TARGETS for COMPANION_ASSIST_WINDOW_SECONDS, and only that
    stamp arms the pet. A hostile standing in the room is never picked on its
    own, so a summoned pet cannot pull a mob the owner never engaged.
    """
    key = owner.name.lower()
    tracked = COMPANION_TARGETS.get(key)
    if not tracked:
        return None
    npc_id, seen_at = tracked
    if time.time() - seen_at > COMPANION_ASSIST_WINDOW_SECONDS:
        COMPANION_TARGETS.pop(key, None)
        return None
    for npc in npcs_in_room(owner.room):
        if npc.get("id") != npc_id:
            continue
        # Assist stops at 1 HP so the owner keeps the killing blow; a mob that
        # can no longer be damaged must not hold the slot until the window ends.
        if is_quest_giver(npc["id"]) or npc.get("hp", 0) <= 1:
            COMPANION_TARGETS.pop(key, None)
            return None
        return npc
    COMPANION_TARGETS.pop(key, None)
    return None


async def _companion_attack_npc(owner, rec, npc, swing_dmg=0):
    """Land one pet hit funded by the owner's swing. Returns True on damage."""
    if not npc or npc.get("hp", 0) <= 0:
        return False
    max_dmg = max(0, int(npc.get("hp", 0)) - 1)
    if max_dmg <= 0:
        return False
    if swing_dmg <= 0:
        # No owner swing, no pet damage: banking credit must not fund a
        # later tick into an attack of its own (#590).
        return False
    # The pet rides the owner's own swing: one hit per owner swing on the same
    # hostile, and never on a clock of its own, so a dead or afk owner stops it
    # (#590). The credit carries the fractional remainder instead of flooring
    # each swing -- int(1 * S) throws away most of a level-1 owner's 1-3 swing
    # -- and the cap bounds what a pause can carry into the next strike.
    credit = float(rec.get("swing_credit", 0.0)) + swing_dmg * (
        COMPANION_ASSIST_SWING_FRAC
    )
    credit = min(credit, COMPANION_ASSIST_SWING_CREDIT_CAP)
    allowed = int(credit)
    if allowed <= 0:
        rec["swing_credit"] = credit
        return False
    dmg = min(
        max_dmg,
        allowed,
        random.randint(
            1, int(_companion_attack_power(rec) * _companion_attack_mult(rec))
        ),
    )
    rec["swing_credit"] = credit - dmg
    npc["hp"] -= dmg
    DAMAGE_STATS["companion"] += dmg
    npc["contributors"][owner.name] = npc["contributors"].get(owner.name, 0) + dmg
    if npc["hp"] <= 1:
        COMPANION_TARGETS.pop(owner.name.lower(), None)
    else:
        COMPANION_TARGETS[owner.name.lower()] = (npc.get("id"), time.time())
    await send(
        owner,
        {
            "type": "combat",
            "text": f"{rec['name']} hits {npc['name']} for {dmg}.",
        },
    )
    await broadcast_room(
        owner.room,
        {
            "type": "combat",
            "text": f"{rec['name']} hits {npc['name']} for {dmg}.",
        },
        exclude=owner,
    )
    await sync_room(owner.room)
    return dmg > 0


async def _damage_companion(owner, rec, amount, source_name, now=None, source_id=None):
    now = now if now is not None else time.time()
    # Retaliation (#544 owner call A): being hit arms the companion against that
    # NPC without ever pulling a mob the owner ignored.
    _companion_retaliate(owner, source_id, now)
    dmg = max(0, int(amount) - _companion_defense(rec))
    dmg = _training_damage(dmg)
    rec["hp"] = max(0, int(rec.get("hp", 0)) - dmg)
    mark_companions_dirty()
    await send(
        owner,
        {
            "type": "combat",
            "text": f"{source_name} hits {rec['name']} for {dmg}.",
        },
    )
    await broadcast_room(
        owner.room,
        {
            "type": "combat",
            "text": f"{source_name} hits {rec['name']} for {dmg}.",
        },
        exclude=owner,
    )
    if rec["hp"] <= 0 and not rec.get("downed_until"):
        rec["hp"] = 0
        rec["downed_until"] = now + COMPANION_DOWNED_SECONDS
        COMPANION_TARGETS.pop(owner.name.lower(), None)
        mark_companions_dirty()
        cost = _companion_revive_cost(rec, now)
        await send(
            owner,
            {
                "type": "message",
                "text": f"{rec['name']} is downed and retreats. Revive costs {cost} gold, "
                f"or it returns in {COMPANION_DOWNED_SECONDS} seconds.",
            },
        )
        await broadcast_room(
            owner.room,
            {
                "type": "message",
                "text": f"{rec['name']} is downed and retreats.",
            },
            exclude=owner,
        )
    return rec["hp"] <= 0


async def _return_companion_with_owner(owner):
    key = owner.name.lower()
    if key not in COMPANION_SUMMONED:
        return
    rec = _companion_active(key)
    if rec is None:
        return
    if _companion_is_downed(rec):
        _companion_heal(rec, COMPANION_RETURN_HEAL_FRAC)
    await send(
        owner,
        {
            "type": "message",
            "text": f"{rec['name']} returns with you.",
        },
    )


# ---------------------------------------------------------------------------
# Companion DroneLang parser/validator (#534)
# ---------------------------------------------------------------------------


class DroneLangError(Exception):
    """Parse-time or runtime error for DroneLang scripts."""


def _dronelang_tokenize(script: str):
    """Tokenize a DroneLang script into (type, value) tuples."""
    tokens = []
    i = 0
    while i < len(script):
        ch = script[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "#":
            while i < len(script) and script[i] != "\n":
                i += 1
            continue
        if ch in "(){}":
            tokens.append((ch, ch))
            i += 1
            continue
        if ch == ";":
            tokens.append((";", ";"))
            i += 1
            continue
        if ch == "=":
            if i + 1 < len(script) and script[i + 1] == "=":
                tokens.append(("==", "=="))
                i += 2
            else:
                tokens.append(("=", "="))
                i += 1
            continue
        if ch == "!":
            if i + 1 < len(script) and script[i + 1] == "=":
                tokens.append(("!=", "!="))
                i += 2
            else:
                raise DroneLangError("Unexpected '!' (did you mean '!='?)")
            continue
        if ch == "<":
            if i + 1 < len(script) and script[i + 1] == "=":
                tokens.append(("<=", "<="))
                i += 2
            else:
                tokens.append(("<", "<"))
                i += 1
            continue
        if ch == ">":
            if i + 1 < len(script) and script[i + 1] == "=":
                tokens.append((">=", ">="))
                i += 2
            else:
                tokens.append((">", ">"))
                i += 1
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < len(script) and (script[i].isalnum() or script[i] == "_"):
                i += 1
            tokens.append(("IDENT", script[start:i]))
            continue
        if ch.isdigit() or (
            ch == "-" and i + 1 < len(script) and script[i + 1].isdigit()
        ):
            start = i
            i += 1
            while i < len(script) and script[i].isdigit():
                i += 1
            tokens.append(("NUMBER", script[start:i]))
            continue
        if ch == '"':
            start = i
            i += 1
            while i < len(script) and script[i] != '"':
                if script[i] == "\\" and i + 1 < len(script):
                    i += 2
                else:
                    i += 1
            if i >= len(script):
                raise DroneLangError("Unterminated string literal")
            i += 1
            tokens.append(("STRING", script[start:i]))
            continue
        raise DroneLangError(f"Unexpected character: {ch!r}")
    tokens.append(("EOF", ""))
    return tokens


def _dronelang_unescape_string(raw):
    """Decode the escapes the tokenizer skips inside a string body (#910)."""
    out = []
    i = 0
    while i < len(raw):
        if raw[i] == "\\" and i + 1 < len(raw) and raw[i + 1] in ('"', "\\"):
            out.append(raw[i + 1])
            i += 2
        else:
            out.append(raw[i])
            i += 1
    return "".join(out)


class DroneLangParser:
    """Parser for the flat IF/ELSE DroneLang grammar."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0
        self.current = tokens[0] if tokens else ("EOF", "")
        self.visits = 0
        self.rules = []

    def _advance(self):
        self.pos += 1
        if self.pos < len(self.tokens):
            self.current = self.tokens[self.pos]

    def _expect(self, typ, val=None):
        if self.current[0] != typ or (val is not None and self.current[1] != val):
            got = (
                f"{self.current[0]}:{self.current[1]}"
                if self.current[0] != "EOF"
                else "EOF"
            )
            exp = f"{typ}:{val}" if val else typ
            raise DroneLangError(f"Expected {exp}, got {got}")
        self._advance()

    def _check_visit(self):
        self.visits += 1
        if self.visits > DRONELANG_MAX_VISITS:
            raise DroneLangError(
                f"Parse node visit budget exceeded ({DRONELANG_MAX_VISITS})"
            )

    def parse(self):
        """Parse the script and return a list of rule dicts."""
        self._check_visit()
        while self.current[0] != "EOF":
            if len(self.rules) >= DRONELANG_MAX_RULES:
                raise DroneLangError(f"Too many rules (max {DRONELANG_MAX_RULES})")
            self.rules.append(self._parse_rule())
        return self.rules

    def _parse_rule(self):
        self._check_visit()
        if self.current[0] == "IDENT" and self.current[1] == "if":
            self._advance()
            self._expect("(")
            pred = self._parse_predicate()
            self._expect(")")
            self._expect("{")
            then_action = self._parse_action()
            if self.current[0] == ";":
                self._advance()
            self._expect("}")
            else_action = None
            if self.current[0] == "IDENT" and self.current[1] == "else":
                self._advance()
                self._expect("{")
                else_action = self._parse_action()
                if self.current[0] == ";":
                    self._advance()
                self._expect("}")
            self._expect(";")
            return {
                "type": "if",
                "predicate": pred,
                "then": then_action,
                "else": else_action,
            }
        else:
            raise DroneLangError("Expected 'if' at rule start")

    def _parse_predicate(self):
        self._check_visit()
        if self.current[0] != "IDENT":
            raise DroneLangError(f"Expected predicate name, got {self.current}")
        name = self.current[1]
        self._advance()
        if name not in DRONELANG_PREDICATES:
            raise DroneLangError(f"Unknown predicate: {name}")

        args = []
        if name in ("companion_hp_below", "owner_hp_below", "tick_mod"):
            self._expect("(")
            if self.current[0] != "NUMBER":
                raise DroneLangError(f"Expected number argument for {name}")
            arg = int(self.current[1])
            if name == "tick_mod" and arg < 1:
                raise DroneLangError("tick_mod argument must be at least 1")
            args.append(arg)
            self._advance()
            self._expect(")")
        elif name in ("owner_has_item", "room_is", "room_not", "exit_exists"):
            self._expect("(")
            if self.current[0] != "STRING":
                raise DroneLangError(f"Expected string argument for {name}")
            args.append(_dronelang_unescape_string(self.current[1][1:-1]))
            self._advance()
            self._expect(")")
        elif name not in ("always", "owner_in_combat", "sees_hostile", "has_target"):
            raise DroneLangError(f"Unknown predicate: {name}")
        return {"name": name, "args": args}

    def _parse_action(self):
        self._check_visit()
        if self.current[0] != "IDENT":
            raise DroneLangError(f"Expected action name, got {self.current}")
        name = self.current[1]
        self._advance()
        if name == "guard":
            raise DroneLangError("The guard action is not supported")
        if name not in DRONELANG_ACTIONS:
            raise DroneLangError(f"Unknown action: {name}")

        args = []
        if name in DRONELANG_ACTION_TARGET_REQUIRED:
            self._expect("(")
            if name in ("say", "emote"):
                if self.current[0] != "STRING":
                    raise DroneLangError(f"Expected string argument for {name}")
                args.append(_dronelang_unescape_string(self.current[1][1:-1]))
                self._advance()
            else:
                if self.current[0] != "STRING":
                    raise DroneLangError(f"Expected string argument for {name}")
                args.append(_dronelang_unescape_string(self.current[1][1:-1]))
                self._advance()
            self._expect(")")
        elif name in DRONELANG_ACTION_TARGET_FORBIDDEN:
            pass
        else:
            raise DroneLangError(f"Unknown action: {name}")
        return {"name": name, "args": args}


def dronelang_parse(script: str):
    """Parse and validate a DroneLang script. Returns list of rules or raises DroneLangError."""
    if len(script) > DRONELANG_MAX_CHARS:
        raise DroneLangError(f"Script exceeds {DRONELANG_MAX_CHARS} character limit")
    tokens = _dronelang_tokenize(script)
    parser = DroneLangParser(tokens)
    return parser.parse()


# Parsed rules by script text. The cache lives beside the companion records,
# not in them, because records are persisted wholesale; the parsed rules are
# derived state and would only bloat companions.json.
_DRONELANG_RULES = {}


def _dronelang_rules(script):
    """Parsed rules for a script, parsing each distinct text once."""
    rules = _DRONELANG_RULES.get(script)
    if rules is None:
        rules = dronelang_parse(script)
        if len(_DRONELANG_RULES) >= DRONELANG_RULE_CACHE_MAX:
            _DRONELANG_RULES.clear()
        _DRONELANG_RULES[script] = rules
    return rules


def _dronelang_forget(script):
    """Drop a cached parse when its script is replaced or cleared."""
    _DRONELANG_RULES.pop(script, None)


def _dronelang_eval_predicate(owner, rec, pred, now):
    """Evaluate a single predicate. Returns True/False."""
    name = pred["name"]
    args = pred["args"]

    if name == "always":
        return True
    if name == "companion_hp_below":
        max_hp = _companion_max_hp(rec)
        return rec["hp"] < max_hp * args[0] / 100
    if name == "owner_hp_below":
        return owner.hp < owner.max_hp * args[0] / 100
    if name == "owner_in_combat":
        return _companion_assist_target(owner) is not None
    if name == "owner_has_item":
        return any(
            args[0].lower() in ITEM_DEFS.get(i, {}).get("name", "").lower()
            for i in owner.inventory
        )
    if name == "sees_hostile":
        return any(npc.get("hostile") for npc in npcs_in_room(owner.room))
    if name == "has_target":
        return _companion_assist_target(owner) is not None
    if name == "room_is":
        return owner.room == args[0]
    if name == "room_not":
        return owner.room != args[0]
    if name == "exit_exists":
        d = dungeon_for_room(owner.room)
        # Instanced floors keep their exits on the dungeon state, not in ROOMS,
        # so a cleared floor's stairs are invisible to a static lookup (#909).
        exits = (
            dungeon_room_view(owner.room, d)["exits"]
            if d
            else ROOMS.get(owner.room, {}).get("exits", {})
        )
        return args[0] in exits
    if name == "tick_mod":
        return DRONELANG_TICK % args[0] == 0
    return False


async def _dronelang_exec_action(owner, rec, action, now):
    """Execute a single action. Returns True if action was taken."""
    name = action["name"]
    args = action["args"]

    if name == "idle":
        return True
    if name == "follow":
        # Already following by default when summoned
        return True
    if name == "assist":
        target = _companion_assist_target(owner)
        if target:
            # A scripted action reports what the swing contract allowed:
            # with no owner swing there is no damage, so it is no action.
            return await _companion_attack_npc(owner, rec, target)
        return False
    if name == "attack":
        target_name = args[0].lower()
        for npc in npcs_in_room(owner.room):
            if npc.get("hostile") and target_name in npc["name"].lower():
                return await _companion_attack_npc(owner, rec, npc)
        return False
    if name == "gather":
        node_name = args[0].lower()
        for node in gather_nodes_in_room(owner.room):
            if node["item"] not in FIGHTER_MATERIALS and (
                node_name in node["id"].lower()
                or node_name in node["item"].lower()
                or node_name in _iname(node["item"]).lower()
            ):
                if _pack_full(owner):
                    return False
                node["available"] = False
                node["respawn_at"] = now + float(node.get("respawn_seconds", 30))
                qty = random.randint(
                    int(node.get("min_yield", 1)), int(node.get("max_yield", 1))
                )
                qty = min(qty, _inventory_cap(owner) - _inventory_units(owner))
                owner.inventory.extend([node["item"]] * qty)
                _item_created(qty, "gather")
                _credit_gathered(owner.name, node["item"], qty)
                await send(
                    owner,
                    {
                        "type": "message",
                        "text": f"{rec['name']} gathers {qty}x {_iname(node['item'])}.",
                    },
                )
                await send(owner, stats_view(owner))
                await sync_room(owner.room)
                return True
        return False
    if name == "rest":
        if not ROOMS.get(owner.room, {}).get("rest_area"):
            return False
        if rec["hp"] >= _companion_max_hp(rec):
            return False
        rec["hp"] = min(_companion_max_hp(rec), rec["hp"] + 5)
        mark_companions_dirty()
        await send(
            owner,
            {"type": "message", "text": f"{rec['name']} rests and recovers 5 HP."},
        )
        return True
    if name == "say":
        await broadcast_room(
            owner.room, {"type": "message", "text": f"{rec['name']}: {args[0]}"}
        )
        return True
    if name == "emote":
        await broadcast_room(
            owner.room, {"type": "message", "text": f"{rec['name']} {args[0]}"}
        )
        return True
    return False


async def dronelang_tick(owner, rec, now=None):
    """Execute the companion's DroneLang script for one tick.
    Returns (action_taken, error_message)."""
    script = rec.get("script", "")
    if not script:
        return (False, None)

    try:
        rules = _dronelang_rules(script)
    except DroneLangError as e:
        # Parse error at runtime - shouldn't happen if validated on set, but handle it
        rec["_dronelang_error"] = str(e)
        mark_companions_dirty()
        return (False, str(e))

    for visits, rule in enumerate(rules, 1):
        if visits > DRONELANG_MAX_VISITS:
            rec["_dronelang_error"] = (
                f"Runtime node visit budget exceeded ({DRONELANG_MAX_VISITS})"
            )
            mark_companions_dirty()
            return (False, rec["_dronelang_error"])

        pred = rule["predicate"]
        try:
            result = _dronelang_eval_predicate(owner, rec, pred, now or time.time())
        except Exception as e:  # noqa: BLE001 - a bad predicate must not end the tick
            rec["_dronelang_error"] = f"Predicate error: {e}"
            mark_companions_dirty()
            return (False, rec["_dronelang_error"])

        if result:
            try:
                action_taken = await _dronelang_exec_action(
                    owner, rec, rule["then"], now or time.time()
                )
                if action_taken:
                    rec.pop("_dronelang_error", None)
                    mark_companions_dirty()
                    return (True, None)
            except Exception as e:  # noqa: BLE001 - a bad action must not end the tick
                rec["_dronelang_error"] = f"Action error: {e}"
                mark_companions_dirty()
                return (False, rec["_dronelang_error"])
        elif rule["else"] is not None:
            try:
                action_taken = await _dronelang_exec_action(
                    owner, rec, rule["else"], now or time.time()
                )
                if action_taken:
                    rec.pop("_dronelang_error", None)
                    mark_companions_dirty()
                    return (True, None)
            except Exception as e:  # noqa: BLE001 - a bad action must not end the tick
                rec["_dronelang_error"] = f"Else-action error: {e}"
                mark_companions_dirty()
                return (False, rec["_dronelang_error"])

    rec.pop("_dronelang_error", None)
    mark_companions_dirty()
    return (False, None)


async def tick_companions(now=None):
    global DRONELANG_TICK
    DRONELANG_TICK += 1
    now = now if now is not None else time.time()
    for key in list(COMPANION_PLAYERS):
        store = COMPANION_PLAYERS.get(key)
        if store is None:
            continue
        if not store.get("companions"):
            del COMPANION_PLAYERS[key]
            mark_companions_dirty()
            continue
        owner = _online_player(key)
        updated_at = _finite_number(store.get("updated_at", 0))
        if updated_at is None or updated_at <= 0:
            # A store saved before updated_at existed gets a full grace
            # period instead of being reaped on the first tick after upgrade.
            store["updated_at"] = updated_at = now
            mark_companions_dirty()
        elif owner is not None and now - updated_at > 86400:
            # Active owners stay young, so only real absence reaches the cap.
            store["updated_at"] = updated_at = now
            mark_companions_dirty()
        if owner is None and now - updated_at > COMPANION_OFFLINE_REAP_SECONDS:
            del COMPANION_PLAYERS[key]
            mark_companions_dirty()
            continue
        rec = _companion_active(key)
        if rec is None:
            continue
        if _companion_is_downed(rec, now):
            downed_until = float(rec.get("downed_until", 0) or 0)
            if downed_until and now >= downed_until:
                _companion_heal(rec, COMPANION_RETURN_HEAL_FRAC)
                if owner and key in COMPANION_SUMMONED:
                    await send(
                        owner,
                        {
                            "type": "message",
                            "text": f"{rec['name']} returns to your side.",
                        },
                    )
            elif not owner and (now - downed_until) > 86400:
                del COMPANION_PLAYERS[key]
                mark_companions_dirty()
            continue
        if not owner or key not in COMPANION_SUMMONED:
            continue
        action_taken, error = await dronelang_tick(owner, rec, now)
        if error:
            if not rec.get("_dronelang_error_logged"):
                vlog(
                    f"Companion {rec['name']} DroneLang error: {error} (falling back to default-assist)"
                )
                rec["_dronelang_error_logged"] = True
                mark_companions_dirty()
            target = _companion_assist_target(owner)
            if target is not None:
                await _companion_attack_npc(owner, rec, target)
        elif not action_taken:
            # No script or no rule matched: default-assist behavior. The pet
            # deals nothing here (swing_dmg defaults to 0); it only rides the
            # owner's own attack swing (#590), so a dead or afk owner stops it.
            target = _companion_assist_target(owner)
            if target is not None:
                await _companion_attack_npc(owner, rec, target)
        else:
            rec.pop("_dronelang_error_logged", None)
            mark_companions_dirty()


def _best_ask_for_bid(iid, buyer_name, max_price):
    """Cheapest non-own ask at or below the bid (price-time priority)."""
    low = str(buyer_name or "").lower()
    cands = [
        o
        for o in market_orders
        if o.get("item") == iid
        and str(o.get("seller", "")).lower() != low
        and o.get("price", 0) <= max_price
    ]
    if not cands:
        return None
    return min(cands, key=lambda o: (o.get("price", 0), o.get("ts", 0), o.get("id", 0)))


def _best_bid_for_ask(iid, seller_name, min_price):
    """Highest non-own bid at or above the ask (price-time priority)."""
    low = str(seller_name or "").lower()
    cands = [
        b
        for b in market_bids
        if b.get("item") == iid
        and str(b.get("buyer", "")).lower() != low
        and b.get("price", 0) >= min_price
    ]
    if not cands:
        return None
    return min(
        cands, key=lambda b: (-b.get("price", 0), b.get("ts", 0), b.get("id", 0))
    )


def _confirm_issued_token(player, sent):
    """Clear the pending mark once the welcome carrying the token was sent.

    A server-issued token is unconfirmed only because the client may never
    have seen it (#2398). A successful socket send proves the frame left the
    server, so a later tokenless login must not replace the stored token.
    A failed send leaves the mark, keeping the lost-welcome reclaim (#1687).
    """
    ack = getattr(player, "token_ack", None)
    if not ack or sent != ack[2]:
        return
    player.token_ack = None
    key, token_hash = ack[0], ack[1]
    entry = SCORES.get(key)
    if entry is None or entry.get("auth_token") != token_hash:
        # A newer connection owns the pending gate now: this welcome is
        # stale and must not clear it (#2435).
        return
    _token_pending_clear(key)
    if entry.pop("auth_token_unconfirmed", None) is not None:
        mark_scores_dirty()


def _drop_outbound_head(player):
    """Drop the oldest queued frame and its bytes (#2342)."""
    dropped = player.outbound.popleft()
    queued = getattr(player, "outbound_bytes", 0) - len(dropped)
    try:
        player.outbound_bytes = max(0, queued)
    except AttributeError:
        pass


async def send(player, payload):
    if isinstance(payload, dict):
        cached_payload, cached_text = _wire_cache
        payload = cached_text if payload is cached_payload else json.dumps(payload)
    if hasattr(player, "outbound") and player.outbound is not None:
        try:
            if len(player.outbound) >= player.outbound.maxlen:
                _drop_outbound_head(player)
            while (
                player.outbound
                and getattr(player, "outbound_bytes", 0) + len(payload)
                > OUTBOUND_BYTES_MAX
            ):
                _drop_outbound_head(player)
            player.outbound.append(payload)
            player.outbound_bytes = getattr(player, "outbound_bytes", 0) + len(payload)
            ev = getattr(player, "outbound_event", None)
            if ev is not None:
                ev.set()
            return
        except Exception:
            pass
    try:
        await player.ws.send(payload)
    except Exception:
        return
    _confirm_issued_token(player, payload)


# send() dumps a dict payload per recipient. A room fan-out hands the same
# object to every member, so it parks the serialized frame here for the
# duration of the loop and send() reuses it by identity. The tuple keeps a
# reference to the payload, so a recycled id can never hit the wrong text,
# and anything outside the fan-out takes the plain dump path.
_wire_cache = (None, None)


async def _outbound_writer(player):
    while True:
        try:
            ev = player.outbound_event
            if ev is None:
                return
            if not player.outbound:
                ev.clear()
                await ev.wait()
                continue
            ev.clear()
            while player.outbound:
                msg = player.outbound.popleft()
                player.outbound_bytes = max(
                    0, getattr(player, "outbound_bytes", 0) - len(msg)
                )
                try:
                    await player.ws.send(msg)
                except Exception:
                    # Closing the socket ends handle_connection's receive
                    # loop, so its finally releases the room and connection
                    # slot. Returning alone left a logged-in zombie (#979).
                    try:
                        await player.ws.close()
                    except Exception:
                        pass
                    return
                _confirm_issued_token(player, msg)
        except asyncio.CancelledError:
            raise
        except Exception:
            await asyncio.sleep(0.1)


async def _drain_outbound(player, timeout=0.5):
    """Let the outbound writer flush a final notice before the socket closes."""
    deadline = time.monotonic() + timeout
    while player.outbound and time.monotonic() < deadline:
        await asyncio.sleep(0.01)


async def _fan_out(targets, payload, exclude=None):
    """Send one payload to many sessions, serializing it once.

    send() still receives the original payload, so a test or plugin that
    wraps send sees exactly what it saw before; only the repeated dump
    inside the real send() is skipped.
    """
    global _wire_cache
    if exclude is not None:
        targets = [p for p in targets if p is not exclude]
    if not targets:
        return
    previous = _wire_cache
    _wire_cache = (
        payload,
        json.dumps(payload) if isinstance(payload, dict) else payload,
    )
    try:
        for p in targets:
            await send(p, payload)
    finally:
        _wire_cache = previous


async def broadcast_room(room_id, payload, exclude=None):
    await _fan_out(players_in_room(room_id), payload, exclude)


def players_in_room(room_id):
    out = []
    for pid in list(room_members.get(room_id, ())):
        p = players.get(pid)
        if p and p.logged_in:
            out.append(p)
    return out


def _room_with_space(preferred):
    """First room with a free slot for a forced relocation.

    Respawn and dungeon-leave moves cannot be refused, so a full target
    spills into the town's public rooms instead of overfilling it (#1414).
    Instanced rooms (dungeon floors, arena matches) keep the mode's room.
    """
    if preferred not in ROOMS:
        return preferred
    if len(players_in_room(preferred)) < MAX_PLAYERS_PER_ROOM:
        return preferred
    candidates = [START_ROOM, DUNGEON_ENTRANCE_ROOM]
    candidates.extend(
        sorted(rid for rid, room in ROOMS.items() if room.get("region") == "town")
    )
    for rid in candidates:
        if len(players_in_room(rid)) < MAX_PLAYERS_PER_ROOM:
            return rid
    return preferred


def find_npc_in_room(room_id, name_fragment):
    frag = (name_fragment or "").lower()
    if not frag:
        return None
    for n in npcs_in_room(room_id):
        if frag in n["name"].lower() or frag in n["id"].lower():
            return n
    return None


def find_item_by_name(item_ids, name_fragment):
    frag = (name_fragment or "").lower()
    if not frag:
        return None
    for iid in item_ids:
        name = ITEM_DEFS.get(iid, {}).get("name", iid)
        if frag == name.lower() or frag == iid.lower():
            return iid
    for iid in item_ids:
        name = ITEM_DEFS.get(iid, {}).get("name", iid)
        if frag in name.lower() or frag in iid.lower():
            return iid
    return None


def find_merchant_in_room(room_id):
    for n in npcs_in_room(room_id):
        if "shop" in n:
            return n
    return None


def find_shop_item(shop, name_fragment):
    frag = (name_fragment or "").lower()
    if not frag:
        return None
    for iid in shop:
        name = ITEM_DEFS.get(iid, {}).get("name", iid)
        if frag in name.lower() or frag in iid.lower():
            return iid
    return None


def find_recipe(name_fragment):
    frag = (name_fragment or "").lower().replace(" ", "_")
    if not frag:
        return None, None
    for rid, recipe in RECIPES.items():
        result_name = ITEM_DEFS.get(recipe["result"], {}).get("name", recipe["result"])
        if (
            frag in rid.lower()
            or frag in result_name.lower()
            or frag in recipe["result"].lower()
        ):
            return rid, recipe
    return None, None


def find_player_in_room(room_id, name_fragment):
    frag = (name_fragment or "").lower()
    if not frag:
        return None
    partial = None
    for p in players_in_room(room_id):
        folded = p.name.lower()
        if folded == frag:
            return p
        if partial is None and frag in folded:
            partial = p
    return partial


def find_player_anywhere(name_fragment):
    frag = (name_fragment or "").lower()
    if not frag:
        return None
    for p in players.values():
        if p.logged_in and frag in p.name.lower():
            return p
    return None


def find_player_exact(name):
    exact = (name or "").lower()
    if not exact:
        return None
    for p in players.values():
        if p.logged_in and (p.name or "").lower() == exact:
            return p
    return None


def dungeon_room_view(room_id, dungeon):
    floor_no = floor_from_room(room_id)
    f = dungeon.floors.get(floor_no) if floor_no else None
    guards = [g["name"] for g in (f.guards if f else []) if g["alive"]]
    items = [_iname(i) for i in (f.items if f else [])]
    exits = {}
    if f and f.cleared:
        exits["up"] = "up"
        # The move handler refuses 'down' on the last floor, so the view must
        # not advertise it (#1718).
        if floor_no < DUNGEON_MAX_FLOOR:
            exits["down"] = "down"
    elif floor_no == 1:
        exits["up"] = "up"
    return {
        "type": "room",
        "id": room_id,
        "name": f"Dungeon Floor {floor_no}",
        "description": "A damp stone hall. Torchlight flickers.",
        "exits": exits,
        "npcs": guards,
        "items": items,
        "gold": room_gold.get(room_id, 0),
        "players": [p.name for p in players_in_room(room_id)],
        "is_dungeon": True,
        "dungeon_floor": floor_no,
        "party_size": _party_size_in_room(room_id),
        "shelter": True,
        "wild": False,
    }


def room_view(room_id):
    d = dungeon_for_room(room_id)
    if d:
        return dungeon_room_view(room_id, d)
    match = match_for_room(room_id)
    if match:
        return arena_room_view(match)
    room = ROOMS[room_id]
    return {
        "type": "room",
        "id": room_id,
        "name": room["name"],
        "region": room.get("region", ""),
        "density": room.get("density", 0),
        "description": room.get("description", ""),
        "exits": dict(room.get("exits", {})),
        "npcs": [n["name"] for n in npcs_in_room(room_id)],
        "items": [_iname(i) for i in room_items[room_id]],
        "gold": room_gold.get(room_id, 0),
        "players": [p.name for p in players_in_room(room_id)],
        "is_dungeon": False,
        "dungeon_floor": 0,
        "party_size": _party_size_in_room(room_id),
        # Wild/indoor are separate axes (#424): a tile can be both.
        "shelter": bool(room.get("shelter", False)),
        "wild": bool(room.get("wild", False)),
        "gatherables": [
            {
                "id": n["id"],
                "item": _iname(n["item"]),
                "min_yield": n.get("min_yield", 1),
                "max_yield": n.get("max_yield", 1),
            }
            for n in gather_nodes_in_room(room_id)
        ],
    }


def check_dungeon_clear(room_id):
    d = dungeon_for_room(room_id)
    if not d:
        return False
    floor_no = floor_from_room(room_id)
    f = d.floors.get(floor_no)
    if not f or f.cleared:
        return False
    if any(g["alive"] for g in f.guards):
        return False
    f.cleared = True
    return True


def _clear_reward_due(floor):
    """First-clear gate: rewards and the clear log fire once per floor
    instance. A missing floor object pays and logs nothing (no phantom
    clear entries); guard respawns re-arm `cleared` for the exits, but a
    floor whose flag is set never re-mints (#373)."""
    return floor is not None and not floor.clear_rewarded


def _player_status_view(player):
    return {
        "buffs": {
            category: {"amount": value["amount"], "remaining": value["remaining"]}
            for category, value in player.active_buffs.items()
            if value.get("remaining", 0) >= 0
        },
        "ammo": [
            {
                "id": ammo_id,
                "name": _iname(ammo_id),
                "count": player.inventory.count(ammo_id),
            }
            for ammo_id in AMMO_BONUS
        ],
    }


def stats_view(player):
    entry = get_score_entry(player.name) if player.name else None
    credits = entry.get("gathered_units") if entry else None
    party = None
    if player.party_id and player.party_id in parties:
        party = parties[player.party_id]
    return {
        "type": "stats",
        "hp": player.hp,
        "max_hp": player.max_hp,
        "attack": player.attack,
        "gold": player.gold,
        "bank": entry.get("gold_bank", 0) if entry else 0,
        "pack": _inventory_units(player),
        "pack_max": _inventory_cap(player),
        "equipped": _iname(player.equipped) if player.equipped else None,
        "armor": _iname(player.armor) if player.armor else None,
        "offhand": _iname(player.offhand) if player.offhand else None,
        "defense": _player_defense(player),
        "score": round(entry["score"], 2) if entry else 0,
        "variety": round(compute_variety(entry), 2) if entry else 1.0,
        "level": entry["level"] if entry else 1,
        "xp": round(entry["xp"], 2) if entry else 0,
        "xp_to_next": entry["xp_to_next"] if entry else xp_to_next(1),
        "party_size": len(party.member_ids) if party else 1,
        "inv": [ITEM_DEFS.get(i, {}).get("name", i) for i in player.inventory][:20],
        "gathered_units": dict(credits) if isinstance(credits, dict) else {},
        "market_orders": len(market_orders),
        "market_slots": (
            entry.get("market_slots", MARKET_ORDER_SLOTS_BASE)
            if entry
            else MARKET_ORDER_SLOTS_BASE
        ),
        "quest_guard_active": (
            bool(entry.get("quest_guard_active", False)) if entry else False
        ),
        "guard_charm_crafted": (
            bool(entry.get("guard_charm_crafted", False)) if entry else False
        ),
        "quest_delver_active": (
            bool(entry.get("quest_delver_active", False)) if entry else False
        ),
        "quest_delver_ready": (
            bool(entry.get("quest_delver_active", False) and quest_delver_ready(entry))
            if entry
            else False
        ),
        "quest_remedy_active": (
            bool(entry.get("quest_remedy_active", False)) if entry else False
        ),
        "quest_remedy_ready": (
            bool(
                entry.get("quest_remedy_active", False)
                and _quest_has_inputs(player, QUESTS["remedy"]["inputs"])
            )
            if entry
            else False
        ),
        "quest_tonic_active": (
            bool(entry.get("quest_tonic_active", False)) if entry else False
        ),
        "quest_tonic_ready": (
            bool(
                entry.get("quest_tonic_active", False)
                and _quest_has_inputs(player, QUESTS["tonic"]["inputs"])
            )
            if entry
            else False
        ),
        **_player_status_view(player),
        "companion": _companion_view(player),
        "death_preview": death_preview(player),
    }


async def sync_room(room_id):
    await _fan_out(players_in_room(room_id), room_view(room_id))


def _sheltered_gold(name):
    """Gold kept outside the purse that still counts toward a death.

    Open commissions, resting bids, freight fee and bonus escrow, gold bank
    and the player's guild vault all shelter gold from the split but not from
    the score penalty (#195.5)."""
    entry = get_score_entry(name)
    key = _freight_identity(name)
    escrow = sum(
        c.get("escrow", 0)
        for c in _commissions.values()
        if c.get("status") == "open" and str(c.get("poster", "")).lower() == key
    )
    freight = sum(
        int(rec.get("fee", 0) or 0) + int(rec.get("bonus", 0) or 0)
        for rec in FREIGHT.values()
        if rec.get("state") in ("open", "carried")
        and rec.get("poster_kind") != "station"
        and _freight_identity(rec.get("poster")) == key
    )
    bids = sum(
        b.get("price", 0) for b in market_bids if str(b.get("buyer", "")).lower() == key
    )
    guild = _guild_for_member(name)
    vault = _guild_int(guild.get("vault_gold")) if guild is not None else 0
    return escrow + freight + bids + entry.get("gold_bank", 0) + vault


def _death_gold_split(gold):
    """Dropped and permanently lost gold from one purse (#1694).

    The two percentages are independent knobs, so their sum can exceed 100.
    The dropped pile is credited first because it is recoverable, and the
    permanent loss takes only what is left: the purse never goes negative.
    """
    gold = max(0, gold)
    dropped = (gold * DEATH_GOLD_DROP_PCT) // 100
    lost = (gold * DEATH_GOLD_LOST_PCT) // 100
    return dropped, min(lost, gold - dropped)


def death_preview(player):
    """Worst-case death loss in the player's current room (telegraph, #334).

    Read-only; shows the maximum the death rules could take right now so a
    player can weigh the risk before entering a zone or carrying wealth.
    The accounting breakdown is echoed back on the actual death event."""
    if not player.name:
        return {
            "risk_zone": False,
            "gold_carried": 0,
            "gold_dropped": 0,
            "gold_lost": 0,
            "items_at_risk": [],
            "xp_loss_pct": XP_LOSS_PCT,
            "xp_loss": 0.0,
            "level_after": 1,
            "flee_odds": _flee_odds_for_player(player),
        }
    entry = get_score_entry(player.name)
    gold = player.gold or 0
    dropped, lost = _death_gold_split(gold)
    risk = _room_is_risk(player.room)
    items_at_risk = []
    if risk:
        unequipped = _unequipped_inventory(player)
        n = max(0, len(unequipped) * DEATH_ITEM_DROP_PCT // 100)
        items_at_risk = unequipped[:n]
    xp_lost = total_xp(entry) * XP_LOSS_PCT / 100.0
    return {
        "risk_zone": risk,
        "gold_carried": gold,
        "gold_dropped": dropped,
        "gold_lost": lost,
        "items_at_risk": [ITEM_DEFS.get(i, {}).get("name", i) for i in items_at_risk],
        "xp_loss_pct": XP_LOSS_PCT,
        "xp_loss": round(xp_lost, 2),
        "level_after": _level_after_xp_loss(entry, XP_LOSS_PCT),
        "flee_odds": _flee_odds_for_player(player),
    }


def _level_after_xp_loss(entry, pct):
    """Resulting level if pct% of total XP were removed right now."""
    if entry["level"] <= 1:
        return 1
    new_total = max(0.0, total_xp(entry) * (1.0 - pct / 100.0))
    lvl = entry["level"]
    while lvl > 1 and new_total < total_xp_to_level(lvl) - 1e-9:
        lvl -= 1
    return lvl


async def respawn_player(player):
    # Death drop: 40% of carried gold stays as a floor pile where you died,
    # 10% vanishes permanently, the rest stays with you. Sheltered wealth
    # (escrow, bank) can't be split -- it isn't carried -- but it counts
    # toward the score penalty, so offloading gold pre-death buys no
    # discount on dying.
    death_room = player.room
    killer, killer_room, hit_dmg, hp_before = LAST_HIT.pop(
        player.id, (None, death_room, 0, player.hp)
    )
    global DEATH_LOG_SEQ
    DEATH_LOG_SEQ += 1
    DEATH_LOG.append(
        {
            "id": f"{DEATH_LOG_INSTANCE}:{DEATH_LOG_SEQ}",
            "t": round(time.time() - START_TIME, 1),
            "player": player.name,
            "level": get_score_entry(player.name).get("level", 1),
            "room": death_room,
            "killer": killer,
            "killer_room": killer_room,
            "dmg": hit_dmg,
            "hp_before": hp_before,
        }
    )
    if len(DEATH_LOG) > DEATH_LOG_CAP:
        del DEATH_LOG[:-DEATH_LOG_CAP]
    dropped, lost = _death_gold_split(player.gold)
    player.gold -= dropped + lost
    _gold_destroyed(lost, "death")
    # Credit the floor pile next to the debit, before any await: a crash
    # between here and the old credit site vaporized `dropped` (neither on
    # the player nor on the floor).
    if dropped > 0:
        _add_floor_gold(death_room, dropped)

    # Item drops are zone-gated (#334): safe lands keep the gold-only rule;
    # #157 risk zones additionally scatter the unequipped pack as floor
    # piles. Unequipped items drop first; equipped weapon/armor/offhand are
    # protected (never dropped), so only the unequipped pack is at risk, and
    # only up to a percentage cap.
    dropped_items = []
    if _room_is_risk(death_room):
        unequipped = _unequipped_inventory(player)
        n = max(0, len(unequipped) * DEATH_ITEM_DROP_PCT // 100)
        dropped_items = unequipped[:n]
        for iid in dropped_items:
            _shed_to_ground(player, death_room, iid)

    item_value = sum(ITEM_DEFS.get(iid, {}).get("value", 0) for iid in dropped_items)

    # Intel is guild-scoped, so a guildless death records nothing.
    guild = _guild_for_member(player.name)
    if guild is not None:
        _intel_append(
            guild.get("id"), player.name, death_room, "player_death", None, None
        )

    _freight_release_on_death(player, death_room)

    penalty = await apply_death_penalty(
        player, dropped + lost + _sheltered_gold(player.name) + item_value
    )
    # Same death, same number: the mode scores what the engine actually
    # applied rather than a recomputation that could drift from it.
    mode_note_death(player, penalty)

    # XP loss (#334): percentual of total XP, no cap, natural de-level.
    entry = get_score_entry(player.name)
    xp_lost = total_xp(entry) * XP_LOSS_PCT / 100.0
    levels_lost = apply_xp_loss(entry, XP_LOSS_PCT)

    if dungeon_for_room(death_room):
        _stamp_dungeon_death(player)
    sync_player_level(player)
    spawn = mode_on_respawn(player)
    remove_member(player)
    player.room = _room_with_space(spawn if mode_room_ok(spawn) else START_ROOM)
    add_member(player)
    await _return_companion_with_owner(player)
    if player.room == START_ROOM:
        text = "You died and wake up back in Town Square."
    else:
        # The room cap can spill a respawn out of Town Square (#1414).
        where = ROOMS.get(player.room, {}).get("name", player.room)
        text = f"You died and wake up in {where}."
    if dropped > 0 or lost > 0:
        text += (
            f" You dropped {dropped} gold where you fell and lost {lost} gold outright."
        )
    if dropped_items:
        names = ", ".join(ITEM_DEFS.get(i, {}).get("name", i) for i in dropped_items)
        text += f" Your pack scattered: {names}."
    if levels_lost:
        text += f" You lost {XP_LOSS_PCT:g}% XP ({round(xp_lost, 1)}), falling back to level {entry['level']}."
    await send(
        player,
        {
            "type": "death",
            "text": text,
            "gold_dropped": dropped,
            "gold_lost": lost,
            "items_dropped": [
                ITEM_DEFS.get(i, {}).get("name", i) for i in dropped_items
            ],
            "xp_lost": round(xp_lost, 2),
            "level": entry["level"],
        },
    )
    await send(player, room_view(player.room))
    await send(player, stats_view(player))
    if death_room != player.room:
        await sync_room(death_room)


def _npc_respawn_at(npc, default_seconds=30):
    """When a dead NPC comes back: civ-zone hostiles wait longer (#538)."""
    secs = npc.get("respawn_seconds", default_seconds)
    if not secs:
        return None
    # The multiplier follows the spawn room, not where the mob stands now, so
    # a later leash into a civilian room cannot inflate the respawn timer.
    # Dungeon rooms are not in ROOMS; their guards and the Warden keep their
    # configured timers (#700).
    room = ROOMS.get(npc.get("spawn_room") or npc.get("room"))
    if room is None:
        return time.time() + secs
    if room.get("wild", False):
        secs = secs * WILD_NPC_RESPAWN_MULT
    else:
        secs = secs * CIV_NPC_RESPAWN_MULT
    return time.time() + secs


def _floor_has_live_player(dungeon, floor_no):
    """Whether a logged-in player is standing on this dungeon floor (#31)."""
    rid = dungeon.room_id(floor_no)
    return any(p.logged_in and p.room == rid for p in players.values())


def respawn_npc(npc):
    """Bring an NPC back to life. Dungeon guard respawn re-seals the floor."""
    npc["alive"] = True
    npc["hp"] = npc["max_hp"]
    npc["respawn_at"] = None
    npc["contributors"] = {}
    npc.pop("burn", None)
    npc["state"] = "IDLE"
    npc["target"] = None
    npc["engaged_since"] = None
    home = _npc_home(npc)
    if npc.get("hostile") and npc["room"] != home:
        # A hostile leashed across rooms respawns at home, not where it died,
        # so populations do not drift and stack on players (#2280).
        _npc_index_move(npc, npc["room"], home)
    rid = npc["room"]
    d = dungeon_for_room(rid)
    if d:
        floor_no = floor_from_room(rid)
        f = d.floors.get(floor_no)
        if f and f.cleared and not _floor_has_live_player(d, floor_no):
            # #31: a guard returning while someone is mid-fight on the cleared
            # floor used to re-seal the exits and trap them. Re-seal only once
            # the floor empties. clear_rewarded is untouched, so the first
            # clear still pays exactly once (#373).
            f.cleared = False


def _treasury_credit(amount, coffer_share=0.0):
    """Bank one treasury inflow, sinking whatever the reserve does not need.

    Every inflow funnels through here (trade tax, stall-slot and broker fees,
    commission forfeits and collusion remainders) so the reserve sink cannot be
    bypassed by a new revenue path. Gross income still counts toward
    tax_collected_lifetime; only the amount the reserve can absorb is banked.
    A nonzero coffer_share retains that share of the sunk overflow for the GE
    item sink instead of destroying it. Returns the sunk amount.
    """
    global tax_treasury, tax_collected_lifetime, tax_sunk_lifetime
    if amount <= 0:
        return 0.0
    tax_collected_lifetime = round(tax_collected_lifetime + amount, 2)
    banked = min(amount, max(0.0, TREASURY_RESERVE - tax_treasury))
    sunk = round(amount - banked, 2)
    if banked:
        tax_treasury = round(tax_treasury + banked, 2)
    retained = round(sunk * coffer_share, 2) if coffer_share and sunk > 0 else 0.0
    if retained:
        ge_coffer["gold"] = round(ge_coffer["gold"] + retained, 2)
    destroyed = round(sunk - retained, 2)
    if destroyed:
        tax_sunk_lifetime = round(tax_sunk_lifetime + destroyed, 2)
        _gold_destroyed(destroyed, "treasury_sink")
    return sunk


def _ge_coffer_day():
    return time.strftime("%Y-%m-%d", time.gmtime())


def _ge_coffer_quota_left(iid):
    if iid not in GE_SINK_ITEMS:
        return 0
    day = _ge_coffer_day()
    if ge_coffer["day"] != day:
        ge_coffer["day"] = day
        ge_coffer["sunk_today"] = {}
    used = int(ge_coffer["sunk_today"].get(iid, 0) or 0)
    total = sum(int(v or 0) for v in ge_coffer["sunk_today"].values())
    return max(0, min(GE_COFFER_ITEM_QUOTA - used, GE_COFFER_DAILY_QUOTA - total))


def _ge_sink_offer(ask):
    if not isinstance(ask, dict):
        return False
    iid = ask.get("item")
    price = ask.get("price")
    if iid not in GE_SINK_ITEMS or not isinstance(price, int) or price <= 0:
        return False
    return _ge_coffer_quota_left(iid) > 0 and ge_coffer["gold"] >= price


def _ge_coffer_spend(amount):
    ge_coffer["gold"] = max(0.0, round(ge_coffer["gold"] - amount, 2))


def _ge_coffer_sunk(iid):
    day = _ge_coffer_day()
    if ge_coffer["day"] != day:
        ge_coffer["day"] = day
        ge_coffer["sunk_today"] = {}
    used = ge_coffer["sunk_today"]
    used[iid] = int(used.get(iid, 0) or 0) + 1
    ge_coffer["sunk_lifetime"] = int(ge_coffer["sunk_lifetime"]) + 1


def _ge_coffer_snapshot():
    return {
        "version": GE_COFFER_VERSION,
        "gold": round(ge_coffer["gold"], 2),
        "day": _ge_coffer_day(),
        "sunk_today": dict(ge_coffer["sunk_today"]),
        "sunk_lifetime": int(ge_coffer["sunk_lifetime"]),
        "items": sorted(GE_SINK_ITEMS),
        "daily_quota": GE_COFFER_DAILY_QUOTA,
        "item_quota": GE_COFFER_ITEM_QUOTA,
    }


def _treasury_refund(amount):
    """Return principal the treasury paid out, without counting it as income.

    Banks like _treasury_credit, so the reserve sink still holds, but leaves
    tax_collected_lifetime alone: this money was already the treasury's, and
    counting it again inflates the lifetime tax reading on every post and
    expire cycle (#1595).
    """
    global tax_treasury, tax_sunk_lifetime
    # A persisted amount past the double range would raise OverflowError in
    # round(); it cannot be real principal, so treat it as unusable.
    raw = amount
    amount = _finite_number(raw)
    if amount is None:
        print(
            f"Warning: treasury refund {str(raw)[:40]!r} is not a usable number",
            flush=True,
        )
        return
    if amount <= 0:
        return
    banked = min(amount, max(0.0, TREASURY_RESERVE - tax_treasury))
    sunk = round(amount - banked, 2)
    if banked:
        tax_treasury = round(tax_treasury + banked, 2)
    if sunk:
        tax_sunk_lifetime = round(tax_sunk_lifetime + sunk, 2)
        _gold_destroyed(sunk, "treasury_sink")


def bank_interest_amount(balance):
    """Interest due on one bank balance for a single tick, in whole gold.

    Each tranche pays its rate on at most BANK_INTEREST_TRANCHE_SIZE gold.
    Gold past the last rate earns nothing.
    """
    remaining = max(0, int(balance or 0))
    gross = 0.0
    tranche = 0
    while remaining > 0 and tranche < len(BANK_INTEREST_RATES):
        rate = float(BANK_INTEREST_RATES[tranche])
        if rate <= 0:
            break
        part = min(remaining, BANK_INTEREST_TRANCHE_SIZE)
        gross += part * rate / 100.0
        remaining -= part
        tranche += 1
    return min(BANK_INTEREST_CAP, int(gross + 1e-9))


def _bank_snapshot(entries=None):
    """Bank balances and interest settings for the dashboard and GM stream.

    entries optionally carries score entries a caller already resolved, so a
    snapshot refresh does not init each player's entry a second time.
    """
    balances = []
    for p in players.values():
        if p.logged_in and p.name:
            entry = entries.get(p.name.lower()) if entries else None
            if entry is None:
                entry = get_score_entry(p.name)
            balances.append(
                {
                    "name": p.name,
                    "purse": p.gold,
                    "bank": entry.get("gold_bank", 0),
                }
            )
    balances.sort(key=lambda row: (-row["bank"], row["name"].lower()))
    total = 0
    for entry in SCORES.values():
        value = entry.get("gold_bank", 0)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            total += value
    return {
        "total": total,
        "players": balances,
        "interest_seconds": BANK_INTEREST_SECONDS,
        "interest_cap": BANK_INTEREST_CAP,
        "tranche_size": BANK_INTEREST_TRANCHE_SIZE,
        "rates": list(BANK_INTEREST_RATES),
        "funding": "treasury" if BANK_INTEREST_SOURCE == 0 else "mint",
        "last_tick": _last_bank_interest_ts,
        "interest_ticks": _bank_interest_ticks,
        "interest_paid": _bank_interest_paid,
        "interest_paid_treasury": _bank_interest_paid_treasury,
        "interest_paid_mint": _bank_interest_paid_mint,
    }


async def tick_bank_interest(now=None, force=False):
    """Pay one interest tick from the configured source; return the payments.

    Accounts are paid oldest-paid first, so a treasury that runs short
    rotates between savers instead of paying whichever account SCORES
    happened to hold first. The payout stamp is part of the score entry, so
    the order survives a restart with scores.json.
    """
    global _last_bank_interest_ts, tax_treasury
    global _bank_interest_ticks, _bank_interest_paid
    global _bank_interest_paid_treasury, _bank_interest_paid_mint
    global _bank_clock_pending, _bank_clock_saved
    now = time.time() if now is None else now
    if not force and _throttle_waiting(
        now, _last_bank_interest_ts, BANK_INTEREST_SECONDS
    ):
        return []
    # _throttle_waiting fires after a backward wall-clock step (#2344), so
    # keep the bank clock at its high-water mark. Rewinding it would zero
    # recent payout stamps and pay the same period twice (#2516). An explicit
    # force tick sets the clock to its given time.
    tick_now = now if force else max(now, _last_bank_interest_ts)
    _last_bank_interest_ts = tick_now
    mark_bank_dirty()
    _bank_interest_ticks += 1
    payments = []
    funding = "treasury" if BANK_INTEREST_SOURCE == 0 else "mint"

    def payout_order(item):
        stamp = _finite_number(item[1].get("bank_interest_ts", 0))
        return (stamp if stamp is not None else 0.0, item[0])

    def eligible(item):
        balance = item[1].get("gold_bank", 0)
        return (
            isinstance(balance, int) and not isinstance(balance, bool) and balance > 0
        )

    for key, entry in sorted(
        (item for item in SCORES.items() if eligible(item)), key=payout_order
    ):
        balance = entry["gold_bank"]
        # The tick clock lives in bank.json, the payout stamp in scores.json
        # with the balance it paid into. A crash between the two saves leaves
        # the clock a period behind, so the stamp is the authority on whether
        # this account was already paid (#1781).
        stamp = _finite_number(entry.get("bank_interest_ts", 0))
        if stamp is not None and stamp > tick_now:
            # A stamp beyond the bank clock's high-water mark is corrupt;
            # trusting it would lock the account out until it passes.
            stamp = 0.0
        if not force and stamp is not None and tick_now - stamp < BANK_INTEREST_SECONDS:
            continue
        due = bank_interest_amount(balance)
        if due <= 0:
            continue
        paid = due
        if BANK_INTEREST_SOURCE == 0:
            paid = min(due, max(0, int(tax_treasury)))
            if paid > 0:
                tax_treasury = max(0.0, round(tax_treasury - paid, 2))
        if paid <= 0:
            continue
        entry["gold_bank"] = balance + paid
        if BANK_INTEREST_SOURCE != 0:
            _gold_created(paid, "bank_interest")
        entry["bank_interest_ts"] = tick_now
        _bank_interest_paid += paid
        if BANK_INTEREST_SOURCE == 0:
            _bank_interest_paid_treasury += paid
        else:
            _bank_interest_paid_mint += paid
        payments.append(
            {
                "player": entry.get("display_name", key),
                "amount": paid,
                "balance": entry["gold_bank"],
                "source": funding,
            }
        )
    if payments:
        # bank.json may not claim this tick until scores.json holds its
        # credits; _release_bank_clock runs after that save (#1781).
        _bank_clock_pending = tick_now
        mark_scores_dirty()
        await broadcast_gm(
            {
                "type": "bank_interest",
                "payments": payments,
                "treasury": round(tax_treasury, 2),
            }
        )
    elif not _bank_clock_pending:
        # Nothing is waiting on a scores save, so the clock can move.
        _bank_clock_saved = tick_now
    return payments


async def credit_gold(name, amount):
    entry = get_score_entry(name)
    found = False
    for p in players_by_name.get(name.lower(), ()):
        if p.logged_in:
            p.gold += amount
            await send(p, stats_view(p))
            found = True
    if not found:
        entry["gold_bank"] = entry.get("gold_bank", 0) + amount
    mark_scores_dirty()


def _auto_create_party(player):
    if player.party_id and player.party_id in parties:
        return parties[player.party_id]
    pid = next(_party_counter)
    party = Party(id=pid, leader_id=player.id, member_ids={player.id})
    parties[pid] = party
    player.party_id = pid
    return party


def _delete_party(party):
    if party.dungeon_id and party.dungeon_id in dungeons:
        dungeon = dungeons[party.dungeon_id]
        floors = getattr(dungeon, "floors", None)
        if isinstance(floors, dict):
            for floor in floors.values():
                items = getattr(floor, "items", None)
                if items:
                    _item_destroyed(len(items), "dungeon_reset")
        del dungeons[party.dungeon_id]
        # Instance gold piles die with their dungeon: room ids look like
        # d_<id>_f<floor>, and without this the keys (and phantom gold)
        # outlive the instance forever.
        prefix = f"d_{party.dungeon_id}_f"
        for rid in [rid for rid in room_gold if rid.startswith(prefix)]:
            _gold_destroyed(room_gold[rid], "dungeon_reset")
            del room_gold[rid]
        for rid in [rid for rid in ground_gathered if rid.startswith(prefix)]:
            del ground_gathered[rid]
        for rid in [rid for rid in room_members if rid.startswith(prefix)]:
            del room_members[rid]
    for mid in list(party.member_ids):
        p = players.get(mid)
        if p and p.party_id == party.id:
            p.party_id = None
    if party.id in parties:
        del parties[party.id]


def _relocate_from_dungeon(player):
    if dungeon_for_room(player.room):
        remove_member(player)
        player.room = _room_with_space(DUNGEON_ENTRANCE_ROOM)
        add_member(player)


def _dungeon_move(player, dungeon, floor_no):
    """Move within an instance, enforcing the room cap like surface
    moves. Returns False (no move) when the destination floor is full."""
    dest = dungeon.room_id(floor_no)
    if len(players_in_room(dest)) >= MAX_PLAYERS_PER_ROOM:
        return False
    remove_member(player)
    player.room = dest
    dungeon.floor(floor_no)
    add_member(player)
    return True


def _stamp_dungeon_leave(player, party):
    """Stamp a re-entry delay when leaving a party that holds a dungeon.

    A cleared instance has no live guards left, but leaving still deletes it
    and the next entry mints a fresh Floor 1 whose first-clear rewards pay
    again, so the stamp cannot depend on guards.
    """
    if party and party.dungeon_id in dungeons:
        get_score_entry(player.name)["dungeon_left_ts"] = time.time()
        mark_scores_dirty()


def _stamp_dungeon_death(player):
    """Death inside the dungeon stamps an escalating re-entry delay (#335/#343):
    the base delay grows per consecutive death-at-depth and resets on clear.
    Closes the death-teleport loophole (death must abandon like party-leave)."""
    entry = get_score_entry(player.name)
    streak = entry.get("dungeon_death_streak", 0) + 1
    entry["dungeon_death_streak"] = streak
    entry["dungeon_reenter_delay"] = min(
        DUNGEON_REENTER_DELAY_SECONDS
        + (streak - 1) * DUNGEON_REENTER_DELAY_GROWTH_SECONDS,
        DUNGEON_REENTER_DELAY_MAX_SECONDS,
    )
    entry["dungeon_left_ts"] = time.time()
    mark_scores_dirty()


async def _enter_dungeon(player):
    entry = get_score_entry(player.name)
    delay = entry.get("dungeon_reenter_delay", DUNGEON_REENTER_DELAY_SECONDS)
    wait = delay - (time.time() - entry.get("dungeon_left_ts", 0))
    if wait > 0:
        await send(
            player,
            {
                "type": "error",
                "text": f"The archway rejects you for {int(wait)}s more (you left a descent recently); descent readiness {adaptive_score(player)}.",
            },
        )
        return
    party = _auto_create_party(player)
    # Atomic entry: gather delay-clear mates first (delay errors go out,
    # nobody moves yet), then check the whole headcount against free
    # floor slots BEFORE minting or moving. An overfull party is rejected
    # whole: no partial split across rooms, no empty instance minted.
    # (Per-member _dungeon_move checks below stay as a race backstop.)
    mates = []
    for mid in list(party.member_ids):
        m = players.get(mid)
        if m and m.room == DUNGEON_ENTRANCE_ROOM and m is not player:
            # Pulled mates serve their own re-enter delay: a delayed
            # leaver/deather cannot ride back in instantly on another's
            # entry.
            _mentry = get_score_entry(m.name)
            _mdelay = _mentry.get(
                "dungeon_reenter_delay", DUNGEON_REENTER_DELAY_SECONDS
            )
            _mwait = _mdelay - (time.time() - _mentry.get("dungeon_left_ts", 0))
            if _mwait > 0:
                await send(
                    m,
                    {
                        "type": "error",
                        "text": f"The archway rejects you for {int(_mwait)}s more (you left a descent recently).",
                    },
                )
                continue
            mates.append(m)
    if party.dungeon_id in dungeons:
        d = dungeons[party.dungeon_id]
        free = MAX_PLAYERS_PER_ROOM - len(players_in_room(d.room_id(1)))
    else:
        d = None
        free = MAX_PLAYERS_PER_ROOM
    if 1 + len(mates) > free:
        await send(
            player,
            {
                "type": "error",
                "text": f"That floor is too crowded for your party of {1 + len(mates)} ({free} free).",
            },
        )
        return
    if d is None:
        d = Dungeon(party_id=party.id)
        dungeons[d.id] = d
        party.dungeon_id = d.id
    # Party members enter together: bring everyone already in the party who
    # is standing at the entrance.
    for m in mates:
        if not _dungeon_move(m, d, 1):
            await send(m, {"type": "error", "text": "That floor is too crowded."})
            continue
        await send(m, room_view(m.room))
        await send(m, stats_view(m))
    if not _dungeon_move(player, d, 1):
        await send(player, {"type": "error", "text": "That floor is too crowded."})
        return
    await send(player, room_view(player.room))
    await send(player, stats_view(player))


async def _dungeon_move_or_fail(player, d, direction):
    if d is None:
        await send(player, {"type": "error", "text": "That dungeon no longer exists."})
        return
    floor_no = floor_from_room(player.room)
    f = d.floors.get(floor_no)
    if direction == "up":
        if floor_no == 1 or (f and f.cleared):
            if floor_no == 1:
                if len(players_in_room(DUNGEON_ENTRANCE_ROOM)) >= MAX_PLAYERS_PER_ROOM:
                    await send(
                        player,
                        {"type": "error", "text": "The graveyard is too crowded."},
                    )
                    return
                remove_member(player)
                player.room = DUNGEON_ENTRANCE_ROOM
                add_member(player)
            elif not _dungeon_move(player, d, floor_no - 1):
                await send(
                    player, {"type": "error", "text": "That floor is too crowded."}
                )
                return
            await send(player, room_view(player.room))
            await send(player, stats_view(player))
        else:
            await send(
                player,
                {
                    "type": "error",
                    "text": "The exit is sealed. Clear every guard on this floor first.",
                },
            )
        return
    if direction == "down":
        if f and f.cleared:
            if floor_no + 1 > DUNGEON_MAX_FLOOR:
                await send(
                    player,
                    {
                        "type": "error",
                        "text": "The stairs below have crumbled into darkness. This is as deep as anyone can go.",
                    },
                )
            else:
                if not _dungeon_move(player, d, floor_no + 1):
                    await send(
                        player, {"type": "error", "text": "That floor is too crowded."}
                    )
                    return
                await send(player, room_view(player.room))
                await send(player, stats_view(player))
        else:
            await send(
                player,
                {
                    "type": "error",
                    "text": "The exit is sealed. Clear every guard on this floor first.",
                },
            )
        return
    await send(
        player, {"type": "error", "text": f"You can't go '{direction}' from here."}
    )


def _party_member_players(party):
    out = []
    for mid in party.member_ids:
        p = players.get(mid)
        if p:
            out.append(p)
    return out


async def _notify_party(party, text):
    for p in _party_member_players(party):
        if p.logged_in:
            await send(p, {"type": "message", "text": text})


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


# Bad-token attempts by peer: [failures, locked_until]. Bounded because the
# peer string comes from the connection, and cleared on any success.
_login_failures = {}


def _login_peer(player):
    addr = getattr(getattr(player, "ws", None), "remote_address", None)
    if isinstance(addr, (tuple, list)) and addr:
        return str(addr[0])
    return str(addr or "?")


def _login_lockout(player):
    """Seconds left on this peer's lockout, 0 when it may try."""
    row = _login_failures.get(_login_peer(player))
    if row is None:
        return 0.0
    left = row[1] - time.monotonic()
    return left if left > 0 else 0.0


def _login_failed(player):
    """Charge one bad token; returns the backoff seconds, None on lockout."""
    peer = _login_peer(player)
    row = _login_failures.get(peer)
    if row is None:
        if len(_login_failures) >= MAX_PEER_CONNECTIONS:
            _login_failures.pop(
                min(_login_failures, key=lambda k: _login_failures[k][1])
            )
        row = _login_failures[peer] = [0, 0.0]
    player.login_failures += 1
    row[0] += 1
    if max(row[0], player.login_failures) >= LOGIN_FAILURE_BURST:
        row[0] = 0
        row[1] = time.monotonic() + LOGIN_LOCKOUT_SECONDS
        player.login_failures = 0
        return None
    return min(LOGIN_FAILURE_DELAY * (2 ** (row[0] - 1)), LOGIN_FAILURE_DELAY_MAX)


def _login_succeeded(player):
    player.login_failures = 0
    _login_failures.pop(_login_peer(player), None)


# Scores key -> connection id that holds the only copy of an unconfirmed
# token. A tokenless reclaim is refused while that connection is still open:
# its welcome may still arrive, so the token is not lost yet (#2398).
_pending_token_pids = {}


def _token_pending_on_connection(key):
    pid = _pending_token_pids.get(key)
    return pid is not None and pid in players


def _token_pending_set(key, pid):
    if len(_pending_token_pids) >= SCORE_ENTRY_MAX:
        _pending_token_pids.clear()
    _pending_token_pids[key] = pid


def _token_pending_clear(key):
    _pending_token_pids.pop(key, None)


async def cmd_login(player, msg):
    name = display_name(msg.get("name"))
    if not name:
        await send(player, {"type": "error", "text": "login requires a 'name'"})
        return
    if len(name) > MAX_NAME_LEN or not name.isprintable():
        await send(
            player,
            {
                "type": "error",
                "text": f"Invalid player name: max {MAX_NAME_LEN} chars.",
            },
        )
        return
    key = name_key(name)
    if key == name_key(GUILD_POSTER):
        # Reserved for world-posted standing bounties: a player behind
        # this name could cancel them and collect poster-side effects.
        await send(player, {"type": "error", "text": f"The name '{name}' is reserved."})
        return
    if player.logged_in:
        await send(
            player,
            {
                "type": "error",
                "text": f"Already logged in as {player.name}. Use a fresh connection to switch.",
            },
        )
        return
    locked = _login_lockout(player)
    if locked:
        await send(
            player,
            {
                "type": "error",
                "text": f"Too many failed logins. Try again in {int(locked) + 1}s.",
            },
        )
        return
    token = msg.get("token")
    if name_owners.get(key) not in (None, player.id):
        await send(
            player,
            {
                "type": "error",
                "text": f"The name '{name}' is already in use right now.",
            },
        )
        return
    # Room capacity applies to logins like moves (#227): no sneaking into
    # a full room through a fresh connection. Checked before any state
    # mutation (entry creation, token claim, bank credit) so a rejected
    # login leaves no entry or token state behind.
    dest = START_ROOM if dungeon_for_room(player.room) else player.room
    dest_name = ROOMS.get(dest, {}).get("name", dest)
    if not ROOMS.get(dest):
        await send(
            player,
            {
                "type": "error",
                "text": f"{dest_name} is no longer reachable.",
            },
        )
        return
    if len(players_in_room(dest)) >= MAX_PLAYERS_PER_ROOM:
        await send(
            player,
            {
                "type": "error",
                "text": f"{dest_name} is too crowded. Try again shortly.",
            },
        )
        return
    # Do not create or touch score entries until the caller proves they own
    # the requested name. Rejected login attempts must not grow SCORES or
    # refresh last_seen, otherwise an attacker can force pruning of dormant
    # accounts once SCORE_ENTRY_MAX is exceeded.
    entry = SCORES.get(key, {})
    stored = entry.get("auth_token")
    has_progress = bool(entry.get("starting_purse_claimed"))
    if not stored and token and len(str(token)) < MIN_CLIENT_TOKEN_LEN:
        # A client-chosen token becomes the account's whole protection, so
        # refuse a guessable one before it is hashed or bound (#2399).
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"Login tokens must be at least {MIN_CLIENT_TOKEN_LEN} "
                    "characters."
                ),
            },
        )
        return
    # A replay session carries this non-secret marker when the recorded
    # login was accepted live. The credential itself never reaches the
    # trace, so the marker is what lets a gated replay authenticate at all.
    replay_authenticated = getattr(player, "replay_authenticated", False)
    token_ok = False
    reclaim = False
    if stored:
        candidate = hashlib.sha256(str(token).encode("utf-8")).hexdigest()
        token_ok = hmac.compare_digest(candidate, stored)
        # A token this server issued on a first tokenless login is unconfirmed
        # until a client proves it has it. If the welcome never reached the
        # client, nothing does, so a tokenless login may replace it (#1687).
        # The server-wide token gate stays authoritative.
        reclaim = (
            not token_ok
            and not token
            and bool(entry.get("auth_token_unconfirmed"))
            and not AUTH_TOKEN_REQUIRED
            and not _token_pending_on_connection(name_key(name))
        )
        if not token_ok and not reclaim and not replay_authenticated:
            delay = _login_failed(player)
            if delay is None:
                await send(
                    player,
                    {
                        "type": "error",
                        "text": "Too many failed logins. Try again later.",
                    },
                )
                return
            if delay:
                # Holds only this connection's task: a guessing loop gets
                # slower while everyone else is unaffected (#2399).
                await asyncio.sleep(delay)
            await send(
                player,
                {
                    "type": "error",
                    "text": "Login rejected: this name is protected by a token.",
                },
            )
            return
    else:
        if AUTH_TOKEN_REQUIRED and not token and not replay_authenticated:
            await send(
                player, {"type": "error", "text": "This server requires a login token."}
            )
            return
        if has_progress and not token:
            # A name that already served a starting purse is an existing
            # account: anonymous re-login is the name-takeover vector, so a
            # claimed name needs a token even when the server gate is off.
            await send(
                player,
                {
                    "type": "error",
                    "text": "Login rejected: this name is protected by a token.",
                },
            )
            return
        if has_progress and not ALLOW_LEGACY_TOKEN_CLAIM:
            # The account predates token binding, so the offered token cannot
            # be verified and binding it would hand the account to the first
            # caller (#647). Fail closed; only the operator can recover it.
            await send(
                player,
                {
                    "type": "error",
                    "text": (
                        f"The name '{name}' predates token protection and cannot "
                        "be claimed with a new token. Contact the server operator."
                    ),
                },
            )
            return
    # Authentication has succeeded. Only now create/update the persistent
    # account record and claim a first-time token.
    _login_succeeded(player)
    entry = get_score_entry(name)
    # One account, one spelling: every session uses the stored display name,
    # so the lower()-keyed maps downstream (guild members, parties, market,
    # companions, online sets) cannot split on a lookalike login (#2343).
    # A stored name is persisted input, so it must pass the same bound as a
    # typed one; a torn value falls back to what the client sent.
    shown = entry.get("display_name")
    if (
        isinstance(shown, str)
        and 0 < len(shown) <= MAX_NAME_LEN
        and shown.isprintable()
    ):
        name = shown
    issued_token = None
    if stored and token_ok:
        _token_pending_clear(name_key(name))
        if entry.pop("auth_token_unconfirmed", None) is not None:
            mark_scores_dirty()
    elif stored and reclaim:
        # The unconfirmed token never reached a client: replace it with a
        # fresh one and deliver that instead.
        issued_token = secrets.token_urlsafe(24)
        entry["auth_token"] = hashlib.sha256(issued_token.encode("utf-8")).hexdigest()
        entry["auth_token_unconfirmed"] = True
        _token_pending_set(name_key(name), player.id)
        mark_scores_dirty()
    elif not stored and token:
        token_hash = hashlib.sha256(str(token).encode("utf-8")).hexdigest()
        entry["auth_token"] = token_hash
        mark_scores_dirty()
    elif not stored and not has_progress:
        # A fresh tokenless login still claims the purse but used to bind no
        # token, locking the character out of every later login. Issue one
        # and hand the plaintext back so the client can persist it (#956).
        issued_token = secrets.token_urlsafe(24)
        entry["auth_token"] = hashlib.sha256(issued_token.encode("utf-8")).hexdigest()
        entry["auth_token_unconfirmed"] = True
        _token_pending_set(name_key(name), player.id)
        mark_scores_dirty()
    banked = list(entry.get("item_bank") or [])
    if not entry.get("starting_purse_claimed"):
        # First-ever login only (flag persists in scores.json): returning
        # characters keep whatever they hold. A TTL-evicted entry keeps only
        # its token, so a rightful return re-grants -- a ~10g/week
        # welcome-back stipend at most.
        player.gold += STARTING_GOLD
        _gold_created(STARTING_GOLD, "starting")
        entry["starting_purse_claimed"] = True
        mark_scores_dirty()
        await send(
            player,
            {
                "type": "message",
                "text": f"The town stakes you {STARTING_GOLD} gold to get started.",
            },
        )
    player.name = name
    player.logged_in = True
    _replay_note_auth(player.id)
    # A mode claims the session here; base mode claims nothing, so room
    # placement stays exactly the lobbyless world behaviour it had (#66).
    player.mode = DEFAULT_MODE
    spawn = mode_on_login(player)
    # A mode may place the session outside the room the capacity check ran
    # on, so the placement goes through the same spill rule as respawn:
    # never overfill the mode's room (#2372).
    player.room = _room_with_space(spawn if mode_room_ok(spawn) else dest)
    if banked:
        # The bank can hold more than one pack (fills while pack-full keep
        # landing there), so hand over what fits and leave the rest banked;
        # dumping it all would raise the carry cap on every relog (#462).
        delivered = 0
        for iid in banked:
            if not _inventory_room(player):
                break
            player.inventory.append(iid)
            delivered += 1
        held = len(banked) - delivered
        entry["item_bank"] = banked[delivered:]
        mark_scores_dirty()
        if not delivered:
            text = f"Your pack is full; {held} stored item(s) stay banked."
        elif held:
            text = (
                f"{delivered} stored item(s) arrive in your pack; "
                f"{held} stay banked (pack full)."
            )
        else:
            text = f"{delivered} stored item(s) arrive in your pack."
        await send(player, {"type": "message", "text": text})
    if player.room not in entry["rooms_visited"]:
        entry["rooms_visited"].append(player.room)
    sync_player_level(player)
    name_owners[key] = player.id
    add_member(player)
    lvl = entry["level"]
    # Only an authenticated name reaches this point, so the tracker keeps a
    # login entry for a real session and never for a rejected attempt (#1346).
    _track_action(
        name,
        {
            "seq": activity_seq,
            "time": time.strftime("%H:%M:%S"),
            "name": name,
            "cmd": "login",
            "detail": name,
            "level": lvl,
        },
    )
    client_version = msg.get("protocol_version")
    welcome = {
        "type": "welcome",
        "text": f"Welcome, {name} (level {lvl}).",
        "protocol_version": PROTOCOL_VERSION,
        "client_version": client_version,
    }
    if issued_token:
        welcome["auth_token"] = issued_token
    if client_version is not None and client_version != PROTOCOL_VERSION:
        # A mismatch warns, it never refuses (#72, #243): the session goes
        # on, the welcome carries an additive field, and version-less old
        # clients are unaffected. v2 is frozen for the 1.x line (#1495).
        welcome["version_mismatch"] = (
            f"Server speaks protocol {PROTOCOL_VERSION}; "
            f"you sent {client_version}. Update your client."
        )
    if issued_token:
        # Armed before the send: the writer confirms it only after the frame
        # reaches the socket, so a bare tokenless relogin can replace this
        # token only while the welcome is undelivered (#2398, #1687).
        player.token_ack = (
            name_key(name),
            entry["auth_token"],
            json.dumps(welcome),
        )
    await send(player, welcome)
    await send(player, room_view(player.room))
    await _deliver_craft_pending(player, entry)
    owed = _freight_flush_refunds(player)
    if owed:
        await send(
            player,
            {
                "type": "message",
                "text": f"Freight settled while you were away: {owed} gold returned.",
            },
        )
    await send(player, stats_view(player))
    await broadcast_room(
        player.room, {"type": "message", "text": f"{name} appears."}, exclude=player
    )


async def cmd_look(player, msg):
    await _deliver_craft_pending(player)
    await send(player, room_view(player.room))


async def cmd_move(player, msg):
    direction = (msg.get("dir") or "").lower()
    if direction == DUNGEON_ENTRANCE_DIR and player.room == DUNGEON_ENTRANCE_ROOM:
        await _enter_dungeon(player)
        return
    d = dungeon_for_room(player.room)
    if d:
        await _dungeon_move_or_fail(player, d, direction)
        return
    if match_for_room(player.room):
        await send(
            player,
            {
                "type": "error",
                "text": "The arena has no exits; 'arena leave' forfeits.",
            },
        )
        return
    room_data = ROOMS.get(player.room)
    if room_data is None:
        await send(
            player,
            {"type": "error", "text": "You are in an unknown room."},
        )
        return
    exits = room_data.get("exits", {})
    if direction not in exits:
        await send(
            player, {"type": "error", "text": f"You can't go '{direction}' from here."}
        )
        return
    dest = exits[direction]
    if dest not in ROOMS:
        await send(
            player, {"type": "error", "text": f"You can't go '{direction}' from here."}
        )
        return
    if len(players_in_room(dest)) >= MAX_PLAYERS_PER_ROOM:
        await send(
            player, {"type": "error", "text": f"{ROOMS[dest]['name']} is too crowded."}
        )
        return
    # Membership swaps synchronously before any await: between remove
    # and re-add the mover is invisible to credit_gold/_online_player,
    # so live payouts bank as if offline. Broadcast to the old room after.
    old_room = player.room
    remove_member(player)
    player.room = dest
    player.recent_rooms.append(old_room)
    add_member(player)
    await broadcast_room(
        old_room, {"type": "message", "text": f"{player.name} leaves."}, exclude=player
    )
    entry = get_score_entry(player.name)
    if player.room not in entry["rooms_visited"]:
        entry["rooms_visited"].append(player.room)
        await award_points(
            player, DISCOVERY_POINTS, f"discovered {ROOMS[player.room]['name']}"
        )
        await award_xp(
            player.name, DISCOVERY_XP, f"discovered {ROOMS[player.room]['name']}"
        )
    await send(player, room_view(player.room))
    await send(player, stats_view(player))
    await broadcast_room(
        player.room,
        {"type": "message", "text": f"{player.name} arrives."},
        exclude=player,
    )


def _attackable(npc):
    """Whether a player may target this npc: not a giver, hostile or able to hit."""
    if is_quest_giver(npc["id"]):
        return False
    return bool(npc.get("hostile")) or _npc_attack(npc) > 0


async def cmd_attack(player, msg):
    # respawn_player restores HP only after its awaits; a dead player must
    # not re-enter here and charge the same death a second time (#893).
    if player.hp <= 0:
        # The harness settles a command on a frame, so a silent return reads
        # as a timeout after a hit that never happened (#1771).
        await send(player, {"type": "error", "text": "You are dead."})
        return
    target_name = msg.get("target", "")
    npc = find_npc_in_room(player.room, target_name)
    if not npc:
        # Inside a match the target may be a player; the arena owns that path
        # and says so, so a team-mate refusal does not read as "no such name".
        if await arena_attack(player, target_name):
            return
        await send(
            player, {"type": "error", "text": f"No '{target_name}' here to attack."}
        )
        return
    # Quest givers are immune to player attacks (#193): both givers are
    # 40-HP non-hostiles, and a dead giver fails every accept/turn-in
    # server-wide until its 30s respawn -- permanent content denial for
    # one cheap kill every 30s, against a -0.5 penalty no griefer feels.
    # (GM slay stays available: trusted loopback, needed for stuck NPCs.)
    if is_quest_giver(npc["id"]):
        await send(
            player,
            {
                "type": "error",
                "text": f"{npc['name']} is under the town's protection and cannot be attacked.",
            },
        )
        return
    # A peaceful npc that cannot hit back is not combat content: the market
    # merchant alone paid a full kill reward every few seconds (#1715). The ML
    # env already masks non-hostiles as never attackable.
    if not _attackable(npc):
        await send(
            player,
            {
                "type": "error",
                "text": f"{npc['name']} is not a fighter and cannot be attacked.",
            },
        )
        return
    # Ranged weapons declare their ammo family root (e.g. Oak Longbow
    # needs "arrow"). Any family member fires, best variant first, adding
    # its flat bonus damage to the shot.
    ammo_id = (
        ITEM_DEFS.get(player.equipped, {}).get("ammo") if player.equipped else None
    )
    ammo_bonus = 0
    effect = {}
    if ammo_id:
        family = (
            [iid for iid in AMMO_BONUS if iid in player.inventory]
            if ammo_id in AMMO_BONUS
            else ([ammo_id] if ammo_id in player.inventory else [])
        )
        if not family:
            await send(
                player,
                {
                    "type": "error",
                    "text": f"You need {_iname(ammo_id)}s to fire the {_iname(player.equipped)}.",
                },
            )
            return
        best = max(family, key=lambda iid: AMMO_BONUS.get(iid, 0))
        player.inventory.remove(best)
        _item_destroyed(1, "ammo")
        _spend_gathered(player, best)
        ammo_bonus = AMMO_BONUS.get(best, 0)
        effect = ITEM_DEFS.get(best, {}).get("ammo_effect") or {}
    dmg = random.randint(1, player.attack) + ammo_bonus
    npc["hp"] -= dmg
    DAMAGE_STATS["player"] += dmg
    npc["contributors"][player.name] = npc["contributors"].get(player.name, 0) + dmg
    COMPANION_TARGETS[player.name.lower()] = (npc.get("id"), time.time())
    await send(player, {"type": "combat", "text": f"You hit {npc['name']} for {dmg}."})
    await broadcast_room(
        player.room,
        {"type": "combat", "text": f"{player.name} hits {npc['name']} for {dmg}."},
        exclude=player,
    )
    if effect.get("kind") == "burn":
        ticks = int(effect.get("ticks", 0))
        npc["burn"] = {"amount": int(effect.get("amount", 0)), "remaining": ticks}
        await send(
            player,
            {
                "type": "combat",
                "text": f"Your {_iname(best)} sets {npc['name']} ablaze ({ticks} ticks).",
            },
        )
    elif effect.get("kind") == "heal":
        healed = min(int(effect.get("amount", 0)), max(0, player.max_hp - player.hp))
        player.hp += healed
        if healed > 0:
            await send(
                player,
                {
                    "type": "message",
                    "text": f"Your {_iname(best)} restores {healed} HP.",
                },
            )
    # The assist leaves the killing blow to the owner: _companion_attack_npc
    # caps at hp - 1 (#590), so a target at 1 HP has nothing the pet may take
    # (#1594).
    if npc.get("hp", 0) > 1 and player.name.lower() in COMPANION_SUMMONED:
        rec = _companion_active(player.name)
        if rec is not None and not _companion_is_downed(rec):
            await _companion_attack_npc(player, rec, npc, swing_dmg=dmg)
    # Same-tick double-kill guard (#195.1): two attackers' damage can
    # interleave at the sends above, so both see hp <= 0. The first block
    # to run claims the kill by flipping alive first (same sync stretch,
    # no await between check and claim); the loser lands here with
    # alive already False and pays nothing. Its damage still counts as a
    # contribution if it landed while alive (teamwork credit is earned,
    # not minted -- one payout split, never two).
    if npc["hp"] <= 0 and npc.get("alive", True):
        npc["alive"] = False
        npc["respawn_at"] = _npc_respawn_at(npc)
        # Guildless kills and dungeon kills (d_* rooms are not ROOMS keys)
        # write no note: intel is guild-scoped and world-room-only.
        killer_guild = _guild_for_member(player.name)
        if killer_guild is not None:
            _intel_append(
                killer_guild.get("id"),
                player.name,
                player.room,
                "npc_death",
                npc["id"],
                None,
            )
        loot = npc.get("loot", [])
        companion_loot = any(i in COMPANION_ITEMS for i in loot)
        _note_acquisition("boss", attempts=1, earned=companion_loot)
        for loot_id in loot:
            _add_ground(player.room, loot_id)
            _item_created(1, "loot")
        contributors = npc["contributors"]
        # Quest-NPC kills pay no gold, ever (unreachable via player attacks
        # since #193 immunity, but the invariant holds regardless).
        npc_is_quest_npc = is_quest_giver(npc["id"])
        # Accumulate floor contributors before the per-NPC dict is wiped
        # at the end of this block: idle walk-ins must earn no clear
        # credit or delver progress for floors others cleared (#195.3).
        if npc.get("dungeon_id"):
            _dd = dungeons.get(npc["dungeon_id"])
            _ff = _dd.floors.get(floor_from_room(player.room)) if _dd else None
            if _ff is not None:
                _ff.contributors.update(k.lower() for k in contributors)
        total_dmg = sum(contributors.values()) or 1
        num_contributors = len(contributors)
        teamwork_multiplier = 1.0 + TEAMWORK_BONUS_PER_EXTRA_CONTRIBUTOR * min(
            num_contributors - 1, TEAMWORK_BONUS_CAP_CONTRIBUTORS
        )
        pool = (npc["max_hp"] * 0.5 + npc["attack"] * 3) * teamwork_multiplier
        killer_award = (0.0, 0.0)
        for cname, dmg_dealt in contributors.items():
            share = dmg_dealt / total_dmg
            pts = pool * share
            xp = pts
            if cname == player.name:
                reason = f"defeated {npc['name']}"
                get_score_entry(cname)["kills"] += 1
                record_npc_kill(cname, npc["name"])
                if player.hp <= player.max_hp * 0.3:
                    pts *= 1.5
                    xp *= 1.5
                    reason += " (narrow victory)"
            else:
                reason = f"helped defeat {npc['name']}"
            # The killer's row is what the mode rescores, whatever branch
            # decided it.
            if cname == player.name:
                killer_award = (pts, xp)
            await award_points_to_name(cname, pts, reason)
            await award_xp(cname, xp, reason)
        mode_award_kill(player, npc["name"], *killer_award)
        team_note = (
            ""
            if num_contributors <= 1
            else f" ({num_contributors} contributors share the credit)"
        )
        await broadcast_room(
            player.room,
            {
                "type": "combat",
                "text": f"{npc['name']} dies! Loot drops on the ground.{team_note}",
            },
        )
        # Move-gap gold share (#195.7c): only contributors standing in the
        # kill room collect. Hit-once-then-leave leeching forfeits its cut
        # back into the split, keeping the faucet neutral (total out still
        # ~= the NPC's gold). Score/XP still credit offline by design --
        # offline earning is a feature, not a leak.
        present = sorted(
            {
                c.lower()
                for c in contributors
                for p in players_by_name.get(c.lower(), ())
                if p.logged_in and p.room == player.room
            }
        )
        if npc_is_quest_npc:
            shares = [0] * len(present)
        else:
            # Integer-safe split: floor + hand the remainder out one gold at a
            # time, so the faucet always pays the full pot. round() alone can
            # zero every share on small pots (e.g. 2g over 4 contributors) and
            # leak the NPC's gold.
            total = int(round(npc.get("gold", 0) * _buff_mult("gold")))
            n = max(1, len(present))
            base, rem = divmod(total, n)
            shares = [base + (1 if i < rem else 0) for i in range(n)]
        for cname, share_each in zip(present, shares, strict=False):
            for p in players_by_name.get(cname, ()):
                if p.logged_in and p.room == player.room:
                    p.gold += share_each
                    _gold_created(share_each, "mob")
                    await send(p, stats_view(p))
        if str(npc["id"]).startswith("boss_"):
            npcs.pop(npc["id"], None)
        npc["contributors"] = {}
        await sync_room(player.room)
        if check_dungeon_clear(player.room):
            floor_no = floor_from_room(player.room)
            clear_pts = DUNGEON_CLEAR_BASE_PTS + DUNGEON_CLEAR_PTS_PER_FLOOR * floor_no
            clear_xp = DUNGEON_CLEAR_BASE_XP + DUNGEON_CLEAR_XP_PER_FLOOR * floor_no
            _dd = dungeon_for_room(player.room)
            _ff = _dd.floors.get(floor_no) if _dd else None
            _earned = _ff.contributors if _ff is not None else set()
            # Contribution-gated: only present contributors earn the clear
            # (floors counter, score, XP). Idle walk-ins get the room view
            # and nothing else; their delver baselines never advance (#195.3).
            # First clear only: respawn re-arms `cleared` for the exits, but
            # rewards must not re-mint (#373). A missing floor object pays
            # nothing and logs nothing (no phantom clear entries).
            first_clear = _clear_reward_due(_ff)
            if _ff is not None:
                _ff.clear_rewarded = True
            for p in players_in_room(player.room):
                if not p.name or p.name.lower() not in _earned:
                    continue
                if not first_clear:
                    continue
                _ce = get_score_entry(p.name)
                _ce["dungeon_floors_cleared"] += 1
                _ce["dungeon_death_streak"] = 0
                _ce["dungeon_reenter_delay"] = DUNGEON_REENTER_DELAY_SECONDS
                await award_points(p, clear_pts, f"cleared Dungeon Floor {floor_no}")
                await award_xp(p.name, clear_xp, f"cleared Dungeon Floor {floor_no}")
            if first_clear:
                dungeon_clear_log.append(
                    {
                        "floor": floor_no,
                        "contributors": len(_earned),
                        "solo": len(_earned) <= 1,
                        "ts": time.time(),
                    }
                )
                del dungeon_clear_log[:-DUNGEON_CLEAR_LOG_CAP]
            await broadcast_room(
                player.room,
                {
                    "type": "message",
                    "text": "The hall falls silent. The sealed exits grind open, revealing the way onward and a gleaming blade.",
                },
            )
            await sync_room(player.room)
    # Only the living retaliate (#265): the stale-check loser from the
    # double-kill guard above (hp <= 0, alive already False) must not deal
    # damage from beyond the grave, let alone kill via respawn_player.
    elif npc.get("alive", True):
        attack = _npc_attack(npc)
        if attack > 0:
            retaliation = random.randint(1, attack)
            retaliation = _incoming_damage(retaliation, player)
            retaliation = _training_damage(retaliation)
            LAST_HIT[player.id] = (
                npc["name"],
                npc["room"],
                retaliation,
                player.hp,
            )
            player.hp -= retaliation
            player.last_damage_ts = time.time()
            await send(
                player,
                {
                    "type": "combat",
                    "text": f"{npc['name']} hits you for {retaliation}.",
                },
            )
            if player.hp <= 0:
                await respawn_player(player)
            else:
                await send(player, stats_view(player))


async def cmd_take(player, msg):
    item_name = msg.get("item", "")
    # Loose gold piles (death drops) are picked up by name, optionally with
    # an amount: {"cmd": "take", "item": "gold"} takes all,
    # {"cmd": "take", "item": "gold", "amount": 5} takes up to 5.
    if str(item_name or "").strip().lower() in ("gold", "gold pile", "coins"):
        pile = room_gold.get(player.room, 0)
        if pile <= 0:
            await send(player, {"type": "error", "text": "No loose gold here to take."})
            return
        if "amount" in msg:
            # An explicit amount is a request: a malformed one must not
            # silently become "take everything" (#2459 review).
            want = _client_int(msg["amount"], minimum=0)
            if want is None:
                await send(
                    player,
                    {"type": "error", "text": "Amount must be a whole number of gold."},
                )
                return
        else:
            want = pile
        take = max(0, min(pile, want))
        if take <= 0:
            await send(player, {"type": "error", "text": "No loose gold here to take."})
            return
        room_gold[player.room] = pile - take
        player.gold += take
        await send(player, {"type": "message", "text": f"You pick up {take} gold."})
        await send(player, stats_view(player))
        await sync_room(player.room)
        return
    iid = find_item_by_name(_ground_items(player.room), item_name)
    if not iid:
        await send(player, {"type": "error", "text": f"No '{item_name}' here to take."})
        return
    if _pack_full(player) and _inventory_units_after(player, iid, add=True) > (
        _inventory_units(player)
    ):
        await send(player, {"type": "error", "text": _pack_full_error()})
        return
    gathered = _remove_ground(player.room, iid)
    player.inventory.append(iid)
    if gathered:
        _credit_gathered(player.name, iid, 1)
    await send(player, {"type": "message", "text": f"You take {_iname(iid)}."})
    await send(player, stats_view(player))
    await sync_room(player.room)


async def cmd_drop(player, msg):
    """Shed load onto the ground - but only when the pack is actually full.
    Drop exists solely to make room, so below the cap it refuses."""
    if not _pack_full(player):
        await send(
            player,
            {
                "type": "error",
                "text": f"Your pack isn't full - drop is only for making room ({_inventory_units(player)}/{_inventory_cap(player)} units).",
            },
        )
        return
    iid = find_item_by_name(player.inventory, msg.get("item", ""))
    if not iid:
        await send(player, {"type": "error", "text": "You don't have that."})
        return
    if iid not in player.inventory:
        await send(player, {"type": "error", "text": "You don't have that."})
        return
    if _inventory_units_after(player, iid) >= _inventory_units(player):
        # An exempt arrow or a worn item rides free, so dropping it makes
        # no room and the pack would stay full (#2382).
        await send(
            player,
            {
                "type": "error",
                "text": f"Dropping {_iname(iid)} would not free a pack unit.",
            },
        )
        return
    amount = _client_int(msg.get("amount", 1), minimum=1)
    if amount is None:
        amount = 1
    amount = max(1, min(amount, player.inventory.count(iid)))
    dropped = 0
    for _ in range(amount):
        _shed_to_ground(player, player.room, iid)
        dropped += 1
    if player.equipped == iid and iid not in player.inventory:
        player.equipped = None
    if player.armor == iid and iid not in player.inventory:
        player.armor = None
    if player.offhand == iid and iid not in player.inventory:
        player.offhand = None
    await send(
        player, {"type": "message", "text": f"You drop {dropped}x {_iname(iid)}."}
    )
    await send(player, stats_view(player))
    await sync_room(player.room)


async def cmd_gather(player, msg):
    """Harvest one available non-combat node in the current surface room."""
    requested = str(msg.get("node") or msg.get("item") or "").strip().lower()
    cands = gather_nodes_in_room(player.room)
    node = None
    if requested:
        node = next(
            (
                n
                for n in cands
                if requested
                in (n["id"].lower(), n["item"].lower(), _iname(n["item"]).lower())
            ),
            None,
        )
    else:
        node = cands[0] if cands else None
    if not node:
        await send(
            player,
            {"type": "error", "text": "No available gathering node matches that here."},
        )
        return
    if node["item"] in FIGHTER_MATERIALS:
        await send(
            player,
            {"type": "error", "text": "That material only comes from combat."},
        )
        return
    if _pack_full(player):
        await send(player, {"type": "error", "text": _pack_full_error()})
        return
    node["available"] = False
    try:
        respawn_seconds = float(node.get("respawn_seconds", 30))
    except (TypeError, ValueError):
        respawn_seconds = 30.0
    node["respawn_at"] = time.time() + respawn_seconds
    quantity = random.randint(
        int(node.get("min_yield", 1)), int(node.get("max_yield", 1))
    )
    quantity += _gather_yield_bonus(player)
    # Multi-yield must not overflow the pack (#232): truncate to the
    # remaining space (a full pack already refused above, so >= 1 fits).
    quantity = min(quantity, _inventory_room(player))
    player.inventory.extend([node["item"]] * quantity)
    _item_created(quantity, "gather")
    _credit_gathered(player.name, node["item"], quantity)
    item_name = _iname(node["item"])
    await send(
        player, {"type": "message", "text": f"You gather {quantity}x {item_name}."}
    )
    await award_points(player, float(node.get("score", 2)), f"gathered {item_name}")
    await award_xp(player.name, float(node.get("xp", 2)), f"gathered {item_name}")
    await send(player, stats_view(player))
    await sync_room(player.room)


async def cmd_equip(player, msg):
    iid = find_item_by_name(player.inventory, msg.get("item", ""))
    if not iid:
        await send(player, {"type": "error", "text": "You don't have that."})
        return
    itype = ITEM_DEFS.get(iid, {}).get("type")
    if itype == "weapon":
        player.equipped = iid
    elif itype == "armor":
        player.armor = iid
    elif itype == "offhand":
        player.offhand = iid
    else:
        await send(
            player, {"type": "error", "text": f"You can't equip '{_iname(iid)}'."}
        )
        return
    await send(player, {"type": "message", "text": f"You equip {_iname(iid)}."})
    await send(player, stats_view(player))


async def cmd_use(player, msg):
    iid = find_item_by_name(player.inventory, msg.get("item", ""))
    if not iid:
        await send(player, {"type": "error", "text": "You don't have that."})
        return
    if not iid or ITEM_DEFS.get(iid, {}).get("type") != "consumable":
        await send(
            player, {"type": "error", "text": f"You can't use '{msg.get('item', '')}'."}
        )
        return
    definition = ITEM_DEFS.get(iid, {})
    effect = definition.get("buff")
    heal = float(definition.get("heal_amount", 0))
    if not effect and heal <= 0:
        await send(
            player, {"type": "error", "text": f"You can't use '{msg.get('item', '')}'."}
        )
        return
    if not effect and player.hp >= player.max_hp:
        await send(
            player, {"type": "message", "text": "You are already at full health."}
        )
        return
    player.inventory.remove(iid)
    _item_destroyed(1, "use")
    _spend_gathered(player, iid)
    if heal > 0:
        # The sheep blessing is a fraction; HP is an int everywhere else.
        recovered = round(heal * _companion_heal_mult(player))
        before = player.hp
        player.hp = min(player.max_hp, player.hp + recovered)
        await send(
            player,
            {
                "type": "message",
                "text": f"You use {_iname(iid)} and recover {player.hp - before} HP.",
            },
        )
    if effect:
        category = effect["category"]
        player.active_buffs[category] = {
            "amount": int(effect.get("amount", 0)),
            # Round once here: the tick applies an int, so a stored float
            # truncated the sheep bonus for most durations (#1601).
            "remaining": max(
                1,
                round(
                    int(effect.get("duration_actions", 1))
                    * _companion_heal_mult(player)
                ),
            ),
        }
        await send(
            player,
            {
                "type": "message",
                "text": f"You use {_iname(iid)}: {effect.get('description', 'a temporary effect')} "
                f"({player.active_buffs[category]['remaining']} actions).",
            },
        )
    await send(player, stats_view(player))


REST_COST = 2


async def cmd_rest(player, msg):
    """Recover 5 HP, but only in rooms designed for it, for a small fee."""
    if not ROOMS.get(player.room, {}).get("rest_area"):
        await send(
            player,
            {
                "type": "error",
                "text": "You can't rest here. Find a rest area (Town Square, Market, Healing Spring, Lake Shrine).",
            },
        )
        return
    if player.hp >= player.max_hp:
        await send(player, {"type": "message", "text": "You are already fully rested."})
        return
    if player.gold < REST_COST:
        await send(
            player, {"type": "error", "text": f"Resting costs {REST_COST} gold."}
        )
        return
    player.gold -= REST_COST
    _gold_destroyed(REST_COST, "rest")
    player.hp = min(player.max_hp, player.hp + 5)
    await send(
        player,
        {"type": "message", "text": f"You rest and recover 5 HP ({REST_COST} gold)."},
    )
    await send(player, stats_view(player))


HEAL_COST = 5


async def cmd_heal(player, msg):
    """Full heal for a fee, but only on the same tile as Sister Maren."""
    healer = find_npc_in_room(player.room, "healer")
    if not healer:
        await send(
            player,
            {
                "type": "error",
                "text": "No healer here. Sister Maren tends the wounded at the Healing Spring.",
            },
        )
        return
    if player.hp >= player.max_hp:
        await send(
            player,
            {"type": "message", "text": "Sister Maren smiles: you are already whole."},
        )
        return
    if player.gold < HEAL_COST:
        await send(
            player,
            {
                "type": "error",
                "text": f"Sister Maren's healing costs {HEAL_COST} gold.",
            },
        )
        return
    player.gold -= HEAL_COST
    _gold_destroyed(HEAL_COST, "heal")
    player.hp = player.max_hp
    await send(
        player,
        {
            "type": "message",
            "text": f"Sister Maren lays hands on you. You feel fully healed ({HEAL_COST} gold).",
        },
    )
    await send(player, stats_view(player))


async def cmd_bank(player, msg):
    """One bank command with an action field, following the quest pattern."""
    action = str(msg.get("action") or "balance").strip().lower()
    entry = get_score_entry(player.name)
    bank = entry.get("gold_bank", 0)
    if action == "balance":
        await send(
            player,
            {
                "type": "bank",
                "action": "balance",
                "purse": player.gold,
                "bank": bank,
                "interest": bank_interest_amount(bank),
            },
        )
        await send(
            player,
            {
                "type": "message",
                "text": (
                    f"Purse {player.gold}g, bank {bank}g. "
                    f"Next interest up to {bank_interest_amount(bank)}g."
                ),
            },
        )
        return
    if action not in ("deposit", "withdraw"):
        await send(
            player,
            {
                "type": "error",
                "text": "Unknown bank action. Use 'balance', 'deposit', or 'withdraw'.",
            },
        )
        return
    if player.room not in BANK_ROOMS:
        await send(
            player,
            {
                "type": "error",
                "text": "The bank is only open in Town Square and the Market.",
            },
        )
        return
    amount = msg.get("gold")
    if not isinstance(amount, int) or isinstance(amount, bool) or amount <= 0:
        await send(
            player,
            {"type": "error", "text": "Bank amount must be a positive whole number."},
        )
        return
    if action == "deposit":
        if amount > player.gold:
            await send(
                player, {"type": "error", "text": "Not enough gold in your purse."}
            )
            return
        player.gold -= amount
        entry["gold_bank"] = bank + amount
    else:
        if amount > bank:
            await send(
                player, {"type": "error", "text": "Not enough gold in your bank."}
            )
            return
        entry["gold_bank"] = bank - amount
        player.gold += amount
    mark_scores_dirty()
    await send(
        player,
        {
            "type": "bank",
            "action": action,
            "amount": amount,
            "purse": player.gold,
            "bank": entry["gold_bank"],
        },
    )
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"You {'deposited' if action == 'deposit' else 'withdrew'} {amount}g. "
                f"Purse {player.gold}g, bank {entry['gold_bank']}g."
            ),
        },
    )
    await broadcast_gm(
        {
            "type": "bank_change",
            "player": player.name,
            "action": action,
            "amount": amount,
            "purse": player.gold,
            "bank": entry["gold_bank"],
        }
    )
    await send(player, stats_view(player))


async def cmd_buy(player, msg):
    merchant = find_merchant_in_room(player.room)
    if not merchant:
        # Buys require standing by a merchant; no remote or market-room sale.
        await send(player, {"type": "error", "text": "No merchant here."})
        return
    iid = find_shop_item(merchant["shop"], msg.get("item", ""))
    if not iid:
        await send(player, {"type": "error", "text": "The merchant doesn't sell that."})
        return
    price = merchant["shop"].get(iid)
    if price is None:
        await send(player, {"type": "error", "text": "The merchant doesn't sell that."})
        return
    if iid in COMPANION_ITEMS:
        _note_acquisition("shop", attempts=1)
    if player.gold < price:
        await send(player, {"type": "error", "text": f"You need {price} gold."})
        return
    if _pack_full(player):
        await send(player, {"type": "error", "text": _pack_full_error()})
        return
    player.gold -= price
    _gold_destroyed(price, "shop")
    player.inventory.append(iid)
    _item_created(1, "shop")
    if iid in COMPANION_ITEMS:
        _note_acquisition("shop", earned=True)
    await send(
        player, {"type": "message", "text": f"You buy {_iname(iid)} for {price} gold."}
    )
    await send(player, stats_view(player))


# Node output is free and respawns without limit, so retail buyback on a
# gathered copy printed gold on demand. Only copies the player actually
# harvested carry the discount; loot, ground stock and bought copies settle
# at full static value even when they share an item id.
GATHER_BUYBACK_DIVISOR = economy_rules.GATHER_BUYBACK_DIVISOR


def merchant_sell_value(iid, gathered=False):
    """Gold paid for one unit; a harvested unit pays a quarter, floor 1."""
    value = ITEM_DEFS.get(iid, {}).get("value", 1)
    return economy_rules.merchant_sell_value(value, gathered, GATHER_BUYBACK_DIVISOR)


def _gather_credits(name):
    """Unsold harvest units a player holds, keyed by item id."""
    entry = get_score_entry(name)
    credits = entry.setdefault("gathered_units", {})
    if not isinstance(credits, dict):
        entry["gathered_units"] = credits = {}
    return credits


def _credit_gathered(name, iid, qty):
    credits = _gather_credits(name)
    credits[iid] = int(credits.get(iid, 0) or 0) + qty
    mark_scores_dirty()


async def cmd_sell(player, msg):
    iid = find_item_by_name(player.inventory, msg.get("item", ""))
    if not iid:
        await send(player, {"type": "error", "text": "You don't have that."})
        return
    merchant = find_merchant_in_room(player.room)
    if not merchant:
        await send(player, {"type": "error", "text": "No merchant here."})
        return
    credits = _gather_credits(player.name)
    held = player.inventory.count(iid)
    gathered = int(credits.get(iid, 0) or 0) > 0 and held > 0
    value = merchant_sell_value(iid, gathered)
    player.inventory.remove(iid)
    _item_destroyed(1, "shop")
    _spend_gathered(player, iid)
    if player.equipped == iid and iid not in player.inventory:
        player.equipped = None
    if player.armor == iid and iid not in player.inventory:
        player.armor = None
    if player.offhand == iid and iid not in player.inventory:
        player.offhand = None
    player.gold += value
    _gold_created(value, "shop")
    await send(
        player, {"type": "message", "text": f"You sell {_iname(iid)} for {value} gold."}
    )
    await send(player, stats_view(player))


def _craft_output_qty(recipe):
    try:
        return min(max(1, int(recipe.get("output_qty", 1))), INVENTORY_CAP)
    except (TypeError, ValueError):
        return 1


def _craft_input_value(inputs):
    total = 0
    for iid, qty in (inputs or {}).items():
        try:
            units = int(qty)
        except (TypeError, ValueError):
            continue
        total += ITEM_DEFS.get(iid, {}).get("value", 0) * units
    return total


def _craft_output_value(result, output_qty):
    return ITEM_DEFS.get(result, {}).get("value", 0) * output_qty


def _craft_tier(value):
    try:
        tier = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, min(tier, CRAFT_MAX_TIER))


def craft_reward_for(tier, first_time=False):
    """Score and XP base before the shared variety and diminish curves."""
    base = CRAFT_SCORE_BASE + CRAFT_SCORE_PER_TIER * _craft_tier(tier)
    return base + (CRAFT_DISCOVERY_BONUS if first_time else 0)


def _craft_ticks(recipe):
    try:
        return max(1, int(recipe.get("ticks", CRAFT_JOB_DEFAULT_TICKS)))
    except (TypeError, ValueError):
        return CRAFT_JOB_DEFAULT_TICKS


def _craft_missing_input(player, inputs):
    have = {iid: player.inventory.count(iid) for iid in set(player.inventory)}
    for iid, qty in inputs.items():
        if have.get(iid, 0) < qty:
            return iid, qty
    return None


def _take_craft_inputs(player, inputs):
    gathered = {}
    for iid, qty in inputs.items():
        qty = int(qty)
        credits = _gather_credits(player.name)
        before = int(credits.get(iid, 0) or 0)
        # Count before removing: an overdraw is a bug, and the removal below
        # still raises exactly as it did before the ledger existed.
        missing = max(0, qty - player.inventory.count(iid))
        if missing:
            CRAFT_LEDGER["negative_inventory"] += missing
        for _ in range(qty):
            player.inventory.remove(iid)
        CRAFT_LEDGER["taken"] += qty
        _spend_gathered(player, iid, qty)
        spent = min(before - int(credits.get(iid, 0) or 0), qty)
        if spent > 0:
            gathered[iid] = spent
        if player.equipped == iid and iid not in player.inventory:
            player.equipped = None
        if player.armor == iid and iid not in player.inventory:
            player.armor = None
        if player.offhand == iid and iid not in player.inventory:
            player.offhand = None
    return gathered


def _craft_gathered_output_credit(gathered_inputs):
    total = 0
    for value in (gathered_inputs or {}).values():
        try:
            total += max(0, int(value))
        except (TypeError, ValueError):
            continue
    return total


def _craft_deadline(job):
    ticks = _finite_int(job.get("ticks_total"), minimum=1, maximum=CRAFT_SAVE_MAX_TICKS)
    started = _finite_number(job.get("started_at"))
    if ticks is None or started is None:
        return float("inf")
    return started + ticks * NPC_TICK_SECONDS


def _craft_ticks_left(job, now):
    ticks = _finite_int(job.get("ticks_total"), minimum=1, maximum=CRAFT_SAVE_MAX_TICKS)
    started = _finite_number(job.get("started_at"))
    if ticks is None or started is None:
        return 0
    elapsed = max(0.0, now - started)
    return max(0, ticks - int(elapsed // NPC_TICK_SECONDS))


def _craft_output_text(result, output_qty):
    result_name = _iname(result)
    return f"{output_qty}x {result_name}" if output_qty > 1 else result_name


def _bank_craft_row(entry, result, qty, gathered):
    """Put pending output in the item bank, keeping its harvest credit."""
    bank = entry.get("item_bank")
    if not isinstance(bank, list):
        bank = entry["item_bank"] = []
    bank.extend([result] * qty)
    owner_name = entry.get("display_name") or ""
    if gathered and owner_name:
        _credit_gathered(owner_name, result, gathered)
    mark_scores_dirty()


def _queue_craft_pending(
    entry, job_id, recipe, result, qty, now, kind, notified, gathered=0
):
    pending = entry.get("craft_pending")
    if not isinstance(pending, list):
        pending = []
        entry["craft_pending"] = pending
    qty = max(1, int(qty))
    gathered = max(0, int(gathered))
    if len(pending) >= CRAFT_PENDING_MAX and result in CRAFT_PENDING_KEEP_RESULTS:
        # Make room by banking an ordinary row: delivery of a kept row runs a
        # quest hook that bank delivery cannot (#938).
        for index, row in enumerate(pending):
            if not isinstance(row, dict):
                continue
            if row.get("result") in CRAFT_PENDING_KEEP_RESULTS:
                continue
            if not isinstance(row.get("result"), str):
                continue
            banked = pending.pop(index)
            _bank_craft_row(
                entry,
                banked["result"],
                _finite_int(banked.get("qty"), minimum=1, maximum=CRAFT_SAVE_MAX_UNITS)
                or 1,
                _finite_int(banked.get("gathered"), minimum=0) or 0,
            )
            break
    if len(pending) >= CRAFT_PENDING_MAX:
        # Fold into a row the player collects the same way before growing the
        # list; one row holds at most CRAFT_SAVE_MAX_UNITS units.
        for row in pending:
            if not isinstance(row, dict):
                continue
            if row.get("result") != result or row.get("kind") != kind:
                continue
            have = (
                _finite_int(row.get("qty"), minimum=1, maximum=CRAFT_SAVE_MAX_UNITS)
                or 1
            )
            moved = min(qty, CRAFT_SAVE_MAX_UNITS - have)
            if moved <= 0:
                continue
            # Absorbing every unit takes all its harvest credit, even when one
            # unit carries credit from several inputs.
            credit = gathered if moved >= qty else min(gathered, moved)
            row["qty"] = have + moved
            row["gathered"] = int(row.get("gathered", 0) or 0) + credit
            row["notified"] = bool(row.get("notified") or notified)
            qty -= moved
            gathered -= credit
            break
    if qty > 0 and len(pending) < CRAFT_PENDING_MAX:
        pending.append(
            {
                "id": job_id,
                "recipe": recipe,
                "result": result,
                "qty": qty,
                "notified": notified,
                "completed_at": now,
                "kind": kind,
                "gathered": gathered,
            }
        )
    elif qty > 0:
        # The cap bounds rows, not what the player owns: bank the overflow
        # instead of dropping it.
        _bank_craft_row(entry, result, qty, gathered)


def _craft_job_view(job, now):
    ticks_left = _craft_ticks_left(job, now)
    deadline = _craft_deadline(job)
    finite = math.isfinite(deadline)
    return {
        "id": job.get("id"),
        "recipe": job.get("recipe"),
        "result": _iname(job.get("result")),
        "output_qty": job.get("output_qty", 1),
        "ticks_total": job.get("ticks_total", CRAFT_JOB_DEFAULT_TICKS),
        "ticks_left": ticks_left,
        "seconds_left": max(0, int(deadline - now)) if finite else 0,
        "ready": finite and ticks_left == 0,
    }


async def _record_craft_completion(
    name, rid, result, inputs, tier, output_qty, entry=None
):
    global craft_feed_seq
    entry = entry or get_score_entry(name)
    units = sum(int(qty) for qty in (inputs or {}).values())
    CRAFT_LEDGER["completed"] += units
    tier_num = _craft_tier(tier)
    input_value = _craft_input_value(inputs)
    output_value = _craft_output_value(result, output_qty)
    net_profit = output_value - input_value
    profitability = entry.setdefault("craft_profitability", {})
    profitability[result] = int(profitability.get(result, 0) or 0) + net_profit
    tiers = entry.setdefault("crafts_tier", {})
    tier_key = str(tier_num)
    tiers[tier_key] = int(tiers.get(tier_key, 0) or 0) + 1
    recipe_key = str(rid or result)
    by_recipe = entry.setdefault("crafts_by_recipe", {})
    by_recipe[recipe_key] = int(by_recipe.get(recipe_key, 0) or 0) + 1
    entry["crafts_total"] = int(entry.get("crafts_total", 0) or 0) + 1
    discoveries = entry.get("craft_discoveries")
    if not isinstance(discoveries, list):
        discoveries = entry["craft_discoveries"] = []
    first_time = recipe_key not in discoveries
    if first_time:
        discoveries.append(recipe_key)
    mark_scores_dirty()
    result_name = _iname(result)
    reward = craft_reward_for(tier_num, first_time)
    await award_points_to_name(name, reward, f"crafted {result_name}")
    await award_xp(name, reward, f"crafted {result_name}")
    craft_feed_seq += 1
    craft_feed.append(
        {
            "seq": craft_feed_seq,
            "t": time.strftime("%H:%M:%S"),
            "name": name,
            "recipe": rid,
            "result": result,
        }
    )
    while len(craft_feed) > CRAFT_FEED_SIZE:
        del craft_feed[0]
    _note_acquisition("craft", attempts=1, earned=result in COMPANION_ITEMS)


def _craft_ledger_snapshot():
    """Craft input accounting plus the durable in-flight gauge (GM only).

    Over a window the identity is
    taken == completed + burned + refunded + in_flight.
    taken, completed, burned and refunded are process-lifetime counters;
    in_flight is read from the saved jobs, so escrow that outlives a restart
    still cancels out. A positive input loss is material that left the pack
    and reached neither a finished craft, a cancel split, nor a live job.
    """
    in_flight = 0
    for entry in SCORES.values():
        if not isinstance(entry, dict):
            continue
        for job in entry.get("craft_jobs") or []:
            if not isinstance(job, dict):
                continue
            for qty in (job.get("inputs") or {}).values():
                in_flight += int(qty)
    return {
        "taken": CRAFT_LEDGER["taken"],
        "completed": CRAFT_LEDGER["completed"],
        "burned": CRAFT_LEDGER["burned"],
        "refunded": CRAFT_LEDGER["refunded"],
        "negative_inventory": CRAFT_LEDGER["negative_inventory"],
        "in_flight": in_flight,
    }


async def _craft_quest_hint(entry, result, player=None):
    if entry.get("quest_guard_active") and result == "ancient_guardian_charm":
        entry["guard_charm_crafted"] = True
        mark_scores_dirty()
        if player is not None:
            await send(
                player,
                {
                    "type": "message",
                    "text": "The Ancient Guardian Charm feels warm in your hands... "
                    "perhaps the Town Guard will find it useful?",
                },
            )


async def _finish_craft_job(entry, job, now):
    name = entry.get("display_name") or ""
    result = job.get("result")
    if not name or not result:
        # The caller already dropped the job, so its escrowed inputs leave the
        # world here; without this they would vanish uncounted.
        _item_consumed(
            sum(int(q or 0) for q in (job.get("inputs") or {}).values()),
            "craft_corrupt",
        )
        return False
    job_id = job.get("id")
    output_qty = (
        _finite_int(job.get("output_qty"), minimum=1, maximum=CRAFT_SAVE_MAX_UNITS) or 1
    )
    output_text = _craft_output_text(result, output_qty)
    # The job already left craft_jobs, so this exchange is the whole held
    # change: escrowed inputs out, output in. Both notes stay before the
    # first await, or a snapshot taken mid-send would see half of it.
    _item_consumed(
        sum(int(q or 0) for q in (job.get("inputs") or {}).values()), "craft"
    )
    _item_created(output_qty, "craft")
    player = _online_player(name)
    room = _inventory_room(player) if player is not None else 0
    delivered = min(output_qty, room)
    held = output_qty - delivered
    if delivered:
        player.inventory.extend([result] * delivered)
    gathered = _craft_gathered_output_credit(job.get("gathered_inputs"))
    credit = gathered if delivered else 0
    if credit:
        _credit_gathered(name, result, credit)
    if held:
        _queue_craft_pending(
            entry,
            job_id,
            job.get("recipe"),
            result,
            held,
            now,
            "output",
            player is not None,
            gathered - credit,
        )
    if player is not None:
        if not held:
            text = f"Craft job #{job_id} finished: {output_text}!"
        elif delivered:
            text = (
                f"Craft job #{job_id} finished: {_craft_output_text(result, delivered)}. "
                f"Your pack is full; {_craft_output_text(result, held)} held for craft collect."
            )
        else:
            text = (
                f"Craft job #{job_id} finished: {output_text}. "
                "Your pack is full; use craft collect when you have room."
            )
        await send(player, {"type": "message", "text": text})
    await _record_craft_completion(
        name,
        job.get("recipe"),
        result,
        job.get("inputs") or {},
        job.get("tier", 0),
        output_qty,
        entry,
    )
    await _craft_quest_hint(entry, result, player)
    return True


async def _deliver_craft_pending(player, entry=None):
    if player is None or not player.logged_in:
        return 0
    entry = entry or get_score_entry(player.name)
    pending = entry.get("craft_pending")
    if not isinstance(pending, list) or not pending:
        return 0
    remaining = []
    messages = []
    hints = []
    delivered = 0
    changed = False
    for item in pending:
        if not isinstance(item, dict) or not item.get("result"):
            if isinstance(item, dict):
                _item_destroyed(_ledger_int(item.get("qty")), "craft_corrupt")
            changed = True
            continue
        room = _inventory_room(player)
        if room <= 0:
            remaining.append(item)
            continue
        qty = _finite_int(item.get("qty"), minimum=1, maximum=CRAFT_SAVE_MAX_UNITS) or 1
        taken = min(qty, room)
        player.inventory.extend([item["result"]] * taken)
        gathered = int(item.get("gathered", 0) or 0)
        # One crafted unit can carry credit from several harvested inputs.
        credit = gathered if item.get("kind") == "output" else min(gathered, taken)
        if credit:
            _credit_gathered(player.name, item["result"], credit)
        # A charm crafted before acceptance reaches the pack only here, so the
        # hint must run on delivery or turn-in stays soft-locked (#938). It is
        # deferred past the craft_pending assignment: a send can suspend, and
        # the delivered units must not be held twice meanwhile.
        hints.append((entry, item["result"], player))
        output_text = _craft_output_text(item["result"], taken)
        job_id = item.get("id")
        if item.get("kind") == "refund":
            text = f"You recover {output_text} from cancelled craft job #{job_id}."
        elif item.get("notified"):
            text = f"You collect {output_text} from craft job #{job_id}."
        else:
            text = f"Craft job #{job_id} finished: {output_text}!"
        messages.append({"type": "message", "text": text})
        if taken < qty:
            leftover = dict(item)
            leftover["qty"] = qty - taken
            leftover["notified"] = True
            leftover["gathered"] = gathered - credit
            remaining.append(leftover)
        delivered += 1
        changed = True
    entry["craft_pending"] = remaining
    if changed:
        mark_scores_dirty()
    for hint_entry, hint_result, hint_player in hints:
        await _craft_quest_hint(hint_entry, hint_result, hint_player)
    for message in messages:
        await send(player, message)
    return delivered


async def tick_craft_jobs(now=None):
    now = now if now is not None else time.time()
    completed = 0
    for entry in list(SCORES.values()):
        if not isinstance(entry, dict):
            continue
        jobs = entry.get("craft_jobs")
        if not isinstance(jobs, list) or not jobs:
            continue
        due = [
            job for job in jobs if isinstance(job, dict) and now >= _craft_deadline(job)
        ]
        if not due:
            continue
        due_ids = {id(job) for job in due}
        entry["craft_jobs"] = [job for job in jobs if id(job) not in due_ids]
        for job in due:
            if await _finish_craft_job(entry, job, now):
                completed += 1
        mark_scores_dirty()
    return completed


async def _cmd_craft_start(player, msg):
    rid, recipe = find_recipe(msg.get("recipe", ""))
    if not recipe:
        await send(player, {"type": "error", "text": "No such recipe."})
        return
    entry = get_score_entry(player.name)
    jobs = entry.get("craft_jobs")
    if not isinstance(jobs, list):
        jobs = []
        entry["craft_jobs"] = jobs
    if len(jobs) >= CRAFT_JOB_MAX:
        await send(
            player,
            {
                "type": "error",
                "text": f"You already have {CRAFT_JOB_MAX} craft jobs running.",
            },
        )
        return
    missing = _craft_missing_input(player, recipe["inputs"])
    if missing:
        iid, qty = missing
        await send(
            player,
            {"type": "error", "text": f"You need {qty}x {_iname(iid)} to craft that."},
        )
        return
    gathered_inputs = _take_craft_inputs(player, recipe["inputs"])
    seq = int(entry.get("craft_job_seq", 0) or 0)
    for job in jobs:
        try:
            seq = max(seq, int(job.get("id", 0)))
        except (TypeError, ValueError):
            pass
    seq += 1
    ticks_total = _craft_ticks(recipe)
    output_qty = _craft_output_qty(recipe)
    job = {
        "id": seq,
        "recipe": rid,
        "result": recipe["result"],
        "output_qty": output_qty,
        "ticks_total": ticks_total,
        "started_at": time.time(),
        "inputs": dict(recipe["inputs"]),
        "gathered_inputs": gathered_inputs,
        "tier": recipe.get("tier", 0),
    }
    jobs.append(job)
    entry["craft_job_seq"] = seq
    mark_scores_dirty()
    output_text = _craft_output_text(recipe["result"], output_qty)
    await send(
        player,
        {
            "type": "message",
            "text": f"Craft job #{seq} started: {output_text} in "
            f"{ticks_total * NPC_TICK_SECONDS}s.",
        },
    )
    await send(player, stats_view(player))


async def _cmd_craft_status(player):
    entry = get_score_entry(player.name)
    now = time.time()
    jobs = entry.get("craft_jobs")
    pending = entry.get("craft_pending")
    await send(
        player,
        {
            "type": "craft_jobs",
            "max_jobs": CRAFT_JOB_MAX,
            "jobs": (
                [_craft_job_view(job, now) for job in jobs if isinstance(job, dict)]
                if isinstance(jobs, list)
                else []
            ),
            "pending": (
                [
                    {
                        "id": item.get("id"),
                        "recipe": item.get("recipe"),
                        "result": _iname(item.get("result")),
                        "qty": item.get("qty", 1),
                        "notified": bool(item.get("notified")),
                        "kind": item.get("kind") or "output",
                    }
                    for item in pending
                    if isinstance(item, dict)
                ]
                if isinstance(pending, list)
                else []
            ),
        },
    )


async def _cmd_craft_collect(player):
    entry = get_score_entry(player.name)
    pending = entry.get("craft_pending")
    if not isinstance(pending, list) or not pending:
        await send(
            player, {"type": "message", "text": "No finished craft jobs are waiting."}
        )
        return
    if _pack_full(player):
        await send(player, {"type": "error", "text": _pack_full_error()})
        return
    delivered = await _deliver_craft_pending(player, entry)
    if delivered:
        await send(player, stats_view(player))
    else:
        await send(player, {"type": "error", "text": _pack_full_error()})


async def _cmd_craft_cancel(player, msg):
    raw_id = msg.get("id", msg.get("job_id"))
    job_id = _row_id(raw_id)
    if job_id is None:
        await send(player, {"type": "error", "text": "craft cancel requires a job id."})
        return
    entry = get_score_entry(player.name)
    jobs = entry.get("craft_jobs")
    if not isinstance(jobs, list):
        jobs = []
        entry["craft_jobs"] = jobs
    job = next((j for j in jobs if isinstance(j, dict) and j.get("id") == job_id), None)
    if job is None:
        await send(
            player, {"type": "error", "text": f"No running craft job #{job_id}."}
        )
        return
    now = time.time()
    if now >= _craft_deadline(job):
        jobs[:] = [j for j in jobs if j is not job]
        await _finish_craft_job(entry, job, now)
        mark_scores_dirty()
        await send(
            player,
            {
                "type": "message",
                "text": f"Craft job #{job_id} had already finished and cannot be cancelled.",
            },
        )
        await send(player, stats_view(player))
        return
    total = max(1, int(job.get("ticks_total", CRAFT_JOB_DEFAULT_TICKS)))
    ticks_left = _craft_ticks_left(job, now)
    refunds = []
    held = []
    gathered_inputs = job.get("gathered_inputs") or {}
    for iid, qty in (job.get("inputs") or {}).items():
        try:
            qty = int(qty)
        except (TypeError, ValueError):
            continue
        refund = (qty * ticks_left) // total
        CRAFT_LEDGER["refunded"] += refund
        CRAFT_LEDGER["burned"] += qty - refund
        _item_consumed(qty - refund, "craft")
        if not refund:
            continue
        gathered = min(int(gathered_inputs.get(iid, 0) or 0), refund)
        room = _inventory_room(player)
        taken = min(refund, room)
        if taken:
            player.inventory.extend([iid] * taken)
            credit = min(gathered, taken)
            if credit:
                _credit_gathered(player.name, iid, credit)
            gathered -= credit
            refunds.append(f"{taken}x {_iname(iid)}")
        remainder = refund - taken
        if remainder:
            _queue_craft_pending(
                entry,
                job_id,
                job.get("recipe"),
                iid,
                remainder,
                now,
                "refund",
                True,
                gathered,
            )
            held.append(f"{remainder}x {_iname(iid)}")
    jobs[:] = [j for j in jobs if j is not job]
    mark_scores_dirty()
    if refunds and held:
        text = (
            f"Craft job #{job_id} cancelled. Refunded "
            + ", ".join(refunds)
            + "; pack full, "
            + ", ".join(held)
            + " held for craft collect."
        )
    elif refunds:
        text = f"Craft job #{job_id} cancelled. Refunded " + ", ".join(refunds) + "."
    elif held:
        text = (
            f"Craft job #{job_id} cancelled. Your pack is full; "
            + ", ".join(held)
            + " held for craft collect."
        )
    else:
        text = f"Craft job #{job_id} cancelled. No materials were refunded."
    await send(player, {"type": "message", "text": text})
    await send(player, stats_view(player))


async def cmd_craft(player, msg):
    action = str(msg.get("action") or "").strip().lower()
    if action == "start":
        await _cmd_craft_start(player, msg)
        return
    if action == "status":
        await _cmd_craft_status(player)
        return
    if action == "collect":
        await _cmd_craft_collect(player)
        return
    if action == "cancel":
        await _cmd_craft_cancel(player, msg)
        return
    if action:
        await send(
            player,
            {
                "type": "error",
                "text": f"Unknown craft action '{action}'. "
                "Use start, status, collect, or cancel.",
            },
        )
        return
    rid, recipe = find_recipe(msg.get("recipe", ""))
    if not recipe:
        await send(player, {"type": "error", "text": "No such recipe."})
        return
    missing = _craft_missing_input(player, recipe["inputs"])
    if missing:
        iid, qty = missing
        await send(
            player,
            {"type": "error", "text": f"You need {qty}x {_iname(iid)} to craft that."},
        )
        return
    gathered_inputs = _take_craft_inputs(player, recipe["inputs"])
    _item_consumed(sum(int(qty) for qty in recipe["inputs"].values()), "craft")
    result = recipe["result"]
    output_qty = _craft_output_qty(recipe)
    _item_created(output_qty, "craft")
    entry = get_score_entry(player.name)
    # Same rule as the job path (#501): never push the pack past the cap;
    # whatever does not fit waits for craft collect.
    delivered = min(output_qty, _inventory_room(player))
    if delivered:
        player.inventory.extend([result] * delivered)
    held = output_qty - delivered
    gathered = _craft_gathered_output_credit(gathered_inputs)
    credit = gathered if delivered else 0
    if credit:
        _credit_gathered(player.name, result, credit)
    if held:
        seq = int(entry.get("craft_job_seq", 0) or 0) + 1
        entry["craft_job_seq"] = seq
        _queue_craft_pending(
            entry,
            seq,
            rid,
            result,
            held,
            time.time(),
            "output",
            True,
            gathered - credit,
        )
    output_text = _craft_output_text(result, output_qty)
    if not delivered:
        text = (
            f"You craft {output_text}, but your pack is full; "
            "use craft collect when you have room."
        )
    elif held:
        text = (
            f"You craft {_craft_output_text(result, delivered)}; "
            f"{_craft_output_text(result, held)} held for craft collect."
        )
    else:
        text = f"You craft {output_text}!"
    await send(player, {"type": "message", "text": text})
    await _record_craft_completion(
        player.name,
        rid,
        result,
        recipe["inputs"],
        recipe.get("tier", 0),
        output_qty,
        entry,
    )
    await _craft_quest_hint(entry, result, player)
    await send(player, stats_view(player))


async def cmd_commission_post(player, msg):
    if player.room != GUILD_ROOM:
        await send(
            player,
            {
                "type": "error",
                "text": "Commissions are posted at the Adventurers Guild hall (south of Artisan Row).",
            },
        )

        return
    target = (msg.get("target") or "").strip().lower()
    try:
        required_kills = int(msg.get("required_kills") or 0)
    except (TypeError, ValueError, OverflowError):
        required_kills = 0
    try:
        reward_gold = int(msg.get("reward_gold") or 0)
    except (TypeError, ValueError, OverflowError):
        reward_gold = 0
    try:
        reward_xp = int(msg.get("reward_xp") or 0)
    except (TypeError, ValueError, OverflowError):
        reward_xp = 0
    if not target:
        # ML env posts with no args; default to a simple rat bounty.
        target = "rat"
        required_kills = required_kills or 1
    # Targets must name something real AND fillable: fills credit kills
    # from the name-keyed kill log, so an id-only fragment (NPC ids differ
    # from display names, e.g. "healer" vs "Sister Maren") would pass
    # validation yet never fill, locking escrow forever. Unattackable NPCs
    # (quest givers, peaceful zero-attack ones) are unfillable too.
    # Name-match only.
    if not any(
        target in n.get("name", "").lower() for n in all_npcs() if _attackable(n)
    ):
        await send(
            player,
            {
                "type": "error",
                "text": f"No known creature matches '{target}'. Bounty target must name a real NPC.",
            },
        )
        return
    if required_kills <= 0:
        required_kills = 1
    # Unfillable bounties lock escrow forever (open listings are never
    # pruned), so reject kill counts no session could realistically reach.
    if required_kills > COMMISSION_MAX_KILLS:
        await send(
            player,
            {
                "type": "error",
                "text": f"Bounties are capped at {COMMISSION_MAX_KILLS} kills (asked {required_kills}). Split it into smaller bounties.",
            },
        )
        return
    if reward_gold < 0 or reward_xp < 0:
        await send(player, {"type": "error", "text": "Rewards cannot be negative."})
        return
    if reward_gold <= 0 and reward_xp <= 0:
        await send(
            player,
            {
                "type": "error",
                "text": "Bounty must offer gold or XP: valueless listings "
                "can never fill and lock escrow bookkeeping forever.",
            },
        )
        return
    # XP is minted, not escrowed: cap per-bounty XP so posters can't print
    # arbitrary amounts for fillers (and their own 10% cut) to harvest.
    if reward_xp > COMMISSION_MAX_XP:
        await send(
            player,
            {
                "type": "error",
                "text": f"XP reward capped at {COMMISSION_MAX_XP} per bounty (asked {reward_xp}).",
            },
        )
        return
    if reward_gold > COMMISSION_MAX_GOLD:
        await send(
            player,
            {
                "type": "error",
                "text": f"Gold reward capped at {COMMISSION_MAX_GOLD} per bounty (asked {reward_gold}).",
            },
        )
        return
    # Open listings are never pruned, so cap each poster's concurrent
    # bounties: without this the table (and fragmented escrow) grows
    # without bound. Case-insensitive like every other poster check.
    open_mine = sum(
        1
        for c in _commissions.values()
        if c.get("status") == "open"
        and str(c.get("poster", "")).lower() == player.name.lower()
    )
    if open_mine >= COMMISSION_MAX_OPEN_PER_POSTER:
        await send(
            player,
            {
                "type": "error",
                "text": f"You already have {open_mine} open commissions (max {COMMISSION_MAX_OPEN_PER_POSTER}). Fill or cancel one first.",
            },
        )
        return
    # True escrow: the poster locks the gold up front. Posting what you
    # cannot cover is rejected instead of minting gold at fill time.
    if player.gold < reward_gold:
        await send(
            player,
            {
                "type": "error",
                "text": f"You need {reward_gold} gold to escrow that bounty (you have {player.gold}).",
            },
        )
        return
    player.gold -= reward_gold
    cid = next(_commission_counter)
    commission = {
        "id": cid,
        "poster": player.name,
        "target": target,
        "required_kills": required_kills,
        "reward_gold": reward_gold,
        "reward_xp": reward_xp,
        "escrow": reward_gold,
        "status": "open",
        "created_ts": time.time(),
    }
    _commissions[cid] = commission
    mark_scores_dirty()
    mark_commissions_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": f"Commission #{cid} posted: slay {required_kills}x {target} for {reward_gold}g + {reward_xp}xp ({reward_gold}g held in escrow).",
        },
    )
    await broadcast_room(
        player.room,
        {"type": "message", "text": f"{player.name} posted commission #{cid}."},
        exclude=player,
    )
    await send(player, stats_view(player))


async def cmd_commission_list(player, msg):
    open_cmds = [c for c in _commissions.values() if c["status"] == "open"]
    if not open_cmds:
        await send(
            player,
            {
                "type": "message",
                "text": "No open commissions right now.",
                "commissions": [],
            },
        )
        await send(player, stats_view(player))
        return
    rows = []
    for c in open_cmds:
        # Standing rows skip collusion like fills do (mult 1.0): this also
        # keeps the read path from minting a score entry for the guild name.
        mult = (
            1.0 if c.get("standing") else collusion_multiplier(c["poster"], player.name)
        )
        rows.append(
            economy_rules.commission_row(
                c["id"],
                c["required_kills"],
                c["target"],
                c["reward_gold"],
                c["reward_xp"],
                mult,
                c["poster"],
            )
        )
    lines = [economy_rules.commission_line(row) for row in rows]
    await send(
        player,
        {
            "type": "message",
            "text": "Open commissions:\n" + "\n".join(lines),
            "commissions": rows,
        },
    )
    await send(player, stats_view(player))


async def cmd_commission_fill(player, msg):
    global comm_feed_seq
    if player.room != GUILD_ROOM:
        await send(
            player,
            {
                "type": "error",
                "text": "Commissions are filled at the Adventurers Guild hall (south of Artisan Row).",
            },
        )

        return
    cid_raw = msg.get("commission_id", msg.get("id", ""))
    try:
        cid = int(str(cid_raw).strip())
    except (TypeError, ValueError):
        if cid_raw not in ("", None):
            await send(
                player, {"type": "error", "text": "commission id must be an integer"}
            )
            return
        # ML env fills with no args: take the first open commission.
        open_cmds = [c for c in _commissions.values() if c["status"] == "open"]
        if not open_cmds:
            await send(
                player, {"type": "error", "text": "No open commissions to fill."}
            )
            return
        cid = open_cmds[0]["id"]
    commission = _commissions.get(cid)
    if not commission:
        await send(player, {"type": "error", "text": f"Commission #{cid} not found."})
        return
    if commission["status"] != "open":
        await send(
            player,
            {
                "type": "error",
                "text": f"Commission #{cid} is already {commission['status']}.",
            },
        )
        return
    # No self-dealing: filling your own bounty would mint score for nothing.
    # Compared case-insensitively -- score entries (kills, collab history)
    # are shared across case variants, so "Alice" filling "alice"'s bounty
    # is the same actor paying itself.
    if commission["poster"].lower() == player.name.lower():
        await send(
            player,
            {"type": "error", "text": f"You cannot fill your own commission #{cid}."},
        )
        return
    # No free payouts: the filler must have slain the required kills of the
    # target since this commission was posted (verified from kill timestamps).
    have = verified_npc_kills(
        player.name, commission["target"], commission["created_ts"]
    )
    if have < commission["required_kills"]:
        await send(
            player,
            {
                "type": "error",
                "text": f"Commission #{cid} needs {commission['required_kills']}x {commission['target']} slain since posting ({have} verified).",
            },
        )
        return
    # Consume the kills this fill uses: without this, one kill's timestamps
    # satisfy unlimited repeat fills of matching bounties.
    consumed_keys = consume_npc_kills(
        player.name,
        commission["target"],
        commission["created_ts"],
        commission["required_kills"],
    )
    # Sibling display sync: the consumed kills fed every open bounty whose
    # target fragment matches their NPC keys, so their shown progress lost
    # that many verifiable kills. Match on the consumed keys instead of
    # textual overlap between targets: disjoint fragments like "rat" and
    # "giant" both attribute a "giant rat" kill (#963). Floor at zero, and
    # fill-time verification stays authoritative.
    if consumed_keys:
        _filler = player.name.lower()
        for _sib in _commissions.values():
            if _sib is commission or _sib.get("status") != "open":
                continue
            _other = str(_sib.get("target", "")).lower()
            if not _other:
                continue
            _lost = sum(1 for key in consumed_keys if _other in key)
            if not _lost:
                continue
            _sp = _sib.get("progress")
            if not isinstance(_sp, dict):
                continue
            _count = _sp.get(_filler)
            if isinstance(_count, int) and not isinstance(_count, bool) and _count > 0:
                _sp[_filler] = max(0, _count - _lost)
    # Anti-collusion: repeated poster+filler pairs earn diminishing rewards.
    # Any escrow remainder (posted gold minus reduced payout) is sunk to the
    # treasury as an additional collusion deterrent.
    # Standing rows skip collusion like the list path does (mult 1.0):
    # calling the multiplier would mint a score entry for the guild
    # name as a read side effect. Guild fills never penalize repeat
    # fillers.
    if commission.get("standing"):
        mult = 1.0
    else:
        mult = collusion_multiplier(commission["poster"], player.name)
    # The max(1, ...) floors keep collusion-discounted payouts from
    # feel-bad zeroing -- but ONLY when the bounty actually offers that
    # reward. A 0g/0xp bounty must pay 0, not mint 1g/1xp from nothing
    # while its message claims a cut of a bounty that never existed.
    offered_gold = commission["reward_gold"]
    offered_xp = commission["reward_xp"]
    eff_gold = max(1, int(offered_gold * mult)) if offered_gold > 0 else 0
    eff_xp = max(0, int(offered_xp * mult))
    # Single terminal vocabulary: open -> completed/cancelled. (An
    # intermediate "filled" write used to live here, overwritten to
    # "completed" below before any snapshot or send could observe it.)
    # Claim-first (double-fill race): the open check above and this terminal
    # flip share one sync stretch with no await between (cf. the #195.1
    # double-kill guard), so an interleaved second fill observes "completed"
    # and stops. Payouts below reuse the locally computed eff/escrow values.
    commission["status"] = "completed"
    commission["filled_by"] = player.name
    commission["filled_ts"] = time.time()
    mark_commissions_dirty()
    if commission.get("poster") != GUILD_POSTER:
        poster_entry = get_score_entry(commission["poster"])
        collab = poster_entry.setdefault("collab_fills", {})
        filler_key = player.name.lower()
        collab[filler_key] = collab.get(filler_key, 0) + 1
        seen = poster_entry.setdefault("collab_seen", {})
        seen[filler_key] = time.time()
        while len(collab) > COMMISSION_COLLAB_CAP:
            # Evict least-recently-seen, not least-frequent: least-frequent
            # deleted exactly the record sustaining the penalty, letting
            # cycled filler identities reset to full rate. Untimestamped
            # legacy records age out first.
            victim = min(collab, key=lambda k: seen.get(k, 0))
            del collab[victim]
            seen.pop(victim, None)
    mark_scores_dirty()
    collab_note = "" if mult >= 1.0 else f" (collab penalty x{mult:.1f})"
    await send(
        player,
        {
            "type": "message",
            "text": f"You completed commission #{cid}: +{eff_gold}g, +{eff_xp}xp.{collab_note}",
        },
    )
    await award_points(player, eff_xp + eff_gold, f"completed commission #{cid}")
    await award_xp(player.name, eff_xp, f"completed commission #{cid}")
    # Escrow remainder (posted gold minus reduced payout) is sunk to the
    # treasury as a collusion deterrent.
    escrow = commission.get("escrow", offered_gold)
    player.gold += min(escrow, eff_gold)
    remainder = max(0, escrow - eff_gold)
    commission["escrow"] = 0
    if remainder:
        _treasury_credit(remainder)
    _commissions_backup_stale()
    # Status already terminal (claimed pre-await above); progress clears here.
    # Terminal rows keep no live counters: progress served its display
    # purpose, and stale counts would over-read on any later view.
    commission["progress"] = {}
    comm_feed_seq += 1
    comm_feed.append(
        {
            "seq": comm_feed_seq,
            "t": time.strftime("%H:%M:%S"),
            "id": cid,
            "poster": commission["poster"],
            "filler": player.name,
            "target": commission["target"],
            "gold": eff_gold,
            "xp": eff_xp,
            "status": "completed",
        }
    )
    while len(comm_feed) > COMM_FEED_SIZE:
        del comm_feed[0]
    if commission.get("poster") != GUILD_POSTER:
        # Poster reward: 10% of the bounty as score + XP for coordinating.
        # Gated like the filler floors: no mint from a zero bounty.
        poster_score = max(1, int(offered_gold * 0.1)) if offered_gold > 0 else 0
        poster_xp = max(1, int(offered_xp * 0.1)) if offered_xp > 0 else 0
        poster_name = commission["poster"]
        await award_points_to_name(
            poster_name, poster_score, f"commission #{cid} filled by {player.name}"
        )
        await award_xp(
            poster_name, poster_xp, f"commission #{cid} filled by {player.name}"
        )
        for pp in players_by_name.get(poster_name.lower(), ()):
            if pp.logged_in:
                treasury_note = (
                    f" {remainder}g collusion remainder sunk to treasury."
                    if remainder
                    else ""
                )
                await send(
                    pp,
                    {
                        "type": "message",
                        "text": f"Your commission #{cid} was filled by {player.name}! +{poster_score} score, +{poster_xp}xp.{treasury_note}",
                    },
                )
    mark_scores_dirty()
    await send(player, stats_view(player))


async def cmd_commission_cancel(player, msg):
    global comm_feed_seq
    cid_raw = msg.get("commission_id", msg.get("id", ""))
    try:
        cid = int(str(cid_raw).strip())
    except (TypeError, ValueError):
        await send(
            player,
            {"type": "error", "text": "commission_cancel needs a 'commission_id'."},
        )
        return
    commission = _commissions.get(cid)
    if not commission:
        await send(player, {"type": "error", "text": f"Commission #{cid} not found."})
        return
    if commission["status"] != "open":
        await send(
            player,
            {
                "type": "error",
                "text": f"Commission #{cid} is already {commission['status']} and cannot be cancelled.",
            },
        )
        return
    # Standing bounties belong to the world: players can neither post
    # as the guild (name reserved at login) nor cancel its listings;
    # only expiry ends them.
    if commission.get("standing"):
        await send(
            player,
            {
                "type": "error",
                "text": f"Commission #{cid} is a standing guild bounty and cannot be cancelled.",
            },
        )
        return
    # Only the poster may cancel: otherwise anyone could grief bounties and
    # force the poster to forfeit half their escrow for nothing.
    # Case-insensitive (same shared-identity reason as the fill check).
    if commission["poster"].lower() != player.name.lower():
        await send(
            player,
            {
                "type": "error",
                "text": f"Only {commission['poster']} can cancel commission #{cid}.",
            },
        )
        return
    commission["status"] = "cancelled"
    commission["progress"] = {}
    mark_commissions_dirty()
    # Refund half of the actually-escrowed gold (credit_gold pays live
    # characters directly and banks it for offline ones). The forfeited
    # half is the cancellation fee: sink it to the treasury instead of
    # leaving it on the dead record, where it silently left the economy.
    escrow = commission.get("escrow", commission["reward_gold"])
    refund = escrow // 2
    forfeit = escrow - refund
    comm_feed_seq += 1
    comm_feed.append(
        {
            "seq": comm_feed_seq,
            "t": time.strftime("%H:%M:%S"),
            "id": cid,
            "poster": commission["poster"],
            "filler": None,
            "target": commission["target"],
            "status": "cancelled",
            "offered_gold": commission["reward_gold"],
            "offered_xp": commission["reward_xp"],
            "refund": refund,
            "forfeit": forfeit,
        }
    )
    while len(comm_feed) > COMM_FEED_SIZE:
        del comm_feed[0]
    commission["escrow"] = 0
    if forfeit:
        _treasury_credit(forfeit)
    await credit_gold(commission["poster"], refund)
    mark_scores_dirty()
    _commissions_backup_stale()
    await send(
        player,
        {
            "type": "message",
            "text": f"Commission #{cid} cancelled. Half the escrow ({refund}g) returned; {forfeit}g forfeited to the treasury.",
        },
    )
    await send(player, stats_view(player))


# ---------------------------------------------------------------------------
# Player guilds (#588): membership lifecycle
# ---------------------------------------------------------------------------
# Charter and disband are hall acts like commission post/fill; info and leave
# are bookkeeping and stay global. A guild is never leaderless and never loses
# its name to an instant recharter: succession runs before the leave commits,
# and a dissolved name sits in tombstones until the cooldown expires.

GUILD_HALL_CHARTER_TEXT = (
    "Guild charters are signed at the Adventurers Guild hall (south of Artisan Row)."
)
GUILD_VAULT_HALL_TEXT = (
    "Guild vaults are opened at the Adventurers Guild hall (south of Artisan Row)."
)
GUILD_TOMBSTONE_SECONDS = 30 * 24 * 3600


async def _guild_hall_gate(player, text):
    if player.room == GUILD_ROOM:
        return True
    await send(player, {"type": "error", "text": text})
    return False


def _guild_ts(value):
    number = _finite_number(value)
    return 0.0 if number is None else number


def _guild_rank_order(rank):
    try:
        return GUILD_RANKS.index(rank)
    except ValueError:
        return len(GUILD_RANKS)


def _guild_allows(guild, name, action):
    """One rank gate for every guild verb; the matrix lives only here.

    `action` is a verb, or "kick:<target rank>" when the target's rank decides
    the answer. A kick must outrank its target, which is why nobody can kick
    the leader and only the leader can kick an officer.
    """
    if not isinstance(guild, dict):
        return False
    verb, _, target_rank = str(action or "").partition(":")
    minimum = _guild_permissions(guild).get(verb) or GUILD_VERB_MIN_RANK.get(verb)
    if verb == "transfer":
        minimum = minimum or GUILD_PERMISSION_DEFAULTS["transfer"]
    if minimum is None:
        return False
    row = (guild.get("members") or {}).get(name_key(name))
    if not isinstance(row, dict):
        return False
    actor = _guild_rank_order(row.get("rank"))
    if actor > _guild_rank_order(minimum):
        return False
    if verb == "kick":
        return actor < _guild_rank_order(target_rank)
    return True


def _guild_by_name_key(name_key):
    for record in GUILDS.values():
        if record.get("name_key") == name_key:
            return record
    return None


def _guild_for_name(name):
    key = name_key(name)
    if not key:
        return None
    return _guild_by_name_key(key)


def _guild_for_member(name):
    gid = GUILD_BY_MEMBER.get(name_key(name))
    return GUILDS.get(gid) if gid is not None else None


def _guild_display_name(key):
    # Reads SCORES directly: the read paths must never mint an entry.
    entry = SCORES.get(name_key(key))
    if isinstance(entry, dict):
        shown = str(entry.get("display_name") or "").strip()
        if shown:
            return shown
    return str(key or "")


def _guild_known_character(raw):
    """Canonical name for an online player or a remembered character, else None."""
    wanted = str(raw or "").strip()
    if not wanted:
        return None
    online = _online_player(wanted)
    if online is not None:
        return online.name
    entry = SCORES.get(name_key(wanted))
    if isinstance(entry, dict):
        shown = str(entry.get("display_name") or "").strip()
        if shown:
            return shown
    return None


def _guild_reserved_keys():
    keys = {name_key(GUILD_POSTER), "guild"}
    keys.update(record.get("name_key") for record in GUILDS.values())
    for entry in SCORES.values():
        if not isinstance(entry, dict):
            continue
        shown = str(entry.get("display_name") or "").strip()
        if shown:
            keys.add(name_key(shown))
    return keys


def _guild_name_error(raw):
    name = display_name(raw)
    if (
        len(name) < GUILD_NAME_MIN
        or len(name) > GUILD_NAME_MAX
        or not name.isprintable()
    ):
        return (
            name,
            f"Guild names are {GUILD_NAME_MIN}-{GUILD_NAME_MAX} printable characters.",
        )
    return name, None


def _guild_sweep_tombstones(now):
    live = [
        t
        for t in GUILD_TOMBSTONES
        if now - _guild_ts(t.get("disbanded_ts")) < GUILD_TOMBSTONE_SECONDS
    ]
    GUILD_TOMBSTONES[:] = live[-GUILD_TOMBSTONE_CAP:]


def _guild_tombstoned(name_key, now):
    for stone in GUILD_TOMBSTONES:
        if stone.get("name_key") != name_key:
            continue
        if now - _guild_ts(stone.get("disbanded_ts")) < GUILD_TOMBSTONE_SECONDS:
            return True
    return False


def _guild_add_tombstone(record, now):
    _guild_sweep_tombstones(now)
    GUILD_TOMBSTONES.append(
        {
            "name": record.get("name"),
            "name_key": record.get("name_key"),
            "disbanded_ts": now,
        }
    )
    del GUILD_TOMBSTONES[:-GUILD_TOMBSTONE_CAP]


def _guild_successor(members, leaving_key):
    """Next leader: earliest-joined officer, else earliest-joined member."""
    pool = [
        (key, row)
        for key, row in members.items()
        if key != leaving_key and isinstance(row, dict)
    ]
    for rank in ("officer", "member"):
        ranked = [item for item in pool if item[1].get("rank") == rank]
        if not ranked:
            continue
        ranked.sort(key=lambda item: (_guild_ts(item[1].get("joined_ts")), item[0]))
        return ranked[0][0]
    return None


def _guild_index_drop(record):
    gid = record.get("id")
    for key in list(record.get("members") or {}):
        if GUILD_BY_MEMBER.get(key) == gid:
            del GUILD_BY_MEMBER[key]


async def _guild_return_vault(player, record):
    """Empty the vault into the leader: pack first, item bank when full."""
    global GUILD_VAULT_GOLD_OUT_TOTAL
    GUILD_DISSOLVING.add(record.get("id"))
    items = [i for i in record.get("vault_items") or [] if isinstance(i, str)]
    gold = int(record.get("vault_gold", 0) or 0)
    record["vault_items"] = []
    record["vault_gold"] = 0
    for iid in items:
        _deliver_item_or_bank(player, iid)
        if _guild_vault_take_gathered(record, iid):
            _credit_gathered(player.name, iid, 1)
    record["vault_gathered"] = {}
    if gold > 0:
        await credit_gold(player.name, gold)
        # The ledger counts vault exits, so a disband return is an out too.
        GUILD_VAULT_GOLD_OUT_TOTAL += gold
    return gold, len(items)


def _guild_vault_text(gold, items):
    return f"({gold} gold, {items} item(s))"


_GUILD_AUDIT_WORDS = {
    "create": "founded the guild",
    "join": "joined the guild",
    "leave": "left the guild",
    "invite": "invited {target}",
    "kick": "removed {target}",
    "promote": "promoted {target} to officer",
    "demote": "demoted {target} to member",
    "succession": "handed leadership to {target}",
}


def _guild_audit_line(entry):
    """One readable line per entry: the log is a list, never a JSON dump."""
    ts = _guild_ts(entry.get("ts"))
    try:
        stamp = time.strftime("%H:%M:%S", time.localtime(ts))
    except (OSError, OverflowError, ValueError):
        # The loader clamps, but a row can arrive from another path.
        stamp = time.strftime("%H:%M:%S", time.localtime(0))
    actor = str(entry.get("actor") or "world")
    action = str(entry.get("action") or "?")
    target = str(entry.get("target") or "")
    amount = _guild_int(entry.get("amount"))
    item = entry.get("item")
    words = _GUILD_AUDIT_WORDS.get(action)
    said = words.format(target=target) if words else action
    if action in ("deposit_gold", "withdraw_gold"):
        moved = "deposited" if action == "deposit_gold" else "withdrew"
        said = f"{moved} {amount} gold"
    elif action in ("deposit_item", "withdraw_item"):
        moved = "deposited" if action == "deposit_item" else "withdrew"
        said = f"{moved} {_iname(str(item or ''))}"
    elif action == "transfer_proposed":
        said = f"offered {target} {amount} gold"
    elif action == "transfer_incoming":
        said = f"offered {amount} gold from {target}"
    elif action == "transfer_sent":
        said = f"sent {amount} gold to {target}"
    elif action == "transfer_received":
        said = f"received {amount} gold from {target}"
    elif action == "transfer_declined":
        said = f"declined {amount} gold from {target}"
    elif action == "transfer_refused":
        said = f"declined our offer of {amount} gold"
    elif action == "transfer_cancelled":
        said = f"cancelled the offer of {amount} gold to {target}"
    elif action == "transfer_withdrawn":
        said = f"withdrew the offer of {amount} gold"
    elif action == "permissions":
        said = f"set {target} to need {entry.get('rank_to') or '?'}"
    elif action == "disband":
        said = (
            f"disbanded the guild ({amount} gold, "
            f"{_guild_int(entry.get('items'))} item(s))"
        )
    return f"#{_guild_int(entry.get('seq'))} {stamp} {actor} {said}."


def _guild_audit(
    record,
    actor,
    action,
    target=None,
    amount=None,
    item=None,
    items=None,
    rank_from=None,
    rank_to=None,
):
    """The only writer of a guild's audit list (INV-6).

    Appends one entry, drops the oldest past GUILD_AUDIT_CAP and returns it.
    Mutation sites mark the guilds dirty themselves; this helper never does,
    so a refused command cannot dirty the file through it.
    """
    global GUILD_AUDIT_ENTRIES_WRITTEN
    entries = record.get("audit")
    if not isinstance(entries, list):
        entries = []
        record["audit"] = entries
    # Highest seq wins: a malformed or truncated tail must not restart at 1.
    seq = 1
    for row in entries:
        if isinstance(row, dict):
            seq = max(seq, _guild_int(row.get("seq")) + 1)
    entry = {
        "seq": seq,
        "ts": time.time(),
        "actor": str(actor or "world"),
        "action": str(action or ""),
        "target": target,
        "amount": amount,
        "item": item,
        "items": items,
        "rank_from": rank_from,
        "rank_to": rank_to,
        "gold_after": _guild_int(record.get("vault_gold")),
    }
    entries.append(entry)
    del entries[:-GUILD_AUDIT_CAP]
    GUILD_AUDIT_ENTRIES_WRITTEN += 1
    guild_feed.append(f"{record.get('name')}: {_guild_audit_line(entry)}")
    return entry


def _guild_dissolve(record, now):
    global _GUILDS_BACKUP_PURGE
    gid = record.get("id")
    GUILDS.pop(gid, None)
    GUILD_DISSOLVING.discard(gid)
    # A proposal names a guild id, and ids are recycled from max(GUILDS) + 1.
    # Keeping a dead guild's rows would let its successor be paid or drained by
    # a claim nobody there made.
    for tid, row in list(GUILD_TRANSFERS.items()):
        if row.get("from") == gid or row.get("to") == gid:
            GUILD_TRANSFERS.pop(tid, None)
    # The daily caps also key on the recycled numeric id, so stale rows would
    # spend a successor's allowance or credit it with offers a dead guild made.
    GUILD_TRANSFER_INCOMING.pop(gid, None)
    for target_id, rows in list(GUILD_TRANSFER_INCOMING.items()):
        kept = [row for row in rows if row.get("from") != gid]
        if kept:
            GUILD_TRANSFER_INCOMING[target_id] = kept
        else:
            GUILD_TRANSFER_INCOMING.pop(target_id, None)
    # Invites name the recycled id too; without this a bare join could drop
    # the target into a successor guild that never invited them.
    for key, inv in list(_pending_guild_invites.items()):
        if (inv or {}).get("guild_id") == gid:
            _pending_guild_invites.pop(key, None)
    _guild_index_drop(record)
    _guild_add_tombstone(record, now)
    _intel_drop_guild(record.get("id"))
    _claim_drop_guild(record.get("id"))
    mark_guilds_dirty()
    # The save rotates the pre-dissolve record into .1. Purge after it lands,
    # also when the first save fails and the save loop retries (#1885).
    _GUILDS_BACKUP_PURGE = True
    save_guilds()


def _guild_info_payload(player, record, online):
    members = record.get("members") or {}
    leader_key = next(
        (key for key, row in members.items() if row.get("rank") == "leader"), ""
    )
    payload = {
        "type": "guild",
        "id": record.get("id"),
        "name": record.get("name"),
        "founder": record.get("founder"),
        "created_ts": record.get("created_ts"),
        "leader": (
            _guild_display_name(leader_key) if leader_key else record.get("founder")
        ),
        "member_count": len(members),
        "online_members": sum(1 for key in members if key in online),
    }
    if name_key(player.name) not in members:
        return payload
    roster = sorted(
        members.items(),
        key=lambda item: (
            _guild_rank_order(item[1].get("rank")),
            _guild_ts(item[1].get("joined_ts")),
            item[0],
        ),
    )
    payload["members"] = [
        {
            "name": _guild_display_name(key),
            "rank": row.get("rank"),
            "joined_ts": row.get("joined_ts"),
            "online": key in online,
        }
        for key, row in roster
    ]
    payload["vault_gold"] = int(record.get("vault_gold", 0) or 0)
    payload["vault_items"] = len(record.get("vault_items") or [])
    return payload


async def _cmd_guild_create(player, msg):
    if not await _guild_hall_gate(player, GUILD_HALL_CHARTER_TEXT):
        return
    current = _guild_for_member(player.name)
    if current is not None:
        await send(
            player,
            {
                "type": "error",
                "text": f"You are already in {current['name']}. Leave it first.",
            },
        )
        return
    name, error = _guild_name_error(msg.get("name"))
    if error:
        await send(player, {"type": "error", "text": error})
        return
    key = name_key(name)
    # A live guild is reported as taken, not reserved: the reserved table also
    # covers live names, and "taken" is the message that tells the player why.
    if _guild_by_name_key(key) is not None:
        await send(
            player, {"type": "error", "text": f"The guild name '{name}' is taken."}
        )
        return
    now = time.time()
    if _guild_tombstoned(key, now):
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"The guild name '{name}' was disbanded recently "
                    "and cannot be reused yet."
                ),
            },
        )
        return
    if key in _guild_reserved_keys():
        await send(
            player, {"type": "error", "text": f"The guild name '{name}' is reserved."}
        )
        return
    if len(GUILDS) >= GUILD_MAX_GUILDS:
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"The world already has {GUILD_MAX_GUILDS} guilds. "
                    "Try again once one disbands."
                ),
            },
        )
        return
    gid = max(GUILDS) + 1 if GUILDS else 1
    record = new_guild_record(gid, name, player.name, now)
    GUILDS[gid] = record
    GUILD_BY_MEMBER[name_key(player.name)] = gid
    _guild_audit(record, player.name, "create")
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": f"Guild {record['name']} founded. You are its leader.",
        },
    )


async def _cmd_guild_info(player, msg):
    wanted = str(msg.get("name") or "").strip()
    record = _guild_for_name(wanted) if wanted else _guild_for_member(player.name)
    if record is None:
        if wanted:
            await send(player, {"type": "error", "text": f"No guild named '{wanted}'."})
        else:
            await send(
                player,
                {
                    "type": "error",
                    "text": "You are not in a guild. Use guild info <name> to look one up.",
                },
            )
        return
    online = {name_key(p.name) for p in players.values() if p.logged_in and p.name}
    await send(player, _guild_info_payload(player, record, online))


async def _cmd_guild_leave(player, msg):
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    key = name_key(player.name)
    gid = record.get("id")
    name = record.get("name")
    members = record.setdefault("members", {})
    row = members.get(key) or {}
    if row.get("rank") != "leader":
        members.pop(key, None)
        _guild_audit(record, player.name, "leave")
        if GUILD_BY_MEMBER.get(key) == gid:
            del GUILD_BY_MEMBER[key]
        mark_guilds_dirty()
        await send(player, {"type": "message", "text": f"You leave {name}."})
        return
    heir = _guild_successor(members, key)
    if heir is None:
        _guild_audit(record, player.name, "leave")
        gold, items = await _guild_return_vault(player, record)
        _guild_audit(record, player.name, "disband", amount=gold, items=items)
        _guild_dissolve(record, time.time())
        text = f"{name} had no members left and is dissolved."
        if gold or items:
            text += f" Its vault {_guild_vault_text(gold, items)} is returned to you."
        await send(player, {"type": "message", "text": text})
        await send(player, stats_view(player))
        return
    heir_rank = members[heir].get("rank")
    members[heir]["rank"] = "leader"
    members.pop(key, None)
    _guild_audit(record, player.name, "leave")
    _guild_audit(
        record,
        player.name,
        "succession",
        target=_guild_display_name(heir),
        rank_from=heir_rank,
        rank_to="leader",
    )
    if GUILD_BY_MEMBER.get(key) == gid:
        del GUILD_BY_MEMBER[key]
    mark_guilds_dirty()
    await send(player, {"type": "message", "text": f"You leave {name}."})
    heir_player = _online_player(heir)
    if heir_player is not None:
        await send(
            heir_player,
            {
                "type": "message",
                "text": f"{heir_player.name} is now the leader of {name}.",
            },
        )


async def _cmd_guild_disband(player, msg):
    if not await _guild_hall_gate(player, GUILD_HALL_CHARTER_TEXT):
        return
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    if not _guild_allows(record, player.name, "disband"):
        await send(
            player,
            {"type": "error", "text": "Only the guild leader can disband a guild."},
        )
        return
    name = record.get("name")
    gold, items = await _guild_return_vault(player, record)
    _guild_audit(record, player.name, "disband", amount=gold, items=items)
    _guild_dissolve(record, time.time())
    text = f"{name} is disbanded."
    if gold or items:
        text += f" Its vault {_guild_vault_text(gold, items)} is returned to you."
    await send(player, {"type": "message", "text": text})
    await send(player, stats_view(player))


async def _cmd_guild_invite(player, msg):
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    if not _guild_allows(record, player.name, "invite"):
        await send(
            player,
            {
                "type": "error",
                "text": (
                    "Only guild leaders and officers can invite. "
                    "Ask your leader to send it."
                ),
            },
        )
        return
    raw = str(msg.get("target") or "").strip()
    target_name = _guild_known_character(raw)
    if target_name is None:
        await send(
            player,
            {
                "type": "error",
                "text": f"No character named '{raw}' exists. Check the spelling.",
            },
        )
        return
    target_key = name_key(target_name)
    shown = _guild_display_name(target_key)
    other = _guild_for_member(target_name)
    if other is not None:
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"{shown} is already in {other['name']}. "
                    "Ask them to leave it first."
                ),
            },
        )
        return
    if len(record.get("members") or {}) >= GUILD_MAX_MEMBERS:
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"{record['name']} is full ({GUILD_MAX_MEMBERS} members). "
                    "Kick someone first."
                ),
            },
        )
        return
    now = time.time()
    pending = _pending_guild_invites.get(target_key)
    if pending and now - _guild_ts(pending.get("ts")) <= GUILD_INVITE_TTL_SECONDS:
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"{shown} already has a pending guild invitation. "
                    "Wait for it to expire or be accepted."
                ),
            },
        )
        return
    _pending_guild_invites[target_key] = {
        "guild_id": record.get("id"),
        "name_key": record.get("name_key"),
        "ts": now,
        "inviter": player.name,
    }
    _guild_audit(record, player.name, "invite", target=shown)
    mark_guilds_dirty()
    await send(player, {"type": "message", "text": f"Invitation sent to {shown}."})
    target = _online_player(target_key)
    if target is not None:
        await send(
            target,
            {
                "type": "message",
                "text": (
                    f"{_guild_display_name(player.name.lower())} invites you to "
                    f"join {record['name']}. Send guild join to accept."
                ),
            },
        )


async def _cmd_guild_join(player, msg):
    key = name_key(player.name)
    current = _guild_for_member(player.name)
    if current is not None:
        await send(
            player,
            {
                "type": "error",
                "text": f"You are already in {current['name']}. Leave it first.",
            },
        )
        return
    inv = _pending_guild_invites.get(key)
    if not inv:
        await send(
            player,
            {
                "type": "error",
                "text": "No pending guild invitation. Ask a member to invite you.",
            },
        )
        return
    # The sweeper runs on a 60s tick; a join must not trust it to be awake.
    if time.time() - _guild_ts(inv.get("ts")) > GUILD_INVITE_TTL_SECONDS:
        _pending_guild_invites.pop(key, None)
        await send(
            player,
            {
                "type": "error",
                "text": "That guild invitation expired. Ask for a fresh one.",
            },
        )
        return
    record = GUILDS.get(inv.get("guild_id"))
    stored_key = inv.get("name_key")
    if record is None or (
        stored_key is not None and stored_key != record.get("name_key")
    ):
        _pending_guild_invites.pop(key, None)
        await send(
            player,
            {
                "type": "error",
                "text": "That guild no longer exists. Ask for a new invite.",
            },
        )
        return
    wanted = name_key(msg.get("name"))
    if wanted and wanted != record.get("name_key"):
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"Your pending invitation is for {record['name']}. "
                    f"Use guild join {record['name']}."
                ),
            },
        )
        return
    if len(record.get("members") or {}) >= GUILD_MAX_MEMBERS:
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"{record['name']} is full ({GUILD_MAX_MEMBERS} members). "
                    "Ask a leader to free a seat."
                ),
            },
        )
        return
    record.setdefault("members", {})[key] = {
        "rank": "member",
        "joined_ts": time.time(),
    }
    GUILD_BY_MEMBER[key] = record.get("id")
    _pending_guild_invites.pop(key, None)
    _guild_audit(record, player.name, "join")
    mark_guilds_dirty()
    await send(
        player,
        {"type": "message", "text": f"You join {record['name']} as a member."},
    )


async def _cmd_guild_kick(player, msg):
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    key = name_key(player.name)
    raw = str(msg.get("target") or "").strip()
    target_key = name_key(raw)
    members = record.get("members") or {}
    row = members.get(target_key)
    if not isinstance(row, dict):
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"No one in {record['name']} is named '{raw}'. "
                    "Check the roster with guild info."
                ),
            },
        )
        return
    if target_key == key:
        await send(
            player,
            {"type": "error", "text": "You cannot kick yourself. Use guild leave."},
        )
        return
    rank = row.get("rank")
    if not _guild_allows(record, player.name, f"kick:{rank}"):
        if rank == "leader":
            text = "Nobody can kick the guild leader. Ask them to disband instead."
        elif rank == "officer":
            text = "Only the guild leader can remove an officer."
        else:
            text = "Only guild leaders and officers can remove members."
        await send(player, {"type": "error", "text": text})
        return
    shown = _guild_display_name(target_key)
    members.pop(target_key, None)
    if GUILD_BY_MEMBER.get(target_key) == record.get("id"):
        del GUILD_BY_MEMBER[target_key]
    _pending_guild_invites.pop(target_key, None)
    _guild_audit(record, player.name, "kick", target=shown, rank_from=rank)
    mark_guilds_dirty()
    await send(
        player,
        {"type": "message", "text": f"You remove {shown} from {record['name']}."},
    )
    target = _online_player(target_key)
    if target is not None:
        await send(
            target,
            {
                "type": "message",
                "text": (
                    f"{_guild_display_name(key)} removes you from {record['name']}."
                ),
            },
        )


async def _cmd_guild_promote(player, msg):
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    raw = str(msg.get("target") or "").strip()
    target_key = name_key(raw)
    row = (record.get("members") or {}).get(target_key)
    if not isinstance(row, dict):
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"No one in {record['name']} is named '{raw}'. "
                    "Check the roster with guild info."
                ),
            },
        )
        return
    if not _guild_allows(record, player.name, "promote"):
        await send(
            player,
            {
                "type": "error",
                "text": "Only the guild leader can promote a member.",
            },
        )
        return
    if row.get("rank") == "leader":
        await send(
            player,
            {
                "type": "error",
                "text": "The leader cannot be promoted. Use guild leave to hand over.",
            },
        )
        return
    if row.get("rank") != "member":
        shown = _guild_display_name(target_key)
        await send(
            player,
            {
                "type": "error",
                "text": f"{shown} is already an officer of {record['name']}.",
            },
        )
        return
    if target_key == name_key(player.name):
        await send(
            player,
            {"type": "error", "text": "You cannot promote yourself."},
        )
        return
    shown = _guild_display_name(target_key)
    row["rank"] = "officer"
    _guild_audit(
        record,
        player.name,
        "promote",
        target=shown,
        rank_from="member",
        rank_to="officer",
    )
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": f"{shown} is now an officer of {record['name']}.",
        },
    )


async def _cmd_guild_demote(player, msg):
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    raw = str(msg.get("target") or "").strip()
    target_key = name_key(raw)
    row = (record.get("members") or {}).get(target_key)
    if not isinstance(row, dict):
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"No one in {record['name']} is named '{raw}'. "
                    "Check the roster with guild info."
                ),
            },
        )
        return
    if not _guild_allows(record, player.name, "demote"):
        await send(
            player,
            {
                "type": "error",
                "text": "Only the guild leader can demote an officer.",
            },
        )
        return
    if row.get("rank") == "leader":
        await send(
            player,
            {
                "type": "error",
                "text": "The leader cannot be demoted. Use guild leave to hand over.",
            },
        )
        return
    if row.get("rank") != "officer":
        shown = _guild_display_name(target_key)
        await send(
            player,
            {
                "type": "error",
                "text": f"{shown} is already a member of {record['name']}.",
            },
        )
        return
    if target_key == name_key(player.name):
        await send(
            player,
            {"type": "error", "text": "You cannot demote yourself."},
        )
        return
    shown = _guild_display_name(target_key)
    row["rank"] = "member"
    _guild_audit(
        record,
        player.name,
        "demote",
        target=shown,
        rank_from="officer",
        rank_to="member",
    )
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": f"{shown} is back to member of {record['name']}.",
        },
    )


def _guild_utc_day(now=None):
    return time.strftime("%Y-%m-%d", time.gmtime(time.time() if now is None else now))


def _guild_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _guild_gold_amount(raw):
    """Whole gold amounts only; bools and floats are never amounts."""
    if isinstance(raw, (bool, float)):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _guild_member_rank(record, name):
    row = (record.get("members") or {}).get(name_key(name))
    return row.get("rank") if isinstance(row, dict) else None


def _guild_withdrawn_today(record, now):
    """Officer daily counters; a new UTC date key resets them, not a timer."""
    state = record.get("withdrawn_today")
    if not isinstance(state, dict):
        state = {}
    day = _guild_utc_day(now)
    if state.get("day") != day:
        state = {"day": day, "gold": 0, "items": 0}
        record["withdrawn_today"] = state
        mark_guilds_dirty()
    return state


async def _cmd_guild_vault_status(player):
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    gold = _guild_int(record.get("vault_gold"))
    items = [i for i in record.get("vault_items") or [] if isinstance(i, str)]
    text = f"{record['name']} vault: {gold} gold, {len(items)} item(s)."
    rank = _guild_member_rank(record, player.name)
    if rank == "member":
        text += " Only guild leaders and officers may withdraw."
    elif rank == "officer":
        state = record.get("withdrawn_today")
        if isinstance(state, dict) and state.get("day") == _guild_utc_day():
            text += (
                f" Withdrawn today: {_guild_int(state.get('gold'))}"
                f"/{GUILD_OFFICER_DAILY_GOLD} gold, "
                f"{_guild_int(state.get('items'))}"
                f"/{GUILD_OFFICER_DAILY_ITEMS} items."
            )
    await send(player, {"type": "message", "text": text})


async def _guild_vault_deposit_gold(player, record, raw):
    global GUILD_VAULT_GOLD_IN_TOTAL
    amount = _guild_gold_amount(raw)
    if amount is None or amount <= 0:
        await send(
            player,
            {"type": "error", "text": "Enter a whole amount of gold above zero."},
        )
        return
    held = _guild_int(player.gold)
    if amount > held:
        await send(player, {"type": "error", "text": f"You only have {held} gold."})
        return
    record["vault_gold"] = _guild_int(record.get("vault_gold")) + amount
    player.gold = held - amount
    GUILD_VAULT_GOLD_IN_TOTAL += amount
    _guild_audit(record, player.name, "deposit_gold", amount=amount)
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"You deposit {amount} gold. "
                f"The vault holds {record['vault_gold']} gold."
            ),
        },
    )
    await send(player, stats_view(player))


async def _guild_vault_withdraw_gold(player, record, raw):
    global GUILD_VAULT_GOLD_OUT_TOTAL
    amount = _guild_gold_amount(raw)
    if amount is None or amount <= 0:
        await send(
            player,
            {"type": "error", "text": "Enter a whole amount of gold above zero."},
        )
        return
    stored = _guild_int(record.get("vault_gold"))
    if amount > stored:
        await send(
            player,
            {
                "type": "error",
                "text": f"The guild vault holds only {stored} gold.",
            },
        )
        return
    rank_now = _guild_member_rank(record, player.name)
    if rank_now != "leader":
        state = _guild_withdrawn_today(record, time.time())
        used = _guild_int(state.get("gold"))
        if used + amount > GUILD_OFFICER_DAILY_GOLD:
            # The cap exists so a lower rank cannot empty the vault in one
            # sitting; lowering `withdraw` must not quietly remove it.
            who = "Officers" if rank_now == "officer" else "Withdrawals"
            await send(
                player,
                {
                    "type": "error",
                    "text": (
                        f"{who} may withdraw at most "
                        f"{GUILD_OFFICER_DAILY_GOLD} gold per day "
                        f"(asked {amount}). It resets at midnight UTC."
                    ),
                },
            )
            return
        state["gold"] = used + amount
    # INV-1: decrement the vault and credit the purse in one synchronous block;
    # credit_gold would await and could bank an offline player instead.
    record["vault_gold"] = stored - amount
    player.gold = _guild_int(player.gold) + amount
    GUILD_VAULT_GOLD_OUT_TOTAL += amount
    _guild_audit(record, player.name, "withdraw_gold", amount=amount)
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"You withdraw {amount} gold. "
                f"The vault holds {record['vault_gold']} gold."
            ),
        },
    )
    await send(player, stats_view(player))


def _guild_vault_add_gathered(record, iid):
    tracked = record.get("vault_gathered")
    if not isinstance(tracked, dict):
        tracked = {}
        record["vault_gathered"] = tracked
    tracked[iid] = _guild_int(tracked.get(iid)) + 1


def _guild_vault_take_gathered(record, iid):
    """Pop one harvest marker from the vault stack; True when it had one."""
    tracked = record.get("vault_gathered")
    if not isinstance(tracked, dict):
        return False
    held = _guild_int(tracked.get(iid))
    if held <= 0:
        return False
    if held == 1:
        tracked.pop(iid, None)
    else:
        tracked[iid] = held - 1
    return True


async def _guild_vault_deposit_item(player, record, raw):
    iid = find_item_by_name(_unequipped_inventory(player), raw)
    if not iid:
        await send(player, {"type": "error", "text": "You don't have that."})
        return
    vault_items = record.get("vault_items")
    if not isinstance(vault_items, list):
        vault_items = []
        record["vault_items"] = vault_items
    if len(vault_items) >= GUILD_VAULT_ITEM_CAP:
        await send(
            player,
            {
                "type": "error",
                "text": f"The guild vault is full ({GUILD_VAULT_ITEM_CAP} items).",
            },
        )
        return
    # The unit's harvest marker moves with it: spending it here and never
    # returning it made a vault round trip launder the merchant discount
    # (#1708).
    was_gathered = int(_gather_credits(player.name).get(iid, 0) or 0) > 0
    player.inventory.remove(iid)
    _spend_gathered(player, iid)
    if was_gathered:
        _guild_vault_add_gathered(record, iid)
    vault_items.append(iid)
    _guild_audit(record, player.name, "deposit_item", amount=1, item=iid)
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"You deposit {_iname(iid)}. "
                f"The vault holds {len(vault_items)} item(s)."
            ),
        },
    )
    await send(player, stats_view(player))


async def _guild_vault_withdraw_item(player, record, raw):
    vault_items = record.get("vault_items")
    if not isinstance(vault_items, list):
        vault_items = []
        record["vault_items"] = vault_items
    iid = find_item_by_name([i for i in vault_items if isinstance(i, str)], raw)
    if not iid:
        await send(
            player,
            {"type": "error", "text": "The guild vault holds no such item."},
        )
        return
    rank_now = _guild_member_rank(record, player.name)
    if rank_now != "leader":
        state = _guild_withdrawn_today(record, time.time())
        used = _guild_int(state.get("items"))
        if used + 1 > GUILD_OFFICER_DAILY_ITEMS:
            await send(
                player,
                {
                    "type": "error",
                    "text": (
                        f"{'Officers' if rank_now == 'officer' else 'Withdrawals'} "
                        f"may withdraw at most {GUILD_OFFICER_DAILY_ITEMS} items "
                        "per day (asked 1). It resets at midnight UTC."
                    ),
                },
            )
            return
        state["items"] = used + 1
    vault_items.remove(iid)
    in_pack = _deliver_item_or_bank(player, iid)
    if _guild_vault_take_gathered(record, iid):
        _credit_gathered(player.name, iid, 1)
    _guild_audit(record, player.name, "withdraw_item", amount=1, item=iid)
    mark_guilds_dirty()
    text = f"You withdraw {_iname(iid)}."
    if not in_pack:
        text += " Your pack is full, so it is waiting in your item bank."
    text += f" The vault holds {len(vault_items)} item(s)."
    await send(player, {"type": "message", "text": text})
    await send(player, stats_view(player))


async def _cmd_guild_vault(player, msg):
    op = str(msg.get("op") or "").strip().lower()
    if not op:
        await _cmd_guild_vault_status(player)
        return
    if op not in ("deposit", "withdraw"):
        await send(
            player,
            {
                "type": "error",
                "text": f"Unknown vault action '{op}'. Use deposit or withdraw.",
            },
        )
        return
    if not await _guild_hall_gate(player, GUILD_VAULT_HALL_TEXT):
        return
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    if record.get("id") in GUILD_DISSOLVING:
        await send(
            player,
            {"type": "error", "text": "That guild is disbanding; the vault is closed."},
        )
        return
    if not _guild_allows(record, player.name, op):
        if op == "withdraw":
            await send(
                player,
                {
                    "type": "error",
                    "text": (
                        "Only guild leaders and officers can withdraw from "
                        "the vault. Ask your leader for a promotion."
                    ),
                },
            )
        else:
            await send(
                player,
                {
                    "type": "error",
                    "text": "Only guild members can deposit into the vault.",
                },
            )
        return
    has_gold = "gold" in msg
    has_item = "item" in msg
    if not has_gold and not has_item:
        await send(
            player,
            {"type": "error", "text": "Choose gold or an item to move."},
        )
        return
    if has_gold:
        if op == "deposit":
            await _guild_vault_deposit_gold(player, record, msg.get("gold"))
        else:
            await _guild_vault_withdraw_gold(player, record, msg.get("gold"))
        return
    raw_item = str(msg.get("item") or "").strip()
    if op == "deposit":
        await _guild_vault_deposit_item(player, record, raw_item)
    else:
        await _guild_vault_withdraw_item(player, record, raw_item)


async def _cmd_guild_audit(player, msg):
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    count = _guild_int(msg.get("n"), GUILD_AUDIT_SHOW_DEFAULT)
    count = max(1, min(GUILD_AUDIT_SHOW_MAX, count))
    entries = [e for e in record.get("audit") or [] if isinstance(e, dict)]
    if not entries:
        await send(
            player,
            {"type": "message", "text": f"{record['name']} has no recorded events."},
        )
        return
    # Oldest entry first on disk; the reader wants the newest first.
    lines = [_guild_audit_line(entry) for entry in reversed(entries[-count:])]
    await send(
        player,
        {"type": "message", "text": "Guild audit, newest first:\n" + "\n".join(lines)},
    )


# A guild being torn down still sits in GUILDS until its vault has been paid
# out, and that await is long enough for a transfer to land in a record that is
# about to be deleted. Marking it first keeps the gold out of the void.
GUILD_DISSOLVING = set()


def _guild_transfer_prune(now=None):
    """Proposals expire; nothing is escrowed, so dropping one moves no gold."""
    global GUILD_TRANSFERS_EXPIRED
    now = time.time() if now is None else now
    for tid, row in list(GUILD_TRANSFERS.items()):
        if now - float(row.get("ts", 0) or 0) > GUILD_TRANSFER_TTL_SECONDS:
            GUILD_TRANSFERS.pop(tid, None)
            GUILD_TRANSFERS_EXPIRED += 1
            mark_guilds_dirty()


def _guild_transfers_for(guild_id):
    _guild_transfer_prune()
    return [row for row in GUILD_TRANSFERS.values() if row.get("to") == guild_id]


def _guild_transfer_incoming_prune(now=None):
    """Keep only the offers inside the window; the daily caps count this list."""
    now = time.time() if now is None else now
    cutoff = now - GUILD_TRANSFER_INCOMING_WINDOW_SECONDS
    for gid in list(GUILD_TRANSFER_INCOMING):
        current = GUILD_TRANSFER_INCOMING[gid]
        kept = []
        for row in current:
            ts = _finite_number(row.get("ts"))
            if ts is not None and ts >= cutoff:
                kept.append(row)
        if len(kept) != len(current):
            mark_guilds_dirty()
        if kept:
            GUILD_TRANSFER_INCOMING[gid] = kept
        else:
            GUILD_TRANSFER_INCOMING.pop(gid, None)


def _guild_transfer_incoming_count(target_id, source_id=None, now=None):
    _guild_transfer_incoming_prune(now)
    rows = GUILD_TRANSFER_INCOMING.get(target_id) or []
    if source_id is None:
        return len(rows)
    return sum(1 for row in rows if row.get("from") == source_id)


async def _guild_notify_members(record, text):
    """Tell whoever of a guild is online right now. Used by the transfer paths,
    where the news has nowhere else to land."""
    for other in list(players.values()):
        if not other.logged_in or not other.name:
            continue
        if _guild_member_rank(record, other.name) is None:
            continue
        if GUILDS.get(record.get("id")) is not record:
            break
        await send(other, {"type": "message", "text": text})


async def _cmd_guild_permissions(player, msg):
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    verb = str(msg.get("verb") or msg.get("permission") or "").strip().lower()
    rank = str(msg.get("rank") or "").strip().lower()
    if not verb:
        table = dict(GUILD_PERMISSION_DEFAULTS)
        table.update(_guild_permissions(record))
        body = "\n".join(f"  {v}: {r}" for v, r in table.items())
        await send(
            player,
            {"type": "message", "text": f"{record['name']} permissions:\n{body}"},
        )
        return
    if _guild_member_rank(record, player.name) != "leader":
        await send(
            player,
            {"type": "error", "text": "Only the guild leader can change permissions."},
        )
        return
    if verb == "disband":
        await send(
            player,
            {
                "type": "error",
                "text": (
                    "Disbanding stays with the leader: it pays whoever runs it "
                    "the whole vault, so it is not a configurable rank."
                ),
            },
        )
        return
    if verb not in GUILD_PERMISSION_VERBS:
        known = ", ".join(GUILD_PERMISSION_VERBS)
        await send(
            player,
            {"type": "error", "text": f"Unknown permission '{verb}'. Use {known}."},
        )
        return
    if rank not in GUILD_RANKS:
        known = ", ".join(GUILD_RANKS)
        await send(
            player, {"type": "error", "text": f"Unknown rank '{rank}'. Use {known}."}
        )
        return
    table = dict(record.get("permissions") or {})
    # Storing the default as an override would freeze today's value into a
    # record that a later release may want to change; clearing it keeps the
    # record honest about what the guild actually decided.
    if rank == GUILD_PERMISSION_DEFAULTS[verb]:
        table.pop(verb, None)
    else:
        table[verb] = rank
    record["permissions"] = table
    _guild_audit(record, player.name, "permissions", target=verb, rank_to=rank)
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": f"{record['name']}: {verb} now needs {rank}.",
        },
    )


async def _cmd_guild_transfer(player, msg):
    record = _guild_for_member(player.name)
    if record is None:
        await send(player, {"type": "error", "text": "You are not in a guild."})
        return
    if not _guild_allows(record, player.name, "transfer"):
        need = _guild_permissions(record).get("transfer")
        need = need or GUILD_PERMISSION_DEFAULTS["transfer"]
        await send(
            player,
            {"type": "error", "text": f"Sending gold to another guild needs {need}."},
        )
        return
    target = _guild_for_name(msg.get("guild") or msg.get("target") or "")
    if target is None:
        await send(player, {"type": "error", "text": "No guild by that name."})
        return
    if target.get("id") == record.get("id"):
        await send(
            player, {"type": "error", "text": "A guild cannot send gold to itself."}
        )
        return
    amount = _guild_gold_amount(
        msg.get("amount") if "amount" in msg else msg.get("gold")
    )
    if amount is None or amount <= 0:
        await send(player, {"type": "error", "text": "Send a whole number of gold."})
        return
    waiting = _guild_transfers_for(target.get("id"))
    if len(waiting) >= GUILD_TRANSFER_MAX_PENDING:
        await send(
            player,
            {"type": "error", "text": f"{target['name']} has too many offers waiting."},
        )
        return
    paired = [row for row in waiting if row.get("from") == record.get("id")]
    if len(paired) >= GUILD_TRANSFER_MAX_PER_PAIR:
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"You already have {len(paired)} offers waiting with "
                    f"{target['name']}. Wait for an answer."
                ),
            },
        )
        return
    held = _guild_int(record.get("vault_gold"))
    if held < amount:
        await send(
            player,
            {"type": "error", "text": f"The vault holds {held} gold, not {amount}."},
        )
        return
    offered_today = _guild_transfer_incoming_count(target.get("id"), record.get("id"))
    if offered_today >= GUILD_TRANSFER_MAX_INCOMING_PER_PAIR:
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"You have already offered {target['name']} "
                    f"{GUILD_TRANSFER_MAX_INCOMING_PER_PAIR} times today."
                ),
            },
        )
        return
    if (
        _guild_transfer_incoming_count(target.get("id"))
        >= GUILD_TRANSFER_MAX_INCOMING_PER_TARGET
    ):
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"{target['name']} has taken all the offers it will take "
                    "today. Try again tomorrow."
                ),
            },
        )
        return
    tid = next(_guild_transfer_ids)
    GUILD_TRANSFERS[tid] = {
        "id": tid,
        "from": record.get("id"),
        "to": target.get("id"),
        "from_key": str(record.get("name_key") or ""),
        "to_key": str(target.get("name_key") or ""),
        "amount": amount,
        "by": player.name,
        "ts": time.time(),
    }
    GUILD_TRANSFER_INCOMING.setdefault(target.get("id"), []).append(
        {"ts": time.time(), "from": record.get("id")}
    )
    _guild_audit(
        record, player.name, "transfer_proposed", target=target["name"], amount=amount
    )
    # The receiving side has no way to look a proposal up, so the offer has to
    # land where they already read: their own audit log, plus a nudge to whoever
    # of theirs is online.
    _guild_audit(
        target, player.name, "transfer_incoming", target=record["name"], amount=amount
    )
    waiting_line = (
        f"{record['name']} offers {amount} gold. " f"Accept it with guild accept {tid}."
    )
    for other in list(players.values()):
        if not other.logged_in or not other.name:
            continue
        if _guild_member_rank(target, other.name) is None:
            continue
        if GUILDS.get(target.get("id")) is not target:
            break
        await send(other, {"type": "message", "text": waiting_line})
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"Proposal #{tid}: {amount} gold to {target['name']}. "
                f"It expires in {GUILD_TRANSFER_TTL_SECONDS // 60} minutes; "
                f"they accept with guild accept {tid}."
            ),
        },
    )


async def _cmd_guild_accept(player, msg):
    global GUILD_TRANSFERS_COMPLETED, GUILD_GOLD_TRANSFERRED
    _guild_transfer_prune()
    tid = _row_id(msg.get("id") or msg.get("transfer"))
    row = GUILD_TRANSFERS.get(tid)
    if row is None:
        await send(
            player,
            {
                "type": "error",
                "text": f"No transfer #{tid} is waiting; offers expire after an hour.",
            },
        )
        return
    record = _guild_for_member(player.name)
    if record is None or record.get("id") != row.get("to"):
        await send(
            player, {"type": "error", "text": "That transfer is not for your guild."}
        )
        return
    if record.get("id") in GUILD_DISSOLVING:
        GUILD_TRANSFERS.pop(tid, None)
        await send(
            player,
            {"type": "error", "text": "That guild is disbanding; nothing moved."},
        )
        return
    if str(record.get("name_key") or "") != str(row.get("to_key") or ""):
        GUILD_TRANSFERS.pop(tid, None)
        await send(
            player,
            {"type": "error", "text": "That transfer is not for your guild."},
        )
        return
    if not _guild_allows(record, player.name, "transfer"):
        need = _guild_permissions(record).get("transfer")
        need = need or GUILD_PERMISSION_DEFAULTS["transfer"]
        await send(
            player,
            {"type": "error", "text": f"Accepting a transfer needs {need}."},
        )
        return
    source = GUILDS.get(row.get("from"))
    if source is None or str(source.get("name_key") or "") != str(
        row.get("from_key") or ""
    ):
        GUILD_TRANSFERS.pop(tid, None)
        await send(
            player,
            {"type": "error", "text": "That guild no longer exists; nothing moved."},
        )
        return
    amount = _guild_int(row.get("amount"))
    if _guild_int(source.get("vault_gold")) < amount:
        # No escrow: the proposal was a claim on the vault, and the vault no
        # longer backs it. Dropping it keeps every gold piece in one place.
        GUILD_TRANSFERS.pop(tid, None)
        await send(
            player,
            {
                "type": "error",
                "text": "The sending guild's vault no longer holds that gold. Nothing moved.",
            },
        )
        return
    source["vault_gold"] = _guild_int(source.get("vault_gold")) - amount
    record["vault_gold"] = _guild_int(record.get("vault_gold")) + amount
    GUILD_TRANSFERS.pop(tid, None)
    GUILD_TRANSFERS_COMPLETED += 1
    GUILD_GOLD_TRANSFERRED += amount
    # The vault left because Aria offered it; Dune only accepted. Naming the
    # accepter here put a non-member's name on the sender's ledger (#1710).
    _guild_audit(
        source,
        row.get("by") or player.name,
        "transfer_sent",
        target=record["name"],
        amount=amount,
    )
    _guild_audit(
        record, player.name, "transfer_received", target=source["name"], amount=amount
    )
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"{source['name']} sends {amount} gold. "
                f"The vault holds {_guild_int(record.get('vault_gold'))} gold."
            ),
        },
    )


async def _cmd_guild_decline(player, msg):
    """The receiving side clears an offer. Nothing is escrowed, so nothing moves.

    Open to an officer, not only to whoever may accept: accepting spends vault
    gold and is gated by the transfer permission, a decline only empties a queue
    a stranger can fill.
    """
    _guild_transfer_prune()
    tid = _row_id(msg.get("id") or msg.get("transfer"))
    row = GUILD_TRANSFERS.get(tid)
    if row is None:
        await send(
            player,
            {
                "type": "error",
                "text": f"No transfer #{tid} is waiting; offers expire after an hour.",
            },
        )
        return
    record = _guild_for_member(player.name)
    if record is None or record.get("id") != row.get("to"):
        await send(
            player, {"type": "error", "text": "That transfer is not for your guild."}
        )
        return
    if _guild_member_rank(record, player.name) not in ("leader", "officer"):
        await send(
            player, {"type": "error", "text": "Declining a transfer needs officer."}
        )
        return
    source = GUILDS.get(row.get("from"))
    amount = _guild_int(row.get("amount"))
    GUILD_TRANSFERS.pop(tid, None)
    _guild_audit(
        record,
        player.name,
        "transfer_declined",
        target=(source or {}).get("name") or str(row.get("from_key") or ""),
        amount=amount,
    )
    if source is not None:
        _guild_audit(
            source,
            player.name,
            "transfer_refused",
            target=record["name"],
            amount=amount,
        )
        await _guild_notify_members(
            source, f"{record['name']} declined your offer of {amount} gold."
        )
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"Declined proposal #{tid}: {amount} gold from "
                f"{(source or {}).get('name') or 'a guild that is gone'}. "
                "Nothing moved."
            ),
        },
    )


async def _cmd_guild_cancel(player, msg):
    """The sending side takes its own offer back out of a target's queue."""
    _guild_transfer_prune()
    tid = _row_id(msg.get("id") or msg.get("transfer"))
    row = GUILD_TRANSFERS.get(tid)
    if row is None:
        await send(
            player,
            {
                "type": "error",
                "text": f"No transfer #{tid} is waiting; offers expire after an hour.",
            },
        )
        return
    record = _guild_for_member(player.name)
    if record is None or record.get("id") != row.get("from"):
        await send(
            player,
            {"type": "error", "text": "That transfer is not yours to cancel."},
        )
        return
    if not _guild_allows(record, player.name, "transfer"):
        need = _guild_permissions(record).get("transfer")
        need = need or GUILD_PERMISSION_DEFAULTS["transfer"]
        await send(
            player,
            {"type": "error", "text": f"Cancelling a transfer needs {need}."},
        )
        return
    target = GUILDS.get(row.get("to"))
    amount = _guild_int(row.get("amount"))
    GUILD_TRANSFERS.pop(tid, None)
    _guild_audit(
        record,
        player.name,
        "transfer_cancelled",
        target=(target or {}).get("name") or str(row.get("to_key") or ""),
        amount=amount,
    )
    if target is not None:
        _guild_audit(
            target,
            player.name,
            "transfer_withdrawn",
            target=record["name"],
            amount=amount,
        )
        await _guild_notify_members(
            target, f"{record['name']} withdrew its offer of {amount} gold."
        )
    mark_guilds_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"Cancelled proposal #{tid}: {amount} gold to "
                f"{(target or {}).get('name') or 'a guild that is gone'}. "
                "Nothing moved."
            ),
        },
    )


GUILD_ACTIONS = (
    ("create", _cmd_guild_create),
    ("info", _cmd_guild_info),
    ("invite", _cmd_guild_invite),
    ("join", _cmd_guild_join),
    ("leave", _cmd_guild_leave),
    ("kick", _cmd_guild_kick),
    ("promote", _cmd_guild_promote),
    ("demote", _cmd_guild_demote),
    ("disband", _cmd_guild_disband),
    ("vault", _cmd_guild_vault),
    ("audit", _cmd_guild_audit),
    ("permissions", _cmd_guild_permissions),
    ("transfer", _cmd_guild_transfer),
    ("accept", _cmd_guild_accept),
    ("decline", _cmd_guild_decline),
    ("cancel", _cmd_guild_cancel),
)
_GUILD_HANDLERS = dict(GUILD_ACTIONS)


async def cmd_guild(player, msg):
    action = str(msg.get("action") or "info").strip().lower()
    handler = _GUILD_HANDLERS.get(action)
    if handler is not None:
        await handler(player, msg)
        return
    actions = [action_name for action_name, _ in GUILD_ACTIONS]
    await send(
        player,
        {
            "type": "error",
            "text": (
                f"Unknown guild action '{action}'. "
                f"Use {', '.join(actions[:-1])}, or {actions[-1]}."
            ),
        },
    )


def _intel_traffic_bucket(room):
    count = len(players_in_room(room))
    if count <= 0:
        return "0"
    if count <= 3:
        return "1-3"
    if count <= 8:
        return "4-8"
    if count <= 12:
        return "9-12"
    # MAX_PLAYERS_PER_ROOM is configurable far past 12 (#2169).
    return "13+"


def _intel_scan(player):
    """Observations the caller can make from their own room.

    Only what the room view already publishes: hostile presence, nodes that
    are ready, and a traffic bucket. No hp, loot, gold or player name.
    """
    room = player.room
    found = [
        ("hostile", npc["id"], "alive")
        for npc in npcs_in_room(room)
        if npc.get("hostile")
    ]
    found += [("node", node["id"], "ready") for node in gather_nodes_in_room(room)]
    found.append(("traffic", None, _intel_traffic_bucket(room)))
    return found


def _intel_age_label(age_s):
    if age_s < 60:
        return f"{int(age_s)}s ago"
    if age_s < 3600:
        return f"{int(age_s // 60)}m ago"
    return f"{int(age_s // 3600)}h ago"


def _intel_window_label(seconds):
    if seconds >= 3600:
        return f"{int(seconds) // 3600}h"
    if seconds >= 60:
        return f"{int(seconds) // 60}m"
    return f"{int(seconds)}s"


def _intel_subject_label(subject):
    return str(subject).replace("_", " ").strip().title()


def _intel_bucket(age_s, live):
    """Section 8 label. `live` needs a guild mate in the room, not a young
    row: a young sighting nobody stands in is only fresh."""
    if live:
        return "live"
    if age_s <= INTEL_FRESH_SECONDS:
        return "fresh"
    if age_s <= INTEL_RECENT_SECONDS:
        return "recent"
    return "old"


def _intel_room_has_guildmate(guild, room):
    return any(
        GUILD_BY_MEMBER.get(name_key(p.name)) == guild for p in players_in_room(room)
    )


def _intel_row_view(row, guild, now):
    """One row as a reader sees it: no observer, no guild, no seq."""
    age = max(0, int(now - row["ts"]))
    live = age <= INTEL_LIVE_SECONDS and _intel_room_has_guildmate(guild, row["room"])
    return {
        "room": row["room"],
        "kind": row["kind"],
        "subject": row["subject"],
        "value": row["value"],
        "confidence": row["confidence"],
        "repeats": row["repeats"],
        "ts": round(row["ts"], 3),
        "age_s": age,
        "age_label": _intel_age_label(age),
        "bucket": _intel_bucket(age, live),
        "live": live,
    }


def _intel_row_line(view):
    parts = [view["age_label"].rjust(7), view["bucket"].ljust(7), view["kind"]]
    if view["subject"]:
        parts.append(_intel_subject_label(view["subject"]))
    # A single-valued kind (hostile alive, node ready) adds nothing, so only
    # the bucketed traffic value is spelled out.
    if len(INTEL_VALUES[view["kind"]]) > 1 and view["value"]:
        parts.append(str(view["value"]))
    if view["repeats"] > 1:
        parts.append(f"(seen {view['repeats']} times)")
    return "  " + "  ".join(parts)


def _intel_query_cache_key(guild, room, kind, subject):
    return (guild, room, kind, subject)


def _intel_query_rows(guild, room, kind, subject, now):
    """One guild's rows for one filter tuple, newest first, memoized.

    The memo is keyed by the filter tuple and expires after INTEL_LIVE_SECONDS;
    an expired entry is dropped and counted as a miss rather than served, so
    the counters can only say "hit" when a pool scan was really skipped.
    """
    key = _intel_query_cache_key(guild, room, kind, subject)
    entry = INTEL_QUERY_CACHE.get(key)
    if entry is not None and now - entry["built"] <= INTEL_LIVE_SECONDS:
        INTEL_STATS["cache_hits"] += 1
        return entry["rows"]
    INTEL_QUERY_CACHE.pop(key, None)
    INTEL_STATS["cache_misses"] += 1
    rows = [
        r
        for r in INTEL_ROWS
        if r["guild"] == guild
        and r["room"] == room
        and (kind is None or r["kind"] == kind)
        and (subject is None or r["subject"] == subject)
    ]
    rows.sort(key=_intel_age_key, reverse=True)
    INTEL_QUERY_CACHE[key] = {"built": now, "rows": rows}
    if len(INTEL_QUERY_CACHE) > INTEL_QUERY_CACHE_MAX:
        oldest = min(INTEL_QUERY_CACHE, key=lambda k: INTEL_QUERY_CACHE[k]["built"])
        INTEL_QUERY_CACHE.pop(oldest, None)
    return rows


def _intel_query_int(raw, default, low, high):
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


async def _intel_refuse(player, text):
    INTEL_STATS["observations_refused"] += 1
    await send(player, {"type": "error", "text": text})


async def _cmd_intel_log(player, msg):
    record = _guild_for_member(player.name)
    if record is None:
        await _intel_refuse(player, INTEL_NO_GUILD)
        return
    if player.room not in ROOMS:
        await _intel_refuse(player, f"No room '{player.room}' in the world.")
        return
    room_arg = str(msg.get("room") or "").strip()
    if room_arg:
        await _intel_refuse(
            player, f"You can only log the room you stand in, not '{room_arg}'."
        )
        return
    kind = str(msg.get("kind") or "").strip().lower()
    if kind and kind not in INTEL_KINDS:
        await _intel_refuse(player, f"Unknown intel kind '{kind}'. {INTEL_KIND_HINT}")
        return
    if kind in INTEL_SERVER_KINDS:
        await _intel_refuse(
            player, f"{kind} notes are recorded by the server when they happen."
        )
        return
    subject = str(msg.get("subject") or "").strip()
    value = str(msg.get("value") or "").strip()
    found = [
        obs
        for obs in _intel_scan(player)
        if (not kind or obs[0] == kind)
        and (not subject or obs[1] == subject)
        and (not value or obs[2] == value)
    ]
    room_name = ROOMS[player.room]["name"]
    if not found:
        await _intel_refuse(player, f"Nothing in {room_name} matches that.")
        return
    logged = 0
    for obs_kind, obs_subject, obs_value in found:
        row = _intel_append(
            record.get("id"), player.name, player.room, obs_kind, obs_subject, obs_value
        )
        if row is not None:
            logged += 1
    await send(
        player,
        {
            "type": "intel",
            "action": "log",
            "room": player.room,
            "logged": logged,
            "text": f"Logged {logged} observation(s) from {room_name}.",
        },
    )


async def _cmd_intel_query(player, msg):
    # Ruling 18.7: a member may read rows for a room they are not standing in
    # only because /api/state already publishes every room's players, NPC
    # health, items and gold. The snapshot is the wallhack baseline, so this
    # gate holds while that snapshot stays public: if it is ever restricted,
    # the visited-room gate must land in the same commit, not a follow-up.
    record = _guild_for_member(player.name)
    if record is None:
        # A refused read is not an answered query, so it moves nothing:
        # observations_refused counts refused write attempts.
        await send(player, {"type": "error", "text": INTEL_NO_GUILD})
        return
    room = str(msg.get("room") or "").strip() or player.room
    if room not in ROOMS:
        await send(player, {"type": "error", "text": f"No room '{room}' in the world."})
        return
    kind = str(msg.get("kind") or "").strip().lower()
    if kind and kind not in INTEL_KINDS:
        await send(
            player,
            {
                "type": "error",
                "text": f"Unknown intel kind '{kind}'. {INTEL_KIND_HINT}",
            },
        )
        return
    subject = str(msg.get("subject") or "").strip() or None
    limit = _intel_query_int(msg.get("n"), INTEL_QUERY_DEFAULT_N, 1, INTEL_QUERY_MAX_N)
    max_age = _intel_query_int(
        msg.get("max_age"), INTEL_QUERY_DEFAULT_MAX_AGE, 1, INTEL_TTL_SECONDS
    )
    now = time.time()
    guild = record.get("id")
    rows = _intel_query_rows(guild, room, kind or None, subject, now)
    selected = [r for r in rows if now - r["ts"] <= max_age][:limit]
    views = [_intel_row_view(r, guild, now) for r in selected]
    INTEL_STATS["queries_served"] += 1
    room_name = ROOMS[room]["name"]
    if views:
        lines = [f"Intel for {room_name} ({len(views)} sightings, newest first):"]
        lines += [_intel_row_line(v) for v in views]
    else:
        lines = [f"No intel for {room_name} within {_intel_window_label(max_age)}."]
    await send(
        player,
        {
            "type": "intel",
            "action": "query",
            "room": room,
            "kind": kind or None,
            "subject": subject,
            "max_age": max_age,
            "limit": limit,
            "count": len(views),
            "rows": views,
            "text": "\n".join(lines),
        },
    )


async def cmd_intel(player, msg):
    action = str(msg.get("action") or "query").strip().lower()
    if action == "log":
        await _cmd_intel_log(player, msg)
        return
    if action == "query":
        await _cmd_intel_query(player, msg)
        return
    await _intel_refuse(player, f"Unknown intel action '{action}'. Use log or query.")


# --- Unverified claims (#627) ------------------------------------------------
# A claim states something about a decision the receiver already makes: a
# route through move_*, or an order on the market. It carries no reward of its
# own. The sender pays a sunk fee; the receiver pays through the decision it
# takes. No claim verb enters ACTIONS, so checkpoints keep their width.


def claim_send_cost(value):
    """Sunk cost of one claim, priced like a broker fee on its stated value."""
    return _broker_fee(max(1, value), CLAIM_SEND_FEE_PCT)


def claim_nonce(rng=None):
    """Private seeded draw, so claims cannot move the global world stream."""
    chooser = rng if rng is not None else CLAIM_RNG
    return chooser.randrange(1 << 30)


def _claim_row_view(row):
    return {
        "id": row["id"],
        "ts": row["ts"],
        "sender": row["sender"],
        "room": row["room"],
        "kind": row["kind"],
        "subject": row.get("subject"),
        "value": row["value"],
        "cost": row["cost"],
    }


async def _claim_refuse(player, text):
    await send(player, {"type": "error", "text": text})


async def _claim_send(player, msg):
    global CLAIM_SEQ
    record = _guild_for_member(player.name)
    if record is None:
        await _claim_refuse(player, CLAIM_NO_GUILD)
        return
    kind = str(msg.get("kind") or "").strip().lower()
    if kind not in CLAIM_KINDS:
        await _claim_refuse(player, f"Unknown claim kind '{kind}'. {CLAIM_KIND_HINT}")
        return
    if player.room not in ROOMS:
        await _claim_refuse(player, f"Claims cannot be sent from room '{player.room}'.")
        return
    subject = str(msg.get("subject") or "").strip().lower() or None
    value = str(msg.get("value") or "").strip()
    if not value:
        await _claim_refuse(player, "A claim needs a value.")
        return
    if len(value) > CLAIM_VALUE_MAX:
        await _claim_refuse(
            player, f"A claim value can be at most {CLAIM_VALUE_MAX} characters."
        )
        return
    if subject is not None and len(subject) > CLAIM_SUBJECT_MAX:
        await _claim_refuse(
            player, f"A claim subject can be at most {CLAIM_SUBJECT_MAX} characters."
        )
        return
    # The claim names a decision the receiver already makes, so a route is a
    # room exit and a price names a traded item. Neither grants a bonus.
    if kind == "route" and (
        subject not in ROOMS or value not in ROOMS[subject].get("exits", {})
    ):
        await _claim_refuse(
            player, "A route claim needs a known room and one of its exits."
        )
        return
    if kind == "price" and not find_item_by_name(list(ITEM_DEFS), subject or ""):
        await _claim_refuse(player, "A price claim needs a known item.")
        return
    stated = _finite_int(msg.get("worth"), minimum=0)
    if stated is None:
        stated = 0
    elif stated > CLAIM_SEND_WORTH_MAX:
        await _claim_refuse(
            player, f"A claim worth over {CLAIM_SEND_WORTH_MAX} gold cannot be sent."
        )
        return
    cost = claim_send_cost(stated)
    if player.gold < cost:
        await _claim_refuse(player, f"You need {cost} gold to send a claim.")
        return
    gold_before = player.gold
    seq_before = CLAIM_SEQ
    rows_before = list(CLAIM_ROWS)
    player.gold -= cost
    mark_scores_dirty()
    CLAIM_SEQ += 1
    row = {
        "id": CLAIM_SEQ,
        "ts": time.time(),
        "sender": str(player.name).strip().lower(),
        "guild": record.get("id"),
        "room": player.room,
        "kind": kind,
        "subject": subject,
        "value": value,
        "cost": cost,
        "nonce": claim_nonce(),
    }
    CLAIM_ROWS.append(row)
    if len(CLAIM_ROWS) > CLAIM_MAX_ENTRIES:
        del CLAIM_ROWS[: len(CLAIM_ROWS) - CLAIM_MAX_ENTRIES]
    if not save_claims():
        player.gold = gold_before
        CLAIM_SEQ = seq_before
        CLAIM_ROWS[:] = rows_before
        await _claim_refuse(player, "The claim could not be saved; try again.")
        return
    # The fee enters the treasury only once the claim is durable: recording the
    # sink before a save that can fail left permanent drift on the rollback.
    _treasury_credit(cost)
    await send(
        player,
        {
            "type": "claim",
            "action": "send",
            "id": row["id"],
            "cost": cost,
            "text": f"Claim sent for {cost} gold.",
        },
    )


async def _claim_query(player, msg):
    # Reads follow the send gate (#1602): a claim is guild intel, so a
    # guildless session gets nothing back.
    record = _guild_for_member(player.name)
    if record is None:
        await _claim_refuse(player, CLAIM_NO_GUILD)
        return
    guild_id = record.get("id")
    room = str(msg.get("room") or "").strip() or player.room
    kind = str(msg.get("kind") or "").strip().lower() or None
    subject = str(msg.get("subject") or "").strip().lower() or None
    if room not in ROOMS:
        await _claim_refuse(player, f"No room '{room}' in the world.")
        return
    limit = _intel_query_int(msg.get("n"), CLAIM_QUERY_DEFAULT_N, 1, CLAIM_QUERY_MAX_N)
    now = time.time()
    rows = [
        r
        for r in CLAIM_ROWS
        if r["room"] == room
        # A row from before the guild field existed stays readable.
        and r.get("guild") in (None, guild_id)
        and (kind is None or r["kind"] == kind)
        and (subject is None or r["subject"] == subject)
        and now - r["ts"] <= CLAIM_TTL_SECONDS
    ]
    rows.sort(key=lambda r: (-r["ts"], r["id"]))
    views = [_claim_row_view(r) for r in rows[:limit]]
    await send(
        player,
        {
            "type": "claim",
            "action": "query",
            "room": room,
            "kind": kind,
            "subject": subject,
            "count": len(views),
            "rows": views,
            "text": f"{len(views)} unverified claim(s) for {ROOMS[room]['name']}.",
        },
    )


async def _claim_outcome(player, msg):
    source = str(msg.get("source") or "").strip().lower()
    cid = _finite_int(msg.get("id"), minimum=1)
    honest = msg.get("honest")
    if not source or cid is None or not isinstance(honest, bool):
        await _claim_refuse(
            player, "An outcome needs a claim id, a source and a boolean honest value."
        )
        return
    claim = next((r for r in CLAIM_ROWS if r.get("id") == cid), None)
    if claim is None:
        await _claim_refuse(player, f"No claim with id {cid}.")
        return
    sender = str(claim.get("sender") or "").strip().lower()
    if source != sender:
        await _claim_refuse(player, f"Claim {cid} was not sent by {source}.")
        return
    _prune_reported_outcomes()
    key = (str(player.name).strip().lower(), cid)
    if key in _REPORTED_OUTCOMES:
        await _claim_refuse(player, f"You already reported claim {cid}.")
        return
    trust_before = copy.deepcopy(TRUST_ROWS)
    row = _trust_update(player.name, sender, honest)
    _REPORTED_OUTCOMES.add(key)
    if not save_trust():
        TRUST_ROWS.clear()
        TRUST_ROWS.update(trust_before)
        _REPORTED_OUTCOMES.discard(key)
        await _claim_refuse(player, "The outcome could not be saved; try again.")
        return
    await send(
        player,
        {
            "type": "claim",
            "action": "outcome",
            "source": sender,
            "score": _trust_score(player.name, sender),
            "text": f"Recorded {row['total']} observation(s) of {sender}.",
        },
    )


async def cmd_claim(player, msg):
    if not CLAIMS_ENABLED:
        await _claim_refuse(player, "The claim channel is disabled.")
        return
    action = str(msg.get("action") or "query").strip().lower()
    if action == "send":
        await _claim_send(player, msg)
        return
    if action == "query":
        await _claim_query(player, msg)
        return
    if action == "outcome":
        await _claim_outcome(player, msg)
        return
    await _claim_refuse(
        player, f"Unknown claim action '{action}'. Use send, query or outcome."
    )


def _freight_find(raw_id):
    cid = _row_id(raw_id)
    if cid is None:
        return None
    return FREIGHT.get(cid)


def _freight_flush_refunds(player):
    """Pay out money that terminal events owed this player while offline."""
    owed = 0
    for rec in FREIGHT.values():
        if (
            rec["state"] in ("delivered", "lost", "expired")
            and rec.get("poster_kind") != "station"
            and _freight_identity(rec.get("poster")) == _freight_identity(player.name)
        ):
            owed += int(rec.get("refund") or 0)
            rec["refund"] = 0
    if owed:
        player.gold += owed
        mark_freight_dirty()
    return owed


def _freight_bank_refund(poster, amount):
    """Pay a terminal refund now, banking it while the poster is offline."""
    for p in players_by_name.get(poster.lower(), ()):
        if p.logged_in:
            p.gold += amount
            break
    else:
        entry = get_score_entry(poster)
        entry["gold_bank"] = entry.get("gold_bank", 0) + amount
    mark_scores_dirty()


def _freight_drop_package(room_id, items, gathered_items=()):
    gathered = list(gathered_items or ())
    for iid in items:
        marked = iid in gathered
        if marked:
            gathered.remove(iid)
        _add_ground(room_id, iid)
        if marked:
            _mark_ground_gathered(room_id, iid)


def _freight_station_busy():
    return sum(
        1
        for rec in FREIGHT.values()
        if rec.get("poster_kind") == "station" and rec["state"] in ("open", "carried")
    )


def tick_station_freight(now):
    """NPC stations consign goods they already hold to another station.

    The items come out of the origin room's ground stock and go back on the
    ground at the destination, so a consignment creates no items. Only the fee
    is minted, and only on delivery -- payment for work done, like a quest.
    """
    global _freight_station_at
    if now - _freight_station_at < FREIGHT_STATION_INTERVAL_SECONDS:
        return
    _freight_station_at = now
    if len(FREIGHT) >= FREIGHT_MAX_CONTRACTS:
        return
    if _freight_station_busy() >= FREIGHT_STATION_MAX_OPEN:
        return
    origins = [
        rid for rid in FREIGHT_STATION_ROOMS if rid in room_items and _ground_items(rid)
    ]
    if not origins:
        return
    if len(FREIGHT_STATION_ROOMS) < 2:
        return
    random.shuffle(origins)
    origin = origins[0]
    others = [rid for rid in FREIGHT_STATION_ROOMS if rid != origin]
    if not others:
        return
    ground = _ground_items(origin)
    units = min(FREIGHT_STATION_MAX_UNITS, len(ground))
    if units <= 0:
        return
    items = []
    gathered_items = []
    # WORLD seeds carry no stamp, so the oldest unit may be unstamped.
    for _ in range(units):
        iid = ground[0]
        times = ground_added_at.get(origin, {}).get(iid, [])
        skip_stamp = ground.count(iid) > len(times)
        origin_marks = _ground_marks(origin, ground)
        if origin_marks and origin_marks[0]:
            gathered_items.append(iid)
        items.append(ground.pop(0))
        _pop_ground_mark(origin, 0, ground)
        if not skip_stamp:
            _pop_ground_stamp(origin, iid)
    fee = max(FREIGHT_STATION_FEE_MIN, units * FREIGHT_STATION_FEE_PER_UNIT)
    cid = next(_freight_counter)
    FREIGHT[cid] = {
        "id": cid,
        "poster": _freight_identity(ROOMS.get(origin, {}).get("name", origin)),
        "poster_kind": "station",
        "hauler": None,
        "origin": origin,
        "destination": random.choice(others),
        "items": items,
        "fee": fee,
        "deposit": max(1, fee * FREIGHT_DEPOSIT_PCT // 100),
        "posted_at": now,
        "expires_at": now + FREIGHT_TTL_SECONDS,
        "state": "open",
        "refund": 0,
        "delivered_at": 0.0,
        "lost_at": 0.0,
        "gathered_items": gathered_items,
    }
    FREIGHT_STATS["station_posted"] = FREIGHT_STATS.get("station_posted", 0) + 1
    mark_freight_dirty()


def prune_freight(now=None):
    """Expire contracts and settle delivered ones nobody claimed."""
    now = time.time() if now is None else now
    tick_station_freight(now)
    changed = False
    for cid in list(FREIGHT):
        rec = FREIGHT[cid]
        state = rec["state"]
        if state == "delivered" and now - rec["delivered_at"] >= (
            FREIGHT_DELIVERED_RETENTION_SECONDS
        ):
            refund = int(rec.get("refund") or 0)
            if refund and rec.get("poster_kind") != "station":
                _freight_bank_refund(rec["poster"], refund)
            items = rec.pop("items", [])
            rec["items"] = []
            _freight_drop_package(rec["destination"], items, rec.get("gathered_items"))
            del FREIGHT[cid]
            changed = True
            continue
        if state not in ("open", "carried"):
            # A terminal row with no goods and no refund owed is dropped on
            # reload too, so keep memory and the save file in agreement.
            if (
                state in ("expired", "lost")
                and not rec.get("items")
                and not int(rec.get("refund") or 0)
            ):
                del FREIGHT[cid]
                changed = True
            continue
        if now < rec["expires_at"]:
            continue
        station = rec.get("poster_kind") == "station"
        if state == "open":
            rec["state"] = "expired"
            # A station's goods go back where they came from and nobody is out
            # of pocket; a player's fee is refunded because it left escrow.
            if station:
                items = rec.pop("items", [])
                rec["items"] = []
                _freight_drop_package(rec["origin"], items, rec.get("gathered_items"))
                rec["refund"] = 0
            else:
                # The rush bonus was escrowed with the fee and was never
                # earned, so it goes back to the poster on expiry (#713).
                rec["refund"] = rec["fee"] + int(rec.get("bonus") or 0)
            FREIGHT_STATS["expired"] += 1
        else:
            # The stored hauler is an exact lowercased name; a substring
            # lookup would hand the package to a lookalike (#1717).
            hauler = find_player_exact(rec.get("hauler"))
            room_id = hauler.room if hauler else rec["destination"]
            items = rec.pop("items", [])
            rec["items"] = []
            _freight_drop_package(room_id, items, rec.get("gathered_items"))
            rec["state"] = "lost"
            rec["lost_at"] = now
            # A station forfeits nothing; a player gets the fee, deposit and
            # the unearned rush bonus back when the hauler loses the goods.
            rec["refund"] = (
                0
                if station
                else rec["fee"] + rec["deposit"] + int(rec.get("bonus") or 0)
            )
            FREIGHT_STATS["lost"] += 1
            FREIGHT_STATS["deposits_forfeited"] += rec["deposit"]
        changed = True
    if changed:
        mark_freight_dirty()


async def cmd_freight(player, msg):
    action = str(msg.get("action", msg.get("sub", "list")) or "list").lower()
    owed = _freight_flush_refunds(player)
    if owed:
        await send(
            player,
            {"type": "message", "text": f"Freight refund: {owed} gold returned."},
        )

    if action == "post":
        await _freight_post(player, msg)
        return
    if action == "accept":
        await _freight_accept(player, msg)
        return
    if action == "deliver":
        await _freight_deliver(player, msg)
        return
    if action == "claim":
        await _freight_claim(player, msg)
        return
    if action == "cancel":
        await _freight_cancel(player, msg)
        return
    if action == "quote":
        destination = str(msg.get("destination", "")).strip().lower()
        if destination not in ROOMS:
            await send(player, {"type": "error", "text": "No such destination room."})
            return
        samples = sorted(
            int(rec["fee"])
            for rec in FREIGHT.values()
            if rec["state"] == "delivered"
            and rec["origin"] == player.room
            and rec["destination"] == destination
        )
        if not samples:
            await send(
                player,
                {
                    "type": "message",
                    "text": (
                        f"No delivery has run {player.room} -> {destination} yet, "
                        "so there is no going rate: name your own fee."
                    ),
                },
            )
            return
        mid = len(samples) // 2
        median = (
            samples[mid] if len(samples) % 2 else (samples[mid - 1] + samples[mid]) // 2
        )
        await send(
            player,
            {
                "type": "message",
                "text": (
                    f"{len(samples)} delivery(s) {player.room} -> {destination}; "
                    f"median fee {median}, low {samples[0]}, high {samples[-1]}."
                ),
            },
        )
        return
    if action == "status":
        rec = _freight_find(msg.get("id", msg.get("contract_id")))
        if rec is None or (
            _freight_identity(rec["poster"]) != _freight_identity(player.name)
            and _freight_identity(rec.get("hauler")) != _freight_identity(player.name)
        ):
            await send(
                player, {"type": "error", "text": "No freight contract by that id."}
            )
            return
        await send(
            player,
            {
                "type": "message",
                "text": (
                    f"#{rec['id']} {rec['state']}: {len(rec['items'])} unit(s) "
                    f"{rec['origin']} -> {rec['destination']}, fee {rec['fee']}, "
                    f"deposit {rec['deposit']}, poster {rec['poster']}, "
                    f"hauler {rec.get('hauler') or 'none'}."
                ),
            },
        )
        return
    if action not in ("list", ""):
        await send(
            player,
            {
                "type": "error",
                "text": (
                    "Unknown freight action. Use post, quote, accept, deliver, "
                    "claim, cancel, list or status."
                ),
            },
        )
        return

    open_rows = [rec for rec in FREIGHT.values() if rec["state"] == "open"]
    mine = [
        rec
        for rec in FREIGHT.values()
        if _freight_identity(rec["poster"]) == _freight_identity(player.name)
        or _freight_identity(rec.get("hauler")) == _freight_identity(player.name)
    ]
    lines = [f"Open freight contracts: {len(open_rows)}."]
    for rec in sorted(open_rows, key=lambda r: r["id"])[:20]:
        lines.append(
            f"  #{rec['id']} {rec['origin']} -> {rec['destination']} "
            f"fee {rec['fee']} ({len(rec['items'])} unit(s))"
        )
    if mine:
        lines.append("Yours:")
        for rec in sorted(mine, key=lambda r: r["id"])[:20]:
            lines.append(f"  #{rec['id']} {rec['state']} -> {rec['destination']}")
    await send(player, {"type": "message", "text": "\n".join(lines)})


async def _freight_post(player, msg):
    destination = str(msg.get("destination", "")).strip().lower()
    if destination not in ROOMS:
        await send(player, {"type": "error", "text": "No such destination room."})
        return
    if destination == player.room:
        await send(
            player, {"type": "error", "text": "Freight has to go somewhere else."}
        )
        return
    fee = _finite_int(msg.get("fee", 0), minimum=1, maximum=FREIGHT_MAX_GOLD)
    if fee is None:
        await send(player, {"type": "error", "text": "Name a fee of at least 1 gold."})
        return
    bonus = _finite_int(msg.get("bonus", 0) or 0, minimum=0, maximum=FREIGHT_MAX_GOLD)
    if bonus is None:
        bonus = 0
    seconds = _finite_int(
        msg.get("bonus_seconds", 0) or 0,
        minimum=0,
        maximum=FREIGHT_TTL_SECONDS,
    )
    if bonus:
        # Rush money only pays for speed, so it rides the same escrow as the
        # fee and is handed back to the poster when the target is missed.
        bonus_seconds = seconds or FREIGHT_BONUS_DEFAULT_SECONDS
    else:
        bonus_seconds = seconds or 0
    up_front = fee + bonus
    if player.gold < up_front:
        await send(
            player, {"type": "error", "text": f"You need {up_front} gold up front."}
        )
        return
    open_by_me = sum(
        1
        for rec in FREIGHT.values()
        if _freight_identity(rec["poster"]) == _freight_identity(player.name)
        and rec["state"] in ("open", "carried")
    )
    if open_by_me >= FREIGHT_MAX_OPEN_PER_POSTER:
        await send(
            player,
            {
                "type": "error",
                "text": (
                    f"You already have {open_by_me} freight contracts in play "
                    f"(limit {FREIGHT_MAX_OPEN_PER_POSTER})."
                ),
            },
        )
        return
    if len(FREIGHT) >= FREIGHT_MAX_CONTRACTS:
        await send(player, {"type": "error", "text": "The freight board is full."})
        return
    raw_items = msg.get("items")
    if isinstance(raw_items, str):
        raw_items = [raw_items]
    if not isinstance(raw_items, list) or not raw_items:
        await send(
            player,
            {"type": "error", "text": "Say which items go in the package."},
        )
        return
    package = []
    # Reserve each selected occurrence during validation. Looking every
    # requested name up against the unchanged inventory can select the same
    # single item repeatedly, then partially remove the package below.
    available_items = list(player.inventory)
    for wanted in raw_items:
        iid = find_item_by_name(available_items, str(wanted))
        if iid is None:
            await send(
                player,
                {"type": "error", "text": f"You are not carrying {wanted}."},
            )
            return
        if iid in (player.equipped, player.armor, player.offhand):
            await send(
                player,
                {
                    "type": "error",
                    "text": f"{_iname(iid)} is equipped; unequip it first.",
                },
            )
            return
        package.append(iid)
        available_items.remove(iid)
    if len(package) > FREIGHT_MAX_PACKAGE_UNITS:
        await send(
            player,
            {
                "type": "error",
                "text": (f"A package holds at most {FREIGHT_MAX_PACKAGE_UNITS} units."),
            },
        )
        return
    # Reserve one credit per marked unit: _spend_gathered can only spend what
    # exists, so marking every unit of a type would over-credit on return (#1401).
    credits = dict(_gather_credits(player.name))
    gathered_items = []
    for iid in package:
        left = int(credits.get(iid, 0) or 0)
        if left > 0:
            gathered_items.append(iid)
            credits[iid] = left - 1
    now = time.time()
    bonus_until = now + bonus_seconds if bonus else 0.0
    cid = next(_freight_counter)
    rec = {
        "id": cid,
        "poster": _freight_identity(player.name),
        "poster_kind": "player",
        "hauler": None,
        "origin": player.room,
        "destination": destination,
        "items": package,
        "fee": fee,
        "deposit": max(1, (fee * FREIGHT_DEPOSIT_PCT) // 100),
        "bonus": bonus,
        "bonus_until": bonus_until,
        "posted_at": now,
        "expires_at": now + FREIGHT_TTL_SECONDS,
        "state": "open",
        "refund": 0,
        "delivered_at": 0.0,
        "lost_at": 0.0,
        "gathered_items": gathered_items,
    }
    if any(
        _finite_number(rec[key]) is None
        for key in ("bonus_until", "posted_at", "expires_at")
    ):
        await send(player, {"type": "error", "text": "That deadline is not usable."})
        return
    for iid in package:
        player.inventory.remove(iid)
        _spend_gathered(player, iid)
    player.gold -= up_front
    FREIGHT[cid] = rec
    FREIGHT_STATS["posted"] += 1
    FREIGHT_STATS["fee_paid"] += fee
    mark_freight_dirty()
    mark_scores_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"Freight #{cid} posted: {len(package)} unit(s) {rec['origin']} -> "
                f"{destination}, fee {fee} in escrow, deposit {rec['deposit']}."
                + (
                    f" Bonus {bonus} for delivery within {bonus_seconds}s."
                    if bonus
                    else ""
                )
            ),
        },
    )
    await send(player, stats_view(player))


async def _freight_accept(player, msg):
    rec = _freight_find(msg.get("id", msg.get("contract_id")))
    if rec is None or rec["state"] != "open" or time.time() >= rec["expires_at"]:
        await send(player, {"type": "error", "text": "No open contract by that id."})
        return
    if _freight_identity(rec["poster"]) == _freight_identity(player.name):
        await send(
            player, {"type": "error", "text": "You cannot haul your own freight."}
        )
        return
    if player.room != rec["origin"]:
        await send(
            player,
            {
                "type": "error",
                "text": f"Pick this up at {rec['origin']}, not here.",
            },
        )
        return
    deposit = int(rec["deposit"])
    if rec.get("poster_kind") == "station":
        # A station row that still holds units is ground stock and never
        # survives a restart (#1400), so a deposit taken here would be
        # destroyed with it (#1528).
        deposit = 0
        rec["deposit"] = 0
    if player.gold < deposit:
        await send(
            player,
            {"type": "error", "text": f"The hauler deposit is {deposit} gold."},
        )
        return
    player.gold -= deposit
    rec["hauler"] = _freight_identity(player.name)
    rec["state"] = "carried"
    FREIGHT_STATS["accepted"] += 1
    mark_freight_dirty()
    mark_scores_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"Freight #{rec['id']} accepted: {len(rec['items'])} unit(s) to "
                f"{rec['destination']}. "
                + (
                    "No deposit for station freight"
                    if deposit == 0
                    else f"Deposit {deposit} gold held"
                )
                + f"; deliver to earn {rec['fee']}."
            ),
        },
    )
    await send(player, stats_view(player))


async def _freight_deliver(player, msg):
    rec = _freight_find(msg.get("id", msg.get("contract_id")))
    if (
        rec is None
        or rec["state"] != "carried"
        or _freight_identity(rec.get("hauler")) != _freight_identity(player.name)
        or time.time() >= rec["expires_at"]
    ):
        await send(player, {"type": "error", "text": "You are not hauling that."})
        return
    if player.room != rec["destination"]:
        await send(
            player,
            {
                "type": "error",
                "text": f"Deliver at {rec['destination']}, not here.",
            },
        )
        return
    player.gold += rec["fee"] + rec["deposit"]
    if rec.get("poster_kind") == "station":
        # Stock the station already held, moved between two stations: the goods
        # land on this floor and only the fee was ever minted.
        _gold_created(int(rec.get("fee") or 0), "freight_station")
        # Keep the key: normalize drops rows with no items list after a reload.
        goods = rec.pop("items", [])
        rec["items"] = []
        _freight_drop_package(rec["destination"], goods, rec.get("gathered_items"))
        FREIGHT_STATS["station_fee_paid"] = FREIGHT_STATS.get("station_fee_paid", 0) + 1
    bonus = int(rec.get("bonus") or 0)
    if bonus:
        if time.time() <= float(rec.get("bonus_until") or 0):
            player.gold += bonus
            FREIGHT_STATS["bonus_paid"] = FREIGHT_STATS.get("bonus_paid", 0) + bonus
        else:
            # The rush money was escrowed with the fee; late delivery hands it
            # back to the poster rather than paying for work not done in time.
            rec["refund"] = int(rec.get("refund") or 0) + bonus
    rec["state"] = "delivered"
    rec["delivered_at"] = time.time()
    FREIGHT_STATS["delivered"] += 1
    mark_freight_dirty()
    mark_scores_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"Freight #{rec['id']} delivered. {rec['fee']} fee and "
                f"{rec['deposit']} deposit paid."
            ),
        },
    )
    await send(player, stats_view(player))


async def _freight_claim(player, msg):
    rec = _freight_find(msg.get("id", msg.get("contract_id")))
    if rec is not None and rec.get("poster_kind") == "station":
        await send(
            player,
            {
                "type": "error",
                "text": "Station freight settles on delivery; there is nothing to claim.",
            },
        )
        return
    if rec is None or _freight_identity(rec["poster"]) != _freight_identity(
        player.name
    ):
        await send(player, {"type": "error", "text": "That contract is not yours."})
        return
    if rec["state"] not in ("delivered", "expired", "lost"):
        await send(player, {"type": "error", "text": "That contract is still in play."})
        return
    items = list(rec.pop("items", []))
    gathered_items = list(rec.get("gathered_items") or [])
    banked = 0
    for iid in items:
        if not _deliver_item_or_bank(player, iid):
            banked += 1
        if iid in gathered_items:
            gathered_items.remove(iid)
            _credit_gathered(player.name, iid, 1)
    refund = int(rec.pop("refund", 0) or 0)
    player.gold += refund
    del FREIGHT[rec["id"]]
    mark_freight_dirty()
    mark_scores_dirty()
    text = f"Freight #{rec['id']} closed: {len(items)} unit(s) returned"
    if banked:
        text += f" ({banked} to your item bank, pack was full)"
    if refund:
        text += f", {refund} gold refunded"
    await send(player, {"type": "message", "text": text + "."})
    await send(player, stats_view(player))


async def _freight_cancel(player, msg):
    rec = _freight_find(msg.get("id", msg.get("contract_id")))
    if rec is not None and rec.get("poster_kind") == "station":
        await send(
            player,
            {
                "type": "error",
                "text": "Station freight settles on delivery; there is nothing to cancel.",
            },
        )
        return
    if rec is None or _freight_identity(rec["poster"]) != _freight_identity(
        player.name
    ):
        await send(player, {"type": "error", "text": "That contract is not yours."})
        return
    if rec["state"] != "open":
        await send(
            player,
            {
                "type": "error",
                "text": "A contract already picked up cannot be cancelled.",
            },
        )
        return
    gathered_items = list(rec.get("gathered_items") or [])
    for iid in rec["items"]:
        _deliver_item_or_bank(player, iid)
        if iid in gathered_items:
            gathered_items.remove(iid)
            _credit_gathered(player.name, iid, 1)
    player.gold += rec["fee"] + int(rec.get("bonus") or 0)
    del FREIGHT[rec["id"]]
    FREIGHT_STATS["cancelled"] += 1
    mark_freight_dirty()
    mark_scores_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"Freight #{rec['id']} cancelled; goods and "
                f"{rec['fee'] + int(rec.get('bonus') or 0)} gold returned."
            ),
        },
    )
    await send(player, stats_view(player))


def _freight_release_on_death(player, death_room):
    """A hauler dies holding someone else's goods: the package hits the floor."""
    for rec in list(FREIGHT.values()):
        if rec["state"] != "carried" or _freight_identity(
            rec.get("hauler")
        ) != _freight_identity(player.name):
            continue
        items = rec.pop("items", [])
        rec["items"] = []
        _freight_drop_package(death_room, items, rec.get("gathered_items"))
        rec["state"] = "lost"
        rec["lost_at"] = time.time()
        # Same terminal settlement as an expired carried contract: a station
        # forfeits nothing, a player gets the unearned bonus back (#713 #907).
        rec["refund"] = (
            0
            if rec.get("poster_kind") == "station"
            else rec["fee"] + rec["deposit"] + int(rec.get("bonus") or 0)
        )
        FREIGHT_STATS["lost"] += 1
        FREIGHT_STATS["deposits_forfeited"] += rec["deposit"]
        mark_freight_dirty()


async def cmd_inventory(player, msg):
    await send(
        player,
        {
            "type": "inventory",
            "items": [_iname(i) for i in player.inventory],
            "equipped": _iname(player.equipped) if player.equipped else None,
            "armor": _iname(player.armor) if player.armor else None,
            "offhand": _iname(player.offhand) if player.offhand else None,
        },
    )


async def cmd_stats(player, msg):
    await _deliver_craft_pending(player)
    await send(player, stats_view(player))


async def cmd_who(player, msg):
    online = sorted([p.name for p in players.values() if p.logged_in])
    await send(player, {"type": "who", "players": online})


async def cmd_leaderboard(player, msg):
    scored = sorted(
        (e for e in SCORES.values() if not _identity_stub(e)),
        key=lambda e: e.get("score", 0),
        reverse=True,
    )[:10]
    await send(
        player,
        {
            "type": "leaderboard",
            "entries": [
                {
                    "name": e.get("display_name"),
                    "score": round(e.get("score", 0), 2),
                    "level": e.get("level", 1),
                }
                for e in scored
            ],
        },
    )


def expire_breed_offers(now=None):
    now = now if now is not None else time.time()
    for oid in [
        oid for oid, offer in BREED_OFFERS.items() if offer["expires_at"] <= now
    ]:
        BREED_OFFERS.pop(oid, None)


def _breed_gate(owner, partner, now=None):
    """Shared eligibility check for the offer and for the later acceptance."""
    rec = _companion_active(owner.name)
    if rec is None:
        return "You have no companion to breed."
    if partner is None or partner.name.lower() == owner.name.lower():
        return "Breeding needs another online pet owner in your room."
    if partner.room != owner.room:
        return "Both pet owners must be in the same room."
    other = _companion_active(partner.name)
    if (
        other is None
        or _companion_is_downed(other, now)
        or _companion_is_downed(rec, now)
    ):
        return "Both pets must be awake to breed."
    owner_store = _companion_store(owner.name)
    partner_store = _companion_store(partner.name)
    if (
        owner_store is None
        or partner_store is None
        or len(owner_store.get("companions") or []) >= COMPANION_MAX_PER_PLAYER
        or len(partner_store.get("companions") or []) >= COMPANION_MAX_PER_PLAYER
    ):
        return "You have reached the pet cap."
    energy = pet_breeding.readiness(rec.get("hp"), _companion_max_hp(rec))
    other_energy = pet_breeding.readiness(other.get("hp"), _companion_max_hp(other))
    if min(energy, other_energy) < pet_breeding.READINESS_MIN:
        return (
            "Both pets need at least "
            f"{pet_breeding.READINESS_MIN:.0%} health to breed."
        )
    if not pet_breeding.traits_synced(rec.get("traits"), other.get("traits")):
        return "The parents' traits are out of sync."
    cost = pet_breeding.parent_cost(rec.get("hp"), _companion_max_hp(rec))
    other_cost = pet_breeding.parent_cost(other.get("hp"), _companion_max_hp(other))
    if owner.gold < cost or partner.gold < other_cost:
        return (
            f"Breeding costs {cost}g from you and {other_cost}g from "
            f"{partner.name}."
        )
    stronger, weaker = (rec, other) if energy >= other_energy else (other, rec)
    return (
        None,
        rec,
        other,
        owner_store,
        partner_store,
        cost,
        other_cost,
        stronger,
        weaker,
    )


def _breed_rng(rec, other, stronger):
    """Seed one breed from the world seed and its parents, never the world stream."""
    parents = [
        {
            "species": str(parent.get("species") or ""),
            "traits": pet_breeding.normalize_traits(parent.get("traits")),
            "caps": pet_breeding.normalize_caps(parent.get("caps")),
        }
        for parent in (rec, other)
    ]
    seed = {
        "world": int(float(WORLD_SEED)),
        "salt": BREED_SEED_SALT,
        "parents": parents,
        "stronger": str(stronger.get("species") or ""),
    }
    digest = hashlib.sha256(
        json.dumps(seed, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _breed_child(rec, other, stronger, txid):
    rng = _breed_rng(rec, other, stronger)
    child_traits = pet_breeding.breed_traits(
        rec.get("traits"), other.get("traits"), rng
    )
    child_caps = pet_breeding.breed_caps(stronger.get("caps"), rng)
    species = str(stronger.get("species") or "")
    return _normalize_companion_record(
        {
            "species": species,
            "name": COMPANIONS[species].get("name", species.capitalize()),
            "level": 1,
            "hp": COMPANIONS[species].get("base_hp", 20),
            "acquired_at": time.time(),
            "traits": child_traits,
            "caps": child_caps,
            "breed_tx": txid,
        }
    )


def _pending_offer_for(player, msg):
    oid = str(msg.get("offer") or msg.get("id") or "").strip().lower()
    if oid:
        offer = BREED_OFFERS.get(oid)
        if offer is not None and offer["target"] == player.name.lower():
            return offer
        return None
    matches = [
        offer
        for offer in BREED_OFFERS.values()
        if offer["target"] == player.name.lower()
    ]
    return max(matches, key=lambda offer: offer["created_at"]) if matches else None


async def _offer_breed(player, msg):
    if _companion_active(player.name) is None:
        await send(player, {"type": "error", "text": "You have no companion to breed."})
        return
    target = str(msg.get("target") or msg.get("with") or "").strip()
    partner = _online_player(target)
    checked = _breed_gate(player, partner)
    if isinstance(checked, str):
        await send(player, {"type": "error", "text": checked})
        return
    (_, _, other, _, _, cost, other_cost, _, _) = checked
    expire_breed_offers()
    if len(BREED_OFFERS) >= BREED_OFFER_MAX:
        await send(
            player, {"type": "error", "text": "Too many breeding offers pending."}
        )
        return
    for offer in BREED_OFFERS.values():
        if (
            offer["target"] == partner.name.lower()
            and offer["sender"] == player.name.lower()
        ):
            await send(
                player,
                {"type": "error", "text": "A breeding offer is already pending."},
            )
            return
    if (
        sum(
            1
            for offer in BREED_OFFERS.values()
            if offer["target"] == partner.name.lower()
        )
        >= BREED_OFFER_MAX_PER_TARGET
    ):
        await send(
            player,
            {"type": "error", "text": "That player has too many breeding offers."},
        )
        return
    now = time.time()
    offer_id = secrets.token_hex(8)
    BREED_OFFERS[offer_id] = {
        "id": offer_id,
        "sender": player.name.lower(),
        "target": partner.name.lower(),
        "created_at": now,
        "expires_at": now + BREED_OFFER_TTL_SECONDS,
        "sender_cost": cost,
        "target_cost": other_cost,
    }
    await send(
        player,
        {
            "type": "message",
            "text": (
                f"Breeding offer sent to {partner.name} (id {offer_id}). "
                "Nothing is charged until they accept."
            ),
        },
    )
    await send(
        partner,
        {
            "type": "breed_offer",
            "offer": offer_id,
            "sender": player.name,
            "cost": other_cost,
            "expires_at": BREED_OFFERS[offer_id]["expires_at"],
            "text": (
                f"{player.name} offers to breed with your {other['name']} for "
                f"{other_cost}g. Accept with companion breed_accept {offer_id} "
                "before the offer expires."
            ),
        },
    )


async def _accept_breed(player, msg):
    global _scores_dirty, _companions_dirty
    expire_breed_offers()
    offer = _pending_offer_for(player, msg)
    if offer is None:
        await send(
            player, {"type": "error", "text": "No pending breeding offer to accept."}
        )
        return
    sender = _online_player(offer["sender"])
    if sender is None:
        await send(player, {"type": "error", "text": "The offer's owner is offline."})
        return
    checked = _breed_gate(sender, player)
    if isinstance(checked, str):
        await send(player, {"type": "error", "text": checked})
        return
    (_, rec, other, _, _, cost, other_cost, stronger, weaker) = checked
    if (offer.get("sender_cost"), offer.get("target_cost")) != (cost, other_cost):
        await send(
            player,
            {
                "type": "error",
                "text": "Breeding costs changed; ask for a new offer.",
            },
        )
        return
    txid = secrets.token_hex(8)
    child = _breed_child(rec, other, stronger, txid)
    if child is None:
        await send(
            player, {"type": "error", "text": "Could not breed those companions."}
        )
        return
    entry = begin_breeding_journal(
        txid,
        sender.name,
        player.name,
        cost,
        other_cost,
        _treasury_preview(cost + other_cost),
        child,
        BREED_JOURNAL_ORDER,
    )
    if entry is None:
        text = (
            "Breeding journal is full with pending breeds; retry after a restart."
            if _breeding_journal_full()
            else "Could not record the breeding."
        )
        await send(player, {"type": "error", "text": text})
        return
    sender.gold -= cost
    player.gold -= other_cost
    sunk = _treasury_credit(cost + other_cost)
    apply_breeding_delta(entry)
    BREED_OFFERS.pop(offer["id"], None)
    wrote = commit_breeding_journal(entry["id"])
    finish_breeding_journal(entry["id"], done=wrote)
    if wrote:
        _scores_dirty = False
        _companions_dirty = False
        note = f" ({sunk:g} sunk by the reserve cap)" if sunk else ""
        text = (
            f"{stronger['name']} and {weaker['name']} bred a {child['name']}. "
            f"You paid {other_cost}g, {sender.name} paid {cost}g{note}."
        )
        await send(player, {"type": "message", "text": text})
        await send(
            sender,
            {
                "type": "message",
                "text": (
                    f"{player.name} accepted your breeding offer. "
                    f"You paid {cost}g, {player.name} paid {other_cost}g. "
                    f"{child['name']} joined your stable."
                ),
            },
        )
        await send(player, stats_view(player))
    else:
        await send(
            player,
            {
                "type": "error",
                "text": "Breeding is recorded but its files will be replayed on restart.",
            },
        )


async def _end_breed_offer(player, msg, cancelled):
    expire_breed_offers()
    oid = str(msg.get("offer") or msg.get("id") or "").strip().lower()
    offer = BREED_OFFERS.get(oid) if oid else None
    if offer is None:
        if cancelled:
            offer = max(
                (
                    item
                    for item in BREED_OFFERS.values()
                    if item["sender"] == player.name.lower()
                ),
                key=lambda item: item["created_at"],
                default=None,
            )
        else:
            offer = _pending_offer_for(player, msg)
    if offer is None or (
        offer["sender"] != player.name.lower()
        and offer["target"] != player.name.lower()
    ):
        await send(player, {"type": "error", "text": "No pending breeding offer."})
        return
    BREED_OFFERS.pop(offer["id"], None)
    other_name = offer["target"] if cancelled else offer["sender"]
    other = _online_player(other_name)
    verb = "cancelled" if cancelled else "declined"
    await send(player, {"type": "message", "text": f"Breeding offer {verb}."})
    if other is not None:
        await send(
            other,
            {"type": "message", "text": f"{player.name} {verb} your breeding offer."},
        )


async def cmd_companion(player, msg):
    action = str(msg.get("action") or "status").strip().lower()
    rec = _companion_active(player.name)
    if action == "status":
        await send(player, _companion_status_payload(player))
        return
    if action == "adopt":
        species = str(msg.get("species") or "").strip().lower()
        if species not in COMPANIONS:
            choices = ", ".join(sorted(COMPANIONS))
            await send(
                player,
                {
                    "type": "error",
                    "text": f"Unknown companion species '{species}'. Choose: {choices}.",
                },
            )
            return
        if rec is not None:
            await send(
                player,
                {
                    "type": "error",
                    "text": "You already have a companion.",
                },
            )
            return
        _note_acquisition("adopt", attempts=1)
        # The deed is only checked here and spent once the store has accepted
        # the adoption: spending it earlier lost the deed when the companion
        # table was full.
        deed = COMPANION_ADOPT_DEEDS.get(species)
        if deed is None:
            await send(
                player,
                {"type": "error", "text": "Cannot adopt that companion species."},
            )
            return
        iid, deed_name, label = deed
        if iid not in player.inventory:
            need = f"You need {deed_name} to adopt a {label} companion."
            await send(player, {"type": "error", "text": need})
            return
        store = _companion_store(player.name, create=True)
        if store is None:
            await send(player, {"type": "error", "text": "Companion table is full."})
            return
        if store.get("companions"):
            await send(
                player,
                {
                    "type": "error",
                    "text": "You already have a companion.",
                },
            )
            return
        rec = _normalize_companion_record(
            {
                "species": species,
                "name": COMPANIONS[species].get("name", species.capitalize()),
                "level": 1,
                "hp": COMPANIONS[species].get("base_hp", 20),
                "acquired_at": time.time(),
            }
        )
        if rec is None:
            await send(
                player, {"type": "error", "text": "Could not adopt that companion."}
            )
            return
        player.inventory.remove(iid)
        _item_destroyed(1, "adopt")
        _spend_gathered(player, iid)
        store["companions"] = [rec]
        store["active"] = 0
        store["updated_at"] = time.time()
        mark_companions_dirty()
        _note_acquisition("adopt", earned=True)
        ACQUISITION_STATS["adoptions"]["earned"] += 1
        await send(player, stats_view(player))
        await send(
            player,
            {
                "type": "message",
                "text": f"You adopted {rec['name']} as your companion!",
            },
        )
        return
    if action == "breed":
        await _offer_breed(player, msg)
        return
    if action == "breed_accept":
        await _accept_breed(player, msg)
        return
    if action == "breed_decline":
        await _end_breed_offer(player, msg, cancelled=False)
        return
    if action == "breed_cancel":
        await _end_breed_offer(player, msg, cancelled=True)
        return
    if rec is None:
        await send(player, {"type": "error", "text": "You have no companion."})
        return
    key = player.name.lower()
    if action == "summon":
        now = time.time()
        if _companion_is_downed(rec, now):
            if rec.get("downed_until") and now >= rec["downed_until"]:
                _companion_heal(rec, COMPANION_RETURN_HEAL_FRAC)
            else:
                remaining = max(0, int(float(rec.get("downed_until", 0) or 0) - now))
                await send(
                    player,
                    {
                        "type": "error",
                        "text": f"{rec['name']} is downed for another {remaining}s.",
                    },
                )
                return
        if key in COMPANION_SUMMONED:
            await send(
                player,
                {"type": "message", "text": f"{rec['name']} is already at your side."},
            )
            return
        COMPANION_SUMMONED.add(key)
        rec.pop("swing_credit", None)
        await send(player, {"type": "message", "text": f"{rec['name']} joins you."})
        await send(player, stats_view(player))
        return
    if action == "dismiss":
        COMPANION_SUMMONED.discard(key)
        COMPANION_TARGETS.pop(key, None)
        rec.pop("swing_credit", None)
        await send(player, {"type": "message", "text": f"{rec['name']} is stabled."})
        await send(player, stats_view(player))
        return
    if action == "revive":
        now = time.time()
        if not _companion_is_downed(rec, now):
            await send(
                player, {"type": "error", "text": f"{rec['name']} is not downed."}
            )
            return
        cost = _companion_revive_cost(rec, now)
        if player.gold < cost:
            await send(
                player,
                {
                    "type": "error",
                    "text": f"Reviving {rec['name']} costs {cost} gold; you have {player.gold}.",
                },
            )
            return
        player.gold -= cost
        sunk = _treasury_credit(cost)
        mark_scores_dirty()
        _companion_heal(rec, COMPANION_RETURN_HEAL_FRAC)
        COMPANION_SUMMONED.add(key)
        note = f" ({sunk:g} sunk by the reserve cap)" if sunk else ""
        await send(
            player,
            {
                "type": "message",
                "text": f"You pay {cost} gold to revive {rec['name']}{note}.",
            },
        )
        await send(player, stats_view(player))
        return
    if action == "script":
        sub = str(msg.get("sub") or "").strip().lower()
        if sub == "set":
            script = str(msg.get("script") or "")
            if not script.strip():
                await send(
                    player,
                    {"type": "error", "text": "Usage: companion script set <script>"},
                )
                return
            if rec is None:
                await send(player, {"type": "error", "text": "You have no companion."})
                return
            try:
                rules = dronelang_parse(script)
            except DroneLangError as e:
                await send(player, {"type": "error", "text": f"Invalid script: {e}"})
                return
            _dronelang_forget(rec.get("script", ""))
            rec["script"] = script[:DRONELANG_MAX_CHARS]
            rec.pop("_dronelang_error", None)
            rec.pop("_dronelang_error_logged", None)
            mark_companions_dirty()
            await send(
                player,
                {
                    "type": "message",
                    "text": f"Script set on {rec['name']} ({len(rules)} rules).",
                },
            )
            return
        if sub == "show":
            if rec is None:
                await send(player, {"type": "error", "text": "You have no companion."})
                return
            script = rec.get("script", "")
            if script:
                await send(
                    player, {"type": "message", "text": f"Current script:\n{script}"}
                )
            else:
                await send(player, {"type": "message", "text": "No script set."})
            return
        if sub == "clear":
            if rec is None:
                await send(player, {"type": "error", "text": "You have no companion."})
                return
            _dronelang_forget(rec.get("script", ""))
            rec["script"] = ""
            rec.pop("_dronelang_error", None)
            rec.pop("_dronelang_error_logged", None)
            mark_companions_dirty()
            await send(player, {"type": "message", "text": "Script cleared."})
            return
        await send(
            player,
            {
                "type": "error",
                "text": "companion script subcommand must be set, show, or clear.",
            },
        )
        return
    await send(
        player,
        {
            "type": "error",
            "text": (
                "companion action must be summon, dismiss, status, revive, adopt, "
                "breed, breed_accept, breed_decline, breed_cancel, or script."
            ),
        },
    )


# Sub-actions shown in help for commands that take one. The guild list comes
# from GUILD_ACTIONS, the same table the dispatcher uses, so help cannot drift
# from what the command accepts.
_HELP_SUBCOMMANDS = {
    "bank": "balance|deposit|withdraw",
    "craft": "start|status|collect|cancel",
    "companion": (
        "summon|dismiss|status|revive|adopt|breed|breed_accept|breed_decline|"
        "breed_cancel|script"
    ),
    "guild": "|".join(action for action, _ in GUILD_ACTIONS),
    "intel": "log|query",
    "claim": "send|query|outcome",
    "freight": "post|quote|accept|deliver|claim|cancel|list|status",
    "arena": "enter|leave|status|ladder|watch|unwatch",
}


def _help_command_list():
    """Every player command from COMMANDS, with the documented sub-actions."""
    parts = []
    for name, spec in COMMANDS.items():
        if spec.game is None or name.startswith("gm_"):
            continue
        subs = _HELP_SUBCOMMANDS.get(name)
        parts.append(f"{name} [{subs}]" if subs else name)
    return " ".join(parts)


async def cmd_help(player, msg):
    recipe_names = sorted(
        _iname(recipe.get("result", recipe_id)) for recipe_id, recipe in RECIPES.items()
    )
    ammo_names = [_iname(ammo_id) for ammo_id in AMMO_BONUS]
    buff_names = sorted(
        _iname(item_id) for item_id, item in ITEM_DEFS.items() if item.get("buff")
    )
    await send(
        player,
        {
            "type": "help",
            "text": (
                f"Commands: {_help_command_list()}. "
                f"Recipes: {', '.join(recipe_names)}. "
                f"Ammo: {', '.join(ammo_names)}. "
                f"Buff consumables: {', '.join(buff_names)}. "
                "stats lists your active companion: name, species, level, hp, attack, "
                "defense, passive, script state."
            ),
        },
    )


# ---------------------------------------------------------------------------
# Quests
# ---------------------------------------------------------------------------

QUEST_GUARD_NPC = "guard"
QUEST_CHARM_INPUTS = {"treant_bark": 1, "troll_hide": 1, "ectoplasm": 1}
QUEST_GUARD_XP = 50
QUEST_GUARD_GOLD = 25
QUEST_GUARD_POINTS = 15
QUEST_DELVER_XP = 40
QUEST_DELVER_GOLD = 20
QUEST_DELVER_POINTS = 15
QUEST_DELVER_FLOORS = 1
QUEST_REMEDY_INPUTS = {"healing_herb": 3}
QUEST_REMEDY_XP = 20
QUEST_REMEDY_GOLD = 10
QUEST_REMEDY_POINTS = 8
QUEST_TONIC_INPUTS = {"fortitude_tonic": 1}
QUEST_TONIC_XP = 40
QUEST_TONIC_GOLD = 20
QUEST_TONIC_POINTS = 12

quest_turnin_times = []
# A turn-in stamp only matters for the dashboard's last-minute count, so the
# list keeps one window and is trimmed on append (#2348). A long headless run
# used to grow it without bound and the first snapshot paid a quadratic trim.
TURNIN_WINDOW_SECONDS = 60


def _prune_turnin_times(now=None):
    now = time.time() if now is None else now
    cutoff = now - TURNIN_WINDOW_SECONDS
    if quest_turnin_times:
        # Rebuild every time: after a backward clock step the head is no
        # longer the oldest stamp, so an early-exit on it keeps stale rows
        # (#2457). The #2348 trim keeps the list bounded.
        quest_turnin_times[:] = [t for t in quest_turnin_times if t >= cutoff]


def _note_turnin_time(now=None):
    now = time.time() if now is None else now
    quest_turnin_times.append(now)
    _prune_turnin_times(now)


# Per-quest turn-in feed for the dashboard (who turned in what when).
# Bounded deque discipline: newest last, trimmed on append.
TURNIN_FEED_SIZE = 50
quest_turnin_feed = []
quest_feed_seq = 0

# Craft + commission event feeds for the dashboard (#333): same bounded
# ring discipline as quest turn-ins (seq, newest last, trimmed on append).
CRAFT_FEED_SIZE = 50
craft_feed = []
craft_feed_seq = 0
# Process-lifetime craft input accounting for the balance gate (#1567).
# Counters reset with the world like ACQUISITION_STATS; the GM snapshot pairs
# them with the durable in-flight gauge so the identity survives a restart.
CRAFT_LEDGER = {
    "taken": 0,
    "completed": 0,
    "burned": 0,
    "refunded": 0,
    "negative_inventory": 0,
}
CRAFT_JOB_MAX = 3
CRAFT_JOB_DEFAULT_TICKS = 5
COMM_FEED_SIZE = 100
comm_feed = []
comm_feed_seq = 0

# Add new entries here to create new quest givers; kill penalties,
# quest lookups, and dashboard catalogs all read from this one table.
QUEST_GIVERS = {
    "guard": {
        "name": "Town Guard",
        "room": "town_square",
        "description": "A stalwart guard who needs help protecting the town.",
    },
    "healer": {
        "name": "Sister Maren",
        "room": "healing_spring",
        "description": "A gentle healer who tends the wounded and always needs remedies.",
    },
}


def is_quest_giver(npc_id: str) -> bool:
    """Check if an NPC is a registered quest giver."""
    return npc_id in QUEST_GIVERS


def get_quest_giver(npc_id: str) -> dict | None:
    """Get quest giver info by NPC ID."""
    return QUEST_GIVERS.get(npc_id)


def get_quest_givers_in_room(room_id: str) -> list[dict]:
    """Get all quest givers present in a room."""
    givers = []
    for npc_id, info in QUEST_GIVERS.items():
        if info.get("room") == room_id:
            givers.append({"npc_id": npc_id, **info})
    return givers


QUESTS = {
    "guard_charm": {
        "giver_npc": "guard",
        "giver_name": QUEST_GIVERS["guard"]["name"],
        "room": QUEST_GIVERS["guard"]["room"],
        "inputs": dict(QUEST_CHARM_INPUTS),
        "result": QUEST_CHARM_RESULT,
        "result_name": "Ancient Guardian Charm",
        "objective": "craft",
        "brief": "craft an Ancient Guardian Charm (Treant Bark + Troll Hide + Ectoplasm)",
        "reward_xp": QUEST_GUARD_XP,
        "reward_gold": QUEST_GUARD_GOLD,
        "reward_points": QUEST_GUARD_POINTS,
        "repeatable": True,
    },
    "delver": {
        "giver_npc": "guard",
        "giver_name": QUEST_GIVERS["guard"]["name"],
        "room": QUEST_GIVERS["guard"]["room"],
        "inputs": {},
        "result": None,
        "result_name": None,
        "objective": "clear_dungeon_floors",
        "brief": "clear dungeon floors in your party's instance",
        "floors_required": QUEST_DELVER_FLOORS,
        "reward_xp": QUEST_DELVER_XP,
        "reward_gold": QUEST_DELVER_GOLD,
        "reward_points": QUEST_DELVER_POINTS,
        "repeatable": True,
    },
    "remedy": {
        "giver_npc": "healer",
        "giver_name": QUEST_GIVERS["healer"]["name"],
        "room": QUEST_GIVERS["healer"]["room"],
        "inputs": dict(QUEST_REMEDY_INPUTS),
        "result": None,
        "result_name": None,
        "objective": "gather",
        "brief": "bring 3 Healing Herbs",
        "reward_xp": QUEST_REMEDY_XP,
        "reward_gold": QUEST_REMEDY_GOLD,
        "reward_points": QUEST_REMEDY_POINTS,
        "repeatable": True,
    },
    "tonic": {
        "giver_npc": "healer",
        "giver_name": QUEST_GIVERS["healer"]["name"],
        "room": QUEST_GIVERS["healer"]["room"],
        "inputs": dict(QUEST_TONIC_INPUTS),
        "result": None,
        "result_name": None,
        "objective": "craft",
        "brief": "brew 1 Fortitude Tonic (Iron Ore + Mountain Berry + Mountain Herb) and bring it",
        "reward_xp": QUEST_TONIC_XP,
        "reward_gold": QUEST_TONIC_GOLD,
        "reward_points": QUEST_TONIC_POINTS,
        "repeatable": True,
    },
}


def _refresh_quests():
    """Sync catalog copies from (possibly tuned) globals (#251)."""
    QUESTS["guard_charm"].update(
        {
            "reward_xp": QUEST_GUARD_XP,
            "reward_gold": QUEST_GUARD_GOLD,
            "reward_points": QUEST_GUARD_POINTS,
        }
    )
    QUESTS["delver"].update(
        {
            "floors_required": QUEST_DELVER_FLOORS,
            "reward_xp": QUEST_DELVER_XP,
            "reward_gold": QUEST_DELVER_GOLD,
            "reward_points": QUEST_DELVER_POINTS,
        }
    )
    QUESTS["remedy"].update(
        {
            "reward_xp": QUEST_REMEDY_XP,
            "reward_gold": QUEST_REMEDY_GOLD,
            "reward_points": QUEST_REMEDY_POINTS,
        }
    )
    QUESTS["tonic"].update(
        {
            "reward_xp": QUEST_TONIC_XP,
            "reward_gold": QUEST_TONIC_GOLD,
            "reward_points": QUEST_TONIC_POINTS,
        }
    )


# The code defaults, snapshotted before the single config pass below
# overwrites them. The editor has to show what a key falls back to when it is
# absent from the file, and after _apply_config() the globals hold the file's
# values instead.
CONFIG_DEFAULTS = {}
try:
    import config_schema as _config_schema_for_defaults

    for _file_id in ("server", "ml"):
        for _section, _keys in _config_schema_for_defaults.sections(_file_id):
            for _key in _keys:
                _value = globals().get(_key)
                if isinstance(_value, (int, float)) and not isinstance(_value, bool):
                    CONFIG_DEFAULTS[_key] = _value
                elif isinstance(_value, (list, tuple)):
                    CONFIG_DEFAULTS[_key] = list(_value)
except ImportError:
    pass


# Migration reads raw v0 config files before the strict reader applies them,
# so it runs before the config pass and startup.
if __name__ == "__main__" and "--migrate-config" in sys.argv[1:]:
    import config_write

    _cli_config = _argv_config_path(sys.argv[1:])
    if _cli_config and not os.path.isfile(_cli_config):
        print(f"Could not start server: {_cli_config}: file not found")
        raise SystemExit(2)
    _status = 0
    for _path, _file_id in (
        (_cli_config or CONFIG_FILE, "server"),
        (_config_file(join("ml", "ml_config.json")), "ml"),
    ):
        _state, _message = config_write.migrate_file(_path, _file_id)
        print(_message)
        if _state == "error":
            _status = 1
    _mode_path = _argv_mode_config_path(sys.argv[1:])
    if _mode_path:
        _state, _message = migrate_mode_config(_mode_path)
        print(_message)
        if _state == "error":
            _status = 1
    raise SystemExit(_status)

# Single config pass, HERE at module bottom: every overridable global
# (including the QUEST_* block above) exists by now, so no config section
# misses (#251). Then sync the catalog copies from the tuned values.
_apply_config_or_exit()
if __name__ == "__main__":
    # --config is a config source too: apply it before load_commissions()
    # validates persisted bounties against the caps (#1560). It is explicit,
    # so a missing file is an error, not a silent fallback (#1696).
    _cli_config = _argv_config_path(sys.argv[1:])
    if _cli_config:
        CONFIG_FILE = _cli_config
        _apply_config_or_exit(required=True)
_commissions = load_commissions()
_sync_extra_spawns()
_refresh_quests()


def _settle_recovery_rows(store, rows, claims):
    """Replay one journaled settlement; returns how many rows it paid."""
    _recovery_settle_begin(claims)
    try:
        if store == "freight":
            return _settle_freight_rows(rows, claims)
        if store == "guilds":
            return _settle_guild_rows(rows, claims)
        if store == "market":
            pairs = [
                (row.get("row"), row.get("owner"))
                for row in rows
                if isinstance(row, dict)
            ]
            return _settle_market_rows(pairs, claims)
        if store == "commissions":
            return _settle_commission_rows(rows, claims)
        return 0
    finally:
        _recovery_settle_end(claims)


def _read_recovery_sidecar(path, sidecar):
    try:
        with open(sidecar, encoding="utf-8") as handle:
            entry = json.load(handle)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(entry, dict) or entry.get("version") != RECOVERY_VERSION:
        return None
    if entry.get("path") != path or not isinstance(entry.get("store"), str):
        return None
    if not isinstance(entry.get("payload"), dict):
        return None
    rows = entry.get("rows")
    claims = entry.get("claims")
    if not isinstance(rows, list) or not isinstance(entry.get("claim"), str):
        return None
    if not isinstance(entry.get("before"), str):
        return None
    if (
        not isinstance(claims, list)
        or len(claims) != len(rows)
        or not all(isinstance(claim, str) for claim in claims)
    ):
        return None
    if not isinstance(entry.get("seq"), int):
        return None
    return entry


def _replay_recovery_entry(path, sidecar, entry):
    """Finish one recovery a crash interrupted before its payout was flushed."""
    # The clean payload belongs on disk only while the file is still the one
    # the recovery read. Once it differs, a later save has moved on and
    # rewriting it would roll that state back.
    clean_pending = _source_digest(path) == entry["before"]
    if clean_pending and not _atomic_json_write(path, entry["payload"], generations=0):
        return 0
    rows, claims = entry["rows"], entry["claims"]
    if not clean_pending and entry["store"] == "freight":
        # Ground items live in memory only: a replay after the clean write
        # cannot restore a lost drop and would duplicate one already picked up.
        kept = [
            (row, claim)
            for row, claim in zip(rows, claims, strict=False)
            if not (isinstance(row, dict) and row.get("poster_kind") == "station")
        ]
        rows = [row for row, _ in kept]
        claims = [claim for _, claim in kept]
    satisfied = _settle_recovery_rows(entry["store"], rows, claims)
    _recovery_mark_applied(entry["claim"], sidecar, satisfied)
    return 1


def _replay_recovery_path(path):
    entries = []
    for sidecar in _recovery_sidecars(path):
        entry = _read_recovery_sidecar(path, sidecar)
        if entry is None:
            print(
                f"Warning: could not replay recovery journal "
                f"{os.path.basename(sidecar)}"
            )
            continue
        entries.append((entry["seq"], sidecar, entry))
    replayed = 0
    # Oldest first: a later clean payload was built after the earlier cleanup.
    for _seq, sidecar, entry in sorted(entries):
        replayed += _replay_recovery_entry(path, sidecar, entry)
    return replayed


def _replay_recovery_sidecars(paths):
    replayed = 0
    for path in paths:
        for candidate in (path, path + ".1"):
            replayed += _replay_recovery_path(candidate)
    return replayed


_replay_recovery_sidecars((FREIGHT_FILE, GUILDS_FILE, MARKET_FILE, COMMISSIONS_FILE))
# The load order is part of the durable-state interface, not an accident of
# where each section sits: a store whose recovery settles into SCORES opens
# after every helper it calls exists, and guilds opens before its derived
# member index is rebuilt (#1380, #1432).
LOAD_ORDER = ("intel", "freight", "guilds", "market")
_opened = DURABLE.open_all(LOAD_ORDER)
INTEL_ROWS, INTEL_SEQ = _opened["intel"].state
FREIGHT = _opened["freight"].state
GUILDS, GUILD_TOMBSTONES = _opened["guilds"].state
_rebuild_guild_index()
market_orders, market_bids = _opened["market"].state
del _opened


def quest_delver_ready(entry):
    """True when an accepted Depth Delver quest has enough new clears."""
    return (
        entry.get("dungeon_floors_cleared", 0) - entry.get("quest_delver_baseline", 0)
        >= QUEST_DELVER_FLOORS
    )


def _quest_has_inputs(player, inputs):
    """True when the player's inventory covers every required input."""
    return all(
        player.inventory.count(iid) >= qty for iid, qty in (inputs or {}).items()
    )


def _quest_ready(entry, player, qid):
    """True when an active quest's objective is complete and turn-inable."""
    if not _quest_active(entry, qid):
        return False
    if qid == "guard_charm":
        # Flag AND charm in hand: the crafted flag alone survives the charm
        # being dropped/sold, and the list state must agree with turn-in.
        return (
            bool(entry.get("guard_charm_crafted"))
            and QUEST_CHARM_RESULT in player.inventory
        )
    if qid == "delver":
        return quest_delver_ready(entry)
    return _quest_has_inputs(player, QUESTS[qid].get("inputs", {}))


async def cmd_quest(player, msg):
    """Single quest command: list what's available, accept one, turn one in."""
    action = msg.get("action", "")
    entry = get_score_entry(player.name)

    if action == "list":
        lines = []
        for qid, q in QUESTS.items():
            if _quest_active(entry, qid):
                state = (
                    "ready to turn in" if _quest_ready(entry, player, qid) else "active"
                )
            else:
                state = "available"
            lines.append(
                f"{qid}: {q['giver_name']} in {ROOMS[q['room']]['name']} - "
                f"{q.get('brief', q['objective'])} "
                f"(reward {q['reward_xp']} XP + {q['reward_gold']} gold) [{state}]"
            )
        await send(player, {"type": "message", "text": "Quests:\n" + "\n".join(lines)})
        await send(player, stats_view(player))
        return

    qid = str(msg.get("quest", "guard_charm") or "guard_charm").lower()
    if qid not in QUESTS:
        await send(
            player,
            {
                "type": "error",
                "text": f"Unknown quest '{qid}'. Known: {', '.join(sorted(QUESTS))}.",
            },
        )
        return
    quest = QUESTS[qid]

    def _giver_present():
        # Exact id: find_npc_in_room matches substrings, and a dungeon guard's
        # name contains "guard", so a dungeon would count as Town Square.
        return any(
            npc.get("id") == quest["giver_npc"] for npc in npcs_in_room(player.room)
        )

    def _record_turnin():
        global quest_feed_seq
        entry[qid_key(entry, qid, "completions")] = (
            entry.get(qid_key(entry, qid, "completions"), 0) + 1
        )
        _note_turnin_time()
        quest_feed_seq += 1
        quest_turnin_feed.append(
            {
                "seq": quest_feed_seq,
                "t": time.strftime("%H:%M:%S"),
                "name": player.name,
                "qid": qid,
            }
        )
        while len(quest_turnin_feed) > TURNIN_FEED_SIZE:
            del quest_turnin_feed[0]
        mark_scores_dirty()

    if action == "accept":
        if _quest_active(entry, qid):
            await send(
                player,
                {
                    "type": "error",
                    "text": f"You already have an active {quest['giver_name']} quest ({qid}).",
                },
            )
            return
        if not _giver_present():
            await send(
                player,
                {
                    "type": "error",
                    "text": f"The {quest['giver_name']} isn't here. Find them in {ROOMS[quest['room']]['name']} to accept this quest.",
                },
            )
            return
        _set_quest_active(entry, qid, True)
        mark_scores_dirty()
        if qid == "guard_charm":
            # Pre-farmed charms count (#239): accepting must not wipe a
            # charm crafted before the quest was active.
            if QUEST_CHARM_RESULT in player.inventory:
                entry["guard_charm_crafted"] = True
                mark_scores_dirty()
        if qid == "guard_charm":
            await send(
                player,
                {
                    "type": "message",
                    "text": "Town Guard: Ah, adventurer! We need protectors for our walls. "
                    "Bring me an Ancient Guardian Charm, crafted from Treant Bark, Troll Hide, and Ectoplasm. "
                    f"Return it to me for a reward of {QUEST_GUARD_XP} XP and {QUEST_GUARD_GOLD} gold. This quest can be repeated.",
                },
            )
        elif qid == "delver":
            await send(
                player,
                {
                    "type": "message",
                    "text": "Town Guard: The deeps stir below the graveyard. "
                    f"Clear {QUEST_DELVER_FLOORS} dungeon floor{'s' if QUEST_DELVER_FLOORS != 1 else ''} in your party's instance, "
                    f"then report back for {QUEST_DELVER_XP} XP and {QUEST_DELVER_GOLD} gold. Repeatable.",
                },
            )
        elif qid == "remedy":
            await send(
                player,
                {
                    "type": "message",
                    "text": "Sister Maren: The spring's remedies run low, friend. "
                    "Bring me 3 Healing Herbs from the wilds and I will make it worth your while: "
                    f"{QUEST_REMEDY_XP} XP and {QUEST_REMEDY_GOLD} gold. Come back any time.",
                },
            )
        else:
            await send(
                player,
                {
                    "type": "message",
                    "text": "Sister Maren: The wounded need something stronger than herbs. "
                    "Brew a Fortitude Tonic (Iron Ore, Mountain Berry, and Mountain Herb) and bring it to me for "
                    f"{QUEST_TONIC_XP} XP and {QUEST_TONIC_GOLD} gold. I will always have work for you.",
                },
            )
        await send(player, stats_view(player))
    elif action == "turn_in":
        if not _quest_active(entry, qid):
            await send(
                player, {"type": "error", "text": "You don't have that quest active."}
            )
            return
        if qid == "guard_charm":
            # Gate on the charm itself, like remedy/tonic gate on their
            # inputs: the crafted flag alone survives dropping/selling the
            # charm, which used to allow turning in what you don't hold.
            if (
                not entry.get("guard_charm_crafted")
                or QUEST_CHARM_RESULT not in player.inventory
            ):
                await send(
                    player,
                    {
                        "type": "error",
                        "text": "You haven't crafted the Ancient Guardian Charm yet (or it's no longer in your pack). "
                        "Gather 1 Treant Bark, 1 Troll Hide, and 1 Ectoplasm, then craft it.",
                    },
                )
                return
        elif qid == "delver":
            if not quest_delver_ready(entry):
                have = entry.get("dungeon_floors_cleared", 0) - entry.get(
                    "quest_delver_baseline", 0
                )
                await send(
                    player,
                    {
                        "type": "error",
                        "text": f"The deeps are not yet quiet ({have}/{QUEST_DELVER_FLOORS} floors cleared). "
                        "Descend through the graveyard archway and clear a floor.",
                    },
                )
                return
        else:
            need = quest.get("inputs", {})
            missing = [
                f"{qty}x {_iname(iid)}"
                for iid, qty in need.items()
                if player.inventory.count(iid) < qty
            ]
            if missing:
                await send(
                    player,
                    {
                        "type": "error",
                        "text": f"Sister Maren still needs: {', '.join(missing)}.",
                    },
                )
                return
        if not _giver_present():
            await send(
                player,
                {
                    "type": "error",
                    "text": f"The {quest['giver_name']} isn't here. Return to {ROOMS[quest['room']]['name']} to turn in.",
                },
            )
            return
        if qid == "guard_charm":
            # Guaranteed present by the gate above: unconditional consume.
            player.inventory.remove(QUEST_CHARM_RESULT)
            _item_destroyed(1, "quest")
            _spend_gathered(player, QUEST_CHARM_RESULT)
            charm_gone = QUEST_CHARM_RESULT not in player.inventory
            if player.equipped == QUEST_CHARM_RESULT and charm_gone:
                player.equipped = None
            if player.armor == QUEST_CHARM_RESULT and charm_gone:
                player.armor = None
            if player.offhand == QUEST_CHARM_RESULT and charm_gone:
                player.offhand = None
            entry["guard_charm_crafted"] = False
            entry["quest_guard_active"] = False
        elif qid == "delver":
            entry["quest_delver_active"] = False
            entry["quest_delver_baseline"] = entry.get("dungeon_floors_cleared", 0)
        else:
            for iid, qty in quest.get("inputs", {}).items():
                for _ in range(qty):
                    player.inventory.remove(iid)
                    _item_destroyed(1, "quest")
                _spend_gathered(player, iid, qty)
                if player.equipped == iid and iid not in player.inventory:
                    player.equipped = None
                if player.armor == iid and iid not in player.inventory:
                    player.armor = None
                if player.offhand == iid and iid not in player.inventory:
                    player.offhand = None
            _set_quest_active(entry, qid, False)
        _record_turnin()
        await send(
            player,
            {
                "type": "message",
                "text": f"{quest['giver_name']}: Excellent work! Here's your reward: "
                f"{quest['reward_xp']} XP and {quest['reward_gold']} gold. "
                "Return whenever you'd like to repeat the quest.",
            },
        )
        await award_points(player, quest["reward_points"], f"completed quest {qid}")
        await award_xp(player.name, quest["reward_xp"], f"completed quest {qid}")
        await credit_gold(player.name, quest["reward_gold"])
        _gold_created(quest["reward_gold"], "quest")
        await send(player, stats_view(player))
    else:
        await send(
            player,
            {
                "type": "error",
                "text": "Unknown quest action. Use 'list', 'accept', or 'turn_in'.",
            },
        )


QUEST_ACTIVE_KEYS = {
    "guard_charm": "quest_guard_active",
    "delver": "quest_delver_active",
    "remedy": "quest_remedy_active",
    "tonic": "quest_tonic_active",
}
QUEST_COMPLETION_KEYS = {
    "guard_charm": "quest_guard_completions",
    "delver": "quest_delver_completions",
    "remedy": "quest_remedy_completions",
    "tonic": "quest_tonic_completions",
}


def qid_key(entry, qid, kind):
    keys = QUEST_COMPLETION_KEYS if kind == "completions" else QUEST_ACTIVE_KEYS
    return keys[qid]


def _quest_active(entry, qid):
    return bool(entry.get(QUEST_ACTIVE_KEYS.get(qid, "quest_tonic_active")))


def _set_quest_active(entry, qid, active):
    if qid == "guard_charm":
        entry["quest_guard_active"] = bool(active)
        if active:
            entry["guard_charm_crafted"] = False
    elif qid == "delver":
        entry["quest_delver_active"] = bool(active)
        if active:
            entry["quest_delver_baseline"] = entry.get("dungeon_floors_cleared", 0)
    elif qid == "remedy":
        entry["quest_remedy_active"] = bool(active)
    else:
        entry["quest_tonic_active"] = bool(active)
    mark_scores_dirty()


async def cmd_party_invite(player, msg):
    requested = (msg.get("target", "") or "").strip()
    target = find_player_in_room(player.room, requested)
    off_room = False
    if not target or target is player:
        # #32: a target who stepped out of the room a moment ago used to make
        # the invite miss. Fall back to an exact online name match (never a
        # fragment, so a partial name cannot invite the wrong character).
        # cmd_party_accept has no room gate, so an off-room accept is safe.
        for candidate in players.values():
            if (
                candidate is not player
                and candidate.logged_in
                and candidate.name.lower() == requested.lower()
            ):
                target = candidate
                off_room = candidate.room != player.room
                break
    if not target or target is player:
        await send(player, {"type": "error", "text": "No one here by that name."})
        return
    party = _auto_create_party(player)
    if len(party.member_ids) >= PARTY_MAX_MEMBERS:
        await send(player, {"type": "error", "text": "Your party is full."})
        return
    # Single-slot overwrite notice (#195.7a): a pending invite from another
    # party is silently replaced below -- tell that party's leader so the
    # old invitation doesn't die without anyone knowing.
    old_inv = _pending_party_invites.get(target.id) or {}
    old_party = old_inv.get("party")
    if old_party is not None and old_party.id in parties and old_party.id != party.id:
        old_leader = players.get(old_party.leader_id)
        if old_leader and old_leader.logged_in and old_leader is not player:
            await send(
                old_leader,
                {
                    "type": "message",
                    "text": f"Your invitation to {target.name} was replaced by {player.name}.",
                },
            )
    _pending_party_invites[target.id] = {
        "party": party,
        "ts": time.time(),
        "inviter": player.id,
    }
    await send(
        target,
        {
            "type": "message",
            "text": f"{player.name} invites you to a party. Send party_accept to join.",
        },
    )
    note = " (they are in another room; they can still accept)" if off_room else ""
    await send(
        player,
        {"type": "message", "text": f"Invitation sent to {target.name}{note}."},
    )


async def cmd_party_accept(player, msg):
    inv = _pending_party_invites.get(player.id)
    party = (inv or {}).get("party")
    if not party or party.id not in parties:
        _pending_party_invites.pop(player.id, None)
        await send(player, {"type": "error", "text": "No pending party invitation."})
        return
    if time.time() - (inv or {}).get("ts", 0) > PARTY_INVITE_TTL_SECONDS:
        _pending_party_invites.pop(player.id, None)
        await send(
            player,
            {
                "type": "error",
                "text": "That party invitation expired. Ask for a fresh one.",
            },
        )
        return
    if len(party.member_ids) >= PARTY_MAX_MEMBERS:
        # Keep the invitation: a seat can free and the guest can retry (#2165).
        await send(player, {"type": "error", "text": "That party is full."})
        return
    _pending_party_invites.pop(player.id, None)
    if player.party_id and player.party_id in parties and player.party_id != party.id:
        old = parties[player.party_id]
        _stamp_dungeon_leave(player, old)
        # Relocate BEFORE discard/delete, while the old instance still
        # resolves (same order as cmd_party_leave): otherwise the acceptor
        # strands in a deleted d_X_fY room and the wipe takes the loot out
        # from under them (#195.7b).
        _relocate_from_dungeon(player)
        await send(player, room_view(player.room))
        old.member_ids.discard(player.id)
        if not old.member_ids:
            _delete_party(old)
        elif old.leader_id == player.id:
            old.leader_id = next(iter(old.member_ids))
    party.member_ids.add(player.id)
    player.party_id = party.id
    await _notify_party(party, f"{player.name} joins the party.")
    await send(player, stats_view(player))


async def cmd_party_leave(player, msg):
    party = parties.get(player.party_id) if player.party_id else None
    if not party:
        await send(player, {"type": "error", "text": "You are not in a party."})
        return
    _stamp_dungeon_leave(player, party)
    party.member_ids.discard(player.id)
    player.party_id = None
    _relocate_from_dungeon(player)
    await send(player, {"type": "message", "text": "You leave the party."})
    if not party.member_ids:
        _delete_party(party)
    elif party.leader_id == player.id:
        party.leader_id = next(iter(party.member_ids))
    await send(player, room_view(player.room))
    await send(player, stats_view(player))


async def cmd_party_info(player, msg):
    party = parties.get(player.party_id) if player.party_id else None
    if not party:
        await send(player, {"type": "error", "text": "You are not in a party."})
        return
    members = []
    for mid in party.member_ids:
        m = players.get(mid)
        members.append(
            {
                "name": m.name if m else "?",
                "level": get_score_entry(m.name)["level"] if m and m.name else 1,
            }
        )
    leader = players.get(party.leader_id)
    await send(
        player,
        {
            "type": "party",
            "id": party.id,
            "leader": leader.name if leader else "?",
            "members": members,
            "dungeon_id": party.dungeon_id,
        },
    )


async def cmd_market_list(player, msg):
    await send(
        player,
        {
            "type": "market",
            "orders": [_market_order_dict(o) for o in market_orders],
            "bids": [_market_bid_dict(b) for b in market_bids],
            "treasury": round(tax_treasury, 2),
            "tax_treasury": round(tax_treasury, 2),
            "tax_collected_lifetime": round(tax_collected_lifetime, 2),
            "collected_lifetime": round(tax_collected_lifetime, 2),
            "tax_rate": TAX_RATE,
            "tax_min": TAX_MINIMUM,
            "ge_coffer": _ge_coffer_snapshot(),
        },
    )


def _realized_tax_pct():
    """Realized tax as a percent of price over the rolling fill window.

    The nominal TAX_RATE is unreachable at a 4g median price (see the
    TAX_MINIMUM comment), so the honest number is the measured one.
    """
    gross = sum(
        float(h.get(economy_rules.HISTORY_PRICE, 0) or 0) for h in market_history
    )
    if gross <= 0:
        return 0.0
    paid = sum(float(h.get(economy_rules.HISTORY_TAX, 0) or 0) for h in market_history)
    return round(100.0 * paid / gross, 2)


async def _ge_sink_sweep(iid):
    """Buy the cheapest eligible ask for `iid` with the coffer and delete it."""
    best_ask = None
    for a in market_orders:
        if a["item"] != iid:
            continue
        if best_ask is None or (a["price"], a["ts"], a["id"]) < (
            best_ask["price"],
            best_ask["ts"],
            best_ask["id"],
        ):
            best_ask = a
    if not _ge_sink_offer(best_ask):
        return False
    journal = _market_fill_begin(
        GE_COFFER_BUYER,
        best_ask["seller"],
        iid,
        best_ask["price"],
        order=best_ask,
        via="sink",
    )
    if journal is None:
        return False
    market_orders.remove(best_ask)
    mark_market_dirty()
    seller_obj = _online_player(best_ask["seller"])
    await _settle_market_fill(
        None,
        GE_COFFER_BUYER,
        best_ask["seller"],
        iid,
        best_ask["price"],
        "sink",
        journal,
    )
    _market_fill_finish(journal)
    if seller_obj is not None:
        payout = economy_rules.market_net(best_ask["price"], TAX_RATE, TAX_MINIMUM)
        await send(
            seller_obj,
            {
                "type": "message",
                "text": f"Your listing (order #{best_ask['id']}) was bought by the Grand Exchange sink for {payout} gold.",
            },
        )
        await send(seller_obj, stats_view(seller_obj))
    mark_scores_dirty()
    return True


async def _sweep_crossed_orders(iid):
    while True:
        if await _ge_sink_sweep(iid):
            continue
        best_bid = None
        for b in market_bids:
            if b["item"] != iid:
                continue
            if best_bid is None or (-b["price"], b["ts"], b["id"]) < (
                -best_bid["price"],
                best_bid["ts"],
                best_bid["id"],
            ):
                best_bid = b
        best_ask = None
        for a in market_orders:
            if a["item"] != iid:
                continue
            if best_ask is None or (a["price"], a["ts"], a["id"]) < (
                best_ask["price"],
                best_ask["ts"],
                best_ask["id"],
            ):
                best_ask = a
        if best_bid is None or best_ask is None:
            return
        if best_bid["buyer"].lower() == best_ask["seller"].lower():
            # A wash pair cannot fill, but it must not block other traders.
            # Look past it with the same own-deal guards the entry paths use.
            alt_bid = _best_bid_for_ask(iid, best_ask["seller"], best_ask["price"])
            if alt_bid is not None:
                best_bid = alt_bid
            else:
                alt_ask = _best_ask_for_bid(iid, best_bid["buyer"], best_bid["price"])
                if alt_ask is None:
                    return
                best_ask = alt_ask
        if best_bid["price"] < best_ask["price"]:
            return
        if best_bid["ts"] <= best_ask["ts"]:
            fill_price, via = best_bid["price"], "bid"
        else:
            fill_price, via = best_ask["price"], "ask"
        journal = _market_fill_begin(
            best_bid["buyer"],
            best_ask["seller"],
            iid,
            fill_price,
            refund=best_bid["price"] - fill_price,
            order=best_ask,
            bid=best_bid,
        )
        if journal is None:
            return
        market_bids.remove(best_bid)
        market_orders.remove(best_ask)
        mark_market_dirty()
        await _market_fill_refund(journal)
        buyer_obj = _online_player(best_bid["buyer"])
        seller_obj = _online_player(best_ask["seller"])
        await _settle_market_fill(
            buyer_obj,
            best_bid["buyer"],
            best_ask["seller"],
            iid,
            fill_price,
            via,
            journal,
        )
        _market_fill_finish(journal)
        if buyer_obj is not None:
            await send(
                buyer_obj,
                {
                    "type": "message",
                    "text": f"Your bid #{best_bid['id']} fills: {_iname(iid)} for {fill_price} gold.",
                },
            )
            await send(buyer_obj, stats_view(buyer_obj))
        if seller_obj is not None:
            await send(
                seller_obj,
                {
                    "type": "message",
                    "text": f"Your listing (order #{best_ask['id']}) fills a standing bid at {fill_price} gold.",
                },
            )
            await send(seller_obj, stats_view(seller_obj))
        mark_scores_dirty()


async def cmd_market_post(player, msg):
    iid = find_item_by_name(player.inventory, msg.get("item", ""))
    if not iid:
        await send(player, {"type": "error", "text": "You don't have that."})
        return
    price = _bounded_price(msg.get("price", 0) or 0)
    if price is None:
        await send(player, {"type": "error", "text": "That price is too large."})
        return
    if price <= 0:
        price = item_suggested_price(iid)
    entry = get_score_entry(player.name)
    slots = entry.get("market_slots", MARKET_ORDER_SLOTS_BASE)
    # Case-insensitive: variants share one score entry, so they share one
    # stall too (otherwise "Alice"+"alice" doubles the slot cap for free).
    # Asks and standing bids share the stall (#158).
    own_open = _own_open_orders(player.name)
    if own_open >= slots:
        nxt = market_slot_price(slots)
        await send(
            player,
            {
                "type": "error",
                "text": f"Market stall full ({own_open}/{slots}). Use market_expand (next slot {nxt} gold) or cancel an order.",
            },
        )
        return
    gathered = int(_gather_credits(player.name).get(iid, 0) or 0) > 0
    oid = next(_id_counter)
    ask = {
        "id": oid,
        "seller": player.name,
        "item": iid,
        "price": price,
        "ts": time.time(),
        "gathered": gathered,
    }
    equipped, armor, offhand = player.equipped, player.armor, player.offhand
    player.inventory.remove(iid)
    _spend_gathered(player, iid)
    if player.equipped == iid and iid not in player.inventory:
        player.equipped = None
    if player.armor == iid and iid not in player.inventory:
        player.armor = None
    if player.offhand == iid and iid not in player.inventory:
        player.offhand = None
    market_orders.append(ask)
    mark_scores_dirty()
    mark_market_dirty()
    if await _ge_sink_sweep(iid) and ask not in market_orders:
        return
    # Standing-bid sweep (#158): a new ask lifts the best resting bid at or
    # above its price (wash-proof: own bids never match). The resting bid
    # set the price, so the fill books at the BID price; the bidder prepaid
    # exactly that, so there is no refund.
    bid = _best_bid_for_ask(iid, player.name, price)
    journal = None
    if bid is not None:
        # Journal before the item leaves the pack: a failed write must leave
        # the ask unposted and the item in hand (#2109).
        journal = _market_fill_begin(
            bid["buyer"], player.name, iid, bid["price"], order=ask, bid=bid
        )
        if journal is None:
            market_orders.remove(ask)
            player.inventory.append(iid)
            player.equipped, player.armor, player.offhand = equipped, armor, offhand
            mark_market_dirty()
            await send(
                player, {"type": "error", "text": "The market is busy; try again."}
            )
            return
    if journal is not None:
        market_orders.remove(ask)
        market_bids.remove(bid)
        buyer_obj = _online_player(bid["buyer"])
        await _settle_market_fill(
            buyer_obj, bid["buyer"], player.name, iid, bid["price"], "bid", journal
        )
        _market_fill_finish(journal)
        if buyer_obj is not None:
            await send(
                buyer_obj,
                {
                    "type": "message",
                    "text": f"Your bid #{bid['id']} fills: {ITEM_DEFS.get(iid, {}).get('name', iid)} for {bid['price']} gold.",
                },
            )
            await send(buyer_obj, stats_view(buyer_obj))
        await send(
            player,
            {
                "type": "message",
                "text": f"Your listing (order #{oid}) fills a standing bid at {bid['price']} gold.",
            },
        )
        await send(player, stats_view(player))
        return
    await _sweep_crossed_orders(iid)
    await send(
        player,
        {
            "type": "message",
            "text": f"Listed {_iname(iid)} for {price} gold (order #{oid}).",
        },
    )
    await send(player, stats_view(player))


async def cmd_market_cancel(player, msg):
    oid = _row_id(msg.get("id"))
    if oid is None:
        await send(player, {"type": "error", "text": "market_cancel needs an 'id'."})
        return
    for o in list(market_orders):
        # Case-insensitive (same shared-identity reason as the fill check):
        # otherwise a variant-case seller's items strand un-cancellable.
        if o["id"] == oid and o["seller"].lower() == player.name.lower():
            market_orders.remove(o)
            # Same journal as an expiry: the ask leaves market.json while the
            # item lands in scores.json (#1873). A failed clean write stays
            # pending and returns the item on the next market save.
            banked = []
            returned = _settle_ask_returns([o], banked)
            mark_market_dirty()
            if not returned:
                text = (
                    f"Cancelled order #{oid}; "
                    f"{_iname(o['item'])} returns on the next save."
                )
            elif banked:
                text = (
                    f"Cancelled order #{oid}; pack full, "
                    f"{_iname(o['item'])} deposited in your item bank."
                )
            else:
                text = f"Cancelled order #{oid}."
            await send(player, {"type": "message", "text": text})
            await send(player, stats_view(player))
            return
    for b in list(market_bids):
        if b["id"] == oid and b["buyer"].lower() == player.name.lower():
            if player.room != "market":
                await send(
                    player,
                    {"type": "error", "text": "Bids are managed from the market room."},
                )
                return
            market_bids.remove(b)
            # Same journal as an expiry: the bid leaves market.json while the
            # refund lands in scores.json (#1829). A failed clean write stays
            # pending and pays on the next market save.
            refunded = _settle_bid_refunds([b])
            mark_market_dirty()
            text = (
                f"Cancelled bid #{oid} (escrow {b['price']} refunded)."
                if refunded
                else f"Cancelled bid #{oid} (escrow {b['price']} refunds on the next save)."
            )
            await send(player, {"type": "message", "text": text})
            await send(player, stats_view(player))
            return
    await send(player, {"type": "error", "text": f"No order #{oid} of yours."})


async def cmd_market_expand(player, msg):
    """Buy +1 market stall slot. Fee goes to the GM treasury (gold sink)."""
    entry = get_score_entry(player.name)
    slots = entry.get("market_slots", MARKET_ORDER_SLOTS_BASE)
    if slots >= MARKET_SLOTS_MAX:
        await send(
            player,
            {
                "type": "error",
                "text": f"Your market stall already has the maximum {MARKET_SLOTS_MAX} slots.",
            },
        )
        return
    price = market_slot_price(slots)
    if player.gold < price:
        await send(
            player,
            {
                "type": "error",
                "text": f"Next market slot costs {price} gold (you have {player.gold}).",
            },
        )
        return
    player.gold -= price
    _treasury_credit(price)
    entry["market_slots"] = slots + 1
    mark_scores_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": f"Market stall expanded to {slots + 1} slots for {price} gold (next: {market_slot_price(slots + 1)} gold).",
        },
    )
    await send(player, stats_view(player))


# A fill spans two stores: the market row leaves market.json while the payout
# and the goods land in scores.json. A crash in between sold the item and paid
# nobody (#1591). Each fill journals itself first; claims recorded in the paid
# entries make the settlement idempotent, and a sidecar stays until a scores
# save holds every claim, like the loader recovery journal.
MARKET_FILL_VERSION = 1
MARKET_FILL_SUFFIX = ".fill"
MARKET_FILL_CLAIMS = ("seller", "delivered", "refund")


def _market_fill_sidecar(claim):
    return f"{MARKET_FILE}{MARKET_FILL_SUFFIX}.{claim}"


def _market_fill_claims(entry):
    blob = json.dumps(
        [entry["seq"], entry["buyer"], entry["seller"], entry["item"], entry["price"]],
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        kind: hashlib.sha1(f"{kind}:{blob}".encode("utf-8")).hexdigest()[:16]
        for kind in MARKET_FILL_CLAIMS
    }


def _market_fill_begin(
    buyer_name,
    seller_name,
    iid,
    price,
    refund=0,
    order=None,
    bid=None,
    via="ask",
):
    """Journal a fill before its rows leave memory; None when it cannot."""
    if _finite_number(price) is None:
        # The tax and payout math is float-based; a huge price must not leave
        # a journal every restart would crash on.
        return None
    entry = {
        "version": MARKET_FILL_VERSION,
        "seq": time.time_ns(),
        "buyer": str(buyer_name),
        "seller": str(seller_name),
        "item": str(iid),
        "price": int(price),
        "refund": max(0, int(refund)),
        "order": order,
        "bid": bid,
    }
    if via == "sink":
        entry["sink"] = True
    entry["claims"] = _market_fill_claims(entry)
    path = _market_fill_sidecar(entry["claims"]["seller"])
    if not _atomic_json_write(path, entry, generations=0):
        return None
    entry["_path"] = path
    return entry


async def _market_fill_refund(journal):
    refund = journal["refund"]
    if refund <= 0:
        return
    entry = get_score_entry(journal["buyer"])
    claim = journal["claims"]["refund"]
    if _recovery_claimed(entry, claim):
        return
    _recovery_settle_begin((claim,))
    try:
        await credit_gold(journal["buyer"], refund)
        _recovery_record(entry, claim)
    finally:
        _recovery_settle_end((claim,))


def _market_fill_finish(journal):
    """Keep the sidecar until a scores save holds every claim it paid."""
    buyer = {} if journal.get("sink") else get_score_entry(journal["buyer"])
    seller = get_score_entry(journal["seller"])
    claims = {
        journal["claims"][kind]
        for kind in MARKET_FILL_CLAIMS
        if _recovery_claimed(buyer, journal["claims"][kind])
    }
    if _recovery_claimed(seller, journal["claims"]["seller"]):
        claims.add(journal["claims"]["seller"])
    _RECOVERY_APPLIED[journal["claims"]["seller"]] = (journal["_path"], claims)


def _read_market_fill(path):
    try:
        with open(path, encoding="utf-8") as handle:
            entry = json.load(handle)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(entry, dict) or entry.get("version") != MARKET_FILL_VERSION:
        return None
    if not isinstance(entry.get("seq"), int):
        return None
    for key in ("buyer", "seller", "item"):
        if not isinstance(entry.get(key), str) or not entry[key]:
            return None
    if not isinstance(entry.get("price"), int) or entry["price"] <= 0:
        return None
    if _finite_number(entry["price"]) is None:
        return None
    if (
        # The refund is excess bid escrow over the fill price, so it can
        # exceed the price itself; only the market bound applies.
        not isinstance(entry.get("refund"), int)
        or not 0 <= entry["refund"] <= MARKET_PRICE_MAX
    ):
        return None
    claims = entry.get("claims")
    if not isinstance(claims, dict) or not all(
        isinstance(claims.get(kind), str) for kind in MARKET_FILL_CLAIMS
    ):
        return None
    if claims != _market_fill_claims(entry):
        return None
    for key in ("order", "bid"):
        if entry.get(key) is not None and not isinstance(entry[key], dict):
            return None
    return entry


def _market_row_matches(held, row):
    """True when held is the same market row as row (id, item, ts, owner)."""
    if not isinstance(held, dict) or not isinstance(row, dict):
        return False
    if held.get("id") != row.get("id"):
        return False
    if held.get("item") != row.get("item"):
        return False
    # Not the price: a modified bid changed it in memory while the file
    # still holds the old one. ts identifies the row's lifetime.
    if held.get("ts") != row.get("ts"):
        return False
    owner = "buyer" if "buyer" in row else "seller"
    return held.get(owner) == row.get(owner)


def _market_drop_row(row, rows):
    """Drop the journaled row, never a different one that reused its id."""
    if not isinstance(row, dict):
        return
    for index, held in enumerate(rows):
        if _market_row_matches(held, row):
            del rows[index]
            return


def _market_row_saved(path):
    """True while any row of the fill is still in the saved market file.

    The fill sidecar may clear only after the market save drops every row it
    journaled (an ask, a bid, or both): a crash in between restores them and
    sells them a second time (#1961).
    """
    entry = _read_market_fill(path)
    if entry is None:
        return False
    rows = [
        (entry.get("order"), "orders"),
        (entry.get("bid"), "bids"),
    ]
    rows = [(row, key) for row, key in rows if isinstance(row, dict)]
    if not rows:
        return False
    try:
        with open(MARKET_FILE, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, RecursionError):
        # Cannot prove the rows are gone: keep the sidecar.
        return True
    saved = data if isinstance(data, dict) else {}
    for row, key in rows:
        held = saved.get(key)
        if not isinstance(held, list):
            return True
        if any(_market_row_matches(other, row) for other in held):
            return True
    return False


def _replay_market_fill(path, entry):
    """Finish a fill a crash interrupted before its payout was flushed."""
    held = set(entry["claims"].values())
    if entry.get("sink"):
        held.discard(entry["claims"]["delivered"])
    _recovery_settle_begin(held)
    try:
        return _replay_market_fill_rows(path, entry)
    finally:
        _recovery_settle_end(held)


def _replay_market_fill_rows(path, entry):
    _market_backup_stale()
    _market_drop_row(entry.get("bid"), market_bids)
    _market_drop_row(entry.get("order"), market_orders)
    sink = bool(entry.get("sink"))
    buyer = None if sink else get_score_entry(entry["buyer"])
    seller = get_score_entry(entry["seller"])
    if not _recovery_claimed(seller, entry["claims"]["seller"]):
        tax, payout = economy_rules.settle_sale(entry["price"], TAX_RATE, TAX_MINIMUM)
        _treasury_credit(tax, coffer_share=GE_COFFER_TAX_SPLIT)
        seller["gold_bank"] = seller.get("gold_bank", 0) + payout
        if sink:
            _ge_coffer_spend(entry["price"])
            _item_destroyed(1, "ge_sink")
            _ge_coffer_sunk(entry["item"])
        _recovery_record(seller, entry["claims"]["seller"])
    satisfied = {entry["claims"]["seller"]}
    if buyer is not None:
        if not _recovery_claimed(buyer, entry["claims"]["delivered"]):
            buyer.setdefault("item_bank", []).append(entry["item"])
            _recovery_record(buyer, entry["claims"]["delivered"])
        satisfied.add(entry["claims"]["delivered"])
        if entry["refund"] > 0:
            refund_claim = entry["claims"]["refund"]
            if not _recovery_claimed(buyer, refund_claim):
                buyer["gold_bank"] = buyer.get("gold_bank", 0) + entry["refund"]
                _recovery_record(buyer, refund_claim)
            # Already-claimed refunds must count too, or the sidecar never clears.
            satisfied.add(refund_claim)
    mark_scores_dirty()
    mark_market_dirty()
    _RECOVERY_APPLIED[entry["claims"]["seller"]] = (path, satisfied)
    return 1


def _bank_fill_claims(entry, player):
    """Record fill claims for payouts moving from the session into the bank.

    A pack and a purse are session state, so _settle_market_fill records no
    claim for them. The disconnect bank makes them durable, and the claims
    have to become durable with them or a surviving fill sidecar pays them
    again (#1960). The delivered claim follows the pack delivery, not the
    item: a buyer who consumed or sold it before disconnecting still received
    the fill, and skipping the claim there let a replay mint a second copy
    (#2012). player.pack_fill_claims proves the delivery happened.
    """
    pattern = glob.escape(MARKET_FILE) + MARKET_FILL_SUFFIX + ".*"
    recorded = False
    for path in sorted(glob.glob(pattern)):
        journal = _read_market_fill(path)
        if journal is None:
            continue
        claims = []
        if journal["seller"].lower() == player.name.lower():
            claims.append(journal["claims"]["seller"])
        delivered = journal["claims"]["delivered"]
        if (
            not journal.get("sink")
            and journal["buyer"].lower() == player.name.lower()
            and delivered in player.pack_fill_claims
            and not _recovery_claimed(entry, delivered)
        ):
            claims.append(delivered)
        for claim in claims:
            if _recovery_claimed(entry, claim):
                continue
            _recovery_settle_begin((claim,))
            try:
                _recovery_record(entry, claim)
            finally:
                _recovery_settle_end((claim,))
            recorded = True
    return recorded


def _bank_carried(player):
    """Park carried gold and items in the bank on disconnect."""
    entry = get_score_entry(player.name)
    banked = _bank_fill_claims(entry, player)
    if player.gold > 0:
        entry["gold_bank"] = entry.get("gold_bank", 0) + player.gold
        banked = True
    if player.inventory:
        entry.setdefault("item_bank", []).extend(player.inventory)
        banked = True
    if banked:
        mark_scores_dirty()


def _replay_market_fills():
    entries = []
    pattern = glob.escape(MARKET_FILE) + MARKET_FILL_SUFFIX + ".*"
    for path in sorted(glob.glob(pattern)):
        entry = _read_market_fill(path)
        if entry is None:
            print(
                f"Warning: could not replay market fill journal "
                f"{os.path.basename(path)}"
            )
            continue
        entries.append((entry["seq"], path, entry))
    for _seq, path, entry in sorted(entries):
        _replay_market_fill(path, entry)


async def _settle_market_fill(
    buyer, buyer_name, seller_name, iid, price, via, journal=None
):
    """Settle one indivisible stack-lot fill at `price` (the resting side set
    it: `via` is 'bid' when a resting bid is lifted, 'ask' when a resting ask
    is taken). Gold movement for the trade itself stays with the caller
    (buyers pay now, bid escrow was prepaid); this handles tax, seller
    payout, buyer delivery (item_bank when the buyer is offline or pack-full),
    history, and both sides' trade score."""
    _market_backup_stale()
    sink = via == "sink"
    # Commercial rounding, documented (#195.8): half away from zero, not
    # Python's banker's half-even (round(2.5) == 2 surprises sellers), and
    # the tax never eats the whole price -- 1g trades used to pay the
    # seller 0. Conservation holds: tax + payout == price, always.
    tax, seller_payout = economy_rules.settle_sale(price, TAX_RATE, TAX_MINIMUM)
    _treasury_credit(tax, coffer_share=GE_COFFER_TAX_SPLIT)
    buyer_entry = None if sink else get_score_entry(buyer_name)
    seller_entry = get_score_entry(seller_name)
    seller_entry["tax_paid"] = seller_entry.get("tax_paid", 0.0) + tax
    # credit_gold pays live sellers directly (spendable immediately) and
    # banks it for offline ones.
    seller_claim = journal["claims"]["seller"] if journal else None
    if seller_claim is None or not _recovery_claimed(seller_entry, seller_claim):
        await credit_gold(seller_name, seller_payout)
        # A live purse is session state, so a claim there would outlive its
        # payout after a crash. The bank is durable and takes the claim.
        if seller_claim is not None and _online_player(seller_name) is None:
            _recovery_settle_begin((seller_claim,))
            try:
                _recovery_record(seller_entry, seller_claim)
            finally:
                _recovery_settle_end((seller_claim,))
    if sink:
        # The coffer pays the ask and deletes the item instead of delivering
        # it, so no buyer claim, trade history or score/XP is recorded.
        _ge_coffer_spend(price)
        _item_destroyed(1, "ge_sink")
        _ge_coffer_sunk(iid)
        await broadcast_gm(
            {
                "type": "ge_sink",
                "item": ITEM_DEFS.get(iid, {}).get("name", iid),
                "price": price,
                "seller": seller_name,
                "coffer": round(ge_coffer["gold"], 2),
                "quota_left": _ge_coffer_quota_left(iid),
            }
        )
        mark_scores_dirty()
        return
    delivered = False
    if buyer is not None and not _pack_full(buyer):
        buyer.inventory.append(iid)
        delivered = True
        if journal is not None:
            # The claim is recorded at disconnect, but only for a delivery
            # this session actually made (#2012).
            buyer.pack_fill_claims.add(journal["claims"]["delivered"])
    if not delivered:
        # Offline or pack-full buyer: the item waits in their bank, handed
        # over at login (escrow already covered the price).
        buyer_entry.setdefault("item_bank", []).append(iid)
        if journal is not None:
            delivered_claim = journal["claims"]["delivered"]
            _recovery_settle_begin((delivered_claim,))
            try:
                _recovery_record(buyer_entry, delivered_claim)
            finally:
                _recovery_settle_end((delivered_claim,))
    # Untaxed fills are not trade telemetry: a price-1 wash earns nothing and
    # must not raise trade_count or evict real rows from the bounded history
    # (#2454). Every taxed fill stays here; the reward below is the subset
    # above the floor.
    if tax > 0:
        buyer_entry["trades_completed"] = buyer_entry.get("trades_completed", 0) + 1
        market_history.append(
            {
                "time": time.strftime("%H:%M:%S"),
                "ts": time.time(),
                "buyer": buyer_name,
                "seller": seller_name,
                "item": ITEM_DEFS.get(iid, {}).get("name", iid),
                economy_rules.HISTORY_PRICE: price,
                economy_rules.HISTORY_TAX: tax,
                economy_rules.HISTORY_PAYOUT: seller_payout,
                "via": via,
            }
        )
        while len(market_history) > MARKET_HISTORY_SIZE:
            del market_history[0]
    mark_scores_dirty()
    # Trade score (#352, moderated R3): filling an order is real
    # value-add (liquidity for the seller, goods for the buyer). Wash-proof:
    # self-deals are refused at every entry (#188), circular wash burns tax
    # per leg, and award_points still runs every award through variety x
    # diminish. A two-account wash only burns the tax, so the reward comes
    # out of the tax and never exceeds it (#2381, #2453): the whole tax is
    # split between score and XP and between the two sides. Dropping the
    # flat floor from the budget zeroed the median 2g trade (tax 1), which
    # starved ordinary traders of XP, so the floor counts as the tax it is.
    earned = int(tax)
    if earned > 0:
        score_budget = earned // 2
        xp_budget = earned - score_budget
        buyer_score = score_budget // 2
        seller_score = score_budget - buyer_score
        buyer_xp = xp_budget // 2
        seller_xp = xp_budget - buyer_xp
        if buyer_score:
            if buyer is not None:
                await award_points(buyer, buyer_score, "made a market purchase")
            else:
                await award_points_to_name(
                    buyer_name, buyer_score, "made a market purchase"
                )
        if buyer_xp:
            await award_xp(buyer_name, buyer_xp, "made a market purchase")
        if seller_score:
            await award_points_to_name(seller_name, seller_score, "made a market sale")
        if seller_xp:
            await award_xp(seller_name, seller_xp, "made a market sale")


async def cmd_market_buy(player, msg):
    oid = msg.get("id", None)
    choice = None
    if oid is not None:
        oid = _row_id(oid)
        if oid is None:
            await send(player, {"type": "error", "text": f"No order #{msg.get('id')}."})
            return
        for o in market_orders:
            if o["id"] == oid:
                choice = o
                break
        if not choice:
            await send(player, {"type": "error", "text": f"No order #{oid}."})
            return
        # Same self-deal rule as auto-buy: buying your own listing would
        # mint score/XP to yourself for just the tax cost (#188).
        # Case-insensitive: "Alice" and "alice" share one score entry.
        if choice["seller"].lower() == player.name.lower():
            await send(
                player, {"type": "error", "text": f"Order #{oid} is your own listing."}
            )
            return
    else:
        affordable = [
            o
            for o in market_orders
            if o["seller"].lower() != player.name.lower() and player.gold >= o["price"]
        ]
        if not affordable:
            await send(player, {"type": "error", "text": "No affordable orders."})
            return
        choice = min(affordable, key=lambda o: o["price"])
    if player.gold < choice["price"]:
        await send(player, {"type": "error", "text": "You can't afford that."})
        return
    if _pack_full(player):
        await send(player, {"type": "error", "text": _pack_full_error()})
        return
    price = choice["price"]
    journal = _market_fill_begin(
        player.name, choice["seller"], choice["item"], price, order=choice
    )
    if journal is None:
        await send(player, {"type": "error", "text": "The market is busy; try again."})
        return
    player.gold -= price
    market_orders.remove(choice)
    mark_scores_dirty()
    mark_market_dirty()
    await send(
        player,
        {
            "type": "message",
            "text": f"You buy {ITEM_DEFS.get(choice['item'], {}).get('name', choice['item'])} for {price} gold.",
        },
    )
    await _settle_market_fill(
        player, player.name, choice["seller"], choice["item"], price, "ask", journal
    )
    _market_fill_finish(journal)
    await send(player, stats_view(player))


async def cmd_market_buy_order(player, msg):
    if player.room != "market":
        await send(
            player, {"type": "error", "text": "Bids are managed from the market room."}
        )
        return
    iid = find_item_by_name(list(ITEM_DEFS.keys()), str(msg.get("item", "")))
    if not iid:
        await send(player, {"type": "error", "text": "No such item."})
        return
    price = _bounded_price(msg.get("price", 0) or 0)
    if price is None:
        await send(player, {"type": "error", "text": "That bid price is too large."})
        return
    if price <= 0:
        price = item_suggested_price(iid)
    fee = _broker_fee(price, BROKER_FEE_PCT)
    entry = get_score_entry(player.name)
    slots = entry.get("market_slots", MARKET_ORDER_SLOTS_BASE)
    own_open = _own_open_orders(player.name)
    if own_open >= slots:
        nxt = market_slot_price(slots)
        await send(
            player,
            {
                "type": "error",
                "text": f"Market stall full ({own_open}/{slots}). Use market_expand (next slot {nxt} gold) or cancel an order.",
            },
        )
        return
    if player.gold < price + fee:
        await send(
            player,
            {
                "type": "error",
                "text": f"You need {price + fee} gold (bid {price} + broker fee {fee}).",
            },
        )
        return
    oid = next(_id_counter)
    bid = {
        "id": oid,
        "buyer": player.name,
        "item": iid,
        "price": price,
        "ts": time.time(),
    }
    # Creation sweep (#158): a new bid lifts the cheapest resting ask at or
    # below its price (wash-proof: own asks never match). The resting ask
    # set the price, so the fill books at the ASK price and the bidder is
    # refunded the difference from prepaid escrow.
    ask = _best_ask_for_bid(bid["item"], bid["buyer"], price)
    journal = None
    if ask is not None:
        # Journal before the purse is charged: a failed write must leave the
        # gold and the stall untouched (#2109).
        journal = _market_fill_begin(
            player.name,
            ask["seller"],
            iid,
            ask["price"],
            refund=price - ask["price"],
            order=ask,
            bid=bid,
        )
        if journal is None:
            await send(
                player, {"type": "error", "text": "The market is busy; try again."}
            )
            return
    player.gold -= price + fee
    _treasury_credit(fee)
    market_bids.append(bid)
    mark_scores_dirty()
    mark_market_dirty()
    if journal is not None:
        market_bids.remove(bid)
        market_orders.remove(ask)
        await _market_fill_refund(journal)
        seller_obj = _online_player(ask["seller"])
        await _settle_market_fill(
            player, player.name, ask["seller"], iid, ask["price"], "ask", journal
        )
        _market_fill_finish(journal)
        if seller_obj is not None:
            await send(
                seller_obj,
                {
                    "type": "message",
                    "text": f"Your listing (order #{ask['id']}) fills a standing bid at {ask['price']} gold.",
                },
            )
            await send(seller_obj, stats_view(seller_obj))
        await send(
            player,
            {
                "type": "message",
                "text": f"Your bid #{oid} fills immediately at {ask['price']} gold.",
            },
        )
        await send(player, stats_view(player))
        return
    await _sweep_crossed_orders(iid)
    iname = ITEM_DEFS.get(iid, {}).get("name", iid)
    await send(
        player,
        {
            "type": "message",
            "text": f"Bid #{oid}: buying {iname} for {price} gold (fee {fee}).",
        },
    )
    await send(player, stats_view(player))


async def cmd_market_buy_modify(player, msg):
    if player.room != "market":
        await send(
            player, {"type": "error", "text": "Bids are managed from the market room."}
        )
        return
    oid = _row_id(msg.get("id"))
    bid = None
    for b in market_bids:
        if b["id"] == oid and b["buyer"].lower() == player.name.lower():
            bid = b
            break
    if bid is None:
        await send(player, {"type": "error", "text": f"No bid #{msg.get('id')}."})
        return
    new_price = _bounded_price(msg.get("price", 0) or 0)
    if new_price is None:
        await send(player, {"type": "error", "text": "That bid price is too large."})
        return
    if new_price <= 0:
        new_price = item_suggested_price(bid["item"])
    fee = _broker_fee(new_price, RELIST_FEE_PCT)
    old_price = bid["price"]
    if player.gold + old_price < new_price + fee:
        await send(
            player,
            {
                "type": "error",
                "text": f"You need {new_price + fee} gold (bid {new_price} + relist fee {fee}).",
            },
        )
        return
    # Modify keeps id and queue position; sweep once like a new bid.
    ask = _best_ask_for_bid(bid["item"], bid["buyer"], new_price)
    journal = None
    if ask is not None:
        # Journal before the escrow and the fee move: a failed write must
        # leave the bid and the purse untouched (#2109). The row is matched
        # by id, item, ts and owner, not price, so the old price is fine.
        journal = _market_fill_begin(
            player.name,
            ask["seller"],
            bid["item"],
            ask["price"],
            refund=new_price - ask["price"],
            order=ask,
            bid=bid,
        )
        if journal is None:
            await send(
                player, {"type": "error", "text": "The market is busy; try again."}
            )
            return
    player.gold += old_price - new_price - fee
    _treasury_credit(fee)
    bid["price"] = new_price
    mark_scores_dirty()
    mark_market_dirty()
    if journal is not None:
        market_bids.remove(bid)
        market_orders.remove(ask)
        await _market_fill_refund(journal)
        seller_obj = _online_player(ask["seller"])
        await _settle_market_fill(
            player,
            player.name,
            ask["seller"],
            bid["item"],
            ask["price"],
            "ask",
            journal,
        )
        _market_fill_finish(journal)
        if seller_obj is not None:
            await send(
                seller_obj,
                {
                    "type": "message",
                    "text": f"Your listing (order #{ask['id']}) fills a standing bid at {ask['price']} gold.",
                },
            )
            await send(seller_obj, stats_view(seller_obj))
        await send(
            player,
            {
                "type": "message",
                "text": f"Your bid #{oid} fills immediately at {ask['price']} gold.",
            },
        )
        await send(player, stats_view(player))
        return
    await _sweep_crossed_orders(bid["item"])
    await send(
        player,
        {
            "type": "message",
            "text": f"Bid #{oid} now {new_price} gold (relist fee {fee}).",
        },
    )
    await send(player, stats_view(player))


# ---------------------------------------------------------------------------
# GM commands (treasury-priced, loopback GM stream only)
# ---------------------------------------------------------------------------


def _is_gm(player):
    if isinstance(player, GMStream):
        return True
    return (getattr(player, "name", "") or "").startswith("GM")


async def _spend_tax(player, cost, what, transfers=False):
    global tax_treasury
    if tax_treasury < cost:
        await send(
            player,
            {
                "type": "error",
                "text": f"GM: insufficient treasury for {what} ({cost} needed, {round(tax_treasury,2)} available).",
            },
        )
        return False
    tax_treasury = round(tax_treasury - cost, 2)
    if not transfers:
        # A GM service (buff, spawn, heal, slay, announce) consumes the coins.
        # A reward moves them to a player or a commission escrow instead.
        _gold_destroyed(cost, "gm")
    mark_scores_dirty()
    return True


async def cmd_gm_reward(player, msg):
    gold = msg.get("gold", None)
    item = msg.get("item", None)
    if gold is not None:
        try:
            gold = int(gold)
        except (TypeError, ValueError):
            gold = 0
        if gold <= 0:
            await send(
                player,
                {"type": "error", "text": "gm_reward needs a positive 'gold' amount."},
            )
            return
        target = msg.get("player", "")
        if not isinstance(target, str) or not target.strip():
            # Non-string names crash find_player_anywhere after the debit.
            await send(
                player,
                {
                    "type": "error",
                    "text": "gm_reward needs a non-empty string 'player' for gold.",
                },
            )
            return
        if not await _spend_tax(player, gold, f"reward {gold}g", transfers=True):
            return
        # Exact name only: a GM typing "Alice" must not credit an earlier-
        # connected "Alice2" by substring match.
        p = find_player_exact(target)
        if p:
            p.gold += gold
            await send(p, stats_view(p))
            await send(
                p, {"type": "message", "text": f"The GM grants you {gold} gold."}
            )
        else:
            entry = get_score_entry(target)
            entry["gold_bank"] = entry.get("gold_bank", 0) + gold
            mark_scores_dirty()
        await send(
            player,
            {
                "type": "message",
                "text": f"GM: rewarded {gold} gold to {target or '?'}. Treasury now {round(tax_treasury,2)}.",
            },
        )
        return
    if item:
        iid = find_item_by_name(list(ITEM_DEFS.keys()), str(item))
        if not iid:
            await send(player, {"type": "error", "text": f"Unknown item '{item}'."})
            return
        cost = ITEM_DEFS.get(iid, {}).get("value", 1) or 1
        target = msg.get("player", "")
        room = msg.get("room", "")
        # Exact name only, like the gold branch: "Alice" must not grant to
        # an earlier-connected "Alice2" (#1348).
        p = find_player_exact(target) if target else None
        if target and not p:
            await send(
                player, {"type": "error", "text": f"Player '{target}' not found."}
            )
            return
        if not target and not (room and room in ROOMS):
            await send(
                player,
                {
                    "type": "error",
                    "text": "gm_reward needs a 'player' or 'room' for items.",
                },
            )
            return
        if not await _spend_tax(player, cost, f"reward item {iid}"):
            return
        if p:
            p.inventory.append(iid)
            _item_created(1, "gm")
            await send(p, stats_view(p))
        elif room:
            _add_ground(room, iid)
            _item_created(1, "gm")
            await sync_room(room)
        await send(
            player,
            {
                "type": "message",
                "text": f"GM: rewarded {iid} ({cost} tax spent). Treasury now {round(tax_treasury,2)}.",
            },
        )
        return
    await send(player, {"type": "error", "text": "gm_reward needs 'gold' or 'item'."})


async def cmd_gm_buff(player, msg):
    kind = str(msg.get("type", "")).lower()
    if kind not in ("xp", "gold"):
        await send(player, {"type": "error", "text": "gm_buff needs 'type' xp|gold."})
        return
    try:
        minutes = int(msg.get("minutes", 5))
    except (TypeError, ValueError):
        minutes = 5
    minutes = max(1, min(60, minutes))
    cost = economy_rules.gm_buff_cost(minutes, GM_BUFF_COST_PER_MINUTE)
    if not await _spend_tax(player, cost, f"{kind} buff x{minutes}m"):
        return
    buffs[kind] = time.time() + minutes * 60
    await send(
        player,
        {
            "type": "message",
            "text": f"GM: {kind.upper()}x2 world event for {minutes}m. Treasury now {round(tax_treasury,2)}.",
        },
    )
    await broadcast_all(
        {
            "type": "message",
            "text": f"World event: double {kind} for {minutes} minutes!",
        }
    )


async def cmd_gm_boss(player, msg):
    room = msg.get("room", "")
    if room not in ROOMS:
        await send(player, {"type": "error", "text": f"Unknown room '{room}'."})
        return
    try:
        strength = int(msg.get("strength", 1))
    except (TypeError, ValueError):
        strength = 1
    strength = max(1, min(5, strength))
    cost = economy_rules.gm_boss_cost(strength, GM_BOSS_COST_PER_STRENGTH)
    if not await _spend_tax(player, cost, f"boss s{strength}"):
        return
    bid = f"boss_{next(_id_counter)}"
    npcs[bid] = {
        "id": bid,
        "name": f"Elite Menace {strength}*",
        "room": room,
        "hp": 30 + 40 * strength,
        "max_hp": 30 + 40 * strength,
        "attack": 5 + 4 * strength,
        "hostile": True,
        "behavior": "idle",
        "loot": ["healing_herb"],
        "gold": 10 * strength,
        "respawn_seconds": 0,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
        "state": "IDLE",
        "spawn_room": room,
        "target": None,
    }
    await sync_room(room)
    await send(
        player,
        {
            "type": "message",
            "text": f"GM: Elite {strength}* menace spawned in {room}. Treasury now {round(tax_treasury,2)}.",
        },
    )


async def cmd_gm_announce(player, msg):
    text = (msg.get("text") or "").strip()
    if not text:
        await send(player, {"type": "error", "text": "gm_announce needs 'text'."})
        return
    if not await _spend_tax(player, GM_ANNOUNCE_COST, "announce"):
        return
    await broadcast_all({"type": "message", "text": f"ANNOUNCEMENT: {text[:200]}"})
    await send(player, {"type": "message", "text": "GM: announcement sent."})


async def cmd_gm_heal(player, msg):
    name = (msg.get("player") or "").strip()
    if not name:
        await send(player, {"type": "error", "text": "gm_heal needs a 'player' name."})
        return
    target = find_player_anywhere(name)
    if not target or not target.logged_in:
        await send(player, {"type": "error", "text": f"'{name}' is not online."})
        return
    missing = target.max_hp - target.hp
    if missing <= 0:
        await send(
            player,
            {
                "type": "error",
                "text": f"{target.name} is already at full HP (no charge).",
            },
        )
        return
    cost = economy_rules.gm_heal_cost(missing, GM_HEAL_COST_PER_HP)
    if not await _spend_tax(player, cost, f"heal {target.name}"):
        return
    target.hp = target.max_hp
    await send(target, stats_view(target))
    await send(
        target, {"type": "message", "text": "The GM restores you to full health."}
    )
    await send(
        player,
        {"type": "message", "text": f"GM: {target.name} healed ({cost} tax spent)."},
    )


async def cmd_gm_teleport(player, msg):
    name = (msg.get("player") or "").strip()
    room = (msg.get("room") or "").strip()
    if not name or room not in ROOMS:
        await send(
            player,
            {
                "type": "error",
                "text": "gm_teleport needs a 'player' and a valid 'room'.",
            },
        )
        return
    target = find_player_anywhere(name)
    if not target or not target.logged_in:
        await send(player, {"type": "error", "text": f"'{name}' is not online."})
        return
    if target.room == room:
        await send(
            player,
            {
                "type": "error",
                "text": f"{target.name} is already in {room} (no charge).",
            },
        )
        return
    if len(players_in_room(room)) >= MAX_PLAYERS_PER_ROOM:
        await send(player, {"type": "error", "text": f"{room} is full."})
        return
    if not await _spend_tax(player, GM_TELEPORT_COST, f"teleport {target.name}"):
        return
    match = match_for_player(target)
    if match is not None:
        # _arena_live counts by login, not room: without a forfeit the mover
        # dodges attacks and wins on the clock. Forfeit before changing room.
        await _arena_forfeit(match, target, "was teleported out")
    remove_member(target)
    target.room = room
    add_member(target)
    await send(target, room_view(target.room))
    await send(target, stats_view(target))
    await send(
        player, {"type": "message", "text": f"GM: {target.name} teleported to {room}."}
    )


async def cmd_gm_slay(player, msg):
    target = (msg.get("target") or "").strip().lower()
    if not target:
        await send(player, {"type": "error", "text": "gm_slay needs a 'target'."})
        return
    matches = [
        n
        for n in all_npcs()
        if n.get("alive")
        and (target in n["name"].lower() or target in str(n["id"]).lower())
    ]
    if not matches:
        await send(
            player, {"type": "error", "text": f"No living NPC matches '{target}'."}
        )
        return
    if len(matches) > 1 and target not in [str(m["id"]).lower() for m in matches]:
        names = ", ".join(m["name"] for m in matches[:5])
        await send(
            player,
            {
                "type": "error",
                "text": f"Ambiguous target '{target}': {names}. Be more specific.",
            },
        )
        return
    npc = next((m for m in matches if str(m["id"]).lower() == target), matches[0])
    cost = economy_rules.gm_slay_cost(
        npc.get("max_hp", 10), GM_SLAY_COST_PER_HP, GM_SLAY_MIN_COST
    )
    if not await _spend_tax(player, cost, f"slay {npc['name']}"):
        return
    npc["alive"] = False
    npc["respawn_at"] = _npc_respawn_at(npc, default_seconds=60)
    # A GM boss has respawn_seconds 0, so nothing would ever revive this row.
    # The attack kill path drops boss entries too (#2318).
    if str(npc["id"]).startswith("boss_") and npc["respawn_at"] is None:
        npcs.pop(npc["id"], None)
    for loot_id in npc.get("loot", []):
        _add_ground(npc["room"], loot_id)
        _item_created(1, "loot")
    await broadcast_room(
        npc["room"],
        {"type": "combat", "text": f"Divine lightning strikes {npc['name']} dead."},
    )
    await sync_room(npc["room"])
    # GM kills never auto-unseal: floor clears (unseal, credit, delver
    # progress) require earned contribution through the kill path. Slain
    # guards respawn on their normal timer for a legitimate clear.
    await send(
        player,
        {
            "type": "message",
            "text": f"GM: {npc['name']} slain ({cost} tax spent)."
            + f" Treasury now {round(tax_treasury, 2)}.",
        },
    )


async def cmd_gm_kick(player, msg):
    """Disconnect a player. Free -- moderation, not economy."""
    name = (msg.get("player") or "").strip()
    if not name:
        await send(player, {"type": "error", "text": "gm_kick needs a 'player' name."})
        return
    target = find_player_anywhere(name)
    if not target or not target.logged_in:
        await send(
            player, {"type": "error", "text": f"'{name}' is not online to kick."}
        )
        return
    reason = (msg.get("reason") or "kicked by the GM").strip() or "kicked by the GM"
    if not await _spend_tax(player, 0, f"kick {target.name}"):
        return
    await send(
        target,
        {"type": "message", "text": f"You have been kicked by the GM ({reason})."},
    )
    await send(
        player, {"type": "message", "text": f"GM: {target.name} kicked ({reason})."}
    )
    await asyncio.sleep(0.2)
    await target.ws.close()


async def broadcast_all(payload):
    for p in list(players.values()):
        if p.logged_in:
            await send(p, payload)


GM_MAX_STREAMS = 8
GM_MAX_PEER_STREAMS = 2
GM_MAX_FRAME_BYTES = 64 * 1024
GM_MAX_QUEUE = 8

GM_STREAMS = set()


def _gm_peer_host(ws):
    """Remote host of a GM socket, "?" when it is missing or malformed."""
    try:
        peer = getattr(ws, "remote_address", None)
        if isinstance(peer, (tuple, list)) and peer:
            return str(peer[0])
        return "?" if peer is None else str(peer)
    except Exception:
        return "?"


async def broadcast_gm(payload):
    for stream in list(GM_STREAMS):
        await send(stream, payload)


# --- GM stream (dedicated WebSocket port, loopback-only) ---------------


class GMStream:
    """Minimal player-like object for the GM-only WebSocket stream."""

    __slots__ = ("id", "name", "outbound", "outbound_bytes", "outbound_event", "ws")

    def __init__(self, ws):
        self.ws = ws
        self.id = next(_id_counter)
        self.name = "<gm-dashboard>"
        self.outbound = deque(maxlen=OUTBOUND_QUEUE_MAX)
        self.outbound_bytes = 0
        self.outbound_event = asyncio.Event()


def tables_payload():
    """Snapshot of server table sizes + treasury for soak correctness gates
    (loopback GM stream only; game clients never see this)."""
    open_c = sum(1 for c in _commissions.values() if c.get("status") == "open")
    term_c = sum(
        1
        for c in _commissions.values()
        if c.get("status") in COMMISSION_TERMINAL_STATUSES
    )
    dungeon_gold = sum(
        1 for rid in room_gold if isinstance(rid, str) and rid.startswith("d_")
    )
    payload = {
        "type": "tables",
        "commissions_open": open_c,
        "commissions_terminal": term_c,
        "market_orders": len(market_orders),
        "pending_invites": len(_pending_party_invites),
        "dungeon_gold_keys": dungeon_gold,
        "treasury": round(tax_treasury, 2),
        "treasury_lifetime": round(tax_collected_lifetime, 2),
        "players_online": len(players),
        "bank": _bank_snapshot(),
        "craft": _craft_ledger_snapshot(),
        "ledger": _ledger_snapshot(),
        "guilds": guild_telemetry(),
        "acquisition": _acquisition_snapshot(),
        "npc_ai": _npc_ai_snapshot(),
        "intel": _intel_snapshot(),
    }
    if ge_coffer["gold"] > 0 or ge_coffer["sunk_lifetime"] > 0:
        payload["ge_coffer"] = _ge_coffer_snapshot()
    return payload


async def cmd_gm_tables(player, msg):
    await send(player, tables_payload())


async def cmd_gm_companion_grant(player, msg):
    name = str(msg.get("player") or "").strip()
    species = str(msg.get("species") or "").strip()
    if not name:
        await send(
            player,
            {"type": "error", "text": "gm_companion_grant needs a 'player' name."},
        )
        return
    if species not in COMPANIONS:
        choices = ", ".join(sorted(COMPANIONS))
        await send(
            player,
            {
                "type": "error",
                "text": f"Unknown companion species '{species}'. Choose: {choices}.",
            },
        )
        return
    target = find_player_anywhere(name)
    canonical = target.name if target else name
    store = _companion_store(canonical, create=True)
    if store is None:
        await send(player, {"type": "error", "text": "Companion table is full."})
        return
    if store.get("companions"):
        await send(
            player, {"type": "error", "text": f"{canonical} already has a companion."}
        )
        return
    rec = _normalize_companion_record(
        {
            "species": species,
            "name": msg.get("name") or COMPANIONS[species].get("name") or species,
            "level": 1,
            "hp": COMPANIONS[species].get("base_hp", 20),
            "acquired_at": time.time(),
        }
    )
    if rec is None:
        await send(player, {"type": "error", "text": "Could not build that companion."})
        return
    store["companions"] = [rec]
    store["active"] = 0
    store["updated_at"] = time.time()
    mark_companions_dirty()
    ACQUISITION_STATS["adoptions"]["gm"] += 1
    if target:
        await send(
            target,
            {
                "type": "message",
                "text": f"The GM grants you a companion: {rec['name']}.",
            },
        )
    await send(
        player,
        {
            "type": "message",
            "text": f"GM: granted {rec['name']} ({species}) to {canonical}.",
        },
    )


def _gm_origin_ok(ws):
    """True when the browser Origin (if any) names this machine's GM stream.

    No Origin means a non-browser GM client (CLI tool); loopback Origins are
    the operator's own dashboard. Anything else fails closed.
    """
    headers = getattr(getattr(ws, "request", None), "headers", None)
    if headers is None:
        return False
    origin = str(headers.get("Origin") or "").strip()
    if not origin:
        return True
    return _loopback_origin(origin)


async def handle_gm_connection(ws):
    # Loopback-only gate. remote_address is a (host, port) tuple on the
    # websockets versions we run; parse defensively and fail closed.
    # _loopback_peer decides what loopback means, so this gate and the
    # dashboard accept the same peers. remote_address is never a hostname,
    # so "localhost" here is a malformed peer and stays refused.
    host = _gm_peer_host(ws)
    if host == "localhost" or not _loopback_peer(host) or not _gm_origin_ok(ws):
        try:
            await ws.close()
        except Exception:
            pass
        return
    if (
        len(GM_STREAMS) >= GM_MAX_STREAMS
        or sum(
            _gm_peer_host(getattr(stream, "ws", None)) == host for stream in GM_STREAMS
        )
        >= GM_MAX_PEER_STREAMS
    ):
        try:
            await ws.close()
        except Exception:
            pass
        return
    player = GMStream(ws)
    GM_STREAMS.add(player)
    writer_task = asyncio.create_task(_outbound_writer(player))
    try:
        await GMPort(player).serve(ws)
    except Exception:
        pass
    finally:
        GM_STREAMS.discard(player)
        writer_task.cancel()
        try:
            await writer_task
        except (asyncio.CancelledError, Exception):
            pass


# ---------------------------------------------------------------------------
# Arena ratings: a zero-sum Elo ladder in its own file (#653)
# ---------------------------------------------------------------------------
# One delta is computed from the mean rating of each side and the other is
# its negation, so a match cannot mint or destroy rating. The floor is the
# one place that property bends, so the clamp is counted instead of hidden:
# a probe can assert conservation over clamp-free matches rather than flake
# the first time a 100-rated bot loses.
ARENA_VERSION = 1
ARENA_RATING_DEFAULT = 1000.0
ARENA_RATING_FLOOR = 100.0
ARENA_K = 32.0
ARENA_HISTORY_MAX = 200
ARENA_RATINGS_MAX = 5000
ARENA_COUNT_MAX = 1000000
ARENA_SAVE_SECONDS = 5.0
ARENA_LADDER_SHOW = 20
ARENA_LADDER_MIN_MATCHES = 5
ARENA_LIVE_SHOW = 20
ARENA_RECENT_SHOW = 10

ARENA_FILE_BLOCKED = False
_arena_dirty = False
_ARENA_RECOVERED_FROM_BACKUP = False

# A rating row's persisted scalars. _arena_num defaults each one, so a
# wrong-typed value silently rewrites as the default on the next save.
_ARENA_ROW_SCALARS = tuple(
    (key, _is_number)
    for key in ("rating", "peak", "wins", "losses", "draws", "matches", "last_played")
)


def mark_arena_dirty():
    DURABLE.mark_dirty("arena")


def _arena_num(value, default=0.0):
    """A finite float or the default.

    json.load accepts NaN and Infinity, and a stored "inf" rating would keep
    winning every comparison forever, so non-finite input is a failed read
    rather than a value.
    """
    number = _finite_number(value)
    return default if number is None else number


def _arena_count(value):
    """A persisted counter: finite, non-negative, bounded.

    int() would raise on nan and build a 1000-bit integer from 1e300; a
    corrupt row must cost its own field, not the server's startup.
    """
    return max(0, min(int(_arena_num(value, 0)), ARENA_COUNT_MAX))


def _normalize_rating_row(key, rec):
    """One ladder row from disk, or None when it cannot be trusted."""
    if not isinstance(rec, dict):
        return None
    name = str(rec.get("name") or rec.get("display_name") or key or "").strip()
    if not name:
        return None
    rating = max(
        ARENA_RATING_FLOOR, _arena_num(rec.get("rating"), ARENA_RATING_DEFAULT)
    )
    return {
        "name": name,
        "rating": rating,
        "peak": max(rating, _arena_num(rec.get("peak"), rating)),
        "wins": _arena_count(rec.get("wins")),
        "losses": _arena_count(rec.get("losses")),
        "draws": _arena_count(rec.get("draws")),
        "matches": _arena_count(rec.get("matches")),
        "last_played": max(0.0, _arena_num(rec.get("last_played"), 0.0)),
    }


def _decode_arena(data, source, path):
    ratings = {}
    raw_ratings = data.get("ratings")
    if _torn_collection(data, "ratings", dict, source):
        return durable_state.RETRY
    if isinstance(raw_ratings, dict):
        for key, rec in raw_ratings.items():
            torn = _wrong_typed(rec, _ARENA_ROW_SCALARS)
            if torn is not None and _torn_row(
                source, path, torn, (ARENA_VERSION,), f"arena row {key!r}"
            ):
                return durable_state.RETRY
            row = _normalize_rating_row(key, rec)
            if row is None:
                continue
            folded = str(key).lower()
            if folded in ratings:
                print(
                    f"Warning: {os.path.basename(source)} duplicate arena key "
                    f"{folded!r} from {key!r}; keeping the first entry"
                )
                continue
            ratings[folded] = row
    raw_history = data.get("history")
    if "version" in data and "history" in data and not isinstance(raw_history, list):
        # Coercing it to [] would let the next save persist the empty
        # history over the readable backup (#2022). Without a readable
        # backup, keep the rest of the file and drop only the history.
        retry = os.path.abspath(source) == os.path.abspath(path) and (
            _backup_table(path, (ARENA_VERSION,)) is not None
        )
        print(
            f"Warning: {os.path.basename(source)} history has the wrong type; "
            f"{'trying backup' if retry else 'dropping it'}"
        )
        if retry:
            return durable_state.RETRY
    history = (
        [row for row in raw_history if isinstance(row, dict)][-ARENA_HISTORY_MAX:]
        if isinstance(raw_history, list)
        else []
    )
    return (
        ratings,
        history,
        max(0, int(_arena_num(data.get("clamps"), 0))),
    ), None


def _set_arena_blocked(value):
    global ARENA_FILE_BLOCKED
    ARENA_FILE_BLOCKED = value


def _set_arena_dirty(value):
    global _arena_dirty
    _arena_dirty = value


def _set_arena_recovered(value):
    global _ARENA_RECOVERED_FROM_BACKUP
    _ARENA_RECOVERED_FROM_BACKUP = value


def _arena_generations():
    # The primary is still corrupt after a backup recovery. Rotating it into
    # .1 would destroy the only readable copy before the new primary lands.
    return 0 if _ARENA_RECOVERED_FROM_BACKUP else 1


_ARENA_STORE = DURABLE.register(
    durable_state.Adapter(
        name="arena",
        path=lambda: ARENA_FILE,
        decode=_decode_arena,
        encode=lambda: {
            "version": ARENA_VERSION,
            "ratings": ARENA_RATINGS,
            "history": ARENA_HISTORY[-ARENA_HISTORY_MAX:],
            "clamps": ARENA_RATING_CLAMPS,
        },
        empty=lambda: ({}, [], 0),
        versions=(ARENA_VERSION,),
        blocked=durable_state.Ref(lambda: ARENA_FILE_BLOCKED, _set_arena_blocked),
        dirty=durable_state.Ref(lambda: _arena_dirty, _set_arena_dirty),
        recovered=durable_state.Ref(
            lambda: _ARENA_RECOVERED_FROM_BACKUP, _set_arena_recovered
        ),
        generations=_arena_generations,
        blocked_save_scope="default",
        clear_dirty_on_save=True,
    )
)


def load_arena(path=None):
    return _ARENA_STORE.open(path).state


def save_arena(path=None):
    return _ARENA_STORE.save(path)


async def arena_save_loop():
    await DURABLE.save_loop("arena", ARENA_SAVE_SECONDS)


ARENA_RATINGS, ARENA_HISTORY, ARENA_RATING_CLAMPS = load_arena()


def _arena_rating(name):
    row = ARENA_RATINGS.get((name or "").lower())
    return row["rating"] if row else ARENA_RATING_DEFAULT


def _arena_expected(rating, opponent):
    return expected_score(rating, opponent)


def _arena_side_mean(names):
    values = [_arena_rating(name) for name in names]
    return sum(values) / len(values) if values else ARENA_RATING_DEFAULT


def _arena_trim_ratings():
    """Keep the file bounded: the least recently played rows go first.

    A newcomer has the fewest matches, so ranking by matches evicted the row
    a match had just written. Last-played is the fair order: an idle row is
    the one worth dropping, and a player who just finished a match keeps
    their rating.
    """
    excess = len(ARENA_RATINGS) - ARENA_RATINGS_MAX
    if excess <= 0:
        return
    ranked = sorted(
        ARENA_RATINGS.items(),
        key=lambda item: (
            item[1].get("last_played", 0.0),
            item[1].get("matches", 0),
            item[1].get("rating", 0.0),
        ),
    )
    for key, _ in ranked[:excess]:
        ARENA_RATINGS.pop(key, None)


def _arena_apply_rating(name, delta, outcome):
    """Write one delta, clamped at the floor; returns what actually landed.

    outcome is "win", "loss" or "draw" and comes from the match result, not
    from the sign of delta: a draw between unequal ratings moves both ratings
    and must not be recorded as a win for the underdog.
    """
    global ARENA_RATING_CLAMPS
    key = (name or "").lower()
    row = ARENA_RATINGS.get(key)
    if row is None:
        row = {
            "name": name,
            "rating": ARENA_RATING_DEFAULT,
            "peak": ARENA_RATING_DEFAULT,
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "matches": 0,
        }
    before = row["rating"]
    after = before + delta
    if after < ARENA_RATING_FLOOR:
        after = ARENA_RATING_FLOOR
        ARENA_RATING_CLAMPS += 1
    if outcome == "win":
        row["wins"] = row.get("wins", 0) + 1
    elif outcome == "loss":
        row["losses"] = row.get("losses", 0) + 1
    else:
        row["draws"] = row.get("draws", 0) + 1
    row["matches"] = row.get("matches", 0) + 1
    row["rating"] = round(after, 2)
    row["peak"] = round(max(row.get("peak", row["rating"]), row["rating"]), 2)
    row["last_played"] = round(time.time(), 3)
    ARENA_RATINGS[key] = row
    return round(row["rating"] - before, 2)


def _arena_rate_match(match, winner_team):
    """Rate one match on the ladder, once, and log it to the history ring.

    A forfeiter stays in the count (match.forfeits) so both sides keep their
    size and the two deltas keep cancelling: dropping them would make a
    forfeit worth more rating than a kill.
    """
    sides = {1: [], 2: []}
    for rec in match.players.values():
        sides[rec["team"]].append(rec["name"])
    for row in match.forfeits:
        sides[row["team"]].append(row["name"])
    if not sides[1] or not sides[2]:
        return {}
    if winner_team == 0:
        result = 0.5
    else:
        result = 1.0 if winner_team == 1 else 0.0
    delta1 = ARENA_K * (
        result - _arena_expected(_arena_side_mean(sides[1]), _arena_side_mean(sides[2]))
    )
    if winner_team == 0:
        outcome1, outcome2 = "draw", "draw"
    elif winner_team == 1:
        outcome1, outcome2 = "win", "loss"
    else:
        outcome1, outcome2 = "loss", "win"
    deltas = {}
    for name in sides[1]:
        deltas[name] = _arena_apply_rating(name, delta1, outcome1)
    for name in sides[2]:
        deltas[name] = _arena_apply_rating(name, -delta1, outcome2)
    # Trim once, after every participant is written: trimming inside each
    # write could evict a player whose match is still being rated.
    _arena_trim_ratings()
    ARENA_HISTORY.append(
        {
            "ts": round(time.time(), 3),
            "match_id": match.id,
            "team_size": match.team_size,
            "winner": winner_team,
            "scores": {"team1": match.scores[1], "team2": match.scores[2]},
            "teams": {"team1": sides[1], "team2": sides[2]},
            "deltas": deltas,
        }
    )
    del ARENA_HISTORY[:-ARENA_HISTORY_MAX]
    mark_arena_dirty()
    _record_season_match(sides[1], sides[2], winner_team)
    return deltas


def arena_ladder():
    """Every rated character: qualified first, then rating, then name.

    A character stays provisional until ARENA_LADDER_MIN_MATCHES, and every
    provisional row sorts below every qualified one. One lucky win against a
    weak opponent would otherwise outrank a long record, which would make the
    table a snapshot of luck rather than of skill.
    """
    rows = [
        {
            "name": row.get("name") or key,
            "rating": round(row.get("rating", ARENA_RATING_DEFAULT), 2),
            "peak": round(row.get("peak", row.get("rating", 0.0)), 2),
            "wins": row.get("wins", 0),
            "losses": row.get("losses", 0),
            "draws": row.get("draws", 0),
            "matches": row.get("matches", 0),
            "provisional": row.get("matches", 0) < ARENA_LADDER_MIN_MATCHES,
        }
        for key, row in ARENA_RATINGS.items()
    ]
    rows.sort(key=lambda row: (row["provisional"], -row["rating"], row["name"].lower()))
    return rows


def _arena_ranked_size(rows):
    return sum(1 for row in rows if not row["provisional"])


def arena_rank(name, rows=None):
    """1-based place in the ladder as the table orders it, or None if unrated."""
    rows = arena_ladder() if rows is None else rows
    key = (name or "").lower()
    for index, row in enumerate(rows):
        if row["name"].lower() == key:
            return index + 1
    return None


# One slot is enough: production reads one tournament file. The key includes
# path, mtime and size, so an unchanged file is parsed once per snapshot
# instead of every second, and a corrupt file warns once per change rather
# than on every rebuild.
_TOURNAMENT_CACHE = (None, None, None)


def start_season(path=None):
    """Open the season record once, when the server process starts."""
    global SEASON
    if SEASON is None:
        SEASON = arena_tournament.SeasonRecord(path=path or TOURNAMENT_FILE)
    return SEASON


def save_season():
    """Flush a season save that failed earlier. True when nothing is left."""
    return True if SEASON is None else SEASON.flush()


def _record_season_match(team1, team2, winner_team):
    """Fold one rated match into the server-owned season record.

    A broken season file must not take a match down: the ladder already
    moved, so the failure is logged and the next match retries.
    """
    if SEASON is None:
        return
    try:
        summary = SEASON.record(team1, team2, winner_team)
    except Exception as e:  # noqa: BLE001 - one record, not the match
        print(f"[arena] season record failed: {type(e).__name__}: {e}", flush=True)
        return
    if not summary["saved"]:
        print("[arena] season record not saved; retrying on the next match", flush=True)
    if summary["closed"]:
        closed = summary["closed"]
        print(
            f"[arena] season {closed['season']} closed after "
            f"{closed['matches']} matches",
            flush=True,
        )


def tournament_snapshot(path=None):
    """Read-only bracket and standings view of the tournament record.

    It reads the file, not the live SeasonRecord: the dashboard handler runs
    on its own thread, and a view built from the record while a match was
    rotating it could iterate a changing table.
    """
    global _TOURNAMENT_CACHE
    path = path or TOURNAMENT_FILE
    try:
        info = os.stat(path)
        stamp = (info.st_mtime_ns, info.st_size)
    except OSError:
        stamp = None
    cached_path, cached_stamp, cached_view = _TOURNAMENT_CACHE
    if cached_path == path and cached_stamp == stamp:
        return cached_view
    view = arena_tournament.view(arena_tournament.load_state(path))
    _TOURNAMENT_CACHE = (path, stamp, view)
    return view


def arena_snapshot():
    """Scoreboard slice of /api/state: what #654's panel will read."""
    live = [
        {
            "match_id": match.id,
            "team_size": match.team_size,
            "state": match.state,
            "round": match.round,
            "scores": {"team1": match.scores[1], "team2": match.scores[2]},
            "teams": {"team1": match.names(1), "team2": match.names(2)},
        }
        for match in list(ARENA_MATCHES.values())[:ARENA_LIVE_SHOW]
    ]
    ladder = arena_ladder()
    ranked = _arena_ranked_size(ladder)
    return {
        "version": ARENA_VERSION,
        "queues": {
            f"{size}v{size}": len(_arena_prune_queue(size)) for size in ARENA_TEAM_SIZES
        },
        "live": live,
        "ladder": ladder[:ARENA_LADDER_SHOW],
        "ladder_size": len(ladder),
        "ranked_size": ranked,
        "provisional_size": len(ladder) - ranked,
        "min_matches": ARENA_LADDER_MIN_MATCHES,
        "recent": [dict(row) for row in ARENA_HISTORY[-ARENA_RECENT_SHOW:]],
        "rating_clamps": ARENA_RATING_CLAMPS,
        "tournaments": tournament_snapshot(),
    }


# ---------------------------------------------------------------------------
# Arena: queues, matches, PvP (#652)
# ---------------------------------------------------------------------------
# A match owns one instanced room, the way a dungeon owns d_<id>_f<n>: the id
# is not a ROOMS key, so the world map, its NPCs, ml_env's ROOM_LIST, the
# dashboard snapshot and every ROOMS-keyed helper never see it. Teams are a
# scoring axis, not a place -- both sides share the pit, so target lookup, the
# room view and the gear maths work unchanged.
ARENA_TICK_SECONDS = 1.0
ARENA_COUNTDOWN_SECONDS = 5.0
ARENA_ROUND_SECONDS = 90.0
ARENA_ROUND_PAUSE_SECONDS = 3.0
ARENA_ROUNDS_TO_WIN = 2
ARENA_MAX_ROUNDS = 3
ARENA_TEAM_SIZES = (1, 2)
ARENA_QUEUE_MODES = {"1v1": 1, "2v2": 2}
# Spectating is read-only and bounded: a match has one room and one feed, and
# an unbounded audience would let a crowd of idle sessions pin every message.
ARENA_SPECTATOR_MAX = 8
ARENA_SPECTATOR_EVENTS = 12
# Sub-actions a watcher keeps: reading, plus the two ways out. Everything
# else would put them in a queue while still attached to a pit.
ARENA_SPECTATOR_ACTIONS = frozenset({"status", "ladder", "watch", "unwatch", "leave"})

ARENA_MATCHES = {}
ARENA_QUEUES = {size: [] for size in ARENA_TEAM_SIZES}


def match_for_room(room_id):
    """The match that owns this arena room, or None (cf. dungeon_for_room)."""
    if isinstance(room_id, str) and room_id.startswith("a_"):
        try:
            return ARENA_MATCHES.get(int(room_id[2:]))
        except ValueError:
            return None
    return None


def match_for_player(player):
    match_id = getattr(player, "arena_match", 0)
    return ARENA_MATCHES.get(match_id) if match_id else None


def arena_queued_size(player):
    for size, entries in ARENA_QUEUES.items():
        if player.id in entries:
            return size
    return 0


class ArenaMatch:
    def __init__(self, team_size):
        self.id = next(_id_counter)
        self.team_size = team_size
        # pid -> {name, team, entry_room, entry_hp}; entry_room is where the
        # match found this session, restored on the way out.
        self.players = {}
        # name/team of anyone who left or dropped with the match still live;
        # they still take the loss delta, so the ladder needs them.
        self.forfeits = []
        self.scores = {1: 0, 2: 0}
        self.round = 0
        self.state = "countdown"
        self.timer = time.time() + ARENA_COUNTDOWN_SECONDS
        # pids of sessions watching read-only (#654). Deliberately not part of
        # players: every seating, scoring and HP path walks that dict.
        self.spectators = set()
        # Round outcomes and lines a late watcher missed, bounded so the feed
        # cannot grow with the match.
        self.events = deque(maxlen=ARENA_SPECTATOR_EVENTS)

    @property
    def room_id(self):
        return f"a_{self.id}"

    def team_of(self, pid):
        rec = self.players.get(pid)
        return rec["team"] if rec else 0

    def names(self, team=None):
        return [
            rec["name"]
            for rec in self.players.values()
            if team is None or rec["team"] == team
        ]


def _arena_live(match):
    """Players still connected to this match, with their roster rows."""
    live = []
    for pid, rec in match.players.items():
        player = players.get(pid)
        if player is not None and player.logged_in:
            live.append((player, rec))
    return live


def spectators_of(match):
    """Sessions still watching this match, pruned as they leave."""
    live = []
    for pid in list(match.spectators):
        player = players.get(pid)
        if player is None or not player.logged_in or player.arena_watch != match.id:
            match.spectators.discard(pid)
            continue
        live.append(player)
    return live


async def _arena_emit(match, payload):
    """One event to the audience: fighters come by room, watchers directly."""
    for player in spectators_of(match):
        await send(player, payload)


async def _arena_send(match, text):
    # Feed first, then fan out: a watcher who attaches mid-round still sees
    # the lines that led to the score it is looking at.
    match.events.append(text)
    payload = {"type": "message", "text": text}
    await broadcast_room(match.room_id, payload)
    await _arena_emit(match, payload)


def detach_spectator(player):
    """Drop a session from whatever feed it is on."""
    match = ARENA_MATCHES.get(getattr(player, "arena_watch", 0) or 0)
    if match is not None:
        match.spectators.discard(player.id)
    player.arena_watch = 0
    player.arena_spectating = False


def arena_watch_blocks(player, cmd):
    """True when a watching session may not run this command.

    A spectator may look and leave, nothing else. #654 also allowed "chat",
    but the server has no chat command, so the permitted verb is the arena one
    that detaches the feed; naming it keeps the refusal self-explanatory.
    """
    spec = COMMANDS.get(cmd)
    return bool(player.arena_spectating and not (spec and spec.watch_allowed))


def arena_spectator_view(match):
    """What an audience may see, as an allowlist rather than a filter.

    No room id, exits, items, gold or inventories: the pit's own state and the
    score line only, so a field added to a fighter later cannot leak by default.
    """

    def side(team):
        rows = []
        for pid, rec in list(match.players.items()):
            if rec["team"] != team:
                continue
            player = players.get(pid)
            hp = max(0, int(player.hp)) if player is not None else 0
            rows.append(
                {
                    "name": rec["name"],
                    "hp": hp,
                    "rating": round(_arena_rating(rec["name"]), 1),
                }
            )
        return rows

    return {
        "type": "arena_view",
        "match_id": match.id,
        "team_size": match.team_size,
        "state": match.state,
        "round": match.round,
        "rounds_to_win": ARENA_ROUNDS_TO_WIN,
        "scores": {"team1": match.scores[1], "team2": match.scores[2]},
        "teams": {"team1": side(1), "team2": side(2)},
        "events": list(match.events),
    }


def arena_room_view(match):
    return {
        "type": "room",
        "id": match.room_id,
        "name": "The Arena",
        "description": "Sanded stone, four walls, the gate shut.",
        "exits": {},
        "npcs": [],
        "items": [],
        "gold": 0,
        "players": [p.name for p in players_in_room(match.room_id)],
        "is_dungeon": False,
        "dungeon_floor": 0,
        "party_size": 0,
        "shelter": True,
        "wild": False,
        "gatherables": [],
        "arena": {
            "match_id": match.id,
            "team_size": match.team_size,
            "state": match.state,
            "round": match.round,
            "rounds_to_win": ARENA_ROUNDS_TO_WIN,
            "scores": {"team1": match.scores[1], "team2": match.scores[2]},
            "teams": {"team1": match.names(1), "team2": match.names(2)},
            "hp": {p.name: p.hp for p, _ in _arena_live(match)},
        },
    }


async def _arena_place(player, match):
    rec = match.players[player.id]
    # A queued session can be watching another pit when its own match starts;
    # fighting takes the session back from the feed.
    detach_spectator(player)
    if rec["entry_room"] is None:
        rec["entry_room"] = player.room
        rec["entry_hp"] = max(1, player.hp)
    remove_member(player)
    player.room = match.room_id
    player.arena_match = match.id
    player.arena_team = rec["team"]
    add_member(player)
    await send(player, room_view(match.room_id))
    await send(player, stats_view(player))


async def _arena_restore(player, rec):
    """Put a fighter back where the match found them."""
    player.arena_match = 0
    player.arena_team = 0
    player.hp = min(player.max_hp, max(1, rec.get("entry_hp") or player.max_hp))
    remove_member(player)
    room = rec.get("entry_room")
    dungeon = dungeon_for_room(room)
    if dungeon is not None and dungeon.party_id != player.party_id:
        # A party switch during the match leaves the fighter in the old
        # party's dungeon, which can be deleted under them (#1978).
        room = DUNGEON_ENTRANCE_ROOM
    player.room = _room_with_space(room if mode_room_ok(room) else START_ROOM)
    add_member(player)
    await send(player, room_view(player.room))
    await send(player, stats_view(player))


async def _end_match(match, winner_team=0):
    """Drop the match and its room, and close the feed.

    Nothing to sweep: an arena holds no loot, no floor gold and no NPCs, so
    teardown cannot leak value into the world.
    """
    ARENA_MATCHES.pop(match.id, None)
    close = {
        "type": "arena_end",
        "match_id": match.id,
        "winner": winner_team,
        "scores": {"team1": match.scores[1], "team2": match.scores[2]},
    }
    for player in spectators_of(match):
        await send(player, close)
        detach_spectator(player)


async def _arena_begin_round(match):
    match.round += 1
    match.state = "fighting"
    match.timer = time.time() + ARENA_ROUND_SECONDS
    for player, _ in _arena_live(match):
        player.hp = player.max_hp
    await _arena_send(
        match,
        f"Round {match.round}: {', '.join(match.names(1))} vs "
        f"{', '.join(match.names(2))}. First to {ARENA_ROUNDS_TO_WIN} rounds.",
    )
    for player, _ in _arena_live(match):
        await send(player, room_view(match.room_id))
        await send(player, stats_view(player))


def _arena_hp_leader(match):
    totals = {1: 0, 2: 0}
    for player, rec in _arena_live(match):
        totals[rec["team"]] += max(0, player.hp)
    if totals[1] == totals[2]:
        return 0
    return 1 if totals[1] > totals[2] else 2


def _arena_winner(match):
    if match.scores[1] == match.scores[2]:
        return 0
    return 1 if match.scores[1] > match.scores[2] else 2


def _arena_decided_winner(match):
    """The scoreboard winner only once the match is decided.

    A lead at 1-0 is not a win: a forfeit or disconnect there is a loss for
    the leaver with the ordinary delta (#868, #1700).
    """
    if max(match.scores.values()) < ARENA_ROUNDS_TO_WIN:
        return 0
    return _arena_winner(match)


async def _arena_end_round(match, winner_team, reason):
    if match.state != "fighting":
        # One round, one score: a duplicate kill or expiry must not add a
        # second point (#2455).
        return
    match.state = "pause"
    match.timer = time.time() + ARENA_ROUND_PAUSE_SECONDS
    if winner_team:
        match.scores[winner_team] += 1
    line = f"{reason} Score {match.scores[1]}-{match.scores[2]}."
    # _arena_send already reaches the fighters through their room.
    await _arena_send(match, line)
    for player, _ in _arena_live(match):
        await send(player, stats_view(player))


async def _arena_finish(match, winner_team, reason):
    if winner_team:
        line = f"{reason} Team {winner_team} wins {match.scores[1]}-{match.scores[2]}."
    else:
        line = f"{reason} Draw at {match.scores[1]}-{match.scores[2]}."
    await _arena_send(match, line)
    # Rate before the roster is popped: it is the last moment pids, teams and
    # names still agree with each other.
    deltas = _arena_rate_match(match, winner_team)
    await _end_match(match, winner_team)
    for player, rec in _arena_live(match):
        if player.name in deltas:
            await send(
                player,
                {
                    "type": "message",
                    "text": f"Rating {_arena_rating(player.name):.0f} "
                    f"({deltas[player.name]:+.1f}).",
                },
            )
        await _arena_restore(player, rec)


async def _arena_tick_match(match, now):
    if not _arena_live(match):
        await _end_match(match)
        return
    if now < match.timer:
        return
    if match.state == "countdown":
        await _arena_begin_round(match)
        return
    if match.state == "fighting":
        await _arena_end_round(match, _arena_hp_leader(match), "Time expires.")
        return
    if match.state == "pause":
        decided = max(match.scores.values()) >= ARENA_ROUNDS_TO_WIN
        if decided or match.round >= ARENA_MAX_ROUNDS:
            await _arena_finish(match, _arena_winner(match), "The match is over.")
        else:
            await _arena_begin_round(match)


async def _arena_step(now):
    """One arena clock step at ``now``: match timers, teardown and pairing."""
    for match in list(ARENA_MATCHES.values()):
        try:
            await _arena_tick_match(match, now)
        except Exception as e:  # noqa: BLE001 - one match, not the clock
            print(
                f"[arena] match {match.id} tick failed: {type(e).__name__}: {e}",
                flush=True,
            )
    try:
        for team_size in ARENA_TEAM_SIZES:
            await _arena_try_pair(team_size)
    except Exception as e:  # noqa: BLE001 - pairing must not end the clock
        print(f"[arena] pairing failed: {type(e).__name__}: {e}", flush=True)


async def arena_loop():
    """Match clock: round timers, teardown and pairing, once per second.

    Kept off npc_ai_loop because a round clock has to outpace the 3s NPC
    heartbeat, and isolated per match so one bad match cannot stall the rest.
    """
    while True:
        await _arena_step(time.time())
        await asyncio.sleep(ARENA_TICK_SECONDS)


def _arena_prune_queue(team_size):
    entries = ARENA_QUEUES[team_size]
    live = []
    for pid in entries:
        player = players.get(pid)
        if player is None or not player.logged_in or match_for_player(player):
            continue
        if pid not in live:
            live.append(pid)
    entries[:] = live
    return entries


async def _arena_start(team_size, pids):
    match = ArenaMatch(team_size)
    for index, pid in enumerate(pids):
        player = players[pid]
        match.players[pid] = {
            "name": player.name,
            "team": 1 if index < team_size else 2,
            "entry_room": None,
            "entry_hp": None,
        }
    ARENA_MATCHES[match.id] = match
    for pid in pids:
        await _arena_place(players[pid], match)
    match.timer = time.time() + ARENA_COUNTDOWN_SECONDS
    await _arena_send(
        match,
        f"Match {match.id} ({team_size}v{team_size}): "
        f"{', '.join(match.names(1))} vs {', '.join(match.names(2))}. "
        f"Round 1 in {int(ARENA_COUNTDOWN_SECONDS)}s.",
    )


async def _arena_try_pair(team_size):
    entries = _arena_prune_queue(team_size)
    need = team_size * 2
    while len(entries) >= need:
        pids = entries[:need]
        del entries[:need]
        await _arena_start(team_size, pids)
    return entries


async def arena_attack(player, target_name):
    """Resolve a PvP attack inside a match.

    Returns True when the arena owned the command, so cmd_attack can tell a
    refused arena target (team-mate, round not live) from a name that is
    simply not here.
    """
    match = match_for_player(player)
    if match is None:
        return False
    if match.state != "fighting" or player.hp <= 0:
        await send(player, {"type": "error", "text": "You are not fighting yet."})
        return True
    target = find_player_in_room(match.room_id, target_name)
    if target is None or target.id not in match.players:
        return False
    if match.team_of(target.id) == match.team_of(player.id):
        await send(
            player, {"type": "error", "text": f"{target.name} is your team-mate."}
        )
        return True
    if target.hp <= 0:
        # Already down this round: a second blow must not credit the kill
        # again (#2455).
        return True
    dmg = _incoming_damage(random.randint(1, player.attack), target)
    # Clamp before the stats frame goes out: a killing blow used to put a
    # negative HP on the wire before the correction (#1701).
    was_up = target.hp > 0
    target.hp = max(0, target.hp - dmg)
    # Remember whose blow actually dropped the target: after the awaits below
    # a different attacker can resume first and would otherwise claim it.
    lethal = was_up and target.hp <= 0
    await send(player, {"type": "combat", "text": f"You hit {target.name} for {dmg}."})
    await broadcast_room(
        match.room_id,
        {"type": "combat", "text": f"{player.name} hits {target.name} for {dmg}."},
        exclude=player,
    )
    # Watchers are outside the room, so the hit reaches them by feed; it stays
    # out of match.events, which keeps round outcomes and not every swing.
    await _arena_emit(
        match,
        {"type": "combat", "text": f"{player.name} hits {target.name} for {dmg}."},
    )
    await send(target, stats_view(target))
    if lethal and match.state == "fighting":
        # The state check runs after the awaits: two attackers can both reach
        # here for one death, and _arena_end_round has already set "pause" for
        # the first, so the second credits nothing (#2455). The lethal flag
        # keeps the credit on the blow that actually dropped the target.
        # A match kill is the arena's real scoring event: credit the
        # killer's mode ledger. There is no engine award here to rescore,
        # so the base row is zero.
        mode_award_kill(player, target.name, 0.0, 0.0)
        await _arena_end_round(
            match, match.team_of(player.id), f"{target.name} is down."
        )
    return True


async def _arena_forfeit(match, player, reason):
    team = match.team_of(player.id)
    winner = _arena_decided_winner(match) or (
        2 if team == 1 else (1 if team == 2 else 0)
    )
    rec = match.players.pop(player.id, None)
    await _arena_send(match, f"{player.name} {reason}.")
    if rec is not None:
        match.forfeits.append({"name": player.name, "team": team})
        await _arena_restore(player, rec)
    if not _arena_live(match):
        await _end_match(match)
        return
    await _arena_finish(match, winner, f"Match {match.id}: {player.name} {reason}.")


async def arena_on_disconnect(player):
    """A leaving session never keeps a queue entry or a half-owned match."""
    detach_spectator(player)
    for entries in ARENA_QUEUES.values():
        while player.id in entries:
            entries.remove(player.id)
    match = match_for_player(player)
    if match is None:
        player.arena_match = 0
        player.arena_team = 0
        return
    team = match.team_of(player.id)
    winner = _arena_decided_winner(match) or (
        2 if team == 1 else (1 if team == 2 else 0)
    )
    match.players.pop(player.id, None)
    match.forfeits.append({"name": player.name, "team": team})
    player.arena_match = 0
    player.arena_team = 0
    if not _arena_live(match):
        await _end_match(match)
        return
    await _arena_finish(match, winner, f"Match {match.id}: {player.name} disconnects.")


async def cmd_arena(player, msg):
    action = str(msg.get("action") or msg.get("sub") or "status").lower()
    match = match_for_player(player)
    # A watcher may read, leave or unwatch. Anything that would seat them in a
    # pit is refused here: the dispatch guard lets the whole arena command
    # through, so this is the gate that keeps 'watch' read-only.
    if player.arena_spectating and action not in ARENA_SPECTATOR_ACTIONS:
        await send(
            player,
            {
                "type": "error",
                "text": "You are watching a match; 'arena unwatch' first.",
            },
        )
        return
    if action == "enter":
        mode = str(msg.get("mode") or "1v1").lower()
        team_size = ARENA_QUEUE_MODES.get(mode)
        if team_size is None:
            await send(
                player, {"type": "error", "text": "Arena mode is '1v1' or '2v2'."}
            )
            return
        if match is not None:
            await send(player, {"type": "error", "text": "You are already in a match."})
            return
        if arena_queued_size(player):
            await send(player, {"type": "error", "text": "You are already queued."})
            return
        ARENA_QUEUES[team_size].append(player.id)
        entries = _arena_prune_queue(team_size)
        await send(
            player,
            {
                "type": "message",
                "text": f"You queue for {mode} ({len(entries)} waiting).",
            },
        )
        await _arena_try_pair(team_size)
        return
    if action == "leave":
        if player.arena_spectating:
            detach_spectator(player)
            # Queueing first and then watching leaves an entry behind: the
            # spectator gate blocks 'enter' but not the pairing tick.
            size = arena_queued_size(player)
            if size:
                ARENA_QUEUES[size].remove(player.id)
                await send(
                    player,
                    {
                        "type": "message",
                        "text": "You stop watching and leave the arena queue.",
                    },
                )
            else:
                await send(player, {"type": "message", "text": "You stop watching."})
            return
        size = arena_queued_size(player)
        if size:
            ARENA_QUEUES[size].remove(player.id)
            await send(
                player, {"type": "message", "text": "You leave the arena queue."}
            )
            return
        if match is not None:
            await _arena_forfeit(match, player, "leaves the arena")
            return
        await send(
            player, {"type": "error", "text": "You are not queued or in a match."}
        )
        return
    if action == "watch":
        raw = str(msg.get("match") or msg.get("target") or "").strip().lower()
        raw = raw.removeprefix("a_")
        try:
            match_id = int(raw)
        except ValueError:
            match_id = 0
        target = ARENA_MATCHES.get(match_id) if match_id else None
        if target is None:
            await send(player, {"type": "error", "text": "No such live match."})
            return
        if match is not None:
            await send(
                player, {"type": "error", "text": "You cannot watch while fighting."}
            )
            return
        # Prune first: a watcher who dropped without cleanup must not keep
        # holding a seat, or a match with no audience reads as full.
        spectators_of(target)
        if player.id not in target.spectators and (
            len(target.spectators) >= ARENA_SPECTATOR_MAX
        ):
            await send(
                player,
                {"type": "error", "text": "That match already has its audience."},
            )
            return
        detach_spectator(player)
        target.spectators.add(player.id)
        player.arena_watch = target.id
        player.arena_spectating = True
        await send(player, arena_spectator_view(target))
        return
    if action == "unwatch":
        if not player.arena_spectating:
            await send(
                player, {"type": "error", "text": "You are not watching a match."}
            )
            return
        detach_spectator(player)
        await send(player, {"type": "message", "text": "You stop watching."})
        return
    if action == "status":
        payload = {
            "type": "arena",
            "in_match": match is not None,
            "queues": {
                f"{s}v{s}": len(_arena_prune_queue(s)) for s in ARENA_TEAM_SIZES
            },
        }
        size = arena_queued_size(player)
        payload["queued"] = f"{size}v{size}" if size else None
        payload["rating"] = round(_arena_rating(player.name), 2)
        rating_row = ARENA_RATINGS.get(player.name.lower())
        payload["matches"] = rating_row.get("matches", 0) if rating_row else 0
        payload["provisional"] = bool(rating_row) and (
            rating_row.get("matches", 0) < ARENA_LADDER_MIN_MATCHES
        )
        payload["rank"] = arena_rank(player.name) if rating_row else None
        payload["watching"] = player.arena_watch or None
        if match is not None:
            payload.update(
                {
                    "match_id": match.id,
                    "state": match.state,
                    "round": match.round,
                    "scores": {
                        "team1": match.scores[1],
                        "team2": match.scores[2],
                    },
                    "team": match.team_of(player.id),
                    "teams": {"team1": match.names(1), "team2": match.names(2)},
                }
            )
        await send(player, payload)
        return
    if action == "ladder":
        rows = arena_ladder()
        row = ARENA_RATINGS.get(player.name.lower())
        you = None
        if row is not None:
            you = {
                "name": row.get("name") or player.name,
                "rating": round(row.get("rating", ARENA_RATING_DEFAULT), 2),
                "wins": row.get("wins", 0),
                "losses": row.get("losses", 0),
                "matches": row.get("matches", 0),
                "provisional": row.get("matches", 0) < ARENA_LADDER_MIN_MATCHES,
                "rank": arena_rank(player.name, rows),
            }
        # A capped table plus the caller's own row: ARENA_RATINGS_MAX rows in
        # one frame would be half a megabyte, and the rank is all a client
        # needs to place someone who did not make the cut.
        await send(
            player,
            {
                "type": "arena_ladder",
                "ladder": rows[:ARENA_LADDER_SHOW],
                "ladder_size": len(rows),
                "ranked_size": _arena_ranked_size(rows),
                "min_matches": ARENA_LADDER_MIN_MATCHES,
                "you": you,
            },
        )
        return
    await send(
        player,
        {
            "type": "error",
            "text": "Arena actions: enter, leave, status, ladder, watch, unwatch.",
        },
    )


@dataclass(frozen=True)
class Command:
    """One command's identity across every port and policy table.

    The six tables this replaces each held one attribute of the same command;
    a row here holds them all, so adding a command is one edit.
    """

    name: str
    game: Callable | None = None
    gm: Callable | None = None
    score_arg: Callable | None = None
    string_args: tuple = ()
    # A match moves no value (no loot, gold, gear or potions), so world verbs
    # are refused at dispatch instead of by every handler remembering to check.
    arena_blocked: bool = False
    # A spectator is read-only by construction: only these verbs may run
    # while watching (the arena one detaches the feed, help explains it).
    watch_allowed: bool = False
    # Read-only commands never consume action-based buffs (#237). True ticks,
    # False never does, and a callable decides from the message (mixed verbs).
    ticks_buffs: bool | Callable = True


def _lower_arg(key):
    return lambda msg: str(msg.get(key, "")).lower()


def _quest_ticks_buffs(msg):
    return str(msg.get("action") or "").lower() != "list"


def _bank_ticks_buffs(msg):
    return str(msg.get("action") or "").lower() not in ("", "balance")


def _craft_ticks_buffs(msg):
    return str(msg.get("action") or "").lower() != "status"


def _guild_ticks_buffs(msg):
    action = str(msg.get("action") or "").lower()
    if action in ("", "info", "audit"):
        return False
    return action != "vault" or bool(msg.get("op"))


def _arena_ticks_buffs(msg):
    action = str(msg.get("action") or msg.get("sub") or "status").lower()
    return action not in ("status", "ladder")


def _freight_ticks_buffs(msg):
    # Same resolution as cmd_freight, so policy and handler cannot disagree.
    action = str(msg.get("action", msg.get("sub", "list")) or "list").lower()
    return action not in ("list", "quote", "status")


def _companion_ticks_buffs(msg):
    action = str(msg.get("action") or "status").strip().lower()
    if action == "script":
        return str(msg.get("sub") or "").strip().lower() != "show"
    return action != "status"


COMMANDS = {
    spec.name: spec
    for spec in (
        Command("login", game=cmd_login, ticks_buffs=False, string_args=("name",)),
        Command("look", game=cmd_look, ticks_buffs=False),
        Command(
            "move",
            game=cmd_move,
            score_arg=_lower_arg("dir"),
            string_args=("dir",),
        ),
        Command(
            "attack",
            game=cmd_attack,
            score_arg=_lower_arg("target"),
            string_args=("target",),
        ),
        Command(
            "take",
            game=cmd_take,
            score_arg=_lower_arg("item"),
            string_args=("item",),
            arena_blocked=True,
        ),
        Command("flee", game=cmd_flee),
        Command(
            "gather",
            game=cmd_gather,
            score_arg=lambda msg: str(msg.get("node") or msg.get("item", "")).lower(),
            arena_blocked=True,
        ),
        Command(
            "drop",
            game=cmd_drop,
            score_arg=_lower_arg("item"),
            string_args=("item",),
            arena_blocked=True,
        ),
        Command("equip", game=cmd_equip, string_args=("item",), arena_blocked=True),
        Command("use", game=cmd_use, string_args=("item",), arena_blocked=True),
        Command(
            "rest", game=cmd_rest, score_arg=lambda msg: "rest", arena_blocked=True
        ),
        Command(
            "heal", game=cmd_heal, score_arg=lambda msg: "heal", arena_blocked=True
        ),
        Command(
            "bank",
            game=cmd_bank,
            score_arg=_lower_arg("action"),
            arena_blocked=True,
            ticks_buffs=_bank_ticks_buffs,
        ),
        Command(
            "companion",
            game=cmd_companion,
            arena_blocked=True,
            ticks_buffs=_companion_ticks_buffs,
        ),
        Command(
            "buy",
            game=cmd_buy,
            score_arg=_lower_arg("item"),
            string_args=("item",),
            arena_blocked=True,
        ),
        Command(
            "sell",
            game=cmd_sell,
            score_arg=_lower_arg("item"),
            string_args=("item",),
            arena_blocked=True,
        ),
        Command(
            "craft",
            game=cmd_craft,
            score_arg=_lower_arg("recipe"),
            string_args=("recipe",),
            arena_blocked=True,
            ticks_buffs=_craft_ticks_buffs,
        ),
        Command("inventory", game=cmd_inventory, ticks_buffs=False),
        Command("stats", game=cmd_stats, ticks_buffs=False),
        Command("who", game=cmd_who, ticks_buffs=False),
        Command("leaderboard", game=cmd_leaderboard, ticks_buffs=False),
        Command("help", game=cmd_help, ticks_buffs=False, watch_allowed=True),
        Command("party_invite", game=cmd_party_invite, string_args=("target",)),
        Command("party_accept", game=cmd_party_accept),
        Command("party_leave", game=cmd_party_leave),
        Command("party_info", game=cmd_party_info, ticks_buffs=False),
        Command("market_list", game=cmd_market_list, ticks_buffs=False),
        Command(
            "market_post",
            game=cmd_market_post,
            score_arg=_lower_arg("item"),
            string_args=("item",),
            arena_blocked=True,
        ),
        Command("market_cancel", game=cmd_market_cancel, arena_blocked=True),
        Command(
            "market_buy",
            game=cmd_market_buy,
            score_arg=_lower_arg("id"),
            arena_blocked=True,
        ),
        Command("market_expand", game=cmd_market_expand, arena_blocked=True),
        Command(
            "market_buy_order",
            game=cmd_market_buy_order,
            score_arg=_lower_arg("item"),
            arena_blocked=True,
        ),
        Command(
            "market_buy_modify",
            game=cmd_market_buy_modify,
            score_arg=_lower_arg("id"),
            arena_blocked=True,
        ),
        Command(
            "quest",
            game=cmd_quest,
            score_arg=_lower_arg("action"),
            arena_blocked=True,
            ticks_buffs=_quest_ticks_buffs,
        ),
        Command(
            "commission_post",
            game=cmd_commission_post,
            score_arg=lambda msg: str(
                msg.get("target") or msg.get("required_kills", "")
            ).lower(),
            string_args=("target",),
            arena_blocked=True,
        ),
        Command("commission_list", game=cmd_commission_list, ticks_buffs=False),
        Command(
            "commission_fill",
            game=cmd_commission_fill,
            score_arg=_lower_arg("commission_id"),
            arena_blocked=True,
        ),
        Command(
            "commission_cancel",
            game=cmd_commission_cancel,
            score_arg=_lower_arg("commission_id"),
            arena_blocked=True,
        ),
        Command(
            "guild", game=cmd_guild, arena_blocked=True, ticks_buffs=_guild_ticks_buffs
        ),
        Command("intel", game=cmd_intel, arena_blocked=True, ticks_buffs=False),
        Command("claim", game=cmd_claim, ticks_buffs=False),
        Command(
            "freight",
            game=cmd_freight,
            score_arg=lambda msg: str(
                msg.get("id", msg.get("contract_id", ""))
            ).lower(),
            arena_blocked=True,
            ticks_buffs=_freight_ticks_buffs,
        ),
        Command(
            "arena", game=cmd_arena, watch_allowed=True, ticks_buffs=_arena_ticks_buffs
        ),
        # GM stream commands
        Command("gm_reward", gm=cmd_gm_reward),
        Command("gm_buff", gm=cmd_gm_buff),
        Command("gm_boss", gm=cmd_gm_boss),
        Command("gm_announce", gm=cmd_gm_announce),
        Command("gm_heal", gm=cmd_gm_heal),
        Command("gm_teleport", gm=cmd_gm_teleport),
        Command("gm_slay", gm=cmd_gm_slay),
        Command("gm_kick", gm=cmd_gm_kick),
        Command("gm_tables", gm=cmd_gm_tables),
        Command("gm_companion_grant", gm=cmd_gm_companion_grant),
    )
}


class CommandPort:
    """One command-speaking WebSocket port.

    The frame envelope (JSON, object, string cmd, error text) is shared; a
    port decides what a command resolves to and which guards run in between.
    """

    non_object_text = "message must be a JSON object"
    bad_cmd_text = "missing command 'cmd'"

    def __init__(self, player):
        self.player = player

    async def error(self, text):
        await send(self.player, {"type": "error", "text": text})

    def handler_for(self, spec):
        raise NotImplementedError

    async def dispatch(self, cmd, msg):
        raise NotImplementedError

    async def serve(self, ws):
        async for raw in ws:
            await self.receive(raw)

    async def receive(self, raw):
        # Envelope errors are replies, not disconnects: malformed input from
        # an untrusted client must never take the connection down (#190).
        try:
            msg = safe_json_loads(raw)
        except (ValueError, RecursionError):
            await self.error("invalid JSON")
            return False
        if not isinstance(msg, dict):
            await self.error(self.non_object_text)
            return False
        cmd = msg.get("cmd")
        if not isinstance(cmd, str):
            await self.error(self.bad_cmd_text)
            return False
        if len(cmd) > MAX_CMD_LEN:
            # A command name is a short identifier; anything longer is not
            # one, and echoing a megabyte frame back pinned memory per
            # connection (#2342).
            await self.error("command name too long")
            return False
        await self.dispatch(cmd, msg)
        return True


class GamePort(CommandPort):
    """The player-facing port: login, arena and input guards, then the handler."""

    async def _expire_login(self, ws):
        await self.error(LOGIN_TIMEOUT_TEXT)
        await _drain_outbound(self.player)
        await ws.close()

    async def serve(self, ws):
        """Serve the socket with a deadline until the session logs in.

        The first well-formed command earns one more window, so a slow login
        is not cut off; after login the deadline stops applying.
        """
        frames = ws.__aiter__()
        deadline = time.monotonic() + LOGIN_TIMEOUT
        extended = False
        while True:
            timeout = None
            if not self.player.logged_in:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    await self._expire_login(ws)
                    return
            try:
                raw = await asyncio.wait_for(frames.__anext__(), timeout=timeout)
            except StopAsyncIteration:
                return
            except asyncio.TimeoutError:
                await self._expire_login(ws)
                return
            if await self.receive(raw) and not extended and not self.player.logged_in:
                extended = True
                deadline = time.monotonic() + LOGIN_TIMEOUT

    def handler_for(self, spec):
        return spec.game

    async def dispatch(self, cmd, msg):
        player = self.player
        if cmd.startswith("gm_"):
            await self.error("GM actions are not available on this port.")
            return
        if not player.logged_in and cmd != "login":
            await self.error("You must 'login' first.")
            return
        spec = COMMANDS.get(cmd)
        handler = self.handler_for(spec) if spec else None
        if not handler:
            await self.error(f"Unknown command '{cmd[:MAX_CMD_LEN]}'.")
            return
        # A match owns what a session may do: world verbs would either crash
        # on an instanced room or move value in or out of the pit.
        if player.arena_match and spec.arena_blocked:
            await self.error(f"You cannot '{cmd}' during a match.")
            return
        # A watcher is read-only by construction: the only verb that may run
        # is the one that stops watching or asks about the arena.
        if arena_watch_blocks(player, cmd):
            await self.error("You are watching a match; 'arena unwatch' first.")
            return
        bad_arg = bad_string_arg(cmd, msg)
        if bad_arg is not None:
            await self.error(f"'{bad_arg}' must be a string")
            return
        _replay_note_command(player, cmd, msg)
        try:
            log_command(player.name, cmd, msg)
            if player.logged_in and spec.score_arg:
                # Pre-login commands carry an empty name: recording them
                # mints a SCORES[""] junk entry.
                record_action(player.name, (cmd, spec.score_arg(msg)))
            if player.logged_in and _command_ticks_buffs(cmd, msg):
                _tick_player_buffs(player)
            await handler(player, msg)
        except Exception as e:
            # Untrusted input reaches this net on EVERY malformed message,
            # so a traceback here is a disk-fill vector (stdout/stderr go
            # to TEXTMMO_LOG_FILE when set): one line always, full
            # traceback only in verbose mode for real debugging.
            if VERBOSE:
                traceback.print_exc()
            else:
                print(f"handler error on {cmd}: {type(e).__name__}: {e}", flush=True)
            await self.error(f"command '{cmd}' failed on that input")


class GMPort(CommandPort):
    """The loopback GM stream: its own rate limit, no login or arena state."""

    non_object_text = "GM messages must be JSON objects"
    bad_cmd_text = "invalid command"

    def __init__(self, player):
        super().__init__(player)
        self.last_cmd_at = 0.0

    def handler_for(self, spec):
        return spec.gm

    async def dispatch(self, cmd, msg):
        spec = COMMANDS.get(cmd)
        handler = self.handler_for(spec) if spec else None
        if not handler:
            await self.error(f"Unknown GM command '{cmd}'.")
            return
        if time.monotonic() - self.last_cmd_at < GM_CMD_COOLDOWN_SECONDS:
            await self.error("GM command rate limit exceeded; slow down.")
            return
        self.last_cmd_at = time.monotonic()
        try:
            await handler(self.player, msg)
        except Exception as e:
            await self.error(f"GM command failed: {e}")


def bad_string_arg(cmd, msg):
    spec = COMMANDS.get(cmd)
    for key in spec.string_args if spec else ():
        if key in msg and not isinstance(msg[key], str):
            return key
    return None


# ---------------------------------------------------------------------------
# Telemetry + live dashboard
# ---------------------------------------------------------------------------

# The dashboard has no auth, so it binds loopback unless the operator opts
# into LAN exposure with TEXTMMO_HTTP_HOST or --http-host (#1146). The game
# and GM listeners keep their own bind settings. An empty value is the shell
# idiom for unset, and it would bind every interface (#1804).
HTTP_HOST = os.environ.get("TEXTMMO_HTTP_HOST") or "127.0.0.1"
HTTP_PORT = 8766
ACTIVITY_LOG_SIZE = 100
TRACK_LOG_SIZE = 30
SCORE_HISTORY_SIZE = 40

VERBOSE = os.environ.get("TEXTMMO_VERBOSE", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Metrics stay opt-in on top of the dashboard bind. Publishing aggregate
# gauges beyond this machine requires both TEXTMMO_METRICS and a wildcard
# dashboard bind (#21, #1146).
METRICS_ENABLED = os.environ.get("TEXTMMO_METRICS", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


def vlog(msg):
    if VERBOSE:
        print(f"[log] {msg}")


START_TIME = time.time()
command_log = []
track_log = {}
# Monotonic activity sequence: every command_log entry carries one, so the
# dashboard can sort across midnight (HH:MM:SS strings don't) and SSE
# consumers can resume with Last-Event-ID. Additive field, read-only use.
activity_seq = 0
# SSE fan-out for the dashboard live-activity stream (split-lane): one
# bounded queue per connected viewer. log_command (asyncio thread) drops
# an entry into each; each /api/activity/stream handler (HTTP thread)
# drains its own. Full queues drop (that viewer resyncs from the snapshot
# poll, which still carries activity), so a dead viewer never blocks the
# game loop. 2-3 viewers + bot growth: trivial.
ACTIVITY_STREAM_SIZE = 500
ACTIVITY_STREAM_MAX_SUBSCRIBERS = 16
# A single peer cannot reserve the whole pool (#1146).
ACTIVITY_STREAM_MAX_PER_CLIENT = 4
ACTIVITY_STREAM_MAX_SECONDS = 300
activity_subscribers = []
# HTTP threads append and remove concurrently, so the cap is a reservation
# under this lock rather than a racy len() check.
_activity_subscribers_lock = threading.Lock()
# log_command runs on the asyncio thread while dashboard HTTP threads read the
# log and the stream replays it, so every access goes through this lock.
_command_log_lock = threading.Lock()
_activity_peer_counts = {}
_score_history = {}
# [{ts, players_online, top_scores, market_orders, treasury, trades}]
_dashboard_history = []
_HISTORY_SAMPLE_INTERVAL = 30
_HISTORY_MAX_SAMPLES = 120  # ~1 hour of samples at 30s intervals


def _track_action(name, entry_log):
    # Identity is case-insensitive everywhere else (SCORES, name_owners), so a
    # reconnect with different casing must land in the same bucket. The entry
    # keeps the display name.
    per = track_log.setdefault(name_key(name), [])
    per.append(entry_log)
    while len(per) > TRACK_LOG_SIZE:
        del per[0]


def log_command(name, cmd, msg):
    """Record one client command with a short human-readable detail."""
    if cmd == "login":
        name = str(name or msg.get("name") or "")[:MAX_NAME_LEN]
        detail = name
    elif cmd in (
        "move",
        "attack",
        "take",
        "drop",
        "equip",
        "use",
        "buy",
        "sell",
        "craft",
    ):
        detail = str(
            msg.get("dir")
            or msg.get("target")
            or msg.get("item")
            or msg.get("recipe")
            or ""
        )
    elif cmd.startswith("market_"):
        detail = str(msg.get("item") or msg.get("id") or "")
    elif cmd.startswith("party_"):
        detail = str(msg.get("target") or "")
    elif cmd.startswith("quest"):
        detail = str(msg.get("action") or cmd)
    elif cmd.startswith("commission"):
        detail = str(
            msg.get("target") or msg.get("commission_id") or msg.get("id") or ""
        )
    elif cmd == "gather":
        detail = str(msg.get("node") or msg.get("item") or "")
    else:
        detail = ""
    detail = str(detail)[:80]
    # log_command runs before the login handler authenticates the name, so a
    # lookup here would mint or refresh SCORES for a rejected login.
    entry = (
        get_score_entry(name) if name and name != "<new>" and cmd != "login" else None
    )
    lvl = entry["level"] if entry else 1
    global activity_seq
    with _command_log_lock:
        activity_seq += 1
        entry_log = {
            "seq": activity_seq,
            "time": time.strftime("%H:%M:%S"),
            "name": name or "<new>",
            "cmd": cmd,
            "detail": detail,
            "level": lvl,
        }
        command_log.append(entry_log)
        if len(command_log) > ACTIVITY_LOG_SIZE:
            del command_log[0]
    # Snapshot under the lock: HTTP threads add and remove subscribers.
    with _activity_subscribers_lock:
        subscribers = list(activity_subscribers)
    for q in subscribers:
        try:
            q.put_nowait(entry_log)
        except queue.Full:
            pass
    if name and name != "<new>" and cmd != "login":
        # A rejected login never authenticates, so tracking it here would mint
        # a permanent key for every attempted name (#1346).
        _track_action(name, entry_log)


def _activity_snapshot():
    """Copy the activity log under its lock (HTTP threads read it)."""
    with _command_log_lock:
        return list(command_log)


def record_score_point(name, score):
    hist = _score_history.setdefault(name_key(name), [])
    hist.append((time.time(), round(score, 2)))
    while len(hist) > SCORE_HISTORY_SIZE:
        del hist[0]


def _companion_craft_cost_ratio():
    """Cheapest companion recipe's input value over the deed's own value."""
    ratios = []
    for recipe in RECIPES.values():
        result = recipe.get("result")
        value = ITEM_DEFS.get(result, {}).get("value", 0)
        if result not in COMPANION_ITEMS or value <= 0:
            continue
        cost = sum(
            ITEM_DEFS.get(iid, {}).get("value", 0) * qty
            for iid, qty in (recipe.get("inputs") or {}).items()
        )
        ratios.append(cost / value)
    return round(min(ratios), 3) if ratios else None


# Item and gold ledger (#1570). Process-lifetime counters for every unit the
# world creates or destroys; moving a unit between stores changes no counter.
# held is recomputed from the live stores on every read, so
# created - consumed - destroyed == held holds only while every store is in the
# snapshot and every mint and burn is counted. A transfer that is miscounted
# as a mint, or a store missing from the snapshot, shows up as drift instead of
# balancing silently.
LEDGER = {
    "items": {"created": 0, "consumed": 0, "destroyed": 0},
    "gold": {"created": 0, "consumed": 0, "destroyed": 0},
}
LEDGER_REASONS = {"items": {}, "gold": {}}
LEDGER_REBASES = 0


def _ledger_int(value):
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def _ledger_note(kind, field, qty, reason):
    try:
        amount = float(qty)
    except (TypeError, ValueError):
        return 0
    if amount <= 0:
        return 0
    if kind == "items":
        amount = int(amount)
        if amount <= 0:
            return 0
    else:
        amount = round(amount, 6)
    LEDGER[kind][field] = round(LEDGER[kind][field] + amount, 6)
    row = LEDGER_REASONS[kind].setdefault(
        reason, {"created": 0, "consumed": 0, "destroyed": 0}
    )
    row[field] = round(row[field] + amount, 6)
    return amount


def _item_created(qty=1, reason="other"):
    return _ledger_note("items", "created", qty, reason)


def _item_consumed(qty=1, reason="other"):
    return _ledger_note("items", "consumed", qty, reason)


def _item_destroyed(qty=1, reason="other"):
    return _ledger_note("items", "destroyed", qty, reason)


def _gold_created(amount, reason="other"):
    return _ledger_note("gold", "created", amount, reason)


def _gold_destroyed(amount, reason="other"):
    return _ledger_note("gold", "destroyed", amount, reason)


def _held_items():
    """Every item unit the world holds, summed over its stores."""
    total = sum(len(p.inventory) for p in players.values())
    for entry in SCORES.values():
        if not isinstance(entry, dict):
            continue
        total += len(entry.get("item_bank") or [])
        for job in entry.get("craft_jobs") or []:
            if isinstance(job, dict):
                total += sum(_ledger_int(q) for q in (job.get("inputs") or {}).values())
        for row in entry.get("craft_pending") or []:
            if isinstance(row, dict):
                total += _ledger_int(row.get("qty"))
    for ground in room_items.values():
        total += len(ground)
    for dungeon in dungeons.values():
        floors = getattr(dungeon, "floors", None)
        if not isinstance(floors, dict):
            continue
        for floor in floors.values():
            total += len(getattr(floor, "items", None) or [])
    for order in market_orders:
        if isinstance(order, dict) and isinstance(order.get("item"), str):
            total += 1
    for record in GUILDS.values():
        if isinstance(record, dict):
            total += len(record.get("vault_items") or [])
    for rec in FREIGHT.values():
        if isinstance(rec, dict):
            total += len(rec.get("items") or [])
    return total


def _freight_held_gold(rec):
    """Gold still escrowed by one freight row, by the state that owns it.

    fee/deposit/bonus stay on the row after they were paid, so counting the
    raw fields would double-count. A station posts no player money.
    """
    held = _ledger_int(rec.get("refund"))
    if rec.get("poster_kind") == "station":
        return held
    state = rec.get("state")
    if state == "open":
        held += _ledger_int(rec.get("fee")) + _ledger_int(rec.get("bonus"))
    elif state == "carried":
        held += (
            _ledger_int(rec.get("fee"))
            + _ledger_int(rec.get("deposit"))
            + _ledger_int(rec.get("bonus"))
        )
    return held


_held_gold_warned = False


def _held_gold():
    """Every coin the world holds, summed over its stores."""
    global _held_gold_warned
    total = sum(int(p.gold or 0) for p in players.values())
    for entry in SCORES.values():
        if isinstance(entry, dict):
            total += _ledger_int(entry.get("gold_bank"))
    total += sum(_ledger_int(value) for value in room_gold.values())
    for record in GUILDS.values():
        if isinstance(record, dict):
            total += _guild_int(record.get("vault_gold"))
    for bid in market_bids:
        if isinstance(bid, dict):
            total += _ledger_int(bid.get("price"))
    for commission in _commissions.values():
        if isinstance(commission, dict):
            total += _ledger_int(commission.get("escrow"))
    for rec in FREIGHT.values():
        if isinstance(rec, dict):
            total += _freight_held_gold(rec)
    # One numeric type at the end: an oversized stored coin is clamped into
    # float range before the float tax is added, so startup cannot raise here
    # (#2337). A real total stays far below the clamp.
    if total > COIN_TOTAL_MAX:
        if not _held_gold_warned:
            _held_gold_warned = True
            _warn_coin("world", "held gold", total, f"clamped to {COIN_TOTAL_MAX}")
        total = COIN_TOTAL_MAX
    return round(total + float(tax_treasury or 0) + float(ge_coffer["gold"] or 0), 6)


def _ledger_rebase():
    """Start the identity from the state already on disk and in memory.

    Called once after the world and its saved stores load. Everything held at
    that moment counts as the genesis mint, so a restart neither reports the
    saved world as creation nor loses counters that never persisted.
    """
    global LEDGER_REBASES
    LEDGER["items"].update(created=_held_items(), consumed=0, destroyed=0)
    LEDGER["gold"].update(created=_held_gold(), consumed=0, destroyed=0)
    for rows in LEDGER_REASONS.values():
        rows.clear()
    LEDGER_REBASES += 1


def _ledger_snapshot():
    def block(kind, held):
        row = dict(LEDGER[kind])
        row["held"] = held
        row["drift"] = round(
            row["created"] - row["consumed"] - row["destroyed"] - held, 6
        )
        return row

    return {
        "items": block("items", _held_items()),
        "gold": block("gold", _held_gold()),
        "rebases": LEDGER_REBASES,
        "reasons": {
            kind: {reason: dict(row) for reason, row in rows.items()}
            for kind, rows in LEDGER_REASONS.items()
        },
    }


def _acquisition_snapshot():
    sources = {}
    for name, stats in ACQUISITION_STATS["sources"].items():
        first = stats.get("first_earn_at")
        sources[name] = {
            "earned": stats["earned"],
            "attempts": stats["attempts"],
            "first_earn_at": round(first, 3) if first else None,
            "first_earn_s": round(first - START_TIME, 1) if first else None,
        }
    return {
        "sources": sources,
        "adoptions": dict(ACQUISITION_STATS["adoptions"]),
        "craft_cost_ratio": _companion_craft_cost_ratio(),
        "not_in_build": dict(ACQUISITION_NOT_IN_BUILD),
    }


def _quest_snapshot():
    """Dashboard quest panel: catalog, live active counts, lifetime turn-ins."""
    now = time.time()
    _prune_turnin_times(now)
    active = {qid: 0 for qid in QUESTS}
    completions = {qid: 0 for qid in QUESTS}
    tracked = frozenset(
        [QUEST_ACTIVE_KEYS[qid] for qid in QUESTS]
        + [QUEST_COMPLETION_KEYS[qid] for qid in QUESTS]
    )
    for e in list(SCORES.values()):
        # Identity stubs carry no quest field; skip the per-quest reads.
        if tracked.isdisjoint(e):
            continue
        for qid in QUESTS:
            if e.get(QUEST_ACTIVE_KEYS[qid]):
                active[qid] += 1
            completions[qid] += e.get(QUEST_COMPLETION_KEYS[qid], 0)
    return {
        "catalog": [
            {
                "id": qid,
                **{k: v for k, v in q.items() if k != "inputs"},
                "inputs": q.get("inputs", {}),
            }
            for qid, q in QUESTS.items()
        ],
        "active": active,
        "completions": completions,
        "turnins_last_min": len(quest_turnin_times),
        "recent_turnins": list(quest_turnin_feed)[-20:],
    }


def _commission_progress(c):
    """Leader progress summary for one bounty (#325): most kills by any
    single hunter plus the requirement. Display-only; fill-time
    verification from kill timestamps stays authoritative. Snapshot
    builders never mutate: the name resolves via a plain SCORES.get
    (get_score_entry would mint entries as a read side effect). Ties
    resolve to the earliest leader (dict insertion order)."""
    prog = c.get("progress")
    prog = (
        {
            hunter: count
            for hunter, count in prog.items()
            if isinstance(count, int) and not isinstance(count, bool)
        }
        if isinstance(prog, dict)
        else {}
    )
    required = c.get("required_kills", 0)
    if not prog:
        return {"leader": None, "kills": 0, "required": required}
    leader = max(prog, key=lambda k: prog[k])
    shown = SCORES.get(leader, {}).get("display_name", leader)
    return {"leader": shown, "kills": prog[leader], "required": required}


def _commission_snapshot():
    """Dashboard commissions board: open + closed bounties, newest first,
    capped (completed/cancelled records persist server-side, unbounded)."""
    cmds = sorted(_commissions.values(), key=lambda c: c.get("id", 0), reverse=True)[
        :100
    ]
    return [
        {
            "id": c.get("id"),
            "poster": c.get("poster", ""),
            "target": c.get("target", ""),
            "required_kills": c.get("required_kills", 0),
            "reward_gold": c.get("reward_gold", 0),
            "reward_xp": c.get("reward_xp", 0),
            "status": c.get("status", "open"),
            "filled_by": c.get("filled_by"),
            "created_ts": c.get("created_ts", 0),
            "progress": _commission_progress(c),
        }
        for c in cmds
    ]


def _dungeon_clears_snapshot():
    """Group-vs-solo clear stats (#335): how far each formation got, plus the
    recent clear log. Open evaluation -- whether supported groups clear what
    solos cannot is a data question, not an assertion."""
    solo = [c for c in dungeon_clear_log if c["solo"]]
    groups = [c for c in dungeon_clear_log if not c["solo"]]
    return {
        "solo_clears": len(solo),
        "group_clears": len(groups),
        "solo_max_floor": max((c["floor"] for c in solo), default=0),
        "group_max_floor": max((c["floor"] for c in groups), default=0),
        "recent": list(dungeon_clear_log)[-20:],
    }


def _companion_lineage_snapshot():
    """Lifetime breeding aggregates from the durable summary (#1299, #1310).

    The recovery journal keeps only the newest 16 done entries. Folded rows
    stay as compact records in the same file, and every row is replayed in its
    original time order. That keeps lifetime counts and sender depths across
    compaction and restart, including when an older row finishes after a newer
    one was folded. A journal written before compact rows existed works from
    its summary and retained rows.
    """
    base, facts, entries = _lineage_state(_load_breeding_journal_payload())
    return _lineage_snapshot_from_summary(_lineage_with_window(base, entries, facts))


def _market_spread(orders, bids):
    """Top-of-book gap, reported only when both sides are the same item.

    The highest bid and the lowest ask can belong to unrelated goods; the
    difference between them is not a spread (#1719).
    """
    best_bid = max(bids, key=lambda b: b["price"], default=None)
    best_ask = min(orders, key=lambda o: o["price"], default=None)
    if best_bid is None or best_ask is None or best_bid["item"] != best_ask["item"]:
        return {"best_bid": None, "best_ask": None}
    return {"best_bid": best_bid["price"], "best_ask": best_ask["price"]}


# ---------------------------------------------------------------------------
# Read-only agent exports (#2292, #2297): the catalog and the HTTP API shape.
# ---------------------------------------------------------------------------


def _market_metadata():
    """Market terms the handlers enforce, for the catalog export."""
    return {
        "tax_rate": TAX_RATE,
        "tax_min": TAX_MINIMUM,
        "order_ttl_s": MARKET_ORDER_TTL_SECONDS,
        "time_skew_s": MARKET_TIME_SKEW_SECONDS,
        "slots_base": MARKET_ORDER_SLOTS_BASE,
        "slot_price_base": MARKET_SLOT_PRICE_BASE,
        "slots_max": MARKET_SLOTS_MAX,
        "price_max": MARKET_PRICE_MAX,
        "history_size": MARKET_HISTORY_SIZE,
    }


def _limit_settings():
    """The caps and quotas this server runs with, as numbers (#2296)."""
    return {
        "max_connections": MAX_TOTAL_CONNECTIONS,
        "max_peer_connections": MAX_PEER_CONNECTIONS,
        "max_room_players": MAX_PLAYERS_PER_ROOM,
        "outbound_queue": OUTBOUND_QUEUE_MAX,
        "http_body_max": {
            "config": _CONFIG_BODY_MAX,
            "train": _TRAIN_BODY_MAX,
            "agents": _AGENT_BODY_MAX,
        },
        "activity_stream": {
            "size": ACTIVITY_STREAM_SIZE,
            "max_subscribers": ACTIVITY_STREAM_MAX_SUBSCRIBERS,
            "max_per_client": ACTIVITY_STREAM_MAX_PER_CLIENT,
            "max_seconds": ACTIVITY_STREAM_MAX_SECONDS,
        },
        "gm_command_cooldown_s": GM_CMD_COOLDOWN_SECONDS,
    }


def _limits_payload():
    """Read-only limits plus current usage (#2296).

    Counts only: the dashboard can be exposed off-box, so no peer address
    or player name leaves through this route.
    """
    with _activity_subscribers_lock:
        subscribers = len(activity_subscribers)
        activity_peers = len(_activity_peer_counts)
    # dict() is one C-level copy: iterating the live table could see the
    # connection handler add or drop a peer mid-read.
    peer_counts = dict(_peer_connections)
    return {
        "settings": _limit_settings(),
        "usage": {
            "connections": len(players),
            "connected_peers": len(peer_counts),
            "busiest_peer_connections": max(peer_counts.values(), default=0),
            "activity_subscribers": subscribers,
            "activity_peers": activity_peers,
            "gm_streams": len(GM_STREAMS),
        },
    }


def _whoami_payload(peer, host, user_agent):
    """What this client is to the server: identity, session and limits.

    Read-only and bounded: Host and User-Agent are client input, so they
    are truncated before they are echoed back (#2295).
    """
    loopback = _loopback_peer(peer)
    with _activity_subscribers_lock:
        peer_streams = _activity_peer_counts.get(peer, 0)
    peer_connections = dict(_peer_connections).get(peer, 0)
    return {
        "client": {
            "peer": peer,
            "loopback": loopback,
            "writes_allowed": loopback,
            "host": str(host or "")[:200],
            "user_agent": str(user_agent or "")[:200],
        },
        "server": {
            "protocol_version": PROTOCOL_VERSION,
            "ws_port": PORT,
            "gm_port": GM_PORT,
            "http_port": HTTP_PORT,
            "uptime_s": int(time.time() - START_TIME),
            "start_ts": START_TIME,
        },
        "session": {
            "connections": len(players),
            "peer_connections": peer_connections,
            "peer_activity_streams": peer_streams,
        },
        "limits": _limit_settings(),
    }


def _catalog_payload():
    """Read-only catalog export: items, recipes, quests and market terms.

    Copies each table so a request never iterates a live one while the game
    thread mutates it. No player, order or score data is included.
    """
    return {
        "items": copy.deepcopy(dict(sorted(ITEM_DEFS.items()))),
        "recipes": copy.deepcopy(RECIPE_VIEWS),
        "quests": copy.deepcopy(dict(sorted(QUESTS.items()))),
        "market": _market_metadata(),
    }


def _openapi_payload():
    """OpenAPI 3.1 description of the dashboard HTTP API (#2297).

    The routes live in do_GET/do_POST; tests/test_catalog_openapi.py walks
    those methods so this document cannot silently miss one.
    """

    def json_ok(description="JSON payload"):
        return {
            "200": {
                "description": description,
                "content": {"application/json": {"schema": {"type": "object"}}},
            }
        }

    def html_ok(description="The dashboard page"):
        return {
            "200": {
                "description": description,
                "content": {"text/html": {"schema": {"type": "string"}}},
            }
        }

    def error(code, description):
        return {str(code): {"description": description}}

    def write_responses():
        return {
            **json_ok("The write was applied"),
            **error(400, "The body is not a JSON object the endpoint accepts"),
            **error(403, "The peer or Origin is not loopback"),
            **error(415, "Content-Type is not application/json"),
        }

    json_body = {
        "application/json": {"schema": {"type": "object", "additionalProperties": True}}
    }
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Small text MMO dashboard API",
            "version": "1.0.0",
            "description": (
                "The dashboard's HTTP surface. Every GET is read-only. "
                "POST writes are loopback-only."
            ),
        },
        "servers": [{"url": "/"}],
        "paths": {
            "/api/state": {
                "get": {
                    "summary": "World snapshot the dashboard polls",
                    "responses": json_ok(),
                }
            },
            "/api/arena/{match_id}": {
                "get": {
                    "summary": "Live spectator view of one arena match",
                    "parameters": [
                        {
                            "name": "match_id",
                            "in": "path",
                            "required": True,
                            "schema": {"type": "integer"},
                        }
                    ],
                    "responses": {
                        **json_ok("The match view"),
                        **error(404, "No such live match"),
                        **error(503, "The match changed while reading"),
                    },
                }
            },
            "/health": {
                "get": {
                    "summary": "Liveness probe with cached scalars",
                    "responses": json_ok(),
                }
            },
            "/": {
                "get": {
                    "summary": "The dashboard page",
                    "responses": html_ok(),
                }
            },
            "/dashboard.html": {
                "get": {
                    "summary": "The dashboard page",
                    "responses": html_ok(),
                }
            },
            "/v2": {
                "get": {
                    "summary": "Alias of the dashboard page",
                    "responses": html_ok(),
                }
            },
            "/uplot.min.js": {
                "get": {
                    "summary": "Vendored chart library",
                    "responses": {
                        "200": {
                            "description": "JavaScript",
                            "content": {
                                "application/javascript": {"schema": {"type": "string"}}
                            },
                        }
                    },
                }
            },
            "/api/config": {
                "get": {
                    "summary": "Config editor schema and current values",
                    "responses": json_ok(),
                },
                "post": {
                    "summary": "Apply a batch of config edits",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["file", "edits"],
                                    "properties": {
                                        "file": {"type": "string"},
                                        "edits": {"type": "object"},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        **write_responses(),
                        **error(
                            409,
                            "The config file is from a version this build does not read",
                        ),
                        **error(500, "The config write failed"),
                        **error(503, "The config editor is unavailable"),
                    },
                },
            },
            "/api/runs": {
                "get": {
                    "summary": "Run index and per-run sample history",
                    "parameters": [
                        {
                            "name": "runs",
                            "in": "query",
                            "description": (
                                "Run ids to include, repeated or comma-separated"
                            ),
                            "schema": {"type": "string"},
                        }
                    ],
                    "responses": json_ok(),
                }
            },
            "/api/trainers": {
                "get": {
                    "summary": "Trainer launch schema",
                    "responses": json_ok(),
                }
            },
            "/api/train/status": {
                "get": {
                    "summary": "The trainer this server started",
                    "responses": json_ok(),
                }
            },
            "/api/train/start": {
                "post": {
                    "summary": "Start a trainer",
                    "requestBody": {"required": True, "content": json_body},
                    "responses": {
                        **write_responses(),
                        **error(409, "A training run is already going"),
                        **error(501, "A bundle cannot start a trainer"),
                        **error(500, "The trainer could not be started"),
                    },
                }
            },
            "/api/train/stop": {
                "post": {
                    "summary": "Stop the trainer this server started",
                    "requestBody": {"required": True, "content": json_body},
                    "responses": {
                        **write_responses(),
                        **error(409, "No training run to stop"),
                        **error(500, "The trainer would not stop"),
                    },
                }
            },
            "/api/agents/status": {
                "get": {
                    "summary": "The conductor this server started",
                    "responses": json_ok(),
                }
            },
            "/api/agents/start": {
                "post": {
                    "summary": "Start a conductor for one plugin slot",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["plugin"],
                                    "properties": {
                                        "plugin": {"type": "string"},
                                        "agents": {"type": "integer"},
                                        "duration": {"type": "number"},
                                        "config": {"type": "object"},
                                    },
                                }
                            }
                        },
                    },
                    "responses": {
                        **write_responses(),
                        **error(409, "An agent run is already going"),
                        **error(501, "A bundle cannot start a conductor"),
                        **error(500, "The conductor could not be started"),
                    },
                }
            },
            "/api/agents/stop": {
                "post": {
                    "summary": "Stop the conductor this server started",
                    "requestBody": {"required": True, "content": json_body},
                    "responses": {
                        **write_responses(),
                        **error(409, "No agent run to stop"),
                        **error(500, "The conductor would not stop"),
                    },
                }
            },
            "/api/plugins": {
                "get": {
                    "summary": "Admitted plugins, refusals and schemas",
                    "responses": json_ok(),
                }
            },
            "/api/activity/stream": {
                "get": {
                    "summary": "Server-sent activity events",
                    "parameters": [
                        {
                            "name": "since",
                            "in": "query",
                            "schema": {"type": "integer"},
                        },
                        {
                            "name": "probe",
                            "in": "query",
                            "description": "1 asks whether the stream is allowed",
                            "schema": {"type": "integer", "enum": [1]},
                        },
                        {
                            "name": "Last-Event-ID",
                            "in": "header",
                            "schema": {"type": "integer"},
                        },
                    ],
                    "responses": {
                        "200": {
                            "description": "text/event-stream frames",
                            "content": {
                                "text/event-stream": {"schema": {"type": "string"}}
                            },
                        },
                        **error(403, "Not a loopback peer or Origin"),
                        **error(503, "The subscriber quota is full"),
                    },
                }
            },
            "/metrics": {
                "get": {
                    "summary": "Prometheus text metrics when --metrics is on",
                    "responses": {
                        "200": {
                            "description": "Metrics text",
                            "content": {"text/plain": {"schema": {"type": "string"}}},
                        },
                        **error(404, "Metrics are disabled"),
                    },
                }
            },
            "/api/catalog": {
                "get": {
                    "summary": "Items, recipes, quests and market terms",
                    "responses": json_ok(),
                }
            },
            "/api/whoami": {
                "get": {
                    "summary": "This client's identity, session and limits",
                    "responses": json_ok(),
                }
            },
            "/api/limits": {
                "get": {
                    "summary": "Limit settings and current usage",
                    "responses": json_ok(),
                }
            },
            "/api/openapi.json": {
                "get": {
                    "summary": "This document",
                    "responses": json_ok(),
                }
            },
        },
    }


def world_snapshot():
    rooms = []
    player_list = list(players.values())
    dungeon_list = list(dungeons.values())
    market_order_list = list(market_orders)
    market_bid_list = list(market_bids)
    score_list = list(SCORES.values())
    # One score entry per player per snapshot: the room roster, the player
    # panel, the Bank tab and adaptive_score all read the same entry, and
    # each raw lookup re-runs the full default backfill.
    entries = {}
    _npc_index_sync()
    players_by_room = defaultdict(list)
    for rid, member_ids in room_members.items():
        players_by_room[rid] = [
            players[pid]
            for pid in member_ids
            if pid in players and players[pid].logged_in
        ]

    def entry_for(name):
        key = name.lower()
        entry = entries.get(key)
        if entry is None:
            entry = get_score_entry(name)
            entries[key] = entry
        return entry

    for rid, r in ROOMS.items():
        rooms.append(
            {
                "id": rid,
                "name": r["name"],
                "region": r.get("region", ""),
                "density": r.get("density", 0),
                "shelter": bool(r.get("shelter", False)),
                "wild": bool(r.get("wild", False)),
                "exits": [
                    {"dir": d, "to": t, "to_name": ROOMS.get(t, {}).get("name", t)}
                    for d, t in r.get("exits", {}).items()
                ],
                "players": [
                    {"name": p.name, "level": entry_for(p.name)["level"]}
                    for p in players_by_room.get(rid, ())
                ],
                "npcs": [
                    {
                        "name": n["name"],
                        "alive": n["alive"],
                        "hp": n["hp"],
                        "max_hp": n["max_hp"],
                    }
                    for n in _npcs_by_room.get(rid, ([], []))[1]
                ],
                "items": [_iname(i) for i in room_items.get(rid, [])],
                "gold": room_gold.get(rid, 0),
            }
        )
    online_players = []
    for p in player_list:
        if not p.logged_in:
            continue
        e = entry_for(p.name)
        online_players.append(
            {
                "name": p.name,
                "level": e["level"],
                "score": round(e["score"], 2),
                "score_history": [
                    s for _, s in _score_history.get(name_key(p.name), [])
                ],
                "kills": e.get("kills", 0),
                "deaths": e.get("deaths", 0),
                "wild_deaths": e.get("wild_deaths", 0),
                "civ_deaths": e.get("civ_deaths", 0),
                "gold": p.gold,
                "bank": e.get("gold_bank", 0),
                "hp": p.hp,
                "max_hp": p.max_hp,
                "defense": _player_defense(p),
                **_player_status_view(p),
                "adaptive_score": adaptive_score(p, e),
                "variety": round(compute_variety(e), 2),
                "room": p.room,
                "last_action": (
                    track_log.get(name_key(p.name), [{}])[-1].get("cmd", "")
                    if track_log.get(name_key(p.name))
                    else ""
                ),
                "companion": _companion_view(p),
                "recent_actions": list(track_log.get(name_key(p.name), [])),
            }
        )
    scores = sorted(
        [
            {
                "name": e.get("display_name"),
                "score": round(e.get("score", 0), 2),
                "level": e.get("level", 1),
            }
            for e in score_list
            if not _identity_stub(e)
        ],
        key=lambda x: x["score"],
        reverse=True,
    )
    dungeon_views = []
    for d in dungeon_list:
        floors = []
        max_floor = 0
        for fno, f in sorted(d.floors.items()):
            max_floor = max(max_floor, fno)
            floors.append(
                {
                    "floor": fno,
                    "guards_alive": sum(1 for g in f.guards if g["alive"]),
                    "guards_total": len(f.guards),
                    "cleared": f.cleared,
                }
            )
        members = []
        party = parties.get(d.party_id)
        if party:
            for mid in party.member_ids:
                m = players.get(mid)
                if m:
                    members.append(m.name)
        dungeon_views.append(
            {
                "id": d.id,
                "party": members,
                "max_floor_reached": max_floor,
                "floors": floors,
            }
        )
    bosses = [
        {
            "name": n["name"],
            "room": n["room"],
            "hp": n["hp"],
            "max_hp": n["max_hp"],
            "attack": n["attack"],
        }
        for n in npcs.values()
        if str(n["id"]).startswith("boss_") and n["alive"]
    ]
    buffs_view = {}
    for k in ("xp", "gold"):
        remaining = max(0, int(buffs.get(k, 0) - time.time()))
        buffs_view[k] = remaining
    return {
        "server": {
            "ws_port": PORT,
            "gm_port": GM_PORT,
            "uptime": int(time.time() - START_TIME),
            "start_ts": START_TIME,
            "players_online": len(online_players),
            "connections": len(players),
            "scores_save_blocked": SCORES_FILE_BLOCKED,
        },
        "rooms": rooms,
        "players": online_players,
        "scores": scores,
        "activity": _activity_snapshot(),
        "death_log": list(DEATH_LOG),
        "freight": {
            "open": sum(1 for r in FREIGHT.values() if r["state"] == "open"),
            "carried": sum(1 for r in FREIGHT.values() if r["state"] == "carried"),
            "delivered": FREIGHT_STATS["delivered"],
            "posted": FREIGHT_STATS["posted"],
            "lost": FREIGHT_STATS["lost"],
            "deposits_forfeited": FREIGHT_STATS["deposits_forfeited"],
        },
        "bank": _bank_snapshot(entries),
        "market": {
            "treasury": round(tax_treasury, 2),
            "collected_lifetime": round(tax_collected_lifetime, 2),
            "sunk_lifetime": round(tax_sunk_lifetime, 2),
            "ge_coffer": _ge_coffer_snapshot(),
            "reserve": TREASURY_RESERVE,
            "tax_rate": TAX_RATE,
            "tax_min": TAX_MINIMUM,
            "tax_effective_pct": _realized_tax_pct(),
            "trade_count": sum(e.get("trades_completed", 0) for e in score_list),
            "orders": [
                {
                    "id": o["id"],
                    "seller": o["seller"],
                    "item": ITEM_DEFS.get(o["item"], {}).get("name", o["item"]),
                    "price": o["price"],
                    "ts": o.get("ts", 0),
                }
                for o in market_order_list
            ],
            "bids": [
                {
                    "id": b["id"],
                    "buyer": b["buyer"],
                    "item": ITEM_DEFS.get(b["item"], {}).get("name", b["item"]),
                    "price": b["price"],
                    "ts": b.get("ts", 0),
                }
                for b in market_bid_list
            ],
            "spread": _market_spread(market_order_list, market_bid_list),
            "history": list(market_history),
            # Static terms the market enforces, for the read-only dashboard
            # panel (#2293). Additive: consumers ignore unknown keys.
            "rules": {
                "order_ttl_s": MARKET_ORDER_TTL_SECONDS,
                "time_skew_s": MARKET_TIME_SKEW_SECONDS,
                "slots_base": MARKET_ORDER_SLOTS_BASE,
                "slot_price_base": MARKET_SLOT_PRICE_BASE,
                "slots_max": MARKET_SLOTS_MAX,
                "price_max": MARKET_PRICE_MAX,
                "history_size": MARKET_HISTORY_SIZE,
            },
        },
        "combat": {
            "player_damage": DAMAGE_STATS["player"],
            "companion_damage": DAMAGE_STATS["companion"],
        },
        "acquisition": _acquisition_snapshot(),
        "npc_ai": _npc_ai_snapshot(),
        "intel": _intel_snapshot(),
        "buffs": buffs_view,
        "bosses": bosses,
        "dungeons": dungeon_views,
        "quests": _quest_snapshot(),
        "commissions": _commission_snapshot(),
        "guilds": {**guild_telemetry(), "history": list(guild_feed)[-20:]},
        "craft_history": list(craft_feed)[-20:],
        "commission_history": list(comm_feed)[-20:],
        "dungeon_clears": _dungeon_clears_snapshot(),
        "companion_lineage": _companion_lineage_snapshot(),
        "recipes": RECIPE_VIEWS,
        "catalog": {
            "players": sorted([p.name for p in player_list if p.logged_in]),
            "items": sorted([v["name"] for v in ITEM_DEFS.values()]),
            "rooms": sorted(list(ROOMS.keys())),
        },
        "history": list(_dashboard_history),
        "arena": arena_snapshot(),
    }


world_snapshot_json = None

# /api/state, /health and /metrics serve this cache, so the refresh loop only
# rebuilds while one of them has polled recently. HTTP threads write the
# timestamp and the event loop reads it; one float store is atomic enough.
SNAPSHOT_IDLE_SECONDS = 5.0
last_snapshot_poll = 0.0
last_snapshot_at = 0.0
_snapshot_condition = threading.Condition()
_snapshot_version = 0


def note_snapshot_poll():
    global last_snapshot_poll
    last_snapshot_poll = time.time()


def _snapshot_demanded(now=None):
    now = time.time() if now is None else now
    return now - last_snapshot_poll <= SNAPSHOT_IDLE_SECONDS


def _snapshot_fresh():
    return time.time() - last_snapshot_at <= SNAPSHOT_REFRESH_SECONDS * 2


def _snapshot_version_now():
    with _snapshot_condition:
        return _snapshot_version


def _publish_snapshot():
    global _snapshot_version
    with _snapshot_condition:
        _snapshot_version += 1
        _snapshot_condition.notify_all()


def snapshot_for_response(timeout=2.5):
    """The cached snapshot, waiting one tick for a rebuild after an idle gap.

    A one-shot reader must not get a snapshot from before its own action, so
    the first poll re-arms the loop and waits for the rebuild it triggers.
    """
    note_snapshot_poll()
    if _snapshot_fresh():
        return world_snapshot_json
    seen = _snapshot_version_now()
    if _snapshot_fresh():
        return world_snapshot_json
    with _snapshot_condition:
        _snapshot_condition.wait_for(lambda: _snapshot_version > seen, timeout)
    return world_snapshot_json


# The activity command log is loopback-only on its own stream, so the
# off-box copy of the snapshot is built once per refresh with it removed
# (#2421), instead of a parse per request.
_lan_snapshot_json = None
_lan_snapshot_version = -1


def _lan_snapshot(state):
    global _lan_snapshot_json, _lan_snapshot_version
    version = _snapshot_version_now()
    if _lan_snapshot_json is not None and _lan_snapshot_version == version:
        return _lan_snapshot_json
    try:
        body = json.loads(state) if state else {}
    except (TypeError, ValueError):
        body = {}
    body.pop("activity", None)
    _lan_snapshot_json = json.dumps(body)
    _lan_snapshot_version = version
    return _lan_snapshot_json


def state_payload(peer):
    """The /api/state body for one peer.

    The Host header only says what the client claims, so the activity log is
    filtered on the real peer address, the same one the stream checks.
    """
    state = snapshot_for_response()
    if _loopback_peer(peer):
        return state if state is not None else "{}"
    return _lan_snapshot(state)


# Parsing the full snapshot on every /health probe cost ms (#759). The
# refresh loop builds these scalars beside the JSON string, so a probe is a
# dict lookup; a cold cache still reads the JSON cache exactly once.
_health_scalars_cache = None


def _set_health_scalars(snap):
    global _health_scalars_cache
    server = snap.get("server") or {}
    _health_scalars_cache = {"players_online": server.get("players_online", 0)}


def _health_scalars():
    if _health_scalars_cache is None:
        try:
            snap = json.loads(world_snapshot_json) if world_snapshot_json else {}
        except (TypeError, ValueError):
            snap = {}
        _set_health_scalars(snap)
    return _health_scalars_cache


def refresh_snapshot_json():
    global world_snapshot_json, last_snapshot_at
    try:
        snap = world_snapshot()
        world_snapshot_json = json.dumps(snap)
        last_snapshot_at = time.time()
        _set_health_scalars(snap)
    except Exception:
        traceback.print_exc()
        return
    _publish_snapshot()


def _refresh_snapshot_if_demanded(now=None):
    if not _snapshot_demanded(now):
        return False
    refresh_snapshot_json()
    return True


async def dashboard_refresh_loop():
    last_sample = 0.0
    while True:
        await asyncio.sleep(SNAPSHOT_REFRESH_SECONDS)
        now = time.time()
        if now - last_sample >= _HISTORY_SAMPLE_INTERVAL:
            last_sample = now
            top = sorted(
                [
                    {
                        "name": e.get("display_name", "?"),
                        "score": round(e.get("score", 0), 2),
                    }
                    for e in SCORES.values()
                    if not _identity_stub(e)
                ],
                key=lambda x: x["score"],
                reverse=True,
            )[:5]
            _dashboard_history.append(
                {
                    "ts": now,
                    "players_online": sum(1 for p in players.values() if p.logged_in),
                    "top_scores": top,
                    # Market snapshot for volume charts (additive; old readers
                    # ignore unknown keys, so this never breaks the protocol).
                    "market_orders": len(market_orders),
                    "treasury": round(tax_treasury, 2),
                    "trades": sum(
                        e.get("trades_completed", 0) for e in SCORES.values()
                    ),
                }
            )
            if len(_dashboard_history) > _HISTORY_MAX_SAMPLES:
                del _dashboard_history[0]
        _refresh_snapshot_if_demanded(now)


def _memory_mb():
    """Process RSS in MB (stdlib only). None where unreadable."""
    try:
        import resource

        # ru_maxrss is bytes on macOS and kilobytes elsewhere.
        divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 1)
    except Exception:
        return None


# Aggregate numbers only: this route is unauthenticated and LAN-visible (#21).
def _metrics_text():
    try:
        snap = json.loads(world_snapshot_json) if world_snapshot_json else {}
    except (TypeError, ValueError):
        snap = {}
    server = snap.get("server") or {}
    rooms = snap.get("rooms") or []
    market = snap.get("market") or {}
    freight = snap.get("freight") or {}
    series = {
        "mmo_uptime_seconds": (server.get("uptime", 0), "Server uptime in seconds."),
        "mmo_players_online": (server.get("players_online", 0), "Players logged in."),
        "mmo_connections": (server.get("connections", 0), "Live connections."),
        "mmo_rooms": (len(rooms), "Rooms in the world."),
        "mmo_npcs_alive": (
            sum(1 for r in rooms for n in (r.get("npcs") or []) if n.get("alive")),
            "Living NPCs across all rooms.",
        ),
        "mmo_bosses_alive": (len(snap.get("bosses") or []), "Living world bosses."),
        "mmo_dungeons_active": (
            len(snap.get("dungeons") or []),
            "Active instanced dungeons.",
        ),
        "mmo_trade_count": (market.get("trade_count", 0), "Completed market trades."),
        "mmo_market_orders": (len(market.get("orders") or []), "Open market orders."),
        "mmo_market_bids": (len(market.get("bids") or []), "Open market bids."),
        "mmo_freight_delivered": (
            freight.get("delivered", 0),
            "Freight contracts delivered.",
        ),
    }
    memory_mb = _memory_mb()
    if memory_mb is not None:
        series["mmo_memory_mb"] = (memory_mb, "Process resident memory in MB.")
    lines = []
    for name in sorted(series):
        value, help_text = series[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} gauge")
        lines.append(f"{name} {value}")
    return "\n".join(lines) + "\n"


def _runs_payload(query, root=None):
    """Run index for the dashboard Runs tab (#65).

    Read fresh on every request (no cache): the runs directory is written by
    independent trainer processes, so a cached copy would show a stale
    "which run is best".  The ml/ module is flat-imported like the trainers
    do it, and every failure degrades to an empty index rather than taking
    the dashboard down with it.
    """
    try:
        if join(dirname(abspath(__file__)), "ml") not in sys.path:
            sys.path.insert(0, join(dirname(abspath(__file__)), "ml"))
        import runlog

        return runlog.runs_payload(root=root, ids=runlog.parse_run_ids(query) or None)
    except Exception:  # noqa: BLE001 - the dashboard gets an empty index instead
        return {
            "root_name": "",
            "runs": [],
            "fields": [],
            "kind_fields": {},
            "error": "run log unavailable",
        }


# ---------------------------------------------------------------------------
# Config editor (#63). Two operator-editable files, one endpoint pair:
# GET returns the editable schema + current values, POST writes a batch of
# edits. Writes are refused off-box (see the loopback gate in do_POST).
# ---------------------------------------------------------------------------
_ML_CONFIG_FILE = _config_file(join("ml", "ml_config.json"))
_CONFIG_BODY_MAX = 64 * 1024
_CONFIG_VALUES_MAX = 200
_CONFIG_TEXT_MAX = 200
# ThreadingHTTPServer runs each POST in its own thread, and a save is a
# read-modify-write of the whole file: without this, two overlapping saves
# both read the old text and the last writer drops the other's edit (#1770).
_CONFIG_WRITE_LOCK = threading.Lock()


def _config_path(file_id):
    """Resolve at call time, not import time.

    CONFIG_FILE is reassigned by --config (server.py ~L5682), and the editor
    must write the file this process is actually reading, not the default
    location.
    """
    if file_id == "server":
        return CONFIG_FILE
    return _ML_CONFIG_FILE


def _config_display_path(file_id):
    """The edited file's name, never an absolute host path (#2111).

    The default file keeps its repo-relative shape; a --config overlay is
    reported by its own basename instead of the schema's default label.
    """
    meta = config_schema.FILES[file_id]
    path = _config_path(file_id)
    name = os.path.basename(path)
    directory = os.path.dirname(meta["path"])
    if (
        directory
        and os.path.basename(os.path.dirname(os.path.abspath(path))) == directory
    ):
        return f"{directory}/{name}"
    return name


# Seconds a dashboard connection may sit idle or half-sent before its thread
# is released (#1582).
DASHBOARD_REQUEST_TIMEOUT = 10


def _loopback_peer(host):
    """Loopback-only allowlist, same one the GM stream uses.

    The dashboard binds 127.0.0.1 by default; TEXTMMO_HTTP_HOST or --http-host
    opts into LAN exposure, and that off-box viewer can read the config but
    must not be able to write it.

    127.0.0.0/8 rather than just 127.0.0.1: the whole /8 is loopback by
    definition, and an IPv4-mapped peer (::ffff:127.0.0.1) arrives as that
    string on a dual-stack socket. Both are this machine, so refusing them
    would only cost the operator their own dashboard.
    """
    text = str(host).removeprefix("::ffff:")
    # The trailing dot is the DNS root label, so localhost. is localhost
    # (#1900). Only one dot can be the root.
    text = text.removesuffix(".")
    if text == "localhost":
        return True
    try:
        # Parse, never prefix-match: "127.0.evil.com" starts with 127. but is
        # an attacker-owned name, and Host/Origin feed this a hostname.
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _loopback_origin(origin, port=None):
    """True when a browser Origin names this machine's own dashboard.

    A cross-origin page POSTing to the dashboard sends its own Origin and
    cannot forge it, so refusing everything else is what stops a page the
    operator happens to be browsing from rewriting their config.

    port is the one the caller serves on (#1581), so a loopback Origin from
    some other local service is refused. None skips that check for a caller
    that takes any loopback page, such as the GM stream, whose console only
    needs the host to be local.
    """
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    if parts.scheme not in ("http", "https"):
        return False
    if port is not None:
        try:
            got = parts.port
        except ValueError:
            return False
        if got is None:
            got = 80 if parts.scheme == "http" else 443
        if got != port:
            return False
    host = parts.hostname or ""
    # The GM gate matches IPs only because remote_address is an IP tuple. An
    # Origin carries a hostname, so "localhost" has to be accepted here or the
    # operator's own dashboard refuses its own writes in the common case.
    return host == "localhost" or _loopback_peer(host)


def _loopback_host(host_header, bind_host):
    """True when a Host header cannot be a DNS-rebinding name (#1585).

    A page at evil.com that rebinds the name to 127.0.0.1 reaches the
    dashboard with `Host: evil.com`; reads need no auth, so the Host check is
    the only thing that stops it reading player and market state. Enforced
    only for a loopback bind: a wildcard bind is an explicit exposure
    decision where any Host is legitimate.
    """
    # --http-host may arrive bracketed for IPv6 ([::1]) while the bind strips
    # the brackets; the check must read the same address (#2158).
    bind_host = str(bind_host).strip("[]")
    if not _loopback_peer(bind_host):
        return True
    if not host_header:
        return False
    from urllib.parse import urlsplit

    try:
        name = urlsplit("//" + host_header).hostname or ""
    except ValueError:
        return False
    return name == "localhost" or _loopback_peer(name)


def _shown_host(host):
    """The host to print for a dashboard bind address (#2114).

    localhost only for loopback and wildcard binds, where it resolves to the
    listener. A specific address prints itself, or nothing listens there.
    """
    if host in ("", "0.0.0.0", "::", "127.0.0.1", "::1", "localhost"):
        return "localhost"
    return f"[{host}]" if ":" in host else host


def _host_port(host_header, fallback):
    """The port the browser addressed, read from its Host header.

    A forwarded port (SSH tunnel, reverse proxy) differs from HTTP_PORT, and
    the browser's Origin carries the forwarded authority, so comparing the
    Origin to the bind port refuses every write through the tunnel (#1957).
    A Host without a port means the scheme default, 80 for this dashboard.
    """
    if not host_header:
        return fallback
    from urllib.parse import urlsplit

    try:
        port = urlsplit("//" + host_header).port
    except ValueError:
        return fallback
    return 80 if port is None else port


def _config_read(path, file_id=None):
    """(data, error). A file that does not parse is reported, not rewritten."""
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            text = handle.read()
    except FileNotFoundError:
        return None, "file not found"
    except UnicodeDecodeError:
        # Not UTF-8: the editor can still show the file as unreadable instead
        # of dropping the connection (#2064).
        return None, "unreadable (not UTF-8)"
    except OSError as exc:
        return None, f"unreadable ({exc.strerror or exc})"
    if not text.strip():
        return None, "file is empty"
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        # Deep nesting raises RecursionError and a huge integer ValueError,
        # neither of which is a JSONDecodeError (#2105).
        return None, f"invalid JSON ({exc})"
    if not isinstance(data, dict):
        return None, f"top-level value must be an object, got {type(data).__name__}"
    if file_id is not None:
        try:
            # A version this build does not read is reported and never
            # rewritten by the editor (#2388).
            config_schema.check_version(file_id, data)
        except config_schema.ConfigError as exc:
            return data, str(exc)
    return data, ""


def _config_base_path(file_id):
    """The file a --config overlay layers on, or None without an overlay.

    CONFIG_FILE is reassigned by --config after the default file was already
    applied, so this process runs with both files' values. The editor has to
    show that same layering; writes still go to the overlay alone.
    """
    if file_id != "server":
        return None
    base = _config_file("server_config.json")
    current = _config_path(file_id)
    if os.path.normcase(os.path.abspath(base)) == os.path.normcase(
        os.path.abspath(current)
    ):
        return None
    return base


def _export_config_paths():
    """Publish the config files this process loaded for child provenance.

    Children inherit these, so their checkpoint hash covers the same files,
    including the base under an overlay (#2282).
    """
    os.environ["TEXTMMO_SERVER_CONFIG"] = abspath(CONFIG_FILE)
    os.environ["TEXTMMO_ML_CONFIG"] = abspath(_ML_CONFIG_FILE)
    base = _config_base_path("server")
    if base is None:
        os.environ.pop("TEXTMMO_SERVER_CONFIG_BASE", None)
    else:
        os.environ["TEXTMMO_SERVER_CONFIG_BASE"] = abspath(base)


def _config_payload():
    """Editor schema + current values for every field of both config files.

    Read fresh per request: the files are edited outside the server too, and a
    cached copy would let the operator save a value they cannot see.
    """
    try:
        import config_schema
    except ImportError as exc:
        return {
            "editable": False,
            "files": [],
            "presets": [],
            "error": f"config editor unavailable ({exc})",
        }

    files = []
    for file_id in ("server", "ml"):
        meta = config_schema.FILES[file_id]
        data, error = _config_read(_config_path(file_id), file_id)
        base_path = _config_base_path(file_id)
        inherited = {}
        base_error = ""
        if base_path is not None:
            base_data, base_error = _config_read(base_path, file_id)
            # A base this build cannot read must not look like inherited
            # values; report it instead (#2437).
            if not base_error and isinstance(base_data, dict):
                inherited = base_data
        sections = []
        for section, keys in config_schema.sections(file_id):
            body = data.get(section) if isinstance(data, dict) else None
            body = body if isinstance(body, dict) else {}
            base_body = inherited.get(section)
            base_body = base_body if isinstance(base_body, dict) else {}
            fields = []
            for key in keys:
                spec = config_schema.field_spec(file_id, section, key)
                default = _config_default(file_id, key)
                present = key in body
                if present:
                    value, source = body[key], "file"
                elif key in base_body:
                    value, source = base_body[key], "base"
                else:
                    value, source = default, "default"
                try:
                    text = (
                        config_schema.format_value(spec, value)
                        if value is not None
                        else ""
                    )
                except (TypeError, ValueError, OverflowError):
                    text = str(value)
                fields.append(
                    {
                        "key": key,
                        "section": section,
                        "type": spec["type"],
                        "min": spec.get("min"),
                        "max": spec.get("max"),
                        "step": spec.get("step"),
                        "count": spec.get("count"),
                        "help": spec["help"],
                        "default": default,
                        "value": value,
                        "text": text,
                        "present": present,
                        # Where the shown value comes from: this file, the
                        # base --config layers on, or the code default.
                        "source": source,
                    }
                )
            sections.append({"name": section, "fields": fields})
        files.append(
            {
                "id": file_id,
                "label": meta["label"],
                # repo-relative only: an absolute path would publish the operator's
                # home directory to every off-box viewer of the dashboard.
                "path": _config_display_path(file_id),
                "restart": meta["restart"],
                "error": error,
                "base_error": base_error,
                "sections": sections,
            }
        )
    return {
        "editable": True,
        "files": files,
        "presets": [
            {"name": p["name"], "help": p["help"], "values": p["values"]}
            for p in config_schema.PRESETS
        ],
    }


def _config_default(file_id, key):
    """The code default a missing key falls back to, or None if unknowable.

    Read from CONFIG_DEFAULTS, not from the globals: _apply_config() overwrites
    those with the file's values, so globals() would report the file's own
    value back as the default for every overridden key.
    """
    if file_id == "server":
        return CONFIG_DEFAULTS.get(key)
    try:
        import config_schema
    except ImportError:
        return None
    return config_schema.ML_DEFAULTS.get(key)


def _config_apply(file_id, edits):
    """Validate a batch of {section: {key: raw-or-None}} and write it.

    Returns (status, body). Validation happens before the writer is called, so
    a bad batch never reaches the file.
    """
    try:
        import config_schema
        import config_write
    except ImportError as exc:
        return 503, {"ok": False, "error": f"config editor unavailable ({exc})"}
    if not isinstance(file_id, str) or file_id not in config_schema.FILES:
        return 400, {"ok": False, "error": f"unknown config file {file_id!r}"}
    if not isinstance(edits, dict) or not edits:
        return 400, {"ok": False, "error": "edits must be a non-empty object"}
    if len(edits) > _CONFIG_VALUES_MAX:
        return 400, {
            "ok": False,
            "error": f"at most {_CONFIG_VALUES_MAX} values per save",
        }

    resolved = {}
    errors = []
    for dotted, raw in edits.items():
        section, _, key = str(dotted).partition(".")
        if config_schema.field_spec(file_id, section, key) is None:
            errors.append(f"unknown key {dotted}")
            continue
        if raw is None:
            # Null means "drop the override", so the code default applies.
            resolved.setdefault(section, {})[key] = None
            continue
        if not isinstance(raw, (str, int, float)) or isinstance(raw, bool):
            errors.append(f"{key} must be a number")
            continue
        text = str(raw)
        if len(text) > _CONFIG_TEXT_MAX:
            errors.append(f"{key} value is too long")
            continue
        value, error = config_schema.validate(file_id, section, key, text)
        if error:
            errors.append(error)
            continue
        resolved.setdefault(section, {})[key] = value
    if errors:
        return 400, {"ok": False, "error": "; ".join(errors[:5])}

    path = _config_path(file_id)
    current, _error = _config_read(path)
    if isinstance(current, dict):
        try:
            config_schema.check_version(file_id, current)
        except config_schema.ConfigError as exc:
            # The writer refuses this too; answer the editor with a 4xx
            # instead of rewriting a file from a newer build (#2388).
            return 409, {"ok": False, "error": str(exc)}
    with _CONFIG_WRITE_LOCK:
        try:
            ok, message, changed = config_write.write_edits(path, file_id, resolved)
        except Exception as exc:  # noqa: BLE001 - answer the editor, never drop it
            # An unexpected writer bug used to close the connection with no
            # response; the editor gets a JSON 500 instead (#2211).
            return 500, {"ok": False, "error": f"config write failed ({exc})"}
    if not ok:
        return 500, {"ok": False, "error": message}
    # No live apply, deliberately: both files say "restart after changes",
    # ml_env reads ml_config.json at import only, and _sync_extra_spawns() is
    # documented startup-only (it drops live extra instances).
    return 200, {
        "ok": True,
        "message": message,
        "changed": changed,
        "restart": config_schema.FILES[file_id]["restart"],
    }


# ---------------------------------------------------------------------------
# One-click training launches (#64). Read routes describe what can be launched
# and what is running; the two POST routes start and stop a trainer process.
# The POST pair is gated exactly like the config write above (loopback peer,
# local Origin, application/json) because both start code on this box.
# ---------------------------------------------------------------------------
_TRAIN_BODY_MAX = 8 * 1024

# The child we spawned, if any. Process state is the only thing that has to
# survive between requests: the dashboard serves each request in its own
# thread, so this is a single lock-guarded slot rather than per-connection.
# Reentrant because the start/stop guards call _train_payload() while already
# holding the lock, and a plain Lock would deadlock on that second acquiry.
_train_lock = threading.RLock()
_train_proc = None
_train_meta = {}


def _ws_url(host, port):
    """A dialable websocket URL for a listener on this process's port.

    0.0.0.0 is a bind address, not a destination an agent can dial, so a
    wildcard bind becomes loopback.
    """
    host = host if host not in ("0.0.0.0", "") else "127.0.0.1"
    # An IPv6 literal is only a valid URL authority when bracketed.
    literal = f"[{host}]" if ":" in host else host
    return f"ws://{literal}:{port}"


def _train_ws_url():
    """The game server's own websocket URL, for agents to train against."""
    return _ws_url(HOST, PORT)


def _gm_ws_url():
    """The GM stream URL on this server's own port, for the soak tables gate.

    soak.py defaults --gm-url to 8767, so a server on any other GM port made
    every dashboard run fail its final tables snapshot (#2400).
    """
    return _ws_url(GM_HOST, GM_PORT)


def _train_alive(proc):
    return proc is not None and proc.poll() is None


def _train_payload():
    """Status of the launched trainer. Never carries an absolute path."""
    with _train_lock:
        proc, meta = _train_proc, dict(_train_meta)
    if meta.get("pid") and not _train_alive(proc):
        # poll() has reaped it; record the exit once so the panel can show a
        # finished run instead of spinning on a dead pid.
        meta["running"] = False
        meta["returncode"] = proc.returncode
        with _train_lock:
            if _train_proc is proc:
                _train_meta.update(meta)
    out = {
        "running": bool(meta.get("running")) and _train_alive(proc),
        "trainer": meta.get("trainer", ""),
        "label": meta.get("label", ""),
        "pid": meta.get("pid") if _train_alive(proc) else None,
        "started_at": meta.get("started_at"),
        "elapsed_s": (
            round(time.time() - meta["started_at"], 1)
            if meta.get("started_at") and _train_alive(proc)
            else 0
        ),
        "returncode": meta.get("returncode"),
    }
    return out


def _trainers_payload(peer):
    """Schema, presets and pickable checkpoints for the Start Training panel."""
    package_root = dirname(abspath(__file__))
    payload = {"editable": bool(_loopback_peer(peer)), "ws_url": _train_ws_url()}
    try:
        if join(package_root, "ml") not in sys.path:
            sys.path.insert(0, join(package_root, "ml"))
        import launcher

        payload.update(launcher.describe())
        payload["defaults"] = launcher.defaults()
        # Checkpoints are caller state, not package state: a wheel install
        # must not look for or write them inside site-packages (#1866).
        payload["checkpoints"] = launcher.checkpoints(DATA_DIR)
    except Exception:  # noqa: BLE001 - the panel degrades instead of 500ing
        payload["error"] = "launcher unavailable"
    return payload


def _train_start(body):
    """Spawn a trainer. (status, payload)."""
    global _train_proc, _train_meta
    if not isinstance(body, dict):
        return 400, {"ok": False, "error": "body must be a JSON object"}
    if _FROZEN:
        # A bundle ships neither torch nor the trainer script, so
        # sys.executable would start a second server with trainer arguments
        # (#2074).
        return 501, {
            "ok": False,
            "error": "the bundle cannot start a trainer (it ships no torch)",
        }
    package_root = dirname(abspath(__file__))
    try:
        if join(package_root, "ml") not in sys.path:
            sys.path.insert(0, join(package_root, "ml"))
        import launcher
    except ImportError:
        return 500, {"ok": False, "error": "launcher unavailable"}

    # Weights and cwd are caller state: a wheel install must not write into
    # site-packages, so only the trainer script resolves against the package.
    values, error = launcher.validate(body, DATA_DIR)
    if error:
        return 400, {"ok": False, "error": error}

    # The dashboard defaults live under DATA_DIR/torch_agents, and a fresh
    # data dir has no such folder: the trainer's first save would die with
    # "Parent directory ... does not exist" (#2406).
    for key in ("weights", "best_weights"):
        parent = os.path.dirname(values[key])
        if not parent:
            continue
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as exc:
            return 500, {
                "ok": False,
                "error": f"could not create checkpoint directory ({exc})",
            }

    argv = launcher.build_argv(values, package_root, _train_ws_url())
    script = argv[0]
    if not os.path.exists(script):
        return 500, {"ok": False, "error": "trainer script not found"}

    with _train_lock:
        if _train_alive(_train_proc):
            return 409, {
                "ok": False,
                "error": "a training run is already going",
                "status": _train_payload(),
            }
        popen_kwargs = {
            "cwd": DATA_DIR,
            # Detach the child's stdio from the server: a chatty trainer would
            # otherwise spam the server log, and under a piped stdout (CI,
            # systemd) a full pipe buffer would stall the trainer mid-run.
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            # Its own process group, so Stop never signals this server.
            popen_kwargs["creationflags"] = getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
        else:
            popen_kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen([sys.executable] + argv, **popen_kwargs)
        except ValueError:
            # A NUL or another invalid argv value is the caller's, not a 500.
            return 400, {
                "ok": False,
                "error": "the trainer launch arguments are not valid",
            }
        except OSError as exc:
            return 500, {"ok": False, "error": f"could not start trainer ({exc})"}
        _train_proc = proc
        _train_meta = {
            "pid": proc.pid,
            "trainer": launcher.TRAINER,
            "label": launcher.label(argv),
            "started_at": time.time(),
            "running": True,
            "returncode": None,
        }
    return 200, {"ok": True, "message": "training started", "status": _train_payload()}


def _train_stop():
    """Signal the trainer this server started. (status, payload)."""
    with _train_lock:
        proc = _train_proc
        if not _train_alive(proc):
            return 409, {
                "ok": False,
                "error": "no training run to stop",
                "status": _train_payload(),
            }
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.terminate()
        except OSError as exc:
            return 500, {"ok": False, "error": f"could not signal trainer ({exc})"}
    # The wait must happen OUTSIDE the lock: it can take up to 15s, and the
    # dashboard polls /api/train/status every 2s from other handler threads,
    # which would otherwise queue behind the lock.
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return 500, {"ok": False, "error": "trainer would not stop"}
    with _train_lock:
        if _train_proc is proc:
            _train_meta["running"] = False
            _train_meta["returncode"] = proc.returncode
    return 200, {"ok": True, "message": "training stopped", "status": _train_payload()}


# Dashboard plugin controls (#177). Same shape as the training launch above:
# the server describes and starts, and the work runs as a child process, so a
# drop-in that crashes on import or wedges its policy cannot take the
# dashboard down with it.
_AGENT_BODY_MAX = 8 * 1024
_AGENT_MAX_AGENTS = 200
_AGENT_MAX_DURATION = 86400.0
_agent_lock = threading.RLock()
_agent_proc = None
_agent_meta = {}


def _agent_alive(proc):
    return proc is not None and proc.poll() is None


def _agent_slot(name, config):
    """`name:key=value,...`, the form ml.plugins.parse_slot reads.

    Booleans go over as true/false because that is what parse_slot's coerce
    recognises. Strings go over as JSON literals so parse_slot does not
    re-infer them as numbers or booleans (#1983). Keys and values are
    escaped so a string config such as "hello, world" stays one parameter
    instead of becoming a second slot entry; parse_slot unescapes with the
    mirror of this function.
    """

    def escape(text):
        return str(text).replace("\\", "\\\\").replace(",", "\\,").replace("=", "\\=")

    parts = []
    for key, value in config.items():
        if isinstance(value, bool):
            value = "true" if value else "false"
        elif isinstance(value, str):
            # parse_slot re-infers numbers and booleans from bare text; a
            # JSON literal keeps a dashboard string a string (#1983).
            value = json.dumps(value)
        parts.append(f"{escape(key)}={escape(value)}")
    return f"{name}:{','.join(parts)}" if parts else name


_UNC_PATH = re.compile(r"(?<![:\\/])(?:\\\\|//)[^\\/\s\"',;]+[\\/][^\\/\s\"',;]+")
_ROOT_PATTERNS = {}


def _redaction_roots():
    """(root, label) for every install root a child's stderr may name."""
    package = dirname(abspath(__file__))
    repo = dirname(package)
    roots = [
        (package, "<server>"),
        (join(repo, "plugins"), "<plugins>"),
        (DATA_DIR, "<data>"),
        (repo, "<repo>"),
        (sys.prefix, "<python>"),
        (sys.base_prefix, "<python>"),
        (tempfile.gettempdir(), "<tmp>"),
        (os.path.expanduser("~"), "<home>"),
    ]
    override = os.environ.get("TEXTMMO_PLUGIN_DIR")
    if override:
        roots.append((abspath(override), "<plugins>"))
    # plugin_dir() falls back to a writable folder under the data dir.
    roots.append((join(DATA_DIR, "plugins"), "<plugins>"))
    return roots


def _root_pattern(root):
    """Regex for one root: any separator run, any case, no index shifts.

    Matching the original line (instead of a lowercased copy) keeps positions
    valid even for characters whose lower() changes length, and [\\/]+ covers
    the doubled separators repr() and JSON escaping produce.
    """
    key = root.rstrip("\\/")
    if not key:
        return None
    pattern = _ROOT_PATTERNS.get(key)
    if pattern is None:
        parts = re.split(r"[\\/]+", key)
        body = r"[\\/]+".join(re.escape(part) for part in parts)
        pattern = re.compile(body, re.IGNORECASE)
        _ROOT_PATTERNS[key] = pattern
    return pattern


def _redact_unc(text):
    """Drop the host and share of a UNC path, but never a protocol URL."""

    def replace(match):
        found = match.group(0)
        if found.startswith("//"):
            host = found[2:].split("/", 1)[0]
            # //cdn.example.com/lib.js is a protocol-relative URL, not a share.
            if "." in host:
                return found
        return "<unc>"

    return _UNC_PATH.sub(replace, text)


def _redact_host_paths(line):
    """Strip this host's roots from a child line before the dashboard sees it.

    A traceback names the file it died in, and the status route is readable
    from the LAN, so raw stderr would leak the install layout the other
    payloads keep out (#2401 review). Each root matches any separator run and
    any case against the original line, so repr() and JSON-escaped spellings
    redact too, without shifting indices.

    Limit: an absolute path outside every root (D:\\models, /opt/models) is
    not recognised and passes through. Only this host's roots and UNC hosts
    are removed.
    """
    hits = []
    for order, (root, label) in enumerate(_redaction_roots()):
        pattern = _root_pattern(root) if root else None
        if pattern is None:
            continue
        for match in pattern.finditer(line):
            start, end = match.span()
            # A root is a whole path prefix, never a fragment of a longer
            # name (C:/Users/Jo must not match C:/Users/Joe).
            if (start == 0 or not line[start - 1].isalnum()) and (
                end == len(line) or not line[end].isalnum()
            ):
                hits.append((start, end, order, label))
    # Longest root wins where roots nest; the rest keep their order.
    kept = []
    for hit in sorted(hits, key=lambda h: (-(h[1] - h[0]), h[0], h[2])):
        if all(hit[1] <= other[0] or hit[0] >= other[1] for other in kept):
            kept.append(hit)
    kept.sort()
    parts, pos = [], 0
    for at, end, _order, label in kept:
        parts.append(line[pos:at])
        parts.append(label)
        pos = end
    parts.append(line[pos:])
    # Anything absolute no root covered is still a host path if it is UNC.
    return _redact_unc("".join(parts))


def _stderr_tail(path, limit=5):
    """The last non-empty stderr lines a child left behind, oldest first."""
    if not path:
        return []
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            start = max(0, fh.tell() - 4096)
            boundary = True
            if start:
                fh.seek(start - 1)
                boundary = fh.read(1) in (b"\n", b"\r")
            fh.seek(start)
            text = fh.read().decode("utf-8", "replace")
    except OSError:
        return []
    if not boundary:
        # The window opened mid-line, so that line is a path suffix the
        # redaction cannot recognise: drop it rather than serve it.
        text = text.split("\n", 1)[1] if "\n" in text else ""
    lines = [
        _redact_host_paths(line.strip()) for line in text.splitlines() if line.strip()
    ]
    return lines[-limit:]


def _agent_payload():
    """What the dashboard polls: the child this server started, and its state."""
    with _agent_lock:
        proc = _agent_proc
        if proc is not None and not _agent_alive(proc):
            if _agent_meta.get("returncode") is None:
                _agent_meta["returncode"] = proc.returncode
                if proc.returncode:
                    # The child's own words, or the panel shows a bare code
                    # with no reason (#2401).
                    tail = _stderr_tail(_agent_meta.get("_stderr_path"))
                    if tail:
                        _agent_meta["error"] = tail[-1]
                        _agent_meta["log_tail"] = tail
        meta = {k: v for k, v in _agent_meta.items() if not k.startswith("_")}
    started = meta.get("started_at")
    meta["elapsed_s"] = round(time.time() - started, 1) if started else 0.0
    meta["running"] = _agent_alive(_agent_proc)
    return meta


def _inventory(root):
    """Admitted plugins, refused ones with reasons, and the folder scanned.

    Both the read and the launch route come through here, so a drop-in added
    after the first request is visible to both.
    """
    ml_root = os.path.join(root, "ml")
    if ml_root not in sys.path:
        sys.path.insert(0, ml_root)
    import plugin_inventory

    return plugin_inventory.inventory(refresh=True)


def _plugins_payload(peer):
    """Reply to /api/plugins. Read-only, so it stays LAN-visible."""
    payload = {"editable": bool(_loopback_peer(peer))}
    try:
        payload.update(_inventory(dirname(abspath(__file__))))
    except Exception:  # noqa: BLE001 - a broken drop-in must not blank the page
        payload["error"] = "plugin inventory unavailable"
    return payload


def _agents_start(body):
    """Launch a conductor child for one plugin slot. (status, payload)."""
    name = body.get("plugin")
    if not isinstance(name, str) or not name.strip():
        return 400, {"ok": False, "error": "plugin is required"}
    if _FROZEN:
        # A bundle ships neither soak.py nor torch, so sys.executable would
        # start a second server with conductor arguments (#2074).
        return 501, {
            "ok": False,
            "error": "the bundle cannot start a conductor (it ships no soak.py)",
        }
    try:
        agents = int(body.get("agents", 5))
        duration = float(body.get("duration", 300))
    except (TypeError, ValueError, OverflowError):
        # 1e400 parses to inf and a 400-digit int is too big for float; both
        # are valid JSON numbers and must answer 400, not a traceback (#1803).
        return 400, {"ok": False, "error": "agents and duration must be numbers"}
    if not 1 <= agents <= _AGENT_MAX_AGENTS:
        return 400, {
            "ok": False,
            "error": f"agents must be between 1 and {_AGENT_MAX_AGENTS}",
        }
    if not 0 <= duration <= _AGENT_MAX_DURATION:
        return 400, {
            "ok": False,
            "error": f"duration must be between 0 and {_AGENT_MAX_DURATION:g} seconds",
        }
    config = body.get("config") or {}
    if not isinstance(config, dict):
        return 400, {"ok": False, "error": "config must be a JSON object"}
    for key, value in config.items():
        if "\x00" in str(key) or "\x00" in str(value):
            # The slot string goes into argv, and Popen raises ValueError on
            # an embedded NUL (#2329).
            return 400, {
                "ok": False,
                "error": "config keys and values must not contain NUL bytes",
            }
    root = dirname(abspath(__file__))
    try:
        rows = _inventory(root)["plugins"]
    except Exception:  # noqa: BLE001 - same reason as the read route
        return 500, {"ok": False, "error": "plugin inventory unavailable"}
    if name not in {row["name"] for row in rows}:
        return 400, {"ok": False, "error": f"plugin {name!r} is not admitted"}
    schema = next(
        (row.get("config_schema") or {} for row in rows if row["name"] == name), {}
    )
    unknown = sorted(set(config) - set(schema))
    if unknown:
        # The child would raise this exact ValueError after we answered 200
        # (#2401); refuse it here while the operator can still fix the form.
        return 400, {
            "ok": False,
            "error": (
                f"unknown config for plugin {name!r}: {unknown} "
                f"(schema: {sorted(schema)})"
            ),
        }
    script = os.path.join(root, "ml", "conductor", "soak.py")
    if not os.path.exists(script):
        return 500, {"ok": False, "error": "conductor script not found"}
    # Like the trainer above: caller state lives under DATA_DIR, never in the
    # package tree a wheel install may not be able to write.
    base_dir = os.path.join(DATA_DIR, "soak_run", "dashboard")
    argv = [
        sys.executable,
        script,
        "--url",
        _train_ws_url(),
        # The tables gate dials the GM stream; soak.py's 8767 default only
        # matches a server on the default port (#2400).
        "--gm-url",
        _gm_ws_url(),
        "--agents",
        str(agents),
        # soak.py defaults this to 40 and refuses min > agents, so every
        # dashboard run below 41 used to exit 2 before starting (#2314).
        # Zero would disable the alive-count gate entirely (#2357).
        "--min-agents",
        str(min(40, agents)),
        "--duration",
        str(duration),
        "--base-dir",
        base_dir,
        "--slot",
        _agent_slot(name, config),
    ]
    global _agent_proc, _agent_meta
    with _agent_lock:
        if _agent_alive(_agent_proc):
            return 409, {
                "ok": False,
                "error": "an agent run is already going",
                "status": _agent_payload(),
            }
        stderr_path = os.path.join(base_dir, "dashboard_agents_stderr.log")
        try:
            os.makedirs(base_dir, exist_ok=True)
            stderr_file = open(stderr_path, "wb")
        except OSError as exc:
            return 500, {
                "ok": False,
                "error": f"could not open conductor log ({exc})",
            }
        kwargs = {
            "cwd": DATA_DIR,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            # Kept, not discarded: the status payload reports why a run died
            # (#2401).
            "stderr": stderr_file,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(argv, **kwargs)
        except ValueError:
            return 400, {
                "ok": False,
                "error": "the conductor launch arguments are not valid",
            }
        except OSError as exc:
            return 500, {"ok": False, "error": f"could not start conductor ({exc})"}
        finally:
            stderr_file.close()
        _agent_proc = proc
        _agent_meta = {
            "plugin": name,
            "agents": agents,
            "duration_s": duration,
            "pid": proc.pid,
            "label": f"{name} x{agents} for {duration:g}s",
            "started_at": time.time(),
            "returncode": None,
            "_stderr_path": stderr_path,
        }
    return 200, {
        "ok": True,
        "message": "agents started",
        "status": _agent_payload(),
    }


def _agents_stop():
    """Signal the conductor this server started. (status, payload)."""
    with _agent_lock:
        proc = _agent_proc
        if not _agent_alive(proc):
            return 409, {
                "ok": False,
                "error": "no agent run to stop",
                "status": _agent_payload(),
            }
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.terminate()
        except OSError as exc:
            return 500, {"ok": False, "error": f"could not signal conductor ({exc})"}
    # Outside the lock for the same reason as the trainer: the dashboard polls
    # /api/agents/status from other handler threads while this waits.
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return 500, {"ok": False, "error": "conductor would not stop"}
    with _agent_lock:
        if _agent_proc is proc:
            _agent_meta["returncode"] = proc.returncode
    return 200, {"ok": True, "message": "agents stopped", "status": _agent_payload()}


def _content_lengths(headers):
    return [
        value for name, value in headers.items() if name.lower() == "content-length"
    ]


def _has_transfer_encoding(headers):
    """True when any Transfer-Encoding header is present.

    Message.get returns only the first value, so an empty header would hide a
    later chunked one (#1958). Every value counts, like _content_lengths.
    """
    return any(name.lower() == "transfer-encoding" for name, _ in headers.items())


def _bad_header_spacing(raw_headers):
    """True when a header line has whitespace before its colon.

    http.client.parse_headers silently drops such a line and every line after
    it, so the handler never sees a Transfer-Encoding a front end would honour
    (#2063).
    """
    for line in bytes(raw_headers).splitlines()[1:]:
        name, colon, _ = line.partition(b":")
        if colon and name != name.rstrip(b" \t"):
            return True
    return False


def start_dashboard():
    import socket
    import threading

    here = dirname(abspath(__file__))
    # Canonical dashboard (revamp promoted in #207; old file deleted with
    # the swap, /v2 kept as an alias). Chart lib vendored alongside.
    html_path = join(here, "dashboard.html")
    uplot_path = join(here, "uplot.min.js")

    class Handler(
        __import__(
            "http.server", fromlist=["BaseHTTPRequestHandler"]
        ).BaseHTTPRequestHandler
    ):
        # HTTP/1.1 keep-alive for everything (Content-Length is already
        # sent on all routes) + required framing for the SSE stream below.
        protocol_version = "HTTP/1.1"
        # A peer that sends half a request line and stops must not pin its
        # thread forever (#1582). StreamRequestHandler applies this to the
        # socket, and handle_one_request drops the connection on timeout.
        timeout = DASHBOARD_REQUEST_TIMEOUT

        def setup(self):
            import io

            super().setup()
            self._request_started = time.monotonic()
            sock = self.connection
            handler = self

            class DeadlineRaw(io.RawIOBase):
                """Arms the request deadline before every socket read (#1801).

                The handler timeout is per recv, so a peer that trickles one
                byte at a time never trips it and keeps its thread and
                semaphore slot forever. The buffered reader keeps partial
                lines, and an expired deadline raises TimeoutError, which
                handle_one_request treats as a dropped connection.
                """

                def readable(self):
                    return True

                def readinto(self, buffer):
                    left = DASHBOARD_REQUEST_TIMEOUT - (
                        time.monotonic() - handler._request_started
                    )
                    if left <= 0:
                        raise TimeoutError("dashboard request timed out")
                    sock.settimeout(left)
                    return sock.recv_into(buffer)

            # Detach the plain socket reader so only the deadline-aware one
            # is left on this socket.
            self.rfile.detach()
            self.rfile = io.BufferedReader(
                DeadlineRaw(),
                io.DEFAULT_BUFFER_SIZE if self.rbufsize < 0 else self.rbufsize,
            )

            class HeaderRecorder:
                """Keeps the request line and header lines the parser reads.

                Recording at the socket would miss a pipelined request already
                sitting in the buffered reader, and could scan body bytes as
                headers (#2063).
                """

                def __init__(self, inner):
                    self._inner = inner

                def readline(self, *args):
                    line = self._inner.readline(*args)
                    if not handler._raw_done:
                        handler._raw_headers += line
                        if line in (b"\r\n", b"\n"):
                            handler._raw_done = True
                    return line

                def read(self, *args):
                    return self._inner.read(*args)

                def __getattr__(self, name):
                    return getattr(self._inner, name)

            self.rfile = HeaderRecorder(self.rfile)

        def handle_one_request(self):
            # A keep-alive connection starts a fresh request here, so the
            # deadline resets per request rather than per connection.
            self._request_started = time.monotonic()
            self._raw_headers = bytearray()
            self._raw_done = False
            super().handle_one_request()

        def log_message(self, fmt, *args):
            if VERBOSE:
                print(f"[http] {self.address_string()}: {fmt % args}")

        def _send(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            # The dashboard is a control surface, not embeddable content
            # (#1579): a framed copy lets a hostile page overlay its own
            # controls on the Train and Save buttons.
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj, status=200):
            self._send(json.dumps(obj).encode(), "application/json", status)

        def _read_body(self, cap):
            """(raw, error) for a POST body, read under a hard cap.

            Content-Length decides before a byte is read, so an enormous
            declared length costs nothing; refusing an oversized body closes
            the connection because the unread bytes would otherwise be parsed
            as the next keep-alive request (#1580).
            """
            if _has_transfer_encoding(self.headers):
                # Chunked framing is never read here, so the chunks would be
                # parsed as the next request.
                self.close_connection = True
                return None, "chunked bodies are not supported"
            lengths = _content_lengths(self.headers)
            if len(set(lengths)) > 1:
                # Two different lengths make the message boundary ambiguous
                # (RFC 9112 6.3); a proxy may honour the other one (#1871).
                self.close_connection = True
                return None, "conflicting Content-Length"
            # RFC 9112 6.3 allows only 1*DIGIT. int() also takes 1_0, +5,
            # surrounding space and non-ASCII digits, which an intermediary
            # framing strictly would read differently (#1966).
            text = lengths[0].strip(" \t") if lengths else "0"
            if not text.isascii() or not text.isdigit():
                self.close_connection = True
                return None, "bad Content-Length"
            try:
                length = int(text)
            except ValueError:
                # A digit string past the interpreter's int conversion limit
                # is not a length any body could have (#2011).
                self.close_connection = True
                return None, "bad Content-Length"
            if length <= 0:
                # The request is refused, and a zero or negative length is
                # exactly how a disagreeing intermediary hides a body (#1802).
                self.close_connection = True
                return None, "empty body"
            if length > cap:
                self.close_connection = True
                return None, "body too large"
            return self.rfile.read(length), ""

        def do_GET(self):
            if _bad_header_spacing(self._raw_headers):
                self.close_connection = True
                self.send_error(400, "whitespace before a header colon")
                return
            if not _loopback_host(self.headers.get("Host"), HTTP_HOST):
                self.close_connection = True
                self.send_error(403)
                return
            if any(
                value != "0" for value in _content_lengths(self.headers)
            ) or _has_transfer_encoding(self.headers):
                # No GET route reads a body; leaving one in rfile would let it
                # be parsed as the next request (#1580). Every declared length
                # counts, not just the first (#1871).
                self.close_connection = True
            path = self.path.split("?")[0]
            if path == "/api/state":
                peer = self.client_address[0] if self.client_address else ""
                self._send(state_payload(peer).encode(), "application/json")
            elif path.startswith("/api/arena/"):
                # Following one match reads the live match, not the cached
                # snapshot: a fight mutates every second. Built by the same
                # function the socket path uses, so the two cannot drift.
                body = {"error": "no such live match"}
                status = 404
                try:
                    match_id = int(path.rsplit("/", 1)[-1].lstrip("a_"))
                    match = ARENA_MATCHES.get(match_id)
                    if match is not None:
                        body = arena_spectator_view(match)
                        status = 200
                except (TypeError, ValueError):
                    body = {"error": "match id must be a number"}
                    status = 400
                except (RuntimeError, KeyError):
                    # The game thread may seat or drop a fighter mid-read; a
                    # retry is cheaper than a traceback in the HTTP thread.
                    body = {"error": "match changed while reading"}
                    status = 503
                self._send_json(body, status)
            elif path == "/health":
                # Liveness probe for CI/Docker/monitoring (#56). Scalars come
                # from the refresh loop's cached view, not a fresh parse of
                # the whole snapshot; reading live `players` here also raced
                # logins and failed probes under load (#224).
                note_snapshot_poll()
                body = json.dumps(
                    {
                        "status": "ok",
                        "uptime": round(time.time() - START_TIME, 1),
                        "players_online": _health_scalars().get("players_online", 0),
                        "memory_mb": _memory_mb(),
                    }
                )
                self._send(body.encode(), "application/json")
            elif path in ("/", "/dashboard.html") and os.path.exists(html_path):
                with open(html_path, "rb") as f:
                    self._send(f.read(), "text/html; charset=utf-8")
            elif path == "/v2" and os.path.exists(html_path):
                # Swap alias (#207): /v2 keeps serving the canonical
                # dashboard so existing bookmarks/soak scripts keep working.
                with open(html_path, "rb") as f:
                    self._send(f.read(), "text/html; charset=utf-8")
            elif path == "/uplot.min.js" and os.path.exists(uplot_path):
                with open(uplot_path, "rb") as f:
                    self._send(f.read(), "application/javascript")
            elif path == "/api/config":
                # Editor schema + current values (#63). `editable` is decided
                # per request, not here: the dashboard binds loopback by
                # default, and TEXTMMO_HTTP_HOST or --http-host opts into LAN
                # exposure, where an off-box viewer gets the same fields with
                # writes disabled.
                payload = _config_payload()
                peer = self.client_address[0] if self.client_address else ""
                payload["editable"] = bool(payload.get("editable")) and _loopback_peer(
                    peer
                )
                self._send_json(payload)
            elif path == "/api/runs":
                # Run index + per-run sample history for the Runs tab (#65).
                # No path parameter: the reader scans a fixed directory and
                # runlog.valid_run_id() rejects anything that is not an id it
                # minted, so a query string can never escape the index.
                self._send(
                    json.dumps(_runs_payload(self.path.partition("?")[2])).encode(),
                    "application/json",
                )
            elif path == "/api/trainers":
                # Start Training panel schema (#64). Read-only, so it stays
                # LAN-visible like every other GET; `editable` is what tells an
                # off-box viewer that the buttons will be refused.
                self._send_json(_trainers_payload(self.client_address[0]))
            elif path == "/api/train/status":
                self._send_json(_train_payload())
            elif path == "/api/agents/status":
                self._send_json(_agent_payload())
            elif path == "/api/plugins":
                # Plugins tab (#177): what admission admitted, what it refused
                # and why, plus each plugin's config schema.
                self._send_json(_plugins_payload(self.client_address[0]))
            elif path == "/api/catalog":
                # Read-only agent export of the static catalog (#2292).
                self._send_json(_catalog_payload())
            elif path == "/api/openapi.json":
                # Machine-readable shape of this HTTP surface (#2297).
                self._send_json(_openapi_payload())
            elif path == "/api/whoami":
                # Read-only: what the server sees this client as (#2295).
                self._send_json(
                    _whoami_payload(
                        self.client_address[0] if self.client_address else "",
                        self.headers.get("Host"),
                        self.headers.get("User-Agent"),
                    )
                )
            elif path == "/api/limits":
                # Read-only settings and usage, counts only (#2296).
                self._send_json(_limits_payload())
            elif path == "/api/activity/stream":
                peer = self.client_address[0] if self.client_address else ""
                origin = self.headers.get("Origin")
                allowed = _loopback_peer(peer) and not (
                    origin
                    and not _loopback_origin(
                        origin, _host_port(self.headers.get("Host"), HTTP_PORT)
                    )
                )
                if not allowed:
                    self.send_error(403)
                elif "probe=1" in self.path.partition("?")[2].split("&"):
                    # EventSource hides the stream's HTTP status, so the
                    # page asks here whether a failure was a permanent
                    # refusal or a retryable one (#1898).
                    self._send_json({"allowed": True})
                else:
                    self._serve_activity_stream()
            elif path == "/metrics" and METRICS_ENABLED:
                note_snapshot_poll()
                self._send(
                    _metrics_text().encode(),
                    "text/plain; version=0.0.4; charset=utf-8",
                )
            else:
                self.send_error(404)

        def do_POST(self):
            # Config writes (#63) and training launches (#64). The first POST
            # routes in the repo: every other mutating path goes over the GM
            # WebSocket.
            if _bad_header_spacing(self._raw_headers):
                self.close_connection = True
                self.send_error(400, "whitespace before a header colon")
                return
            if not _loopback_host(self.headers.get("Host"), HTTP_HOST):
                self.close_connection = True
                self.send_error(403)
                return
            path = self.path.split("?")[0]
            if path not in (
                "/api/config",
                "/api/train/start",
                "/api/train/stop",
                "/api/agents/start",
                "/api/agents/stop",
            ):
                # The body is unread, so the connection cannot be reused.
                self.close_connection = True
                self.send_error(404)
                return
            launching = path in ("/api/train/start", "/api/train/stop")
            agents = path in ("/api/agents/start", "/api/agents/stop")
            # Keep the #63 /api/config error strings byte-for-byte: external
            # clients match on them. Each launcher gets its own wording.
            # Every refusal before _read_body closes the connection, or the
            # unread body becomes the next request (#1580).
            peer = self.client_address[0] if self.client_address else ""
            if not _loopback_peer(peer):
                self.close_connection = True
                self._send_json(
                    {
                        "ok": False,
                        "error": (
                            "agent launches are loopback-only"
                            if agents
                            else (
                                "training launches are loopback-only"
                                if launching
                                else "config writes are loopback-only"
                            )
                        ),
                    },
                    403,
                )
                return
            origin = self.headers.get("Origin")
            if origin and not _loopback_origin(
                origin, _host_port(self.headers.get("Host"), HTTP_PORT)
            ):
                self.close_connection = True
                self._send_json(
                    {
                        "ok": False,
                        "error": (
                            "cross-origin agent launch refused"
                            if agents
                            else (
                                "cross-origin write refused"
                                if launching
                                else "cross-origin config write refused"
                            )
                        ),
                    },
                    403,
                )
                return
            # application/json is not CORS-safelisted, so a cross-origin page
            # cannot send it without a preflight this server never answers.
            # That is what closes the no-cors text/plain POST, which Origin
            # alone does not stop.
            ctype = (
                (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            )
            if ctype != "application/json":
                self.close_connection = True
                self._send_json(
                    {"ok": False, "error": "Content-Type must be application/json"}, 415
                )
                return
            raw, error = self._read_body(
                _AGENT_BODY_MAX
                if agents
                else _TRAIN_BODY_MAX if launching else _CONFIG_BODY_MAX
            )
            if raw is None:
                self._send_json({"ok": False, "error": error}, 400)
                return
            try:
                body = json.loads(raw.decode("utf-8", "replace"))
            except (ValueError, RecursionError) as exc:
                self._send_json({"ok": False, "error": f"invalid JSON ({exc})"}, 400)
                return
            if path == "/api/train/stop":
                status, result = _train_stop()
                self._send_json(result, status)
                return
            if path == "/api/agents/stop":
                status, result = _agents_stop()
                self._send_json(result, status)
                return
            if agents:
                if not isinstance(body, dict):
                    self._send_json(
                        {"ok": False, "error": "body must be a JSON object"}, 400
                    )
                    return
                status, result = _agents_start(body)
                self._send_json(result, status)
                return
            if launching:
                if not isinstance(body, dict):
                    self._send_json(
                        {"ok": False, "error": "body must be a JSON object"}, 400
                    )
                    return
                status, result = _train_start(body)
                self._send_json(result, status)
                return
            if not isinstance(body, dict):
                self._send_json(
                    {"ok": False, "error": "body must be a JSON object"}, 400
                )
                return
            status, result = _config_apply(body.get("file"), body.get("edits"))
            self._send_json(result, status)

        def _serve_activity_stream(self):
            """Server-sent activity events (split-lane dashboard live feel).

            Query ?since=SEQ and/or Last-Event-ID resume from a sequence;
            replays missed entries (cap 100), then streams new ones as
            `id:` + `data:` frames with :ping heartbeats. Ends when the
            viewer disconnects or the lifetime cap passes, then unsubscribes.
            Runs in this request's HTTP thread; never touches game state.
            """
            import urllib.parse as _up

            since = 0
            try:
                qs = _up.parse_qs(_up.urlsplit(self.path).query)
                if "since" in qs:
                    since = int(qs["since"][0])
            except (ValueError, IndexError):
                pass
            try:
                leid = self.headers.get("Last-Event-ID")
                if leid is not None:
                    since = int(leid)
            except (ValueError, TypeError):
                pass
            sub = queue.Queue(ACTIVITY_STREAM_SIZE)
            address = getattr(self, "client_address", None)
            peer = address[0] if address else ""
            with _activity_subscribers_lock:
                used = _activity_peer_counts.get(peer, 0)
                full = (
                    len(activity_subscribers) >= ACTIVITY_STREAM_MAX_SUBSCRIBERS
                    or used >= ACTIVITY_STREAM_MAX_PER_CLIENT
                )
                if not full:
                    activity_subscribers.append(sub)
                    _activity_peer_counts[peer] = used + 1
            if full:
                self.send_error(503)
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                def _frame(entry):
                    return (
                        f"id: {entry['seq']}\n" f"data: {json.dumps(entry)}\n\n"
                    ).encode()

                with _command_log_lock:
                    missed = [e for e in command_log if e.get("seq", 0) > since][-100:]
                    if not missed and since > activity_seq:
                        # Stale cursor (e.g. server restarted, seq reset): send
                        # a fresh tail so the viewer never waits on a dead
                        # offset.
                        missed = list(command_log[-30:])
                for e in missed:
                    self.wfile.write(_frame(e))
                self.wfile.flush()
                deadline = time.monotonic() + ACTIVITY_STREAM_MAX_SECONDS
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        entry = sub.get(timeout=min(20, remaining))
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    self.wfile.write(_frame(entry))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                # The bounded response has no Content-Length or chunked
                # framing, so EventSource needs a closed socket to reconnect.
                self.close_connection = True
                with _activity_subscribers_lock:
                    try:
                        activity_subscribers.remove(sub)
                    except ValueError:
                        pass
                    left = _activity_peer_counts.get(peer, 1) - 1
                    if left > 0:
                        _activity_peer_counts[peer] = left
                    else:
                        _activity_peer_counts.pop(peer, None)

    try:
        refresh_snapshot_json()
        from http.server import ThreadingHTTPServer

        class BoundedThreadingHTTPServer(ThreadingHTTPServer):
            """ThreadingHTTPServer with a hard cap on concurrent request threads.

            ThreadingHTTPServer starts one thread per connection with no limit,
            so slow or idle peers could hold threads and memory without bound
            (#1582). A connection over the cap is answered 503 and closed
            instead of being queued forever.
            """

            max_workers = 32

            def __init__(self, *args, **kwargs):
                self._slots = threading.BoundedSemaphore(self.max_workers)
                super().__init__(*args, **kwargs)

            def process_request(self, request, client_address):
                if not self._slots.acquire(blocking=False):
                    try:
                        request.sendall(
                            b"HTTP/1.1 503 Service Unavailable\r\n"
                            b"Connection: close\r\nContent-Length: 0\r\n\r\n"
                        )
                    except OSError:
                        pass
                    self.shutdown_request(request)
                    return
                try:
                    super().process_request(request, client_address)
                except Exception:
                    self._slots.release()
                    raise

            def process_request_thread(self, request, client_address):
                try:
                    super().process_request_thread(request, client_address)
                finally:
                    self._slots.release()

            def handle_error(self, request, client_address):
                error = sys.exc_info()[1]
                if isinstance(
                    error,
                    (ConnectionResetError, ConnectionAbortedError, BrokenPipeError),
                ):
                    # A client that hangs up mid-response is routine; the
                    # socketserver traceback per request is not (#2065).
                    return
                super().handle_error(request, client_address)

        host = str(HTTP_HOST).strip("[]")
        try:
            infos = socket.getaddrinfo(
                host, HTTP_PORT, socket.AF_UNSPEC, socket.SOCK_STREAM
            )
        except OSError:
            infos = []
        # Prefer IPv4 when the host resolves to both, so "localhost" keeps its
        # old bind; an IPv6-only host gets AF_INET6 (#2066).
        family = next(
            (info[0] for info in infos if info[0] == socket.AF_INET),
            infos[0][0] if infos else socket.AF_INET,
        )

        class DashboardServer(BoundedThreadingHTTPServer):
            # --http-host is a plain bind address, so the family follows what
            # it resolves to instead of always being AF_INET (#2066).
            address_family = family

        httpd = DashboardServer((host, HTTP_PORT), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        shown = _shown_host(host)
        print(f"Live dashboard: http://{shown}:{HTTP_PORT}/")
        return httpd
    except OSError as e:
        # Same contract as the game and GM binds: no listener means startup
        # failed, never a healthy-looking server without /health (#2384).
        print(f"Dashboard could not start on port {HTTP_PORT}: {e}")
        raise


# ---------------------------------------------------------------------------
# Standing guild bounties (#337) - world-state-posted commissions from the
# Adventurers Guild, funded by earmarked treasury gold. One open bounty per
# family; expiry refunds the escrow to the treasury. Runs on the npc_ai_loop
# tick with its own 60s throttle. Payouts are priced NET of death drain:
# expected drain ~= deaths/kill x avg penalty (~0.29 x ~6g ~= ~1.8g/kill
# overnight), so per-kill payouts sit above it by family risk.
# ---------------------------------------------------------------------------


def _standing_post(family_key, target, kills, reward_gold, reward_xp, now):
    """Post one treasury-funded standing bounty. Returns True when posted."""
    global tax_treasury
    target_frag = str(target or "").lower()
    if not any(target_frag in n.get("name", "").lower() for n in all_npcs()):
        return False  # post-time name validation (regular-post parity):
        # never board an unfillable bounty; the family re-tries next tick.
    if tax_treasury < reward_gold:
        return False  # coverage check: never overdraw the treasury
    tax_treasury -= reward_gold
    cid = next(_commission_counter)
    _commissions[cid] = {
        "id": cid,
        "poster": GUILD_POSTER,
        "target": target,
        "required_kills": kills,
        "reward_gold": reward_gold,
        "reward_xp": reward_xp,
        "escrow": reward_gold,
        "status": "open",
        "created_ts": now,
        "standing": family_key,
    }
    mark_scores_dirty()
    mark_commissions_dirty()
    return True


def _standing_expire(commission, now):
    """Expire one standing bounty, returning its escrow to the treasury."""
    _ = now
    commission["status"] = "expired"
    _treasury_refund(commission.get("escrow", 0))
    commission["escrow"] = 0
    _commissions_backup_stale()
    mark_scores_dirty()
    mark_commissions_dirty()


def _standing_has_progress(commission, now):
    """True while a hunter's logged kills can still fill this bounty.

    Turn-in verifies kills from the per-hunter kill log with a raw,
    case-sensitive key match, so an empty species must not expire a row that
    log can still satisfy, and a legacy key turn-in cannot match must not keep
    it alive. Kills older than the grace window are stale: the hunter may never
    return, and one open row blocks the whole family (#2465). The poster's own
    kills never count: self-fills are rejected.
    """
    target = str(commission.get("target") or "").lower()
    since = _finite_number(commission.get("created_ts"))
    if not target or since is None:
        return False
    cutoff = max(since, now - OVERPOP_PROGRESS_GRACE_S)
    poster = str(commission.get("poster") or "").lower()
    for hunter, entry in SCORES.items():
        if hunter == poster or not isinstance(entry, dict):
            continue
        log = entry.get("kills_by_npc")
        if not isinstance(log, dict):
            continue
        for npc_key, stamps in log.items():
            # verified_npc_kills compares the lowered target to the raw key.
            if target not in str(npc_key):
                continue
            if not isinstance(stamps, (list, tuple)):
                continue
            for ts in stamps:
                if isinstance(ts, bool):
                    continue
                stamp = _finite_number(ts)
                if stamp is not None and stamp >= cutoff:
                    return True
    return False


def tick_standing_bounties(now):
    global _last_standing_tick
    if _throttle_waiting(now, _last_standing_tick, STANDING_TICK_SECONDS):
        return
    _last_standing_tick = now
    live = [
        c
        for c in _commissions.values()
        if c.get("status") == "open" and c.get("standing")
    ]
    have = {c.get("standing") for c in live}
    # FAMILY 1: overpopulation - a hostile template with >= threshold alive.
    if BOUNTY_OVERPOP_ENABLED:
        overpop_threshold = (
            BOUNTY_OVERPOP_THRESHOLD
            if BOUNTY_OVERPOP_THRESHOLD is not None
            else 1 + max(0, int(MOB_EXTRA_SPAWNS))
        )
        # One open overpop bounty at a time. A reachable threshold matches
        # every wild species at once, and a key per species would lock 15 x 24g
        # of the shared treasury on the first tick, starving GM spending and
        # every other treasury consumer.
        overpop_rows = sorted(
            (c for c in live if str(c.get("standing") or "").startswith("overpop:")),
            key=lambda c: (c.get("created_ts") or 0, c.get("id") or 0),
        )
        counts = {}
        names = {}
        for npc in npcs.values():
            if npc.get("hostile") and npc.get("alive"):
                tpl = str(npc.get("id", npc.get("name", "?"))).split("__x")[0]
                counts[tpl] = counts.get(tpl, 0) + 1
                names[tpl] = npc.get("name", tpl)
        # Reconcile every open row against the alive count before applying the
        # cap, including a template with no instances left at all (#2464).
        # Expiring a healthy row in favour of a dead older one reposts the
        # survivor and sinks a second escrow, so dead rows go first.
        survivors = []
        for c in overpop_rows:
            tpl = str(c.get("standing") or "")[len("overpop:") :]
            if counts.get(tpl, 0) <= 0 and not _standing_has_progress(c, now):
                _standing_expire(c, now)
            else:
                survivors.append(c)
        # A save written before the cap, or by an operator, can still hold
        # several open rows: keep the oldest survivor and expire the rest
        # (#2462).
        for extra in survivors[1:]:
            _standing_expire(extra, now)
        overpop_rows = survivors[:1]
        overpop_open = bool(overpop_rows)
        for tpl, count in counts.items():
            if count < overpop_threshold or overpop_open:
                continue
            key = f"overpop:{tpl}"
            if _standing_post(
                key,
                names[tpl],
                BOUNTY_OVERPOP_KILLS,
                BOUNTY_OVERPOP_KILLS * BOUNTY_OVERPOP_PAYOUT_GOLD,
                BOUNTY_OVERPOP_KILLS * BOUNTY_OVERPOP_PAYOUT_XP,
                now,
            ):
                overpop_open = True
    # FAMILY 2: price spikes - a resting ask >= MULT x merchant price points
    # at its loot-source mob.
    if BOUNTY_PRICESPIKE_ENABLED:
        merchant = {}
        for npc in WORLD.get("npcs", {}).values():
            for iid, price in (npc.get("shop") or {}).items():
                merchant.setdefault(iid, price)
        spiked = {}
        for ask in market_orders:
            mp = merchant.get(ask.get("item"))
            if mp and ask.get("price", 0) >= BOUNTY_PRICESPIKE_MULT * mp:
                spiked[ask["item"]] = ask["price"]

        def _spike_mob(iid):
            for npc in npcs.values():
                if (
                    npc.get("hostile")
                    and npc.get("alive")
                    and iid in (npc.get("loot") or [])
                ):
                    return npc.get("name")
            return None

        # The posting loop below never visits a key that has left the spiked
        # set, so reconcile every open spike bounty before posting new ones.
        for c in live:
            standing = str(c.get("standing") or "")
            if not standing.startswith("spike:"):
                continue
            iid = standing[len("spike:") :]
            if iid not in spiked or _spike_mob(iid) is None:
                _standing_expire(c, now)
        for iid in spiked:
            key = f"spike:{iid}"
            if key in have:
                continue
            mob = _spike_mob(iid)
            if mob is not None:
                _standing_post(
                    key,
                    mob,
                    BOUNTY_PRICESPIKE_KILLS,
                    BOUNTY_PRICESPIKE_KILLS * BOUNTY_PRICESPIKE_PAYOUT_GOLD,
                    BOUNTY_PRICESPIKE_KILLS * BOUNTY_PRICESPIKE_PAYOUT_XP,
                    now,
                )
    # FAMILY 3: undelved floors - a live dungeon with uncleared floors.
    if BOUNTY_UNDELVED_ENABLED:
        key = "undelved"
        undelved = any(
            not getattr(fl, "cleared", True)
            for d in dungeons.values()
            for fl in d.floors.values()
        )
        if key in have:
            if not undelved:
                for c in live:
                    if c.get("standing") == key:
                        _standing_expire(c, now)
        elif undelved:
            _standing_post(
                key,
                "Dungeon Guard",
                BOUNTY_UNDELVED_KILLS,
                BOUNTY_UNDELVED_KILLS * BOUNTY_UNDELVED_PAYOUT_GOLD,
                BOUNTY_UNDELVED_KILLS * BOUNTY_UNDELVED_PAYOUT_XP,
                now,
            )


# ---------------------------------------------------------------------------
LEASH_RANGE = 5
AGGRO_RANGE = 1

# NPC AI loop - runs independently of any player connection
# ---------------------------------------------------------------------------


def _npc_tick_context(npc):
    room_id = npc["room"]
    ctx = {
        "targets": players_in_room(room_id),
        "companions": (_summoned_companions_in_room(room_id) if npc["hostile"] else []),
    }
    radius = _npc_archetype(npc)["aggro_radius"]
    if radius > 0:
        vicinity = []
        for rid in _rooms_within_hops(room_id, radius):
            vicinity.extend(players_in_room(rid))
        ctx["vicinity"] = vicinity
    return ctx


def _room_path(start, goal, blocked=()):
    """Shortest exit path from start to goal, excluding blocked rooms.

    Returns the rooms to walk through (goal last) or None. Leash distance is
    hops over ROOMS[...]["exits"], never coordinates (design section 6).
    """
    if start == goal:
        return []
    if start not in ROOMS or goal not in ROOMS:
        return None
    blocked = set(blocked)
    parents = {start: None}
    queue = deque([start])
    while queue:
        rid = queue.popleft()
        for dest in ROOMS.get(rid, {}).get("exits", {}).values():
            if dest in parents or dest not in ROOMS or dest in blocked:
                continue
            parents[dest] = rid
            if dest == goal:
                path = [goal]
                while parents[path[-1]] is not None:
                    path.append(parents[path[-1]])
                path.reverse()
                return path[1:]
            queue.append(dest)
    return None


def _room_hops(start, goal, blocked=()):
    path = _room_path(start, goal, blocked)
    return None if path is None else len(path)


def _rooms_within_hops(room_id, radius):
    seen = {room_id}
    frontier = [room_id]
    for _step in range(max(0, int(radius))):
        nxt = []
        for rid in frontier:
            for dest in ROOMS.get(rid, {}).get("exits", {}).values():
                if dest in seen or dest not in ROOMS:
                    continue
                seen.add(dest)
                nxt.append(dest)
        frontier = nxt
    return seen


def _npc_home(npc):
    return npc.get("spawn_room") or npc["room"]


def _npc_blocked_rooms(npc):
    """Rooms this hostile may not walk into, minus its own spawn room."""
    return NPC_SHELTER_ROOMS - {_npc_home(npc)}


def _npc_can_enter(npc, room_id):
    if not npc.get("hostile"):
        return True
    return room_id == _npc_home(npc) or room_id not in NPC_SHELTER_ROOMS


def _npc_state_machine_active(cfg):
    """Every transition hangs off one non-zero field, so baseline stays a no-op."""
    return (
        cfg["aggro_radius"] > 0 or cfg["leash_radius"] > 0 or cfg["flee_below_pct"] > 0
    )


def _npc_candidates(ctx):
    """Live acquisition pool: the npc's room first, then the aggro vicinity."""
    pool = {}
    for source in ("targets", "vicinity"):
        for player in ctx.get(source) or ():
            if not player.logged_in or player.hp <= 0:
                continue
            pool.setdefault(player.id, player)
    return list(pool.values())


def _npc_pick_target(npc, candidates, cfg):
    if not candidates:
        return None
    prefer = cfg.get("prefer") or "random"
    if prefer == "weakest":
        return min(candidates, key=lambda p: (p.hp, p.id))
    if prefer == "nearest":
        here = npc["room"]

        def _key(player):
            hops = _room_hops(here, player.room)
            return (float("inf") if hops is None else hops, player.hp, player.id)

        return min(candidates, key=_key)
    return random.choice(candidates)


def _npc_attack(npc):
    """A positive attack stat, or 0 when the npc cannot swing (#1716)."""
    attack = npc.get("attack", 0)
    if isinstance(attack, bool) or not isinstance(attack, int) or attack <= 0:
        return 0
    return attack


def _npc_swing(npc, victim, state, event=None):
    attack = _npc_attack(npc)
    if attack <= 0:
        # A supported config value of 0 makes the hostile miss instead of
        # raising randint(1, 0) and killing the whole tick loop (#1716).
        return None
    dmg = random.randint(1, attack)
    # A landed hit is never free (#590); the floor lives in _incoming_damage.
    dmg = _incoming_damage(dmg, victim)
    dmg = _training_damage(dmg)
    intent = {
        "kind": "attack",
        "target": victim.id,
        "dmg": dmg,
        "companion": None,
        "state": state,
    }
    if event:
        intent["event"] = event
    return intent


def _npc_leash_intent():
    return {
        "kind": "state",
        "state": "LEASHING",
        "target": None,
        "event": "leash_broken",
    }


def _npc_lost_target(npc, ctx, cfg):
    """Replace a stale target when one is in reach, else drop it."""
    here = npc["room"]
    pool = [p for p in _npc_candidates(ctx) if p.room == here]
    replacement = _npc_pick_target(npc, pool, cfg)
    if replacement is not None:
        return _npc_swing(npc, replacement, "AGGRO", "target_switched")
    if cfg["leash_radius"] > 0:
        home_hops = _room_hops(_npc_home(npc), npc["room"])
        if home_hops:
            return _npc_leash_intent()
    return {
        "kind": "state",
        "state": "IDLE",
        "target": None,
        "event": "target_cleared",
    }


def _npc_target_state(npc, cfg):
    """Stale-target validation in the design section 5 order.

    (1) still in players and logged in, (2) hp > 0 (npc_apply re-checks it
    immediately before damage), (3) reachable within aggro_radius. A radius-0
    mob's target is valid only in the same room.
    """
    target_id = npc.get("target")
    if target_id is None:
        return None
    victim = players.get(target_id)
    if victim is None or not victim.logged_in:
        return None
    if victim.hp <= 0:
        return None
    hops = _room_hops(npc["room"], victim.room)
    if hops is None or hops > cfg["aggro_radius"]:
        return None
    return victim


def _npc_chase_intent(npc, victim, ctx, cfg, event=None):
    path = _room_path(npc["room"], victim.room, _npc_blocked_rooms(npc))
    next_room = path[0] if path else None
    if next_room is None:
        return _npc_lost_target(npc, ctx, cfg)
    if cfg["leash_radius"] > 0:
        next_home = _room_hops(_npc_home(npc), next_room)
        if next_home is None or next_home > cfg["leash_radius"]:
            return _npc_leash_intent()
    intent = {
        "kind": "move",
        "to": next_room,
        "state": "CHASING",
        "target": victim.id,
    }
    if event:
        intent["event"] = event
    return intent


def _npc_think_state(npc, ctx, now, cfg):
    """One transition of the archetype state machine; never mutates the npc."""
    state = npc.get("state") or "IDLE"
    here = npc["room"]

    if state in ("LEASHING", "FLEEING"):
        goal = _npc_home(npc)
        if state == "FLEEING" and cfg.get("flee_to"):
            goal = cfg["flee_to"]
        if here == goal:
            return {
                "kind": "state",
                "state": "IDLE",
                "target": None,
                "heal": bool(cfg["leash_heal"]),
                "event": "flee_succeeded" if state == "FLEEING" else "leash_returned",
            }
        path = (
            _room_path(here, goal, _npc_blocked_rooms(npc))
            if cfg["leash_radius"] > 0
            else None
        )
        if not path:
            if state == "FLEEING":
                # End the flee in place: staying FLEEING with no route home
                # would leave the npc inert forever (#1347).
                return {"kind": "state", "state": "IDLE", "target": None}
            return None
        return {"kind": "move", "to": path[0], "state": state, "target": None}

    # Flee fires before the swing (design section 7).
    if (
        cfg["flee_below_pct"] > 0
        and npc["hp"] <= npc["max_hp"] * cfg["flee_below_pct"] / 100
    ):
        return {
            "kind": "state",
            "state": "FLEEING",
            "target": None,
            "event": "flee_started",
        }

    if state == "IDLE":
        if cfg["retaliate_only"]:
            return None
        victim = _npc_pick_target(npc, _npc_candidates(ctx), cfg)
        if victim is None:
            return None
        if victim.room == here:
            return _npc_swing(npc, victim, "AGGRO", "aggro_acquired")
        return _npc_chase_intent(npc, victim, ctx, cfg, "aggro_acquired")

    if state not in ("AGGRO", "CHASING"):
        return None

    if cfg["leash_radius"] > 0:
        home_hops = _room_hops(_npc_home(npc), here)
        if home_hops is None or home_hops >= cfg["leash_radius"]:
            return _npc_leash_intent()

    victim = _npc_target_state(npc, cfg)
    if victim is None:
        return _npc_lost_target(npc, ctx, cfg)
    if victim.room == here:
        return _npc_swing(npc, victim, "AGGRO")
    return _npc_chase_intent(npc, victim, ctx, cfg)


def npc_think(npc, ctx, now):
    """Decide one tick's action without touching I/O or the clock."""
    if not npc.get("alive", False) or not npc.get("hostile"):
        return None
    cfg = _npc_archetype(npc)
    if _npc_state_machine_active(cfg):
        return _npc_think_state(npc, ctx, now, cfg)
    # Baseline: the pre-#536 tick, same RNG calls in the same order, and no
    # state transition at all while every archetype field is zero.
    targets = ctx.get("targets") or []
    companions = ctx.get("companions") or []
    if not targets and not companions:
        return None
    attack = _npc_attack(npc)
    if attack <= 0:
        return None
    if companions and random.random() < COMPANION_AGGRO_SHARE:
        owner, _rec = random.choice(companions)
        return {
            "kind": "attack",
            "target": owner.id,
            "dmg": random.randint(1, attack),
            "companion": True,
        }
    if not targets:
        return None
    victim = random.choice(targets)
    dmg = random.randint(1, attack)
    dmg = _incoming_damage(dmg, victim)
    dmg = _training_damage(dmg)
    return {"kind": "attack", "target": victim.id, "dmg": dmg, "companion": None}


def _npc_apply_state(npc, intent, now):
    """Write the state fields an intent carries. Baseline intents carry none."""
    state = intent.get("state")
    if state is None:
        return
    if intent.get("heal"):
        npc["hp"] = npc["max_hp"]
        npc["contributors"] = {}
    npc["state"] = state
    if "target" in intent:
        npc["target"] = intent["target"]
    if state == "AGGRO":
        if npc.get("engaged_since") is None:
            npc["engaged_since"] = now
    elif state == "IDLE":
        npc["engaged_since"] = None


async def npc_apply(npc, intent, ctx, now):
    """Execute one intent; all send/broadcast/mutation for it lives here."""
    if not intent:
        return
    # #589 counters record transitions when their intents are executed, so a
    # think that never reached apply (dead npc, dropped tick) does not count.
    _npc_ai_note(intent.get("event"))
    kind = intent.get("kind")
    if kind == "move":
        dest = intent.get("to")
        origin = npc["room"]
        if dest not in ROOMS or dest == origin or not _npc_can_enter(npc, dest):
            return
        _npc_index_move(npc, origin, dest)
        _npc_apply_state(npc, intent, now)
        await sync_room(origin)
        await sync_room(dest)
        return
    if kind == "state":
        _npc_apply_state(npc, intent, now)
        return
    if kind != "attack":
        return
    _npc_apply_state(npc, intent, now)
    target_id = intent["target"]
    dmg = intent["dmg"]
    if intent.get("companion"):
        for owner, rec in ctx.get("companions") or ():
            if owner.id == target_id:
                await _damage_companion(owner, rec, dmg, npc["name"], now, npc["id"])
                return
        return
    victim = next((p for p in (ctx.get("targets") or ()) if p.id == target_id), None)
    if victim is None:
        return
    # respawn_player awaits before it moves the victim out, so a later npc_apply
    # in the same tick can still see the corpse in the room. Damage must not
    # land twice.
    if victim.hp <= 0:
        return
    LAST_HIT[victim.id] = (npc["name"], npc["room"], dmg, victim.hp)
    victim.hp -= dmg
    # The same damage window a player's attack opens (#1831): without it the
    # victim regenerates between hits from a mob that is still attacking.
    victim.last_damage_ts = now
    # Retaliation (#544 owner call A): a hit on the owner is an
    # owner-initiated fight, so the pet may answer it.
    _companion_retaliate(victim, npc["id"], now)
    await send(
        victim,
        {
            "type": "combat",
            "text": f"{npc['name']} attacks you for {dmg}.",
        },
    )
    await broadcast_room(
        npc["room"],
        {
            "type": "combat",
            "text": f"{npc['name']} attacks {victim.name} for {dmg}.",
        },
        exclude=victim,
    )
    if victim.hp <= 0:
        await respawn_player(victim)


async def regen_players(now):
    """Restore HP for logged-in players outside the damage window."""
    for player in list(players.values()):
        # The round owns a fighter's HP (reset at round start and scored on
        # remaining HP), so world regen must not heal during a match (#1699).
        if player.arena_match:
            continue
        if player.logged_in and player.hp < player.max_hp:
            if now - player.last_regen_ts >= HP_REGEN_SECONDS:
                if now - player.last_damage_ts >= HP_REGEN_DAMAGE_WINDOW:
                    old_hp = player.hp
                    player.hp = min(player.max_hp, player.hp + HP_REGEN_AMOUNT)
                    if player.hp > old_hp:
                        player.last_regen_ts = now
                        await send(
                            player,
                            {
                                "type": "message",
                                "text": f"You feel revitalized and recover {player.hp - old_hp} HP.",
                            },
                        )


# --- deterministic replay (#1561) ----------------------------------------
# Record mode appends every dispatched game command with its world tick.
# Play mode replaces the wall-clock loop: a logical clock steps one tick at a
# time and each recorded command runs at its recorded tick, so two replays of
# one trace execute the identical command/tick sequence.


def _replay_note_command(player, cmd, msg):
    """Record one dispatched command; a no-op outside record mode.

    A login token is a live credential, so it never reaches the trace: a
    fresh replay server has no stored token and accepts the login without
    it.
    """
    if _replay_writer is None:
        return
    name = player.name or (str(msg.get("name") or "") if cmd == "login" else "")
    recorded = {key: value for key, value in msg.items() if key != "token"}
    _replay_writer.append(
        {
            "tick": WORLD_TICK,
            "kind": "command",
            "session": player.id,
            "player": name,
            "msg": recorded,
        }
    )


def _replay_note_connect(session):
    """Record a connection opening; replay re-creates the session."""
    if _replay_writer is not None:
        _replay_writer.append(
            {"tick": WORLD_TICK, "kind": "connect", "session": session}
        )


def _replay_note_auth(session):
    """Record that a login authenticated, never the credential itself.

    A trace from a token-gated server has no token in its login row, so a
    replay under the same gate needs this non-secret marker to know the
    login was accepted live.
    """
    if _replay_writer is not None:
        _replay_writer.append({"tick": WORLD_TICK, "kind": "auth", "session": session})


def _replay_note_disconnect(session):
    """Record a connection closing; replay applies the same cleanup."""
    if _replay_writer is not None:
        _replay_writer.append(
            {"tick": WORLD_TICK, "kind": "disconnect", "session": session}
        )


def _start_replay_recording(path):
    """Open the record trace; the header carries the seed and tick clock."""
    global _replay_writer
    _replay_writer = TraceWriter(
        path,
        seed=int(float(WORLD_SEED)),
        tick_seconds=NPC_TICK_SECONDS,
        start_time=START_TIME,
    )


def _stop_replay_recording():
    global _replay_writer
    if _replay_writer is not None:
        _replay_writer.close()
        _replay_writer = None


def _install_logical_clock(clock):
    """Point time.time() at the replay clock.

    World code that reads wall time (respawns, buffs, interest, market
    expiry) then sees the same value in every replay of a trace. asyncio
    schedules on time.monotonic, which is left alone.
    """
    global _replay_clock
    _replay_clock = clock
    time.time = clock.now


def _restore_logical_clock():
    global _replay_clock
    if _replay_clock is not None:
        time.time = _replay_real_time
        _replay_clock = None


def _apply_replay_seed(seed):
    """Point every seed-derived startup value at the trace's seed.

    WORLD_SEED, the treasury and the claim stream are derived at import from
    TEXTMMO_GM_SEED. A standalone replay has no such variable, so it must
    derive them from the trace exactly like balance.replay_runs does by
    setting that variable in the child.
    """
    global WORLD_SEED, tax_treasury, CLAIM_RNG
    if seed is not None:
        WORLD_SEED = int(float(seed))
    tax_treasury = float(WORLD_SEED)
    CLAIM_RNG = random.Random(int(float(WORLD_SEED)) + CLAIM_SEED_SALT)


class ReplaySocket:
    """Websocket stand-in for replay sessions: keeps what the server sends."""

    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(raw)

    async def close(self):
        pass


def _replay_player(session, authenticated=False):
    """A real Player on a recording socket, with no outbound writer."""
    player = Player(ws=ReplaySocket(), id=session)
    player.outbound = None
    player.replay_authenticated = authenticated
    players[player.id] = player
    return player


async def _replay_event(sessions, event, authenticated=()):
    """Apply one recorded event through the real server paths."""
    kind = event.get("kind")
    session = event.get("session")
    if kind == "connect":
        sessions[session] = _replay_player(session, session in authenticated)
        return
    if kind == "disconnect":
        player = sessions.pop(session, None)
        if player is not None:
            await disconnect_player(player)
        return
    if kind != "command":
        return
    player = sessions.get(session)
    if player is None:
        raise TraceError(f"recorded command for an unknown session: {event!r}")
    msg = event.get("msg")
    if not isinstance(msg, dict) or not isinstance(msg.get("cmd"), str):
        raise TraceError(f"recorded command is malformed: {event!r}")
    await GamePort(player).dispatch(msg["cmd"], msg)


# Secrets a login mints (and the welcome message carries) are not world
# state: dropping them keeps a replay comparison about the simulation.
REPLAY_UNSTABLE_SCORE_KEYS = ("auth_token", "auth_token_unconfirmed")


def _replay_scores():
    """SCORES with minted secrets removed."""
    return {
        name: (
            {
                key: value
                for key, value in entry.items()
                if key not in REPLAY_UNSTABLE_SCORE_KEYS
            }
            if isinstance(entry, dict)
            else entry
        )
        for name, entry in SCORES.items()
    }


def _canonical(value, depth=0):
    """JSON-safe, process-independent form of a live object graph.

    Dungeon objects have no __repr__, and sets iterate by hash: hashing them
    raw would put memory addresses and hash order into the digest.
    """
    if depth > 8:
        return f"<depth {type(value).__name__}>"
    if isinstance(value, dict):
        return {
            str(key): _canonical(item, depth + 1)
            for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical(item, depth + 1) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(
            (_canonical(item, depth + 1) for item in value), key=lambda v: repr(v)
        )
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    fields = getattr(value, "__dict__", None)
    if isinstance(fields, dict):
        return {
            "__type__": type(value).__name__,
            **{
                str(key): _canonical(item, depth + 1)
                for key, item in sorted(fields.items(), key=lambda kv: str(kv[0]))
            },
        }
    return f"<{type(value).__name__}>"


def replay_snapshot():
    """Simulation state the replay digest covers.

    Wall-clock gauges stay in: under the logical clock they are functions of
    the tick, so two replays of one trace must agree on them too. Player
    rows are explicit because a live Player carries sets and a socket.
    """
    rows = []
    for player in sorted(players.values(), key=lambda p: (p.name, p.id)):
        entry = SCORES.get(name_key(player.name)) if player.name else None
        entry = entry if isinstance(entry, dict) else {}
        rows.append(
            {
                "name": player.name,
                "room": player.room,
                "hp": player.hp,
                "max_hp": player.max_hp,
                "gold": player.gold,
                "level": entry.get("level"),
                "score": entry.get("score"),
                "inventory": list(player.inventory),
                "equipped": player.equipped,
                "armor": player.armor,
                "offhand": player.offhand,
                "party_id": player.party_id,
                "buffs": dict(player.active_buffs),
                "mode_state": dict(player.mode_store),
            }
        )
    return {
        "tick": WORLD_TICK,
        "tables": tables_payload(),
        "npcs": dict(npcs),
        "players": rows,
        "scores": _replay_scores(),
        "room_items": room_items,
        "room_gold": room_gold,
        "dungeons": dungeons,
        "companions": COMPANIONS,
        "arena_ratings": ARENA_RATINGS,
        "arena_matches": ARENA_MATCHES,
        "arena_queues": ARENA_QUEUES,
        "rng": random.getstate(),
        "dronelang_tick": DRONELANG_TICK,
    }


def replay_digest():
    """Fingerprint of the whole simulation snapshot at the current tick.

    The tables go through the same wall-clock stripping as the gate's
    fingerprint, so import-time gauges cannot leak real time into a replay.
    """
    snapshot = replay_snapshot()
    snapshot["tables"] = simulation_tables(snapshot["tables"])
    return fingerprint(_canonical(snapshot), [])


async def replay_loop(stop=None, trace=None):
    """Drive one trace tick by tick; returns the replay result.

    Commands recorded for a tick run in recorded order before that tick's
    world work, so the interleaving is fixed by the trace instead of by
    asyncio scheduling. The result carries the per-tick digests and the final
    fingerprint; ``stop`` is set afterwards so a replay server exits cleanly.
    The clock, tick, id counter, RNG and player registries are put back
    afterwards, but a replay still mutates shared world objects: run one per
    process (as balance.replay_runs does) when isolation matters.
    """
    global WORLD_TICK, _id_counter, _last_bank_interest_ts
    trace_path = REPLAY_PLAY_PATH
    if trace is None:
        if trace_path is None:
            raise TraceError("no replay trace given")
        trace = load_trace(trace_path)
    clock = LogicalClock(
        start_time=trace.get("start_time", 0.0),
        tick_seconds=trace.get("tick_seconds", NPC_TICK_SECONDS),
    )
    saved = {
        "tick": WORLD_TICK,
        "ids": next(_id_counter),
        "rng": random.getstate(),
        "players": dict(players),
        "name_owners": dict(name_owners),
        "room_members": {key: set(val) for key, val in room_members.items()},
        "players_by_name": {key: list(val) for key, val in players_by_name.items()},
        "bank_ts": _last_bank_interest_ts,
    }
    _install_logical_clock(clock)
    try:
        # The trace is the whole input: its seed drives the world RNG and
        # the bank clock starts at its logical time, not at this process's
        # import.
        seed = trace.get("seed")
        random.seed(int(float(seed if seed is not None else WORLD_SEED)))
        _last_bank_interest_ts = clock.now()
        # Recorded session ids are reused verbatim; move the live counter
        # past them (and never below where startup recovery put it) so a
        # later object cannot collide with a replayed session.
        highest = max(
            (
                int(event.get("session") or 0)
                for event in trace.get("events", ())
                if event.get("kind") == "connect"
            ),
            default=0,
        )
        _id_counter = itertools.count(max(highest + 1, saved["ids"]))
        grouped = events_by_tick(trace)
        authenticated = {
            event.get("session")
            for event in trace.get("events", ())
            if event.get("kind") == "auth"
        }
        sessions = {}
        rows = []
        arena_next = clock.at(0)
        for tick in range(0, last_tick(trace) + 1):
            WORLD_TICK = tick
            now = clock.at(tick)
            for event in grouped.get(tick, ()):
                await _replay_event(sessions, event, authenticated)
            await world_tick(now)
            # The arena clock keeps its own 1s cadence on the logical clock;
            # replay never starts the wall-clock arena_loop.
            while arena_next <= now:
                await _arena_step(arena_next)
                arena_next += ARENA_TICK_SECONDS
            rows.append({"tick": tick, "digest": replay_digest()})
        result = {
            "schema": 1,
            "seed": trace.get("seed"),
            "ticks": len(rows),
            "fingerprint": rows[-1]["digest"] if rows else None,
            "digests": [row["digest"] for row in rows],
            "trace": os.path.abspath(trace_path) if trace_path else None,
            "tables": tables_payload(),
        }
    finally:
        WORLD_TICK = saved["tick"]
        _id_counter = itertools.count(saved["ids"])
        random.setstate(saved["rng"])
        players.clear()
        players.update(saved["players"])
        name_owners.clear()
        name_owners.update(saved["name_owners"])
        room_members.clear()
        room_members.update(saved["room_members"])
        players_by_name.clear()
        players_by_name.update(saved["players_by_name"])
        _last_bank_interest_ts = saved["bank_ts"]
        _restore_logical_clock()
    out = REPLAY_OUT_PATH or (trace_path + ".replay.json" if trace_path else None)
    if out:
        _write_replay_result(result, out)
        print(f"[replay] {out} fingerprint={result['fingerprint']}", flush=True)
    if stop is not None:
        stop.set()
    return result


def _write_replay_result(result, path):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1, sort_keys=True, default=str)
        handle.write("\n")


async def _replay_task(stop, trace):
    """Run a replay as a background task and stop the server when it ends.

    A failure prints before it propagates: the shutdown path retrieves task
    exceptions and would otherwise swallow the reason.
    """
    try:
        await replay_loop(stop, trace=trace)
    except Exception as exc:
        print(f"[replay] failed: {type(exc).__name__}: {exc}", flush=True)
        stop.set()
        raise


async def world_tick(now):
    """One world heartbeat at ``now``; the caller owns pacing.

    npc_ai_loop sleeps between ticks and replay injects commands between
    them, but both run exactly this body, so the two paths cannot drift.
    """
    prune_commissions(now)
    prune_freight(now)
    tick_standing_bounties(now)
    await prune_market_orders(now)
    prune_invites(now)
    prune_ground_items(now)
    await tick_bank_interest(now)
    await tick_craft_jobs(now)
    await tick_companions(now)
    await regen_players(now)
    # Mode tick rides the same heartbeat as the world: every logged-in
    # session, every NPC_TICK_SECONDS, whether or not it is in combat.
    for player in list(players.values()):
        if player.logged_in:
            mode_tick(player)
    for node in list(gather_nodes.values()):
        if not node["available"] and node["respawn_at"] and now >= node["respawn_at"]:
            node["available"] = True
            node["respawn_at"] = None
            await sync_room(node["room"])
    for npc in list(all_npcs()):
        if not npc.get("alive", False):
            if npc["respawn_at"] and now >= npc["respawn_at"]:
                respawn_npc(npc)
                await broadcast_room(
                    npc["room"],
                    {"type": "message", "text": f"{npc['name']} respawns."},
                )
                await sync_room(npc["room"])
            continue
        _tick_npc_burn(npc)
        ctx = _npc_tick_context(npc)
        intent = npc_think(npc, ctx, now)
        await npc_apply(npc, intent, ctx, now)
        room_id = npc["room"]
        if (
            not npc["hostile"]
            and npc.get("behavior") == "wander"
            and random.random() < 0.1
        ):
            exits = ROOMS.get(room_id, {}).get("exits", {})
            if exits:
                dest = random.choice(list(exits.values()))
                if dest in ROOMS:
                    _npc_index_move(npc, room_id, dest)
                    await sync_room(room_id)
                    await sync_room(dest)
    await _emit_npc_ambient(now)


async def npc_ai_loop():
    global WORLD_TICK
    prev_ai_tick = None
    while True:
        await asyncio.sleep(NPC_TICK_SECONDS)
        now = time.time()
        if prev_ai_tick is not None:
            _npc_ai_engaged_time(list(all_npcs()), now - prev_ai_tick)
        prev_ai_tick = now
        await world_tick(now)
        # Counted after the body, like a completed tick: a command recorded
        # at tick N ran during the (N+1)-th heartbeat, and replay runs it
        # before that same heartbeat.
        WORLD_TICK += 1


async def _leave_party_on_disconnect(player):
    # A pending invitation can never be accepted after disconnect, so drop
    # it instead of leaking one dict entry per abandoned invite. Invites
    # the leaver SENT are keyed by invitee (#248): drop those too, or the
    # invitee could still join a party whose inviter is offline.
    _pending_party_invites.pop(player.id, None)
    for pid in [
        k
        for k, v in _pending_party_invites.items()
        if isinstance(v, dict) and v.get("inviter") == player.id
    ]:
        _pending_party_invites.pop(pid, None)
    party = parties.get(player.party_id) if player.party_id else None
    if not party:
        return
    # Same stamp as leave/accept-switch (#195.2): quitting to title and
    # relogging must not mint a fresh Floor 1 unstamped. Disconnects cost
    # carried loot either way, so this closes the XP-farm bypass, not
    # ordinary relogs (no dungeon in the party stamps nothing).
    _stamp_dungeon_leave(player, party)
    party.member_ids.discard(player.id)
    player.party_id = None
    if not party.member_ids:
        _delete_party(party)
    elif party.leader_id == player.id:
        party.leader_id = next(iter(party.member_ids))


async def disconnect_player(player):
    """Release everything a session holds when its connection closes.

    Extracted from handle_connection so a replay applies the exact same
    cleanup at the recorded point (#1561). The caller owns the socket and
    the connection-task bookkeeping.
    """
    # Mark logged-out FIRST so a half-finished cleanup below can never
    # leave a ghost behind that still counts as online. The entry is
    # removed at the end; pop() (not del) tolerates double cleanup.
    was_logged_in = player.logged_in
    player.logged_in = False
    try:
        if was_logged_in:
            await broadcast_room(
                player.room,
                {"type": "message", "text": f"{player.name} disappears."},
            )
            remove_member(player)
            await arena_on_disconnect(player)
            if dungeon_for_room(player.room):
                player.room = DUNGEON_ENTRANCE_ROOM
            if name_owners.get(name_key(player.name)) == player.id:
                del name_owners[name_key(player.name)]
            COMPANION_SUMMONED.discard(player.name.lower())
            COMPANION_TARGETS.pop(player.name.lower(), None)
            await _leave_party_on_disconnect(player)
            # Carried gold and items are session-scoped, so a disconnect
            # would otherwise destroy them. Park them in the bank, where
            # offline refunds and GM grants already land; login drains the
            # item bank back into the pack.
            _bank_carried(player)
            lvl = get_score_entry(player.name)["level"]
            vlog(f"player {player.name} (lv{lvl}) disconnected")
        else:
            vlog(f"connection {player.id} closed before login")
    finally:
        LAST_HIT.pop(player.id, None)
        players.pop(player.id, None)


def _peer_address(ws):
    """The connecting host, or "" when the socket has no usable address."""
    address = getattr(ws, "remote_address", None)
    if isinstance(address, (tuple, list)) and address:
        return str(address[0])
    return "" if address is None else str(address)


async def handle_connection(ws):
    peer = _peer_address(ws)
    if (
        len(players) >= MAX_TOTAL_CONNECTIONS
        or _peer_connections.get(peer, 0) >= MAX_PEER_CONNECTIONS
    ):
        try:
            await ws.send(
                json.dumps(
                    {
                        "type": "error",
                        "text": "Server is full right now. Try again shortly.",
                    }
                )
            )
        finally:
            await ws.close()
        return
    _peer_connections[peer] = _peer_connections.get(peer, 0) + 1
    pid = next(_id_counter)
    player = Player(ws=ws, id=pid)
    player.outbound_event = asyncio.Event()
    players[pid] = player
    _replay_note_connect(pid)
    task = asyncio.current_task()
    if task is not None:
        _connection_tasks.add(task)
    writer_task = asyncio.create_task(_outbound_writer(player))
    vlog(f"connection {pid} opened from {getattr(ws, 'remote_address', '?')}")
    try:
        await GamePort(player).serve(ws)
    except websockets.ConnectionClosed:
        pass
    finally:
        # The recorded disconnect comes before the cleanup awaits, so a
        # replay applies it at the same point in the event order.
        _replay_note_disconnect(pid)
        writer_task.cancel()
        try:
            await writer_task
        except BaseException:
            # CancelledError (a BaseException, not an Exception) is the
            # normal outcome here -- and ANY failure at this point must
            # still fall through to the cleanup below, otherwise the
            # player's entry, name lock, room slot and party seat leak
            # (relogin then fails with "already in use" forever).
            pass
        try:
            await disconnect_player(player)
        finally:
            left = _peer_connections.get(peer, 1) - 1
            if left > 0:
                _peer_connections[peer] = left
            else:
                _peer_connections.pop(peer, None)
            _connection_tasks.discard(asyncio.current_task())


async def _drain_connection_tasks(timeout=SHUTDOWN_CONNECTION_TIMEOUT):
    """Wait for connection handlers to finish their disconnect banking.

    main() closes every player socket, and websockets' wait_closed() normally
    joins the handlers too, but a cancellation during that wait can leave them
    running. The handler's finally banks carried gold and items into the score
    entry, so saving without this join can persist before that credit (#1588).
    """
    pending = [
        t for t in _connection_tasks if t is not asyncio.current_task() and not t.done()
    ]
    if pending:
        _, pending = await asyncio.wait(pending, timeout=timeout)
        if pending:
            print(
                f"Warning: {len(pending)} connection handler(s) still running at "
                "shutdown; saving anyway",
                flush=True,
            )


async def _run_resilient(task_name, coro_factory):
    """Run a background coroutine forever; restart on crash."""
    while True:
        try:
            await coro_factory()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(
                f"[{task_name}] crashed with {type(e).__name__}: {e} - "
                f"restarting in {TASK_RESTART_DELAY}s",
                flush=True,
            )
            await asyncio.sleep(TASK_RESTART_DELAY)


def ws_serve_options():
    """Liveness and handshake bounds for the player-facing WebSocket.

    ping_interval/ping_timeout: an idle client that answers pings stays
    (#330), a silent one is dropped instead of holding a slot forever
    (#1578). open_timeout: a TCP connection that never sends the upgrade is
    closed after WS_OPEN_TIMEOUT seconds instead of the library default
    (#1584).
    """
    return {
        "ping_interval": WS_PING_INTERVAL,
        "ping_timeout": WS_PING_TIMEOUT,
        "open_timeout": WS_OPEN_TIMEOUT,
    }


def _gm_serve_options():
    """The player-facing liveness bounds plus tight GM frame and queue caps."""
    return {
        **ws_serve_options(),
        "max_size": GM_MAX_FRAME_BYTES,
        "max_queue": GM_MAX_QUEUE,
    }


def _install_stop_handlers(loop, stop):
    """Route the signals that request a graceful shutdown into stop (#55).

    asyncio has no handler for the Windows console break, and a console
    break is the only way to ask a onefile bundle to stop without
    force-killing it, so it sets the same event through the loop (#1895).
    """
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, ValueError, OSError, RuntimeError):
            pass
    if hasattr(signal, "SIGBREAK"):
        try:
            signal.signal(
                signal.SIGBREAK, lambda *_: loop.call_soon_threadsafe(stop.set)
            )
        except (ValueError, OSError):
            # signal.signal refuses off the main thread; the KeyboardInterrupt
            # fallback in __main__ still covers that case.
            pass


def save_all_at_shutdown():
    """Flush every store; return the names whose save failed.

    One failed store must not stop the others, so each save is attempted and
    an exception counts as that store's failure. The caller names the failed
    stores and exits nonzero.
    """
    failed = []
    for name, save in (
        ("scores", save_scores),
        ("bank", save_bank),
        ("companions", save_companions),
        ("guilds", save_guilds),
        ("market", save_market),
        ("commissions", save_commissions),
        ("claims", save_claims),
        ("trust", save_trust),
        ("intel", save_intel),
        ("arena", save_arena),
        ("season", save_season),
        ("freight", save_freight),
    ):
        try:
            ok = save()
        except Exception as error:  # noqa: BLE001 - one store, not the shutdown
            print(
                f"Warning: {name} save failed: {type(error).__name__}: {error}",
                flush=True,
            )
            ok = False
        if not ok:
            failed.append(name)
    return failed


# The final saves run in main's finally, so an interrupt that skips main's
# return still leaves a verdict to report.
_SHUTDOWN_SAVE_FAILURES = []


def shutdown_save_status():
    """Exit status the final saves decided, for the interrupted path."""
    return 1 if _SHUTDOWN_SAVE_FAILURES else 0


def run_status(run):
    """The exit status of a run that KeyboardInterrupt may cut short.

    asyncio.run() cancels main() on an interrupt, so the finally saves but
    the return never runs. Without this, a platform with no asyncio signal
    handlers (Windows) would exit 0 over a failed save.
    """
    try:
        return run() or 0
    except KeyboardInterrupt:
        return shutdown_save_status()


async def main():
    replay_trace = None
    if REPLAY_PLAY_PATH:
        # Install the trace clock before startup so state created at boot
        # (season, market, scores) reads the same time in every replay.
        replay_trace = load_trace(REPLAY_PLAY_PATH)
        _install_logical_clock(
            LogicalClock(
                start_time=replay_trace.get("start_time", 0.0),
                tick_seconds=replay_trace.get("tick_seconds", NPC_TICK_SECONDS),
            )
        )
        # Startup state must come from the trace's seed, not this shell's:
        # the treasury, claim stream and world RNG are all derived from it.
        _apply_replay_seed(replay_trace.get("seed"))
        _ledger_rebase()
    # Reproducible world RNG for the balance gate (#754).
    random.seed(int(float(WORLD_SEED)))
    if REPLAY_RECORD_PATH:
        _start_replay_recording(REPLAY_RECORD_PATH)
    # Atomic writes do not create parents, and an override dir may be new.
    os.makedirs(DATA_DIR, exist_ok=True)
    if not _acquire_data_lock():
        # Another server owns this dir: binding would split players across two
        # processes whose saves overwrite each other (#2339).
        return 1
    start_season()
    log_file = os.environ.get("TEXTMMO_LOG_FILE")
    if log_file:
        _logf = open(log_file, "a", buffering=1)
        sys.stdout = _logf
        sys.stderr = _logf
        print(f"[server] logging to {log_file}", flush=True)
    start_dashboard()
    # Background loops start only after BOTH listeners bind (#242): a GM
    # bind failure then leaks nothing. Handles are kept + cancelled on
    # shutdown (#244): an untracked scores_save_loop could otherwise enter
    # save_scores() concurrently with the final save below (same tmp file
    # + rotation).
    bg_tasks = []
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    # A process that never bound a listener must not write state: the
    # snapshot it loaded can be older than the running server's, and the
    # first save also rotates the backup generations (#1527).
    served = False
    failed_saves = []
    replay_task = None
    replay_failed = False
    try:
        if VERBOSE:
            print(
                f"Server 0.5 (instanced dungeon, parties, market, GM) on ws://{HOST}:{PORT}"
            )
            print(f"GM stream on ws://{GM_HOST}:{GM_PORT}")
        # Ping-based liveness (#1578): the default pair killed clients that
        # don't pong (#330), but never pinging let a silent socket hold a
        # player slot forever. ws_serve_options() keeps idle clients that
        # answer and bounds the pre-handshake window (#1584).
        game_server = await websockets.serve(
            handle_connection, HOST, PORT, **ws_serve_options()
        )
        try:
            gm_server = await websockets.serve(
                handle_gm_connection, GM_HOST, GM_PORT, **_gm_serve_options()
            )
        except Exception:
            # Don't leak the game listener when the GM bind fails (#242).
            game_server.close()
            await game_server.wait_closed()
            raise
        served = True
        # Graceful shutdown (#55): SIGTERM/SIGINT break the wait below so the
        # finally chain runs -- listeners close, player sockets close, scores
        # persist, exit 0. Platforms without handler support fall back to
        # KeyboardInterrupt in __main__. Install after both binds so a stop
        # request cannot close the listeners before clients see them (#2528).
        _install_stop_handlers(loop, stop)
        if REPLAY_PLAY_PATH:
            # A replay owns the world clock: no wall-clock loop may mutate
            # state between its ticks, and it stops the server when done.
            replay_task = asyncio.create_task(_replay_task(stop, replay_trace))
            bg_tasks.append(replay_task)
        else:
            bg_tasks.extend(
                [
                    asyncio.create_task(_run_resilient("npc_ai", npc_ai_loop)),
                    asyncio.create_task(
                        _run_resilient("scores_save", scores_save_loop)
                    ),
                    asyncio.create_task(_run_resilient("bank_save", bank_save_loop)),
                    asyncio.create_task(
                        _run_resilient("companions_save", companions_save_loop)
                    ),
                    asyncio.create_task(
                        _run_resilient("guilds_save", guilds_save_loop)
                    ),
                    asyncio.create_task(
                        _run_resilient("market_save", market_save_loop)
                    ),
                    asyncio.create_task(
                        _run_resilient("commissions_save", commissions_save_loop)
                    ),
                    asyncio.create_task(_run_resilient("intel_save", intel_save_loop)),
                    asyncio.create_task(
                        _run_resilient("dashboard_snapshot", dashboard_refresh_loop)
                    ),
                    asyncio.create_task(_run_resilient("arena", arena_loop)),
                    asyncio.create_task(_run_resilient("arena_save", arena_save_loop)),
                    asyncio.create_task(
                        _run_resilient("freight_save", freight_save_loop)
                    ),
                ]
            )
        try:
            await stop.wait()
        finally:
            print("Shutting down: closing listeners...", flush=True)
            game_server.close()
            gm_server.close()
            await game_server.wait_closed()
            await gm_server.wait_closed()
            for p in list(players.values()):
                ws = getattr(p, "ws", None)
                if ws is not None:
                    try:
                        await ws.close()
                    except Exception:
                        pass
            # Give the handlers time to bank carried gold and items (#1588).
            await _drain_connection_tasks()
            for t in bg_tasks:
                t.cancel()
            for t in bg_tasks:
                try:
                    await t
                except asyncio.CancelledError:
                    pass
                except Exception:
                    if t is replay_task:
                        replay_failed = True
    finally:
        _stop_replay_recording()
        _restore_logical_clock()
        if served:
            failed_saves = save_all_at_shutdown()
            if failed_saves:
                print(
                    "Shutdown save failed for: " + ", ".join(failed_saves),
                    flush=True,
                )
            else:
                print("Scores saved. Bye.", flush=True)
        else:
            print("Never bound a listener; state not saved.", flush=True)
        _SHUTDOWN_SAVE_FAILURES[:] = failed_saves
    if replay_failed:
        print("[replay] exiting with failure status", flush=True)
    return 1 if replay_failed or failed_saves else 0


def parse_args(argv=None):
    """CLI flags (#173). --host covers the game port. --http-host covers the
    dashboard, because exposing an unauthenticated dashboard takes its own
    choice (#1146). The GM stream stays loopback-only by default
    (TEXTMMO_GM_HOST=0.0.0.0 opts into docker-network reachability, #71)."""
    import argparse

    def port_number(value):
        """Same range check as start.py's launcher type (#1937, #2009)."""
        try:
            port = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid port: {value!r}") from None
        if not 0 <= port <= 65535:
            raise argparse.ArgumentTypeError(f"port must be 0-65535, got {port}")
        return port

    ap = argparse.ArgumentParser(description="Text MMO engine.")
    ap.add_argument(
        "--host",
        default=HOST,
        help="bind address for the game WebSocket "
        "(default 0.0.0.0; use 127.0.0.1 for "
        "localhost-only training without firewall prompts)",
    )
    ap.add_argument("--port", type=port_number, default=PORT, help="game port")
    ap.add_argument("--http-host", default=HTTP_HOST, help="dashboard bind address")
    ap.add_argument(
        "--http-port", type=port_number, default=HTTP_PORT, help="dashboard port"
    )
    ap.add_argument("--gm-port", type=port_number, default=GM_PORT, help="GM port")
    ap.add_argument(
        "--metrics",
        action="store_true",
        default=METRICS_ENABLED,
        help="serve Prometheus metrics on the dashboard port (off by default)",
    )
    ap.add_argument(
        "--config",
        default=None,
        help="server config file (default: server_config.json next to "
        "server.py). Applied on top of the import-time defaults, "
        "so soak/test runs can point at an overlay without "
        "touching the prod file.",
    )
    ap.add_argument(
        "--mode",
        default=None,
        help="ruleset for every session (default: base, the passthrough "
        "mode). TEXTMMO_MODE supplies the same value when no flag is "
        "given. An unknown name fails at startup.",
    )
    ap.add_argument(
        "--mode-config",
        default=None,
        help="JSON file of {version: 1, modes: {mode: {knob: value}}} "
        "overrides used by --mode. Keys are mode names, so settings cannot "
        "cross between modes; migrate a bare v0 file with --migrate-config.",
    )
    ap.add_argument(
        "--migrate-config",
        action="store_true",
        help="write the 1.0 version envelope into the server and ML config "
        "files (and the --mode-config file when given), keeping a .v0 "
        "backup, then exit",
    )
    return ap.parse_args(argv)


# Replay stranded journals here, after every definition is bound: the treasury
# sink in _treasury_credit calls _gold_destroyed, which the ledger defines far
# below the replay's old import-time spot (#2508). This also precedes the
# rebase, so the counters the replay records are not lost.
# A crash can strand a journal whose payout already reached both files: the
# replays prove the claims, but only a scores save clears the sidecar, and an
# idle restart may never make one. Settle that backlog once at boot.
_replay_market_fills()
_recovery_after_scores_save()

# Baseline the conservation identity on the state the process loaded. The
# counters are process-lifetime and never persisted, so every start begins
# from what the world already holds.
_ledger_rebase()


if __name__ == "__main__":
    # A frozen bundle cannot start a plain Python child with -c (#1999):
    # sys.executable is this program, so child callers pass a marker.
    from ml import child_proc

    if child_proc.run_child(sys.argv[1:]):
        raise SystemExit(0)
    _args = parse_args()
    HOST, PORT = _args.host, _args.port
    HTTP_HOST, HTTP_PORT = _args.http_host or "127.0.0.1", _args.http_port
    GM_PORT = _args.gm_port
    METRICS_ENABLED = _args.metrics
    _mode_name = _args.mode or os.environ.get("TEXTMMO_MODE")
    if _mode_name:
        try:
            DEFAULT_MODE = select_mode(_mode_name, load_mode_config(_args.mode_config))
        except ValueError as e:
            print(f"Could not start server: {e}")
            raise SystemExit(2) from None
    # Children inherit these, so their checkpoint provenance hashes the
    # files this process actually loaded, including a --config overlay.
    _export_config_paths()
    try:
        _status = run_status(lambda: asyncio.run(main()))
    except OSError as e:
        # A failed bind means no listener ever started, so the exit code has
        # to say so to a supervisor (#2024).
        print(f"Could not start server: {e}")
        raise SystemExit(1) from None
    if _status:
        # A failed final save already named its stores; the supervisor sees it.
        raise SystemExit(_status)

"""A backward wall-clock step must not stall or double-fire timed work (#2344, #2516).

Run from the repo root:  python tests/test_clock_rollback.py

NTP setbacks and manual clock changes leave a gate's last stamp in the
future. Treating that as "just ran" freezes market, commission, invite,
standing-bounty and bank-interest timers until wall time catches up.
The bank interest clock must not rewind either, or a recent payout gets
paid a second time.
"""

import asyncio
import inspect
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
import server as srv  # noqa: E402

NOW = time.time()
FUTURE = NOW + 3600

# The shared gate: a stamp in the future is stale, an in-window one waits.
assert srv._throttle_waiting(NOW, FUTURE, 60) is False
assert srv._throttle_waiting(NOW, NOW - 30, 60) is True
assert srv._throttle_waiting(NOW, NOW - 90, 60) is False
print("THROTTLE_CLOCK_OK")

# Every throttled sweep consults it instead of a raw subtraction.
for gate in (
    "prune_commissions",
    "prune_market_orders",
    "prune_invites",
    "tick_standing_bounties",
    "tick_bank_interest",
    "_scores_backup_generations",
    "prune_score_entries",
):
    assert "_throttle_waiting(" in inspect.getsource(getattr(srv, gate)), gate
print("THROTTLE_GATES_OK")

# A future rotation stamp still hands out backup generations.
saved_rotation = srv._last_scores_backup_rotation
saved_rotation_at = srv._scores_rotation_at
saved_recovered = srv._SCORES_RECOVERED_FROM_BACKUP
try:
    srv._SCORES_RECOVERED_FROM_BACKUP = False
    srv._last_scores_backup_rotation = FUTURE
    assert srv._scores_backup_generations() == srv.SCORES_BACKUP_GENERATIONS
finally:
    srv._last_scores_backup_rotation = saved_rotation
    srv._scores_rotation_at = saved_rotation_at
    srv._SCORES_RECOVERED_FROM_BACKUP = saved_recovered
print("SCORES_ROTATION_CLOCK_OK")

# A future prune stamp still evicts an expired entry.
saved_scores = srv.SCORES
saved_prune = srv._last_score_prune
try:
    srv.SCORES = {"clockprobe": {"last_seen": NOW - srv.SCORE_ENTRY_TTL_SECONDS - 1}}
    srv._last_score_prune = FUTURE
    assert srv.prune_score_entries(NOW) == 1
    assert "clockprobe" not in srv.SCORES
finally:
    srv.SCORES = saved_scores
    srv._last_score_prune = saved_prune
print("SCORES_PRUNE_CLOCK_OK")

# Invites behind a future stamp still expire.
saved_last = srv._last_invite_prune
saved_invites = dict(srv._pending_party_invites)
try:
    srv._pending_party_invites.clear()
    srv._pending_party_invites["clockprobe"] = {
        "ts": NOW - srv.PARTY_INVITE_TTL_SECONDS - 1
    }
    srv._last_invite_prune = FUTURE
    assert srv.prune_invites(NOW) == 1
finally:
    srv._last_invite_prune = saved_last
    srv._pending_party_invites.clear()
    srv._pending_party_invites.update(saved_invites)
print("INVITE_CLOCK_OK")

# Bank interest behind a future stamp still runs a tick.
saved_scores = srv.SCORES
saved_ts = srv._last_bank_interest_ts
saved_ticks = srv._bank_interest_ticks
try:
    srv.SCORES = {}
    srv._last_bank_interest_ts = FUTURE
    asyncio.run(srv.tick_bank_interest(now=NOW))
    assert srv._bank_interest_ticks == saved_ticks + 1
finally:
    srv.SCORES = saved_scores
    srv._last_bank_interest_ts = saved_ts
    srv._bank_interest_ticks = saved_ticks
print("BANK_CLOCK_OK")


def test_bank_interest_clock_rollback():
    """A backward or oscillating wall clock cannot pay one period twice."""
    keys = (
        "SCORES",
        "BANK_INTEREST_SOURCE",
        "tax_treasury",
        "_last_bank_interest_ts",
        "_bank_clock_pending",
        "_bank_clock_saved",
        "_bank_interest_ticks",
        "_bank_interest_paid",
        "_bank_interest_paid_treasury",
        "_bank_interest_paid_mint",
        "_bank_dirty",
        "_scores_dirty",
    )
    saved = {key: getattr(srv, key) for key in keys}
    t = 1790000000.0
    interval = srv.BANK_INTEREST_SECONDS
    try:
        srv.BANK_INTEREST_SOURCE = 0
        srv.tax_treasury = 100000.0
        srv.SCORES = {
            "a": {"gold_bank": 1000, "bank_interest_ts": t, "display_name": "a"}
        }
        srv._last_bank_interest_ts = t
        srv._bank_clock_pending = 0.0
        srv._bank_clock_saved = t
        srv._bank_dirty = False
        srv._scores_dirty = False
        entry = srv.SCORES["a"]

        # The issue reproduction: tick just after a backward step.
        assert asyncio.run(srv.tick_bank_interest(now=t - 1000)) == []
        assert entry == {
            "gold_bank": 1000,
            "bank_interest_ts": t,
            "display_name": "a",
        }, entry
        assert srv.tax_treasury == 100000.0
        assert srv._last_bank_interest_ts == t
        assert srv._bank_clock_saved == t

        # Oscillating steps cannot unlock the period either.
        for now in (t - 500, t + 100, t + interval - 1, t - 2000):
            assert asyncio.run(srv.tick_bank_interest(now=now)) == []
        assert srv._last_bank_interest_ts == t
        assert entry["gold_bank"] == 1000 and entry["bank_interest_ts"] == t
        assert srv.tax_treasury == 100000.0

        # Normal forward time pays the period once when it comes due.
        paid = asyncio.run(srv.tick_bank_interest(now=t + interval))
        assert [row["amount"] for row in paid] == [20], paid
        assert entry["gold_bank"] == 1020 and entry["bank_interest_ts"] == t + interval
        assert srv.tax_treasury == 99980.0
        assert srv._last_bank_interest_ts == t + interval
        assert asyncio.run(srv.tick_bank_interest(now=t + interval + 1)) == []

        # A later backward step does not pay or rewind the new stamp.
        assert asyncio.run(srv.tick_bank_interest(now=t + 1000)) == []
        assert entry["gold_bank"] == 1020 and entry["bank_interest_ts"] == t + interval
        assert srv.tax_treasury == 99980.0
        assert srv._last_bank_interest_ts == t + interval

        # Mint funding cannot replay the period either.
        srv.BANK_INTEREST_SOURCE = 1
        created = srv.LEDGER["gold"]["created"]
        assert asyncio.run(srv.tick_bank_interest(now=t + 1000)) == []
        assert srv.LEDGER["gold"]["created"] == created
        print("BANK_INTEREST_ROLLBACK_OK")
    finally:
        for key, value in saved.items():
            setattr(srv, key, value)


def test_bank_interest_forward_control():
    """Normal forward ticks and both funding sources stay exact."""
    keys = (
        "SCORES",
        "BANK_INTEREST_SOURCE",
        "tax_treasury",
        "_last_bank_interest_ts",
        "_bank_clock_pending",
        "_bank_clock_saved",
        "_bank_interest_ticks",
        "_bank_interest_paid",
        "_bank_interest_paid_treasury",
        "_bank_interest_paid_mint",
        "_bank_dirty",
        "_scores_dirty",
    )
    saved = {key: getattr(srv, key) for key in keys}
    t = 1790000000.0
    interval = srv.BANK_INTEREST_SECONDS
    created = srv.LEDGER["gold"]["created"]
    try:
        srv.BANK_INTEREST_SOURCE = 0
        srv.tax_treasury = 100000.0
        srv.SCORES = {
            "a": {"gold_bank": 1000, "bank_interest_ts": t, "display_name": "a"}
        }
        srv._last_bank_interest_ts = t
        srv._bank_clock_pending = 0.0
        srv._bank_clock_saved = t
        entry = srv.SCORES["a"]

        paid = asyncio.run(srv.tick_bank_interest(now=t + interval))
        assert [row["amount"] for row in paid] == [20], paid
        assert entry["gold_bank"] + srv.tax_treasury == 101000.0
        assert entry["bank_interest_ts"] == t + interval
        assert asyncio.run(srv.tick_bank_interest(now=t + interval + 1)) == []

        srv.BANK_INTEREST_SOURCE = 1
        paid = asyncio.run(srv.tick_bank_interest(now=t + 2 * interval))
        assert [row["amount"] for row in paid] == [20], paid
        assert srv.LEDGER["gold"]["created"] == created + 20
        assert (
            entry["gold_bank"] == 1040 and entry["bank_interest_ts"] == t + 2 * interval
        )
        print("BANK_INTEREST_FORWARD_OK")
    finally:
        for key, value in saved.items():
            setattr(srv, key, value)


test_bank_interest_clock_rollback()
test_bank_interest_forward_control()

print("CLOCK_ROLLBACK_OK")

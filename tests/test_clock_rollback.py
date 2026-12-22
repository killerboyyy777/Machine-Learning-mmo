"""A backward wall-clock step must not stall the in-memory throttle gates (#2344).

Run from the repo root:  python tests/test_clock_rollback.py

NTP setbacks and manual clock changes leave a gate's last stamp in the
future. Treating that as "just ran" freezes market, commission, invite,
standing-bounty and bank-interest timers until wall time catches up.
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

print("CLOCK_ROLLBACK_OK")

## Summary

The determinism check compared exact fingerprints of wall-clock-driven runs, and the fingerprint includes the episode count, so it could not pass (#1561). This adds an opt-in replay mode that fixes the command/tick interleaving and makes the comparison exact.

```text
record (server)                         replay (fresh server)
  command arrives                         logical clock: time = start + tick * 3s
  stamp it with WORLD_TICK                for each tick:
  append to JSONL trace                     run recorded commands for the tick, in order
  connect/disconnect too                   run the real world_tick(now)
                                          digest the simulation state
```

- `src/ml/tick_trace.py` owns the JSONL trace format, `LogicalClock` and the append-only writer.
- `src/ml/world_digest.py` now owns the simulation-only fingerprint. `ml.balance` re-exports it, so the gate and the replay hash one implementation.
- `src/server.py` splits `npc_ai_loop` into `world_tick(now)` plus pacing, records commands/connections in record mode, and replays a trace tick by tick under a logical clock. The default loop calls the same body every 3s as before.
- `src/ml/conductor/churn.py` adds replay: recorded spawn rows supply id, type, goal, character and parent; lifetimes draw from a per-agent stream seeded by the run seed and agent id. The default constructor keeps the global stream.
- `balance.py replay --trace ... --repeats 2` runs a trace in two fresh servers and scores it with the existing `determinism.same_seed.<seed>` check. In replay mode that check stays blocking even where H0 keeps live equality as an observation.

Opt-in only: `TEXTMMO_REPLAY_RECORD`, `TEXTMMO_REPLAY_PLAY` and `TEXTMMO_REPLAY_OUT`. No protocol, observation, action or tick-rate change, and no save/checkpoint version bump.

## Evidence

- `python tests/test_tick_replay.py` -> `ALL_TICK_REPLAY_OK`. It records a live session, replays it twice, asserts equal fingerprints and digests, asserts the gate check passes blocking, and shifts one command by a tick to assert the digests differ.
- `python tests/test_world_tick_parity.py` -> `WORLD_TICK_PARITY_OK`. A fixed-seed probe of 20 real world ticks digests `92144fd7429c2f40` on master and on this branch, so the default path is inert.
- `python src/ml/balance.py replay --trace <recorded> --repeats 2` -> `determinism.same_seed.700: PASS blocking=True ... in replay mode`, exit 0.
- Suites: `test_repro`, `test_replay`, `test_tick_replay`, `test_world_tick_parity`, `test_soak_args`, `test_checkpoint_reload`, `test_source_policy`, `test_gm_unit`, `test_server_unit`, `test_npc_tick_parity`, `test_conductor_run`, `test_conductor`, `test_balance_profile_scope`, `test_balance_harness`, `test_distributed`, all exit 0.
- `ruff check .` and `black --check .` on ruff 0.6.9 / black 24.8.0, exit 0.

Closes #1561. Closes #1563.

## Merge Danger

**Door:** two-way

Every new path is behind an environment variable, and the default loop keeps the same call order.

**Blast Radius:** opt-in replay

The shared pieces are the `npc_ai_loop` split, `disconnect_player` extracted from `handle_connection`, and the fingerprint move. The golden NPC tick fixture and the world tick parity probe both pin the default behavior.

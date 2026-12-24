# Deterministic baseline reward check (#2261)

The deterministic arm exposes where the env reward disagrees with the quality
of its play. Evidence comes from `balance/det-baseline-report-700.json` (3 seeds,
120 steps, GM seed 700, isolated server) and a matched reward-mode pair,
`balance/det-baseline-score-probe.json` and
`balance/det-baseline-econ-probe.json` (seed 0, 120 steps, fresh world with GM
seed 700 for each mode).

## Where score disagrees with play quality

- Buying gear and selling loot pay 0 in `score` mode. The first action after
  reaching the market is `buy` (10g for a Rusty Sword) followed by `equip`;
  both return 0.0 reward and unlock every later gather and fight. The matched
  probes produced identical action counts and an identical score of 8.56, but
  `score` mode reported `8.56` reward and `econ` mode reported `-3.00`. The
  econ reward penalizes the purchase and healing spending that made the run
  possible.
- First visits to rooms pay 2.0, 1.92, 1.85 and similar score gains just for
  moving. In the 3-seed report, `det_baseline` earned 8.98 on seed 0 with 4
  gathers, 5 sells and 1 take, while 336 of its 360 actions were north/south
  patrol moves returning 0.0 once the rooms were visited. Score rewards the
  first step into a tile, not sustained productive play, so a patrol loop can
  hold its score while doing nothing.
- Banking is invisible or misleading. `bank_deposit` moves gold from purse to
  vault with no score change; in `econ` mode a deposit looks like a loss and a
  withdrawal looks like income even though net worth is unchanged. The script
  covers both actions in `tests/test_det_baseline.py`, and the reward modes
  give no credit for protecting a bankroll.
- Recovery is unrewarded. `use`, `heal` and `rest` spend an item or gold to
  avoid a death, and `score` mode returns 0.0 for them. `econ` mode returns a
  negative flow for the same step. Staying alive reads as lost value until a
  death happens to produce a larger negative score event.
- Completion does not detect stagnation. All five arms in the report reached
  1.000 completion (120 steps on each of 3 seeds). `dungeon` spent 57
  `move_enter` and 56 `move_up` steps oscillating at the entrance for a 3.92
  mean score, and `market` spent 59 `market_post` and 58 `market_cancel`
  steps for a 2.00 mean score. The action fingerprints and per-arm
  `action_counts` in the report show those loops; a completion rate alone does
  not.

## What this arm is and is not

`det_baseline` is a fixed comparison arm and a reward probe. Its 3-seed mean
score of 7.64 sits alongside `gather` 7.83, `hunter` 7.86, `dungeon` 3.92 and
`market` 2.00 on this seed set, which is evidence that a simple deterministic
policy is competitive with the current scripted baselines, not a gate band or a
calibration target. The world still uses its own RNG and tick timing, so live
runs are comparable but not byte identical. Byte-for-byte reproducibility of
the policy's own decisions is proved offline in `tests/test_det_baseline.py` on
fixed streams (SHA-256 digest
`a5b1f38d65338f079fb884e51aa00a26b37a2f7e8e317675cb377a50024d38f3`).

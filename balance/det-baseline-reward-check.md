# Deterministic baseline reward check (#2261)

The deterministic arm exposes where the env reward disagrees with the quality
of its play. Evidence comes from `balance/det-baseline-report-700.json` (3 seeds,
120 steps, GM seed 700, isolated server) and two 120-step probes on the same
policy with `--reward-mode score` and `--reward-mode econ`.

## Where score disagrees with play quality

- Buying gear and selling loot pay 0 in `score` mode. The first action after
  reaching the market is `buy` (10g for a Rusty Sword) followed by `equip`;
  both return 0.0 reward and unlock every later gather and fight. In `econ`
  mode the same purchase is -10 gold flow, so the probe that scored 6.97 in
  `score` mode scored -2.00 in `econ` mode while still ending with a positive
  score. A reward function that penalizes buying a weapon punishes the step
  that makes survival possible.
- First visits to rooms pay 2.0, 1.92, 1.85 and similar score gains just for
  moving. In the fresh-world report, `det_baseline` earned 8.91 on seed 0 with
  4 gathers and 4 sells, while 338 of its 360 actions were north/south patrol
  moves returning 0.0 once the rooms were visited. Score rewards the first
  step into a tile, not sustained productive play, so a patrol loop can hold
  its score while doing nothing.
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
  1.000 completion (120 steps on each of 3 seeds). `dungeon` spent 171
  `move_enter` and 168 `move_up` steps oscillating at the entrance for a 3.92
  mean score, and `market` spent 177 `market_post` and 174 `market_cancel`
  steps for a 2.00 mean score. The action fingerprints and per-arm
  `action_counts` in the report show those loops; a completion rate alone does
  not.

## What this arm is and is not

`det_baseline` is a fixed comparison arm and a reward probe. Its 3-seed scores
(mean 7.62, against `gather` 7.12, `hunter` 7.17, `dungeon` 3.92 and `market`
2.00) are evidence that a simple deterministic policy can beat the current
scripted baselines on this seed set, not a gate band or a calibration target.
The world still uses its own RNG and tick timing, so live runs are comparable
but not byte identical. Byte-for-byte reproducibility of the policy's own
decisions is proved offline in `tests/test_det_baseline.py` on fixed
observation streams (SHA-256 digest `a5b1f38d65338f079fb884e51aa00a26b37a2f7e8e317675cb377a50024d38f3`).

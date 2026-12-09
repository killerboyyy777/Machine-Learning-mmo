# Train with a reward formula

Task: replace the score reward with an expression over the per-step signal vector.

## What it assumes

- A server running on `ws://localhost:8765`. See [Run the game server](../quickstart/server.md).
- The training requirements installed (`pip install -r requirements-train.txt`).
- [Actions and observations](../../README.md#actions-and-observations) for the reward vector.

## Steps

1. Pick the signals you want. `python -c "from ml.reward_dsl import reference; print(reference())"` prints the vocabulary. It includes `score_delta`, `xp_delta`, `level_delta`, `gold_delta`, `inv_delta`, `profit`, `deaths`, `hp_frac`, `social`, `steps`, and `steps_since_death`, plus `abs`, `ceil`, `clamp`, `floor`, `max`, `min`, and `sign`.

2. Check that the formula compiles:

   ```bash
   PYTHONPATH=src python -c "from ml.reward_dsl import compile_formula; compile_formula('0.5*xp_delta + 1.2*profit - 0.1*deaths')"
   ```

   An unknown name raises [`RewardFormulaError`](../reference/ml.md#rewardformulaerror) and suggests the closest real signal.

3. Train with it:

   ```bash
   python src/torch_agents/torch_farm.py --agents 4 --reward-formula "0.5*xp_delta + 1.2*profit - 0.1*deaths"
   ```

4. For a conductor slot, pass the formula through the env key:

   ```bash
   python src/ml/conductor/soak.py --agents 4 --slot 'torch:env_reward_formula=0.5*xp_delta + 1.2*profit'
   ```

## What to know

- A formula replaces the mode reward entirely. A term you leave out is shaping you no longer get.
- Evaluate a compiled formula on one signal dict without training:

  ```bash
  PYTHONPATH=src python -c "from ml.reward_dsl import compile_formula; print(compile_formula('xp_delta + 5*level_delta').evaluate({'xp_delta': 3, 'level_delta': 1}))"
  ```

- A `reward` hook on a plugin can inject anything the expression language cannot express. See [`plugins/README.md`](../../plugins/README.md).

## The complete result

```bash
python src/torch_agents/torch_farm.py --agents 4 --reward-formula "0.5*xp_delta + 1.2*profit - 0.1*deaths"
```

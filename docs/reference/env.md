# ml.ml_env

The Gym-style environment and its reward helpers. [Actions and observations](../../README.md#actions-and-observations) explains the observation and action spaces.

```python
import ml.ml_env
```

## TextMMOEnv

```python
class TextMMOEnv:
```

One instance is one connected character. Create several for several agents.

- `reset()` connects and returns an observation.
- `step(action_idx)` sends one action and returns `(obs, reward, done, info)`. The index must be an integer, and a boolean is rejected.
- `valid_action_mask()` returns 1 or 0 per action in `ACTIONS` order.
- `reward_fn` is a property. Set it to replace the reward function.
- `close()` closes the connection.

The reward follows the reward mode (`score`, `xp`, or `econ`) or a compiled formula. The info dict carries the seven-axis reward vector.

[Actions and observations](../../README.md#actions-and-observations)

## flatten_obs

```python
def flatten_obs(obs):
```

Turns the structured observation dict into one flat list of floats. The result has `OBS_SIZE` entries, 228 today.

[Actions and observations](../../README.md#actions-and-observations)

## goal_reward

```python
def goal_reward(vector, goal):
```

Returns the dot product of a reward vector with goal weights. A missing key reads as zero.

[PBT](../../README.md#pbt)

## mutate_goal

```python
def mutate_goal(goal, scale=0.2, rng=None):
```

Returns an offspring goal: a Gaussian perturbation of the parent, floored at zero and renormalized.

[PBT](../../README.md#pbt)

## reward_vector

```python
def reward_vector(score_gain=0.0, xp_gain=0.0, gold_delta=0.0, inv_delta=0.0, social=0.0, quest=0.0, novelty=0.0):
```

Returns the per-step reward vector as a plain dict over `GOAL_AXES`. It is pure, so it is unit-testable without a server.

[Actions and observations](../../README.md#actions-and-observations)

## sample_goal

```python
def sample_goal(rng=None):
```

Returns a fresh goal: a Dirichlet(1, ..., 1) draw over `GOAL_AXES`, using the standard library's gamma generator.

[PBT](../../README.md#pbt)

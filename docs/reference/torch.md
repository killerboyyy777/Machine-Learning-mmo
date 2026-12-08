# torch_agents

The PyTorch agent and distributed training. [Agents](../../README.md#agents) explains where the DQN fits, and [Checkpoints](../../README.md#checkpoints) explains what it saves.

```python
import torch_agents
```

These entries need the training requirements (`pip install -r requirements-train.txt`).

## DQN

```python
class DQN(nn.Module):
```

An MLP with a shared trunk and five output heads: the Q head and the auxiliary gold, loot, market, and quest prediction heads. `forward(x)` returns the head outputs, and `get_q(x)` returns the Q values alone.

[Agents](../../README.md#agents)

## DistributedConfig

```python
class DistributedConfig:
```

The rank configuration read from torchrun's environment. `is_distributed()` is true for an enabled multi-rank run, and `is_primary()` is true on rank 0.

[Checkpoints](../../README.md#checkpoints)

## DistributedContext

```python
class DistributedContext:
```

Binds rank configuration to the collective backend. It scopes character names per rank, splits the step budget, averages gradients, averages RND statistics at the final checkpoint, and keeps checkpoint writes on rank 0. `barrier()` and `close()` manage the process group.

[Checkpoints](../../README.md#checkpoints)

## TorchDQNAgent

```python
class TorchDQNAgent:
```

A DQN agent with auxiliary gold, loot, market, and quest prediction heads.

- `act(features, epsilon=None, mask=None)` picks an action.
- `store(transition)` adds one transition to replay.
- `learn()` samples a minibatch and performs one update.
- `train(total_steps, save_every=500)` runs the loop.
- `save_weights(path=None)` and `load_weights(path=None)` persist it.
- `set_goal(goal=None)` adopts a goal from env info.
- `rnd_bonus(features)` and `update_rnd(states)` drive the curiosity module.
- `reset_env(env)` reconnects with logged backoff.

[Agents](../../README.md#agents)

## build_context

```python
def build_context(config=None, process_group=None):
```

Creates a [`DistributedContext`](#distributedcontext). Only an enabled multi-rank config opens torch distributed, so a plain launch stays single-process.

[Checkpoints](../../README.md#checkpoints)

## evaluate

```python
def evaluate(checkpoint, policy, url, seeds, steps, reward_mode, tag="", reward_formula=None, run_id=None, her=False):
```

Evaluates a checkpoint on fixed seeds and returns the per-seed scores and the comparison block. `policy` is `torch` or `linear`, and `her` marks a goal-conditioned checkpoint.

[Checkpoints](../../README.md#checkpoints)

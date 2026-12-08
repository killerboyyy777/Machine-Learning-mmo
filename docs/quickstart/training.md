# Train agents with the ML stack

End result: a linear agent trained against a local server, and a four-bot farm running beside it.

## What it assumes

- A server running on `ws://localhost:8765`. See [Run the game server](server.md).
- The server dependencies installed (`pip install -r requirements.txt`).

## Steps

1. Start the server in one terminal:

   ```bash
   python src/server.py
   ```

2. Train one linear agent in another terminal:

   ```bash
   python src/ml/ml_client.py --steps 2000
   ```

   The agent connects as `MLAgent`, explores with epsilon-greedy, and saves its weights every 100 steps by default.

3. Or run a farm of four scripted bots:

   ```bash
   python src/ml/ml_botfarm.py --bots 4
   ```

   Add `--scripted mixed` to run the behavior-tree baselines instead of training.

4. For the PyTorch DQN agent, install the training requirements and run the torch farm:

   ```bash
   pip install -r requirements-train.txt
   python src/torch_agents/torch_farm.py --agents 4 --steps 5000
   ```

## The complete result

```bash
python src/server.py
# in another terminal
python src/ml/ml_client.py --steps 2000
# or
python src/ml/ml_botfarm.py --bots 4
```

Both trainers write a run record unless `--no-run-record` is passed, so the Runs tab of the dashboard lists them.

## What next

- [Actions and observations](../../README.md#actions-and-observations) explains what the agent sees and sends.
- [Agents](../../README.md#agents) explains the four agent types.
- [Checkpoints](../../README.md#checkpoints) explains what a saved policy carries.
- [Train with a reward formula](../guides/train-with-a-reward-formula.md) covers custom reward shaping.

"""
A simple machine-learning client for the text MMO: an online linear
Q-learning agent that connects through ml_env.TextMMOEnv and learns from
experience, using the server's own score as its reward signal.

This deliberately uses the simplest thing that qualifies as "learning"
(a linear function approximator, trained with plain Python lists -- no
numpy/torch/gym dependency) rather than a full deep-RL stack, so the whole
pipeline is easy to read top to bottom. Once you've confirmed it works,
swapping LinearQAgent for a small PyTorch MLP is a drop-in change: it only
needs to expose the same act()/update() shape.

Run:
    python3 src/server.py                       # in one terminal
    python3 ml_client.py                    # in another
    python3 ml_client.py --name MLAgent --steps 5000   # longer run, same character

Weights persist to ml_weights.json (loaded automatically if present), so
repeated runs keep improving the same policy rather than starting over.
By default this trains one persistent character continually (same name
every run) rather than resetting each "episode" -- see README.md's
"Episodic vs. continual training" note for why that fits this game better.
"""

import argparse
import asyncio
import contextlib
import json
import math
import os
import random

try:
    from .ml_env import ACTIONS, N_ACTIONS, OBS_SIZE, TextMMOEnv, flatten_obs
    from .root_paths import data_dir
    from .runlog import seed_everything, start_run
    from .versioning import (
        CHECKPOINT_FORMAT_VERSION,
        checkpoint_version,
        version_notes,
    )
except ImportError:
    # Running as a script (python src/ml/ml_client.py) or imported as a
    # top-level module (tests/test_persistence.py): no parent package.
    from ml_env import ACTIONS, N_ACTIONS, OBS_SIZE, TextMMOEnv, flatten_obs
    from root_paths import data_dir
    from runlog import seed_everything, start_run
    from versioning import (
        CHECKPOINT_FORMAT_VERSION,
        checkpoint_version,
        version_notes,
    )

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
WEIGHTS_FILE = os.path.join(data_dir(), "ml_weights.json")
# training_steps only feeds epsilon decay. Above 2**53 an int stops being
# exact as a float, and far above it the division overflows (#2046).
MAX_TRAINING_STEPS = 2**53


class LinearQAgent:
    """Q(s, a) = weights[a] . features(s) + bias[a], trained online with
    the standard Q-learning TD update:

        target    = reward + gamma * max_a' Q(next_state, a')
        td_error  = target - Q(state, action)
        weights[action] += alpha * td_error * features

    One weight vector per action. No matrix library needed -- everything
    here is plain Python lists and a couple of loops, which is enough for
    an OBS_SIZE-dimensional observation and an N_ACTIONS-action space
    (both imported from ml_env, so this agent tracks env changes).
    """

    def __init__(self, obs_size, n_actions, alpha=0.05, gamma=0.9):
        self.obs_size = obs_size
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.weights = [[0.0] * obs_size for _ in range(n_actions)]
        self.bias = [0.0] * n_actions
        self.training_steps = 0
        self.ckpt_version = None  # version dict of the loaded checkpoint

    def q_values(self, features):
        return [
            sum(w * f for w, f in zip(self.weights[a], features, strict=False))
            + self.bias[a]
            for a in range(self.n_actions)
        ]

    def act(self, features, epsilon, mask=None):
        """Epsilon-greedy over valid actions only: explore randomly among
        valid actions with probability epsilon, otherwise take the best
        valid action. Invalid actions (mask 0) are never picked, so agents
        stop wasting steps on guaranteed-error commands."""
        valid = [a for a in range(self.n_actions) if mask is None or mask[a]]
        if not valid:
            valid = list(range(self.n_actions))
        if random.random() < epsilon:
            return random.choice(valid)
        qs = self.q_values(features)
        return max(valid, key=lambda a: qs[a])

    def update(self, features, action, reward, next_features, done, mask=None):
        # Bootstrap from valid actions only, like act(): maxing over
        # mask-invalid actions inflates targets with unreachable Q (#378).
        valid = [a for a in range(self.n_actions) if mask is None or mask[a]]
        if not valid:
            valid = list(range(self.n_actions))
        nq = self.q_values(next_features)
        next_q = 0.0 if done else max(nq[a] for a in valid)
        target = reward + self.gamma * next_q
        current = self.q_values(features)[action]
        td_error = target - current
        for i in range(self.obs_size):
            self.weights[action][i] += self.alpha * td_error * features[i]
        self.bias[action] += self.alpha * td_error
        return td_error

    def save(self, path):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(
                {
                    "weights": self.weights,
                    "bias": self.bias,
                    "training_steps": self.training_steps,
                    "format_version": CHECKPOINT_FORMAT_VERSION,
                    "obs_size": self.obs_size,
                    "n_actions": self.n_actions,
                    "version": checkpoint_version(
                        self.obs_size, self.n_actions, root=_ROOT
                    ),
                },
                f,
            )
        os.replace(tmp, path)

    def load(self, path):
        if not os.path.exists(path):
            return False
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError, RecursionError) as exc:
            print(f"Warning: {path} is unreadable or invalid ({exc}); starting fresh.")
            return False

        def finite_number(value):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
            try:
                return math.isfinite(float(value))
            except (OverflowError, ValueError):
                return False

        # A payload without format_version is format 1, like the torch
        # checkpoint loader; an older format is not read as current.
        format_version = data.get("format_version", 1) if isinstance(data, dict) else 1
        if (
            isinstance(format_version, bool)
            or not isinstance(format_version, int)
            or format_version != CHECKPOINT_FORMAT_VERSION
        ):
            print(
                f"Warning: {path} has format_version {format_version!r}; this "
                f"build reads {CHECKPOINT_FORMAT_VERSION}, starting fresh."
            )
            return False

        weights = data.get("weights") if isinstance(data, dict) else None
        bias = data.get("bias") if isinstance(data, dict) else None
        steps = data.get("training_steps", 0) if isinstance(data, dict) else None
        version = data.get("version") if isinstance(data, dict) else None
        valid = (
            isinstance(data, dict)
            and isinstance(weights, list)
            and len(weights) == self.n_actions
            and all(
                isinstance(row, list)
                and len(row) == self.obs_size
                and all(finite_number(value) for value in row)
                for row in weights
            )
            and isinstance(bias, list)
            and len(bias) == self.n_actions
            and all(finite_number(value) for value in bias)
            and isinstance(steps, int)
            and not isinstance(steps, bool)
            and 0 <= steps <= MAX_TRAINING_STEPS
            and (version is None or isinstance(version, dict))
        )
        if not valid:
            print(
                f"Warning: {path} doesn't match the checkpoint schema, starting fresh."
            )
            return False

        self.weights = weights
        self.bias = bias
        self.training_steps = steps
        self.ckpt_version = version
        notes = version_notes(self.ckpt_version, self.obs_size, self.n_actions)
        if notes:
            print(f"Checkpoint {path} version notes: " + "; ".join(notes))
        return True


async def train(
    name,
    url,
    total_steps,
    save_every,
    epsilon_start,
    epsilon_end,
    epsilon_decay_steps,
    run=None,
):
    agent = LinearQAgent(OBS_SIZE, N_ACTIONS)
    if agent.load(WEIGHTS_FILE):
        print(f"Loaded existing weights from {WEIGHTS_FILE}")
    else:
        print("Starting from fresh (zeroed) weights")
    # --steps is per invocation but training_steps is the character's lifetime
    # count and survives a resume, so the run log reports both (#65).
    base_steps = agent.training_steps

    env = TextMMOEnv(name, url=url)
    try:
        obs = await env.reset()
        features = flatten_obs(obs)

        total_reward = 0.0
        recent_rewards = []
        action_counts = [0] * N_ACTIONS

        for _ in range(total_steps):
            agent.training_steps += 1
            progress = min(1.0, agent.training_steps / epsilon_decay_steps)
            epsilon = epsilon_start + (epsilon_end - epsilon_start) * progress

            action = agent.act(features, epsilon, env.valid_action_mask())
            action_counts[action] += 1
            next_obs, reward, done, info = await env.step(action)
            next_features = flatten_obs(next_obs)

            agent.update(
                features, action, reward, next_features, done, env.valid_action_mask()
            )

            total_reward += reward
            recent_rewards.append(reward)
            if len(recent_rewards) > 200:
                recent_rewards.pop(0)

            features, obs = next_features, next_obs

            if agent.training_steps % 50 == 0:
                avg_recent = sum(recent_rewards) / len(recent_rewards)
                print(
                    f"step {agent.training_steps:>6}  eps={epsilon:.3f}  score={obs['score_raw']:.2f}  "
                    f"avg_reward(last {len(recent_rewards)})={avg_recent:+.4f}  "
                    f"room={obs['room_id']}"
                )
                if run is not None:
                    # Same cadence as the print above, so the run log and stdout
                    # never disagree about how far the run got (#65).  steps is
                    # this run's work; total_steps matches the printed counter.
                    run.record(
                        steps=agent.training_steps - base_steps,
                        total_steps=agent.training_steps,
                        score=obs["score_raw"],
                        avg_reward=avg_recent,
                        epsilon=epsilon,
                    )

            if agent.training_steps % save_every == 0:
                agent.save(WEIGHTS_FILE)

            if done:
                obs = await env.reset()
                features = flatten_obs(obs)

        agent.save(WEIGHTS_FILE)
        print(f"\nTraining finished after {total_steps} steps.")
        print(
            f"Final score: {obs['score_raw']:.2f}   Total reward accumulated: {total_reward:.2f}"
        )
        print(
            "Action usage:", {ACTIONS[i]: c for i, c in enumerate(action_counts) if c}
        )
        print(
            f"Weights saved to {WEIGHTS_FILE} -- rerun with the same --name to keep training this character."
        )
        if run is not None:
            run.finish(
                steps=agent.training_steps - base_steps,
                total_steps=agent.training_steps,
                score=obs["score_raw"],
                total_reward=total_reward,
            )
    finally:
        await env.close()


def main():
    parser = argparse.ArgumentParser(
        description="Simple linear Q-learning client for the text MMO."
    )
    parser.add_argument(
        "--name",
        default="MLAgent",
        help="Character name. Reuse the same name across runs to keep training "
        "one persistent character (recommended) rather than starting fresh each time.",
    )
    parser.add_argument("--url", default="ws://localhost:8765")
    parser.add_argument(
        "--steps", type=int, default=2000, help="Total training steps this run"
    )
    parser.add_argument(
        "--save-every", type=int, default=100, help="Checkpoint weights every N steps"
    )
    parser.add_argument(
        "--epsilon-start", type=float, default=1.0, help="Starting exploration rate"
    )
    parser.add_argument(
        "--epsilon-end", type=float, default=0.05, help="Final exploration rate"
    )
    parser.add_argument(
        "--epsilon-decay-steps",
        type=int,
        default=1500,
        help="Steps over which epsilon decays from start to end",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed, recorded in the run record so two runs are comparable (#65)",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="run-record index directory (default <repo>/runs)",
    )
    parser.add_argument(
        "--no-run-record",
        dest="run_record",
        action="store_false",
        default=True,
        help="do not write a run record to the dashboard index (#65)",
    )
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be >= 0")
    if args.save_every < 1:
        parser.error("--save-every must be >= 1")
    if args.epsilon_decay_steps < 1:
        parser.error("--epsilon-decay-steps must be >= 1")
    if not 0 <= args.epsilon_start <= 1 or not 0 <= args.epsilon_end <= 1:
        parser.error("--epsilon-start and --epsilon-end must be in [0, 1]")

    # Seeding is independent of the run record: --seed must work even with
    # --no-run-record, and it has to land before the first random action.
    seed_everything(args.seed)
    run = None
    if args.run_record:
        run = start_run(
            "ml_client",
            root=args.runs_dir or None,
            label=args.name,
            seed=args.seed,
            hparams=vars(args),
            checkpoint=WEIGHTS_FILE,
        )
        print(f"[ml-client] run record: {run.run_id}")

    # A crash must close the run record as failed, not leave it "running".
    run_scope = run if run is not None else contextlib.nullcontext()
    with run_scope:
        asyncio.run(
            train(
                args.name,
                args.url,
                args.steps,
                args.save_every,
                args.epsilon_start,
                args.epsilon_end,
                args.epsilon_decay_steps,
                run=run,
            )
        )


if __name__ == "__main__":
    main()

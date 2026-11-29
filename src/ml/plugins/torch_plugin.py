"""DQN agent plugin (moved from ml/conductor/runners.py).

Torch stays a lazy import so the plugin package (and discovery) works
without it; instantiating this plugin without torch raises a clear error.
"""

import threading

from . import AgentPlugin, register

try:
    from ..ml_env import GOAL_AXES, flatten_obs
except ImportError:
    from ml_env import GOAL_AXES, flatten_obs

from torch_agents.gcrl import goal_vector, has_positive_goal, sample_goal

GOAL_DIM = len(GOAL_AXES)


@register
class TorchPlugin(AgentPlugin):
    """Epsilon-greedy DQN checkpoint."""

    name = "torch"
    agent_type = "torch"

    @classmethod
    def config_schema(cls):
        return {
            "checkpoint": {
                "type": str,
                "default": None,
                "help": "weights file (fresh network if unset)",
            },
            "epsilon": {"type": float, "default": 0.0, "help": "exploration rate"},
            "learn_every": {
                "type": int,
                "default": 4,
                "help": "shared env steps between DQN learn() calls",
            },
            "her": {
                "type": bool,
                "default": False,
                "help": "goal-conditioned Q learning with hindsight replay (#39)",
            },
        }

    def __init__(self, **config):
        super().__init__(**config)
        # One plugin instance is shared by the agents assigned to a slot.
        # Keep the throttle on that instance so independent slots do not
        # advance each other's cadence or starve one another of learning.
        self._shared_learn_steps = 0
        self._achieved = {}
        self._episodes = {}
        self._step_context = None
        # The policy runs on the slot's worker thread while learn() runs on
        # the event loop. Both touch the same agent, so guard model access and
        # shared HER state here. The lock is per plugin, so slots stay
        # independent.
        self._lock = threading.RLock()
        try:
            from torch_agents.dqn_agent import TorchDQNAgent
        except ImportError as e:
            raise ImportError(f"torch plugin needs torch + torch_agents: {e}")
        self._agent = (
            TorchDQNAgent(her=True) if getattr(self, "her", False) else TorchDQNAgent()
        )
        if self.checkpoint and not self._agent.load_weights(self.checkpoint):
            raise RuntimeError(
                f"refused checkpoint {self.checkpoint} with "
                f"her={bool(getattr(self, 'her', False))}; "
                "starting with random weights is not allowed"
            )

    def reset_episode(self, env):
        """Drop per-episode HER state and draw a fresh goal for the new life.

        Timeouts and connection loss end an episode without a done step, so
        the reset path cannot rely on learn() seeing done=True.
        """
        with self._lock:
            key = id(env)
            state = self._episodes.get(key) or {"episode": 0, "step": 0, "id": ""}
            state["episode"] += 1
            state["step"] = 0
            state["id"] = f"{key}:{state['episode']}"
            self._episodes[key] = state
            self._achieved[key] = [0.0] * GOAL_DIM
            if getattr(self, "her", False):
                goal = sample_goal()
                env.goal = goal
                self._agent.set_goal(goal)

    def retire_env(self, env):
        """Release the per-env HER state when an agent env is retired."""
        with self._lock:
            key = id(env)
            self._episodes.pop(key, None)
            self._achieved.pop(key, None)
            if self._step_context is not None and self._step_context[0] is env:
                self._step_context = None

    def _wrap_env(self, env):
        original_step = env.step
        original_reset = getattr(env, "reset", None)
        original_close = getattr(env, "close", None)

        async def step(action):
            result = await original_step(action)
            self._step_context = (env, result[3])
            return result

        env.step = step
        if original_reset is not None:

            async def reset(*args, **kwargs):
                result = await original_reset(*args, **kwargs)
                self.reset_episode(env)
                return result

            env.reset = reset
        if original_close is not None:

            async def close(*args, **kwargs):
                result = await original_close(*args, **kwargs)
                self.retire_env(env)
                return result

            env.close = close
        env._gcrl_wrapped = True
        self.reset_episode(env)

    def make_policy(self):
        if not getattr(self, "her", False):
            return super().make_policy()

        def policy(obs, agent_id, mask=None, env=None):
            with self._lock:
                if env is not None:
                    goal = getattr(env, "goal", None)
                    if has_positive_goal(goal_vector(goal)):
                        self._agent.set_goal(goal)
                    # The supervisor's learn hook does not carry step info,
                    # so capture it here for the reward vector HER needs.
                    if not getattr(env, "_gcrl_wrapped", False):
                        self._wrap_env(env)
                return self._agent.act(flatten_obs(obs), self.epsilon, mask)

        return policy

    def act(self, obs, agent_id, mask=None):
        with self._lock:
            return self._agent.act(flatten_obs(obs), self.epsilon, mask)

    def learn(self, prev_obs, action, reward, next_obs, done, next_mask=None):
        """Store every transition; learn every K shared slot steps."""
        with self._lock:
            transition = {
                "state": flatten_obs(prev_obs),
                "action": action,
                "reward": reward,
                "next_state": flatten_obs(next_obs),
                "done": done,
            }
            # Omit, not None: replay defaults a missing mask to all-valid, but
            # a None value cannot become a tensor in the DQN batch conversion.
            if next_mask is not None:
                transition["next_mask"] = next_mask
            if getattr(self, "her", False):
                from torch_agents.gcrl import add_vectors, flows_vector, sparse_reward

                context = self._step_context
                env, info = context if context else (None, None)
                key = id(env)
                state = self._episodes.get(key) or {
                    "episode": 0,
                    "step": 0,
                    "id": f"{key}:0",
                }
                achieved = self._achieved.get(key) or [0.0] * GOAL_DIM
                goal = goal_vector(getattr(env, "goal", None))
                if not has_positive_goal(goal):
                    goal = self._agent.goal
                if info is not None:
                    achieved = add_vectors(
                        achieved, flows_vector(info.get("reward_vector"))
                    )
                    info_goal = goal_vector(info.get("goal"))
                    if has_positive_goal(info_goal):
                        goal = info_goal
                    transition["reward"] = sparse_reward(achieved, goal)
                transition.update(
                    goal=list(goal),
                    achieved=list(self._achieved.get(key) or [0.0] * GOAL_DIM),
                    next_achieved=list(achieved),
                    score_reward=reward,
                    episode=state["id"],
                    step=state["step"],
                )
                self._achieved[key] = achieved
                state["step"] += 1
                self._episodes[key] = state
                if done and env is not None:
                    self.reset_episode(env)
            self._agent.store(transition)
            self._shared_learn_steps += 1
            if self._shared_learn_steps % max(1, self.learn_every) == 0:
                self._agent.learn()

    def save(self, path):
        with self._lock:
            self._agent.save_weights(path)
        return True

    def load(self, path):
        with self._lock:
            return bool(self._agent.load_weights(path))

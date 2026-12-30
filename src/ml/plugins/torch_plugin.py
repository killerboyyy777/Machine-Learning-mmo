"""DQN agent plugin (moved from ml/conductor/runners.py).

Torch stays a lazy import so the plugin package (and discovery) works
without it; instantiating this plugin without torch raises a clear error.
"""

import asyncio
import sys
import threading
import time
from contextlib import contextmanager

from . import PLUGIN_API_VERSION, AgentPlugin, register

try:
    from ..ml_env import GOAL_AXES, flatten_obs
except ImportError:
    from ml_env import GOAL_AXES, flatten_obs

from torch_agents.gcrl import GROUP_AXES, goal_vector, has_positive_goal, sample_goal
from torch_agents.shaping import TransitionShaper

GOAL_DIM = len(GOAL_AXES)
# The supervisor's default per-agent step budget. Without an explicit decay
# horizon the plugin fits #2414's epsilon schedule to this slot length.
_DEFAULT_SLOT_STEPS = 2000
# The policy worker may hold the lock until its timeout abandons the call.
# Event-loop callers must never wait on that worker: a wedged act would
# otherwise block learn, close and the whole conductor.
_LOCK_BUDGET_S = 0.05
# A reset must not be lost because a policy step took longer than the
# event-loop budget: it retries while yielding for this long, then falls
# back to the next boundary. A wedged worker is still never waited on
# forever.
_RESET_RETRY_S = 2.0
_RESET_RETRY_DELAY_S = 0.01


class PluginBusy(RuntimeError):
    """The shared agent lock is held past the event-loop budget."""

    def __init__(self, operation):
        super().__init__(
            f"{operation} skipped: shared torch agent lock held by a policy "
            f"worker for more than {_LOCK_BUDGET_S}s"
        )


@register
class TorchPlugin(AgentPlugin):
    """Epsilon-greedy DQN checkpoint."""

    name = "torch"
    agent_type = "torch"
    api_version = PLUGIN_API_VERSION

    @classmethod
    def config_schema(cls):
        return {
            "checkpoint": {
                "type": str,
                "default": None,
                "help": "weights file (fresh network if unset)",
            },
            "epsilon": {
                "type": float,
                "default": None,
                "help": "fixed exploration rate; unset uses the DQN schedule",
            },
            "epsilon_decay_steps": {
                "type": int,
                "default": None,
                "help": "steps from epsilon_start to epsilon_end; unset fits "
                "the slot's step budget",
            },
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
            "her_social": {
                "type": bool,
                "default": False,
                "help": "include social HER goals when her is on; needs a party",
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
        self._shapers = {}
        self._step_context = None
        # The policy runs on the slot's worker thread while learn() runs on
        # the event loop. Both touch the same agent, so guard model access and
        # shared HER state here. The lock is per plugin, so slots stay
        # independent.
        self._lock = threading.RLock()
        self._busy_warned = False
        try:
            from torch_agents.dqn_agent import TorchDQNAgent
        except ImportError as e:
            raise ImportError(f"torch plugin needs torch + torch_agents: {e}") from e
        dqn_mod = sys.modules.get("torch_agents.dqn_agent")
        decay = getattr(self, "epsilon_decay_steps", None)
        if decay is None:
            for_steps = getattr(dqn_mod, "epsilon_decay_for_steps", None)
            if for_steps is not None:
                decay = for_steps(_DEFAULT_SLOT_STEPS)
        if decay is not None and decay < 1:
            raise ValueError(f"bad config epsilon_decay_steps={decay!r}: must be >= 1")
        agent_kwargs = {}
        if decay is not None:
            agent_kwargs["epsilon_decay_steps"] = decay
        if getattr(self, "her", False):
            agent_kwargs["her"] = True
            agent_kwargs["her_social"] = bool(getattr(self, "her_social", False))
        self._agent = TorchDQNAgent(**agent_kwargs)
        if self.checkpoint and not self._agent.load_weights(self.checkpoint):
            raise RuntimeError(
                f"refused checkpoint {self.checkpoint} with "
                f"her={bool(getattr(self, 'her', False))}; "
                "starting with random weights is not allowed"
            )

    @contextmanager
    def _held(self, operation, bounded=True, timeout=_LOCK_BUDGET_S):
        """Hold the agent lock, with a budget for event-loop callers.

        Policy calls run on the slot worker and keep their unbounded wait:
        the supervisor's policy timeout already bounds that path. Every
        caller on the event loop gets a short budget so a stuck worker can
        never freeze the loop. A caller that polls passes timeout=0.
        """
        if bounded:
            acquired = self._lock.acquire(timeout=timeout)
        else:
            self._lock.acquire()
            acquired = True
        if not acquired:
            reason = str(PluginBusy(operation))
            if not getattr(self, "_busy_warned", False):
                print(f"[torch plugin] {reason}", flush=True)
                self._busy_warned = True
            raise PluginBusy(operation)
        self._busy_warned = False
        try:
            yield
        finally:
            self._lock.release()

    def reset_episode(self, env, timeout=_LOCK_BUDGET_S):
        """Drop per-episode HER state and draw a fresh goal for the new life.

        Timeouts and connection loss end an episode without a done step, so
        the reset path cannot rely on learn() seeing done=True.
        """
        with self._held("reset_episode", timeout=timeout):
            key = id(env)
            state = self._episodes.get(key) or {"episode": 0, "step": 0, "id": ""}
            state["episode"] += 1
            state["step"] = 0
            state["id"] = f"{key}:{state['episode']}"
            self._episodes[key] = state
            self._achieved[key] = [0.0] * GOAL_DIM
            # A new episode re-seeds the shaper from its first observation;
            # keeping the last episode's gold, inventory and orders would
            # shape the first transition against a stale context (#1982).
            self._shapers.pop(key, None)
            if getattr(self, "her", False):
                axes = GROUP_AXES if getattr(self, "her_social", False) else None
                goal = sample_goal(axes=axes)
                env.goal = goal
                self._agent.set_goal(goal)

    def retire_env(self, env):
        """Release the per-env HER state when an agent env is retired."""
        with self._held("retire_env"):
            key = id(env)
            self._episodes.pop(key, None)
            self._achieved.pop(key, None)
            self._shapers.pop(key, None)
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
                deadline = time.monotonic() + _RESET_RETRY_S
                while True:
                    try:
                        # A non-blocking probe: the retry loop must keep the
                        # event loop free between attempts.
                        self.reset_episode(env, timeout=0)
                        break
                    except PluginBusy:
                        # A learn() holding the lock past its budget is not a
                        # reason to kill the agent, but the new episode must
                        # not inherit the old HER id, goal or shaper (#2044).
                        # A wedged worker still gets a bounded wait, and a
                        # done boundary retries the drop later.
                        if time.monotonic() >= deadline:
                            break
                        await asyncio.sleep(_RESET_RETRY_DELAY_S)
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
        def policy(obs, agent_id, mask=None, env=None):
            with self._held("policy", bounded=False):
                # Step info is the shaper's input and reaches the plugin only
                # through the wrapped env, so wrap on every slot, HER or not
                # (#1982). Wrapping under the policy lock keeps reset_episode
                # from racing learn's bounded acquire.
                if env is not None and not getattr(env, "_gcrl_wrapped", False):
                    self._wrap_env(env)
                if env is not None and getattr(self, "her", False):
                    goal = getattr(env, "goal", None)
                    if has_positive_goal(goal_vector(goal)):
                        self._agent.set_goal(goal)
                return self._agent.act(flatten_obs(obs), self.epsilon, mask)

        return policy

    def act(self, obs, agent_id, mask=None):
        with self._held("act", bounded=False):
            return self._agent.act(flatten_obs(obs), self.epsilon, mask)

    def learn(self, prev_obs, action, reward, next_obs, done, next_mask=None):
        """Store every transition; learn every K shared slot steps."""
        with self._held("learn"):
            # The supervisor's learn hook carries no step info, so the
            # wrapped env is where the shaping targets come from.
            context = self._step_context
            env, info = context if context else (None, None)
            truncated = bool(info.get("truncated")) if isinstance(info, dict) else False
            terminal = bool(done) and not truncated
            transition = {
                "state": flatten_obs(prev_obs),
                "action": action,
                "reward": reward,
                "next_state": flatten_obs(next_obs),
                "done": terminal,
                "truncated": truncated,
            }
            # Omit, not None: replay defaults a missing mask to all-valid, but
            # a None value cannot become a tensor in the DQN batch conversion.
            if next_mask is not None:
                transition["next_mask"] = next_mask
            key = id(env)
            if info is not None:
                shaper = self._shapers.get(key)
                if shaper is None:
                    shaper = TransitionShaper()
                    shaper.reset(prev_obs)
                    self._shapers[key] = shaper
                targets = shaper.shape(
                    self._agent, next_obs, flatten_obs(next_obs), info
                )
                transition.update(
                    gold_delta=targets.gold_delta,
                    loot_delta=targets.loot_delta,
                    market_pnl=targets.market_pnl,
                    quest_reward=targets.quest_reward,
                    quest_intrinsic=targets.quest_intrinsic,
                    rnd_bonus=targets.rnd_bonus,
                )
            if getattr(self, "her", False):
                from torch_agents.gcrl import add_vectors, flows_vector, sparse_reward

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
            # Drives the epsilon and RND schedules and the saved step count,
            # so a plugin run must advance it like the farm and standalone
            # loops do (#1821). Best-effort for duck-typed backends.
            self._agent.t_step = getattr(self._agent, "t_step", 0) + 1

    def save(self, path):
        with self._held("save"):
            self._agent.save_weights(path)
        return True

    def load(self, path):
        with self._held("load"):
            return bool(self._agent.load_weights(path))

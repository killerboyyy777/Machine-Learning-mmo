"""Regressions for TorchPlugin slots, checkpoint loading and HER state."""

import asyncio
import os
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

from ml.conductor.supervisor import AgentTask  # noqa: E402
from ml.plugins import torch_plugin  # noqa: E402


class _FakeDQNAgent:
    load_ok = True
    # The shaper's slice of the TorchDQNAgent interface.
    intrinsic_accept = 0.1
    intrinsic_progress = 0.2

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.goal = []
        self.goal_sets = []
        self.stored = []
        self.learn_calls = 0
        self.t_step = 0
        self.load_paths = []

    def set_goal(self, goal=None):
        self.goal_sets.append(goal)
        if goal:
            self.goal = list(goal)

    def act(self, features, epsilon, mask=None):
        return 0

    def store(self, transition):
        self.stored.append(transition)

    def learn(self):
        self.learn_calls += 1

    def _rnd_weight(self):
        return 0.0

    def rnd_bonus(self, features):
        return 0.0

    def load_weights(self, path):
        self.load_paths.append(path)
        return self.load_ok

    def save_weights(self, path):
        pass


def _decay_for_steps(steps):
    return min(int(steps), 50000) if steps and steps > 0 else 50000


def _fake_module(agent_cls=_FakeDQNAgent):
    fake = ModuleType("torch_agents.dqn_agent")
    fake.TorchDQNAgent = agent_cls
    fake.epsilon_decay_for_steps = _decay_for_steps
    return fake


def test_independent_slot_cadences():
    # The offline test job does not install torch. Stub only the DQN backend;
    # the plugin's scheduling and transition forwarding remain real.
    # Reset the old class counter too, so this regression is deterministic
    # against the buggy implementation and does not depend on test order.
    torch_plugin.TorchPlugin._shared_learn_steps = 0

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module()}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            first = torch_plugin.TorchPlugin(learn_every=2)
            second = torch_plugin.TorchPlugin(learn_every=2)
            assert first._lock is not second._lock
            for _ in range(2):
                first.learn({}, 0, 0.0, {}, False)
                second.learn({}, 0, 0.0, {}, False)

    assert len(first._agent.stored) == 2
    assert len(second._agent.stored) == 2
    assert first._agent.learn_calls == 1, first._agent.learn_calls
    assert second._agent.learn_calls == 1, second._agent.learn_calls
    print("TORCH_PLUGIN_SLOT_CADENCE_OK")


def test_learn_advances_t_step():
    # #1821: the plugin path never advanced the lifetime counter, so the
    # epsilon/RND schedules froze and a checkpoint recorded training_steps 0.
    torch_plugin.TorchPlugin._shared_learn_steps = 0
    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module()}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin = torch_plugin.TorchPlugin(learn_every=1)
            for _ in range(3):
                plugin.learn({}, 0, 0.0, {}, False)
    assert plugin._agent.t_step == 3, plugin._agent.t_step
    print("TORCH_PLUGIN_T_STEP_OK")


def test_default_epsilon_uses_the_schedule():
    # #2409: epsilon=0.0 disabled the DQN schedule on the plugin path; unset
    # must mean the agent's own schedule, while an explicit value still wins.
    seen = []

    class Recording(_FakeDQNAgent):
        def act(self, features, epsilon, mask=None):
            seen.append(epsilon)
            return 0

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module(Recording)}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            torch_plugin.TorchPlugin().act({}, "a")
            torch_plugin.TorchPlugin(epsilon=0.2).act({}, "a")
    assert seen == [None, 0.2], seen
    print("TORCH_PLUGIN_EPSILON_SCHEDULE_OK")


def test_default_epsilon_decay_fits_slot_steps():
    # #2521: the plugin must pass the #2414 run-length horizon into the agent
    # instead of leaving it on TorchDQNAgent's 50k default.
    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module()}):
        default = torch_plugin.TorchPlugin()
        explicit = torch_plugin.TorchPlugin(epsilon_decay_steps=123)
    assert default._agent.kwargs["epsilon_decay_steps"] == 2000, default._agent.kwargs
    assert explicit._agent.kwargs["epsilon_decay_steps"] == 123, explicit._agent.kwargs
    print("TORCH_PLUGIN_DECAY_SCHEDULE_OK")


def test_checkpoint_refusal_fails_closed():
    class Refusing(_FakeDQNAgent):
        load_ok = False

    class Accepting(_FakeDQNAgent):
        load_ok = True

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module(Refusing)}):
        for her in (False, True):
            try:
                torch_plugin.TorchPlugin(her=her, checkpoint="missing.pt")
            except RuntimeError as exc:
                assert "missing.pt" in str(exc), exc
                assert f"her={her}" in str(exc), exc
            else:
                raise SystemExit("FAIL: plugin accepted a refused checkpoint")

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module(Accepting)}):
        plugin = torch_plugin.TorchPlugin(checkpoint="good.pt")
        assert plugin.load("good.pt") is True
        plugin._agent.load_ok = False
        assert plugin.load("bad.pt") is False
    print("TORCH_PLUGIN_CHECKPOINT_FAIL_CLOSED_OK")


def test_each_episode_gets_a_fresh_goal():
    goals = ({"w_score": 0.9}, {"w_gold": 0.8})

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module()}):
        with patch.object(torch_plugin, "sample_goal", side_effect=goals):
            plugin = torch_plugin.TorchPlugin(her=True)
            env = SimpleNamespace(goal=None)
            plugin.reset_episode(env)
            first = dict(env.goal)
            plugin.reset_episode(env)
            second = dict(env.goal)

    assert first == goals[0] and second == goals[1], (first, second)
    assert plugin._agent.goal_sets == [goals[0], goals[1]], plugin._agent.goal_sets
    print("TORCH_PLUGIN_FRESH_GOAL_OK")


def test_closing_envs_releases_per_env_state():
    class Env:
        def __init__(self):
            self.goal = {"w_score": 1.0}
            self.closed = 0

        async def reset(self):
            return {}

        async def step(self, action):
            return {}, 1.0, False, {"reward_vector": {"score": 1.0}}

        async def close(self):
            self.closed += 1

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module()}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin = torch_plugin.TorchPlugin(her=True)
            for _ in range(6):
                env = Env()
                policy = plugin.make_policy()
                policy({}, "a", None, env)
                asyncio.run(env.step(0))
                plugin.learn({}, 0, 1.0, {}, False)
                assert id(env) in plugin._episodes
                assert plugin._step_context is not None
                asyncio.run(env.close())
                assert env.closed == 1
                assert id(env) not in plugin._episodes
                assert id(env) not in plugin._achieved
                assert id(env) not in plugin._shapers
                assert plugin._step_context is None
    assert not plugin._episodes and not plugin._achieved and not plugin._shapers
    print("TORCH_PLUGIN_ENV_CLEANUP_OK")


def test_inference_and_learning_never_overlap():
    inference_entered = threading.Event()
    release_inference = threading.Event()
    counters_lock = threading.Lock()
    active = {"count": 0, "peak": 0}

    class OverlapAgent(_FakeDQNAgent):
        def act(self, features, epsilon, mask=None):
            with counters_lock:
                active["count"] += 1
                active["peak"] = max(active["peak"], active["count"])
            inference_entered.set()
            assert release_inference.wait(2.0), "inference was never released"
            with counters_lock:
                active["count"] -= 1
            return 0

        def learn(self):
            with counters_lock:
                active["count"] += 1
                active["peak"] = max(active["peak"], active["count"])
            with counters_lock:
                active["count"] -= 1

    class Env:
        async def reset(self):
            return {}

        async def step(self, action):
            await asyncio.sleep(0)
            return {}, 0.0, False, {}

    with patch.dict(
        sys.modules, {"torch_agents.dqn_agent": _fake_module(OverlapAgent)}
    ):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin = torch_plugin.TorchPlugin(her=True, learn_every=1)
            policy = plugin.make_policy()
            tasks = [
                AgentTask(name, Env(), policy, policy_timeout=5.0)
                for name in ("torch-a", "torch-b")
            ]
            tasks[1]._policy_executor = tasks[0].policy_executor()

            async def interleave():
                pending = asyncio.create_task(tasks[0]._call_policy(({}, "torch-a")))
                entered = await asyncio.to_thread(inference_entered.wait, 2.0)
                assert entered, "the policy never reached the worker thread"
                # The worker holds the shared lock until we release it, so
                # learn must be refused instead of racing a sleep deadline.
                try:
                    plugin.learn({}, 0, 0.0, {}, False)
                except torch_plugin.PluginBusy as exc:
                    assert "shared torch agent lock" in str(exc), exc
                else:
                    raise AssertionError("learn ran while inference held the lock")
                release_inference.set()
                await pending
                # With the lock free, the same learn call must go through.
                plugin.learn({}, 0, 0.0, {}, False)
                # A second agent shares the plugin and its policy worker.
                await tasks[1]._call_policy(({}, "torch-b"))

            asyncio.run(interleave())

    assert active["peak"] == 1, active
    print("TORCH_PLUGIN_NO_INFERENCE_LEARN_OVERLAP_OK")


def test_wedged_worker_does_not_block_event_loop():
    started = threading.Event()
    release = threading.Event()

    class WedgeAgent(_FakeDQNAgent):
        def act(self, features, epsilon, mask=None):
            started.set()
            release.wait(2.0)
            return 0

    class Env:
        async def reset(self):
            return {}

        async def step(self, action):
            await asyncio.sleep(0)
            return {}, 0.0, False, {}

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module(WedgeAgent)}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin = torch_plugin.TorchPlugin(her=True, learn_every=1)
            task = AgentTask("wedge", Env(), plugin.make_policy(), policy_timeout=0.1)

            async def interleave():
                ticks = {"count": 0}

                async def ticker():
                    for _ in range(30):
                        await asyncio.sleep(0.01)
                        ticks["count"] += 1

                pending = asyncio.create_task(task._call_policy(({}, "wedge")))
                seen = await asyncio.to_thread(started.wait, 2.0)
                assert seen, "the policy never reached the worker thread"
                ticking = asyncio.create_task(ticker())
                started_at = time.perf_counter()
                reasons = []
                for call in (
                    lambda: plugin.learn({}, 0, 0.0, {}, False),
                    lambda: plugin.save("wedge.pt"),
                    lambda: plugin.load("wedge.pt"),
                    lambda: plugin.retire_env(object()),
                ):
                    try:
                        call()
                    except torch_plugin.PluginBusy as exc:
                        reasons.append(str(exc))
                    else:
                        reasons.append("no refusal")
                elapsed = time.perf_counter() - started_at
                release.set()
                await asyncio.gather(pending, ticking, return_exceptions=True)
                return elapsed, ticks["count"], reasons

            elapsed, ticks, reasons = asyncio.run(interleave())

    assert elapsed < 1.0, elapsed
    assert ticks >= 10, ticks
    assert len(reasons) == 4, reasons
    assert all("shared torch agent lock" in reason for reason in reasons), reasons
    print("TORCH_PLUGIN_WEDGED_WORKER_BOUNDED_OK")


def test_act_waits_for_the_policy_lock():
    # act runs on the slot's policy worker, so it keeps the unbounded wait
    # while learn() on the event loop holds the lock (#1394).
    held = threading.Event()
    release = threading.Event()

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module()}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin = torch_plugin.TorchPlugin()

            def holder():
                with plugin._lock:
                    held.set()
                    release.wait(5.0)

            thread = threading.Thread(target=holder)
            thread.start()
            assert held.wait(2.0), "holder never took the lock"
            outcome = {}

            def call():
                try:
                    outcome["action"] = plugin.act({}, "a")
                except BaseException as exc:  # noqa: BLE001 - reported below
                    outcome["error"] = exc

            caller = threading.Thread(target=call)
            caller.start()
            # Bounded callers give up after 50 ms; act must still be waiting.
            caller.join(0.2)
            still_waiting = caller.is_alive()
            release.set()
            caller.join(2.0)
            thread.join(2.0)

    assert still_waiting, "act gave up on the lock instead of waiting"
    assert "error" not in outcome, outcome
    assert outcome["action"] == 0
    print("TORCH_PLUGIN_ACT_WAITS_OK")


def test_social_goal_opt_in():
    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module()}):
        default = torch_plugin.TorchPlugin(her=True)
        opted = torch_plugin.TorchPlugin(her=True, her_social=True)
        solo_env = SimpleNamespace(goal=None)
        group_env = SimpleNamespace(goal=None)
        default.reset_episode(solo_env)
        opted.reset_episode(group_env)

    assert solo_env.goal["w_social"] == 0.0, solo_env.goal
    assert group_env.goal["w_social"] > 0.0, group_env.goal
    assert default._agent.kwargs == {
        "her": True,
        "her_social": False,
        "epsilon_decay_steps": 2000,
    }
    assert opted._agent.kwargs == {
        "her": True,
        "her_social": True,
        "epsilon_decay_steps": 2000,
    }
    assert opted._agent.goal_sets[-1]["w_social"] > 0.0
    print("TORCH_PLUGIN_SOCIAL_GOAL_OPT_IN_OK")


def test_learn_stores_shaping_targets():
    # #1982: the plugin path must train the same objective as the farm.
    class Env:
        async def reset(self):
            return {"gold_raw": 100.0, "inv_names": []}

        async def step(self, action):
            await asyncio.sleep(0)
            return (
                {"gold_raw": 95.0, "inv_names": ["Healing Herb"]},
                1.0,
                False,
                {"quest": {"by_quest": {}}},
            )

        async def close(self):
            pass

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module()}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin = torch_plugin.TorchPlugin(learn_every=100)
            env = Env()
            policy = plugin.make_policy()
            asyncio.run(env.reset())
            policy({"gold_raw": 100.0, "inv_names": []}, "a", None, env)
            asyncio.run(env.step(0))
            plugin.learn(
                {"gold_raw": 100.0, "inv_names": []},
                0,
                1.0,
                {"gold_raw": 95.0, "inv_names": ["Healing Herb"]},
                False,
            )
    stored = plugin._agent.stored[0]
    assert stored["gold_delta"] == -5.0, stored
    assert stored["loot_delta"] > 0.0, stored
    for name in ("market_pnl", "quest_reward", "quest_intrinsic", "rnd_bonus"):
        assert name in stored, (name, stored)
    print("TORCH_PLUGIN_SHAPING_TARGETS_OK")


def test_busy_reset_retries_instead_of_reusing_state():
    """#2044: a busy lock at reset must not keep the previous episode state."""

    class Env:
        def __init__(self):
            self.goal = None

        async def reset(self):
            return {}

        async def step(self, action):
            return {}, 0.0, False, {}

        async def close(self):
            pass

    goals = ({"w_score": 0.5}, {"w_gold": 0.7})
    with patch.dict(sys.modules, {"torch_agents.dqn_agent": _fake_module()}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            with patch.object(torch_plugin, "sample_goal", side_effect=goals):
                plugin = torch_plugin.TorchPlugin(her=True)
                env = Env()
                policy = plugin.make_policy()
                policy({}, "a", None, env)
                plugin._shapers[id(env)] = object()
                episode = plugin._episodes[id(env)]["episode"]
                held = threading.Event()
                release = threading.Event()

                def holder():
                    with plugin._lock:
                        held.set()
                        release.wait(5.0)

                attempts = {"count": 0}
                probes = []
                real_reset = plugin.reset_episode

                def counting_reset(*args, **kwargs):
                    # Release the holder once the probe has retried twice, so
                    # the test ends on work done, not on a wall clock.
                    attempts["count"] += 1
                    probes.append(kwargs.get("timeout"))
                    if attempts["count"] >= 3:
                        release.set()
                    return real_reset(*args, **kwargs)

                plugin.reset_episode = counting_reset
                thread = threading.Thread(target=holder)
                thread.start()
                assert held.wait(2.0), "holder never took the lock"

                async def scenario():
                    ticks = {"count": 0}

                    async def tick():
                        while True:
                            ticks["count"] += 1
                            await asyncio.sleep(0.01)

                    ticker = asyncio.create_task(tick())
                    try:
                        await env.reset()
                    finally:
                        ticker.cancel()
                        await asyncio.gather(ticker, return_exceptions=True)
                    return ticks["count"]

                try:
                    # A loaded machine must not turn the holder's wake-up
                    # delay into a failure; the wait stays bounded.
                    with patch.object(torch_plugin, "_RESET_RETRY_S", 10.0):
                        ticks = asyncio.run(scenario())
                finally:
                    release.set()
                    thread.join(2.0)

                # Every retry is the non-blocking probe (timeout 0), and the
                # loop yields between attempts: the ticker runs meanwhile.
                assert attempts["count"] >= 3, attempts
                assert probes and all(timeout == 0 for timeout in probes), probes
                assert ticks >= 1, ticks

                state = plugin._episodes[id(env)]
                assert state["episode"] == episode + 1, state
                assert state["step"] == 0, state
                assert id(env) not in plugin._shapers
                assert env.goal == goals[1], env.goal
    print("TORCH_PLUGIN_BUSY_RESET_OK")


def main():
    test_independent_slot_cadences()
    test_learn_advances_t_step()
    test_default_epsilon_uses_the_schedule()
    test_default_epsilon_decay_fits_slot_steps()
    test_checkpoint_refusal_fails_closed()
    test_each_episode_gets_a_fresh_goal()
    test_closing_envs_releases_per_env_state()
    test_inference_and_learning_never_overlap()
    test_wedged_worker_does_not_block_event_loop()
    test_busy_reset_retries_instead_of_reusing_state()
    test_act_waits_for_the_policy_lock()
    test_social_goal_opt_in()
    test_learn_stores_shaping_targets()


if __name__ == "__main__":
    main()

"""Agent lifecycle tests (no live server needed).

Run from the repo root:  python tests/test_lifecycle.py

Covers the one lifecycle owner: explicit run states, the named launch spec,
the task table, policy workers, bounded teardown, and the conductor wiring.
"""

import asyncio
import os
import sys
import tempfile

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml.conductor import Conductor  # noqa: E402
from ml.conductor.lifecycle import (  # noqa: E402
    AgentLifecycle,
    LaunchSpec,
    RunState,
)


def test_run_state_machine():
    lc = AgentLifecycle()
    assert lc.state is RunState.STARTING
    assert not lc.running and not lc.paused and not lc.stopping and not lc.active
    assert lc.resume() is False  # not paused yet
    assert lc.start() is True
    assert lc.running and lc.active
    assert lc.pause() is True
    assert lc.paused and not lc.running and lc.active
    assert lc.pause() is False
    assert lc.resume() is True
    assert lc.running
    assert lc.stop("interrupted") is True
    assert lc.stopping and lc.stop_reason == "interrupted"
    assert lc.stop("again") is False and lc.stop_reason == "interrupted"
    assert lc.finish() is True
    assert lc.state is RunState.STOPPED
    assert lc.finish() is False
    # A finished run can start again, as the boolean could: the stop
    # request belongs to the run that ended.
    assert lc.start() is True
    assert lc.stop_reason is None
    print("LIFECYCLE_STATES_OK")


def test_launch_spec_is_named_and_tuple_compatible():
    env_factory = object()
    policy_fn = object()
    spec = LaunchSpec(env_factory=env_factory, policy_fn=policy_fn)
    assert spec.max_steps == 2000 and spec.step_timeout is None
    assert len(spec) == 10
    assert tuple(spec)[0] is env_factory
    first, second, *_rest = spec
    assert first is env_factory and second is policy_fn
    assert spec._fields[0] == "env_factory" and spec._fields[8] == "telemetry"
    assert spec._fields[9] == "fault_policy_fn"
    try:
        spec.max_steps = 1
    except AttributeError:
        pass
    else:
        raise AssertionError("LaunchSpec was writable")
    print("LAUNCH_SPEC_OK")


def test_task_table_is_owned():
    lc = AgentLifecycle()
    spec = LaunchSpec(env_factory=object(), policy_fn=object())
    task = object()
    lc.install("a", spec, task)
    assert lc.task("a") is task and lc.spec("a") is spec
    assert lc.owns("a", task) and not lc.owns("a", object())
    assert lc.pop_task("a") is task
    assert lc.task("a") is None and lc.spec("a") is spec
    lc.drop_specs(("a",))
    assert lc.spec("a") is None
    lc.install("b", spec, task)
    assert lc.take_all() == [task]
    assert not lc.tasks and not lc.specs
    print("TASK_TABLE_OK")


def test_policy_workers_are_shared_and_retired():
    lc = AgentLifecycle()

    class Task:
        def __init__(self, policy):
            self.policy_fn = policy
            self._policy_released = False
            self._own_executor = None

    def policy(obs, aid):
        return 0

    first, second = Task(policy), Task(policy)
    executor = lc.executor_for(policy)
    assert executor is not None
    assert lc.executor_for(policy) is executor
    assert lc.policy_users[policy] == 2
    lc.release_policy(first)
    assert lc.policy_users[policy] == 1
    assert lc.policy_executors[policy] is executor
    lc.release_policy(second)
    assert not lc.policy_users and not lc.policy_executors

    class OwnExecutor:
        closed = False

        def shutdown(self, wait=False):
            self.closed = True

    class Unhashable:
        __hash__ = None

        def __call__(self, obs, aid):
            return 0

    unhashable = Unhashable()
    own = Task(unhashable)
    own._own_executor = OwnExecutor()
    assert lc.executor_for(unhashable) is None
    lc.release_policy(own)
    assert own._own_executor.closed
    print("POLICY_WORKERS_OK")


def test_shutdown_is_bounded_and_releases_once():
    async def flow():
        lc = AgentLifecycle()

        class Env:
            closed = False

            async def close(self):
                self.closed = True

        class Task:
            def __init__(self, env):
                self.env = env
                self.task = None
                self.policy_fn = lambda obs, aid: 0
                self.learn_hook = None
                self._policy_released = False
                self._own_executor = None

            def cancel(self):
                if self.task and not self.task.done():
                    self.task.cancel()

            async def aclose(self):
                self.cancel()
                await self.env.close()

        released = []

        def release(task):
            if task._policy_released:
                return
            task._policy_released = True
            released.append(task)

        async def never():
            await asyncio.sleep(3600)

        env = Env()
        at = Task(env)
        at.task = asyncio.ensure_future(never())
        await asyncio.sleep(0)
        await lc.shutdown(at, release)
        assert env.closed and at.task.done()
        assert released == [at]
        await lc.shutdown(at, release)
        assert released == [at]
        await lc.shutdown(None, release)
        assert released == [at]

    asyncio.run(flow())
    print("SHUTDOWN_OK")


def test_conductor_shares_one_lifecycle_with_supervisor():
    cond = Conductor(tempfile.mkdtemp(), max_agents=1)
    assert cond.supervisor._lifecycle is cond.lifecycle
    assert cond.lifecycle.state is RunState.STARTING
    print("LIFECYCLE_WIRING_OK")


def test_conductor_run_state():
    async def flow():
        cond = Conductor(
            tempfile.mkdtemp(), max_agents=0, arrivals_per_minute=0, resume=False
        )
        assert cond._running is False
        assert cond.pause() is False  # nothing is running yet
        beats = []
        reap = cond.supervisor.reap

        async def counting(*args, **kwargs):
            beats.append(1)
            return await reap(*args, **kwargs)

        cond.supervisor.reap = counting
        run = asyncio.create_task(
            cond.run(duration_seconds=15, wave_size=1, wave_delay=0.01)
        )
        for _ in range(100):
            if cond.lifecycle.running:
                break
            await asyncio.sleep(0.02)
        assert cond.lifecycle.running
        assert cond.pause() is True
        assert cond.lifecycle.paused and cond._running is True
        await asyncio.sleep(0.3)
        held = len(beats)
        await asyncio.sleep(1.5)
        assert len(beats) == held, (len(beats), held)
        assert cond.resume() is True
        await asyncio.sleep(1.5)
        assert len(beats) > held
        assert cond.pause() is True
        assert cond.stop("test") is True
        await run
        assert cond.lifecycle.state is RunState.STOPPED
        assert cond.lifecycle.stop_reason == "test"
        assert cond._running is False
        status = cond.status()
        assert status["running"] is False
        assert status["state"] == "stopped"
        assert status["stop_reason"] == "test"
        # A second run on the same conductor starts again.
        await cond.run(duration_seconds=0, wave_size=1, wave_delay=0.01)
        assert cond.lifecycle.state is RunState.STOPPED
        assert cond.lifecycle.stop_reason == "run ended"
        # A stop before the run starts does not swallow the run, as before.
        cond.stop("early")
        await cond.run(duration_seconds=0, wave_size=1, wave_delay=0.01)
        assert cond.lifecycle.stop_reason == "run ended"

    asyncio.run(flow())
    print("CONDUCTOR_RUN_STATE_OK")


def test_interrupted_run_is_classified():
    async def flow():
        cond = Conductor(
            tempfile.mkdtemp(), max_agents=0, arrivals_per_minute=0, resume=False
        )
        run = asyncio.create_task(
            cond.run(duration_seconds=30, wave_size=1, wave_delay=0.01)
        )
        for _ in range(100):
            if cond.lifecycle.running:
                break
            await asyncio.sleep(0.02)
        assert cond.lifecycle.running
        run.cancel()
        try:
            await run
        except asyncio.CancelledError:
            pass
        assert cond.lifecycle.state is RunState.STOPPED
        assert cond.lifecycle.stop_reason == "interrupted"

    asyncio.run(flow())
    print("INTERRUPT_CLASSIFICATION_OK")


if __name__ == "__main__":
    test_run_state_machine()
    test_launch_spec_is_named_and_tuple_compatible()
    test_task_table_is_owned()
    test_policy_workers_are_shared_and_retired()
    test_shutdown_is_bounded_and_releases_once()
    test_conductor_shares_one_lifecycle_with_supervisor()
    test_conductor_run_state()
    test_interrupted_run_is_classified()
    print("ALL_LIFECYCLE_OK")

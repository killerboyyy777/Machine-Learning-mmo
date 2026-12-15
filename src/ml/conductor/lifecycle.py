"""Lifecycle owner for one conductor run.

Before this module, run state lived in Conductor as a boolean, the task table
and launch specs lived in Supervisor as two dicts and an anonymous nine-field
tuple, policy-worker bookkeeping sat beside them, and teardown was a supervisor
method. Pause/resume had no owner at all. Here they are one module: explicit
run states, a named launch spec, the live task table, the policy workers, and
the bounded teardown. Conductor and Supervisor call it directly, and PBT and
Soak reach it through them instead of each writing a piece of the lifecycle.
"""

import asyncio
import queue
import threading
import time
from concurrent.futures import Future
from enum import Enum
from typing import Any, NamedTuple


class _PolicyExecutor:
    """One daemon worker for a plugin's synchronous policy calls (#992).

    ThreadPoolExecutor registers its workers for an atexit join, so a
    policy that never returns holds the interpreter open at shutdown even
    after its timeout ended the episode. A daemon worker is never joined:
    the abandoned call still occupies the thread until the process exits,
    but it can no longer put a bound on process exit. The queue keeps one
    call in flight per closure, as the single-worker pool did.

    The worker can outlive its last user while a call still runs: a
    replacement thread would enter the same plugin beside the abandoned
    call (#1823). ``on_idle`` lets the lifecycle retire it afterwards.
    """

    def __init__(self, thread_name_prefix="policy"):
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._active = 0
        self._closed = False
        self.on_idle = None
        self._call_started = None
        self._call_budget = None
        self._thread = threading.Thread(
            target=self._work,
            name=f"{thread_name_prefix}_0",
            daemon=True,
        )
        self._thread.start()

    def _work(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            future, fn, args, kwargs = item
            stop = False
            try:
                if future.set_running_or_notify_cancel():
                    try:
                        future.set_result(fn(*args, **kwargs))
                    except BaseException as exc:
                        future.set_exception(exc)
            finally:
                with self._lock:
                    self._active -= 1
                    idle = self._active == 0
                    stop = idle and self._closed
                    callback = self.on_idle if idle else None
                    if callback is not None:
                        self.on_idle = None
                if callback is not None:
                    callback(self)
            if stop:
                return

    def request_retire(self, callback):
        """Arrange callback(self) once the last in-flight call returns.

        Returns False when the worker is already idle, so the caller can
        retire it at once. The check and the assignment share the lock the
        worker decrements under, so the last call cannot return unseen.
        """
        with self._lock:
            if self._active:
                self.on_idle = callback
                return True
        return False

    def note_call_started(self, budget):
        """Record the running call's own budget for queued callers (#1931)."""
        with self._lock:
            self._call_started = time.monotonic()
            self._call_budget = budget

    def note_call_finished(self):
        with self._lock:
            self._call_started = None
            self._call_budget = None

    def running_past_budget(self):
        """True when the call occupying the worker outlived its budget."""
        with self._lock:
            if self._call_started is None or self._call_budget is None:
                return False
            return time.monotonic() - self._call_started >= self._call_budget

    def submit(self, fn, *args, **kwargs):
        with self._lock:
            if self._closed:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self._active += 1
        future = Future()
        self._queue.put((future, fn, args, kwargs))
        return future

    def shutdown(self, wait=False):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            idle = self._active == 0
        if idle:
            self._queue.put(None)
        if wait:
            self._thread.join()


class RunState(str, Enum):
    """Explicit states for one conductor run."""

    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"


class LaunchSpec(NamedTuple):
    """Everything needed to (re)launch one agent, named instead of indexed."""

    env_factory: Any
    policy_fn: Any
    max_steps: int = 2000
    step_timeout: Any = None
    policy_factory: Any = None
    learn_hook: Any = None
    reward_hook: Any = None
    policy_timeout: Any = None
    telemetry: Any = None
    fault_policy_fn: Any = None


class AgentLifecycle:
    """Run state, launch specs, tasks, policy workers and teardown for one run."""

    def __init__(self):
        self._state = RunState.STARTING
        self._stop_reason = None
        self._tasks = {}
        self._specs = {}
        self._policy_executors = {}
        self._policy_users = {}
        self._policy_lock = threading.Lock()

    @property
    def state(self):
        return self._state

    @property
    def stop_reason(self):
        return self._stop_reason

    @property
    def running(self):
        return self._state is RunState.RUNNING

    @property
    def active(self):
        """True while the run is alive, paused included."""
        return self._state in (RunState.RUNNING, RunState.PAUSED)

    @property
    def paused(self):
        return self._state is RunState.PAUSED

    @property
    def stopping(self):
        return self._state in (RunState.STOPPING, RunState.STOPPED)

    @property
    def tasks(self):
        return self._tasks

    @property
    def specs(self):
        return self._specs

    @property
    def policy_executors(self):
        return self._policy_executors

    @property
    def policy_users(self):
        return self._policy_users

    def start(self):
        """Begin a run, clearing any earlier stop request.

        The old boolean was set True by run() unconditionally, so starting
        after a stop must still proceed; the state machine keeps the reason
        only until the next run starts.
        """
        self._stop_reason = None
        self._state = RunState.RUNNING
        return True

    def pause(self):
        """Hold the run without tearing it down; False outside running."""
        if self._state is not RunState.RUNNING:
            return False
        self._state = RunState.PAUSED
        return True

    def resume(self):
        """Leave the paused state; False when not paused."""
        if self._state is not RunState.PAUSED:
            return False
        self._state = RunState.RUNNING
        return True

    def stop(self, reason=None):
        """Request shutdown; finish() records the end of teardown.

        The first reason wins: a later finally-block stop must not erase why
        the run was interrupted.
        """
        if self.stopping:
            return False
        self._state = RunState.STOPPING
        if reason is not None:
            self._stop_reason = reason
        return True

    def finish(self):
        """Record that teardown is over; idempotent."""
        if self._state is RunState.STOPPED:
            return False
        self._state = RunState.STOPPED
        return True

    def install(self, agent_id, spec, task):
        """Publish a task and the spec needed to relaunch it."""
        self._tasks[agent_id] = task
        self._specs[agent_id] = spec

    def task(self, agent_id):
        return self._tasks.get(agent_id)

    def spec(self, agent_id):
        return self._specs.get(agent_id)

    def owns(self, agent_id, task):
        """True when task is still the one installed for agent_id."""
        return self._tasks.get(agent_id) is task

    def pop_task(self, agent_id):
        return self._tasks.pop(agent_id, None)

    def drop_specs(self, agent_ids):
        for aid in agent_ids:
            try:
                self._specs.pop(aid, None)
            except Exception:
                pass

    def take_all(self):
        """Empty the tables and return the tasks that were live."""
        tasks = list(self._tasks.values())
        self._tasks.clear()
        self._specs.clear()
        return tasks

    def executor_for(self, policy_fn):
        """The single-worker executor a policy closure runs on (#176 review).

        Agents in one slot share one plugin instance through one closure, so
        they share this worker and ``act`` is never entered twice at once. A
        wedged call therefore blocks only the plugin that wedged, never the
        loop's default pool that healthy agents behind other plugins use.
        Keyed by the closure itself; an unhashable callable returns None and
        the task falls back to its own worker.
        """
        with self._policy_lock:
            try:
                executor = self._policy_executors.get(policy_fn)
                if executor is None:
                    executor = _PolicyExecutor()
                    self._policy_executors[policy_fn] = executor
                self._policy_users[policy_fn] = self._policy_users.get(policy_fn, 0) + 1
                return executor
            except TypeError:
                return None

    def release_policy(self, at):
        """Drop a task's hold on its worker; retire it at zero users (#845).

        A restart tears the old task down while the replacement launches, so
        the count includes tearing-down tasks: a shared closure keeps its
        worker until the last task using it has finished teardown. A task
        cancelled before its first step never runs its own teardown, hence
        the idempotent flag: shutdown releases it instead. A worker still
        running an abandoned call is retired only after that call returns,
        so its plugin never runs on two threads (#1823).
        """
        if at._policy_released:
            return
        at._policy_released = True
        try:
            policy_fn = at.policy_fn
            with self._policy_lock:
                users = self._policy_users.get(policy_fn, 0) - 1
                if users > 0:
                    self._policy_users[policy_fn] = users
                    return
                self._policy_users.pop(policy_fn, None)
                executor = self._policy_executors.get(policy_fn)
                if executor is None:
                    return
                if executor.request_retire(
                    lambda done: self._retire_executor(policy_fn, done)
                ):
                    # A timed-out call still runs inside the shared plugin, so
                    # a replacement worker would enter it at the same time.
                    # Keep this one and retire it once the call returns (#1823).
                    return
                self._policy_executors.pop(policy_fn, None)
                executor.shutdown(wait=False)
        except TypeError:
            # An unhashable policy has no shared-worker entry, but its task
            # still owns a lazy executor that must die with the task.
            if at._own_executor is not None:
                at._own_executor.shutdown(wait=False)

    def _retire_executor(self, policy_fn, executor):
        """Retire a worker whose last in-flight call has returned (#1823)."""
        with self._policy_lock:
            if self._policy_executors.get(policy_fn) is not executor:
                return
            if self._policy_users.get(policy_fn, 0):
                return
            self._policy_executors.pop(policy_fn, None)
        executor.shutdown(wait=False)

    async def shutdown(self, at, release=None):
        """Cancel one task and close its env (idempotent, bounded, no raise).

        The bound and the release point are lifecycle policy: a wedged env
        close must not hold the run, and a policy worker is released only
        once its task has finished teardown.
        """
        if at is None:
            return
        try:
            await asyncio.wait_for(at.aclose(), 15.0)
        except Exception:
            pass
        task = at.task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), 5.0)
            except (asyncio.CancelledError, Exception):
                pass
        if task is None or task.done():
            (release or self.release_policy)(at)

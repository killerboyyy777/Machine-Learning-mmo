"""Supervisor: per-task isolation, episode management, fault recovery.

Each agent runs in its own isolated task (asyncio Task). If an agent crashes,
the supervisor catches the exception, marks it dead, and spawns a replacement
without affecting other agents.
"""

import asyncio
import inspect
import math
import os
import sys
import time
import traceback
import zlib

import websockets

from ml.transcript import TranscriptWriter

from .lifecycle import AgentLifecycle, LaunchSpec, _PolicyExecutor
from .registry_backend import RegistryBusy

# Reconnect backoff for dropped server connections (#290, slice 6/6):
# exponential per consecutive failure, capped, plus a deterministic
# per-agent stagger so a server restart doesn't thundering-herd it.
_RECONNECT_BASE_S = 1.0
_RECONNECT_MAX_S = 60.0
# A disconnect is never a crash: these escape neither reset (retried
# below) nor the step loop (they end the episode instead).
_CONNECTION_ERRORS = (
    ConnectionError,
    OSError,
    asyncio.TimeoutError,
    websockets.ConnectionClosed,
)
# #176: a plugin that raises or overruns its budget on every step is not a
# run of bad luck, it is a broken plugin, and one death per respawn is a
# crash loop that burns the fleet's agent slots. Three faults retire the
# policy; the conductor then stops scheduling it and names it in the log.
POLICY_FAULT_LIMIT = 3


def _env_floor(env):
    """Best-effort floor/cell id for an env (TextMMOEnv state shape).

    Dungeon floors become "d<N>", surface rooms keep their room id,
    anything unrecognized becomes "unknown" (Mixer drops those)."""
    s = getattr(env, "_state", None) or {}
    if s.get("is_dungeon"):
        return f"d{s.get('dungeon_floor', 0) or 0}"
    return s.get("room_id") or "unknown"


def _accumulate_reward(total, value):
    """Add one reward, ignoring values the accumulator cannot keep.

    An env can return NaN or inf. Keeping it would make the episode and task
    totals NaN for the rest of the run and write the invalid JSON token NaN
    into metrics.jsonl; the registry, mixer and PBT already drop such values
    (#2124).
    """
    try:
        reward = float(value)
    except (TypeError, ValueError, OverflowError):
        return total
    if not math.isfinite(reward):
        return total
    candidate = total + reward
    return candidate if math.isfinite(candidate) else total


def _finite_reward(value):
    """Replace a non-finite step reward with 0.0 (#2218).

    _accumulate_reward keeps the totals finite, but the raw value also
    reaches the learn hook, the transcript and the episode vector.
    """
    try:
        finite = math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        # Non-numeric, or an int beyond the float range: leave it to
        # _accumulate_reward, which already drops what it cannot keep.
        return value
    return value if finite else 0.0


class PolicyTimeout(Exception):
    """A policy call outlived its wall-clock budget (#176).

    Distinct from ``TimeoutError`` on purpose: a plugin may raise that
    itself, and a budget expiry is the supervisor's finding, not the
    plugin's.
    """

    def __init__(self, budget, episode):
        super().__init__(f"policy timeout after {budget}s (episode {episode})")
        self.budget = budget
        self.episode = episode


class PolicyFailure(RuntimeError):
    """The policy failed in a way that belongs to the plugin, not the world.

    Raised instead of letting the plugin's own exception reach the generic
    crash path, so the supervisor can tell "this plugin is broken" from
    "this agent hit a bad episode" and retire a plugin that keeps doing it.
    RuntimeError keeps the pre-#176 contract for callers that caught the
    budget expiry by that type.
    """

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class AgentTask:
    """Wraps one agent's episode loop with fault isolation."""

    def __init__(
        self,
        agent_id,
        env,
        policy_fn,
        max_steps=2000,
        step_timeout=None,
        policy_timeout=None,
        policy_executor=None,
        learn_hook=None,
        reward_hook=None,
        transcript_writer=None,
        episode_offset=0,
        step_offset=0,
        telemetry=None,
        fault_policy_fn=None,
    ):
        self.agent_id = agent_id
        self.env = env
        self.policy_fn = policy_fn
        # Identity a plugin fault is charged to. A PBT rebuild hands the agent
        # its own policy closure, but the slot's shared closure is the identity
        # that outlives it, so retirement still reaches _next_slot (#1355).
        # None means charge the policy closure itself.
        self.fault_policy_fn = fault_policy_fn
        self.max_steps = max_steps
        # Per-step learning hook (#292, slice 5/6): called as
        # hook(prev_obs, action, reward, next_obs, done, next_mask) for
        # hooks that accept the next-state mask; older five-arg hooks keep
        # the original call. Never raises (guarded per call); None disables.
        self.learn_hook = learn_hook
        self._learn_takes_mask = False
        if learn_hook is not None:
            try:
                params = inspect.signature(learn_hook).parameters.values()
                # Only parameters that can take the mask positionally count:
                # **kwargs would swallow it into a dict, so a hook written as
                # (..., **kw) keeps the five-argument call (#1356).
                positional = (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.VAR_POSITIONAL,
                )
                self._learn_takes_mask = (
                    sum(1 for p in params if p.kind in positional) >= 6
                )
            except (TypeError, ValueError):
                pass
        # Plugin reward hook (#68). Lives on the env, not here: the reward
        # is computed inside env.step(), before the supervisor sees it, so
        # this is a carrier handed over in start_agent and attached to the
        # env right after construction. None disables.
        self.reward_hook = reward_hook
        # Action-level transcript (#624). One JSON line per step, written
        # as the step happens so a finding carries its trajectory. None
        # disables; never raises (guarded per call) like learn_hook.
        self.transcript_writer = transcript_writer
        # Watchdog (#50): max wall-clock seconds per env.step; a hung
        # step ends the episode instead of wedging the task forever.
        # None disables. Only guards the async env call.
        self.step_timeout = step_timeout
        # Policy budget (#176): a sync policy_fn runs on the loop thread,
        # so the step watchdog cannot cover it and one wedged policy takes
        # every agent down with it. When set, the policy runs on a worker
        # thread and this bounds the wait; the abandoned thread is the
        # price of an in-process plugin (see the isolation plan).
        self.policy_timeout = policy_timeout
        # The worker the policy runs on. The supervisor hands every agent of
        # a slot the executor that belongs to the slot's shared plugin
        # instance; a task built on its own lazily gets one (#176 review).
        self._policy_executor = policy_executor
        self._policy_released = False
        self._env_closed = False
        self._own_executor = None
        self._policy_arity = None  # probed from the fn signature once
        self.task = None
        self.total_reward = 0.0
        # A restart rebuilds this task for the same agent, so carry the steps
        # it already ran: the soak gate reads this field and a reset would
        # report a working agent as having done nothing (#1881).
        self.steps = step_offset
        # PBT restarts rebuild this task for the same agent. Carry the
        # episode count so the shared transcript keeps a monotonic key
        # instead of starting a second episode-1 sequence (#703 review).
        self.episodes = episode_offset
        # Consecutive failed connects (reset on every success); drives
        # the reconnect backoff. Disconnects never kill the task.
        self.reconnects = 0
        self.telemetry = telemetry
        self.last_error = None
        self.done = asyncio.Event()

    async def _call_policy(self, args):
        """Call the policy, off the loop when a budget is configured.

        Plugins are synchronous by contract, so without a budget the call
        happens inline exactly as it always has. With one, the call moves
        to a worker thread and a policy that never returns costs this task
        its episode instead of the whole fleet its event loop.

        The worker comes from a single-thread executor per policy closure,
        never from the loop's shared default pool: agents in a slot share
        one plugin instance, so one worker keeps ``act`` single-threaded as
        the contract promises, while a wedged call only occupies the worker
        of the plugin that wedged and not the capacity a healthy agent
        behind a different plugin needs.

        A budget expiry and a policy that raises ``TimeoutError`` itself are
        different failures, so the wait cannot be ``wait_for``: that
        re-raises the policy's exception as if the budget had run out.
        """
        if self.policy_timeout is None:
            return self.policy_fn(*args)
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        executor = self.policy_executor()

        def call():
            # The budget bounds the policy's own execution, so mark the
            # moment the worker picks the call up: time spent queued behind
            # another agent's slow call is not this policy's fault (#1880).
            executor.note_call_started(self.policy_timeout)
            try:
                loop.call_soon_threadsafe(started.set)
                return self.policy_fn(*args)
            finally:
                executor.note_call_finished()

        fut = loop.run_in_executor(executor, call)
        queued_at = time.monotonic()
        try:
            while not started.is_set():
                # Queue time is free while the worker's call is inside its
                # own budget (#1880), but a call that already blew it keeps
                # the worker forever: after this call's own budget, give up
                # like any other expiry (#1931).
                if (
                    executor.running_past_budget()
                    and time.monotonic() - queued_at >= self.policy_timeout
                ):
                    fut.cancel()
                    raise PolicyTimeout(self.policy_timeout, self.episodes + 1)
                try:
                    await asyncio.wait_for(started.wait(), 0.05)
                except TimeoutError:
                    continue
        except asyncio.CancelledError:
            # Still queued: cancelling the future makes the worker skip it,
            # so an abandoned agent does not run its policy later.
            fut.cancel()
            raise
        done, _pending = await asyncio.wait({fut}, timeout=self.policy_timeout)
        if not done:
            # Cancels the future, not the thread: Python cannot interrupt a
            # running call, so the worker stays busy until it returns.
            fut.cancel()
            raise PolicyTimeout(self.policy_timeout, self.episodes + 1)
        return fut.result()

    def policy_executor(self):
        """The single-worker executor this task's policy runs on."""
        if self._policy_executor is not None:
            return self._policy_executor
        if self._own_executor is None:
            self._own_executor = _PolicyExecutor(f"policy-{self.agent_id}")
        return self._own_executor

    def _plugin_hook(self, hook, *args):
        """Run a plugin-owned hook on the worker that runs ``act`` (#2349).

        A slot shares one plugin instance between act, learn and reward. With
        a positive policy timeout act runs on the slot's single worker, so a
        hook called inline on the loop would enter the same instance from a
        second thread. Queued on that worker, the hooks stay serialized with
        act; the wait is bounded like a policy call.

        ``env.step()`` calls the reward hook synchronously, so that path has
        to wait on the event loop; the budget keeps the wait finite.
        """
        if self.policy_timeout is None:
            return hook(*args)
        executor = self.policy_executor()

        def call():
            # The same bookkeeping act does, so a wedged hook is visible to
            # queued policy calls and they give up instead of hanging (#1931).
            executor.note_call_started(self.policy_timeout)
            try:
                return hook(*args)
            finally:
                executor.note_call_finished()

        future = executor.submit(call)
        try:
            return future.result(timeout=self.policy_timeout)
        except TimeoutError:
            future.cancel()
            raise

    async def _plugin_hook_async(self, hook, *args):
        """``_plugin_hook`` for callers on the event loop that can await."""
        if self.policy_timeout is None:
            return hook(*args)
        loop = asyncio.get_running_loop()
        executor = self.policy_executor()

        def call():
            executor.note_call_started(self.policy_timeout)
            try:
                return hook(*args)
            finally:
                executor.note_call_finished()

        future = loop.run_in_executor(executor, call)
        done, _pending = await asyncio.wait({future}, timeout=self.policy_timeout)
        if not done:
            future.cancel()
            raise TimeoutError("plugin hook timed out")
        return future.result()

    def reward_hook_callable(self):
        """The env-facing reward hook, serialized with act when off the loop.

        ``env.step()`` calls this synchronously, so the wait is bounded: a
        reward hook that cannot get the worker in time raises, and the env
        counts it like any other failing hook instead of stalling the loop.
        """
        if self.reward_hook is None:
            return None
        if self.policy_timeout is None:
            return self.reward_hook
        return lambda signals: self._plugin_hook(self.reward_hook, signals)

    async def run(self):
        """Run episodes until the task is cancelled or the agent dies."""
        try:
            while not self.done.is_set():
                if self.telemetry is not None:
                    reset_started = time.perf_counter_ns()
                try:
                    obs = await self.env.reset()
                except _CONNECTION_ERRORS:
                    # Server down/restarting: back off (staggered per
                    # agent) and retry. A disconnect is not a death, so
                    # it never escapes to the crash path below.
                    self.reconnects += 1
                    # hash() is salted per interpreter, so the same agent
                    # could stagger differently after a fleet restart;
                    # CRC32 keeps the delay stable across processes (#921).
                    delay = (
                        min(
                            _RECONNECT_MAX_S,
                            _RECONNECT_BASE_S * 2 ** min(self.reconnects, 6),
                        )
                        + (zlib.crc32(self.agent_id.encode("utf-8")) % 1000) / 1000.0
                    )
                    self.last_error = (
                        f"disconnected, reconnecting in {delay:.1f}s "
                        f"(attempt {self.reconnects})"
                    )
                    await asyncio.sleep(delay)
                    continue
                if self.telemetry is not None:
                    self.telemetry.record(
                        "env_reset_ms",
                        (time.perf_counter_ns() - reset_started) / 1e6,
                        agent_id=self.agent_id,
                        episode=self.episodes + 1,
                    )
                self.reconnects = 0
                episode_reward = 0.0
                episode_vector = {}
                for step in range(self.max_steps):
                    if self.done.is_set():
                        break
                    if self._policy_arity is None:
                        try:
                            n_params = len(inspect.signature(self.policy_fn).parameters)
                        except (TypeError, ValueError):
                            n_params = 2
                        # 2 args: (obs, agent_id); 3: + mask; 4: + env
                        # (scripted plugins work straight from the env).
                        self._policy_arity = n_params
                    mask = None
                    if self._policy_arity >= 3:
                        try:
                            mask = self.env.valid_action_mask()
                        except Exception:
                            mask = None
                        if self._policy_arity >= 4:
                            call_args = (obs, self.agent_id, mask, self.env)
                        else:
                            call_args = (obs, self.agent_id, mask)
                    else:
                        call_args = (obs, self.agent_id)
                    if self.telemetry is not None:
                        step_started = time.perf_counter_ns()
                    try:
                        action = await self._call_policy(call_args)
                    except PolicyTimeout as exc:
                        # A budget exists to stop one plugin taking the
                        # fleet down; the task has to die for that, or the
                        # next episode retries the same wedged call.
                        self.last_error = str(exc)
                        raise PolicyFailure(self.last_error) from None
                    except SystemExit as exc:
                        # A plugin calling sys.exit() is a policy fault, not
                        # an order to end the conductor; KeyboardInterrupt
                        # stays an interrupt (#1706).
                        self.last_error = (
                            f"plugin exited {exc.code!r} "
                            f"(episode {self.episodes + 1})"
                        )
                        raise PolicyFailure(self.last_error) from None
                    except Exception as exc:
                        # The plugin raised inside act(). Retrying in place
                        # would raise again, so this ends the task too - but
                        # tagged as the plugin's fault, not the world's, so
                        # the supervisor can retire it after a few of these.
                        self.last_error = (
                            f"plugin raised {type(exc).__name__}: {exc} "
                            f"(episode {self.episodes + 1})"
                        )
                        raise PolicyFailure(self.last_error) from exc
                    # An action the env cannot take is the policy's fault,
                    # not the world's: without this it dies in env.step()
                    # and the slot never counts a fault (#2417).
                    if isinstance(action, bool) or not isinstance(action, int):
                        self.last_error = (
                            f"plugin returned {type(action).__name__} action "
                            f"{action!r}, not an int (episode {self.episodes + 1})"
                        )
                        raise PolicyFailure(self.last_error)
                    limit = len(mask) if mask is not None else None
                    if limit is None:
                        # A 2-arg policy gets no mask, but the env still knows
                        # its action space; a range error must count as a
                        # policy fault there too (#2417 review).
                        try:
                            limit = len(self.env.valid_action_mask())
                        except Exception:
                            limit = None
                    if action < 0 or (limit is not None and action >= limit):
                        self.last_error = (
                            f"plugin returned out-of-range action {action} "
                            f"(episode {self.episodes + 1})"
                        )
                        raise PolicyFailure(self.last_error)
                    prev_obs = obs
                    try:
                        if self.step_timeout is not None:
                            obs, reward, done, info = await asyncio.wait_for(
                                self.env.step(action), self.step_timeout
                            )
                        else:
                            obs, reward, done, info = await self.env.step(action)
                    except TimeoutError:
                        self.last_error = (
                            f"step timeout after {self.step_timeout}s "
                            f"(episode {self.episodes + 1})"
                        )
                        break
                    except (OSError, websockets.ConnectionClosed):
                        # Socket died mid-episode (ml_env converts
                        # send-time closes; anything else surfaces here):
                        # end the episode, reconnect on the next reset.
                        # Not a crash, not a death.
                        self.last_error = (
                            f"connection lost mid-episode "
                            f"(episode {self.episodes + 1})"
                        )
                        break
                    reward = _finite_reward(reward)
                    episode_reward = _accumulate_reward(episode_reward, reward)
                    # Per-step axes ride in info from the env; summing them
                    # here lets selection rank by goal-weighted fitness.
                    vector = (
                        info.get("reward_vector") if isinstance(info, dict) else None
                    )
                    if isinstance(vector, dict):
                        for axis, value in vector.items():
                            try:
                                number = float(value)
                            except (TypeError, ValueError, OverflowError):
                                continue
                            if not math.isfinite(number):
                                continue
                            episode_vector[axis] = (
                                episode_vector.get(axis, 0.0) + number
                            )
                    if self.telemetry is not None:
                        self.telemetry.record(
                            "agent_step_ms",
                            (time.perf_counter_ns() - step_started) / 1e6,
                            agent_id=self.agent_id,
                            episode=self.episodes + 1,
                            step=step,
                        )
                    self.steps += 1
                    if self.learn_hook is not None:
                        next_mask = None
                        if self._learn_takes_mask:
                            try:
                                next_mask = self.env.valid_action_mask()
                            except Exception:
                                pass
                        # A step-capped episode ends for bookkeeping but the
                        # character persists, so the learn hook sees terminal,
                        # not done (#2535).
                        terminal = done
                        if isinstance(info, dict) and info.get("truncated"):
                            terminal = False
                        try:
                            if self._learn_takes_mask:
                                await self._plugin_hook_async(
                                    self.learn_hook,
                                    prev_obs,
                                    action,
                                    reward,
                                    obs,
                                    terminal,
                                    next_mask,
                                )
                            else:
                                await self._plugin_hook_async(
                                    self.learn_hook,
                                    prev_obs,
                                    action,
                                    reward,
                                    obs,
                                    terminal,
                                )
                        except Exception:
                            pass
                    if self.transcript_writer is not None:
                        try:
                            self.transcript_writer.record(
                                agent_id=self.agent_id,
                                episode=self.episodes + 1,
                                step=step,
                                prev_obs=prev_obs,
                                action=action,
                                reward=reward,
                                obs=obs,
                                done=done,
                                info=info,
                            )
                        except Exception:
                            pass
                    if done:
                        break
                self.episodes += 1
                self.total_reward = _accumulate_reward(
                    self.total_reward, episode_reward
                )
                event = {
                    "agent_id": self.agent_id,
                    "episode": self.episodes,
                    "reward": episode_reward,
                    "steps": self.steps,
                }
                if episode_vector:
                    event["vector"] = episode_vector
                # v1 plugin hook (#2385): the owner of the active learn hook
                # sees the same completed-episode event the conductor logs.
                # A failing hook never ends the agent or the run.
                hook_owner = getattr(self.learn_hook, "__self__", None)
                on_episode_end = getattr(hook_owner, "on_episode_end", None)
                if callable(on_episode_end):
                    try:
                        await self._plugin_hook_async(on_episode_end, event)
                    except Exception:
                        pass
                yield event
        except Exception:
            # Record, then re-raise: an escaping exception is a task-killing
            # crash, and the supervisor (not this generator) owns the
            # recovery policy + death accounting. CancelledError and
            # GeneratorExit are BaseExceptions: they still pass through.
            self.last_error = traceback.format_exc()
            raise
        finally:
            self.done.set()

    def cancel(self):
        self.done.set()
        if self.task and not self.task.done():
            self.task.cancel()

    async def _close_env(self):
        """Retire plugin state and close the env, at most once."""
        if self._env_closed:
            return
        self._env_closed = True
        # A shared slot plugin keeps per-env state keyed by env identity. Give
        # it the chance to drop that state before the env goes away, whether
        # or not this env's close() was wrapped by the plugin.
        owner = getattr(self.learn_hook, "__self__", None)
        retire = getattr(owner, "retire_env", None)
        if retire is not None:
            try:
                retire(self.env)
            except Exception:
                pass
        env_close = getattr(self.env, "close", None)
        if env_close is not None:
            try:
                await env_close()
            except Exception:
                pass

    async def aclose(self):
        """Stop the task AND close its env. Without the env close, the
        socket (and its reader task) stays open server-side: the server
        keeps a live, logged-in ghost that counts as online forever."""
        self.cancel()
        await self._close_env()


class Supervisor:
    """Manages isolated agent tasks with fault recovery."""

    def __init__(
        self,
        registry,
        max_concurrent=50,
        mixer=None,
        floor_fn=None,
        step_timeout=None,
        policy_timeout=None,
        metrics=None,
        episode_hook=None,
        transcript_dir=None,
        structured_log=None,
        lifecycle=None,
    ):
        self.registry = registry
        self.max_concurrent = max_concurrent
        # Mixer auto-integration (#51): every completed episode is fed to
        # the mixer via floor_fn(env) -- no manual record_reward calls.
        self._mixer = mixer
        self._floor_fn = floor_fn or _env_floor
        self._step_timeout = step_timeout
        self._policy_timeout = policy_timeout
        # Death accounting (#135): crashes and churn reaps are logged so
        # soak metrics can tell *why* agents die, not just that they did.
        self._metrics = metrics
        # Episode hook (#1): called as hook(agent_id, event) per completed
        # episode -- the conductor wires churn.report_episode here so
        # lifetimes count episodes, not wall-clock ticks.
        self._episode_hook = episode_hook
        # Transcript directory (#624): when set, each agent gets one JSONL
        # file of per-step observations/actions/rewards. None writes nothing.
        self._transcript_dir = transcript_dir
        self._structured_log = structured_log
        # One lifecycle per run owns run state, the task table, the launch
        # specs and the policy workers. A conductor passes its instance in
        # so pause/resume and task ownership speak about the same run.
        self._lifecycle = lifecycle if lifecycle is not None else AgentLifecycle()
        # #176: faults and retirements per policy closure. Keyed the same
        # way as the executors, so one broken plugin instance is retired
        # rather than every agent that happened to be handed it.
        self._policy_faults = {}  # policy closure -> consecutive faults
        self._policy_failed = {}  # policy closure -> reason it was retired
        # Bumped when a lease reclaim declares an agent lost. A restart that
        # was already tearing the old task down compares it and refuses to
        # install a replacement the peer now owns (#2160).
        self._lease_epochs = {}
        self._lock = asyncio.Lock()

    def note_lease_lost(self, agent_id):
        """Record that a reclaim declared agent_id lost to a peer (#2160)."""
        self._lease_epochs[agent_id] = self._lease_epochs.get(agent_id, 0) + 1

    @property
    def _tasks(self):
        return self._lifecycle.tasks

    def has_agent(self, agent_id):
        """True while a task for agent_id is live."""
        return agent_id in self._tasks

    @property
    def _specs(self):
        return self._lifecycle.specs

    @property
    def _policy_executors(self):
        return self._lifecycle.policy_executors

    @property
    def _policy_users(self):
        return self._lifecycle.policy_users

    def _drop_specs(self, agent_ids):
        self._lifecycle.drop_specs(agent_ids)

    def _log_death(self, agent_id, episodes, total_reward, error=None):
        if self._metrics is None:
            return
        try:
            self._metrics.log_agent_death(agent_id, episodes, total_reward, error=error)
        except Exception:
            pass

    def _log_episode(self, agent_id, event):
        # Every completed episode is logged, unsampled: at observed soak
        # rates (~0.3 eps/s fleet-wide, ~120 bytes/row) this is tens of
        # bytes/s -- a 50MB segment lasts ~2 weeks, six of them ~3 months.
        # Rotation caps are the volume guard; revisit sampling if a run
        # ever rotates twice (none has).
        if self._metrics is None:
            return
        try:
            entry = self.registry.get(agent_id)
            goal = entry.goal if entry is not None else None
            self._metrics.log_episode(
                agent_id,
                event["episode"],
                event["reward"],
                event.get("steps", 0),
                goal=goal,
            )
        except Exception:
            pass

    def _executor_for(self, policy_fn):
        """The single-worker executor a policy closure runs on (#176 review)."""
        return self._lifecycle.executor_for(policy_fn)

    def _release_policy(self, at):
        """Drop a task's hold on its worker; retire it at zero users (#845)."""
        return self._lifecycle.release_policy(at)

    def _record_policy_fault(self, policy_fn, reason):
        """Count a plugin-side failure; retire the policy at the limit (#176).

        Without this a plugin that raises on every step dies, is respawned
        onto the same slot, and dies again: three agent slots and three death
        rows per broken plugin, forever. Retiring the closure makes the
        conductor skip that slot, and the log say why, while the rest of the
        fleet keeps running.

        Faults are consecutive: a policy that manages a whole episode resets
        its count, so a plugin that fails occasionally is never retired.
        """
        try:
            faults = self._policy_faults.get(policy_fn, 0) + 1
            self._policy_faults[policy_fn] = faults
            if faults < POLICY_FAULT_LIMIT or policy_fn in self._policy_failed:
                return
            self._policy_failed[policy_fn] = reason
        except TypeError:
            # An unhashable policy cannot be tracked; its agents keep the old
            # one-death-per-crash behaviour rather than sharing a counter.
            return
        if self._metrics is not None:
            try:
                self._metrics.log(
                    "plugin_disabled", faults=faults, reason=str(reason)[-300:]
                )
            except Exception:
                pass
        print(
            f"[conductor] plugin disabled after {faults} policy faults: {reason}",
            file=sys.stderr,
        )
        if self._structured_log is not None:
            self._structured_log.log(
                "plugin_disabled", faults=faults, error=str(reason)
            )

    def _clear_policy_faults(self, policy_fn):
        try:
            self._policy_faults.pop(policy_fn, None)
        except TypeError:
            pass

    def policy_disabled(self, policy_fn):
        """Reason this policy was retired, or None while it is still used."""
        try:
            return self._policy_failed.get(policy_fn)
        except TypeError:
            return None

    def disabled_policies(self):
        """Snapshot of retired policies and the reason each was retired."""
        return dict(self._policy_failed)

    async def start_agent(
        self,
        agent_id,
        env_factory,
        policy_fn,
        max_steps=2000,
        step_timeout=None,
        policy_timeout=None,
        policy_factory=None,
        learn_hook=None,
        reward_hook=None,
        episode_offset=0,
        step_offset=0,
        transcript_incarnation=None,
        transcript_started=None,
        telemetry=None,
        fault_policy_fn=None,
    ):
        """Start an isolated task for one agent.

        Returns True when a task is running afterwards, False when the
        agent was skipped (duplicate, at capacity) or its factory raised.
        A raising factory must never propagate: one bad spawn used to end
        the whole conductor run.
        """
        async with self._lock:
            if agent_id in self._tasks:
                return False
            if len(self._tasks) >= self.max_concurrent:
                return False
            disabled = self.policy_disabled(policy_fn)
            if disabled is None and fault_policy_fn is not None:
                # A rebuilt closure still belongs to the slot plugin that
                # faulted, so refusal follows the fault identity (#1947).
                disabled = self.policy_disabled(fault_policy_fn)
            if disabled is not None:
                # A retired plugin gets no new agent (#176): the crash would
                # only repeat the fault that retired it.
                if self._metrics is not None:
                    try:
                        self._metrics.log(
                            "spawn_error",
                            agent_id=agent_id,
                            error=f"policy disabled: {disabled}",
                        )
                    except Exception:
                        pass
                return False
            try:
                env = env_factory(agent_id)
            except Exception:
                return False
            # Carry the registry goal onto the env (#162 Phase 1): envs
            # expose it in step info (no reward change in this phase).
            # Plain assignment is the contract -- envs must tolerate it
            # (TextMMOEnv takes goal= in its constructor; test fakes are
            # plain objects).
            try:
                entry = self.registry.get(agent_id)
                if entry is not None and entry.goal:
                    env.goal = dict(entry.goal)
                if telemetry is not None:
                    env.telemetry = telemetry
            except Exception:
                pass
            writer = None
            if self._transcript_dir is not None:
                writer = TranscriptWriter(
                    os.path.join(self._transcript_dir, f"{agent_id}.jsonl"),
                    incarnation=transcript_incarnation,
                    started=transcript_started,
                )
            at = AgentTask(
                agent_id,
                env,
                policy_fn,
                max_steps,
                step_timeout=(
                    step_timeout if step_timeout is not None else self._step_timeout
                ),
                policy_timeout=(
                    policy_timeout
                    if policy_timeout is not None
                    else self._policy_timeout
                ),
                policy_executor=self._executor_for(policy_fn),
                learn_hook=learn_hook,
                reward_hook=reward_hook,
                transcript_writer=writer,
                episode_offset=episode_offset,
                step_offset=step_offset,
                telemetry=telemetry,
                fault_policy_fn=fault_policy_fn,
            )
            try:
                # Plugin reward hook (#68). Plain assignment, same contract
                # as the goal: a slot can pair any plugin with any env, so
                # only envs that accept reward_fn act on it. Attached after
                # the task exists so it can share the act worker (#2349),
                # and before the first reset, or the first episode pays a
                # different reward than the rest.
                reward_callable = at.reward_hook_callable()
                if reward_callable is not None:
                    env.reward_fn = reward_callable
            except Exception:
                pass
            self._lifecycle.install(
                agent_id,
                LaunchSpec(
                    env_factory=env_factory,
                    policy_fn=policy_fn,
                    max_steps=max_steps,
                    step_timeout=step_timeout,
                    policy_factory=policy_factory,
                    learn_hook=learn_hook,
                    reward_hook=reward_hook,
                    policy_timeout=policy_timeout,
                    telemetry=telemetry,
                    fault_policy_fn=fault_policy_fn,
                ),
                at,
            )
            at.task = asyncio.ensure_future(self._run_with_recovery(at))
            return True

    def _retire(self, agent_id):
        """Mark a row dead, tolerating a peer's registry lock (#2014)."""
        try:
            self.registry.mark_dead(agent_id)
        except RegistryBusy:
            pass

    async def _run_with_recovery(self, at):
        """Run an agent task, handling crashes gracefully."""
        expired = False
        fault_policy = at.fault_policy_fn or at.policy_fn
        try:
            async for event in at.run():
                # An episode finished under this policy, so whatever it did
                # wrong before was survivable: the fault budget counts
                # consecutive failures, not a lifetime total (#176).
                self._clear_policy_faults(fault_policy)
                self.registry.record_episode(at.agent_id, event["reward"])
                self._log_episode(at.agent_id, event)
                retired = False
                if self._episode_hook is not None:
                    try:
                        retired = bool(self._episode_hook(at.agent_id, event))
                    except Exception:
                        pass
                entry = self.registry.get(at.agent_id)
                if retired or (entry is not None and not entry.alive):
                    # Lifetime expiry ends the loop at this boundary: a reset
                    # here would log in and act past the agent's budget.
                    # Keep the idle task registered so reap() still closes
                    # its env and accounts the churn death.
                    if entry is not None:
                        self._retire(at.agent_id)
                    expired = True
                    at.done.set()
                if self._mixer is not None:
                    try:
                        floor = self._floor_fn(at.env)
                    except Exception:
                        floor = None
                    if floor:
                        self._mixer.record_reward(floor, at.agent_id, event["reward"])
        except asyncio.CancelledError:
            pass
        except PolicyFailure as exc:
            # A plugin fault: the agent dies as it always did, but the cause
            # is attributed to the plugin so a repeat retires it (#176).
            entry = self.registry.get(at.agent_id)
            if entry:
                self._retire(at.agent_id)
            self._log_death(at.agent_id, at.episodes, at.total_reward, error=str(exc))
            self._record_policy_fault(fault_policy, str(exc))
        except Exception:
            entry = self.registry.get(at.agent_id)
            if entry:
                self._retire(at.agent_id)
            self._log_death(
                at.agent_id, at.episodes, at.total_reward, error=traceback.format_exc()
            )
        finally:
            if not expired:
                # A restart installs a fresh task and spec while this one is
                # shutting down; its teardown must not drop the replacement.
                if self._lifecycle.owns(at.agent_id, at):
                    self._lifecycle.pop_task(at.agent_id)
                    self._lifecycle.drop_specs((at.agent_id,))
                    # A crash or policy fault leaves the task out of _tasks,
                    # so reap()/stop_all() can never close its env.
                    await at._close_env()
            self._release_policy(at)
            # The agent isn't running anymore (cancelled, crashed, or
            # reaped): drop it from the mixer too, or dead ids pile up in
            # floor lists and inflate rebalance/snapshot counts. A restart
            # may already have installed and assigned a replacement, so the
            # teardown only clears the floor when no other task owns the id.
            if self._mixer is not None:
                current = self._lifecycle.task(at.agent_id)
                if current is None or current is at:
                    try:
                        self._mixer.remove_agent(at.agent_id)
                    except Exception:
                        pass

    async def _shutdown(self, at):
        """Cancel a task and close its env (bounded, idempotent, no raise)."""
        await self._lifecycle.shutdown(at)
        if at is not None and self._mixer is not None:
            # A task cancelled before its first step never runs its own
            # teardown, so the mixer drop there would be skipped and a floor
            # would keep an id with no task behind it (#1743).
            try:
                self._mixer.remove_agent(at.agent_id)
            except Exception:
                pass

    async def stop_agent(self, agent_id):
        async with self._lock:
            at = self._lifecycle.pop_task(agent_id)
            self._lifecycle.drop_specs((agent_id,))
        await self._shutdown(at)

    async def restart_agent(self, agent_id, hparams=None, env_factory=None):
        """Stop + relaunch with the stored specs (PBT exploit, #228).

        An explicit env_factory replaces the stored one for this launch and
        every later restart, so the conductor can re-target an agent's env
        without rebuilding the slot (#1019).

        The stored policy closure is NOT reused: it closes over the
        plugin instance that loaded the pre-exploit weights, so relaunching
        it would act on stale weights while the copied checkpoint file sits
        untouched. Instead the stored policy_factory rebuilds the policy
        and its learn/reward hooks from a fresh plugin instance loading the
        agent's checkpoint file (now holding the winner's weights) with the
        new hparams overlaid; a failing rebuild falls back to the stored
        closure and hooks so the agent survives. A successful restart
        re-assigns the agent to the mixer (shutdown dropped it). Returns
        True when a task runs after. Refusals (unknown/dead entries) leave
        any running task untouched.
        """
        async with self._lock:
            spec = self._lifecycle.spec(agent_id)
        if spec is None:
            return False
        spec = LaunchSpec(*spec)
        entry = self.registry.get(agent_id)
        if entry is None or not entry.alive:
            self._lifecycle.drop_specs((agent_id,))
            return False
        if self.policy_disabled(spec.fault_policy_fn or spec.policy_fn):
            # PBT must not hand a retired plugin another agent (#176): the
            # restart would fault again and trip the same limit. The fault
            # identity is the slot closure, not a rebuilt one (#1947).
            return False
        async with self._lock:
            at = self._lifecycle.pop_task(agent_id)
        epoch = self._lease_epochs.get(agent_id, 0)
        # A restart continues the agent's episode sequence, whatever path
        # took it here (resume, floor move, reload, PBT): a reset to 0 would
        # repeat episode numbers in metrics and timeout messages (#1825).
        episode_offset = at.episodes if at is not None else 0
        # Steps continue for the same reason (#1881): the soak gate and its
        # report read the live task's count.
        step_offset = at.steps if at is not None else 0
        # A PBT restart reuses the agent's transcript file. Carry its
        # incarnation and start clock so the next generation extends one
        # timeline instead of overwriting the key space (#703 review).
        incarnation = 0
        transcript_started = None
        if at is not None and at.transcript_writer is not None:
            incarnation = at.transcript_writer.incarnation + 1
            transcript_started = at.transcript_writer.started
        await self._shutdown(at)
        if self._lease_epochs.get(agent_id, 0) != epoch:
            # A reclaim declared this row lost while the old task was
            # shutting down. Starting again would run it beside the peer.
            return False
        (
            stored_env_factory,
            policy_fn,
            max_steps,
            step_timeout,
            policy_factory,
            learn_hook,
            reward_hook,
            policy_timeout,
            telemetry,
            fault_policy_fn,
        ) = spec
        if env_factory is None:
            env_factory = stored_env_factory
        if policy_factory is not None:
            try:
                built = policy_factory(entry.checkpoint_path, hparams or {})
                if callable(built):
                    # Out-of-tree factories returning a bare policy keep the
                    # spec hooks, but the rebuilt policy must be used.
                    policy_fn = built
                else:
                    policy_fn, learn_hook, reward_hook = built
                    self._restore_plugin_checkpoint(learn_hook, entry.checkpoint_path)
            except Exception:
                # A rebuild failure or a malformed return keeps the stored
                # closure and hooks; a bare-policy return is not a failure.
                policy_fn = spec[1]
                learn_hook = spec[5]
                reward_hook = spec[6]
        started = await self.start_agent(
            agent_id,
            env_factory,
            policy_fn,
            max_steps=max_steps,
            step_timeout=step_timeout,
            policy_timeout=policy_timeout,
            policy_factory=policy_factory,
            learn_hook=learn_hook,
            reward_hook=reward_hook,
            episode_offset=episode_offset,
            step_offset=step_offset,
            transcript_incarnation=incarnation,
            transcript_started=transcript_started,
            telemetry=telemetry,
            fault_policy_fn=fault_policy_fn,
        )
        if started and self._lease_epochs.get(agent_id, 0) != epoch:
            # The reclaim landed between the check above and the install.
            await self.stop_agent(agent_id)
            return False
        if started and self._mixer is not None:
            try:
                # Shutdown already dropped the id from floor lists, but
                # remove-then-add keeps this exact-once either way.
                self._mixer.remove_agent(agent_id)
                self._mixer.assign_one(agent_id)
            except Exception:
                pass
        if not started and agent_id not in self._tasks:
            # The old task is already gone, so a live row with no task is a
            # ghost: reap() only walks _tasks and churn counts it toward the
            # cap. Retire it so the next churn tick can replace it.
            entry = self.registry.get(agent_id)
            if entry is not None and entry.alive:
                self._retire(agent_id)
            self._drop_specs((agent_id,))
        return started

    def _restore_plugin_checkpoint(self, learn_hook, checkpoint_path):
        """Hand a rebuilt plugin its checkpoint through the load hook (#2385).

        A plugin that declares a ``checkpoint`` config key already loads the
        file in its constructor, so calling ``load`` again would restore
        twice. The hook covers plugins that restore from an explicit path.
        A failure keeps the rebuilt policy, but it is logged: a silent
        restore miss is what made the hook look dead (#2385).
        """
        if not checkpoint_path or not os.path.isfile(checkpoint_path):
            return
        owner = getattr(learn_hook, "__self__", None)
        load = getattr(owner, "load", None)
        if not callable(load):
            return
        schema = getattr(owner, "config_schema", None)
        try:
            declares_checkpoint = "checkpoint" in schema()
        except Exception:
            return
        if declares_checkpoint:
            return
        try:
            # None means "did it, no verdict", so only an explicit False or an
            # exception counts as a failed restore.
            restored = load(checkpoint_path) is not False
            error = "" if restored else "load returned False"
        except Exception as exc:
            restored, error = False, f"{type(exc).__name__}: {exc}"
        if restored:
            return
        if self._metrics is not None:
            try:
                self._metrics.log(
                    "plugin_load_error",
                    path=checkpoint_path,
                    error=error[-300:],
                )
            except Exception:
                pass
        print(
            f"[conductor] plugin load failed for {checkpoint_path}: {error}",
            file=sys.stderr,
        )

    def save_checkpoint(self, agent_id, path):
        """Write one agent's live policy weights to path.

        A PBT rebuild gives each agent its own plugin instance, so the
        owner of the task's learn hook is that agent's policy, not the
        slot-wide instance that only exists before the first rebuild.
        """
        at = self._lifecycle.task(agent_id)
        if at is None:
            return False
        owner = getattr(at.learn_hook, "__self__", None)
        save = getattr(owner, "save", None)
        if not callable(save):
            return False
        try:
            return bool(save(path))
        except Exception:
            return False

    async def reap(self):
        """Stop tasks whose registry entry is dead or gone (churn deaths).
        Reaped agents get a death metric (no error: ended by churn, not by
        crash). Returns the number of reaped tasks."""
        async with self._lock:
            dead = []
            for aid in self._tasks:
                entry = self.registry.get(aid)
                if entry is None or not entry.alive:
                    dead.append(aid)
            tasks = [self._lifecycle.pop_task(aid) for aid in dead]
            self._drop_specs(dead)
        for at in tasks:
            if at is not None:
                self._log_death(at.agent_id, at.episodes, at.total_reward)
            await self._shutdown(at)
        return len(dead)

    async def stop_all(self):
        async with self._lock:
            tasks = self._lifecycle.take_all()
        for at in tasks:
            await self._shutdown(at)

    def status(self):
        return {
            "running": len(self._tasks),
            "agents": {
                aid: {
                    "episodes": at.episodes,
                    "steps": at.steps,
                    "reward": round(at.total_reward, 2),
                }
                for aid, at in self._tasks.items()
            },
        }

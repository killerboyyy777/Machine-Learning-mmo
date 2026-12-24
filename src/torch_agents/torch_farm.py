"""Shared-policy multi-agent Torch trainer for Text MMO.

Unlike launching several copies of dqn_agent.py, this process owns one DQN
and one checkpoint writer. Four (or more) WebSocket environments run as
asyncio tasks; each completed environment step is applied to the same replay
buffer and policy in the event loop, so no model updates are lost to
last-writer-wins checkpoint races.

Resume state: the weights file carries the model, and a sidecar JSON file
next to it (`<weights>.farm.json`) carries the farm step counters. --steps
is a LIFETIME total across restarts, not a per-run budget: resuming with
the same --steps value after a completed run performs zero further steps;
pass a larger total to continue training.

Run from the repository root:
    python src/torch_agents/torch_farm.py --agents 4 --steps 1000000

Distributed training is opt in. Launch identical arguments on every rank:
    torchrun --nproc_per_node=4 src/torch_agents/torch_farm.py \
        --distributed --agents 4 --steps 1000000
"""

import argparse
import asyncio
import math
import os
import signal
import sys
from pathlib import Path

# Make sibling imports work however this file is launched: `python
# src/torch_agents/torch_farm.py` from the repo root, or `python -m
# torch_agents.torch_farm`.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))

from dqn_agent import TorchDQNAgent
from ml_env import (
    CONNECTION_ERRORS,
    N_ACTIONS,
    TextMMOEnv,
    flatten_obs,
    reset_with_retry,
    safe_spread_rooms,
)
from gcrl import (
    GOAL_DIM,
    GROUP_AXES,
    add_vectors,
    flows_vector,
    goal_vector,
    sample_goal,
    sparse_reward,
)
from distributed import StepSync, build_context, config_from_env
from reward_dsl import RewardFormulaError, compile_formula, reference
from runlog import seed_everything, start_run
from shaping import TransitionShaper

import checkpoint


def open_run(args):
    """Run record for the dashboard's Runs tab (#65).  Opt out with
    --no-run-record so a batch sweep leaves no artifacts behind."""
    if not args.run_record:
        return None
    return start_run(
        "torch_farm",
        root=args.runs_dir or None,
        label=f"{args.agents} agents x {N_ACTIONS} actions",
        seed=args.seed,
        hparams=vars(args),
        checkpoint=args.weights,
        best_checkpoint=args.best_weights,
    )


_FALLBACK_DIST = build_context()


def _dist(farm):
    """Context for a farm, including duck-typed test farms without one."""
    return getattr(farm, "dist", None) or _FALLBACK_DIST


class TorchFarm:
    def __init__(self, args, dist_context=None):
        self.args = args
        self.dist = (
            dist_context
            if dist_context is not None
            else build_context(
                config_from_env(
                    getattr(args, "distributed", False),
                    getattr(args, "dist_backend", "gloo"),
                )
            )
        )
        self.step_limit = self.dist.step_budget(args.steps)
        self._agree_launch()
        self.stop = asyncio.Event()
        self.steps = 0
        self.last_save_step = -1
        # Serializes the run-record and sidecar writes: runners hit the same
        # checkpoint boundary together, and two overlapping writes could
        # replace a newer manifest with an older one (#1816).
        self._checkpoint_write_lock = asyncio.Lock()
        self.last_best_score = float("-inf")
        self.pending_best = float("-inf")
        decay = getattr(args, "epsilon_decay_steps", None)
        if decay is None:
            # Imported here: tests stub the dqn_agent module to exercise the
            # farm without torch, and a module-level import would bind the
            # stub for the rest of the process.
            from dqn_agent import epsilon_decay_for_steps

            decay = epsilon_decay_for_steps(getattr(args, "steps", 0))
        self.agent = TorchDQNAgent(
            name=self.dist.shared_name(args.name_prefix),
            url=args.url,
            epsilon_start=getattr(args, "epsilon_start", 1.0),
            epsilon_end=getattr(args, "epsilon_end", 0.05),
            epsilon_decay_steps=decay,
            rnd_lambda=args.rnd_lambda,
            rnd_lambda_min=args.rnd_lambda_min,
            rnd_decay_steps=args.rnd_decay_steps,
            rnd_lr=args.rnd_lr,
            td_norm=args.td_norm,
            td_clip=args.td_clip,
            noop_penalty=getattr(args, "noop_penalty", 0.0),
            her=getattr(args, "her", False),
            her_social=getattr(args, "her_social", False),
            # gloo collects on CPU, so a CUDA host must train there too;
            # nccl keeps the model on its rank's GPU (#1417).
            device=checkpoint.resolve_device(config=self.dist.config),
        )
        if self.dist.config.is_distributed:
            self.sync = StepSync(self.dist)
            self.agent.gradient_sync = self._distributed_sync
        loaded, loaded_best = checkpoint.resume(
            self.agent, args.weights, args.best_weights
        )
        if loaded:
            # Seed from the restored peak: score > -inf is always true on
            # the first step, which used to clobber the best file with an
            # early worse score (#378).
            self.last_best_score = self.agent.best_score
        self.dist.broadcast_model(self.agent)
        if self.dist.config.is_distributed:
            self.last_best_score = self.agent.best_score
            # The collective count restarts at zero each process, so keep
            # the resumed phase of the target-refresh cadence (#1513).
            self.learn_step_base = int(self.agent.learn_step)
        else:
            self.learn_step_base = 0
        self.steps = int(self.agent.t_step)
        # The broadcast above is rank 0's resume view, so every rank reads
        # the sidecar from it: one rank's failed read must not change the
        # shared step budget.
        if (not loaded_best or self.dist.config.is_distributed) and (
            checkpoint.weights_present(args.weights)
        ):
            resumed = checkpoint.read_farm_state(
                args.weights, self.agent.t_step, getattr(args, "agents", 0)
            )
            if resumed is not None:
                self.steps, self.last_save_step = resumed
        # Only rank 0 can read the sidecar, so its counters are shared like
        # the rest of the resume view: a rank with a smaller budget stops
        # first and leaves the peer blocked in the next collective (#1732).
        self.steps, self.last_save_step = self.dist.broadcast_counters(
            self.steps, self.last_save_step
        )
        # Spawn spread (#417): round-robin over the safe room pool so the
        # farm does not train 16 identical first observations. Computed once
        # (world.json is static for a process) and reported in the banner.
        self.spawn_rooms = safe_spread_rooms() if args.spawn_spread else []
        self.runners = []
        # Set by main_async so a directly-constructed TorchFarm (tests) opens
        # no run directory.
        self.run = None
        # --steps is a lifetime total, so a resumed farm starts counting from
        # the restored value; the run log has to subtract this to report the
        # steps this run actually did (#65).
        self.base_steps = self.steps

    def _step_limit(self):
        limit = getattr(self, "step_limit", None)
        if limit is None:
            return None if self.args.steps <= 0 else self.args.steps
        return limit

    def _agree_launch(self):
        """Adopt rank 0's launch digest, or refuse to run misconfigured ranks.

        --steps is divided locally, so ranks launched with different values
        stop reserving at different points and one blocks in the next
        collective forever. her widens the policy and the backend decides
        where scalar collectives live, so both travel in the same digest.
        """
        local = (
            self.step_limit,
            bool(getattr(self.args, "her", False)),
            self.dist.config.backend,
        )
        agreed = self.dist.broadcast_launch(local)
        if agreed != local:
            raise RuntimeError(
                f"torchrun ranks disagree on the launch: rank 0 has {agreed}, "
                f"this rank has {local}. Relaunch every rank with the same "
                f"--steps, --her and --dist-backend."
            )
        self.step_limit = agreed[0]

    def _apply_best(self, reduced):
        if reduced is not None and reduced > self.last_best_score:
            self.last_best_score = reduced
            self.agent.best_score = reduced
            if self.dist.should_write_checkpoints:
                try:
                    self.agent.save_weights(self.args.best_weights)
                except PermissionError as e:
                    # A reader holds the file open on Windows. The primary
                    # checkpoint still carries this state at the next
                    # boundary, so log and keep training (#2017).
                    print(
                        f"[torch-farm] best checkpoint skipped: {e}",
                        flush=True,
                    )

    def _distributed_sync(self, module, zero=False):
        reduced = self.sync.sync(module, zero=zero, best=self.pending_best)
        self.pending_best = float("-inf")
        self._apply_best(reduced)
        # One collective per reserved step on every rank, so its count is
        # the one learning-step figure all ranks agree on. Adopting it keeps
        # the target refresh on the same absolute step everywhere (#1513).
        self.agent.adopt_learn_step(self.learn_step_base + self.sync.collectives)

    def flush_pending_best(self):
        """Carry a final-step score to rank 0 before the process group closes."""
        step_sync = getattr(self, "sync", None)
        if step_sync is None:
            return
        self._apply_best(step_sync.flush_best(self.pending_best))
        self.pending_best = float("-inf")

    def spawn_room_for(self, index):
        """Stable per-runner spread target. Index-based, not random: a
        relaunched farm spreads the same way, so a trainee that wanders off
        its starting room and comes back has not lost its own identity."""
        if not self.spawn_rooms:
            return None
        return self.spawn_rooms[index % len(self.spawn_rooms)]

    def should_stop(self):
        limit = self._step_limit()
        return self.stop.is_set() or (limit is not None and self.steps >= limit)

    def reserve_step(self):
        """Claim before the await: runners that all pass should_stop() in one
        event-loop turn would otherwise overshoot the shared budget (#1008)."""
        if self.should_stop():
            return False
        self.steps += 1
        # The step budget counts reserved attempts, so the collective count
        # follows it rather than the number of successful learn() calls.
        step_sync = getattr(self, "sync", None)
        if step_sync is not None:
            step_sync.reserve()
        limit = self._step_limit()
        if limit is not None and self.steps >= limit:
            self.stop.set()
        return True

    async def checkpoint(self, force=False, collective=True):
        if not force and self.steps < self.args.save_every:
            return
        if not force and self.steps - self.last_save_step < self.args.save_every:
            return
        # A misaligned rank must not enter another collective: a cancelled
        # runner can hold a reserved step that never synced, so a final RND
        # all-reduce would pair with a peer's different one. The weights are
        # still written; only rank 0 writes the shared files.
        if force:
            step_sync = getattr(self, "sync", None)
            if collective and (step_sync is None or step_sync.aligned()):
                _dist(self).reconcile_rnd(self.agent)
            elif step_sync is not None:
                print(
                    "[torch-farm] saving without collectives: "
                    f"{step_sync.collectives} synced for {step_sync.steps} "
                    "reserved steps",
                    flush=True,
                )
        if not _dist(self).should_write_checkpoints:
            return
        saved_steps = self.steps
        saved_model_steps = getattr(self.agent, "t_step", None)
        self.agent.save_weights(self.args.weights)
        self.last_save_step = saved_steps

        # Sidecar write leaves the event loop: blocking open() in async
        # context trips ASYNC230 and stalls runners on slow disks. The step
        # is captured before the await: runners keep advancing self.steps
        # while this thread runs, but the file describes saved weights.
        def _write_state():
            checkpoint.write_farm_state(
                self.args.weights, saved_steps, saved_model_steps
            )
            self._sample_run(saved_steps)

        async with self._checkpoint_write_lock:
            write = asyncio.ensure_future(asyncio.to_thread(_write_state))
            cancelled = False
            while True:
                try:
                    await asyncio.shield(write)
                    break
                except asyncio.CancelledError:
                    cancelled = True
                    if write.done():
                        break
                    # A second cancel must not release the lock while the
                    # thread still writes: the shutdown checkpoint would
                    # then be overwritten by this older one (#1816).
                    task = asyncio.current_task()
                    if task is not None:
                        task.uncancel()
            # Surface a failed write even when the wait was interrupted.
            write.result()
            if cancelled:
                raise asyncio.CancelledError()

    def _sample_run(self, steps=None):
        """One run-log sample per checkpoint (#65).  Score is the run's best so
        far: a mean over runners would move with fleet churn and read as noise
        next to the checkpoint the manifest points at.  -inf before the first
        improvement is stored as null rather than as -Infinity (not JSON)."""
        if self.run is None:
            return
        saved = self.steps if steps is None else steps
        best = self.last_best_score
        self.run.record(
            steps=saved - self.base_steps,
            total_steps=saved,
            score=None if best == float("-inf") else best,
        )


class Runner:
    def __init__(self, index, farm):
        self.farm = farm
        self.index = index
        self.name = _dist(farm).name(farm.args.name_prefix, index)
        self.spawn_room = farm.spawn_room_for(index)
        axes = GROUP_AXES if getattr(farm.args, "her_social", False) else None
        self.goal = sample_goal(axes=axes) if getattr(farm.args, "her", False) else None
        self.goal_vec = goal_vector(self.goal) if self.goal else []
        self.env = TextMMOEnv(
            self.name,
            url=farm.args.url,
            spawn_room=self.spawn_room,
            reward_formula=farm.args.reward_formula,
            goal=self.goal,
        )
        self.achieved = [0.0] * GOAL_DIM
        self.episode_count = 0
        self.episode = ""
        self.step_in_episode = 0
        self.features = None
        self.obs = None
        # Auxiliary targets and their per-episode context, shared with the
        # single-agent loop.
        self.shaper = TransitionShaper()
        self.score = 0.0
        self.steps = 0
        # Training health (#418): a runner that wedges must say so. The
        # pilot lost 4 of 16 trainees with no log line and no entry in the
        # summary, which silently deflated the shared step rate.
        self.reset_retries = 0
        self.last_error = None
        # Set when the farm asked to stop during a reset: the runner then
        # returns None, which a result alone cannot tell from a clean finish.
        self.stopped = False

    def log_retry(self, attempt, delay, error):
        self.reset_retries += 1
        self.last_error = f"reset attempt {attempt}: {error}"
        print(
            f"[torch-farm] {self.name}: reset failed (attempt {attempt}): "
            f"{error}; retrying in {delay:.1f}s",
            flush=True,
        )

    async def reset(self):
        # Jitter spreads a fleet-wide reconnect: without it all 16 sockets
        # retry on the same second and hammer a server that is still
        # coming up.
        self.obs = await reset_with_retry(
            self.env,
            name=self.name,
            on_retry=self.log_retry,
            jitter=min(0.5, 0.05 * self.index),
            should_stop=self.farm.stop.is_set,
        )
        self.features = flatten_obs(self.obs)
        self.shaper.reset(self.obs)
        self.episode_count += 1
        self.episode = _dist(self.farm).episode_id(self.index, self.episode_count)
        self.step_in_episode = 0
        if getattr(self.farm.args, "her", False):
            axes = GROUP_AXES if getattr(self.farm.args, "her_social", False) else None
            self.goal = sample_goal(axes=axes)
            self.goal_vec = goal_vector(self.goal)
            self.env.goal = self.goal
        self.achieved = [0.0] * GOAL_DIM

    async def _reset_or_stop(self):
        """Reset, or report a stop. reset_with_retry re-raises the error it
        was retrying only once the farm is stopping; that exit is the stop,
        not a failure. True when a fresh episode is ready (#1416)."""
        try:
            await self.reset()
        except CONNECTION_ERRORS:
            if not self.farm.should_stop():
                raise
            self.stopped = True
            return False
        return True

    async def run(self):
        try:
            if not await self._reset_or_stop():
                return
            while self.farm.reserve_step():
                try:
                    epsilon = self.farm.agent._epsilon()
                    if getattr(self.farm.args, "her", False):
                        self.farm.agent.set_goal(self.goal)
                    action_index = self.farm.agent.act(
                        self.features, epsilon, self.env.valid_action_mask()
                    )
                    try:
                        next_obs, reward, done, info = await self.env.step(action_index)
                    except CONNECTION_ERRORS as e:
                        # Reached when the socket dies between actions in a way
                        # step() did not absorb: a refused write, a connect that
                        # timed out, or a send on the None socket a failed
                        # reconnect left behind. A clean server restart or kick
                        # arrives as ConnectionClosed, which step() turns into
                        # done=True, so the reset below handles that case.
                        # Store nothing either way: a dead connection has no
                        # honest next_state.
                        self.last_error = f"step lost the connection: {e}"
                        print(
                            f"[torch-farm] {self.name}: {self.last_error}; "
                            f"reconnecting",
                            flush=True,
                        )
                        # A lost step still owes one collective. Skipping it would
                        # pair this rank's next gradient with a peer's current one.
                        self.farm.agent.sync_gradients()
                        if not await self._reset_or_stop():
                            return
                        continue
                    next_features = flatten_obs(next_obs)
                    next_mask = self.env.valid_action_mask()
                    targets = self.shaper.shape(
                        self.farm.agent, next_obs, next_features, info
                    )

                    next_achieved = self.achieved
                    train_reward = reward
                    if getattr(self.farm.args, "her", False):
                        next_achieved = add_vectors(
                            self.achieved, flows_vector(info.get("reward_vector"))
                        )
                        train_reward = sparse_reward(next_achieved, self.goal_vec)
                    truncated = bool(info.get("truncated")) if info else False
                    transition = {
                        "state": self.features,
                        "action": action_index,
                        "reward": train_reward,
                        "next_state": next_features,
                        "next_mask": next_mask,
                        "done": bool(done) and not truncated,
                        "truncated": truncated,
                        "gold_delta": targets.gold_delta,
                        "loot_delta": targets.loot_delta,
                        "market_pnl": targets.market_pnl,
                        "quest_reward": targets.quest_reward,
                        "quest_intrinsic": targets.quest_intrinsic,
                        "rnd_bonus": targets.rnd_bonus,
                    }
                    if getattr(self.farm.args, "her", False):
                        transition.update(
                            goal=list(self.goal_vec),
                            achieved=list(self.achieved),
                            next_achieved=list(next_achieved),
                            score_reward=reward,
                            episode=self.episode,
                            step=self.step_in_episode,
                        )
                    self.farm.agent.store(transition)
                    self.achieved = next_achieved
                    self.step_in_episode += 1
                    self.farm.agent.t_step += 1
                    # learn() self-gates on minibatch fill (#222).
                    self.farm.agent.learn()

                    self.features = next_features
                    self.obs = next_obs
                    self.score = next_obs["score_raw"]
                    self.steps += 1
                    if self.score > self.farm.last_best_score:
                        if _dist(self.farm).config.is_distributed:
                            self.farm.pending_best = max(
                                self.farm.pending_best, self.score
                            )
                        else:
                            # Snapshot immediately so the saved best never lags
                            # the achieving step (#327): the boundary checkpoint
                            # would otherwise write (possibly degraded) later
                            # weights under this peak's score metadata.
                            self.farm.last_best_score = self.score
                            self.farm.agent.best_score = self.score
                            if _dist(self.farm).should_write_checkpoints:
                                try:
                                    self.farm.agent.save_weights(
                                        self.farm.args.best_weights
                                    )
                                except PermissionError as e:
                                    # A reader holds the file open on Windows. The
                                    # primary checkpoint still carries this state
                                    # at the next boundary, so keep training
                                    # (#2017).
                                    print(
                                        f"[torch-farm] {self.name}: best checkpoint "
                                        f"skipped: {e}",
                                        flush=True,
                                    )
                    try:
                        await self.farm.checkpoint()
                    except PermissionError as e:
                        # Same open-reader race for the boundary save. The weights
                        # on disk are the last good ones, so skip this boundary
                        # and keep the runners alive (#2017).
                        print(
                            f"[torch-farm] {self.name}: checkpoint skipped: {e}",
                            flush=True,
                        )

                    if done:
                        if not await self._reset_or_stop():
                            return
                finally:
                    # A reserved step that never synced (an exception or a
                    # cancel before learn) still owes its collective, or the
                    # ranks drift and the final collectives deadlock.
                    step_sync = getattr(self.farm, "sync", None)
                    if (
                        step_sync is not None
                        and step_sync.collectives < step_sync.steps
                    ):
                        self.farm.agent.sync_gradients()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # Log before giving up, so the runner's exit is never the silent
            # one #418 was about -- the gather() summary cannot report a
            # failure it never sees.
            self.last_error = f"{type(e).__name__}: {e}"
            print(
                f"[torch-farm] {self.name}: runner stopped after " f"{self.last_error}",
                flush=True,
            )
            raise
        finally:
            await self.env.close()


def _is_stop(result):
    """True when a runner ended because the farm was asked to stop, not
    because it broke. task.cancel() raises CancelledError, which lands in
    the gather results as an exception (#420). Connection errors are not
    stops by type: CONNECTION_ERRORS includes OSError, so a failed weight
    write or run record would be reported as a clean stop (#1416). The
    reset-with-retry stop exits Runner.run without an exception."""
    return isinstance(result, asyncio.CancelledError)


def _is_crash(result):
    return isinstance(result, BaseException) and not _is_stop(result)


async def main_async(args):
    farm = TorchFarm(args)
    farm.run = open_run(args) if _dist(farm).should_write_checkpoints else None
    if farm.run is not None:
        print(f"[torch-farm] run record: {farm.run.run_id} ({farm.run.path})")
    farm.runners = [Runner(i, farm) for i in range(args.agents)]
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, farm.stop.set)
        except (NotImplementedError, ValueError):
            pass

    context = _dist(farm)
    if context.config.is_distributed:
        print(
            f"[torch-farm] rank {context.config.rank}/{context.config.world_size}: "
            f"{args.agents} agents sharing one DQN, "
            f"{'unlimited' if farm.step_limit is None else farm.step_limit} steps, "
            f"checkpoints on rank 0"
        )
    else:
        print(
            f"[torch-farm] {args.agents} agents sharing one DQN, {N_ACTIONS} actions, "
            f"{args.steps or 'unlimited'} total steps"
        )
    if farm.spawn_rooms:
        print(
            f"[torch-farm] spawn spread over {len(farm.spawn_rooms)} safe "
            f"rooms, first {len(farm.runners)}: "
            + ", ".join(r.spawn_room for r in farm.runners)
        )
    else:
        print(
            "[torch-farm] spawn spread off: every agent starts in the "
            "server's start room"
        )
    tasks = [asyncio.create_task(r.run(), name=r.name) for r in farm.runners]

    def _runner_done(task):
        # A crash has to end the whole run, not just that runner: gather()
        # would otherwise keep an unlimited farm alive at reduced capacity
        # forever (#999).
        result = None if task.cancelled() else task.exception()
        if _is_crash(result):
            farm.stop.set()
            for other in tasks:
                if other is not task and not other.done():
                    other.cancel()

    for task in tasks:
        task.add_done_callback(_runner_done)
    crashed = []
    checkpoint_error = None
    try:
        # return_exceptions: gather() otherwise reports only the first
        # failure and drops the rest, which is how four of sixteen pilot
        # runners disappeared with no trace (#418).
        await asyncio.gather(*tasks, return_exceptions=True)
    except KeyboardInterrupt:
        farm.stop.set()
    finally:
        farm.stop.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        try:
            # A cancelled runner can leave a reserved step without its
            # collective, and ranks can disagree on their in-flight count.
            # Write the local checkpoint before any final collective: if a
            # peer already left the group the flush can block, but the
            # weights are on disk (#1419). The best/RND reduces run only
            # after one go/no-go all-reduce: a rank that decides from its
            # local alignment alone can enter them while a peer skips.
            step_sync = getattr(farm, "sync", None)
            if step_sync is None:
                farm.flush_pending_best()
                await farm.checkpoint(force=True)
            else:
                await farm.checkpoint(force=True, collective=False)
                clean = not any(isinstance(result, BaseException) for result in results)
                if step_sync.agreed(clean and step_sync.aligned()):
                    farm.flush_pending_best()
                    await farm.checkpoint(force=True)
        except Exception as e:
            checkpoint_error = e
        finally:
            _dist(farm).close()
        # A stop is not a crash: task.cancel() and the should_stop re-raise
        # both surface as exceptions here, and counting them would deflate
        # runners_alive on every clean Ctrl-C or step-limit exit (#420).
        crashed = [r for r in results if _is_crash(r)]
        # A runner that ended on a stop path is not alive either: counting
        # only crashes overstated a farm that lost half its runners (#1613).
        # A stop-path exit returns None, which the result alone cannot tell
        # from a clean finish, so the runner's own flag counts too.
        stopped = sum(
            1
            for runner, result in zip(farm.runners, results, strict=False)
            if _is_stop(result) or getattr(runner, "stopped", False)
        )
        runners_alive = len(results) - len(crashed) - stopped
        print(
            f"[torch-farm] finished: total_steps={farm.steps} "
            f"runners_alive={runners_alive} "
            f"crashed={len(crashed)} stopped={stopped}"
        )
        for runner, result in zip(farm.runners, results, strict=False):
            line = (
                f"  {runner.name}: steps={runner.steps} "
                f"score={runner.score:.2f} "
                f"reset_retries={runner.reset_retries}"
            )
            if _is_crash(result):
                line += f" CRASHED {type(result).__name__}: {result}"
            elif runner.last_error:
                line += f" (last issue: {runner.last_error})"
            print(line)
        if farm.run is not None:
            fields = dict(
                steps=farm.steps - farm.base_steps,
                total_steps=farm.steps,
                best_score=(
                    None
                    if farm.last_best_score == float("-inf")
                    else farm.last_best_score
                ),
                runners_alive=runners_alive,
                crashed=len(crashed),
                stopped=stopped,
            )
            if checkpoint_error is not None:
                fields["error"] = (
                    f"{type(checkpoint_error).__name__}: {checkpoint_error}"
                )
            farm.run.finish(
                "failed" if crashed or checkpoint_error is not None else "finished",
                **fields,
            )
            print(
                f"[torch-farm] run {farm.run.run_id} -> {farm.run.manifest['status']}"
            )
    return 1 if crashed or checkpoint_error is not None else 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Shared-policy multi-agent Torch trainer."
    )
    parser.add_argument(
        "--agents", type=int, default=4, help="concurrent agents (default 4)"
    )
    parser.add_argument(
        "--name-prefix", default="TorchFarm", help="fresh character name prefix"
    )
    parser.add_argument("--url", default="ws://localhost:8765")
    parser.add_argument(
        "--steps", type=int, default=0, help="total shared steps; 0 runs until stopped"
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=500,
        help="shared checkpoint interval in steps",
    )
    parser.add_argument(
        "--epsilon-start",
        type=float,
        default=1.0,
        help="exploration rate at step 0",
    )
    parser.add_argument(
        "--epsilon-end",
        type=float,
        default=0.05,
        help="exploration floor the schedule decays to",
    )
    parser.add_argument(
        "--epsilon-decay-steps",
        type=int,
        default=None,
        help="shared steps from --epsilon-start to --epsilon-end "
        "(default: fits --steps, never more than 50000)",
    )
    parser.add_argument(
        "--weights", default=None, help="shared current checkpoint path"
    )
    parser.add_argument("--best-weights", default=None, help="best checkpoint path")
    parser.add_argument(
        "--rnd-lambda",
        type=float,
        default=1.0,
        help="RND curiosity start weight, present from step 0 (0 disables)",
    )
    parser.add_argument(
        "--rnd-lambda-min",
        type=float,
        default=0.1,
        help="RND curiosity floor after decay",
    )
    parser.add_argument(
        "--rnd-decay-steps",
        type=int,
        default=100000,
        help="linear start->floor horizon in shared training steps",
    )
    parser.add_argument(
        "--rnd-lr", type=float, default=1e-3, help="RND predictor learning rate"
    )
    parser.add_argument(
        "--spawn-spread",
        action="store_true",
        default=True,
        help="spread trainees across safe rooms on login/respawn (default on)",
    )
    parser.add_argument(
        "--no-spawn-spread",
        dest="spawn_spread",
        action="store_false",
        help="every trainee starts in the server's start room (pre-#417 behavior)",
    )
    parser.add_argument(
        "--no-td-norm",
        dest="td_norm",
        action="store_false",
        default=True,
        help="skip per-batch advantage normalization + clipping (pre-#416b)",
    )
    parser.add_argument(
        "--td-clip",
        type=float,
        default=5.0,
        help="clip bound on the normalized advantage (#416b)",
    )
    parser.add_argument(
        "--noop-penalty",
        type=float,
        default=0.0,
        help="TD cost for a transition that leaves the observation unchanged "
        "(#1144); 0 keeps the old objective",
    )
    parser.add_argument(
        "--her",
        action="store_true",
        default=False,
        help="goal-conditioned Q learning with hindsight replay (#39)",
    )
    parser.add_argument(
        "--her-social",
        action="store_true",
        default=False,
        help="include social goals with her=True; the run needs an actual party",
    )
    parser.add_argument(
        "--reward-formula",
        default=None,
        metavar="EXPR",
        help="custom reward expression (#68), e.g. "
        "'0.5*xp_delta + 1.2*profit - 0.1*deaths'. Replaces the score "
        "reward entirely, so a formula that omits a term omits its "
        "shaping too. Signals:\n" + reference(),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed (python + torch) recorded in the run record (#65)",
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
    parser.add_argument(
        "--distributed",
        action="store_true",
        default=False,
        help="opt in to rank-aware training under torchrun; every rank "
        "must pass the same arguments",
    )
    parser.add_argument(
        "--dist-backend",
        default="gloo",
        help="torch.distributed backend for --distributed (default gloo)",
    )
    args = parser.parse_args()
    if args.agents < 1:
        parser.error("--agents must be >= 1")
    if args.steps < 0 or args.save_every < 1:
        parser.error("--steps must be >= 0 and --save-every must be >= 1")
    if not (0.0 <= args.epsilon_start <= 1.0 and 0.0 <= args.epsilon_end <= 1.0):
        parser.error("--epsilon-start and --epsilon-end must be in [0, 1]")
    if args.epsilon_end > args.epsilon_start:
        parser.error("--epsilon-end must not exceed --epsilon-start")
    if args.epsilon_decay_steps is None:
        from dqn_agent import epsilon_decay_for_steps

        args.epsilon_decay_steps = epsilon_decay_for_steps(args.steps)
    if args.epsilon_decay_steps < 1:
        parser.error("--epsilon-decay-steps must be >= 1")
    dist_cfg = config_from_env(args.distributed, args.dist_backend)
    if dist_cfg.is_distributed and 0 < args.steps < dist_cfg.world_size:
        parser.error(
            f"--steps must be 0 or at least WORLD_SIZE ({dist_cfg.world_size}), "
            f"got {args.steps}"
        )
    if not math.isfinite(args.td_clip) or args.td_clip <= 0:
        parser.error("--td-clip must be finite and > 0")
    if not math.isfinite(args.noop_penalty) or args.noop_penalty < 0:
        parser.error("--noop-penalty must be finite and >= 0")
    for name in ("rnd_lambda", "rnd_lambda_min"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and >= 0")
    if args.reward_formula:
        try:
            compile_formula(args.reward_formula)
        except RewardFormulaError as e:
            parser.error(f"--reward-formula: {e}")
    farm_weights, farm_best = checkpoint.default_farm_paths()
    args.weights = os.path.abspath(args.weights) if args.weights else farm_weights
    args.best_weights = (
        os.path.abspath(args.best_weights) if args.best_weights else farm_best
    )
    # Seed before any network is built: torch_farm constructs the shared DQN
    # from args, so seeding after main_async would be one init too late.
    seed_everything(args.seed)
    return args


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))

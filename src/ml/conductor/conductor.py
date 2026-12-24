"""Conductor orchestrator: runs the full agent lifecycle.

Stage 1: 50 agents, wave startup under 60s, fault isolation,
holdout-gated promotion, market-volume hour soak.
"""

import asyncio
import time
import uuid
from pathlib import Path

from .churn import ChurnManager, wave_startup
from .lifecycle import AgentLifecycle
from .metrics import MetricsLogger
from .mixer import Mixer
from .pbt import PBTManager
from .reload import CheckpointWatcher, canonical_path
from .registry_backend import RegistryBusy, create_registry_backend
from .retention import RunLock, RunMarker, other_run_active
from .supervisor import Supervisor


def _seeded_config(name, config, seed):
    """Give scripted plugin slots the run seed for per-agent RNG streams."""
    if seed is None:
        return dict(config)
    from ml.plugins import get

    if "seed" not in get(name).config_schema():
        return dict(config)
    return {"seed": seed, **config}


def _plugin_policy_factory(name, base_config, seed=None):
    """Build a restart-time rebuilder for a plugin slot.

    Returns factory(checkpoint_path, hparams) -> (policy_fn, learn_hook,
    reward_hook): all three come from a FRESH plugin instance (never the
    shared slot instance, which serves every agent on the slot). The
    bundle lets a restart swap the hooks with the policy, so a stateful
    plugin trains the weights it actually acts on. The instance loads
    checkpoint_path when the file exists and the plugin declares a
    ``checkpoint`` config key, with hparams overlaid onto the slot config
    wherever they match the plugin schema (e.g. epsilon); unknown hparams
    are ignored. A missing checkpoint file, or a plugin without the key,
    keeps the slot's own checkpoint/fresh default: the supervisor hands
    such a plugin the file through its ``load`` hook instead.
    """

    def build(checkpoint_path, hparams):
        from ml.plugins import get, instantiate

        schema = get(name).config_schema()
        config = _seeded_config(name, base_config, seed)
        for key, value in (hparams or {}).items():
            if key in schema:
                config[key] = value
        if (
            checkpoint_path
            and Path(checkpoint_path).is_file()
            and "checkpoint" in schema
        ):
            config["checkpoint"] = checkpoint_path
        plugin = instantiate(name, **config)
        return (plugin.make_policy(), plugin.learn, plugin.reward)

    return build


def _materialize_slot(slot, url, seed=None):
    """Turn a slot spec into a runnable slot.

    Accepts either a plugin spec (``{"plugin": name, "config": {...},
    "env": {...}}``, see :func:`ml.plugins.parse_slot`) or a legacy raw
    runner (``{"env_factory": f, "policy_fn": p}``). Returns
    ``{"weight", "agent_type", "env_factory", "policy_fn", "step_timeout",
    "policy_timeout", "label"}`` plus ``policy_factory`` (plugin slots
    only, else None) and
    ``learn_hook`` (the shared plugin instance's learn, so the slot's
    agents learn into one policy; raw runners and scripted plugins get
    None via the base default) and ``reward_hook`` (the plugin's reward
    function, #68; always present, abstaining by default). The plugin
    instance is built once and shared across the
    slot's agents (policies are stateless at act time)."""
    from .runners import make_env_factory

    weight = max(1, int(slot.get("weight", 1)))
    if "plugin" in slot:
        from ml.plugins import instantiate

        config = _seeded_config(slot["plugin"], slot.get("config", {}), seed)
        plugin = instantiate(slot["plugin"], **config)
        env_kwargs = {"url": url}
        env_kwargs.update(slot.get("env", {}))
        return {
            "weight": weight,
            "agent_type": slot.get("agent_type", plugin.agent_type),
            "label": slot["plugin"],
            "env_factory": make_env_factory(**env_kwargs),
            "policy_fn": plugin.make_policy(),
            # Fresh per-agent rebuilds on PBT restart (shared slot
            # instance must never reload: it serves the whole slot).
            "policy_factory": _plugin_policy_factory(slot["plugin"], config, seed),
            "learn_hook": plugin.learn,
            # #68: a plugin may supply its own reward function. Attached
            # to the env by the supervisor, so it must not be a bound
            # method of a per-agent instance -- it is the slot's shared
            # plugin, matching learn_hook above.
            "reward_hook": plugin.reward,
            # Per-agent weight snapshots feed PBT exploit copies.
            "save_hook": (
                plugin.save if callable(getattr(plugin, "save", None)) else None
            ),
            # Seed genes for PBT explore; mutated hparams are overlaid on
            # this config by the restart-time policy factory (#1767).
            "hparams": dict(slot.get("config", {})),
            "step_timeout": slot.get("step_timeout"),
            "policy_timeout": slot.get("policy_timeout"),
        }
    return {
        "weight": weight,
        "agent_type": slot.get("agent_type", "custom"),
        "label": slot.get("label", "custom"),
        "env_factory": slot["env_factory"],
        "policy_fn": slot["policy_fn"],
        "policy_factory": slot.get("policy_factory"),
        "learn_hook": slot.get("learn_hook"),
        "reward_hook": slot.get("reward_hook"),
        "save_hook": slot.get("save_hook"),
        "hparams": dict(slot.get("hparams") or {}),
        "step_timeout": slot.get("step_timeout"),
        "policy_timeout": slot.get("policy_timeout"),
    }


class Conductor:
    """Top-level orchestrator for large-scale agent management."""

    def __init__(
        self,
        base_dir,
        max_agents=50,
        arrivals_per_minute=2.0,
        mean_lifetime_episodes=100,
        floors=None,
        pbt=None,
        runner=None,
        runners=None,
        url="ws://localhost:8765",
        resume=True,
        reset="none",
        transcript_dir=None,
        telemetry=None,
        reload=None,
        structured_log=None,
        registry_backend=None,
        replay=None,
        seed=None,
        trace=None,
        retention=None,
    ):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        # Claimed before the registry reads: a second starter must already
        # see this one while it loads (#2242).
        self._run_marker = RunMarker(self.base_dir)
        self._run_marker.claim()
        self.telemetry = telemetry
        self.structured_log = structured_log
        self._watcher = CheckpointWatcher(reload, interval=5.0) if reload else None
        self.lifecycle = AgentLifecycle()

        self.registry = create_registry_backend(
            self.base_dir, max_agents, backend=registry_backend
        )
        # One id per conductor instance. Shared registry rows carry it, so
        # a peer conductor never adopts this process's live agents (#1807).
        self._owner_id = uuid.uuid4().hex
        self._pending_resume = []
        self._unclaimed = []
        # Rows this conductor claimed but could not start because a peer held
        # the registry lock. The lease keeps them out of the retry scan, so
        # the retry pass reads them from here (#2014). Each value is the
        # episode offset the row resumes at (#2142).
        self._deferred_starts = {}
        self._resume_taken = False
        self._resume_requested = resume
        self._reset_requested = reset
        self._startup_registry_pending = False
        self._startup_done = 0
        self._resume_baseline = {}
        self._run_registry_startup()
        # Retention must not touch a dir another conductor may still be
        # writing: a marker names every live one, and the short-held lock
        # keeps two starters from pruning at the same time (#2242).
        self._retention = dict(retention or {})
        # A no-resume start never loaded the rows, so it cannot tell live
        # ids from orphans: leave the old tree for a later resume.
        if not self._startup_registry_pending and self._resume_requested:
            lock = RunLock(self.base_dir)
            if lock.acquire():
                try:
                    if not other_run_active(self.base_dir, self._run_marker.path):
                        self._retain_finished()
                finally:
                    lock.release()
        self.mixer = Mixer(self.registry, floors or ["town_square", "graveyard", "d1"])
        self.metrics = MetricsLogger(str(self.base_dir / "metrics.jsonl"))
        self.churn = ChurnManager(
            self.registry,
            arrivals_per_minute,
            mean_lifetime_episodes,
            replay=replay,
            seed=seed,
            trace=trace,
        )
        self.supervisor = Supervisor(
            self.registry,
            max_concurrent=max_agents,
            mixer=self.mixer,
            metrics=self.metrics,
            episode_hook=self._on_episode,
            transcript_dir=transcript_dir,
            structured_log=structured_log,
            lifecycle=self.lifecycle,
        )
        # Last live supervisor status, captured before teardown (#1604).
        self.supervisor_at_end = None
        self._agent_saves = {}
        # Slots (#152): weighted round-robin over agent kinds. `runners`
        # is a list of slot specs (plugin or raw); legacy `runner` is one
        # slot. Empty = track-only mode (no supervised tasks).
        raw_slots = list(runners or [])
        if runner is not None:
            raw_slots.append(runner)
        self._slots = [_materialize_slot(s, url, seed=seed) for s in raw_slots]
        self._cycle = [i for i, s in enumerate(self._slots) for _ in range(s["weight"])]
        self._cursor = 0
        self._agent_slots = {}  # agent_id -> login-wrapped env factory
        # PBT is opt-in: pass a dict of PBTManager kwargs (e.g. {}) to
        # enable exploit/explore rounds, or None to run without a population.
        # `interval` is a conductor seam, not a manager kwarg. `session_id`
        # tags the manager's metric events for the report. The default keeps
        # the five-minute round cadence.
        pbt_cfg = dict(pbt) if pbt is not None else None
        self._pbt_interval = (
            float(pbt_cfg.pop("interval", 300.0)) if pbt_cfg is not None else 300.0
        )
        self._pbt_session_id = (
            pbt_cfg.pop("session_id", None) if pbt_cfg is not None else None
        )
        self.pbt = (
            PBTManager(
                self.registry,
                self.metrics,
                session_id=self._pbt_session_id,
                **pbt_cfg,
            )
            if pbt_cfg is not None
            else None
        )

        self._start_time = None

    def _registry_startup_steps(self):
        """The init-time registry work, in order, as replayable calls."""
        steps = []
        if self._resume_requested:
            # Resume-by-default (#293, slice 4/6): pick up the previous
            # run's population (entries, goals, parents) instead of
            # starting empty. Missing registry.json (first run) is a
            # no-op; pass resume=False for a guaranteed-fresh population.
            steps.append(self.registry.load)
        if self._reset_requested != "none":
            # Reset ladder (#290, slice 6/6): wipe persisted state after
            # load, so "cell" can see (and delete) the loaded checkpoint
            # files; reset_state("all") clears memory too. On the Redis
            # backend the rows exist regardless, and this keeps both
            # backends behaving the same.
            steps.append(lambda: self.registry.reset_state(self._reset_requested))
        if not self._resume_requested:
            # A fresh population must not inherit rows the shared backend
            # keeps across processes: they hold cap slots and the retry
            # scan would adopt them anyway (#1874). Rows under a live peer
            # lease stay, since a peer runs them.
            steps.append(self.registry.retire_orphans)
        return steps

    def _run_registry_startup(self):
        """Load, reset and retire rows before the first run; False while busy.

        Lock contention is transient here as it is in the run loop: a peer's
        save can hold the registry lock during construction, and raising
        would end startup before it could retry (#2143). A replay resumes at
        the step that was refused, so a completed reset never runs twice.
        """
        steps = self._registry_startup_steps()
        try:
            while self._startup_done < len(steps):
                steps[self._startup_done]()
                self._startup_done += 1
        except RegistryBusy as error:
            print(f"[conductor] registry startup deferred: {error}")
            self._startup_registry_pending = True
            return False
        self._startup_registry_pending = False
        if self._resume_requested:
            # Live entries have no task yet. run() restarts them before its
            # startup wave so they do not silently count against the cap
            # (#995). Read after the reset: a wiped population has none.
            self._pending_resume = [a.agent_id for a in self.registry.alive_agents()]
        # Counters the rows already carried before this run: a resumed
        # population keeps its lifetime totals, and a caller reporting this
        # run's own episodes subtracts them (#1879).
        self._resume_baseline = {
            a["agent_id"]: (
                a.get("created_at"),
                a["episodes"],
                a.get("total_reward", a["mean_reward"] * a["episodes"]),
            )
            for a in self.registry.snapshot()["agents"]
        }
        return True

    def _retain_finished(self):
        """Trim finished-run history under the held run lock (#2242)."""
        try:
            self.registry.retain_finished(**self._retention)
        except Exception as e:  # noqa: BLE001 - cleanup must not block a run
            print(f"[conductor] retention skipped: {e}")

    @property
    def _running(self):
        return self.lifecycle.active

    def _on_episode(self, agent_id, event):
        """Charge churn, then feed PBT exactly one fitness per episode."""
        retired = self.churn.report_episode(agent_id, event)
        if self.pbt is not None:
            self.pbt.report(agent_id, event["reward"], vector=event.get("vector"))
            self._save_pbt_checkpoint(agent_id)
        return retired

    def _save_pbt_checkpoint(self, agent_id):
        """Persist one agent's weights so an exploit can copy them."""
        if self.pbt is not None and self.pbt.is_pending_exploit(agent_id):
            # Its checkpoint holds the winner's copied weights and the old
            # task has not been restarted yet; saving would overwrite them.
            return
        entry = self.registry.get(agent_id)
        if entry is None or not entry.checkpoint_path:
            return
        saved = self.supervisor.save_checkpoint(agent_id, entry.checkpoint_path)
        if not saved:
            save = self._agent_saves.get(agent_id)
            if save is None:
                return
            try:
                saved = bool(save(entry.checkpoint_path))
            except Exception:
                pass
        if saved:
            if self._watcher is not None:
                self._watcher.note_write(entry.checkpoint_path)
            self._log_metric(
                self.metrics.log,
                "pbt_checkpoint",
                agent_id=agent_id,
                path=entry.checkpoint_path,
                session_id=self._pbt_session_id,
            )

    async def _apply_pbt_ops(self, ops):
        """Restart exploit losers on their copied weights and new genes.

        The losers keep training while the round restarts them one by one,
        and every finished episode saves its checkpoint. PBTManager holds
        each loser pending until its restart, so a later loser cannot
        overwrite the winner's copied weights with its own (#1808).
        """
        try:
            for op in ops:
                if op.get("weights_copied") and self._watcher is not None:
                    # The exploit copy is this process's own write, not an
                    # external change (#1350).
                    copied = self.registry.get(op["loser"])
                    if copied is not None and copied.checkpoint_path:
                        self._watcher.note_write(copied.checkpoint_path)
                # Reload the loser's task so the copied weights + hparams
                # actually take effect at runtime (#228).
                restarted = await self.supervisor.restart_agent(
                    op["loser"], hparams=op.get("hparams")
                )
                # The old task is gone, so the replacement may report and
                # save at once; waiting for the whole round would drop its
                # first episodes (#1861 review). A refused restart leaves
                # the old task running, so its guard must stay (#1933).
                if restarted or not self.supervisor.has_agent(op["loser"]):
                    self.pbt.exploit_done(op["loser"])
                try:
                    self.metrics.log(
                        "pbt_reload",
                        agent_id=op["loser"],
                        restarted=restarted,
                        session_id=self._pbt_session_id,
                    )
                    if self.structured_log is not None:
                        self.structured_log.log(
                            "pbt_reload", ids=[op["loser"]], restarted=restarted
                        )
                except Exception:
                    pass
        finally:
            for op in ops:
                if not self.supervisor.has_agent(op["loser"]):
                    self.pbt.exploit_done(op["loser"])

    def _next_slot(self):
        """Next slot in weighted round-robin order (None when slotless).

        Slots whose policy the supervisor retired are skipped (#176): a
        plugin that raised on every attempt is not handed another agent.
        When every slot is retired this returns None, and the caller's
        existing "no slot" path marks the agent dead instead of silently
        respawning it into the same failure.
        """
        if not self._cycle:
            return None
        for _ in range(len(self._cycle)):
            slot = self._slots[self._cycle[self._cursor % len(self._cycle)]]
            self._cursor += 1
            if self.supervisor.policy_disabled(slot["policy_fn"]):
                continue
            return slot
        return None

    def _retire_agent(self, agent_id):
        """Mark a row dead; False while a peer's save holds the lock.

        A caller that holds the claim must then defer the row: the owner
        lease keeps it out of the retry scan, so alive and taskless would be
        forever (#2014, #2139).
        """
        try:
            self.registry.mark_dead(agent_id)
        except RegistryBusy:
            return False
        return True

    def _defer_start(self, agent_id, episode_offset=0):
        """Queue a claimed row for the retry pass with its resume offset.

        The owner lease keeps a claimed row out of claimable_agents, so this
        queue is its only way back to a start (#2014, #2139). The offset is
        what a resumed row needs to keep its episode count (#2142).
        """
        self._deferred_starts[agent_id] = episode_offset

    def _retire_or_defer(self, agent_id, episode_offset=0):
        """Retire a claimed row, or queue it while a peer holds the lock."""
        if not self._retire_agent(agent_id):
            self._defer_start(agent_id, episode_offset)

    async def _maybe_start(self, agent_id, episode_offset=0, claimed=False):
        """Start a supervised task for an agent.

        `claimed` says the caller already holds this row's claim, so the
        start does not take the lock a second time (#2139).

        Returns True when a task is running afterwards. Never raises: a
        bad spawn is logged as spawn_error and skipped, so one raising
        factory can't end the whole run. Failed starts are marked dead
        (#230): without a task their episode-based lifetime never ages,
        so alive-without-task ghosts would inflate `alive` forever.
        """
        try:
            if not self._cycle:
                # Track-only mode has no task to start, and a refused start
                # must not retire the row (#1950).
                return False
            if not claimed and not self.registry.claim_agent(agent_id, self._owner_id):
                # A peer conductor runs this row; it is not ours to start.
                return False
            claimed = True
            slot = self._next_slot()
            if slot is None:
                self._retire_or_defer(agent_id, episode_offset)
                return False
            entry = self.registry.set_agent_type(agent_id, slot["agent_type"])
            # Log in as the stable character name (#291, slice 2/6), not
            # the incarnation id, so server-side scores/XP survive deaths.
            # The wrapped factory is what the supervisor stores in specs,
            # so PBT restarts keep the same character too. Falls back to
            # agent_id when the entry carries no character (pool full or
            # pre-#291 rows): identical to the old behavior.
            login = (entry.character if entry is not None else None) or agent_id
            # Enroll before the task starts so its first episode has a member.
            # The slot config seeds the genes PBT explores; an empty dict
            # made explore a no-op in the shipped path (#1767).
            self.enroll_pbt(agent_id, slot.get("hparams"))
            self._agent_saves[agent_id] = slot.get("save_hook")
            base_factory = slot["env_factory"]
            if login != agent_id:

                def env_factory(aid, _f=base_factory, _n=login):
                    return _f(_n)

            else:
                env_factory = base_factory
            policy_fn = slot["policy_fn"]
            learn_hook = slot.get("learn_hook")
            reward_hook = slot.get("reward_hook")
            policy_factory = slot.get("policy_factory")
            if self.pbt is not None and policy_factory is not None:
                # PBT needs weights per agent. A slot-wide policy would write
                # identical checkpoints for every member, so copying one
                # would never change the loser.
                try:
                    built = policy_factory(
                        entry.checkpoint_path if entry is not None else None,
                        self.pbt.hparams_for(agent_id),
                    )
                    if callable(built):
                        policy_fn = built
                    else:
                        policy_fn, learn_hook, reward_hook = built
                except Exception:
                    pass
            started = await self.supervisor.start_agent(
                agent_id,
                env_factory,
                policy_fn,
                step_timeout=slot.get("step_timeout"),
                policy_timeout=slot.get("policy_timeout"),
                policy_factory=policy_factory,
                learn_hook=learn_hook,
                reward_hook=reward_hook,
                episode_offset=episode_offset,
                telemetry=self.telemetry,
                # Faults of a PBT-rebuilt policy are charged to the slot's
                # shared closure, which _next_slot consults (#1355).
                fault_policy_fn=slot["policy_fn"],
            )
            if not started:
                self._agent_saves.pop(agent_id, None)
                self._retire_or_defer(agent_id, episode_offset)
                return False
            self._agent_slots[agent_id] = env_factory
        except RegistryBusy:
            # A peer's save holds the lock. The row stays for the retry
            # pass; retiring a healthy agent over contention is worse. A
            # claim already taken keeps the row out of that scan, so hold
            # it here instead.
            if claimed:
                self._defer_start(agent_id, episode_offset)
            return False
        except Exception as e:
            try:
                self.metrics.log("spawn_error", agent_id=agent_id, error=str(e)[-300:])
            except Exception:
                pass
            self._retire_or_defer(agent_id, episode_offset)
            return False
        # Bound crash loss: a kill that skips unwinding still leaves a
        # resumable row table on disk (#1826). Outside the try, so a failed
        # snapshot cannot retire an agent that started.
        try:
            self.registry.save_snapshot()
        except Exception:
            pass
        return True

    def _floor_env_factory(self, base, floor):
        """Wrap a per-agent factory with the spawn target for a floor move."""
        if floor.startswith("d") and floor[1:].isdigit():
            try:
                from server import DUNGEON_ENTRANCE_ROOM
            except ImportError:
                DUNGEON_ENTRANCE_ROOM = "graveyard"
            # Dungeon floors have no spawn room; the entrance is the closest
            # reachable target for the agent's next episode.
            spawn_room = DUNGEON_ENTRANCE_ROOM
        else:
            spawn_room = floor

        def factory(agent_id):
            env = base(agent_id)
            env.spawn_room = spawn_room
            return env

        return factory

    def _drop_finished_agents(self):
        """Forget the per-agent maps once an agent is no longer alive.

        Agent ids are never reused, so a dead id can never start again and
        its env factory and save hook would otherwise be kept for the life
        of the process under churn (#1533).
        """
        for agent_id in set(self._agent_slots) | set(self._agent_saves):
            entry = self.registry.get(agent_id)
            if entry is None or not entry.alive:
                self._agent_slots.pop(agent_id, None)
                self._agent_saves.pop(agent_id, None)

    async def _apply_moves(self, moves):
        """Restart moved agents on their new floors; return applied moves."""
        applied = []
        for aid, old, new in moves:
            base = self._agent_slots.get(aid)
            if base is None:
                continue
            factory = self._floor_env_factory(base, new)
            # A floor move is a restart like any other: the rebuilt policy
            # must carry the member's mutated genes, not the slot defaults
            # (#1354).
            hparams = self.pbt.hparams_for(aid) if self.pbt is not None else None
            if hparams is not None:
                restarted = await self.supervisor.restart_agent(
                    aid, hparams=hparams, env_factory=factory
                )
            else:
                restarted = await self.supervisor.restart_agent(
                    aid, env_factory=factory
                )
            if not restarted:
                self._agent_slots.pop(aid, None)
                self.mixer.remove_agent(aid)
                entry = self.registry.get(aid)
                # A refusal can leave the old task running; re-add only then.
                # A failed start marks the row dead, and re-adding it would
                # leave a corpse in the mixer that reap() cannot see (#1769).
                if entry is not None and entry.alive:
                    self.mixer.assign_one(aid, floor=old)
                continue
            self.mixer.remove_agent(aid)
            self.mixer.assign_one(aid, floor=new)
            applied.append((aid, old, new))
        return applied

    async def _resume_live_entries(self):
        """Restart tasks for entries restored by registry.load() (#995).

        A stop/save leaves entries alive; without a task they still occupy
        the cap and the startup wave then stops at "Registry full".
        Rehydrate each one with its goal, character, checkpoint and a fresh
        episode lifetime, then let run() spawn only the missing slots.
        Rows a peer owns stay queued in `_unclaimed`: its lease may lapse or
        be released later in this run (#1807).
        """
        if not self._slots:
            # Track-only mode supervises nothing, so the loaded rows keep
            # their state instead of being retired by a start that cannot run
            # (#1950).
            return
        if self._resume_taken:
            # A second run() on this object must restart the live population:
            # the first run consumed the init snapshot and spawned rows it
            # never saw (#1766).
            self._pending_resume = [
                a.agent_id
                for a in self.registry.alive_agents()
                if a.agent_id not in self._agent_slots
            ]
        self._resume_taken = True
        pending, self._pending_resume = self._pending_resume, []
        for agent_id in pending:
            try:
                resumed = await self._resume_one(agent_id)
            except RuntimeError as e:
                # A peer's save holds the shared registry lock. Keep the row
                # queued for the retry pass instead of ending startup (#2014).
                print(f"[conductor] resume of {agent_id} deferred: {e}")
                resumed = False
            if not resumed:
                self._unclaimed.append(agent_id)

    async def _resume_one(self, agent_id):
        """Resume one restored row. False while a peer conductor owns it."""
        if agent_id in self._agent_slots:
            # Already running here, queued by an earlier run: a second start
            # would be refused and the row then marked dead (#1766 review).
            return True
        entry = self.registry.get(agent_id)
        if entry is None or not entry.alive:
            return True
        if not self.registry.claim_agent(agent_id, self._owner_id):
            # Running it here would charge the same agent twice (#1807).
            return False
        self.churn.seed_lifetime(agent_id)
        if not await self._maybe_start(
            agent_id, episode_offset=entry.episodes, claimed=True
        ):
            # The claim is held, so a failed start deferred or retired it.
            return True
        await self._resume_started(agent_id, entry)
        return True

    async def _resume_started(self, agent_id, entry):
        """Report a resumed row that just got a task, then reload its weights."""
        self._log_metric(
            self.metrics.log_agent_spawn, agent_id, entry.agent_type, entry.branch
        )
        self.mixer.assign_one(agent_id)
        if not entry.checkpoint_path or not Path(entry.checkpoint_path).is_file():
            return
        # The slot's plugin loads its own checkpoint; the agent's saved
        # weights live at entry.checkpoint_path and need a rebuild.
        hparams = self.pbt.hparams_for(agent_id) if self.pbt is not None else None
        if not await self.supervisor.restart_agent(agent_id, hparams=hparams):
            self._retire_or_defer(agent_id, entry.episodes)
            await self.supervisor.stop_agent(agent_id)
            self.mixer.remove_agent(agent_id)
            # The task is gone, so its slot must not hide the deferred row
            # from the retry pass (#2139).
            self._agent_slots.pop(agent_id, None)
            self._agent_saves.pop(agent_id, None)

    async def _retry_unclaimed(self):
        """Retry peer-owned rows; a lapsed or released lease frees them.

        The scan adds rows a peer created after this conductor's startup
        snapshot, so a survivor adopts them once that peer exits (#1807).
        """
        for agent_id in self.registry.claimable_agents():
            if agent_id in self._agent_slots or agent_id in self._unclaimed:
                continue
            self._unclaimed.append(agent_id)
        retry, self._unclaimed = self._unclaimed, []
        for agent_id in retry:
            if not await self._resume_one(agent_id):
                self._unclaimed.append(agent_id)
        for agent_id, episode_offset in list(self._deferred_starts.items()):
            if agent_id in self._agent_slots:
                del self._deferred_starts[agent_id]
                continue
            entry = self.registry.get(agent_id)
            if entry is None or not entry.alive:
                del self._deferred_starts[agent_id]
                continue
            if not await self._maybe_start(agent_id, episode_offset=episode_offset):
                entry = self.registry.get(agent_id)
                if entry is None or not entry.alive:
                    del self._deferred_starts[agent_id]
                continue
            del self._deferred_starts[agent_id]
            await self._resume_started(agent_id, entry)

    async def _owner_heartbeat(self, interval):
        """Keep this conductor's registry lease alive for the whole run.

        Runs beside the main loop, so a startup wave or a pause cannot let
        the lease lapse. A lapsed lease is reclaimed per running agent; a
        row a peer took over meanwhile is stopped here rather than charged
        twice (#1807).
        """
        while True:
            await asyncio.sleep(interval)
            try:
                if self.registry.refresh_owner(self._owner_id) is False:
                    await self._reclaim_lease()
            except Exception as e:
                self._log_metric(
                    self.metrics.log, "owner_refresh_error", error=str(e)[-300:]
                )

    async def _reclaim_lease(self):
        """After a lapsed lease, keep only rows no peer has claimed."""
        for agent_id in list(self._agent_slots):
            if self.registry.claim_agent(agent_id, self._owner_id):
                continue
            self._log_metric(self.metrics.log, "owner_lost", agent_id=agent_id)
            self.supervisor.note_lease_lost(agent_id)
            try:
                await self.supervisor.stop_agent(agent_id)
            finally:
                self.mixer.remove_agent(agent_id)
                self._agent_slots.pop(agent_id, None)
                self._agent_saves.pop(agent_id, None)
                # The peer owns the row now. Leaving it in these books would
                # let a later PBT round rank it and copy weights over the
                # peer's checkpoint (#1862).
                self.churn.forget(agent_id)
                if self.pbt is not None:
                    self.pbt.drop(agent_id)

    def report_fitness(self, agent_id, fitness, episodes=1, vector=None):
        """Feed an evaluation result into the PBT population (no-op when
        PBT is disabled). Agents must be enrolled first (see enroll_pbt).
        A per-step reward `vector` makes fitness goal-weighted (#288)."""
        if self.pbt is not None:
            self.pbt.report(agent_id, fitness, episodes, vector=vector)

    def enroll_pbt(self, agent_id, hparams=None):
        """Enroll a registered agent in the PBT population."""
        if self.pbt is not None:
            self.pbt.register(agent_id, hparams)

    async def _reload_checkpoints(self):
        try:
            changed = self._watcher.poll()
        except Exception as e:
            self._log_metric(
                self.metrics.log, "checkpoint_reload_error", error=str(e)[-300:]
            )
            return
        for path, digest in changed:
            retry = False
            path = canonical_path(path)
            for entry in self.registry.alive_agents():
                entry_path = canonical_path(entry.checkpoint_path)
                if entry_path != path:
                    continue
                if self.registry.owned_elsewhere(entry.agent_id, self._owner_id):
                    # A peer conductor runs this row. Its restart is refused
                    # here, so requeueing the path would retry and log it
                    # forever (#1877).
                    continue
                # A watcher reload must carry PBT's current genes, or an
                # exploit's checkpoint copy undoes them (#849).
                hparams = (
                    self.pbt.hparams_for(entry.agent_id)
                    if self.pbt is not None
                    else None
                )
                try:
                    if hparams is not None:
                        restarted = await self.supervisor.restart_agent(
                            entry.agent_id, hparams=hparams
                        )
                    else:
                        restarted = await self.supervisor.restart_agent(entry.agent_id)
                except Exception as e:
                    retry = True
                    self._log_metric(
                        self.metrics.log,
                        "checkpoint_reload_error",
                        agent_id=entry.agent_id,
                        path=path,
                        error=str(e)[-300:],
                    )
                    continue
                if not restarted:
                    # A refused restart keeps the change visible only while a
                    # task could still consume it: requeueing a row with no
                    # supervised task retries and logs it on every poll
                    # forever (#2034).
                    retry = retry or self.supervisor.has_agent(entry.agent_id)
                self._log_metric(
                    self.metrics.log,
                    "checkpoint_reload",
                    agent_id=entry.agent_id,
                    path=path,
                    sha256=digest,
                    restarted=restarted,
                )
                if restarted and self.structured_log is not None:
                    self.structured_log.log(
                        "checkpoint_reload",
                        ids=[entry.agent_id],
                        path=path,
                        sha256=digest,
                    )
            if retry:
                # The watcher already committed this file as seen; put it
                # back so the next poll retries the refused restart (#1353).
                self._watcher.requeue(path)

    def _log_metric(self, write, *args, **kwargs):
        """Write one metric event, ignoring a failing writer.

        A full disk, a permission error or a rotated segment held open
        must not end the run: buffered events stay for a later retry, and
        teardown already treats the writer as best effort (#1949, #1953).
        """
        try:
            return write(*args, **kwargs)
        except Exception:
            return None

    async def run(self, duration_seconds=3600, wave_size=10, wave_delay=5.0):
        """Run the conductor for a fixed duration.

        Stage 1 defaults: 50 agents, 1-hour soak, waves of 10.
        """
        self.lifecycle.start()
        self._start_time = time.time()
        heartbeat = None
        interval = self.registry.owner_refresh_interval
        if interval:
            heartbeat = asyncio.create_task(self._owner_heartbeat(interval))
        try:
            await self._run_loop(duration_seconds, wave_size, wave_delay)
        except asyncio.CancelledError:
            # Ctrl-C under asyncio.run cancels this task. Classify it here:
            # Soak's handler runs only after gather has waited for this task,
            # so a stop(reason) there would arrive too late.
            self.lifecycle.stop("interrupted")
            raise
        finally:
            # Ctrl-C under asyncio.run cancels this task, and a crash unwinds
            # here too: both skip the loop exit, so the run's record (registry
            # row, buffered metrics) is written from finally, not the happy
            # path. stop() keeps the first reason, so an interrupt is not
            # overwritten by this teardown request.
            self.lifecycle.stop("run ended")
            # Capture the supervisor's last live state before stop_all empties
            # it: after teardown every status reads running=0, which is true but
            # useless for a report (#1604).
            self.supervisor_at_end = self.supervisor.status()
            try:
                await self.supervisor.stop_all()
            finally:
                # Nothing runs after stop_all, so the per-agent maps go too.
                self._agent_slots.clear()
                self._agent_saves.clear()
                # A second Ctrl-C can cancel stop_all itself: the record is
                # written even then.
                try:
                    self.registry.save()
                except Exception as e:
                    # Teardown still completes: a failed final save must not
                    # keep the lease, the buffered metrics or the lifecycle
                    # open (#1876). The same disk usually breaks the metrics
                    # writer, so the report itself is best effort (#1949).
                    try:
                        self.metrics.log("registry_save_error", error=str(e)[-300:])
                    except Exception:
                        pass
                if heartbeat is not None:
                    heartbeat.cancel()
                    try:
                        await heartbeat
                    except asyncio.CancelledError:
                        pass
                    except Exception as e:
                        # Defensive: a heartbeat task that dies for any
                        # reason must not skip the release and the flush.
                        self._log_metric(
                            self.metrics.log, "heartbeat_error", error=str(e)[-300:]
                        )
                # Tasks are stopped, so a peer may resume these rows now.
                try:
                    self.registry.release_owner(self._owner_id)
                except Exception as e:
                    # A lost Redis connection fails the DELETE. The lease
                    # lapses on its own, and the buffered metrics and the
                    # lifecycle record still have to land (#2033).
                    self._log_metric(
                        self.metrics.log,
                        "release_owner_error",
                        error=str(e)[-300:],
                    )
                try:
                    self.metrics.flush()
                except Exception:
                    # A full disk breaks the flush as well; the lifecycle
                    # must still finish (#1949, #1953).
                    pass
                self.lifecycle.finish()
                self.close()
        elapsed = time.time() - self._start_time
        # The registry may still be unreachable after teardown (#2162). Its
        # final read is evidence for the report, not part of the lifecycle.
        try:
            alive = self.registry.snapshot()["alive"]
        except Exception:
            alive = None
        if alive is None:
            print(f"[conductor] Run complete: {elapsed:.0f}s, registry unavailable")
        else:
            print(f"[conductor] Run complete: {elapsed:.0f}s, {alive} agents alive")
        if self.structured_log is not None:
            fields = {"elapsed": round(elapsed, 3)}
            if alive is not None:
                fields["alive"] = alive
            self.structured_log.log("run_complete", scope="conductor", **fields)

    async def _run_loop(self, duration_seconds, wave_size, wave_delay):
        """Startup waves, then the churn/rebalance/PBT main loop."""
        target = self.registry.max_agents
        # No slots is track-only mode: nothing is supervised, so the loop
        # must not spawn agents (#1950).
        track_only = not self._slots

        print(f"[conductor] Starting up to {target} agents in waves of {wave_size}...")
        if self.structured_log is not None:
            self.structured_log.log("startup", target=target, wave_size=wave_size)
        if self._startup_registry_pending:
            # A peer held the lock at construction (#2143). Nothing has
            # started yet, so replaying the remaining steps here is safe,
            # and this is the last point where a reset cannot wipe live
            # rows. Like the run loop, keep retrying while the lock is
            # transiently held.
            waited = 0.0
            while not self._run_registry_startup():
                if self.lifecycle.stopping:
                    break
                await asyncio.sleep(1.0)
                waited += 1.0
                if int(waited) % 30 == 0:
                    print(
                        f"[conductor] registry startup still locked " f"({waited:.0f}s)"
                    )
        await self._resume_live_entries()
        # A resumed task may already be finished (a short lifetime, a
        # one-step episode): reap before the wave counts capacity, or a
        # healthy spawn is refused and then marked dead (#2055).
        await self.supervisor.reap()
        self._drop_finished_agents()
        needed = (
            0
            if track_only or self.churn.replaying
            else max(0, target - len(self.registry.alive_agents()))
        )
        wave_count = 0
        for delay in wave_startup(needed, wave_size, wave_delay, self.churn.rng):
            await self._wait_while_paused()
            if self.lifecycle.stopping:
                break
            await asyncio.sleep(delay)
            await self._wait_while_paused()
            if self.lifecycle.stopping:
                break
            try:
                agent_id = self.churn._spawn_one()
            except RuntimeError as e:
                # A peer filled the registry between the alive count and the
                # register. Churn tolerates that; the startup wave must not
                # abort the run for it (#2035).
                print(f"[conductor] Startup wave stopped: {e}")
                break
            entry = self.registry.get(agent_id)
            # Log + assign only for agents that actually started
            # (_maybe_start kills failed starts outright, #230).
            if entry and await self._maybe_start(agent_id):
                self._log_metric(
                    self.metrics.log_agent_spawn,
                    agent_id,
                    entry.agent_type,
                    entry.branch,
                )
                self.mixer.assign_one(agent_id)
            wave_count += 1
            if wave_count % wave_size == 0:
                alive = len(self.registry.alive_agents())
                print(f"[conductor] Wave complete: {alive}/{target} agents alive")
                self._log_metric(
                    self.metrics.log_wave, wave_count // wave_size, wave_size, alive
                )
                if self.structured_log is not None:
                    self.structured_log.log(
                        "wave",
                        wave=wave_count // wave_size,
                        agents_added=wave_size,
                        total_alive=alive,
                    )

        print(
            f"[conductor] Startup complete: {len(self.registry.alive_agents())} agents"
        )

        # Main loop: churn + rebalance + PBT exploit/explore
        end_time = self._start_time + duration_seconds
        rebalance_interval = 60.0  # seconds between rebalance checks
        last_rebalance = time.time()
        last_pbt = time.time()
        retry_interval = 30.0  # how often peer-owned resume rows are retried
        last_retry = time.time()
        snapshot_interval = 300.0  # bounds what a hard kill can lose (#1826)
        last_snapshot = time.time()

        while not self.lifecycle.stopping and time.time() < end_time:
            await asyncio.sleep(1.0)
            now = time.time()
            if now - last_snapshot >= snapshot_interval:
                # Keep persisting while paused too: live tasks still record
                # episodes into the registry. A transient disk error skips
                # this snapshot instead of ending the run (#1867).
                try:
                    self.registry.save_snapshot()
                except Exception as e:
                    try:
                        self.metrics.log("snapshot_error", error=str(e)[-300:])
                    except Exception:
                        pass
                last_snapshot = now
            if self.lifecycle.paused:
                continue
            # Reap before any start attempt: a just-expired task still counts
            # against max_concurrent and would refuse a healthy spawn (#1954).
            await self.supervisor.reap()
            self._drop_finished_agents()
            if not track_only and now - last_retry >= retry_interval:
                try:
                    await self._retry_unclaimed()
                except Exception as e:
                    self._log_metric(
                        self.metrics.log, "resume_retry_error", error=str(e)[-300:]
                    )
                last_retry = now

            if not track_only:
                # Churn: spawn new agents, kill expired ones
                arrived = self.churn.tick(1.0)
                for aid in arrived:
                    entry = self.registry.get(aid)
                    if entry and await self._maybe_start(aid):
                        self._log_metric(
                            self.metrics.log_agent_spawn,
                            aid,
                            entry.agent_type,
                            entry.branch,
                        )
                        self.mixer.assign_one(aid)

            if self._watcher is not None:
                await self._reload_checkpoints()

            if now - last_rebalance >= rebalance_interval:
                moves = self.mixer.rebalance()
                if moves:
                    applied = await self._apply_moves(moves)
                    self._log_metric(self.metrics.log_rebalance, moves)
                    if applied:
                        self._log_metric(
                            self.metrics.log,
                            "rebalance_applied",
                            moves=[
                                {"agent": a, "from": f, "to": t} for a, f, t in applied
                            ],
                        )
                    if self.structured_log is not None:
                        self.structured_log.log(
                            "rebalance", moves=moves, applied=applied
                        )
                last_rebalance = now

            # Periodic PBT exploit/explore (no-op when disabled)
            if self.pbt is not None and now - last_pbt >= self._pbt_interval:
                self.pbt.prune(e.agent_id for e in self.registry.alive_agents())
                ops = self.pbt.step()
                await self._apply_pbt_ops(ops)
                if ops:
                    print(
                        f"[conductor] PBT: {len(ops)} exploit(s) "
                        + ", ".join(f"{o['loser']}<-{o['winner']}" for o in ops)
                    )
                    if self.structured_log is not None:
                        self.structured_log.log(
                            "pbt_exploit",
                            ids=[o["loser"] for o in ops],
                            ops=ops,
                        )
                        self.structured_log.log(
                            "promotion",
                            ids=[o["loser"] for o in ops],
                            ops=len(ops),
                        )
                last_pbt = now

            alive = len(self.registry.alive_agents())
            if not track_only and alive < target * 0.8:
                print(f"[conductor] Low agent count: {alive}/{target}")

    async def _wait_while_paused(self):
        """Hold a startup wave while the run is paused (stop still exits)."""
        while self.lifecycle.paused:
            await asyncio.sleep(0.5)

    def stop(self, reason="stop requested"):
        """Request shutdown; run()'s teardown records the end."""
        return self.lifecycle.stop(reason)

    def close(self):
        """Drop the base-dir run marker; safe to call twice."""
        if self._run_marker is not None:
            self._run_marker.release()
            self._run_marker = None

    def pause(self):
        """Hold the run loop without tearing agents down.

        The duration is wall clock, so paused time still counts against it.
        """
        return self.lifecycle.pause()

    def resume(self):
        """Leave a pause."""
        return self.lifecycle.resume()

    def resume_baseline(self):
        """Per-agent counters the population carried at construction.

        A report of this run's own episodes (the soak) subtracts them, so a
        resumed population does not attribute the previous run's work to
        this one (#1879).
        """
        return dict(self._resume_baseline)

    def status(self):
        snap = self.registry.snapshot()
        by_type = {}
        for a in snap["agents"]:
            cell = by_type.setdefault(
                a["agent_type"], {"alive": 0, "episodes": 0, "reward": 0.0}
            )
            cell["episodes"] += a["episodes"]
            cell["reward"] += a.get("total_reward", a["mean_reward"] * a["episodes"])
            if a["alive"]:
                cell["alive"] += 1
        for cell in by_type.values():
            cell["mean_reward"] = round(cell["reward"] / max(1, cell["episodes"]), 4)
            del cell["reward"]
        return {
            "running": self._running,
            "state": self.lifecycle.state.value,
            "stop_reason": self.lifecycle.stop_reason,
            "uptime": time.time() - self._start_time if self._start_time else 0,
            "registry": snap,
            "by_type": by_type,
            "supervisor": self.supervisor.status(),
            "supervisor_at_end": self.supervisor_at_end,
            "mixer": self.mixer.snapshot(),
            "pbt": self.pbt.snapshot() if self.pbt is not None else None,
        }

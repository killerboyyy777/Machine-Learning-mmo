"""Conductor integration: supervised episodes flow end to end (no server).

Run from the repo root:  python tests/test_conductor_run.py
Covers the composition unit tests skip: Supervisor records episodes +
feeds the mixer + writes episode metrics rows (#210) + fires the churn
episode hook; Conductor.run performs wave startup, churn turnover, and
persists the registry -- all against fake envs.
"""

import asyncio
import json
import os
import sys
import tempfile
import time
from unittest import mock

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml.conductor import (
    ChurnManager,
    Conductor,
    MetricsLogger,
    Mixer,
    Registry,
    Supervisor,
)


class FakeEnv:
    """Two-step episodes, then done. No network, no sleeps."""

    def __init__(self):
        self._state = {}
        self._n = 0

    async def reset(self):
        await asyncio.sleep(0)  # yield like a real (network) env does --
        # without this the task loop never yields and starves the loop
        self._n = 0
        return {"obs": 0}

    async def step(self, action):
        await asyncio.sleep(0)  # yield, see reset()
        self._n += 1
        return ({"obs": self._n}, 1.0, True, {})


async def _supervisor_flow(tmpdir):
    reg = Registry(os.path.join(tmpdir, "reg"), max_agents=5)
    mx = Mixer(reg, ["town_square"])
    mlog = MetricsLogger(os.path.join(tmpdir, "m.jsonl"))
    cm = ChurnManager(reg)
    sup = Supervisor(reg, mixer=mx, metrics=mlog, episode_hook=cm.report_episode)
    for aid in ("k1", "k2", "k3"):
        reg.register(aid, "linear")
        if aid != "k3":
            cm._lifetimes[aid] = 1  # one episode each, then churn death
        await sup.start_agent(aid, lambda i: FakeEnv(), lambda o, a: 0, max_steps=5)
    deadline = time.monotonic() + 5.0
    while not (reg.get("k1").episodes >= 1 and reg.get("k2").episodes >= 1):
        assert time.monotonic() < deadline, "supervised episodes did not finish"
        await asyncio.sleep(0.01)
    assert reg.get("k1").alive is False  # hook-fired lifetime expiry
    assert await sup.reap() >= 1  # dead tasks reaped
    assert "k1" not in sup._specs and "k2" not in sup._specs
    assert "k3" in sup._specs  # live agent keeps its restart spec
    mlog.flush()
    rows = [json.loads(line) for line in open(os.path.join(tmpdir, "m.jsonl"))]
    kinds = [r["event"] for r in rows]
    assert "episode" in kinds, kinds  # #210: episode rows are actually written
    assert "agent_death" in kinds
    await sup.stop_all()
    assert sup.status()["running"] == 0
    assert not sup._specs
    print("SUPERVISOR_FLOW_OK")


async def _churn_expiry_stops_episode_loop(tmpdir):
    """#1218: an expired agent must not reset into another episode."""
    reg = Registry(os.path.join(tmpdir, "expiry"), max_agents=2)
    aid = "expire-1"
    reg.register(aid, "linear")
    churn = ChurnManager(reg, arrivals_per_minute=0)
    churn._next_arrival = float("inf")
    churn._lifetimes[aid] = 1

    resets = []
    actions = []

    class CountingEnv(FakeEnv):
        async def reset(self):
            resets.append(1)
            return await super().reset()

    def policy(obs, agent_id):
        actions.append(1)
        return 0

    sup = Supervisor(reg, episode_hook=churn.report_episode)
    assert await sup.start_agent(aid, lambda i: CountingEnv(), policy) is True
    for _ in range(100):
        task = sup._tasks.get(aid)
        if task is not None and task.task.done():
            break
        await asyncio.sleep(0.01)
    task = sup._tasks[aid]
    assert task.task.done(), "expired agent kept running"
    assert task.episodes == 1, task.episodes
    assert len(resets) == 1, resets
    assert len(actions) == 1, actions
    assert reg.get(aid).alive is False
    # The idle task stays for reap, which closes it and logs the death.
    assert await sup.reap() == 1
    assert aid not in sup._tasks
    await sup.stop_all()
    print("CHURN_EXPIRY_BOUNDARY_OK")


async def _failed_restart_no_ghost(tmpdir):
    """#1219: a failed restart must not leave a live row with no task."""
    reg = Registry(os.path.join(tmpdir, "restart-fail"), max_agents=20)
    churn = ChurnManager(
        reg,
        arrivals_per_minute=0,
        mean_lifetime_episodes=10**9,
        top_up_per_tick=1,
    )
    churn._next_arrival = float("inf")
    sup = Supervisor(reg, max_concurrent=20, episode_hook=churn.report_episode)
    doomed = [f"r{i}" for i in range(5)]
    calls = {}

    def factory(agent_id):
        if agent_id in doomed:
            calls[agent_id] = calls.get(agent_id, 0) + 1
            if calls[agent_id] > 1:
                raise RuntimeError("factory exploded on restart")
        return FakeEnv()

    for i in range(20):
        aid = doomed[i] if i < len(doomed) else f"ok{i}"
        reg.register(aid, "linear")
        assert await sup.start_agent(aid, factory, lambda o, a: 0) is True
    assert len(reg.alive_agents()) == len(sup._tasks) == 20
    for aid in doomed:
        assert await sup.restart_agent(aid) is False

    # Five failed restarts retire five rows: the 15/20 gate shape, with no
    # ghost left for reap and no spec stranded for a later restart.
    assert len(reg.alive_agents()) == len(sup._tasks) == 15
    for aid in doomed:
        assert reg.get(aid).alive is False
        assert aid not in sup._tasks and aid not in sup._specs
    assert await sup.reap() == 0

    # Churn refills one slot per tick and each fresh id can start, so the
    # cap recovers from 15/20 to 20/20 without a manual intervention.
    for _ in doomed:
        spawned = churn.tick(1.0)
        assert len(spawned) == 1, spawned
        new_id = spawned[0]
        assert new_id not in doomed
        assert (
            await sup.start_agent(new_id, lambda i: FakeEnv(), lambda o, a: 0) is True
        )
    assert len(reg.alive_agents()) == len(sup._tasks) == 20
    await sup.stop_all()
    print("RESTART_FAILURE_NO_GHOST_OK")


async def _replacement_task_survives_teardown(tmpdir):
    """#1426: the old task's teardown must not pop its replacement."""
    from ml.conductor.supervisor import AgentTask

    class DyingEnv(FakeEnv):
        def __init__(self):
            super().__init__()
            self.resets = 0

        async def reset(self):
            self.resets += 1
            if self.resets > 1:
                raise RuntimeError("env is gone")
            return await super().reset()

    reg = Registry(os.path.join(tmpdir, "replace"), max_agents=2)
    reg.register("repl", "linear")
    mx = Mixer(reg, ["town_square"])
    sup = Supervisor(reg, max_concurrent=2, mixer=mx)
    old = AgentTask("repl", DyingEnv(), lambda o, a: 0)
    replacement = object()
    # restart_agent already installed the replacement, its spec and its
    # mixer assignment while the old task was still unwinding its env.
    sup._tasks["repl"] = replacement
    sup._specs["repl"] = (
        lambda aid: DyingEnv(),
        lambda o, a: 0,
        2000,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    mx.assign_one("repl", "town_square")
    await sup._run_with_recovery(old)
    assert sup._tasks.get("repl") is replacement, "teardown dropped the replacement"
    assert "repl" in sup._specs, "teardown dropped the replacement's spec"
    assert "repl" in mx._floor_agents["town_square"], "teardown dropped the mixer slot"
    sup._tasks.clear()
    sup._specs.clear()
    print("REPLACEMENT_TASK_SURVIVES_OK")


async def _conductor_run(tmpdir):
    cond = Conductor(
        os.path.join(tmpdir, "cond"),
        max_agents=3,
        arrivals_per_minute=6000,
        mean_lifetime_episodes=2,
        runners=[
            {
                "env_factory": lambda i: FakeEnv(),
                "policy_fn": lambda o, a: 0,
                "weight": 1,
            }
        ],
        url="ws://localhost:9",
    )
    await cond.run(duration_seconds=4, wave_size=10, wave_delay=0.01)
    snap = cond.registry.snapshot()
    total_eps = sum(a["episodes"] for a in snap["agents"])
    assert snap["alive"] >= 1, snap
    assert total_eps >= 3, snap  # real episodes completed, not just spawns
    assert os.path.isfile(os.path.join(tmpdir, "cond", "registry", "registry.json"))
    rows = [
        json.loads(line) for line in open(os.path.join(tmpdir, "cond", "metrics.jsonl"))
    ]
    assert any(r["event"] == "episode" for r in rows)
    st = cond.status()
    assert st["supervisor"]["running"] == 0  # clean shutdown, no stray tasks
    print("CONDUCTOR_RUN_OK")


async def _conductor_cancel_saves(tmpdir):
    """Ctrl-C (task cancellation under asyncio.run) still writes the run's
    registry row and flushes buffered metrics (#1351)."""
    base = os.path.join(tmpdir, "cancel")
    cond = Conductor(
        base,
        max_agents=1,
        arrivals_per_minute=0,
        runners=[
            {
                "env_factory": lambda i: FakeEnv(),
                "policy_fn": lambda o, a: 0,
                "weight": 1,
            }
        ],
        url="ws://localhost:9",
        resume=False,
    )
    task = asyncio.ensure_future(
        cond.run(duration_seconds=30, wave_size=1, wave_delay=0)
    )
    await asyncio.sleep(0.3)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert cond._running is False
    assert os.path.isfile(os.path.join(base, "registry", "registry.json"))
    with open(os.path.join(base, "metrics.jsonl")) as f:
        assert "wave" in f.read(), "buffered metrics were lost"
    print("CONDUCTOR_CANCEL_OK")


async def _conductor_reset_all_teardown(tmpdir):
    # #1744: reset="all" deletes the registry root, and teardown still has to
    # save and flush. It used to raise, skip the flush and stay STOPPING.
    base = os.path.join(tmpdir, "reset-all")
    cond = Conductor(base, max_agents=0, reset="all", resume=False)
    await cond.run(duration_seconds=0, wave_size=1, wave_delay=0)
    assert cond.lifecycle.state == "stopped", cond.lifecycle.state
    assert os.path.isdir(os.path.join(base, "registry")), "registry root not restored"


async def _conductor_teardown_save_failure(tmpdir):
    # #1876: a failed final save must not skip the flush, the lease release
    # or the lifecycle finish.
    base = os.path.join(tmpdir, "save-failure")
    cond = Conductor(base, max_agents=0, arrivals_per_minute=0, resume=False)
    cond.metrics.log("buffered_event", value=1)
    released = []
    cond.registry.release_owner = released.append

    def failing_save(*args, **kwargs):
        raise OSError("disk full")

    cond.registry.save = failing_save
    await cond.run(duration_seconds=0, wave_size=1, wave_delay=0)
    assert cond.lifecycle.state == "stopped", cond.lifecycle.state
    assert released == [cond._owner_id], released
    assert cond.metrics._buffer == [], cond.metrics._buffer
    metrics_path = os.path.join(base, "metrics.jsonl")
    assert os.path.isfile(metrics_path)
    with open(metrics_path) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    assert any(r["event"] == "registry_save_error" for r in rows), rows


async def _conductor_teardown_metrics_failure(tmpdir):
    # #1949/#1953: a metrics write failure during teardown must not skip the
    # lease release or the lifecycle finish.
    for name, break_save in (("both", True), ("flush-only", False)):
        base = os.path.join(tmpdir, f"metrics-failure-{name}")
        cond = Conductor(base, max_agents=0, arrivals_per_minute=0, resume=False)
        released = []
        cond.registry.release_owner = released.append
        if break_save:

            def failing_save(*args, **kwargs):
                raise OSError("disk full")

            cond.registry.save = failing_save
        cond.metrics.buffer_size = 1

        def failing_write(event):
            raise OSError("disk full")

        cond.metrics._write_line = failing_write
        await cond.run(duration_seconds=0, wave_size=1, wave_delay=0)
        assert cond.lifecycle.state == "stopped", (name, cond.lifecycle.state)
        assert released == [cond._owner_id], (name, released)


async def _conductor_resume(tmpdir):
    d = os.path.join(tmpdir, "resume")
    c1 = Conductor(d, max_agents=3)
    aid = c1.churn._spawn_one()
    goal = dict(c1.registry.get(aid).goal or {})
    c1.registry.save()
    # resume=True (default): the next Conductor on the same dir picks up
    # the previous population with goals and parents intact.
    c2 = Conductor(d, max_agents=3)
    assert c2._pending_resume == [aid]  # loaded, but no task until run()
    got = c2.registry.get(aid)
    assert got is not None and got.goal == goal
    assert got.parent_id == c1.registry.get(aid).parent_id
    assert c2.registry.load_lineage(aid)["goal"] == goal
    # resume=False: guaranteed-fresh population even when a save exists.
    c3 = Conductor(d, max_agents=3, resume=False)
    assert c3.registry.snapshot()["total"] == 0
    print("CONDUCTOR_RESUME_OK")


def _live_ids(base):
    with open(os.path.join(base, "registry", "registry.json")) as fh:
        data = json.load(fh)
    return [a["agent_id"] for a in data["agents"] if a["alive"]]


async def _conductor_resume_restarts_tasks(tmpdir):
    """A second run restarts saved agents and fills only missing slots."""
    base = os.path.join(tmpdir, "resume-tasks")

    def runner():
        return {
            "env_factory": lambda i: FakeEnv(),
            "policy_fn": lambda o, a: 0,
            "weight": 1,
        }

    first = Conductor(
        base,
        max_agents=3,
        arrivals_per_minute=0,
        mean_lifetime_episodes=1000000,
        runners=[runner()],
        url="ws://localhost:9",
        resume=False,
    )
    await first.run(duration_seconds=1, wave_size=10, wave_delay=0.01)
    saved = _live_ids(base)
    assert len(saved) == 3, saved
    characters = {
        a["agent_id"]: a["character"]
        for a in first.registry.snapshot()["agents"]
        if a["alive"]
    }

    second = Conductor(
        base,
        max_agents=3,
        arrivals_per_minute=0,
        mean_lifetime_episodes=1000000,
        runners=[runner()],
        url="ws://localhost:9",
    )
    observed = []

    async def poll():
        for _ in range(100):
            observed.append(second.supervisor.status()["running"])
            await asyncio.sleep(0.02)

    await asyncio.gather(
        second.run(duration_seconds=2, wave_size=10, wave_delay=0.01), poll()
    )
    assert max(observed) >= len(saved), observed
    assert set(_live_ids(base)) == set(saved)  # no fresh full wave, no registry-full
    assert set(saved) <= set(second.churn._lifetimes)  # fresh episode lifetimes
    assert {
        aid: second.registry.get(aid).character for aid in saved
    } == characters  # stable login names survived the restart

    third = Conductor(
        base,
        max_agents=5,
        arrivals_per_minute=0,
        mean_lifetime_episodes=1000000,
        runners=[runner()],
        url="ws://localhost:9",
    )
    await third.run(duration_seconds=1, wave_size=10, wave_delay=0.01)
    grown = _live_ids(base)
    assert len(grown) == 5 and set(saved) <= set(grown), grown

    # Negative control: a persisted dead entry gets no task; only the gap
    # is refilled by a fresh spawn, and the alive count stays at the cap.
    reg_path = os.path.join(base, "registry", "registry.json")
    with open(reg_path) as fh:
        data = json.load(fh)
    dead = next(a["agent_id"] for a in data["agents"] if a["alive"])
    for row in data["agents"]:
        if row["agent_id"] == dead:
            row["alive"] = False
    with open(reg_path, "w") as fh:
        json.dump(data, fh)
    fourth = Conductor(
        base,
        max_agents=5,
        arrivals_per_minute=0,
        mean_lifetime_episodes=1000000,
        runners=[runner()],
        url="ws://localhost:9",
    )
    observed_dead = []

    async def poll_dead():
        for _ in range(100):
            observed_dead.append(fourth.supervisor.status()["running"])
            await asyncio.sleep(0.02)

    await asyncio.gather(
        fourth.run(duration_seconds=2, wave_size=10, wave_delay=0.01), poll_dead()
    )
    final = _live_ids(base)
    assert len(final) == 5 and dead not in final, final
    assert (set(grown) - {dead}) <= set(final), final
    assert max(observed_dead) >= 4, observed_dead
    print("CONDUCTOR_RESUME_TASKS_OK")


async def _conductor_second_run_restarts(tmpdir):
    """A second run() on the same object restarts the live population (#1766)."""
    base = os.path.join(tmpdir, "second-run")

    def runner():
        return {
            "env_factory": lambda i: FakeEnv(),
            "policy_fn": lambda o, a: 0,
            "weight": 1,
        }

    cond = Conductor(
        base,
        max_agents=2,
        arrivals_per_minute=0,
        mean_lifetime_episodes=1000000,
        runners=[runner()],
        url="ws://localhost:9",
        resume=False,
    )
    starts = []
    real_start = cond.supervisor.start_agent

    async def counting_start(*args, **kwargs):
        starts.append(args[0] if args else kwargs.get("agent_id"))
        return await real_start(*args, **kwargs)

    cond.supervisor.start_agent = counting_start
    with mock.patch("ml.conductor.churn.geometric_lifetime", return_value=10**9):
        await cond.run(duration_seconds=1, wave_size=10, wave_delay=0.01)
        assert len(starts) == 2, starts
        starts.clear()
        await cond.run(duration_seconds=1, wave_size=10, wave_delay=0.01)
    assert len(starts) == 2, starts
    # The guard must not turn --no-resume into resume on the first run.
    no_resume = Conductor(
        base,
        max_agents=2,
        arrivals_per_minute=0,
        mean_lifetime_episodes=1000000,
        runners=[runner()],
        url="ws://localhost:9",
        resume=False,
    )
    assert no_resume._pending_resume == []
    print("CONDUCTOR_SECOND_RUN_OK")


async def _conductor_snapshot_mid_run(tmpdir):
    """A started agent is persisted mid-run, not only at shutdown (#1826)."""
    base = os.path.join(tmpdir, "crash-snapshot")

    def runner():
        return {
            "env_factory": lambda i: FakeEnv(),
            "policy_fn": lambda o, a: 0,
            "weight": 1,
        }

    cond = Conductor(
        base,
        max_agents=1,
        arrivals_per_minute=0,
        runners=[runner()],
        url="ws://localhost:9",
        resume=False,
    )
    task = asyncio.ensure_future(
        cond.run(duration_seconds=30, wave_size=1, wave_delay=0)
    )
    reg = os.path.join(base, "registry", "registry.json")
    try:
        for _ in range(100):
            if os.path.isfile(reg):
                break
            await asyncio.sleep(0.02)
        assert os.path.isfile(reg), "row table not persisted while the run was live"
        with open(reg) as fh:
            rows = json.load(fh)["agents"]
        assert rows and all(a["alive"] for a in rows), rows
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    print("CONDUCTOR_MIDRUN_SNAPSHOT_OK")


async def _snapshot_error_does_not_end_run(tmpdir):
    """#1867: a transient snapshot OSError skips one snapshot, not the run."""
    import ml.conductor.conductor as conductor_module

    base = os.path.join(tmpdir, "snapshot-error")
    cond = Conductor(
        base,
        max_agents=0,
        arrivals_per_minute=0,
        runners=[
            {
                "env_factory": lambda i: FakeEnv(),
                "policy_fn": lambda o, a: 0,
                "weight": 1,
            }
        ],
        url="ws://localhost:9",
        resume=False,
    )
    calls = []

    def boom():
        calls.append(1)
        raise OSError(28, "No space left on device")

    cond.registry.save_snapshot = boom
    clock = {"t": 1.0}
    real_time = conductor_module.time.time

    def fake_time():
        clock["t"] += 400.0
        return clock["t"]

    conductor_module.time.time = fake_time
    try:
        # The jump per call makes the loop take one iteration: long enough
        # to hit the 300 s snapshot interval, short enough to end.
        await cond.run(duration_seconds=2500, wave_size=1, wave_delay=0)
    finally:
        conductor_module.time.time = real_time
    assert calls, "the periodic snapshot never ran"
    assert cond.lifecycle.state == "stopped", cond.lifecycle.state
    print("CONDUCTOR_SNAPSHOT_ERROR_OK")


async def _metrics_error_does_not_end_run(tmpdir):
    """#2032: a failing metrics writer ends no run."""
    base = os.path.join(tmpdir, "metrics-error")
    cond = Conductor(
        base,
        max_agents=1,
        arrivals_per_minute=0,
        runners=[
            {
                "env_factory": lambda i: FakeEnv(),
                "policy_fn": lambda o, a: 0,
                "weight": 1,
            }
        ],
        url="ws://localhost:9",
        resume=False,
    )
    failures = []

    def boom(*args, **kwargs):
        failures.append(1)
        raise OSError(28, "No space left on device")

    cond.metrics.log = boom
    await cond.run(duration_seconds=2, wave_size=1, wave_delay=0)
    assert failures, "the metrics writer was never called"
    assert cond.lifecycle.state == "stopped", cond.lifecycle.state
    print("CONDUCTOR_METRICS_ERROR_OK")


async def _teardown_survives_owner_errors(tmpdir):
    """#2033: a failing release_owner or heartbeat still flushes and finishes."""
    for name in ("release", "heartbeat"):
        base = os.path.join(tmpdir, f"teardown-{name}")
        cond = Conductor(
            base,
            max_agents=0,
            arrivals_per_minute=0,
            runners=[
                {
                    "env_factory": lambda i: FakeEnv(),
                    "policy_fn": lambda o, a: 0,
                    "weight": 1,
                }
            ],
            url="ws://localhost:9",
            resume=False,
        )
        releases = []
        real_release = cond.registry.release_owner
        if name == "release":

            def boom(owner, releases=releases):
                releases.append(owner)
                raise OSError(28, "No space left on device")

            cond.registry.release_owner = boom
        else:

            def release(owner, releases=releases, real_release=real_release):
                releases.append(owner)
                return real_release(owner)

            cond.registry.release_owner = release

            async def dead_heartbeat(interval):
                raise OSError(28, "No space left on device")

            cond._owner_heartbeat = dead_heartbeat
            cond.registry.owner_refresh_interval = 0.001
        flushed = []
        real_flush = cond.metrics.flush

        def flush(flushed=flushed, real_flush=real_flush):
            flushed.append(1)
            return real_flush()

        cond.metrics.flush = flush
        await cond.run(duration_seconds=1, wave_size=1, wave_delay=0)
        assert cond.lifecycle.state == "stopped", (name, cond.lifecycle.state)
        assert flushed, (name, "metrics were not flushed")
        assert releases, (name, "release_owner was skipped")
        with open(cond.metrics.path) as fh:
            events = [json.loads(line) for line in fh if line.strip()]
        expected = "release_owner_error" if name == "release" else "heartbeat_error"
        assert any(r.get("event") == expected for r in events), (name, events)
    print("CONDUCTOR_TEARDOWN_ERRORS_OK")


async def _startup_wave_tolerates_full_registry(tmpdir):
    """#2035: a peer filling the registry mid-wave does not abort startup."""
    base = os.path.join(tmpdir, "startup-full")
    cond = Conductor(
        base,
        max_agents=3,
        arrivals_per_minute=0,
        runners=[
            {
                "env_factory": lambda i: FakeEnv(),
                "policy_fn": lambda o, a: 0,
                "weight": 1,
            }
        ],
        url="ws://localhost:9",
        resume=False,
    )
    real_register = cond.registry.register
    calls = []

    def register(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("Registry full (3 agents)")
        return real_register(*args, **kwargs)

    cond.registry.register = register
    await cond.run(duration_seconds=1.5, wave_size=1, wave_delay=0)
    assert calls, "the wave never spawned"
    assert cond.lifecycle.state == "stopped", cond.lifecycle.state
    print("STARTUP_WAVE_FULL_OK")


async def _startup_reaps_before_spawning(tmpdir):
    """#2055: the startup wave reaps expired tasks before it counts capacity."""
    base = os.path.join(tmpdir, "startup-reap")
    cond = Conductor(
        base,
        max_agents=1,
        arrivals_per_minute=0,
        runners=[
            {
                "env_factory": lambda i: FakeEnv(),
                "policy_fn": lambda o, a: 0,
                "weight": 1,
            }
        ],
        url="ws://localhost:9",
        resume=False,
    )
    order = []
    real_reap = cond.supervisor.reap
    real_start = cond._maybe_start

    async def traced_reap():
        order.append("reap")
        return await real_reap()

    async def traced_start(agent_id, episode_offset=0):
        order.append("start")
        return await real_start(agent_id, episode_offset=episode_offset)

    cond.supervisor.reap = traced_reap
    cond._maybe_start = traced_start
    await cond.run(duration_seconds=1.2, wave_size=1, wave_delay=0)
    assert "start" in order, order
    assert order.index("reap") < order.index("start"), order
    print("STARTUP_REAP_FIRST_OK")


async def _track_only_keeps_rows(tmpdir):
    """#1950: no slots means nothing is supervised, not that rows die."""
    base = os.path.join(tmpdir, "track-only")
    first = Conductor(base, max_agents=2, arrivals_per_minute=0, resume=False)
    aid = first.churn._spawn_one()
    first.registry.save()
    first.metrics.flush()

    second = Conductor(base, max_agents=2, arrivals_per_minute=0, resume=True)
    assert [a.agent_id for a in second.registry.alive_agents()] == [aid]
    # A full main-loop iteration (track-only skips churn and the low-count
    # warning) must leave the row and the row table alone.
    await second.run(duration_seconds=1, wave_size=1, wave_delay=0)
    entry = second.registry.get(aid)
    assert entry is not None and entry.alive, entry
    # No phantom rows were spawned by the track-only run.
    assert second.registry.snapshot()["total"] == 1, second.registry.snapshot()
    third = Conductor(base, max_agents=2, arrivals_per_minute=0, resume=True)
    assert [a.agent_id for a in third.registry.alive_agents()] == [aid]
    print("CONDUCTOR_TRACK_ONLY_OK")


async def _reap_precedes_arrivals(tmpdir):
    """#1954: a finished task is reaped before churn wants its slot."""
    base = os.path.join(tmpdir, "reap-order")
    cond = Conductor(
        base,
        max_agents=1,
        arrivals_per_minute=0,
        runners=[
            {
                "env_factory": lambda i: FakeEnv(),
                "policy_fn": lambda o, a: 0,
                "weight": 1,
            }
        ],
        url="ws://localhost:9",
        resume=False,
    )
    order = []
    real_reap = cond.supervisor.reap
    real_tick = cond.churn.tick

    async def traced_reap():
        order.append("reap")
        return await real_reap()

    def traced_tick(dt):
        order.append("tick")
        return real_tick(dt)

    cond.supervisor.reap = traced_reap
    cond.churn.tick = traced_tick
    await cond.run(duration_seconds=1.5, wave_size=1, wave_delay=0)
    ticks = [index for index, step in enumerate(order) if step == "tick"]
    assert ticks, order
    for index in ticks:
        assert order[index - 1 : index] == ["reap"], order
    print("REAP_BEFORE_ARRIVALS_OK")


async def _resume_restart_carries_pbt_genes(tmpdir):
    """A resumed PBT member rebuilds its policy with its genes (#2161)."""
    base = os.path.join(tmpdir, "resume-genes")
    calls = []

    def policy_factory(ckpt, hp):
        calls.append(dict(hp))
        return (lambda o, a: 0, None, None)

    cond = Conductor(
        base,
        max_agents=2,
        arrivals_per_minute=0,
        runners=[
            {
                "env_factory": lambda i: FakeEnv(),
                "policy_fn": lambda o, a: 0,
                "policy_factory": policy_factory,
                "weight": 1,
            }
        ],
        pbt={},
        url="ws://localhost:9",
    )
    ckpt = os.path.join(base, "ckpt.pt")
    with open(ckpt, "w") as fh:
        fh.write("weights")
    cond.registry.register("a", "linear", checkpoint=ckpt)
    cond.pbt.register("a", {"epsilon": 0.9})
    cond._pending_resume = ["a"]
    await cond._resume_live_entries()
    assert calls == [{"epsilon": 0.9}, {"epsilon": 0.9}], calls
    await cond.supervisor.stop_all()
    print("RESUME_RESTART_GENES_OK")


async def _teardown_survives_final_snapshot_error(tmpdir):
    """#2162: a registry still down after teardown does not make run() raise."""
    base = os.path.join(tmpdir, "teardown-snapshot")
    cond = Conductor(
        base,
        max_agents=0,
        arrivals_per_minute=0,
        runners=[
            {
                "env_factory": lambda i: FakeEnv(),
                "policy_fn": lambda o, a: 0,
                "weight": 1,
            }
        ],
        url="ws://localhost:9",
        resume=False,
    )
    state = {"released": False}
    real_release = cond.registry.release_owner

    def release(owner):
        state["released"] = True
        return real_release(owner)

    cond.registry.release_owner = release
    real_snapshot = cond.registry.snapshot

    def snapshot():
        if state["released"]:
            raise ConnectionError("registry connection lost")
        return real_snapshot()

    cond.registry.snapshot = snapshot
    await cond.run(duration_seconds=1, wave_size=1, wave_delay=0)
    assert cond.lifecycle.state == "stopped", cond.lifecycle.state
    print("CONDUCTOR_FINAL_SNAPSHOT_ERROR_OK")


async def main():
    tmpdir = tempfile.mkdtemp()
    await _supervisor_flow(tmpdir)
    await _churn_expiry_stops_episode_loop(tmpdir)
    await _failed_restart_no_ghost(tmpdir)
    await _replacement_task_survives_teardown(tmpdir)
    await _conductor_run(tmpdir)
    await _conductor_cancel_saves(tmpdir)
    await _conductor_reset_all_teardown(tmpdir)
    await _conductor_teardown_save_failure(tmpdir)
    await _conductor_teardown_metrics_failure(tmpdir)
    await _conductor_resume(tmpdir)
    # A geometric draw can be tiny even with a huge mean; pin it so the
    # population in this regression cannot expire mid-run on CI.
    with mock.patch("ml.conductor.churn.geometric_lifetime", return_value=10**9):
        await _conductor_resume_restarts_tasks(tmpdir)
    await _conductor_second_run_restarts(tmpdir)
    await _conductor_snapshot_mid_run(tmpdir)
    await _snapshot_error_does_not_end_run(tmpdir)
    await _metrics_error_does_not_end_run(tmpdir)
    await _teardown_survives_owner_errors(tmpdir)
    await _resume_restart_carries_pbt_genes(tmpdir)
    await _teardown_survives_final_snapshot_error(tmpdir)
    await _startup_wave_tolerates_full_registry(tmpdir)
    await _startup_reaps_before_spawning(tmpdir)
    await _track_only_keeps_rows(tmpdir)
    await _reap_precedes_arrivals(tmpdir)


asyncio.run(main())
print("ALL_CONDUCTOR_RUN_OK")

"""Conductor unit tests (no live server needed).

Run from the repo root:  python tests/test_conductor.py
Covers: registry CRUD, churn spawn/death, mixer rebalance, metrics writes.
"""

import asyncio
import json
import os
import sys
import tempfile
import zlib

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)
import ml.conductor as cond
from ml.conductor import (
    AgentTask,
    ChurnManager,
    Conductor,
    MetricsLogger,
    Mixer,
    Registry,
    Supervisor,
)
from ml.conductor.churn import geometric_lifetime, poisson_interval, wave_startup
from ml.conductor.retention import RunLock, rotate_log

# #47: public classes are importable from the package root
assert {
    "Conductor",
    "Registry",
    "Supervisor",
    "ChurnManager",
    "Mixer",
    "MetricsLogger",
    "PBTManager",
    "AgentEntry",
    "AgentTask",
} <= set(cond.__all__)
print("EXPORTS_OK")

tmpdir = tempfile.mkdtemp()
reg_path = os.path.join(tmpdir, "reg")

reg = Registry(reg_path, max_agents=5)
reg.register("a1", "linear")
reg.register("a2", "torch")
reg.register("a3", "linear", branch="stable")
assert len(reg.alive_agents()) == 3
assert len(reg.alive_agents(agent_type="linear")) == 2
assert len(reg.alive_agents(branch="stable")) == 1
reg.record_episode("a1", 10.0)
reg.record_episode("a1", 20.0)
assert reg.get("a1").episodes == 2
assert reg.get("a1").mean_reward == 15.0
reg.promote("a2")
assert reg.get("a2").branch == "stable"
reg.demote("a3")
assert reg.get("a3").branch == "experimental"
reg.remove("a3")
assert reg.get("a3") is None
snap = reg.snapshot()
assert snap["alive"] == 2
reg.save()
reg2 = Registry(reg_path, max_agents=5)
reg2.load()
assert reg2.get("a1").episodes == 2
# #46: full-precision total survives the round-trip (not mean*episodes)
assert reg2.get("a1").total_reward == 30.0
assert reg2.get("a1").mean_reward == 15.0
print("REGISTRY_OK")

# #759: history/lineage views are bounded rings, not unbounded append lists.
import ml.conductor.registry as _registry  # noqa: E402

_saved_cap = _registry.REGISTRY_HISTORY_CAP
try:
    _registry.REGISTRY_HISTORY_CAP = 4
    rb = Registry(os.path.join(tmpdir, "bounded"), max_agents=20)
    for _i in range(12):
        rb.register(f"b{_i}", "linear")
        rb.save_lineage(f"b{_i}")
    assert len(rb._history) == 4 and len(rb._lineages) == 4
    assert list(rb._history) == ["b8", "b9", "b10", "b11"]
    assert list(rb._lineages) == ["b8", "b9", "b10", "b11"]
finally:
    _registry.REGISTRY_HISTORY_CAP = _saved_cap
assert _saved_cap > 0
print("REGISTRY_BOUNDS_OK")

# #1358: dead rows are retired past the cap, live rows and their lineage
# survive a reload, and the retired ids no longer pin lineage dirs.
try:
    _registry.REGISTRY_HISTORY_CAP = 4
    rr = Registry(os.path.join(tmpdir, "retire"), max_agents=20)
    for _i in range(12):
        rr.register(f"r{_i}", "linear")
        rr.mark_dead(f"r{_i}")
        rr.save_lineage(f"r{_i}")
    assert len(rr._agents) == 4, len(rr._agents)
    live = rr.register("live", "linear")
    for _i in range(8):
        rr.register(f"s{_i}", "linear")
        rr.mark_dead(f"s{_i}")
    assert rr.get("live") is live
    assert len(rr._agents) <= 4, len(rr._agents)
    rr.save()
    dirs = set(os.listdir(os.path.join(tmpdir, "retire", "lineages")))
    assert dirs == set(rr._agents), dirs
    resumed = Registry(os.path.join(tmpdir, "retire"), max_agents=20)
    resumed.load()
    assert resumed.get("live") is not None
finally:
    _registry.REGISTRY_HISTORY_CAP = _saved_cap
print("REGISTRY_RETIRE_OK")

import json as _json3  # noqa: E402
from unittest import mock as _mock  # noqa: E402

import ml.conductor.churn as _churn  # noqa: E402

regr = Registry(os.path.join(tmpdir, "lineage"), max_agents=5)
cml = ChurnManager(regr, arrivals_per_minute=0)
cml._next_arrival = float("inf")
pgoal = {"w_score": 1.0}
regr.register("p0", "linear", goal=pgoal)
cml._recent_goals.append(("p0", pgoal))
with _mock.patch.object(_churn.random, "random", return_value=0.0):
    kid = cml._spawn_one()
kentry = regr.get(kid)
assert kentry.parent_id == "p0"
lin = regr.load_lineage(kid)
assert lin["parent_id"] == "p0"
assert lin["goal"] == kentry.goal
assert lin["ckpt"] is None
# Simulate training writing weights, then a save: the lineage ckpt
# snapshot follows ("weights change" is visible across saves).
with open(kentry.checkpoint_path, "wb") as f:
    f.write(b"v1")
regr.save()
assert open(regr.load_lineage(kid)["ckpt"], "rb").read() == b"v1"
with open(kentry.checkpoint_path, "wb") as f:
    f.write(b"v2")
regr.save()
assert open(regr.load_lineage(kid)["ckpt"], "rb").read() == b"v2"
# Atomic write: no .tmp litter, registry.json always parses.
assert not os.path.exists(os.path.join(tmpdir, "lineage", "registry.json.tmp"))
with open(os.path.join(tmpdir, "lineage", "registry.json")) as f:
    _json3.load(f)
# Resume: a fresh Registry on the same dir restores entries, goals,
# and parents (Conductor(resume=True) leans on exactly this).
regr2 = Registry(os.path.join(tmpdir, "lineage"), max_agents=5)
regr2.load()
assert regr2.get(kid).parent_id == "p0"
assert regr2.get(kid).goal == kentry.goal
assert regr2.get("p0") is not None
# Disk guard: removing an entry prunes its lineage dir on next save.
regr.remove("p0")
regr.save()
assert regr.load_lineage("p0") is None
print("LINEAGE_OK")

# --- #2242: finished-run retention keeps resume state, drops old history ---
_rbase = os.path.join(tmpdir, "retain")
_rr = Registry(_rbase, max_agents=20)
for _i in range(10):
    _e = _rr.register(f"old{_i}", "linear")
    with open(_e.checkpoint_path, "wb") as _f:
        _f.write(b"w" * 32)
    _rr.mark_dead(f"old{_i}")
    _rr.save_lineage(f"old{_i}")
_live = _rr.register("live", "linear")
with open(_live.checkpoint_path, "wb") as _f:
    _f.write(b"live")
_rr.save_lineage("live")
_rr.save()
_counts = _rr.retain_finished(keep=3)
assert _counts["rows"] == 7, _counts
assert _rr.get("live") is not None and _rr.get("old0") is None
assert _rr.get("old9") is not None
_dirs = set(os.listdir(os.path.join(_rbase, "lineages")))
assert _dirs == {"live", "old7", "old8", "old9"}, _dirs
for _i in range(7):
    assert not os.path.isdir(os.path.join(_rbase, f"old{_i}")), _i
for _i in range(7, 10):
    assert os.path.isdir(os.path.join(_rbase, f"old{_i}")), _i
assert os.path.isdir(os.path.join(_rbase, "live"))
_rresumed = Registry(_rbase, max_agents=20)
_rresumed.load()
assert _rresumed.get("live") is not None and _rresumed.get("old0") is None
# The byte ceiling trims more history but never the live row.
_bytebase = os.path.join(tmpdir, "retain-bytes")
_br = Registry(_bytebase, max_agents=10)
for _i in range(3):
    _e = _br.register(f"dead{_i}", "linear")
    with open(_e.checkpoint_path, "wb") as _f:
        _f.write(b"z" * 64)
    _br.mark_dead(f"dead{_i}")
    _br.save_lineage(f"dead{_i}")
_blive = _br.register("alive", "linear")
with open(_blive.checkpoint_path, "wb") as _f:
    _f.write(b"a")
_br.save_lineage("alive")
_br.save()
_br.retain_finished(keep=10, max_bytes=0)
assert _br.get("alive") is not None and _br.get("dead0") is None, _br.snapshot()
assert set(os.listdir(os.path.join(_bytebase, "lineages"))) == {"alive"}
# A corrupt snapshot leaves the live ids unknown: prune nothing.
_corruptbase = os.path.join(tmpdir, "retain-corrupt")
_cr = Registry(_corruptbase, max_agents=5)
_cr.register("keepme", "linear")
_cr.save_lineage("keepme")
_cr.save()
with open(os.path.join(_corruptbase, "registry.json"), "w") as _f:
    _f.write("{not json")
_out = _cr.retain_finished(keep=0)
assert _out.get("skipped"), _out
assert os.path.isdir(os.path.join(_corruptbase, "lineages", "keepme"))
# A retired row sharing a checkpoint dir must not take the live row's file.
_sharedbase = os.path.join(tmpdir, "retain-shared")
_sr = Registry(_sharedbase, max_agents=5)
_sdir = os.path.join(_sharedbase, "shared")
os.makedirs(_sdir)
_sdead = _sr.register("sdead", "linear", checkpoint=os.path.join(_sdir, "dead.pt"))
with open(_sdead.checkpoint_path, "wb") as _f:
    _f.write(b"dead")
_sr.mark_dead("sdead")
_sr.save_lineage("sdead")
_salive = _sr.register("salive", "linear", checkpoint=os.path.join(_sdir, "alive.pt"))
with open(_salive.checkpoint_path, "wb") as _f:
    _f.write(b"alive")
_sr.save_lineage("salive")
_sr.save()
_sr.retain_finished(keep=0)
assert _sr.get("salive") is not None and _sr.get("sdead") is None
assert os.path.isfile(os.path.join(_sdir, "alive.pt")), "live checkpoint removed"
assert not os.path.exists(os.path.join(_sdir, "dead.pt"))
print("RETENTION_PRUNE_OK")

# --- #2242: a run holding the lock keeps every file; retention waits ---
_lockbase = os.path.join(tmpdir, "locked")
_held = RunLock(_lockbase)
assert _held.acquire()
assert not RunLock(_lockbase).acquire(), "second lock holder on one base dir"
_held.release()
_again = RunLock(_lockbase)
assert _again.acquire(), "released lock is not reusable"
_again.release()
_abase = os.path.join(tmpdir, "active-run")
_holder = Conductor(_abase, max_agents=10, resume=False)
for _i in range(5):
    _e = _holder.registry.register(f"run{_i}", "linear")
    with open(_e.checkpoint_path, "wb") as _f:
        _f.write(b"x")
    _holder.registry.mark_dead(f"run{_i}")
    _holder.registry.save_lineage(f"run{_i}")
_holder.registry.save()
_second = Conductor(_abase, max_agents=10, resume=True, retention={"keep": 1})
assert set(os.listdir(os.path.join(_abase, "registry", "lineages"))) == {
    f"run{_i}" for _i in range(5)
}, "retention pruned under a live run"
_second.close()
_holder.close()
_third = Conductor(_abase, max_agents=10, resume=True, retention={"keep": 1})
assert set(os.listdir(os.path.join(_abase, "registry", "lineages"))) == {"run4"}
_third.close()
# A no-resume start leaves the old tree for a later resume.
_nrbase = os.path.join(tmpdir, "no-resume")
_nr = Conductor(_nrbase, max_agents=5, resume=False)
for _i in range(4):
    _e = _nr.registry.register(f"kept{_i}", "linear")
    with open(_e.checkpoint_path, "wb") as _f:
        _f.write(b"k")
    _nr.registry.mark_dead(f"kept{_i}")
    _nr.registry.save_lineage(f"kept{_i}")
_nr.registry.save()
_nr.close()
_fresh = Conductor(_nrbase, max_agents=5, resume=False, retention={"keep": 1})
assert len(os.listdir(os.path.join(_nrbase, "registry", "lineages"))) == 4
_fresh.close()
_resumed = Conductor(_nrbase, max_agents=5, resume=True, retention={"keep": 1})
assert len(os.listdir(os.path.join(_nrbase, "registry", "lineages"))) == 1
_resumed.close()
print("RETENTION_ACTIVE_OK")

# --- #2242: an oversized run log rotates instead of appending forever ---
_logdir = os.path.join(tmpdir, "logs")
os.makedirs(_logdir)
_lpath = os.path.join(_logdir, "soak.log")
with open(_lpath, "wb") as _f:
    _f.write(b"x" * 100)
assert not rotate_log(_lpath, max_bytes=1000)
assert not os.path.exists(_lpath + ".1")
assert rotate_log(_lpath, max_bytes=10)
assert not os.path.exists(_lpath)
assert os.path.getsize(_lpath + ".1") == 100
with open(_lpath, "wb") as _f:
    _f.write(b"y" * 100)
assert rotate_log(_lpath, max_bytes=10)
assert os.path.getsize(_lpath + ".2") == 100
assert os.path.getsize(_lpath + ".1") == 100
print("RETENTION_LOG_OK")

intervals = [poisson_interval(60.0) for _ in range(100)]
assert all(i >= 0 for i in intervals)
assert 0.3 < sum(intervals) / len(intervals) < 2.0
lifetimes = [geometric_lifetime(50) for _ in range(200)]
assert all(lifetime >= 1 for lifetime in lifetimes)
# #1615: a zero mean used to divide by zero at the first spawn.
assert geometric_lifetime(0) >= 1
assert 30 < sum(lifetimes) / len(lifetimes) < 80
delays = list(wave_startup(25, 10, 5.0))
assert len(delays) == 25
assert all(d >= 0 for d in delays)
assert delays[10] > delays[9]
# Differential scheduling: 50 agents in waves of 10 every 2s starts
# in ~8.6s total, not the 212s the old absolute-then-sum behavior took.
assert sum(wave_startup(50, 10, 2.0)) < 60.0
print("CHURN_HELPERS_OK")

# --- ChurnManager tick (arrivals only; deaths come from episodes) ---
reg3 = Registry(os.path.join(tmpdir, "reg3"), max_agents=5)
cm = ChurnManager(
    reg3, arrivals_per_minute=1000, mean_lifetime_episodes=2, top_up_per_tick=0
)
cm._next_arrival = 0
arrived = cm.tick(1.0)
assert len(arrived) == 1
aid = arrived[0]
assert reg3.get(aid) is not None
cm._next_arrival = float("inf")
for _ in range(50):
    cm.tick(1.0)
assert reg3.get(aid).alive
cm._lifetimes[aid] = 1
assert cm.report_episode(aid) is True
assert not reg3.get(aid).alive
assert cm.report_episode(aid) is False
assert cm.report_episode("nobody") is False
print("CHURN_TICK_OK")

# --- spawn-to-target top-up (#214): multi-arrival ticks fill toward cap ---
regt = Registry(os.path.join(tmpdir, "regt"), max_agents=5)
cmt = ChurnManager(
    regt, arrivals_per_minute=0, mean_lifetime_episodes=100, top_up_per_tick=3
)
cmt._next_arrival = float("inf")
assert len(cmt.tick(1.0)) == 3
assert len(cmt.tick(1.0)) == 2
assert cmt.tick(1.0) == []
assert len(regt.alive_agents()) == 5 and regt.snapshot()["total"] == 5
regt.mark_dead(regt.alive_agents()[0].agent_id)
assert len(cmt.tick(1.0)) == 1
assert len(regt.alive_agents()) == 5
print("CHURN_TOP_UP_OK")


# --- #1952: a failed lineage write at spawn is logged, not fatal ---
def _churn_lineage_failure():
    from unittest import mock

    reg = Registry(os.path.join(tmpdir, "lineage-fail"), max_agents=3)
    churn = ChurnManager(reg, arrivals_per_minute=0, top_up_per_tick=1)
    churn._next_arrival = float("inf")
    with mock.patch.object(
        reg, "save_lineage", side_effect=OSError(28, "No space left on device")
    ):
        arrived = churn.tick(1.0)
    assert len(arrived) == 1, arrived
    entry = reg.get(arrived[0])
    assert entry is not None and entry.alive, entry
    # The spawn still got its lifetime, so it ages and dies normally.
    assert arrived[0] in churn._lifetimes
    print("CHURN_LINEAGE_FAILURE_OK")


_churn_lineage_failure()

# --- #277 _spawn_one is collision-proof under forced id reuse ---
from unittest import mock as _mock  # noqa: E402

import ml.conductor.churn as _churn  # noqa: E402

regr = Registry(os.path.join(tmpdir, "collide"), max_agents=10)
cmc = ChurnManager(regr, arrivals_per_minute=0, top_up_per_tick=5)
cmc._next_arrival = float("inf")
_frozen = {"return_value": 1234.567}
with (
    _mock.patch.object(_churn.time, "time", **_frozen),
    _mock.patch.object(_churn.random, "randint", side_effect=[7, 7, 8]),
):
    _a1 = cmc._spawn_one()
    _a2 = cmc._spawn_one()
assert _a1 != _a2 and len(regr.alive_agents()) == 2
# pre-fix code returned the same id twice here (register hands back the
# existing entry) and left only 1 alive agent.
with (
    _mock.patch.object(_churn.time, "time", **_frozen),
    _mock.patch.object(_churn.random, "randint", return_value=7),
):
    try:
        cmc._spawn_one(max_attempts=5)
        _exhausted = False
    except RuntimeError:
        _exhausted = True
assert _exhausted
regr2 = Registry(os.path.join(tmpdir, "collide2"), max_agents=3)
cmt2 = ChurnManager(regr2, arrivals_per_minute=0, top_up_per_tick=3)
cmt2._next_arrival = float("inf")
with (
    _mock.patch.object(_churn.time, "time", **_frozen),
    _mock.patch.object(_churn.random, "randint", side_effect=[1, 1, 2, 1, 2, 3]),
):
    assert len(cmt2.tick(1.0)) == 3
assert len(regr2.alive_agents()) == 3
print("SPAWN_COLLISION_OK")

reg4 = Registry(os.path.join(tmpdir, "reg4"), max_agents=10)
mx = Mixer.__new__(Mixer)
mx.registry = reg4
mx.floor_ids = ["f1", "f2"]
mx.min_per_floor = 1
mx.max_per_floor = 5
mx._floor_rewards = {"f1": [10, 10, 10], "f2": [2, 2, 2]}
mx._floor_agents = {"f1": ["a", "b", "c"], "f2": ["d", "e"]}
moves = mx.rebalance()
assert len(moves) > 0
snap = mx.snapshot()
assert snap["f1"]["mean_reward"] > snap["f2"]["mean_reward"]
print("MIXER_OK")

mlog = MetricsLogger(os.path.join(tmpdir, "test.jsonl"))
mlog.log_agent_spawn("a1", "linear", "experimental")
mlog.log_episode("a1", 1, 5.0, 100)
mlog.flush()
with open(os.path.join(tmpdir, "test.jsonl")) as f:
    lines = f.readlines()
assert len(lines) == 2
ev1 = json.loads(lines[0])
assert ev1["event"] == "agent_spawn" and ev1["agent_id"] == "a1"
ev2 = json.loads(lines[1])
assert ev2["event"] == "episode" and ev2["reward"] == 5.0
mlog2 = MetricsLogger(
    os.path.join(tmpdir, "t2.jsonl"), buffer_size=10000, flush_every=0
)
mlog2.log("ping")
with open(os.path.join(tmpdir, "t2.jsonl")) as f:
    assert len(f.readlines()) == 1
# size rotation: ~1KB budget keeps current + 2 siblings; old segments
# age out by design (bounded disk), newest events always survive
mlog3 = MetricsLogger(
    os.path.join(tmpdir, "rot.jsonl"),
    buffer_size=10000,
    flush_every=0,
    rotate_mb=0.001,
    keep_files=2,
)
for i in range(300):
    mlog3.log("tick", i=i, pad="x" * 100)
mlog3.flush()
import json as _json2  # noqa: E402

seen = []
for suffix in ("", ".1", ".2"):
    p = os.path.join(tmpdir, f"rot.jsonl{suffix}")
    if os.path.exists(p):
        with open(p) as f:
            seen.extend(_json2.loads(line)["i"] for line in f)
assert 0 < len(seen) < 300, len(seen)
assert max(seen) == 299
assert not os.path.exists(os.path.join(tmpdir, "rot.jsonl.3"))
print("METRICS_OK")


# --- #45 supervisor steps counter increments per env step ---
class _FakeEnv:
    async def reset(self):
        await asyncio.sleep(0)
        return {"obs": 0}

    async def step(self, action):
        await asyncio.sleep(0)
        return ({"obs": 1}, 1.0, True, {})


async def _collect(task, n=2):
    # run() is infinite by design (stops only on cancel) -- take n
    # episodes (1 step each: the fake env is always done) then stop it.
    out = []
    gen = task.run()
    async for ev in gen:
        out.append(ev)
        if len(out) >= n:
            task.cancel()
            await gen.aclose()
            break
    return out


at = AgentTask("t1", _FakeEnv(), lambda obs, aid: 0, max_steps=5)
evs = asyncio.run(_collect(at))
assert at.steps == 2 and at.episodes == 2, (at.steps, at.episodes)
assert [e["steps"] for e in evs] == [1, 2]
print("SUPERVISOR_STEPS_OK")

# --- churn arrivals skip a full registry instead of raising ---
r_full = Registry(os.path.join(tmpdir, "full"), max_agents=1)
cm_full = ChurnManager(
    r_full, arrivals_per_minute=1000000, mean_lifetime_episodes=10000
)
cm_full._next_arrival = 0
assert len(cm_full.tick(1.0)) == 1
cm_full._next_arrival = 0
assert cm_full.tick(1.0) == []
assert len(r_full.alive_agents()) == 1
# corpses don't wedge long runs: a dead slot is reusable for arrivals
dead_id = r_full.alive_agents()[0].agent_id
# The geometric draw (mean 10000) is 1 with p~2e-4; pin a multi-episode
# lifetime so one report cannot expire the agent and flake this assertion.
cm_full._lifetimes[dead_id] = 100
assert cm_full.report_episode(dead_id) is False
r_full.mark_dead(dead_id)
cm_full._next_arrival = 0
assert len(cm_full.tick(1.0)) == 1
assert len(r_full.alive_agents()) == 1 and r_full.snapshot()["total"] == 2
print("CHURN_FULL_OK")

# --- rebalance always terminates: uniform no-signal hung the old loop ---
import threading as _th  # noqa: E402

mxu = Mixer(Registry(os.path.join(tmpdir, "mxu"), max_agents=50), ["f1", "f2", "f3"])
mxu._floor_rewards = {"f1": [0, 0], "f2": [0, 0], "f3": [0, 0]}
mxu._floor_agents = {
    "f1": ["a", "b", "c"],
    "f2": ["d", "e", "f"],
    "f3": ["g", "h", "i"],
}
_out = []
_t = _th.Thread(target=lambda: _out.append(mxu.rebalance()), daemon=True)
_t.start()
_t.join(timeout=5)
assert not _t.is_alive(), "rebalance hung on uniform input"
assert _out[0] == []
assert sum(len(v) for v in mxu._floor_agents.values()) == 9
print("MIXER_NO_HANG_OK")

# --- rebalance moves respect donor/receiver bounds ---
mxb = Mixer(Registry(os.path.join(tmpdir, "mxb"), max_agents=50), ["f1", "f2"])
mxb._floor_rewards = {"f1": [10, 10, 10], "f2": [0, 0, 0]}
mxb._floor_agents = {"f1": ["a"], "f2": ["b", "c", "d", "e", "f"]}
moves = mxb.rebalance()
assert sum(len(v) for v in mxb._floor_agents.values()) == 6
assert len(moves) == 4
assert all(m[1] == "f2" and m[2] == "f1" for m in moves)
assert len(mxb._floor_agents["f1"]) == 5
assert len(mxb._floor_agents["f2"]) == 1
print("MIXER_BOUNDS_OK")


# --- stopping tasks closes their envs (no ghost sockets) ---
class _CloseEnv(_FakeEnv):
    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


async def _stop_check():
    r = Registry(os.path.join(tmpdir, "stop"), max_agents=5)
    sup = Supervisor(r)
    env = _CloseEnv()
    await sup.start_agent("c1", lambda aid: env, lambda obs, aid: 0)
    await asyncio.sleep(0.1)
    assert "c1" in sup._tasks
    await sup.stop_agent("c1")
    assert "c1" not in sup._tasks and env.closed
    env2 = _CloseEnv()
    r.register("c2", "linear")
    await sup.start_agent("c2", lambda aid: env2, lambda obs, aid: 0)
    await asyncio.sleep(0.1)
    r.mark_dead("c2")
    assert await sup.reap() == 1
    assert env2.closed


asyncio.run(_stop_check())
print("STOP_CLOSES_ENV_OK")

# --- #135 death accounting: crashes log agent_death with traceback ---
import json as _json  # noqa: E402


class _CrashEnv(_FakeEnv):
    async def step(self, action):
        await asyncio.sleep(0)
        raise RuntimeError("synthetic crash")


async def _crash_check():
    r = Registry(os.path.join(tmpdir, "crash"), max_agents=5)
    mlog = MetricsLogger(os.path.join(tmpdir, "crash.jsonl"))
    sup = Supervisor(r, metrics=mlog)
    r.register("boom", "linear")
    await sup.start_agent("boom", lambda aid: _CrashEnv(), lambda obs, aid: 0)
    for _ in range(50):
        if "boom" not in sup._tasks:
            break
        await asyncio.sleep(0.05)
    assert "boom" not in sup._tasks
    assert r.get("boom").alive is False
    mlog.flush()
    with open(os.path.join(tmpdir, "crash.jsonl")) as f:
        evs = [_json.loads(line) for line in f]
    deaths = [e for e in evs if e["event"] == "agent_death"]
    assert len(deaths) == 1 and deaths[0]["agent_id"] == "boom", evs
    assert "synthetic crash" in deaths[0].get("error", ""), deaths[0]
    return True


assert asyncio.run(_crash_check())
print("DEATH_CRASH_OK")


class _CrashCloseEnv(_CloseEnv):
    async def step(self, action):
        await asyncio.sleep(0)
        raise RuntimeError("synthetic crash")


async def _crash_closes_env():
    r = Registry(os.path.join(tmpdir, "crashclose"), max_agents=5)
    sup = Supervisor(r)
    r.register("boom", "linear")
    env = _CrashCloseEnv()
    await sup.start_agent("boom", lambda aid: env, lambda obs, aid: 0)
    for _ in range(50):
        if env.closed:
            break
        await asyncio.sleep(0.05)
    assert "boom" not in sup._tasks
    assert env.closed, "crash leaked the env"
    assert r.get("boom").alive is False


asyncio.run(_crash_closes_env())
print("CRASH_CLOSES_ENV_OK")


def _faulty_policy(obs, aid):
    raise ValueError("synthetic policy fault")


async def _policy_fault_closes_env():
    r = Registry(os.path.join(tmpdir, "faultclose"), max_agents=5)
    sup = Supervisor(r)
    r.register("fault", "linear")
    env = _CloseEnv()
    await sup.start_agent("fault", lambda aid: env, _faulty_policy)
    for _ in range(50):
        if env.closed:
            break
        await asyncio.sleep(0.05)
    assert "fault" not in sup._tasks
    assert env.closed, "policy fault leaked the env"
    assert r.get("fault").alive is False


asyncio.run(_policy_fault_closes_env())
print("POLICY_FAULT_CLOSES_ENV_OK")


async def _reap_death_check():
    r = Registry(os.path.join(tmpdir, "reapdeath"), max_agents=5)
    mlog = MetricsLogger(os.path.join(tmpdir, "reapdeath.jsonl"))
    sup = Supervisor(r, metrics=mlog)
    r.register("old", "torch")
    env = _FakeEnv()
    env._state = {"room_id": "town_square", "is_dungeon": False, "dungeon_floor": 0}
    await sup.start_agent("old", lambda aid: env, lambda obs, aid: 0)
    await asyncio.sleep(0.2)
    r.mark_dead("old")
    assert await sup.reap() == 1
    mlog.flush()
    with open(os.path.join(tmpdir, "reapdeath.jsonl")) as f:
        evs = [_json.loads(line) for line in f]
    deaths = [e for e in evs if e["event"] == "agent_death"]
    assert len(deaths) == 1 and deaths[0]["agent_id"] == "old", evs
    assert "error" not in deaths[0], deaths[0]
    return True


assert asyncio.run(_reap_death_check())
print("DEATH_REAP_OK")


# --- start_agent reports status; bad factories never propagate ---
async def _start_status():
    r = Registry(os.path.join(tmpdir, "st"), max_agents=5)
    sup = Supervisor(r, max_concurrent=1)
    env = _FakeEnv()

    def boom(aid):
        raise RuntimeError("factory exploded")

    assert await sup.start_agent("ok", lambda aid: env, lambda o, a: 0) is True
    assert await sup.start_agent("ok", lambda aid: env, lambda o, a: 0) is False
    assert await sup.start_agent("full", lambda aid: env, lambda o, a: 0) is False
    assert await sup.start_agent("boom", boom, lambda o, a: 0) is False
    await sup.stop_all()


asyncio.run(_start_status())
print("START_STATUS_OK")


async def _restart_reloads():
    # PBT exploit restarts the loser so copied weights take effect (#228);
    # dead entries are never resurrected by a restart.
    r = Registry(os.path.join(tmpdir, "rst"), max_agents=5)
    r.register("ok", "linear")
    sup = Supervisor(r, max_concurrent=1)
    assert await sup.start_agent("ok", lambda aid: _FakeEnv(), lambda o, a: 0) is True
    old = sup._tasks["ok"]
    for _ in range(100):
        if old.steps:
            break
        await asyncio.sleep(0.01)
    assert old.steps > 0, old.steps
    ran, episodes = old.steps, old.episodes
    assert await sup.restart_agent("ok") is True
    assert sup._tasks["ok"] is not old
    assert old.task.done()
    # #1881: a restart continues the counts the soak gate reports.
    assert sup._tasks["ok"].steps >= ran, (sup._tasks["ok"].steps, ran)
    assert sup._tasks["ok"].episodes >= episodes
    r.mark_dead("ok")
    assert await sup.restart_agent("ok") is False
    assert sup._tasks["ok"].agent_id == "ok"
    assert await sup.restart_agent("ghost") is False
    await sup.stop_all()


asyncio.run(_restart_reloads())
print("RESTART_OK")


async def _restart_rebuilds_weights():
    # The production plugin factory reloads the checkpoint file on every
    # build (#228): pre-exploit weights never leak into the relaunched
    # policy, and hparams overlay onto the live policy (unknown keys and
    # missing files are tolerated, never fatal).
    from ml.conductor.conductor import _plugin_policy_factory
    from ml.ml_client import LinearQAgent
    from ml.ml_env import (
        DIRECTIONS,
        ITEM_LIST,
        N_ACTIONS,
        NPC_LIST,
        OBS_SIZE,
        ROOM_LIST,
        flatten_obs,
    )

    r = Registry(os.path.join(tmpdir, "rstw"), max_agents=5)
    entry = r.register("w", "linear")
    ckpt = entry.checkpoint_path

    def _obs():
        def z(n):
            return [0.0] * n

        return {
            "room_onehot": z(len(ROOM_LIST)),
            "is_dungeon": 0.0,
            "floor_norm": 0.0,
            "exits_mask": z(len(DIRECTIONS)),
            "npc_presence": z(len(NPC_LIST)),
            "npc_unknown_count": 0.0,
            "item_presence": z(len(ITEM_LIST)),
            "inv_presence": z(len(ITEM_LIST)),
            "equipped_flag": 0.0,
            "inv_unknown_flag": 0.0,
            "hp_frac": 1.0,
            "gold_norm": 0.0,
            "score_norm": 0.0,
            "variety": 0.0,
            "allies_norm": 0.0,
            "party_norm": 0.0,
            "level_norm": 0.0,
            "xp_progress": 0.0,
            "market_norm": 0.0,
            "market_any": 0.0,
            "tax_rate": 0.0,
            "tax_min_norm": 0.0,
            "own_net_norm": 0.0,
            "flip_margin_norm": 0.0,
            "inv_value_norm": 0.0,
            "quest_active": 0.0,
            "quest_ready": 0.0,
            "quest_has_charm": 0.0,
            "quest_mat_bark": 0.0,
            "quest_mat_hide": 0.0,
            "quest_mat_ecto": 0.0,
            "quest_giver_here": 0.0,
            "quest2_active": 0.0,
            "quest2_ready": 0.0,
            "quest2_giver_here": 0.0,
            "quest3_active": 0.0,
            "quest3_ready": 0.0,
            "quest3_giver_here": 0.0,
            "quest4_active": 0.0,
            "quest4_ready": 0.0,
            "quest4_giver_here": 0.0,
            "arrows_norm": 0.0,
            "buff_attack": 0.0,
            "buff_dr": 0.0,
            "ammo_best_norm": 0.0,
            "defense_norm": 0.0,
        }

    obs = _obs()
    flat = flatten_obs(obs)
    assert len(flat) == OBS_SIZE, (len(flat), OBS_SIZE)
    hp_idx = flat.index(1.0)

    def _save(which):
        a = LinearQAgent(OBS_SIZE, N_ACTIONS)
        if which == 2:
            a.weights[3][hp_idx] = 5.0
        a.save(ckpt)

    build = _plugin_policy_factory("linear", {"epsilon": 0.0})

    def rebuilt(*args):
        policy, learn, reward = build(*args)
        assert learn.__self__ is reward.__self__
        assert learn.__self__ in [
            cell.cell_contents for cell in (policy.__closure__ or ())
        ], "policy must act on the same rebuilt instance it learns into"
        return policy

    _save(1)
    assert rebuilt(ckpt, {})(obs, "w") == 0
    _save(2)
    assert rebuilt(ckpt, {"epsilon": 0.0})(obs, "w") == 3
    wild = {rebuilt(ckpt, {"epsilon": 1.0, "bogus": 1})(obs, "w") for _ in range(50)}
    assert len(wild) > 1, wild
    assert rebuilt(os.path.join(tmpdir, "nope.pt"), {})(obs, "w") == 0


asyncio.run(_restart_rebuilds_weights())
print("RESTART_WEIGHTS_OK")


async def _restart_uses_factory_and_reassigns():
    # restart_agent rebuilds via the stored factory with
    # (entry.checkpoint_path, hparams), installs the result, and puts the
    # agent back on exactly one floor (shutdown had dropped it).
    r = Registry(os.path.join(tmpdir, "rstf"), max_agents=5)
    entry = r.register("w2", "linear")
    mx = Mixer(r, ["f1", "f2"])
    sup = Supervisor(r, max_concurrent=1, mixer=mx)
    calls = []

    def factory(ckpt, hp):
        calls.append((ckpt, dict(hp)))
        return (lambda o, a: 7, None, None)

    env = _FakeEnv()
    assert (
        await sup.start_agent(
            "w2", lambda aid: env, lambda o, a: 0, policy_factory=factory
        )
        is True
    )
    assert all("w2" not in v for v in mx._floor_agents.values())
    assert await sup.restart_agent("w2", hparams={"epsilon": 0.5}) is True
    assert calls == [(entry.checkpoint_path, {"epsilon": 0.5})], calls
    assert sup._tasks["w2"].policy_fn({"obs": 0}, "w2") == 7
    assert sum(v.count("w2") for v in mx._floor_agents.values()) == 1
    await sup.stop_all()


asyncio.run(_restart_uses_factory_and_reassigns())
print("RESTART_FACTORY_OK")


async def _restart_rebuilds_hooks():
    # A PBT restart must swap the learn/reward hooks with the rebuilt
    # plugin (#782): a stateful plugin that acts on the copied weights
    # would otherwise keep training the stale shared slot instance.
    r = Registry(os.path.join(tmpdir, "rsthooks"), max_agents=5)
    r.register("h1", "linear")
    sup = Supervisor(r, max_concurrent=1)
    envs = iter([_FakeEnv(), _FakeEnv()])
    old_calls = []
    new_calls = []
    stepped = asyncio.Event()

    def old_learn(p, a, rw, n, d):
        old_calls.append((p, a, rw, n, d))

    def new_learn(p, a, rw, n, d):
        new_calls.append((p, a, rw, n, d))
        stepped.set()

    def old_reward(signals):
        return 0.0

    def new_reward(signals):
        return 1.0

    def new_policy(o, a):
        return 7

    def factory(ckpt, hp):
        return (new_policy, new_learn, new_reward)

    assert (
        await sup.start_agent(
            "h1",
            lambda aid: next(envs),
            lambda o, a: 0,
            learn_hook=old_learn,
            reward_hook=old_reward,
            policy_factory=factory,
        )
        is True
    )
    assert sup._tasks["h1"].env.reward_fn is old_reward
    assert await sup.restart_agent("h1") is True
    task = sup._tasks["h1"]
    assert task.learn_hook is new_learn
    assert sup._specs["h1"][5] is new_learn
    assert sup._specs["h1"][6] is new_reward
    assert task.env.reward_fn is new_reward
    old_calls.clear()
    await asyncio.wait_for(stepped.wait(), 2.0)
    await sup.stop_all()
    assert new_calls and not old_calls, (new_calls, old_calls)
    assert new_calls[0][0] == {"obs": 0} and new_calls[0][3] == {"obs": 1}


asyncio.run(_restart_rebuilds_hooks())
print("RESTART_HOOKS_OK")


async def _restart_bare_factory_fallback():
    # Out-of-tree factories that return a bare policy keep the original
    # spec's hooks, but the rebuilt policy must replace the stored closure.
    r = Registry(os.path.join(tmpdir, "rstbare"), max_agents=5)
    r.register("b1", "linear")
    sup = Supervisor(r, max_concurrent=1)
    env = _FakeEnv()

    def old_learn(p, a, rw, n, d):
        return None

    def old_reward(signals):
        return 0.0

    assert (
        await sup.start_agent(
            "b1",
            lambda aid: env,
            lambda o, a: 0,
            learn_hook=old_learn,
            reward_hook=old_reward,
            policy_factory=lambda ckpt, hp: lambda o, a: 9,
        )
        is True
    )
    assert await sup.restart_agent("b1") is True
    assert sup._tasks["b1"].policy_fn({"obs": 0}, "b1") == 9
    assert sup._tasks["b1"].learn_hook is old_learn
    assert env.reward_fn is old_reward
    await sup.stop_all()


asyncio.run(_restart_bare_factory_fallback())
print("RESTART_BARE_FACTORY_OK")


async def _restart_carries_episodes():
    # #1825: a restart continues the agent's episode sequence even without a
    # transcript, so metric rows never repeat episode numbers.
    r = Registry(os.path.join(tmpdir, "rsteps"), max_agents=5)
    r.register("e1", "linear")
    sup = Supervisor(r, max_concurrent=1)
    assert await sup.start_agent("e1", lambda aid: _FakeEnv(), lambda o, a: 0) is True
    sup._tasks["e1"].episodes = 7
    assert await sup.restart_agent("e1") is True
    assert sup._tasks["e1"].episodes == 7
    await sup.stop_all()


asyncio.run(_restart_carries_episodes())
print("RESTART_EPISODES_OK")


async def _restart_malformed_factory_fallback():
    # A factory returning a short tuple must not abort the restart: the stored
    # policy and hooks are the fallback for a malformed rebuild (#940).
    r = Registry(os.path.join(tmpdir, "rstmal"), max_agents=5)
    r.register("m1", "linear")
    sup = Supervisor(r, max_concurrent=1)

    def old_learn(p, a, rw, n, d):
        return None

    def old_reward(signals):
        return 0.0

    def old_policy(o, a):
        return 3

    def factory(ckpt, hp):
        return (lambda o, a: 9,)  # too short to unpack

    assert (
        await sup.start_agent(
            "m1",
            lambda aid: _FakeEnv(),
            old_policy,
            learn_hook=old_learn,
            reward_hook=old_reward,
            policy_factory=factory,
        )
        is True
    )
    assert await sup.restart_agent("m1") is True
    task = sup._tasks["m1"]
    assert task.policy_fn({"obs": 0}, "m1") == 3
    assert task.learn_hook is old_learn
    assert task.env.reward_fn is old_reward
    await sup.stop_all()


asyncio.run(_restart_malformed_factory_fallback())
print("RESTART_MALFORMED_OK")


async def _maybe_start_check():
    import tempfile as _tf

    tmp2 = _tf.mkdtemp()
    cond = Conductor(
        os.path.join(tmp2, "c"),
        max_agents=5,
        runners=[
            {
                "env_factory": lambda aid: (_ for _ in ()).throw(RuntimeError("x")),
                "policy_fn": lambda o, a: 0,
            },
        ],
    )
    cond.registry.register("z1", "linear")
    assert await cond._maybe_start("z1") is False
    assert cond.mixer._floor_agents == {
        "town_square": [],
        "graveyard": [],
        "d1": [],
    }
    cond2 = Conductor(
        os.path.join(tmp2, "c2"),
        max_agents=5,
        runners=[
            {"plugin": "gather"},
        ],
    )
    cond2.registry.register("z2", "linear")
    assert await cond2._maybe_start("z2") is True
    assert cond2.registry.get("z2").agent_type == "scripted"
    await cond2.supervisor.stop_all()


asyncio.run(_maybe_start_check())
print("MAYBE_START_OK")


# --- #1533 per-agent maps are dropped when the agent ends ---
async def _churn_maps_drop():
    import tempfile as _tf

    tmp2 = _tf.mkdtemp()
    cond = Conductor(
        os.path.join(tmp2, "c"),
        max_agents=1,
        runners=[{"plugin": "gather"}],
    )
    cond.registry.register("churn1", "linear")
    assert await cond._maybe_start("churn1") is True
    assert "churn1" in cond._agent_slots and "churn1" in cond._agent_saves
    cond.registry.mark_dead("churn1")
    await cond.supervisor.reap()
    cond._drop_finished_agents()
    assert "churn1" not in cond._agent_slots, cond._agent_slots
    assert "churn1" not in cond._agent_saves, cond._agent_saves
    cond.registry.register("churn2", "linear")
    assert await cond._maybe_start("churn2") is True
    await cond.run(duration_seconds=0, wave_size=1, wave_delay=0)
    assert not cond._agent_slots, cond._agent_slots
    assert not cond._agent_saves, cond._agent_saves


asyncio.run(_churn_maps_drop())
print("CHURN_MAPS_DROPPED_OK")

# --- assign_one spreads single arrivals across floors ---
_mx2 = Mixer(Registry(os.path.join(tmpdir, "mx2"), max_agents=10), ["f1", "f2", "f3"])
for _aid in ["x", "y", "z", "w"]:
    _mx2.assign_one(_aid)
assert [_mx2._floor_agents[f] for f in ["f1", "f2", "f3"]] == [["x", "w"], ["y"], ["z"]]
print("MIXER_ASSIGN_ONE_OK")


# --- #48 wave_fill is awaitable and fills without blocking ---
async def _fill():
    r = Registry(os.path.join(tmpdir, "wf"), max_agents=5)
    cm = ChurnManager(r)
    n = await cm.wave_fill(3, wave_size=10, wave_delay=0.01)
    assert n == 3 and len(r.alive_agents()) == 3


asyncio.run(_fill())
print("WAVE_FILL_ASYNC_OK")


# --- supervisor episodes age churn lifetimes (episode, not wall-clock) ---
async def _hook_check():
    r = Registry(os.path.join(tmpdir, "hook"), max_agents=5)
    cm = ChurnManager(r, arrivals_per_minute=0)
    sup = Supervisor(r, episode_hook=cm.report_episode)
    aid = cm._spawn_one()
    cm._lifetimes[aid] = 2
    env = _FakeEnv()
    await sup.start_agent(aid, lambda i: env, lambda obs, x: 0)
    await asyncio.sleep(0.4)
    assert r.get(aid).alive is False
    await sup.stop_all()


asyncio.run(_hook_check())
print("EPISODE_HOOK_OK")

# --- #50 watchdog: hung env.step ends the episode instead of wedging ---
import time as _time  # noqa: E402


class _SlowEnv:
    async def reset(self):
        return {"obs": 0}

    async def step(self, action):
        await asyncio.sleep(5)
        return ({}, 0.0, True, {})


at_slow = AgentTask(
    "t-slow", _SlowEnv(), lambda obs, aid: 0, max_steps=5, step_timeout=0.05
)
_t0 = _time.time()
_evs_slow = asyncio.run(_collect(at_slow, n=1))
_dt = _time.time() - _t0
assert _dt < 2.0, _dt
assert "timeout" in (at_slow.last_error or "").lower(), at_slow.last_error
print("WATCHDOG_OK")


# --- #51 mixer auto-integration: supervisor feeds episode rewards ---
async def _sup_mixer():
    r = Registry(os.path.join(tmpdir, "sup"), max_agents=5)
    mx = Mixer(r, ["town_square"])
    sup = Supervisor(r, mixer=mx)
    env = _FakeEnv()
    env._state = {"room_id": "town_square", "is_dungeon": False, "dungeon_floor": 0}
    await sup.start_agent("s1", lambda aid: env, lambda obs, aid: 0)
    await asyncio.sleep(0.3)
    assert len(mx._floor_rewards["town_square"]) > 0
    assert mx.snapshot()["town_square"]["mean_reward"] == 1.0
    await sup.stop_all()
    assert mx._floor_agents == {"town_square": []}
    assert mx.snapshot()["town_square"]["agents"] == 0


asyncio.run(_sup_mixer())
print("MIXER_AUTO_OK")


# --- #1743: a task cancelled before its first step still leaves the mixer ---
async def _sup_cancel_before_first_step():
    r = Registry(os.path.join(tmpdir, "ghost_task"), max_agents=4)
    r.register("g1", "linear")
    mx = Mixer(r, ["f1"])
    sup = Supervisor(r, mixer=mx)
    mx.assign_one("g1")
    at = AgentTask("g1", _FakeEnv(), lambda obs, aid: 0)
    sup._lifecycle.install("g1", None, at)
    at.task = asyncio.ensure_future(sup._run_with_recovery(at))
    at.task.cancel()  # no event loop turn: the task's teardown never runs
    await sup._shutdown(at)
    assert mx._floor_agents == {"f1": []}, mx._floor_agents


asyncio.run(_sup_cancel_before_first_step())
print("MIXER_CANCEL_BEFORE_STEP_OK")


# --- #210: completed episodes land in metrics.jsonl via the supervisor ---
async def _sup_episodes():
    mpath = os.path.join(tmpdir, "episodes.jsonl")
    mlog = MetricsLogger(mpath, buffer_size=10000, flush_every=0)
    r = Registry(os.path.join(tmpdir, "sup_ep"), max_agents=5)
    sup = Supervisor(r, metrics=mlog)
    await sup.start_agent("e1", lambda aid: _FakeEnv(), lambda obs, aid: 0)
    await asyncio.sleep(0.3)
    await sup.stop_all()
    mlog.flush()
    rows = [json.loads(line) for line in open(mpath) if line.strip()]
    eps = [row for row in rows if row.get("event") == "episode"]
    assert len(eps) >= 2, rows
    assert all(row["agent_id"] == "e1" for row in eps)
    assert [row["episode"] for row in eps] == sorted(row["episode"] for row in eps)
    assert all(row["reward"] == 1.0 for row in eps)


asyncio.run(_sup_episodes())
print("EPISODE_METRICS_OK")


async def _no_ghosts():
    # Failed starts die instead of lingering alive without tasks (#230):
    # a slotless conductor must end with alive == running == 0.
    cpath = os.path.join(tmpdir, "ghost")
    cond = Conductor(cpath, max_agents=4)
    await cond.run(duration_seconds=3, wave_size=4, wave_delay=0.1)
    st = cond.status()
    assert st["registry"]["alive"] == 0, st["registry"]
    assert st["supervisor"]["running"] == 0, st["supervisor"]
    assert cond.registry.mark_dead("nope") is None
    await cond.supervisor.stop_all()


asyncio.run(_no_ghosts())
print("NO_GHOSTS_OK")
# --- #162 Phase 1: registry carries goals through save/load round-trip ---
import random as _random  # noqa: E402

_random.seed(11)
from ml.ml_env import GOAL_AXES, sample_goal  # noqa: E402

g_reg = sample_goal()
reg_goal = Registry(os.path.join(tmpdir, "reg_goal"), max_agents=5)
reg_goal.register("ga", "linear", goal=g_reg)
snap = reg_goal.snapshot()
assert snap["agents"][0]["goal"] == g_reg
reg_goal.save()
reg_goal2 = Registry(os.path.join(tmpdir, "reg_goal2"), max_agents=5)
reg_goal2.load(os.path.join(tmpdir, "reg_goal", "registry.json"))
assert reg_goal2.get("ga").goal == g_reg
print("REGISTRY_GOAL_OK")

# --- #291 slice 2/6: stable role_I character names, freed on death ---
rr = Registry(os.path.join(tmpdir, "roles"), max_agents=3)
cmr = ChurnManager(rr, arrivals_per_minute=0)
cmr._next_arrival = float("inf")
cids = [cmr._spawn_one() for _ in range(3)]
assert [rr.get(a).character for a in cids] == ["role_0", "role_1", "role_2"]
assert rr.alloc_character() is None
rr.mark_dead(cids[0])
assert rr.alloc_character() == "role_0"
c4 = cmr._spawn_one()
assert rr.get(c4).character == "role_0" and c4 != cids[0]
assert sorted(e.character for e in rr.alive_agents()) == ["role_0", "role_1", "role_2"]
print("ROLE_REUSE_OK")

# --- #291 slice 2/6: agent_id <-> character mapping round-trips ---
rr.save()
rr2 = Registry(os.path.join(tmpdir, "roles2"), max_agents=3)
rr2.load(os.path.join(tmpdir, "roles", "registry.json"))
assert rr2.get(c4).character == "role_0"
assert rr2.get(cids[1]).character == "role_1"
assert rr2.snapshot()["agents"][0]["character"] in {"role_0", "role_1", "role_2", None}
print("ROLE_ROUNDTRIP_OK")


# --- #291 slice 2/6: conductor logs envs in as the character name ---
async def _role_login():
    seen = []

    def _cap(name):
        seen.append(name)
        return _FakeEnv()

    cond = Conductor(
        os.path.join(tmpdir, "role_login"),
        max_agents=2,
        runners=[{"env_factory": _cap, "policy_fn": lambda obs, aid: 0}],
    )
    aid = cond.churn._spawn_one()
    char = cond.registry.get(aid).character
    assert char == "role_0"
    assert await cond._maybe_start(aid) is True
    assert seen == [char], seen
    assert await cond._maybe_start(aid) is False
    await cond.supervisor.stop_all()


asyncio.run(_role_login())
print("ROLE_LOGIN_OK")

# --- #162 Phase 1: churn spawns carry simplex goals (fresh + mutated) ---
_random.seed(21)
reg_ch = Registry(os.path.join(tmpdir, "reg_ch"), max_agents=50)
cm_ch = ChurnManager(reg_ch, arrivals_per_minute=100000, mean_lifetime_episodes=10000)
goals = []
for _ in range(20):
    cm_ch._next_arrival = 0
    for aid in cm_ch.tick(1.0):
        goals.append(reg_ch.get(aid).goal)
assert len(goals) == 40, len(goals)
for g in goals:
    assert set(g) == {"w_" + a for a in GOAL_AXES}
    assert abs(sum(g.values()) - 1.0) < 1e-9
    assert all(x >= 0 for x in g.values())
assert len({tuple(sorted(g.items())) for g in goals}) > 1
print("CHURN_GOALS_OK")


# --- #162 Phase 1: supervisor wires registry goals to envs + metric rows ---
async def _sup_goals():
    mpath = os.path.join(tmpdir, "episodes_goal.jsonl")
    mlog = MetricsLogger(mpath, buffer_size=10000, flush_every=0)
    r = Registry(os.path.join(tmpdir, "sup_goal"), max_agents=5)
    _random.seed(31)
    g_sup = sample_goal()
    r.register("sg1", "linear", goal=g_sup)
    sup = Supervisor(r, metrics=mlog)
    made = {}

    def _factory(aid):
        env = _FakeEnv()
        made[aid] = env
        return env

    await sup.start_agent("sg1", _factory, lambda obs, aid: 0)
    await asyncio.sleep(0.3)
    assert made["sg1"].goal == g_sup
    await sup.stop_all()
    mlog.flush()
    rows = [json.loads(line) for line in open(mpath) if line.strip()]
    eps = [row for row in rows if row.get("event") == "episode"]
    assert len(eps) >= 2, rows
    assert all(row.get("goal") == g_sup for row in eps)


asyncio.run(_sup_goals())
print("SUPERVISOR_GOALS_OK")

# --- #289: Dirichlet spawn distribution is uniform over the simplex ---
_random.seed(289)
_N289 = 5000
_acc289 = [0.0] * len(GOAL_AXES)
for _ in range(_N289):
    _g289 = sample_goal()
    for _i289, _a289 in enumerate(GOAL_AXES):
        _acc289[_i289] += _g289["w_" + _a289]
for _i289, _a289 in enumerate(GOAL_AXES):
    _mean289 = _acc289[_i289] / _N289
    assert abs(_mean289 - 1.0 / len(GOAL_AXES)) < 0.02, (_a289, _mean289)
print("GOAL_DIST_OK")

# --- #289: offspring mutate the parent goal (mechanism + fraction) ---
from unittest import mock as _mock289  # noqa: E402

import ml.conductor.churn as _churn289  # noqa: E402

r_os = Registry(os.path.join(tmpdir, "reg_os"), max_agents=60)
_parent289 = {"w_" + _a: (1.0 if _a == "score" else 0.0) for _a in GOAL_AXES}
cm_os = ChurnManager(r_os, arrivals_per_minute=0, mean_lifetime_episodes=10000)
cm_os._recent_goals.append(("p289", _parent289))
with _mock289.patch.object(_churn289, "OFFSPRING_FRACTION", 1.0):
    # lineage shape (#293): _sample_goal returns (goal, parent_id).
    _kid_pairs = [cm_os._sample_goal() for _ in range(50)]
    _kids289 = [g for g, _p in _kid_pairs]
    assert all(p == "p289" for _g, p in _kid_pairs)
# mutants keep the parent's dominant axis (fresh draws would scatter 1/7
# each way: all-50 agreement has probability (1/7)^50 ~ 0).
assert all(max(_g, key=_g.get) == "w_score" for _g in _kids289)
assert len({tuple(sorted(_g.items())) for _g in _kids289}) > 1
with _mock289.patch.object(_churn289, "OFFSPRING_FRACTION", 0.0):
    _fresh_pairs = [cm_os._sample_goal() for _ in range(50)]
    _fresh289 = [g for g, _p in _fresh_pairs]
    assert all(p is None for _g, p in _fresh_pairs)
assert any(max(_g, key=_g.get) != "w_score" for _g in _fresh289)
# production fraction: ~half the batch derives from the parent (100
# mutants with dominant score + ~100/7 fresh scoring by chance).
_random.seed(2891)
_dom289 = 0
for _ in range(200):
    _gdom, _pdom = cm_os._sample_goal()
    if max(_gdom, key=_gdom.get) == "w_score":
        _dom289 += 1
assert 95 <= _dom289 <= 135, _dom289
print("GOAL_OFFSPRING_OK")

# --- #292 supervisor per-step learn hook (throttled, slice 5/6) ---
from ml.ml_env import TextMMOEnv as _HookEnv  # noqa: E402
from ml.plugins.linear import LinearPlugin as _LinearPlugin  # noqa: E402
from ml.plugins.torch_plugin import TorchPlugin as _TorchPlugin  # noqa: E402

# linear: one update moves zeroed weights, td_error exact (reward 1.0,
# zeroed next-q) -- previously dead code from the conductor
_lp = _LinearPlugin()
_he = _HookEnv("HookLearn")
_ho1, _ho2 = _he._build_obs(), _he._build_obs()
_td = _lp.learn(_ho1, 0, 1.0, _ho2, False)
assert _td == 1.0, _td
assert any(w != 0.0 for w in _lp._agent.weights[0])
_lp.save(os.path.join(tmpdir, "hook_learn.json"))
assert _lp.load(os.path.join(tmpdir, "hook_learn.json")) is True
print("LEARN_LINEAR_OK")

# torch throttle (stub agent: no torch in this env): every step stores,
# learn() fires every K=4 shared steps only
_tp = _TorchPlugin.__new__(_TorchPlugin)
_tp.learn_every = 4
_tp._lock = _th.Lock()
_tp._step_context = None
_tp._shapers = {}


class _StubDQN:
    def __init__(self):
        self.stored = 0
        self.learned = 0
        self.t_step = 0

    def store(self, t):
        self.stored += 1

    def learn(self):
        self.learned += 1
        return {}


_tp._agent = _StubDQN()
_TorchPlugin._shared_learn_steps = 0
try:
    for _i in range(7):
        _tp.learn(_ho1, 0, 1.0, _ho2, False)
    assert _tp._agent.stored == 7 and _tp._agent.learned == 1
finally:
    _TorchPlugin._shared_learn_steps = 0
print("LEARN_TORCH_THROTTLE_OK")

# supervisor calls the hook per step as (prev_obs, action, reward,
# next_obs, done); start_agent carries it into specs for PBT restarts
_hook_calls = []


async def _hook_run():
    _r = Registry(os.path.join(tmpdir, "hooklearn"), max_agents=5)
    _sup = Supervisor(_r)
    _ok = await _sup.start_agent(
        "hl1",
        lambda aid: _FakeEnv(),
        lambda obs, aid: 0,
        learn_hook=lambda p, a, r, n, d: _hook_calls.append((p, a, r, n, d)),
    )
    assert _ok and _sup._specs["hl1"][5] is not None
    await asyncio.sleep(0.2)
    await _sup.stop_all()


asyncio.run(_hook_run())
assert _hook_calls, "hook never fired"
for _p, _a, _r, _n, _d in _hook_calls:
    assert _p == {"obs": 0} and _a == 0 and _r == 1.0
    assert _n == {"obs": 1} and _d is True
print("LEARN_HOOK_OK")
# --- #290 reset ladder: none|lineage|cell|all wipe before resume ---
from ml.conductor.registry import RESET_MODES  # noqa: E402

assert RESET_MODES == ("none", "lineage", "cell", "all")
rr = Registry(os.path.join(tmpdir, "resetmodes"), max_agents=5)
assert rr.reset_state("none") == []
rr.register("r1", "linear")
rr.save()
_ckpt = os.path.join(tmpdir, "resetmodes", "r1", "checkpoint.pt")
with open(_ckpt, "w") as _f:
    _f.write("weights")
try:
    rr.reset_state("bogus")
    _bad_reset = False
except ValueError:
    _bad_reset = True
assert _bad_reset
_got = rr.reset_state("lineage")
assert not os.path.isdir(os.path.join(tmpdir, "resetmodes", "lineages"))
assert os.path.isfile(_ckpt)
assert os.path.isfile(os.path.join(tmpdir, "resetmodes", "registry.json"))
_got = rr.reset_state("cell")
assert not os.path.isfile(_ckpt)
assert os.path.isfile(os.path.join(tmpdir, "resetmodes", "registry.json"))
_rr2 = Registry(os.path.join(tmpdir, "resetmodes"), max_agents=5)
_rr2.load()
assert _rr2.get("r1") is not None
_got = rr.reset_state("all")
assert not os.path.exists(os.path.join(tmpdir, "resetmodes"))
try:
    Conductor(os.path.join(tmpdir, "creset"), resume=False, reset="bogus")
    _bad_conductor = False
except ValueError:
    _bad_conductor = True
assert _bad_conductor
_cc = Conductor(os.path.join(tmpdir, "creset"), reset="all")
assert _cc.registry.snapshot()["total"] == 0
import ml.conductor.soak as _soak  # noqa: E402

with _mock.patch.object(
    sys,
    "argv",
    ["soak", "--reset", "cell", "--no-resume", "--agents", "3", "--min-agents", "1"],
):
    _sa = _soak.parse_args()
assert (_sa.reset, _sa.resume, _sa.agents) == ("cell", False, 3)
with _mock.patch.object(sys, "argv", ["soak"]):
    _sa = _soak.parse_args()
assert (_sa.reset, _sa.resume) == ("none", True)
print("RESET_MODES_OK")

# --- #1349: --reset cell must see the loaded checkpoint and delete it ---
_cbase = os.path.join(tmpdir, "creset-cell")
_c1 = Conductor(_cbase, max_agents=2, resume=False)
_ce = _c1.registry.register("keep", "linear")
os.makedirs(os.path.dirname(_ce.checkpoint_path), exist_ok=True)
with open(_ce.checkpoint_path, "w") as _f:
    _f.write("weights")
_c1.registry.save()
assert os.path.isfile(_ce.checkpoint_path)
_c2 = Conductor(_cbase, max_agents=2, reset="cell")  # resume defaults on
assert _c2.registry.get("keep") is not None
assert not os.path.isfile(_ce.checkpoint_path), "reset cell ran before load"
print("RESET_CELL_AFTER_LOAD_OK")

# --- #1827: --no-resume --reset cell still deletes the persisted checkpoint ---
_cnbase = os.path.join(tmpdir, "creset-cell-noresume")
_cn1 = Conductor(_cnbase, max_agents=2, resume=False)
_cne = _cn1.registry.register("keep", "linear")
os.makedirs(os.path.dirname(_cne.checkpoint_path), exist_ok=True)
with open(_cne.checkpoint_path, "w") as _f:
    _f.write("weights")
_cn1.registry.save()
Conductor(_cnbase, max_agents=2, resume=False, reset="cell")
assert not os.path.isfile(_cne.checkpoint_path), "no-resume cell kept the checkpoint"
print("RESET_CELL_NO_RESUME_OK")

# --- #1277: torn rows must not kill startup under either reset mode ---
import contextlib as _contextlib  # noqa: E402
import io as _io  # noqa: E402

for _mode in ("lineage", "cell"):
    for _shape, _agents in (
        ("dict", {"a": {"agent_id": "a", "agent_type": "linear"}}),
        (
            "list",
            [
                {
                    "agent_id": "ok",
                    "agent_type": "linear",
                    "episodes": 1,
                    "total_reward": 0.0,
                },
                "junk",
            ],
        ),
    ):
        _base = os.path.join(tmpdir, f"creset-{_mode}-{_shape}")
        _rdir = os.path.join(_base, "registry")
        os.makedirs(_rdir, exist_ok=True)
        with open(os.path.join(_rdir, "registry.json"), "w") as _f:
            json.dump({"agents": _agents}, _f)
        with _contextlib.redirect_stdout(_io.StringIO()) as _out:
            _cond = Conductor(_base, max_agents=3, resume=True, reset=_mode)
        _message = _out.getvalue()
        assert "Warning" in _message, _message
        assert _cond.registry.snapshot()["total"] == (0 if _shape == "dict" else 1)
print("RESET_CORRUPT_STARTUP_OK")

# --- #290 disconnect != death: dropped sockets reconnect, never death-log ---
import ml.conductor.supervisor as _sup  # noqa: E402


class _DropEnv(_FakeEnv):
    def __init__(self):
        self.resets = 0

    async def reset(self):
        self.resets += 1
        if self.resets <= 2:
            raise ConnectionError("server restarting")
        return await super().reset()


async def _reconnect_check():
    r = Registry(os.path.join(tmpdir, "reconn"), max_agents=5)
    r.register("rc", "linear")
    _deaths = []

    class _M:
        def log_agent_death(self, aid, eps, tot, error=None):
            _deaths.append((aid, error))

        def log_episode(self, *a, **k):
            pass

    sup = Supervisor(r, max_concurrent=1, metrics=_M())
    _envs = []
    with _mock.patch.object(_sup, "_RECONNECT_BASE_S", 0.01):
        assert (
            await sup.start_agent(
                "rc", lambda aid: _envs.append(_DropEnv()) or _envs[-1], lambda o, a: 0
            )
            is True
        )
        for _ in range(100):
            _task = sup._tasks.get("rc")
            if (
                _envs
                and _envs[0].resets >= 3
                and _task is not None
                and _task.episodes >= 1
            ):
                break
            await asyncio.sleep(0.05)
        assert _envs[0].resets >= 3
        assert _task.reconnects == 0
        assert _task.episodes >= 1
        assert _deaths == []
        assert r.get("rc").alive is True
        await sup.stop_all()
    return True


assert asyncio.run(_reconnect_check())


# --- #921: the per-agent stagger must not follow the interpreter hash seed ---
# A salted hash() gave the same agent a different delay after a restart;
# pinning the CRC32 value keeps a fleet-wide reconnect spread reproducible.
class _OneDropEnv(_FakeEnv):
    def __init__(self):
        self.resets = 0

    async def reset(self):
        self.resets += 1
        if self.resets == 1:
            raise ConnectionError("server restarting")
        return await super().reset()


async def _stagger_check():
    delays = []

    async def _no_sleep(delay):
        if delay:  # the fake env's zero sleeps are not reconnects
            delays.append(delay)

    at = AgentTask("stagger-921", _OneDropEnv(), lambda o, a: 0)
    gen = at.run()
    with _mock.patch.object(_sup.asyncio, "sleep", _no_sleep):
        event = await gen.__anext__()
        at.cancel()
        await gen.aclose()
    assert event["episode"] == 1
    expected = (
        min(_sup._RECONNECT_MAX_S, _sup._RECONNECT_BASE_S * 2)
        + (zlib.crc32(b"stagger-921") % 1000) / 1000.0
    )
    assert delays == [expected], delays
    assert delays[0] == 2.147, delays
    return True


assert asyncio.run(_stagger_check())
print("RECONNECT_STAGGER_STABLE_OK")

# ...while a genuine crash still kills exactly once, with the error --
# covered above by DEATH_CRASH_OK (re-running _crash_check here would
# double-count its append-mode jsonl).
print("DISCONNECT_NOT_DEATH_OK")


# --- #1882: a flush that fails midway retries only the unwritten events ---
def _metrics_partial_flush():
    path = os.path.join(tmpdir, "partial.jsonl")
    logger = MetricsLogger(path)
    for i in range(3):
        logger.log("episode", n=i)
    real = logger._write_line
    writes = {"n": 0}

    def flaky(event):
        writes["n"] += 1
        if writes["n"] == 2:
            raise OSError("disk full")
        real(event)

    logger._write_line = flaky
    try:
        logger.flush()
    except OSError:
        pass
    else:
        raise AssertionError("flush should have raised")
    logger._write_line = real
    logger.flush()
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    assert [row["n"] for row in rows] == [0, 1, 2], rows


_metrics_partial_flush()
print("METRICS_PARTIAL_FLUSH_OK")


# --- #1955: a half-written line is cut back before the retry ---
def _metrics_partial_write():
    import builtins

    path = os.path.join(tmpdir, "partial-write.jsonl")
    logger = MetricsLogger(path)
    logger.log("first", n=1)
    logger.log("second", n=2)
    real_open = builtins.open
    state = {"n": 0}

    class HalfWriter:
        def __init__(self, f):
            self.f = f

        def write(self, data):
            self.f.write(data[: len(data) // 2])
            self.f.flush()
            raise OSError(28, "No space left on device")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

    def fake_open(file, *args, **kwargs):
        f = real_open(file, *args, **kwargs)
        if os.path.abspath(str(file)) == os.path.abspath(path):
            state["n"] += 1
            if state["n"] == 1:
                return HalfWriter(f)
        return f

    builtins.open = fake_open
    try:
        try:
            logger.flush()
        except OSError:
            pass
        else:
            raise AssertionError("flush should have raised")
    finally:
        builtins.open = real_open
    # Both events stay buffered: the failed one had no complete line.
    assert [e["event"] for e in logger._buffer] == ["first", "second"]
    logger.flush()
    with real_open(path) as f:
        rows = [json.loads(line) for line in f]
    assert [row["n"] for row in rows] == [1, 2], rows


_metrics_partial_write()
print("METRICS_PARTIAL_WRITE_OK")


# --- #1883: an open rotated segment does not escape the rotation ---
def _metrics_rotation_best_effort():
    from ml.conductor import metrics as metrics_module
    from unittest import mock

    path = os.path.join(tmpdir, "rot.jsonl")
    for i in range(1, 6):
        with open(f"{path}.{i}", "w") as f:
            f.write("old\n")
    with open(path, "w") as f:
        f.write("x" * 2048)
    logger = MetricsLogger(path, buffer_size=1, rotate_mb=0.001)
    real_replace = metrics_module.os.replace

    def picky(src, dst):
        if str(src).endswith(".1") and str(dst).endswith(".2"):
            raise PermissionError("segment is open")
        return real_replace(src, dst)

    with mock.patch.object(metrics_module.os, "replace", picky):
        logger.log("probe", value=1)  # buffer full -> flush -> rotate
    with open(f"{path}.1") as f:
        # The blocked segment was not shifted, so the new file must not
        # overwrite it either (#1930).
        assert f.read() == "old\n"
    logger.log("probe", value=2)  # logging continues
    with open(f"{path}.1") as f:
        text = f.read()
    assert text.startswith("x" * 2048)
    assert '"value": 2' in text


_metrics_rotation_best_effort()
print("METRICS_ROTATION_OK")


# --- #1930: a blocked shift does not let the next one overwrite it ---
def _metrics_rotation_blocked_middle_keeps_segments():
    from ml.conductor import metrics as metrics_module
    from unittest import mock

    path = os.path.join(tmpdir, "rot2.jsonl")
    for i in range(1, 6):
        with open(f"{path}.{i}", "w") as f:
            f.write(f"segment-{i}\n")
    with open(path, "w") as f:
        f.write("x" * 2048)
    logger = MetricsLogger(path, buffer_size=1, rotate_mb=0.001)
    real_replace = metrics_module.os.replace

    def picky(src, dst):
        if str(src).endswith(".3") and str(dst).endswith(".4"):
            raise PermissionError("segment is open")
        return real_replace(src, dst)

    with mock.patch.object(metrics_module.os, "replace", picky):
        logger.log("probe", value=1)
    contents = {}
    for i in range(1, 6):
        if os.path.exists(f"{path}.{i}"):
            with open(f"{path}.{i}") as f:
                contents[i] = f.read().strip()
    assert contents.get(3) == "segment-3", contents
    assert contents.get(2) == "segment-2", contents
    # The higher segment still shifted into the free slot.
    assert contents.get(5) == "segment-4", contents


_metrics_rotation_blocked_middle_keeps_segments()
print("METRICS_ROTATION_BLOCKED_MIDDLE_OK")


# #2535: truncated step ends the episode for bookkeeping but passes terminal
# (not done) to the learn hook so the TD bootstrap survives the step cap.
_trunc_learn_calls = []


class _TruncEnv:
    async def reset(self):
        await asyncio.sleep(0)
        return {"obs": 0}

    async def step(self, action):
        await asyncio.sleep(0)
        return ({"obs": 1}, 1.0, True, {"truncated": True})

    def valid_action_mask(self):
        return [1] * 4


async def _trunc_hook_run():
    _r = Registry(os.path.join(tmpdir, "trunclearn"), max_agents=5)
    _sup = Supervisor(_r)
    _ok = await _sup.start_agent(
        "tl1",
        lambda aid: _TruncEnv(),
        lambda obs, aid: 0,
        learn_hook=lambda p, a, r, n, d, m: _trunc_learn_calls.append(d),
    )
    assert _ok
    await asyncio.sleep(0.2)
    await _sup.stop_all()


asyncio.run(_trunc_hook_run())
assert _trunc_learn_calls and all(
    d is False for d in _trunc_learn_calls
), _trunc_learn_calls
print("TRUNCATED_LEARN_TERMINAL_OK")

print("ALL_CONDUCTOR_OK")

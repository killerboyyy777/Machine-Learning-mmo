"""PBT unit tests (no live server needed).

Run from the repo root:  python tests/test_pbt.py
Covers #38: exploit copies winner weights + mutated hparams to the loser,
no-op on tied fitness, min_episodes gating, Conductor wiring.
"""

import asyncio
import json
import os
import sys
import tempfile

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml.conductor import soak
from ml.conductor.conductor import Conductor
from ml.conductor.metrics import MetricsLogger
from ml.conductor.pbt import PBTManager
from ml.conductor.registry import Registry
from ml.structured_log import StructuredLog


def _with_shaping(cls):
    """Give a DQN fake the shaper's slice of the agent interface."""
    cls.intrinsic_accept = 0.1
    cls.intrinsic_progress = 0.2
    cls._rnd_weight = lambda self: 0.0
    cls.rnd_bonus = lambda self, features: 0.0
    return cls


tmpdir = tempfile.mkdtemp()
reg = Registry(os.path.join(tmpdir, "reg"), max_agents=10)
mlog = MetricsLogger(os.path.join(tmpdir, "m.jsonl"))

ids = []
for i in range(4):
    aid = f"p{i}"
    reg.register(aid, "torch")
    ids.append(aid)

pbt = PBTManager(
    reg,
    mlog,
    min_episodes=5,
    min_delta=0.01,
    # Bounds are what let a numeric key mutate without an allowlist; a key
    # with neither never moves (#1647).
    bounds={"lr": (0.0001, 0.01), "batch": (1, 256)},
)
for aid in ids:
    pbt.register(aid, {"lr": 0.001, "batch": 32, "tag": "fixed", "warmup": 50})

# --- min_episodes gating: nobody trained yet -> no ops ---
assert pbt.step() == []
print("PBT_GATED_OK")

# --- exploit: bottom copies top (weights + mutated hparams) ---
winner, mid1, mid2, loser = ids[0], ids[1], ids[2], ids[3]
wentry = reg.get(winner)
os.makedirs(os.path.dirname(wentry.checkpoint_path) or ".", exist_ok=True)
with open(wentry.checkpoint_path, "w") as f:
    f.write("winner-weights")
pbt.report(winner, 10.0, episodes=6)
pbt.report(mid1, 5.0, episodes=6)
pbt.report(mid2, 4.0, episodes=6)
pbt.report(loser, 1.0, episodes=6)
ops = pbt.step()
assert len(ops) == 1, ops
op = ops[0]
assert op["winner"] == winner and op["loser"] == loser, op
assert op["weights_copied"] is True
lentry = reg.get(loser)
with open(lentry.checkpoint_path) as f:
    assert f.read() == "winner-weights"
lh = pbt._members[loser]["hparams"]
assert lh["tag"] == "fixed"  # non-numeric preserved
assert lh["warmup"] == 50  # no bound and not allowlisted: never moves
assert 0.0008 <= lh["lr"] <= 0.0012  # mutated around winner lr
assert 25 <= lh["batch"] <= 39  # int hparam mutated, stays int
assert pbt._members[loser]["episodes"] == 0  # must re-prove
mlog.flush()
with open(os.path.join(tmpdir, "m.jsonl")) as f:
    evs = [json.loads(line) for line in f]
assert any(e["event"] == "pbt_exploit" for e in evs)
print("PBT_EXPLOIT_OK")

# --- bounds clamp the multiplicative step into the declared range (#1647) ---
pbt_bounds = PBTManager(
    None, None, perturb=(0.1, 10.0), bounds={"gamma": (0.0, 0.999), "batch": (1, 8)}
)
for _ in range(200):
    moved = pbt_bounds.mutate({"gamma": 0.99, "batch": 8, "momentum": 0.9})
    assert 0.0 <= moved["gamma"] <= 0.999, moved
    assert 1 <= moved["batch"] <= 8 and isinstance(moved["batch"], int), moved
    assert moved["momentum"] == 0.9, moved
# The shipped plugin keys are bounded without any caller config.
defaults = PBTManager(None, None, perturb=(0.1, 10.0))
original = {"gamma": 0.99, "epsilon": 0.5, "learn_every": 4}
moved_keys = set()
for _ in range(200):
    moved = defaults.mutate(original)
    assert 0.0 <= moved["gamma"] <= 0.999, moved
    assert 0.0 <= moved["epsilon"] <= 1.0, moved
    assert 1 <= moved["learn_every"] <= 1024, moved
    moved_keys.update(k for k, v in moved.items() if v != original[k])
assert moved_keys == set(original), moved_keys
# A fractional low bound on an int key still leaves the value inside it.
fractional = PBTManager(None, None, perturb=(0.1, 0.1), bounds={"batch": (2.5, 8)})
assert fractional.mutate({"batch": 1})["batch"] >= 3
# A range that holds no integer never clamps below its low bound (#1812):
# the key keeps its value instead of being forced down to floor(high).
empty_range = PBTManager(None, None, perturb=(0.1, 10.0), bounds={"batch": (2.5, 2.9)})
for _ in range(50):
    assert empty_range.mutate({"batch": 1})["batch"] == 1
# Inverted or non-finite bounds are a config error, not a silent clamp.
for bad in ({"batch": (8, 1)}, {"gamma": (0.0, float("nan"))}):
    try:
        PBTManager(None, None, bounds=bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f"bounds {bad!r} must be refused")
print("PBT_BOUNDS_OK")

# --- no-op when the gap is within noise (tied pair skips exploit) ---
pbt2 = PBTManager(reg, None, min_episodes=1, min_delta=0.5)
pbt2.register("a", {"lr": 0.01})
pbt2.register("b", {"lr": 0.01})
pbt2.report("a", 5.0, episodes=2)
pbt2.report("b", 5.2, episodes=2)  # gap 0.2 < 0.5
assert pbt2.step() == []
# Re-registering an existing member keeps its evolved state (#1766).
pbt2.register("a", {"lr": 9.9})
_member = pbt2.snapshot()["a"]
assert _member["hparams"] == {"lr": 0.01} and _member["episodes"] == 2, _member
print("PBT_MIN_DELTA_OK")

# --- Conductor wiring: opt-in PBT, enroll + report + status ---
c = Conductor(os.path.join(tmpdir, "cond"), max_agents=4, pbt={})
assert c.pbt is not None
c2 = Conductor(os.path.join(tmpdir, "cond2"), max_agents=4)
assert c2.pbt is None
c2.report_fitness("x", 1.0)  # no-op, no crash
e = c.registry.register("c0", "linear")
c.enroll_pbt("c0", {"lr": 0.002})
c.report_fitness("c0", 3.0, episodes=11)
assert c.status()["pbt"]["c0"]["fitness"] == 3.0
# vector passthrough: goal-weighted fitness surfaces through Conductor
# (partial goals compose: missing axes read 0).
c.registry.register("c1", "linear", goal={"w_gold": 1.0})
c.enroll_pbt("c1", {"lr": 0.002})
c.report_fitness("c1", -1.0, episodes=11, vector={"gold": 4.0})
assert c.status()["pbt"]["c1"]["fitness"] == 4.0
print("PBT_CONDUCTOR_OK")

# --- #1352: a null-checkpoint loser is skipped, not a TypeError ---
reg_null = Registry(os.path.join(tmpdir, "reg-null"), max_agents=4)
wn = reg_null.register("wn", "torch")
reg_null.register("ln", "torch")
os.makedirs(os.path.dirname(wn.checkpoint_path) or ".", exist_ok=True)
with open(wn.checkpoint_path, "w") as f:
    f.write("winner-weights")
reg_null.save()
# A resumed row carries "checkpoint": null from disk, not from a caller write.
null_path = os.path.join(tmpdir, "reg-null", "registry.json")
with open(null_path) as f:
    null_rows = json.load(f)
for row in null_rows["agents"]:
    if row["agent_id"] == "ln":
        row["checkpoint"] = None
with open(null_path, "w") as f:
    json.dump(null_rows, f)
reg_null = Registry(os.path.join(tmpdir, "reg-null"), max_agents=4)
reg_null.load()
pbt_null = PBTManager(
    reg_null, None, min_episodes=1, min_delta=0.01, mutate_keys={"lr"}
)
pbt_null.register("wn", {"lr": 0.01})
pbt_null.register("ln", {"lr": 0.01})
pbt_null.report("wn", 10.0)
pbt_null.report("ln", 1.0)
null_ops = pbt_null.step()
assert len(null_ops) == 1 and null_ops[0]["loser"] == "ln", null_ops
assert null_ops[0]["weights_copied"] is False, null_ops
assert pbt_null._members["ln"]["hparams"]["lr"] != 0.01
print("PBT_NULL_CHECKPOINT_OK")


# --- #1951: exploit never copies a checkpoint across agent types ---
reg_mixed = Registry(os.path.join(tmpdir, "reg-mixed"), max_agents=4)
wm = reg_mixed.register("torch_win", "torch")
lm = reg_mixed.register("linear_lose", "linear")
for entry, payload in ((wm, b"TORCH-PICKLE"), (lm, b'{"weights": []}')):
    os.makedirs(os.path.dirname(entry.checkpoint_path), exist_ok=True)
    with open(entry.checkpoint_path, "wb") as f:
        f.write(payload)
pbt_mixed = PBTManager(reg_mixed, None, min_episodes=1, min_delta=0.0, exploit_frac=0.5)
pbt_mixed.register("torch_win", {"lr": 0.01})
pbt_mixed.register("linear_lose", {"lr": 0.01})
pbt_mixed.report("torch_win", 10.0)
pbt_mixed.report("linear_lose", 1.0)
assert pbt_mixed.step() == []
with open(lm.checkpoint_path, "rb") as f:
    assert f.read() == b'{"weights": []}'
# The pair is skipped whole: no cross-type genes either.
assert pbt_mixed._members["linear_lose"]["hparams"] == {"lr": 0.01}
print("PBT_MIXED_TYPE_OK")


# --- #2052: exploit never copies across incompatible checkpoint formats ---
def _pbt_checkpoint_format_guard():
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return
    import torch

    def write(path, her, width):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "format_version": 2,
                "obs_size": 100,
                "n_actions": 7,
                "policy_input_size": width,
                "her": her,
            },
            path,
        )

    reg_fmt = Registry(os.path.join(tmpdir, "reg-fmt"), max_agents=4)
    wf = reg_fmt.register("torch_her", "torch")
    lf = reg_fmt.register("torch_plain", "torch")
    write(wf.checkpoint_path, True, 104)
    write(lf.checkpoint_path, False, 100)
    with open(lf.checkpoint_path, "rb") as f:
        before = f.read()
    pbt_fmt = PBTManager(reg_fmt, None, min_episodes=1, min_delta=0.0, exploit_frac=0.5)
    pbt_fmt.register("torch_her", {"lr": 0.01})
    pbt_fmt.register("torch_plain", {"lr": 0.01})
    pbt_fmt.report("torch_her", 10.0)
    pbt_fmt.report("torch_plain", 1.0)
    # Both rows are "torch", but the winner's HER-shaped checkpoint would be
    # refused by the loser's plugin: the pair is skipped whole.
    assert pbt_fmt.step() == []
    with open(lf.checkpoint_path, "rb") as f:
        assert f.read() == before
    assert pbt_fmt._members["torch_plain"]["hparams"] == {"lr": 0.01}
    # Matching metadata keeps the normal copy path.
    write(wf.checkpoint_path, False, 100)
    ops = pbt_fmt.step()
    assert len(ops) == 1 and ops[0]["weights_copied"] is True, ops
    # A metadata value that is a multi-element tensor has no single truth
    # value. The pair is skipped, like a format mismatch, not a crash (#2174).
    pbt_fmt.exploit_done("torch_plain")
    pbt_fmt.report("torch_plain", 1.0)
    pbt_fmt.report("torch_her", 10.0)
    write(wf.checkpoint_path, torch.tensor([1.0, 2.0]), 100)
    assert pbt_fmt.step() == []
    pbt_fmt.exploit_done("torch_plain")
    pbt_fmt.report("torch_plain", 1.0)
    # A legacy winner (no metadata) is format 1, and a missing field is
    # unknown, not incompatible: a format-1 loser still copies (#2138).
    torch.save({"weights": 1}, wf.checkpoint_path)
    torch.save(
        {
            "format_version": 1,
            "obs_size": 100,
            "n_actions": 7,
            "policy_input_size": 100,
            "her": False,
        },
        lf.checkpoint_path,
    )
    ops = pbt_fmt.step()
    assert len(ops) == 1 and ops[0]["weights_copied"] is True, ops
    pbt_fmt.exploit_done("torch_plain")
    pbt_fmt.report("torch_plain", 1.0)
    # The unknown format still counts as 1: a format-2 loser would refuse it.
    torch.save({"weights": 1}, wf.checkpoint_path)
    write(lf.checkpoint_path, False, 100)
    assert pbt_fmt.step() == []
    pbt_fmt.exploit_done("torch_plain")
    pbt_fmt.report("torch_plain", 1.0)
    # The reverse direction stays conservative: a current winner with HER on
    # is not imposed on a legacy loser whose contract is unknown (#2052).
    torch.save({"format_version": 1, "her": True}, wf.checkpoint_path)
    torch.save({"weights": 1}, lf.checkpoint_path)
    assert pbt_fmt.step() == []
    print("PBT_CHECKPOINT_FORMAT_OK")

    # --- #2538: TD-objective provenance belongs to the format contract ---
    def write_objective(path, td_norm, td_clip, noop_penalty):
        torch.save(
            {
                "format_version": 2,
                "obs_size": 100,
                "n_actions": 7,
                "policy_input_size": 100,
                "her": False,
                "td_norm": td_norm,
                "td_clip": td_clip,
                "noop_penalty": noop_penalty,
            },
            path,
        )

    def objective_pair(winner_obj, loser_obj, expect_copy):
        write_objective(wf.checkpoint_path, *winner_obj)
        if loser_obj is None:
            write(lf.checkpoint_path, False, 100)
        else:
            write_objective(lf.checkpoint_path, *loser_obj)
        with open(lf.checkpoint_path, "rb") as f:
            before = f.read()
        pbt_fmt.exploit_done("torch_plain")
        pbt_fmt.report("torch_plain", 1.0)
        pbt_fmt.report("torch_her", 10.0)
        ops = pbt_fmt.step()
        with open(lf.checkpoint_path, "rb") as f:
            after = f.read()
        if expect_copy:
            assert len(ops) == 1 and ops[0]["weights_copied"] is True, ops
        else:
            assert ops == [], ops
            assert after == before

    base = (False, 5.0, 0.0)
    for winner_obj in ((True, 5.0, 0.0), (False, 2.0, 0.0), (False, 5.0, 0.1)):
        objective_pair(winner_obj, base, False)
    objective_pair(base, base, True)
    # A legacy loser lacks the objective fields: unknown, not incompatible.
    objective_pair((True, 5.0, 0.0), None, True)
    print("PBT_OBJECTIVE_METADATA_OK")


_pbt_checkpoint_format_guard()


# --- #2032: a failing metrics writer never ends a PBT round ---
class _BoomMetrics:
    def log(self, *args, **kwargs):
        raise OSError(28, "No space left on device")


reg_boom = Registry(os.path.join(tmpdir, "reg-boom"), max_agents=4)
for boom_id in ("b1", "b2"):
    reg_boom.register(boom_id, "linear")
pbt_boom = PBTManager(reg_boom, _BoomMetrics(), min_episodes=1, min_delta=0.0)
pbt_boom.register("b1", {"lr": 0.01})
pbt_boom.register("b2", {"lr": 0.01})
pbt_boom.report("b1", 10.0)
pbt_boom.report("b2", 1.0)
assert pbt_boom.step()  # the round completes with its metric lost
pbt_boom.prune([])  # the prune metric is lost too, no raise
print("PBT_METRICS_FAILURE_OK")

# --- #1742: a row checkpoint outside the registry root is never written ---
reg_escape = Registry(os.path.join(tmpdir, "reg-escape"), max_agents=4)
we = reg_escape.register("we", "torch")
reg_escape.register("le", "torch")
os.makedirs(os.path.dirname(we.checkpoint_path) or ".", exist_ok=True)
with open(we.checkpoint_path, "w") as f:
    f.write("winner-weights")
victim = os.path.join(tmpdir, "victim.txt")
with open(victim, "w") as f:
    f.write("keep me")
reg_escape.save()
escape_path = os.path.join(tmpdir, "reg-escape", "registry.json")
with open(escape_path) as f:
    escape_rows = json.load(f)
for row in escape_rows["agents"]:
    if row["agent_id"] == "le":
        row["checkpoint"] = victim
with open(escape_path, "w") as f:
    json.dump(escape_rows, f)
reg_escape = Registry(os.path.join(tmpdir, "reg-escape"), max_agents=4)
reg_escape.load()
assert reg_escape.get("le").checkpoint_path is None, reg_escape.get("le")
pbt_escape = PBTManager(reg_escape, None, min_episodes=1, min_delta=0.01)
pbt_escape.register("we", {"lr": 0.01})
pbt_escape.register("le", {"lr": 0.01})
pbt_escape.report("we", 10.0)
pbt_escape.report("le", 1.0)
escape_ops = pbt_escape.step()
assert len(escape_ops) == 1 and escape_ops[0]["loser"] == "le", escape_ops
assert escape_ops[0]["weights_copied"] is False, escape_ops
with open(victim) as f:
    assert f.read() == "keep me"
print("PBT_CHECKPOINT_CONTAINED_OK")


# --- #1355: faults of a PBT-rebuilt policy retire the slot ---
def _slot_retirement_regression():
    class _SlotEnv:
        async def reset(self):
            await asyncio.sleep(0)
            return {}

        async def step(self, action):
            await asyncio.sleep(0)
            return {}, 1.0, True, {}

        async def close(self):
            pass

    def factory(path, hparams):
        def broken(obs, agent_id):
            raise ValueError("broken rebuilt plugin")

        return broken, None, None

    cond = Conductor(
        os.path.join(tmpdir, "pbt-slot-retire"),
        max_agents=2,
        arrivals_per_minute=0,
        resume=False,
        pbt={},
        runners=[
            {
                "env_factory": lambda aid: _SlotEnv(),
                "policy_fn": lambda obs, aid: 0,
                "policy_factory": factory,
            }
        ],
    )

    async def go():
        for i in range(3):
            aid = f"sr{i}"
            cond.registry.register(aid, "custom")
            await cond._maybe_start(aid)
            for _ in range(200):
                if aid not in cond.supervisor._tasks:
                    break
                await asyncio.sleep(0.01)
            await cond.supervisor.reap()

    asyncio.run(go())
    assert cond._next_slot() is None, "a broken rebuilt policy must retire the slot"


_slot_retirement_regression()
print("PBT_SLOT_RETIREMENT_OK")

# --- #849: watcher-triggered reload keeps PBT's mutated hparams ---
watch_dir = os.path.join(tmpdir, "watch849")
os.makedirs(watch_dir)
cond = Conductor(
    os.path.join(tmpdir, "cond849"),
    max_agents=4,
    pbt={},
    reload=watch_dir,
    resume=False,
)
w849 = cond.registry.register(
    "w849", "linear", checkpoint=os.path.join(watch_dir, "w849.pt")
)
l849 = cond.registry.register(
    "l849", "linear", checkpoint=os.path.join(watch_dir, "l849.pt")
)
cond.enroll_pbt("w849", {"lr": 0.002, "batch": 32})
cond.enroll_pbt("l849", {"lr": 0.002, "batch": 32})
with open(w849.checkpoint_path, "w") as f:
    f.write("WINNER-WEIGHTS-v0")
with open(l849.checkpoint_path, "w") as f:
    f.write("LOSER-WEIGHTS-v0")
cond._watcher.interval = 0.0
assert cond._watcher.poll() == []

assert cond.pbt.hparams_for("ghost") is None
copied = cond.pbt.hparams_for("l849")
copied["lr"] = -1.0
assert cond.pbt.hparams_for("l849")["lr"] != -1.0  # accessor returns a copy

cond.report_fitness("w849", 10.0, episodes=11)
cond.report_fitness("l849", 1.0, episodes=11)
assert len(cond.pbt.step()) == 1  # copies winner weights onto loser

restarts = []


class _PbtReloadSupervisor:
    async def restart_agent(self, agent_id, hparams=None):
        restarts.append((agent_id, hparams))
        return True


cond.supervisor = _PbtReloadSupervisor()
asyncio.run(cond._reload_checkpoints())
assert restarts == [("l849", cond.pbt.hparams_for("l849"))], restarts
assert restarts[0][1], restarts  # enrolled agent never gets empty hparams
print("PBT_RELOAD_HPARAMS_OK")

# --- #1354: a floor move restarts a PBT member with its mutated genes ---
moved = []


class _PbtMoveSupervisor:
    async def restart_agent(self, agent_id, hparams=None, env_factory=None):
        moved.append((agent_id, hparams))
        return True


cond.supervisor = _PbtMoveSupervisor()
cond._agent_slots["l849"] = lambda aid: object()
applied = asyncio.run(cond._apply_moves([("l849", "town_square", "graveyard")]))
assert applied == [("l849", "town_square", "graveyard")], applied
assert moved == [("l849", cond.pbt.hparams_for("l849"))], moved
assert moved[0][1], moved  # enrolled member never gets empty hparams
print("PBT_FLOOR_MOVE_HPARAMS_OK")


def _pbt_slot_seed_regression():
    """#1767: a plugin slot enrolls with its config, so explore moves genes."""
    from unittest.mock import patch

    from ml.conductor import runners as runners_mod
    from ml.plugins.linear import LinearPlugin

    class _SeedEnv:
        async def reset(self):
            await asyncio.sleep(0)
            return {"obs": 0}

        async def step(self, action):
            await asyncio.sleep(0)
            return {"obs": 0}, 1.0, True, {}

        async def close(self):
            pass

    async def go():
        with patch.object(
            runners_mod, "make_env_factory", lambda **kw: (lambda aid: _SeedEnv())
        ):
            cond = Conductor(
                os.path.join(tmpdir, "pbt-seed"),
                max_agents=1,
                arrivals_per_minute=0,
                mean_lifetime_episodes=10**9,
                resume=False,
                pbt={},
                runners=[{"plugin": "linear", "config": {"epsilon": 0.1}, "env": {}}],
            )
            cond.registry.register("seed0", "linear")
            with patch.object(LinearPlugin, "act", lambda self, obs, aid, mask=None: 0):
                await cond._maybe_start("seed0")
                await asyncio.sleep(0.05)
        member = cond.pbt.snapshot().get("seed0")
        assert member is not None and member["hparams"].get("epsilon") == 0.1, member
        moved = cond.pbt.mutate(cond.pbt.hparams_for("seed0"))
        assert moved["epsilon"] != 0.1, moved
        assert 0.0 <= moved["epsilon"] <= 1.0, moved
        await cond.supervisor.stop_all()

    asyncio.run(go())


_pbt_slot_seed_regression()
print("PBT_SLOT_SEED_OK")


def _pbt_exploit_keeps_copied_weights():
    """#1808: a loser's own checkpoint save cannot overwrite the exploit copy
    before that loser's restart reads it."""
    reads = []

    class _ExploitEnv:
        def __init__(self):
            self._n = 0

        async def reset(self):
            await asyncio.sleep(0)
            self._n = 0
            return {"obs": 0}

        async def step(self, action):
            await asyncio.sleep(0)
            self._n += 1
            return ({"obs": self._n}, 1.0, True, {})

    class _Stub:
        def __init__(self, aid):
            self.aid = aid

        def learn(self, *a):
            return None

        def save(self, path):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as f:
                f.write(f"own-{self.aid}")
            return True

    def policy_factory(path, hparams):
        content = None
        if path and os.path.isfile(path):
            with open(path) as f:
                content = f.read()
        reads.append(content)
        stub = _Stub(os.path.basename(os.path.dirname(path)))
        return (lambda o, a: 0, stub.learn, None)

    cond = Conductor(
        os.path.join(tmpdir, "pbt-exploit-race"),
        max_agents=4,
        arrivals_per_minute=0,
        mean_lifetime_episodes=10**9,
        resume=False,
        pbt={"min_episodes": 1, "min_delta": 0.0, "exploit_frac": 0.5, "interval": 999},
        runners=[
            {
                "env_factory": lambda aid: _ExploitEnv(),
                "policy_fn": lambda o, a: 0,
                "policy_factory": policy_factory,
                "weight": 1,
            }
        ],
    )

    async def go():
        ids = []
        for _ in range(4):
            aid = cond.churn._spawn_one()
            await cond._maybe_start(aid)
            ids.append(aid)
        win_a, win_b, lose_0, lose_1 = ids
        for aid, fit in ((win_a, 9.0), (win_b, 10.0), (lose_0, 1.0), (lose_1, 2.0)):
            cond.pbt._members[aid] = {"hparams": {}, "fitness": fit, "episodes": 5}
        for aid in (win_a, win_b):
            path = cond.registry.get(aid).checkpoint_path
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as f:
                f.write(f"own-{aid}")
        ops = cond.pbt.step()
        assert len(ops) == 2, ops
        real_restart = cond.supervisor.restart_agent
        calls = []

        async def racing_restart(agent_id, hparams=None):
            calls.append(agent_id)
            if len(calls) == 1:
                # The other loser finishes an episode while this one restarts
                # and would save its own weights over the copied ones.
                cond._on_episode(ops[1]["loser"], {"reward": 1.0})
            return await real_restart(agent_id, hparams=hparams)

        cond.supervisor.restart_agent = racing_restart
        await cond._apply_pbt_ops(ops)
        second = ops[1]
        assert reads, "policy factory never ran"
        assert reads[-1] == f"own-{second['winner']}", (reads[-1], second)
        await cond.supervisor.stop_all()

    asyncio.run(go())


_pbt_exploit_keeps_copied_weights()
print("PBT_EXPLOIT_WEIGHTS_OK")

# --- goal-weighted fitness: weights influence selection (#288) ---
from ml.ml_env import GOAL_AXES, reward_vector  # noqa: E402

reg3 = Registry(os.path.join(tmpdir, "reg3"), max_agents=10)
_gold_goal = {"w_" + k: (1.0 if k == "gold" else 0.0) for k in GOAL_AXES}
_xp_goal = {"w_" + k: (1.0 if k == "xp" else 0.0) for k in GOAL_AXES}
reg3.register("gg", "linear", goal=_gold_goal)
reg3.register("gx", "linear", goal=_xp_goal)
pbt3 = PBTManager(reg3, None, min_episodes=1, min_delta=0.01)
pbt3.register("gg", {"lr": 0.01})
pbt3.register("gx", {"lr": 0.01})
v = reward_vector(
    score_gain=1.0, xp_gain=0.0, gold_delta=5.0, inv_delta=0.0, social=0.0, quest=2.0
)
# vector correctness: fitness equals the exact goal dot product, and the
# raw scalar is ignored once a vector is supplied.
pbt3.report("gg", -999.0, episodes=2, vector=v)
assert pbt3._members["gg"]["fitness"] == 5.0
pbt3.report("gx", 999.0, episodes=2, vector=v)
assert pbt3._members["gx"]["fitness"] == 0.0
# selection follows the weights: exploit copies the goal-aligned winner.
ops = pbt3.step()
assert len(ops) == 1 and ops[0]["winner"] == "gg" and ops[0]["loser"] == "gx", ops
print("PBT_GOAL_FITNESS_OK")
# no vector (or no entry goal): raw scalar path unchanged. The exploit
# above left gx pending; its restart consumes that first (#1861).
pbt3.exploit_done("gx")
pbt3.report("gx", 7.5, episodes=1)
assert pbt3._members["gx"]["fitness"] == 7.5
pbt3.report("ghost", 9.0, episodes=1, vector=v)  # unknown id: safe no-op
print("PBT_RAW_FITNESS_OK")

# --- #1607: a member is ranked by its mean, not its last episode ---
reg7 = Registry(os.path.join(tmpdir, "reg7"), max_agents=10)
pbt7 = PBTManager(reg7, None, min_episodes=1)
pbt7.register("m", {"lr": 0.01})
pbt7.report("m", 10.0)
pbt7.report("m", -10.0)
assert pbt7._members["m"]["fitness"] == 0.0, pbt7._members["m"]
assert pbt7._members["m"]["episodes"] == 2, pbt7._members["m"]
pbt7.report("m", 10.0, episodes=2)
assert abs(pbt7._members["m"]["fitness"] - 5.0) < 1e-9, pbt7._members["m"]
print("PBT_MEAN_FITNESS_OK")

# --- #1768: a non-finite sample never poisons the mean ---
pbt8 = PBTManager(reg7, None, min_episodes=1)
pbt8.register("m", {"lr": 0.01})
pbt8.report("m", float("nan"))
pbt8.report("m", 10.0)
assert pbt8._members["m"]["fitness"] == 10.0, pbt8._members["m"]
pbt8.report("m", float("inf"))
pbt8.report("m", -10.0)
assert pbt8._members["m"]["fitness"] == 0.0, pbt8._members["m"]
print("PBT_NONFINITE_FITNESS_OK")

# --- #1226: docs advertise opt-in PBT; the default soak stays a no-op ---
import re  # noqa: E402
from pathlib import Path  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
_SOAK = (_ROOT / "src" / "ml" / "conductor" / "soak.py").read_text(encoding="utf-8")
assert "--pbt" in _SOAK
assert re.search(r"\bpbt\s*=", _SOAK), "soak never passes pbt to Conductor"
_README = (_ROOT / "README.md").read_text(encoding="utf-8")
assert "soak.py --pbt" in _README
assert any(
    "PBT" in line and "does not enroll" in line for line in _README.splitlines()
), "README must state the default soak has no PBT rounds"
_CONTRIBUTING = (_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
assert "--pbt" in _CONTRIBUTING
print("PBT_DOC_CLAIM_OK")

# --- #39: goal-conditioned Q learning with hindsight replay -------------------
import contextlib  # noqa: E402
import io  # noqa: E402
from types import ModuleType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

from torch_agents import gcrl  # noqa: E402
from ml.plugins import torch_plugin  # noqa: E402


def test_gcrl_opt_in_flag():
    assert torch_plugin.TorchPlugin.config_schema()["her"]["default"] is False
    assert gcrl.policy_input_size(False) == gcrl.OBS_SIZE
    assert gcrl.policy_input_size(True) == gcrl.OBS_SIZE + gcrl.GOAL_DIM
    assert gcrl.GOAL_DIM == len(gcrl.GOAL_AXES)

    class Recorder:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.seen = []
            self.stored = []

        def act(self, features, epsilon, mask=None):
            self.seen.append(features)
            return 0

        def store(self, transition):
            self.stored.append(transition)

        def learn(self):
            pass

    fake = ModuleType("torch_agents.dqn_agent")
    fake.TorchDQNAgent = _with_shaping(Recorder)
    with patch.dict(sys.modules, {"torch_agents.dqn_agent": fake}):
        plugin = torch_plugin.TorchPlugin()
        assert plugin.her is False
        assert plugin._agent.kwargs == {}, plugin._agent.kwargs
        assert plugin.goal_dim is None
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin.act({"room": 1}, "a")
            plugin.learn({"p": 1}, 2, 3.0, {"n": 1}, False)
    assert plugin._agent.seen == [{"room": 1}], plugin._agent.seen
    stored = plugin._agent.stored[0]
    assert stored["reward"] == 3.0
    assert "goal" not in stored and "next_achieved" not in stored, stored
    print("GCRL_FLAG_OFF_OK")


def test_gcrl_sparse_reward_rule():
    two = [0.5, 0.5] + [0.0] * (gcrl.GOAL_DIM - 2)
    matched = [0.5, 0.5] + [0.0] * (gcrl.GOAL_DIM - 2)
    assert gcrl.sparse_reward(matched, two) == 1.0
    assert gcrl.sparse_reward([0.5, 0.49] + [0.0] * (gcrl.GOAL_DIM - 2), two) == 0.0
    assert gcrl.sparse_reward(matched, two, threshold=1.2) == 0.0
    assert (
        gcrl.sparse_reward([0.6, 0.6] + [0.0] * (gcrl.GOAL_DIM - 2), two, threshold=1.2)
        == 1.0
    )
    assert gcrl.sparse_reward([0.0, 9.0], [0.5, 0.0]) == 0.0
    assert gcrl.sparse_reward([9.0, 9.0], [0.0, 0.0]) == 0.0
    print("GCRL_SPARSE_REWARD_OK")


def test_gcrl_vector_lengths_are_checked():
    # A truncating zip silently compared only the shared prefix, so a short
    # achieved vector could satisfy every target it never carried.
    for call in (
        lambda: gcrl.add_vectors([1.0, 2.0], [1.0]),
        lambda: gcrl.sparse_reward([1.0], [1.0, 0.0]),
    ):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("a mismatched vector length was truncated")
    print("GCRL_LENGTH_MISMATCH_OK")


def test_gcrl_goal_and_flow_vectors():
    goal = {"w_gold": 0.5, "w_xp": 0.25}
    vector = gcrl.goal_vector(goal)
    assert vector[gcrl.GOAL_AXES.index("gold")] == 0.5
    assert vector[gcrl.GOAL_AXES.index("xp")] == 0.25
    assert sum(vector) == 0.75
    flows = gcrl.flows_vector({"gold": 2.0, "score": -1.0})
    assert flows[gcrl.GOAL_AXES.index("gold")] == 2.0
    assert flows[gcrl.GOAL_AXES.index("score")] == -1.0
    assert gcrl.add_vectors(flows, flows)[gcrl.GOAL_AXES.index("gold")] == 4.0
    print("GCRL_VECTORS_OK")


class _FixedRng:
    def choice(self, values):
        return values[-1]


def test_gcrl_her_relabeling():
    desired = [1.0] + [0.0] * (gcrl.GOAL_DIM - 1)
    achieved = [0.0, 2.0] + [0.0] * (gcrl.GOAL_DIM - 2)
    transition = {
        "state": [1.0],
        "action": 3,
        "reward": 0.0,
        "next_achieved": list(achieved),
        "goal": list(desired),
    }
    relabeled = gcrl.her_relabel(transition, achieved)
    assert relabeled["reward"] == 1.0
    assert relabeled["goal"] == gcrl.normalize_goal(achieved)
    assert relabeled["achieved_goal"] == achieved
    assert relabeled["relabeled"] is True
    assert transition["reward"] == 0.0 and transition["goal"] == desired
    candidate = gcrl.sample_her_candidate([transition], rng=_FixedRng())
    assert list(candidate["next_achieved"]) == achieved

    earlier = dict(transition, episode="e", step=0, done=False)
    later = dict(transition, episode="e", step=1, done=False)
    other = dict(transition, episode="f", step=2, done=False)
    terminal = dict(transition, episode="e", step=3, done=True)
    batch = [earlier, later, other, terminal]
    assert gcrl.her_candidates(batch, earlier) == [later]
    assert gcrl.her_candidates(batch, later) == []
    assert gcrl.her_candidates(batch, terminal) == []
    print("GCRL_HER_RELABEL_OK")


def test_gcrl_checkpoint_refusal():
    old = {"obs_size": gcrl.OBS_SIZE, "n_actions": 7}
    assert gcrl.checkpoint_refusal(old, False) is None
    reason = gcrl.checkpoint_refusal(old, True)
    assert reason and "policy_input_size" in reason and "her=True" in reason
    wider = {"policy_input_size": gcrl.policy_input_size(True)}
    assert gcrl.checkpoint_refusal(wider, True) is None
    narrow = {"policy_input_size": gcrl.OBS_SIZE}
    assert "policy_input_size" in gcrl.checkpoint_refusal(narrow, True)
    print("GCRL_CHECKPOINT_OK")


def test_gcrl_plugin_captures_step_info():
    class Recorder:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.goal = []
            self.stored = []

        def set_goal(self, goal=None):
            self.goal = gcrl.goal_vector(goal)

        def act(self, features, epsilon, mask=None):
            return 1

        def store(self, transition):
            self.stored.append(transition)

        def learn(self):
            pass

    fake = ModuleType("torch_agents.dqn_agent")
    fake.TorchDQNAgent = _with_shaping(Recorder)

    class Env:
        def __init__(self):
            self.goal = {"w_score": 1.0}

        async def step(self, action):
            info = {
                "goal": {"w_score": 1.0},
                "reward_vector": {"score": 2.0},
            }
            return {}, 4.0, False, info

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": fake}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin = torch_plugin.TorchPlugin(her=True)
            assert plugin._agent.kwargs == {"her": True, "her_social": False}
            env = Env()
            policy = plugin.make_policy()
            assert policy({}, "a", None, env) == 1
            info = asyncio.run(env.step(0))[3]
            assert plugin._step_context == (env, info)
            plugin.learn({}, 0, 4.0, {}, False)
    stored = plugin._agent.stored[0]
    assert stored["reward"] == 1.0, stored
    assert stored["score_reward"] == 4.0
    assert stored["goal"][gcrl.GOAL_AXES.index("score")] == 1.0
    assert stored["next_achieved"][gcrl.GOAL_AXES.index("score")] == 2.0
    print("GCRL_PLUGIN_HER_OK")


def test_gcrl_plugin_reset_and_goal_fallback():
    class Recorder:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.goal = []
            self.stored = []

        def set_goal(self, goal=None):
            self.goal = gcrl.goal_vector(goal) if goal else []

        def act(self, features, epsilon, mask=None):
            return 1

        def store(self, transition):
            self.stored.append(transition)

        def learn(self):
            pass

    fake = ModuleType("torch_agents.dqn_agent")
    fake.TorchDQNAgent = _with_shaping(Recorder)

    class Env:
        def __init__(self):
            self.goal = None
            self.reset_calls = 0

        async def reset(self):
            self.reset_calls += 1
            return {}

        async def step(self, action):
            return (
                {},
                1.0,
                False,
                {
                    "goal": {},
                    "reward_vector": {"score": 3.0},
                },
            )

    sampled = {"w_score": 1.0}
    with patch.dict(sys.modules, {"torch_agents.dqn_agent": fake}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            with patch.object(torch_plugin, "sample_goal", return_value=sampled):
                plugin = torch_plugin.TorchPlugin(her=True)
                env = Env()
                plugin.make_policy()({}, "a", None, env)
                asyncio.run(env.step(0))
                plugin.learn({}, 0, 1.0, {}, False)
                stored = plugin._agent.stored[0]
                assert gcrl.has_positive_goal(stored["goal"]), stored
                assert stored["goal"][gcrl.GOAL_AXES.index("score")] == 1.0
                assert stored["reward"] == 1.0, stored
                assert plugin._achieved[id(env)][gcrl.GOAL_AXES.index("score")] == 3.0
                asyncio.run(env.reset())
                assert env.reset_calls == 1
                assert plugin._achieved[id(env)] == [0.0] * gcrl.GOAL_DIM
                assert plugin._episodes[id(env)]["step"] == 0
    print("GCRL_PLUGIN_RESET_GOAL_OK")


def test_gcrl_plugin_episode_identity():
    class Recorder:
        def __init__(self, **kwargs):
            self.goal = []
            self.stored = []

        def set_goal(self, goal=None):
            self.goal = gcrl.goal_vector(goal)

        def act(self, features, epsilon, mask=None):
            return 1

        def store(self, transition):
            self.stored.append(transition)

        def learn(self):
            pass

    fake = ModuleType("torch_agents.dqn_agent")
    fake.TorchDQNAgent = _with_shaping(Recorder)

    class Env:
        def __init__(self, score):
            self.goal = {"w_score": 1.0}
            self.score = score

        async def step(self, action):
            info = {"goal": self.goal, "reward_vector": {"score": self.score}}
            return {}, 1.0, False, info

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": fake}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin = torch_plugin.TorchPlugin(her=True)
            envs = (Env(1.0), Env(2.0))
            for env in envs:
                plugin.make_policy()({}, "a", None, env)
                asyncio.run(env.step(0))
                plugin.learn({}, 0, 1.0, {}, False)

    first, second = plugin._agent.stored
    assert first["episode"] != second["episode"], (first["episode"], second["episode"])
    assert first["episode"].startswith(f"{id(envs[0])}:"), first["episode"]
    assert second["episode"].startswith(f"{id(envs[1])}:"), second["episode"]
    assert gcrl.her_candidates([first, second], first) == []
    assert gcrl.her_candidates([first, second], second) == []
    print("GCRL_PLUGIN_EPISODE_ID_OK")


def test_gcrl_plugin_learn_without_reset():
    class Recorder:
        def __init__(self, **kwargs):
            self.goal = []
            self.stored = []

        def act(self, features, epsilon, mask=None):
            return 1

        def store(self, transition):
            self.stored.append(transition)

        def learn(self):
            pass

    fake = ModuleType("torch_agents.dqn_agent")
    fake.TorchDQNAgent = _with_shaping(Recorder)
    env = SimpleNamespace(goal={"w_score": 1.0})
    with patch.dict(sys.modules, {"torch_agents.dqn_agent": fake}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin = torch_plugin.TorchPlugin(her=True)
            plugin._step_context = (env, None)
            plugin.learn({}, 0, 1.0, {}, False)
    episode = plugin._agent.stored[0]["episode"]
    assert isinstance(episode, str) and str(id(env)) in episode, episode
    print("GCRL_PLUGIN_LEARN_WITHOUT_RESET_OK")


def test_gcrl_agent_learn_with_torch():
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return
    import torch_agents.dqn_agent as dqn_module
    from torch_agents.dqn_agent import TorchDQNAgent
    from ml_env import N_ACTIONS

    import torch

    plain = TorchDQNAgent(replay_size=8, batch_size=4)
    assert plain.q.trunk[0].in_features == gcrl.OBS_SIZE
    # get_q is a shortcut through the same trunk and head as forward; if the
    # two ever disagree, act() and the TD target train on different Q values.
    probe = torch.rand(4, gcrl.OBS_SIZE)
    assert torch.equal(plain.q.get_q(probe), plain.q(probe)["q"])
    her = TorchDQNAgent(her=True, replay_size=8, batch_size=4)
    assert her.q.trunk[0].in_features == gcrl.policy_input_size(True)
    with tempfile.TemporaryDirectory() as tmp:
        plain_path = os.path.join(tmp, "plain.pt")
        plain.save_weights(plain_path)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert her.load_weights(plain_path) is False
        assert "Refusing checkpoint" in out.getvalue(), out.getvalue()
        her_path = os.path.join(tmp, "her.pt")
        her.save_weights(her_path)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert plain.load_weights(her_path) is False
        message = out.getvalue()
        assert "policy_input_size" in message and "her=False" in message, message

    def base_transition(step):
        return {
            "state": [0.1] * gcrl.OBS_SIZE,
            "action": step % N_ACTIONS,
            "reward": 0.0,
            "next_state": [0.1] * gcrl.OBS_SIZE,
            "next_mask": [1] * N_ACTIONS,
            "done": False,
        }

    widths = []
    real_plain_q = plain.q.forward

    def plain_q(x):
        widths.append(int(x.shape[1]))
        return real_plain_q(x)

    with patch.object(plain.q, "forward", side_effect=plain_q):
        for step in range(4):
            plain.store(base_transition(step))
        plain.learn()
    assert widths == [gcrl.OBS_SIZE], widths

    goal = [5.0] + [0.0] * (gcrl.GOAL_DIM - 1)
    her_widths = []
    real_her_q = her.q.forward

    def her_q(x):
        her_widths.append(int(x.shape[1]))
        return real_her_q(x)

    for step, score in enumerate((0.0, 0.5, 1.0, 2.0)):
        transition = base_transition(step)
        achieved = [score] + [0.0] * (gcrl.GOAL_DIM - 1)
        transition.update(
            goal=list(goal),
            next_achieved=achieved,
            episode="e",
            step=step,
        )
        her.store(transition)
    relabeled = []
    real_relabel = dqn_module.her_relabel

    def spy_relabel(transition, achieved=None):
        result = real_relabel(transition, achieved)
        relabeled.append(result)
        return result

    with patch.object(dqn_module, "her_relabel", side_effect=spy_relabel):
        with patch.object(her.q, "forward", side_effect=her_q):
            losses = her.learn()
    assert all(v is not None for v in losses.values()), losses
    assert len(relabeled) >= 2
    for copy in relabeled:
        assert copy["goal"] != goal, copy["goal"]
        assert copy["reward"] == gcrl.sparse_reward(
            copy["next_achieved"], copy["achieved_goal"]
        )
    # The suffix includes the step that reached the sampled goal, so at least
    # one copy pays the hindsight success reward.
    assert any(copy["reward"] == 1.0 for copy in relabeled), relabeled
    assert her_widths == [gcrl.policy_input_size(True)], her_widths
    print("GCRL_TORCH_LEARN_OK")


def test_gcrl_farm_legacy_args():
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return
    sys.path.insert(0, os.path.join(_ROOT, "src", "torch_agents"))
    from torch_farm import Runner

    args = SimpleNamespace(
        name_prefix="T", url="ws://x", spawn_spread=False, reward_formula=None
    )
    farm = SimpleNamespace(
        args=args,
        agent=SimpleNamespace(
            intrinsic_accept=1.0,
            intrinsic_progress=2.0,
            _rnd_weight=lambda: 0.0,
        ),
        spawn_rooms=[],
        spawn_room_for=lambda index: None,
    )
    runner = Runner(0, farm)
    assert getattr(args, "her", False) is False
    assert runner.achieved == [0.0] * gcrl.GOAL_DIM
    assert runner.shaper.shape(farm.agent, {"gold_raw": 0}, [], {}).quest_reward == 0.0
    print("GCRL_LEGACY_ARGS_OK")


def test_gcrl_sampler_reaches_sparse_reward():
    assert "novelty" not in gcrl.USABLE_AXES
    assert "social" not in gcrl.USABLE_AXES
    assert len(gcrl.USABLE_AXES) == gcrl.GOAL_DIM - 2
    assert set(gcrl.GROUP_AXES) == set(gcrl.USABLE_AXES) | {"social"}
    for _ in range(8):
        goal = gcrl.sample_goal()
        assert set(goal) == {"w_" + axis for axis in gcrl.GOAL_AXES}, goal
        assert goal["w_novelty"] == 0.0, goal
        assert goal["w_social"] == 0.0, goal
        assert abs(sum(goal.values()) - 1.0) < 1e-9, goal
    # A registry or PBT goal cannot reintroduce the unreachable novelty axis.
    assert gcrl.goal_vector({"w_novelty": 1.0}) == [0.0] * gcrl.GOAL_DIM
    solo = gcrl.goal_vector(gcrl.sample_goal())
    achieved = list(solo)
    achieved[gcrl.GOAL_AXES.index("social")] = 0.0
    assert gcrl.sparse_reward(achieved, solo) == 1.0
    # Group play opts social back in explicitly.
    grouped = gcrl.sample_goal(axes=gcrl.GROUP_AXES)
    assert grouped["w_social"] > 0.0, grouped
    assert abs(sum(grouped.values()) - 1.0) < 1e-9, grouped
    print("GCRL_SAMPLER_REACHABLE_OK")


def test_social_goal_opt_in_trainers():
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return
    from torch_agents.dqn_agent import TorchDQNAgent

    base = dict(hidden=8, replay_size=4, batch_size=2, rnd_hidden=8, rnd_dim=4)
    solo = TorchDQNAgent(her=True, **base)
    group = TorchDQNAgent(her=True, her_social=True, **base)
    social = gcrl.GOAL_AXES.index("social")
    assert solo.goal[social] == 0.0, solo.goal
    assert group.goal[social] > 0.0, group.goal
    assert solo.her_axes is None and tuple(group.her_axes) == tuple(gcrl.GROUP_AXES)

    sys.path.insert(0, os.path.join(_ROOT, "src", "torch_agents"))
    import torch_farm

    seen = []

    def fake_goal(axes=None):
        seen.append(axes)
        return {"w_social": 1.0}

    args = SimpleNamespace(
        name_prefix="T", url="ws://x", her=True, her_social=True, reward_formula=None
    )
    farm = SimpleNamespace(
        args=args, spawn_room_for=lambda index: None, stop=asyncio.Event()
    )
    with patch.object(torch_farm, "sample_goal", side_effect=fake_goal):
        runner = torch_farm.Runner(0, farm)

    obs = torch_farm.TextMMOEnv("stub")._build_obs()
    obs.update(gold_raw=0.0, inv_names=[], own_orders=[], score_raw=1.0)

    async def fake_reset(env, **kwargs):
        return dict(obs)

    with (
        patch.object(torch_farm, "reset_with_retry", fake_reset),
        patch.object(torch_farm, "sample_goal", side_effect=fake_goal),
    ):
        asyncio.run(runner.reset())
    assert seen == [gcrl.GROUP_AXES, gcrl.GROUP_AXES], seen
    print("SOCIAL_GOAL_OPT_IN_TRAINERS_OK")


def test_gcrl_her_reaching_transition_gets_credit():
    def step(index, score):
        return {
            "episode": "e",
            "step": index,
            "done": False,
            "reward": 0.0,
            "next_achieved": [score] + [0.0] * (gcrl.GOAL_DIM - 1),
        }

    transitions = [step(0, 0.0), step(1, 1.0), step(2, 2.0)]
    goal = transitions[-1]["next_achieved"]
    candidates = gcrl.her_candidates(transitions, transitions[0])
    candidate = gcrl.sample_her_candidate(candidates, rng=_FixedRng())
    assert list(candidate["next_achieved"]) == goal
    segment = gcrl.her_segment(transitions, transitions[0], goal)
    assert segment == transitions
    rewards = [gcrl.her_relabel(t, goal)["reward"] for t in segment]
    assert rewards == [0.0, 0.0, 1.0], rewards
    # Replay order is random: the segment still follows episode step numbers.
    shuffled = [transitions[2], transitions[0], transitions[1]]
    assert gcrl.her_segment(shuffled, transitions[0], goal) == transitions
    assert gcrl.her_segment(transitions[:2], transitions[0], goal) == []
    print("GCRL_HER_REACHING_STEP_OK")


def test_trainer_numeric_boundaries():
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return
    from torch_agents.dqn_agent import TorchDQNAgent

    base = dict(hidden=8, replay_size=4, batch_size=2, rnd_hidden=8, rnd_dim=4)
    bad = (
        {"td_clip": float("nan")},
        {"td_clip": float("inf")},
        {"td_clip": 0.0},
        {"td_clip": -1.0},
        {"rnd_lambda": float("nan")},
        {"rnd_lambda": float("inf")},
        {"rnd_lambda": -1.0},
        {"rnd_lambda_min": float("-inf")},
        {"rnd_lambda_min": -0.1},
    )
    for extra in bad:
        try:
            TorchDQNAgent(**base, **extra)
        except ValueError:
            pass
        else:
            raise SystemExit(f"FAIL: accepted numeric boundary {extra}")
    valid = TorchDQNAgent(**base, rnd_lambda=0.0, rnd_lambda_min=0.0)
    assert valid._rnd_weight() == 0.0
    assert valid.td_clip == 5.0
    print("TRAINER_NUMERIC_BOUNDARIES_OK")


def test_gcrl_plugin_keeps_episode_goal():
    class Recorder:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.goal = []
            self.goal_sets = []
            self.stored = []

        def set_goal(self, goal=None):
            self.goal_sets.append(goal)
            if goal:
                self.goal = gcrl.goal_vector(goal)

        def act(self, features, epsilon, mask=None):
            return 1

        def store(self, transition):
            self.stored.append(transition)

        def learn(self):
            pass

    fake = ModuleType("torch_agents.dqn_agent")
    fake.TorchDQNAgent = _with_shaping(Recorder)

    class Env:
        def __init__(self):
            self.goal = None

        async def step(self, action):
            return {}, 1.0, False, {"reward_vector": {"gold": 2.0}}

    with patch.dict(sys.modules, {"torch_agents.dqn_agent": fake}):
        with patch.object(torch_plugin, "flatten_obs", side_effect=lambda obs: obs):
            plugin = torch_plugin.TorchPlugin(her=True)
            env = Env()
            policy = plugin.make_policy()
            goals = []
            for _ in range(4):
                policy({}, "a", None, env)
                asyncio.run(env.step(0))
                plugin.learn({}, 0, 1.0, {}, False)
                goals.append(list(plugin._agent.goal))
    assert gcrl.has_positive_goal(goals[0]), goals[0]
    assert all(goal == goals[0] for goal in goals), goals
    assert all(goal is not None for goal in plugin._agent.goal_sets)
    assert [t["goal"] for t in plugin._agent.stored] == [goals[0]] * 4
    print("GCRL_PLUGIN_EPISODE_GOAL_OK")


def test_gcrl_farm_goals_stay_with_runner():
    sys.path.insert(0, os.path.join(_ROOT, "src", "torch_agents"))

    class Recorder:
        def __init__(self):
            self.goal = []
            self.act_goals = []
            self.set_calls = []
            self.stored = []
            self.t_step = 0
            self.best_score = float("-inf")
            self.intrinsic_accept = 0.0
            self.intrinsic_progress = 0.0

        def set_goal(self, goal=None):
            self.set_calls.append(gcrl.goal_vector(goal))
            if goal:
                self.goal = gcrl.goal_vector(goal)

        def _rnd_weight(self):
            return 0.0

        def _epsilon(self):
            return 0.0

        def act(self, features, epsilon, mask=None):
            self.act_goals.append(list(self.goal))
            return 0

        def store(self, transition):
            self.stored.append(transition)

        def learn(self):
            pass

        def save_weights(self, path):
            pass

    fake = ModuleType("dqn_agent")
    fake.TorchDQNAgent = _with_shaping(Recorder)
    with patch.dict(sys.modules, {"dqn_agent": fake}):
        import torch_farm

    agent = Recorder()
    args = SimpleNamespace(
        name_prefix="T",
        url="ws://x",
        spawn_spread=False,
        reward_formula=None,
        her=True,
        weights="weights.json",
        best_weights="best.json",
    )
    farm = SimpleNamespace(
        args=args,
        agent=agent,
        spawn_rooms=[],
        spawn_room_for=lambda index: None,
        stop=asyncio.Event(),
        steps=0,
        last_best_score=float("-inf"),
        reserve_step=None,
        checkpoint=None,
    )

    def reserve_step():
        farm.steps += 1
        return farm.steps <= 2

    async def checkpoint(force=False):
        return None

    farm.reserve_step = reserve_step
    farm.checkpoint = checkpoint

    runners = [torch_farm.Runner(i, farm) for i in (0, 1)]
    obs = torch_farm.TextMMOEnv("stub")._build_obs()
    obs.update(gold_raw=0.0, inv_names=[], own_orders=[], score_raw=1.0)

    async def fake_reset(env, **kwargs):
        await asyncio.sleep(0)
        return dict(obs)

    async def fake_step(self, action):
        await asyncio.sleep(0)
        return dict(obs), 1.0, False, {"reward_vector": {"gold": 2.0}}

    with (
        patch.object(torch_farm, "reset_with_retry", fake_reset),
        patch.object(torch_farm.TextMMOEnv, "step", fake_step),
    ):

        async def both():
            await asyncio.gather(runners[0].run(), runners[1].run())

        asyncio.run(both())

    first, second = runners
    first_goal = gcrl.goal_vector(first.env.goal)
    second_goal = gcrl.goal_vector(second.env.goal)
    assert first_goal != second_goal, (first_goal, second_goal)
    assert [t["goal"] for t in agent.stored] == [first_goal, second_goal], agent.stored
    assert agent.act_goals == [first_goal, second_goal], agent.act_goals
    assert agent.set_calls == [first_goal, second_goal], agent.set_calls
    print("GCRL_FARM_PER_RUNNER_GOAL_OK")


test_gcrl_opt_in_flag()
test_gcrl_sparse_reward_rule()
test_gcrl_vector_lengths_are_checked()
test_gcrl_goal_and_flow_vectors()
test_gcrl_her_relabeling()
test_gcrl_checkpoint_refusal()
test_gcrl_plugin_captures_step_info()
test_gcrl_plugin_reset_and_goal_fallback()
test_gcrl_plugin_episode_identity()
test_gcrl_plugin_learn_without_reset()
test_gcrl_agent_learn_with_torch()
test_gcrl_farm_legacy_args()
test_gcrl_sampler_reaches_sparse_reward()
test_social_goal_opt_in_trainers()
test_gcrl_her_reaching_transition_gets_credit()
test_trainer_numeric_boundaries()
test_gcrl_plugin_keeps_episode_goal()
test_gcrl_farm_goals_stay_with_runner()


def _offline_env(reward):
    """One-step episodes with a full reward vector, so goal fitness is
    proportional to the scalar reward whatever the sampled goal weights."""

    class Env:
        def __init__(self):
            self._state = {}
            self._n = 0

        async def reset(self):
            await asyncio.sleep(0)
            self._n = 0
            return {"obs": 0}

        async def step(self, action):
            await asyncio.sleep(0)
            self._n += 1
            return (
                {"obs": self._n},
                reward,
                True,
                {"reward_vector": {axis: reward for axis in GOAL_AXES}},
            )

    return Env()


def _offline_runner(reward):
    return {
        "env_factory": lambda agent_id: _offline_env(reward),
        "policy_fn": lambda obs, agent_id: 0,
        "weight": 1,
    }


async def _pbt_soak_flow():
    """Offline two-agent soak for opt-in wiring and the default-path no-op."""
    pbt_names = ("pbt_exploit", "pbt_reload", "pbt_checkpoint")
    pbt_events = []

    def track(cond):
        original = cond.metrics.log

        def log(event_type, **kwargs):
            if event_type in pbt_names:
                pbt_events.append((kwargs.get("session_id"), event_type))
            return original(event_type, **kwargs)

        cond.metrics.log = log

    base = os.path.join(tmpdir, "pbt-soak")
    counter = [0]

    class StubPolicy:
        def __init__(self, path):
            counter[0] += 1
            self.weights = f"w{counter[0]}"
            if path and os.path.isfile(path):
                with open(path) as f:
                    self.weights = f.read()

        def make_policy(self):
            return lambda obs, agent_id: 0

        def learn(self, *args, **kwargs):
            pass

        def save(self, path):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as f:
                f.write(self.weights)
            return True

    def policy_factory(path, hparams):
        stub = StubPolicy(path)
        return stub.make_policy(), stub.learn, None

    def pbt_kwargs(session_id):
        return {
            "min_episodes": 1,
            "min_delta": 0.01,
            "interval": 0.5,
            "session_id": session_id,
        }

    def runners():
        return [
            dict(_offline_runner(5.0), policy_factory=policy_factory),
            dict(_offline_runner(1.0), policy_factory=policy_factory),
        ]

    cond = Conductor(
        base,
        max_agents=2,
        arrivals_per_minute=0,
        mean_lifetime_episodes=10**9,
        runners=runners(),
        resume=False,
        pbt=pbt_kwargs("soak-1"),
        structured_log=StructuredLog(os.path.join(base, "structured.jsonl")),
    )
    track(cond)
    reports = []
    original_report = cond.pbt.report

    def record(agent_id, fitness, episodes=1, vector=None):
        reports.append((agent_id, fitness, vector))
        return original_report(agent_id, fitness, episodes, vector=vector)

    cond.pbt.report = record
    await cond.run(duration_seconds=3, wave_size=10, wave_delay=0.01)

    live = [e.agent_id for e in cond.registry.alive_agents()]
    assert len(live) == 2 and set(live) == set(cond.pbt.snapshot()), live
    episodes = sum(a["episodes"] for a in cond.registry.snapshot()["agents"])
    assert len(reports) == episodes and episodes > 1, (len(reports), episodes)
    assert all(set(v) == set(GOAL_AXES) for _, _, v in reports), reports
    checkpoint_contents = {}
    for entry in cond.registry.alive_agents():
        path = entry.checkpoint_path
        if entry.agent_id in live and path and os.path.isfile(path):
            with open(path) as f:
                checkpoint_contents[path] = f.read()
    assert len(set(checkpoint_contents.values())) < len(
        checkpoint_contents
    ), checkpoint_contents

    with open(os.path.join(base, "metrics.jsonl")) as f:
        events = [json.loads(line) for line in f]
    kinds = [e["event"] for e in events]
    assert "pbt_exploit" in kinds and "pbt_reload" in kinds, kinds
    assert "pbt_checkpoint" in kinds, kinds
    exploits = [e for e in events if e["event"] == "pbt_exploit"]
    assert any(op.get("weights_copied") for e in exploits for op in e["ops"]), exploits
    assert all(
        e["session_id"] == "soak-1" for e in events if e["event"] in pbt_names
    ), events
    first_counts = soak.count_metric_events(base, pbt_names, "soak-1")
    assert any(first_counts.values()), first_counts
    soak1_boundary = len(pbt_events)
    captured = {
        name: sum(
            1
            for sid, event in pbt_events[:soak1_boundary]
            if sid == "soak-1" and event == name
        )
        for name in pbt_names
    }
    assert first_counts == captured, (first_counts, captured)
    with open(os.path.join(base, "structured.jsonl")) as f:
        actions = [json.loads(line)["action"] for line in f]
    assert "pbt_exploit" in actions and "pbt_reload" in actions, actions

    saved = sorted(live)
    resumed = Conductor(
        base,
        max_agents=2,
        arrivals_per_minute=0,
        mean_lifetime_episodes=10**9,
        runners=runners(),
        pbt=pbt_kwargs("soak-2"),
    )
    track(resumed)
    await resumed.run(duration_seconds=2, wave_size=10, wave_delay=0.01)
    assert set(saved) <= set(resumed.pbt.snapshot()), resumed.pbt.snapshot()

    victim = saved[0]
    resumed.registry.mark_dead(victim)
    await resumed.supervisor.stop_agent(victim)
    await resumed.run(duration_seconds=2, wave_size=10, wave_delay=0.01)
    assert victim not in resumed.pbt.snapshot(), resumed.pbt.snapshot()
    soak2_boundary = len(pbt_events)

    third = Conductor(
        base,
        max_agents=2,
        arrivals_per_minute=0,
        mean_lifetime_episodes=10**9,
        runners=runners(),
        pbt=pbt_kwargs("soak-3"),
    )
    track(third)
    await third.run(duration_seconds=2, wave_size=10, wave_delay=0.01)
    soak3_boundary = len(pbt_events)
    assert all(sid != "soak-1" for sid, _ in pbt_events[soak1_boundary:]), pbt_events[
        soak1_boundary:
    ]
    assert any(sid == "soak-2" for sid, _ in pbt_events[soak1_boundary:soak2_boundary])
    assert any(sid == "soak-3" for sid, _ in pbt_events[soak2_boundary:soak3_boundary])
    zeros = {name: 0 for name in pbt_names}
    assert soak.count_metric_events(base, pbt_names, "absent") == zeros

    plain_boundary = len(pbt_events)
    plain = Conductor(
        base,
        max_agents=2,
        arrivals_per_minute=0,
        mean_lifetime_episodes=10**9,
        runners=runners(),
        pbt=None,
    )
    track(plain)
    await plain.run(duration_seconds=2, wave_size=10, wave_delay=0.01)
    assert plain.status()["pbt"] is None
    assert not pbt_events[plain_boundary:], pbt_events[plain_boundary:]
    assert soak.count_metric_events(base, pbt_names, "plain-1") == zeros


def _checkpoint_count_regression():
    """#1312: a save that writes no file is not a checkpoint."""
    from ml.conductor.supervisor import AgentTask
    from ml.plugins import AgentPlugin

    class SavingPlugin(AgentPlugin):
        name = "ckpt-count"
        api_version = 2
        agent_type = "scripted"

        def __init__(self, writes):
            super().__init__()
            self.writes = writes

        def save(self, path):
            if not self.writes:
                return False
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as f:
                f.write("weights")
            return True

    base = os.path.join(tmpdir, "pbt-ckpt-count")
    cond = Conductor(
        base,
        max_agents=1,
        arrivals_per_minute=0,
        pbt={"session_id": "ckpt-count"},
        resume=False,
    )
    entry = cond.registry.register("cc1", "scripted")
    path = entry.checkpoint_path

    def count():
        cond.metrics.flush()
        return soak.count_metric_events(base, ("pbt_checkpoint",), "ckpt-count")[
            "pbt_checkpoint"
        ]

    plugin = SavingPlugin(False)
    cond.supervisor._tasks["cc1"] = AgentTask(
        "cc1", _offline_env(0.0), lambda o, a: 0, learn_hook=plugin.learn
    )
    assert cond.supervisor.save_checkpoint("cc1", path) is False
    assert not os.path.exists(path)
    cond._save_pbt_checkpoint("cc1")
    assert count() == 0

    plugin = SavingPlugin(True)
    cond.supervisor._tasks["cc1"].learn_hook = plugin.learn
    assert cond.supervisor.save_checkpoint("cc1", path) is True
    assert os.path.isfile(path)
    cond._save_pbt_checkpoint("cc1")
    assert count() == 1

    os.remove(path)
    cond.supervisor._tasks.clear()
    cond._agent_saves["cc1"] = SavingPlugin(False).save
    cond._save_pbt_checkpoint("cc1")
    assert count() == 1
    cond._agent_saves["cc1"] = SavingPlugin(True).save
    cond._save_pbt_checkpoint("cc1")
    assert count() == 2


_checkpoint_count_regression()
print("PBT_CHECKPOINT_COUNT_OK")


def test_pending_loser_ignores_old_task_reports():
    """#1861: only the restarted task scores a pending loser."""
    reg_p = Registry(os.path.join(tempfile.mkdtemp(), "reg"), max_agents=10)
    for aid in ("pw", "pl"):
        reg_p.register(aid, "torch")
    pbt_p = PBTManager(reg_p, None, min_episodes=1, exploit_frac=0.5, min_delta=0.01)
    pbt_p.register("pw", {"epsilon": 0.5})
    pbt_p.register("pl", {"epsilon": 0.1})
    pbt_p.report("pw", 10.0)
    pbt_p.report("pl", 1.0)
    ops = pbt_p.step()
    assert len(ops) == 1 and ops[0]["loser"] == "pl", ops
    assert pbt_p.is_pending_exploit("pl")
    pbt_p.report("pl", 100.0)  # the old task, still running
    snap = pbt_p.snapshot()["pl"]
    assert snap["fitness"] == float("-inf") and snap["episodes"] == 0, snap
    pbt_p.exploit_done("pl")
    pbt_p.report("pl", 5.0)
    assert pbt_p.snapshot()["pl"]["episodes"] == 1
    print("PBT_PENDING_REPORT_OK")


def test_drop_forgets_a_reclaimed_member():
    """#1862: a row this conductor lost leaves the PBT books."""
    reg_p = Registry(os.path.join(tempfile.mkdtemp(), "reg"), max_agents=10)
    reg_p.register("gone", "torch")
    pbt_p = PBTManager(reg_p, None, min_episodes=1)
    pbt_p.register("gone", {"lr": 0.1})
    pbt_p.report("gone", 1.0)
    pbt_p.drop("gone")
    assert "gone" not in pbt_p.snapshot()
    assert pbt_p.hparams_for("gone") is None
    print("PBT_DROP_OK")


test_pending_loser_ignores_old_task_reports()
test_drop_forgets_a_reclaimed_member()


def test_refused_pbt_restart_keeps_pending_guard():
    """#1933: a refused restart leaves the old task running, so its reports
    must stay out of the member's mean and its checkpoint save must wait."""
    from types import SimpleNamespace

    class RefusingSupervisor:
        def __init__(self):
            self.live = {"loser"}

        async def restart_agent(self, agent_id, hparams=None):
            return False

        def has_agent(self, agent_id):
            return agent_id in self.live

    class Metrics:
        def log(self, *args, **kwargs):
            pass

    pbt_r = PBTManager(None)
    pbt_r.register("loser", {"lr": 0.1})
    pbt_r._pending.add("loser")
    sup = RefusingSupervisor()
    cond = SimpleNamespace(
        supervisor=sup,
        pbt=pbt_r,
        metrics=Metrics(),
        structured_log=None,
        _watcher=None,
        _pbt_session_id=None,
        registry=None,
    )
    asyncio.run(
        Conductor._apply_pbt_ops(
            cond, [{"loser": "loser", "hparams": {"lr": 0.2}, "weights_copied": False}]
        )
    )
    assert pbt_r.is_pending_exploit("loser")
    pbt_r.report("loser", 5.0)
    assert pbt_r.snapshot()["loser"]["episodes"] == 0

    # Once the old task is gone, the guard no longer has anything to protect.
    sup.live.clear()
    pbt_r._pending.add("loser")
    asyncio.run(
        Conductor._apply_pbt_ops(
            cond, [{"loser": "loser", "hparams": {"lr": 0.3}, "weights_copied": False}]
        )
    )
    assert not pbt_r.is_pending_exploit("loser")
    print("PBT_REFUSED_RESTART_PENDING_OK")


test_refused_pbt_restart_keeps_pending_guard()


def test_pbt_soak_offline():
    asyncio.run(_pbt_soak_flow())
    print("PBT_SOAK_OFFLINE_OK")


test_pbt_soak_offline()

print("ALL_PBT_OK")

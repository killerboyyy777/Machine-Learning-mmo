"""Regressions for audit issues #1015-#1019.

Run from the repo root:  python tests/test_audit_fixes.py
No server and no torch: the farm checkpoint test stubs its DQN backend.
Each fix has a positive case and a control that would pass with the bug.
"""

import argparse
import asyncio
import inspect
import json
import os
import sys
import tempfile
import time
from types import ModuleType
from unittest.mock import patch

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "torch_agents"))

from ml.conductor.conductor import Conductor  # noqa: E402
from ml.conductor.metrics import MetricsLogger  # noqa: E402
from ml.conductor.mixer import Mixer  # noqa: E402
from ml.conductor.registry import Registry  # noqa: E402
from ml.conductor.supervisor import AgentTask, Supervisor, _env_floor  # noqa: E402


def _tmp(name):
    path = os.path.join(tempfile.mkdtemp(), name)
    os.makedirs(path, exist_ok=True)
    return path


class _StepEnv:
    def __init__(self, state=None):
        self._state = state or {
            "room_id": "town_square",
            "is_dungeon": False,
            "dungeon_floor": 0,
        }

    async def reset(self):
        await asyncio.sleep(0)
        return {"obs": 0}

    async def step(self, action):
        await asyncio.sleep(0)
        return ({"obs": 1}, 1.0, True, {})

    def valid_action_mask(self):
        return [1, 1, 0]


class _NanEnv(_StepEnv):
    def __init__(self):
        super().__init__()
        self._n = 0

    async def step(self, action):
        await asyncio.sleep(0)
        self._n += 1
        reward = float("nan") if self._n == 1 else 1.0
        return ({"obs": self._n}, reward, True, {})


def test_floor_keys_match_supervisor():
    cond = Conductor(_tmp("floors"), max_agents=3, resume=False)
    dungeon = _StepEnv({"room_id": "d_10_f1", "is_dungeon": True, "dungeon_floor": 1})
    assert "d1" in cond.mixer.floor_ids, cond.mixer.floor_ids
    assert _env_floor(dungeon) == "d1"
    cond.mixer.record_reward(_env_floor(dungeon), "a", 123.0)
    assert cond.mixer.snapshot()["d1"]["mean_reward"] == 123.0
    # Control: the old key is still silently ignored, and a surface id works.
    cond.mixer.record_reward("d_10_f1", "a", 999.0)
    assert "d_10_f1" not in cond.mixer.snapshot()
    cond.mixer.record_reward("town_square", "a", 7.0)
    assert cond.mixer.snapshot()["town_square"]["mean_reward"] == 7.0

    async def episode():
        # A fresh conductor keeps the assertion independent of the 123.0
        # already recorded above: Mixer averages a fixed reward window.
        run = Conductor(_tmp("floors-episode"), max_agents=1, resume=False)
        env = _StepEnv({"room_id": "d_10_f1", "is_dungeon": True, "dungeon_floor": 1})
        await run.supervisor.start_agent("d1a", lambda aid: env, lambda o, a: 0)
        # The episode runs on its own task, so a fixed sleep races it under
        # load. Wait for the reward to reach the mixer instead (#2058).
        deadline = time.monotonic() + 10.0
        try:
            while run.mixer.snapshot()["d1"]["mean_reward"] != 1.0:
                if time.monotonic() >= deadline:
                    break
                await asyncio.sleep(0.01)
        finally:
            await run.supervisor.stop_all()
        return run

    run = asyncio.run(episode())
    final = run.mixer.snapshot()["d1"]
    assert final["mean_reward"] == 1.0, final
    print("FLOOR_KEYS_OK")


def _rebalance(means, agents=8, tag="mix"):
    mx = Mixer(Registry(_tmp("rebal" + tag), max_agents=20), ["good", "bad"])
    mx.assign_initial([f"a{i}" for i in range(agents)])
    for floor, rewards in means.items():
        for i, reward in enumerate(rewards):
            mx.record_reward(floor, f"{floor}{i}", reward)
    return mx.rebalance(), mx.snapshot()


def test_rebalance_sign_and_mixed_control():
    moves, snap = _rebalance(
        {"good": [-1.0, -1.0], "bad": [-10.0, -10.0]}, tag="allnegative"
    )
    assert moves and all(m[1] == "bad" and m[2] == "good" for m in moves), moves
    assert snap["good"]["agents"] == 7 and snap["bad"]["agents"] == 1, snap
    # Mixed signs with a negative sum inverted the old formula as well.
    moves, snap = _rebalance({"good": [1.0, 1.0], "bad": [-10.0, -10.0]}, tag="mixed")
    assert moves and all(m[1] == "bad" and m[2] == "good" for m in moves), moves
    assert snap["good"]["agents"] > snap["bad"]["agents"], snap
    # Control: a positive-only allocation must keep its old proportional split.
    moves, snap = _rebalance({"good": [10.0, 10.0], "bad": [0.0, 0.0]}, tag="positive")
    assert moves and all(m[1] == "bad" and m[2] == "good" for m in moves), moves
    print("REBALANCE_SIGN_OK")


def test_checkpoint_sidecar_step():
    fake_module = ModuleType("dqn_agent")
    fake_module.TorchDQNAgent = object

    class _Recorder:
        t_step = 100

        def save_weights(self, path):
            self.saved_at = farm.steps

    with patch.dict(sys.modules, {"dqn_agent": fake_module}):
        import torch_farm

        class _Farm(torch_farm.TorchFarm):
            def __init__(self, path):
                self.args = argparse.Namespace(save_every=100, weights=path)
                self.steps = 100
                self.last_save_step = -1
                self._checkpoint_write_lock = asyncio.Lock()
                self.agent = _Recorder()
                self._farm_state_path = path + ".farm.json"
                self.run = None
                self.base_steps = 0
                self.sampled = None

            def _sample_run(self, steps=None):
                self.sampled = steps

        path = os.path.join(_tmp("farm"), "weights.pt")
        farm = _Farm(path)
        gate = asyncio.Event()
        original_to_thread = asyncio.to_thread

        async def gated(fn, *args, **kwargs):
            await gate.wait()
            return await original_to_thread(fn, *args, **kwargs)

        async def scenario():
            # Force the sidecar thread to run after another runner advanced
            # the shared counter, which is the race in #1017.
            with patch.object(asyncio, "to_thread", gated):
                task = asyncio.create_task(farm.checkpoint(force=True))
                await asyncio.sleep(0)
                farm.steps = 200
                gate.set()
                await task

        asyncio.run(scenario())
        with open(farm._farm_state_path) as handle:
            state = json.load(handle)
        assert farm.agent.saved_at == 100
        assert state == {
            "steps": 100,
            "last_save_step": 100,
            "model_steps": 100,
        }, state
        assert farm.sampled == 100, farm.sampled
        assert farm.steps == 200
        print("CHECKPOINT_SIDECAR_OK")

    # Overlapping checkpoints (#1816): the older sidecar write must not land
    # after the newer one. _sample_run blocks in the worker thread, so only
    # serializing the writes keeps the order.
    class _SlowFarm(_Farm):
        def __init__(self, path):
            super().__init__(path)
            self.order = []

        def _sample_run(self, steps=None):
            if steps == 10:
                time.sleep(0.1)
            self.order.append(steps)

    farm = _SlowFarm(path)
    farm.steps = 10

    async def overlap():
        first = asyncio.create_task(farm.checkpoint(force=True))
        await asyncio.sleep(0)  # the first call captures steps=10
        farm.steps = 20
        second = asyncio.create_task(farm.checkpoint(force=True))
        await asyncio.gather(first, second)

    asyncio.run(overlap())
    assert farm.order == [10, 20], farm.order
    print("CHECKPOINT_OVERLAP_OK")


def test_learn_hooks_receive_next_mask():
    six_arg = []
    five_arg = []
    kwargs_arg = []

    def kwargs_hook(prev, action, reward, nxt, done, **kw):
        kwargs_arg.append((prev, action, reward, nxt, done, kw))

    async def scenario():
        sup = Supervisor(Registry(_tmp("learnhooks"), max_agents=5))
        await sup.start_agent(
            "six",
            lambda aid: _StepEnv(),
            lambda o, a: 0,
            learn_hook=lambda p, a, r, n, d, m: six_arg.append(m),
        )
        await sup.start_agent(
            "five",
            lambda aid: _StepEnv(),
            lambda o, a: 0,
            learn_hook=lambda p, a, r, n, d: five_arg.append((p, n)),
        )
        await sup.start_agent(
            "kwargs",
            lambda aid: _StepEnv(),
            lambda o, a: 0,
            learn_hook=kwargs_hook,
        )
        await asyncio.sleep(0.1)
        await sup.stop_all()

    asyncio.run(scenario())
    assert six_arg and all(m == [1, 1, 0] for m in six_arg), six_arg
    assert five_arg and all(n == {"obs": 1} for _p, n in five_arg), five_arg
    # #1356: **kwargs does not accept the mask positionally; the hook must
    # still run with the five original arguments.
    assert kwargs_arg, "the **kwargs learn hook never ran"
    assert all(len(call) == 6 and call[5] == {} for call in kwargs_arg), kwargs_arg
    task = AgentTask("x", _StepEnv(), lambda o, a: 0, learn_hook=lambda *a: None)
    assert task._learn_takes_mask is False
    kwargs_task = AgentTask(
        "kw", _StepEnv(), lambda o, a: 0, learn_hook=lambda p, a, r, n, d, **kw: None
    )
    assert kwargs_task._learn_takes_mask is False

    from ml.plugins import linear as linear_mod
    from ml.plugins import torch_plugin

    class _FakeDQN:
        def __init__(self):
            self.stored = []
            self.learns = 0
            self.t_step = 0

        def store(self, transition):
            self.stored.append(transition)

        def learn(self):
            self.learns += 1

    fake_module = ModuleType("torch_agents.dqn_agent")
    fake_module.TorchDQNAgent = _FakeDQN
    with (
        patch.dict(sys.modules, {"torch_agents.dqn_agent": fake_module}),
        patch.object(linear_mod, "flatten_obs", side_effect=lambda o: o),
        patch.object(torch_plugin, "flatten_obs", side_effect=lambda o: o),
    ):
        linear = linear_mod.LinearPlugin()
        n_actions = linear_mod.N_ACTIONS
        features = [1.0] * linear_mod.OBS_SIZE
        weights = [[0.0] * linear_mod.OBS_SIZE for _ in range(n_actions)]
        weights[-1] = [50.0] * linear_mod.OBS_SIZE
        linear._agent.weights = weights
        mask = [1] * n_actions
        mask[-1] = 0
        masked_td = linear.learn(features, 0, 0.0, features, False, mask)
        unmasked_td = linear.learn(features, 0, 0.0, features, False)
        assert masked_td == 0.0, masked_td
        assert unmasked_td == 0.9 * 50 * linear_mod.OBS_SIZE, unmasked_td

        torch_plugin.TorchPlugin._shared_learn_steps = 0
        plugin = torch_plugin.TorchPlugin(learn_every=100)
        plugin.learn(features, 0, 0.0, features, False, mask)
        plugin.learn(features, 0, 0.0, features, False)
        assert plugin._agent.stored[0]["next_mask"] == mask
        assert "next_mask" not in plugin._agent.stored[1]
        assert (
            plugin._agent.stored[1].get("next_mask", [1] * n_actions) == [1] * n_actions
        )
    assert "next_mask" in inspect.signature(linear_mod.LinearPlugin.learn).parameters
    assert "next_mask" in inspect.signature(torch_plugin.TorchPlugin.learn).parameters
    print("LEARN_MASKS_OK")


def test_torch_mask_batch_compat():
    try:
        from dqn_agent import TorchDQNAgent
        from ml_env import N_ACTIONS, OBS_SIZE
    except ImportError as exc:
        print(f"TORCH_MASK_BATCH_SKIP ({exc})")
        return
    agent = TorchDQNAgent(batch_size=2, hidden=8, rnd_dim=4)
    features = [0.0] * OBS_SIZE
    mask = [1] * N_ACTIONS
    mask[-1] = 0
    common = {
        "state": features,
        "action": 0,
        "reward": 1.0,
        "next_state": features,
        "done": False,
    }
    agent.store(dict(common, next_mask=mask))
    agent.store(dict(common))
    result = agent.learn()
    assert result["td"] is not None, result
    print("TORCH_MASK_BATCH_OK")


def test_rebalance_moves_are_applied():
    envs = []

    def make_env(aid):
        env = _StepEnv()
        env.login = aid
        envs.append(env)
        return env

    cond = Conductor(
        _tmp("apply"),
        max_agents=4,
        resume=False,
        floors=["f1", "f2"],
        runners=[{"env_factory": make_env, "policy_fn": lambda o, a: 0}],
    )

    async def scenario():
        for aid in ("m1", "m2", "m3", "m4"):
            cond.registry.register(aid, "linear", character=f"Stable_{aid}")
            assert await cond._maybe_start(aid)
        assert envs[0].login == "Stable_m1"
        cond.mixer._floor_agents["f2"] = ["m1", "m2"]
        cond.mixer._floor_agents["f1"] = ["m3", "m4"]
        cond.mixer.record_reward("f1", "x", 100.0)
        cond.mixer.record_reward("f1", "y", 100.0)
        cond.mixer.record_reward("f2", "z", 0.0)
        cond.mixer.record_reward("f2", "w", 0.0)
        moves = cond.mixer.rebalance()
        assert len(moves) == 1 and moves[0][2] == "f1", moves
        apply_moves = getattr(cond, "_apply_moves", None)
        applied = await apply_moves(moves) if apply_moves else []
        assert applied == moves, (applied, moves)
        assert cond.mixer.snapshot()["f1"]["agents"] == 3
        assert cond.mixer.snapshot()["f2"]["agents"] == 1
        assert envs[-1].spawn_room == "f1"
        assert envs[-1].login == f"Stable_{moves[0][0]}"
        before = len(envs)
        assert await cond._apply_moves([]) == []
        assert len(envs) == before
        await cond.supervisor.stop_all()

    asyncio.run(scenario())
    print("REBALANCE_APPLIED_OK")


def test_failed_move_rolls_back():
    envs = []

    def make_env(aid):
        env = _StepEnv()
        envs.append(env)
        return env

    cond = Conductor(
        _tmp("rollback"),
        max_agents=4,
        resume=False,
        floors=["f1", "f2"],
        runners=[{"env_factory": make_env, "policy_fn": lambda o, a: 0}],
    )

    async def scenario():
        for aid in ("n1", "n2", "n3", "n4"):
            cond.registry.register(aid, "linear")
            assert await cond._maybe_start(aid)
        cond.mixer._floor_agents["f2"] = ["n1", "n2"]
        cond.mixer._floor_agents["f1"] = ["n3", "n4"]
        cond.mixer.record_reward("f1", "x", 100.0)
        cond.mixer.record_reward("f1", "y", 100.0)
        cond.mixer.record_reward("f2", "z", 0.0)
        cond.mixer.record_reward("f2", "w", 0.0)
        before = {f: list(agents) for f, agents in cond.mixer._floor_agents.items()}
        moves = cond.mixer.rebalance()
        assert len(moves) == 1, moves
        assert cond.mixer._floor_agents != before
        move, old_floor, _new_floor = moves[0]
        cond.registry.mark_dead(move)
        assert await cond._apply_moves(moves) == []
        # #1769: a dead row is dropped, never put back on its old floor.
        assert move not in cond.mixer._floor_agents[old_floor]
        assert len(envs) == 4
        await cond.supervisor.stop_all()

    asyncio.run(scenario())
    print("FAILED_MOVE_ROLLBACK_OK")


def test_failed_move_drops_dead_agent():
    # #1769: a restart that fails after the task is popped marks the row
    # dead; the mixer must not keep the corpse on the old floor.
    cond = Conductor(
        _tmp("dead-move"),
        max_agents=2,
        arrivals_per_minute=0,
        resume=False,
        floors=["f1", "f2"],
        runners=[{"env_factory": lambda aid: _StepEnv(), "policy_fn": lambda o, a: 0}],
    )

    async def scenario():
        cond.registry.register("m1", "linear")
        assert await cond._maybe_start("m1")
        cond.mixer.assign_one("m1", floor="f1")
        cond._agent_slots["m1"] = lambda aid: (_ for _ in ()).throw(
            RuntimeError("boom")
        )
        assert await cond._apply_moves([("m1", "f1", "f2")]) == []
        await cond.supervisor.reap()
        assert cond.registry.get("m1").alive is False
        assert "m1" not in cond.mixer._floor_agents["f1"]
        await cond.supervisor.stop_all()

    asyncio.run(scenario())
    print("FAILED_MOVE_DEAD_AGENT_OK")


def test_rebalance_survives_non_finite_reward():
    # #1707: one NaN/inf episode reward used to end the run at the next
    # rebalance, because int(nan) raises inside the target math.
    mx = Mixer(Registry(_tmp("nonfinite"), max_agents=20), ["f1", "f2"])
    mx.assign_initial(["a0", "a1"])
    mx.record_reward("f1", "a0", float("nan"))
    mx.record_reward("f2", "a1", float("inf"))
    assert mx._floor_rewards == {"f1": [], "f2": []}, mx._floor_rewards
    assert mx.rebalance() == [], "no allocation change from a dropped reward"
    assert mx.snapshot()["f1"]["mean_reward"] == 0.0, mx.snapshot()
    print("REBALANCE_NON_FINITE_OK")


def test_supervisor_drops_non_finite_reward():
    # #2124: a NaN env reward must not poison the task total or metrics.
    async def scenario():
        reg = Registry(_tmp("nonfinite-sup"), max_agents=5)
        reg.register("a0", "linear")
        path = os.path.join(_tmp("nonfinite-metrics"), "metrics.jsonl")
        mlog = MetricsLogger(path)
        sup = Supervisor(reg, metrics=mlog)
        await sup.start_agent("a0", lambda aid: _NanEnv(), lambda o, a: 0, max_steps=1)
        deadline = time.monotonic() + 5.0
        while True:
            agents = sup.status()["agents"]
            if "a0" in agents and agents["a0"]["episodes"] >= 1:
                break
            assert time.monotonic() < deadline, "NaN episode did not finish"
            await asyncio.sleep(0.01)
        row = agents["a0"]
        assert row["reward"] == row["reward"], row
        await sup.stop_all()
        mlog.flush()
        with open(path) as fh:
            text = fh.read()
        assert "NaN" not in text, text

    asyncio.run(scenario())
    print("SUPERVISOR_NON_FINITE_REWARD_OK")


class _NanVectorEnv(_StepEnv):
    async def step(self, action):
        await asyncio.sleep(0)
        return (
            {"obs": 1},
            float("nan"),
            True,
            {"reward_vector": {"score": float("nan"), "gold": 2.0}},
        )


def test_supervisor_sanitizes_reward_consumers():
    # #2218: the raw NaN reward also reached the learn hook, the transcript
    # and the episode vector, not just the totals.
    class Writer:
        def __init__(self):
            self.rows = []

        def record(self, **kwargs):
            self.rows.append(kwargs)

    seen = []
    writer = Writer()
    task = AgentTask(
        "nan2",
        _NanVectorEnv(),
        lambda o, a: 0,
        max_steps=1,
        learn_hook=lambda p, a, r, n, d: seen.append(r),
        transcript_writer=writer,
    )

    async def scenario():
        events = []
        async for event in task.run():
            events.append(event)
            break
        return events

    events = asyncio.run(scenario())
    assert seen == [0.0], seen
    assert writer.rows and writer.rows[0]["reward"] == 0.0, writer.rows
    assert events and events[0]["reward"] == 0.0, events
    # The non-finite axis is skipped; the finite one still accumulates.
    assert events[0]["vector"] == {"gold": 2.0}, events
    print("SUPERVISOR_REWARD_CONSUMERS_OK")


class _HugeRewardEnv(_StepEnv):
    async def step(self, action):
        await asyncio.sleep(0)
        return ({"obs": 1}, 10**400, True, {})


def test_supervisor_keeps_a_huge_reward_from_crashing():
    # #2218 review: an int beyond the float range is not a non-finite float,
    # and converting it must not end the task.
    task = AgentTask("huge", _HugeRewardEnv(), lambda o, a: 0, max_steps=1)
    seen = []

    async def scenario():
        async for event in task.run():
            seen.append(event)
            break

    asyncio.run(scenario())
    assert seen and seen[0]["reward"] == 0.0, seen
    print("SUPERVISOR_HUGE_REWARD_OK")


if __name__ == "__main__":
    test_floor_keys_match_supervisor()
    test_rebalance_sign_and_mixed_control()
    test_rebalance_survives_non_finite_reward()
    test_supervisor_drops_non_finite_reward()
    test_supervisor_sanitizes_reward_consumers()
    test_supervisor_keeps_a_huge_reward_from_crashing()
    test_checkpoint_sidecar_step()
    test_learn_hooks_receive_next_mask()
    test_torch_mask_batch_compat()
    test_rebalance_moves_are_applied()
    test_failed_move_rolls_back()
    test_failed_move_drops_dead_agent()
    print("ALL_AUDIT_FIXES_OK")

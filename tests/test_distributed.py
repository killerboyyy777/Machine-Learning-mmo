"""Rank-aware training layer (#70), with fakes for the default CI job.

Run from the repo root:  python tests/test_distributed.py

The first half imports only src/torch_agents/distributed.py, so it needs
neither torch nor a server. The second half imports TorchFarm when torch is
installed and proves the rank-0-only checkpoint guard on the real farm.
"""

import argparse
import asyncio
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "torch_agents"))
sys.path.insert(0, str(ROOT / "src"))

from checkpoint import resolve_device  # noqa: E402
from distributed import (  # noqa: E402
    ENV_FLAG,
    DistributedConfig,
    DistributedContext,
    StepSync,
    TorchProcessGroup,
    config_from_env,
    step_budget,
)

_ENV_KEYS = ("RANK", "WORLD_SIZE", "LOCAL_RANK", ENV_FLAG)
_ORIGINAL_ENV = {key: os.environ.get(key) for key in _ENV_KEYS}


def _set_env(**values):
    for key in _ENV_KEYS:
        os.environ.pop(key, None)
    for key, value in values.items():
        os.environ[key] = str(value)


def _restore_env():
    for key in _ENV_KEYS:
        os.environ.pop(key, None)
        if _ORIGINAL_ENV[key] is not None:
            os.environ[key] = _ORIGINAL_ENV[key]


class FakeProcessGroup:
    """Records collectives and returns a fixed mean for RND stats."""

    def __init__(self, rank=0, world_size=1, rnd_peers=None):
        self.rank = rank
        self.world_size = world_size
        self.rnd_peers = rnd_peers
        self.grad_calls = 0
        self.pair_calls = 0
        self.barrier_calls = 0
        self.close_calls = 0
        self.broadcast_calls = 0
        self.grad_params = None
        self.best = {}

    def is_primary(self):
        return self.rank == 0

    def barrier(self):
        self.barrier_calls += 1

    def broadcast_state(self, agent):
        self.broadcast_calls += 1

    def broadcast_counters(self, steps, last_save_step):
        return steps, last_save_step

    def all_reduce_grads(self, parameters, best=None):
        self.grad_calls += 1
        self.grad_params = list(parameters)
        if best is not None:
            self.best[self.rank] = best
            return max(self.best.values())
        return best

    def all_reduce_flag(self, value):
        # Without a peer, every rank is assumed to send this rank's value.
        return int(value) * self.world_size

    def broadcast_object(self, value):
        return value

    def average_pair(self, first, second):
        self.pair_calls += 1
        if not self.rnd_peers:
            return first, second
        means = [values[0] for values in self.rnd_peers.values()]
        variances = [values[1] for values in self.rnd_peers.values()]
        mean = sum(means) / len(means)
        second_moment = sum(
            var + m**2 for m, var in zip(means, variances, strict=True)
        ) / len(means)
        return mean, second_moment - mean**2

    def close(self):
        self.close_calls += 1


class _Param:
    def __init__(self, grad=None):
        self.grad = grad


class _QStub:
    def __init__(self):
        self.params = [_Param(), _Param("grad")]

    def parameters(self):
        return iter(self.params)


class _AgentStub:
    pass


class _FakeTensor:
    def __init__(self, values):
        self.values = list(values)

    def __getitem__(self, index):
        return self.values[index]

    def div_(self, divisor):
        self.values = [value / divisor for value in self.values]

    def __itruediv__(self, divisor):
        self.values = [value / divisor for value in self.values]
        return self


class _ShapeParam:
    def __init__(self, shape, grad=None):
        self.shape = shape
        self.grad = grad


class _SyncStub:
    def __init__(self, params):
        self.params = params

    def parameters(self):
        return iter(self.params)

    def zero_grad(self, set_to_none=True):
        for param in self.params:
            param.grad = None


class _FakeDist:
    class ReduceOp:
        SUM = "SUM"
        MAX = "MAX"

    def __init__(self, max_peer=None):
        self.calls = []
        self.closed = False
        self.max_peer = max_peer

    def init_process_group(self, **kwargs):
        pass

    def all_reduce(self, tensor, op=None):
        self.calls.append((list(tensor.values), op))
        if op == self.ReduceOp.MAX and self.max_peer is not None:
            tensor.values = [max(tensor.values[0], self.max_peer)]

    def broadcast_object_list(self, objects, src=0):
        pass

    def destroy_process_group(self):
        self.closed = True


class _FakeTorch:
    float64 = "float64"
    int64 = "int64"

    def __init__(self, dist):
        self.distributed = dist
        self.devices = []

    def zeros_like(self, param):
        size = 1
        for dim in param.shape:
            size *= dim
        return _FakeTensor([0.0] * size)

    def tensor(self, values, dtype=None, device=None):
        self.devices.append(device)
        return _FakeTensor(list(values))


def test_default_path_ignores_torchrun_env():
    _set_env(RANK=3, WORLD_SIZE=4, LOCAL_RANK=2)
    config = config_from_env(False)
    assert config == DistributedConfig()
    assert not config.is_distributed
    context = DistributedContext(config, FakeProcessGroup())
    assert context.name("T", 2) == "T2"
    assert context.shared_name("T") == "TShared"
    assert context.step_budget(10) == 10
    assert context.step_budget(0) is None
    assert context.episode_id(2, 5) == "2:5"
    assert context.should_write_checkpoints is True
    stub = _QStub()
    context.sync_q_gradients(stub)
    assert context.pg.grad_calls == 0
    assert context.pg.pair_calls == 0
    print("DEFAULT_PATH_OK")


def test_enabled_rank_derivation():
    _set_env(RANK=3, WORLD_SIZE=4, LOCAL_RANK=2)
    config = config_from_env(True)
    assert (config.rank, config.world_size, config.local_rank) == (3, 4, 2)
    assert config.is_distributed
    assert not config.is_primary
    context = DistributedContext(config, FakeProcessGroup(3, 4))
    assert context.name("T", 0) == "T_r3_0"
    assert context.shared_name("T") == "T_r3Shared"
    assert context.episode_id(1, 7) == "r3:1:7"
    assert context.should_write_checkpoints is False
    assert context.step_budget(10) == 2
    _set_env(RANK=0, WORLD_SIZE=4)
    primary = DistributedContext(config_from_env(True), FakeProcessGroup(0, 4))
    assert primary.should_write_checkpoints is True
    assert primary.step_budget(10) == 2
    print("RANK_DERIVATION_OK")


def test_env_flag_opt_in():
    _set_env(RANK=1, WORLD_SIZE=2, TEXTMMO_DISTRIBUTED=1)
    config = config_from_env(False)
    assert config.enabled and config.is_distributed
    assert config.rank == 1
    print("ENV_FLAG_OPT_IN_OK")


def test_gradient_sync_uses_fake_collective():
    config = DistributedConfig(True, 1, 2)
    stub = _QStub()
    fake = FakeProcessGroup(1, 2)
    context = DistributedContext(config, fake)
    context.sync_q_gradients(stub)
    assert fake.grad_calls == 1
    assert fake.grad_params == stub.params
    print("GRADIENT_SYNC_OK")


def test_rnd_stats_reconciled():
    peers = {0: (1.0, 4.0), 1: (3.0, 8.0)}
    for rank, own in ((0, (1.0, 4.0)), (1, (3.0, 8.0))):
        agent = _AgentStub()
        agent._rnd_mean, agent._rnd_var = own
        context = DistributedContext(
            DistributedConfig(True, rank, 2),
            FakeProcessGroup(rank, 2, peers),
        )
        context.reconcile_rnd(agent)
        assert (agent._rnd_mean, agent._rnd_var) == (2.0, 7.0)
        assert context.pg.pair_calls == 1
    local = _AgentStub()
    local._rnd_mean, local._rnd_var = 5.0, 7.0
    DistributedContext(DistributedConfig()).reconcile_rnd(local)
    assert (local._rnd_mean, local._rnd_var) == (5.0, 7.0)
    print("RND_RECONCILE_OK")


def test_rank_zero_only_writes_with_fakes():
    for rank, expected in ((0, True), (1, False)):
        context = DistributedContext(
            DistributedConfig(True, rank, 2), FakeProcessGroup(rank, 2)
        )
        assert context.should_write_checkpoints is expected
    print("RANK_ZERO_WRITES_OK")


def test_uneven_step_budgets_are_equal():
    assert step_budget(10, DistributedConfig(True, 0, 4)) == 2
    assert step_budget(10, DistributedConfig(True, 3, 4)) == 2
    assert step_budget(0, DistributedConfig(True, 0, 4)) is None
    assert step_budget(10, DistributedConfig()) == 10
    print("EVEN_BUDGET_OK")


def test_device_policy_follows_backend():
    assert resolve_device("cpu", DistributedConfig()) == "cpu"
    assert resolve_device(config=DistributedConfig(True, 1, 2, 1, "gloo")) == "cpu"
    assert resolve_device(config=DistributedConfig(True, 1, 2, 1, "nccl")) == "cuda:1"
    print("DEVICE_POLICY_OK")


def test_zero_buffer_all_reduce_keeps_collective_order():
    from unittest.mock import patch

    fake_dist = _FakeDist()
    fake_torch = _FakeTorch(fake_dist)
    with patch.dict(sys.modules, {"torch": fake_torch, "torch.distributed": fake_dist}):
        group = TorchProcessGroup(DistributedConfig(True, 0, 2))
        params = [
            _ShapeParam([2, 2]),
            _ShapeParam([2], _FakeTensor([6.0, 8.0])),
        ]
        group.all_reduce_grads(params)
        group.close()
    assert len(fake_dist.calls) == 2
    assert fake_dist.calls[0] == ([0.0, 0.0, 0.0, 0.0], "SUM")
    assert fake_dist.calls[1] == ([6.0, 8.0], "SUM")
    assert fake_dist.closed
    print("ZERO_BUFFER_ORDER_OK")


def _assert_paired_records(records, budget, lost):
    """Each step ordinal has one collective per rank, in rank order."""
    assert len(records) == 2 * budget
    for index in range(budget):
        first, second = records[2 * index], records[2 * index + 1]
        assert first[0] == 0 and second[0] == 1
        assert first[1] == index and second[1] == index
        for rank, record in ((0, first), (1, second)):
            values = record[2][0]
            if index in lost.get(rank, ()):
                assert values == (0.0, 0.0), (index, rank, values)
            else:
                assert values == (float(index), 1.0), (index, rank, values)


def test_two_farms_uneven_steps_stay_paired():
    total = 9
    world = 2
    budget = step_budget(total, DistributedConfig(True, 0, world))
    assert budget == 4
    records = []

    class _RecordingPG(FakeProcessGroup):
        def __init__(self, rank):
            super().__init__(rank, world)
            self.ordinal = 0

        def all_reduce_grads(self, parameters, best=None):
            params = list(parameters)
            super().all_reduce_grads(params, best)
            values = tuple(
                tuple(param.grad.values) if param.grad is not None else (0.0, 0.0)
                for param in params
            )
            records.append((self.rank, self.ordinal, values))
            self.ordinal += 1

    syncs = []
    for rank in (0, 1):
        context = DistributedContext(
            DistributedConfig(True, rank, world), _RecordingPG(rank)
        )
        syncs.append(StepSync(context))

    lost = {0: {1, 3}, 1: {2}}
    for step in range(budget):
        for rank, sync in enumerate(syncs):
            sync.reserve()
            module = _SyncStub([_ShapeParam([2], _FakeTensor([float(step), 1.0]))])
            sync.sync(module, zero=step in lost[rank])

    for sync in syncs:
        assert sync.aligned()
    _assert_paired_records(records, budget, lost)

    broken = list(records)
    rank, ordinal, values = broken[2]
    broken[2] = (rank, ordinal, ((values[0][0] + 1.0, values[0][1]),))
    try:
        _assert_paired_records(broken, budget, lost)
    except AssertionError:
        pass
    else:
        raise AssertionError("pairing check missed a changed step tag")

    broken = list(records)
    rank, ordinal, values = broken[2]
    broken[2] = (rank, ordinal + 1, values)
    try:
        _assert_paired_records(broken, budget, lost)
    except AssertionError:
        pass
    else:
        raise AssertionError("pairing check missed an ordinal change")
    print("TWO_FARM_UNEVEN_STEPS_OK")


def test_misaligned_sync_fails_before_collective():
    context = DistributedContext(DistributedConfig(True, 1, 2), FakeProcessGroup(1, 2))
    sync = StepSync(context)
    sync.reserve()
    try:
        sync.check_aligned()
    except RuntimeError as exc:
        assert "misaligned" in str(exc)
        assert "torchrun" in str(exc)
    else:
        raise AssertionError("misaligned sync did not raise")
    assert context.pg.grad_calls == 0
    assert context.pg.close_calls == 1
    print("ALIGNMENT_FAIL_FAST_OK")


def test_torch_group_uses_pooled_variance():
    from unittest.mock import patch

    class _PeerDist(_FakeDist):
        def all_reduce(self, tensor, op=None):
            self.calls.append((list(tensor.values), op))
            if op == self.ReduceOp.SUM:
                tensor.values = [
                    left + right
                    for left, right in zip(tensor.values, (3.0, 17.0), strict=True)
                ]

    fake_dist = _PeerDist()
    fake_torch = _FakeTorch(fake_dist)
    with patch.dict(sys.modules, {"torch": fake_torch, "torch.distributed": fake_dist}):
        group = TorchProcessGroup(DistributedConfig(True, 0, 2))
        mean, variance = group.average_pair(1.0, 4.0)
        group.close()
    assert (mean, variance) == (2.0, 7.0)
    # gloo reduces only CPU tensors, so the scalar must be built on the CPU.
    assert fake_torch.devices == ["cpu"], fake_torch.devices
    print("POOLED_VARIANCE_OK")


def test_scalar_collectives_follow_backend_device():
    from unittest.mock import patch

    for backend, local_rank, expected in (
        ("gloo", 3, "cpu"),
        ("nccl", 3, "cuda:3"),
    ):
        fake_dist = _FakeDist()
        fake_torch = _FakeTorch(fake_dist)
        config = DistributedConfig(True, local_rank, 4, local_rank, backend)
        with patch.dict(
            sys.modules, {"torch": fake_torch, "torch.distributed": fake_dist}
        ):
            group = TorchProcessGroup(config)
            grad = _FakeTensor([1.0])
            grad.device = expected
            group.all_reduce_grads([_ShapeParam([1], grad)], best=2.0)
            group.average_pair(1.0, 4.0)
            group.close()
        assert fake_torch.devices == [expected, expected], (
            backend,
            fake_torch.devices,
        )
    print("SCALAR_DEVICE_OK")


def test_missing_gradient_receives_reduced_buffer():
    from unittest.mock import patch

    fake_dist = _FakeDist(max_peer=9.0)
    fake_torch = _FakeTorch(fake_dist)
    with patch.dict(sys.modules, {"torch": fake_torch, "torch.distributed": fake_dist}):
        group = TorchProcessGroup(DistributedConfig(True, 0, 2))
        param = _ShapeParam([2])
        reduced_best = group.all_reduce_grads([param], best=1.0)
        group.close()
    assert param.grad is not None
    assert param.grad.values == [0.0, 0.0]
    assert reduced_best == 9.0
    assert fake_dist.calls == [([0.0, 0.0], "SUM"), ([1.0], "MAX")]
    print("MISSING_GRAD_INSTALLED_OK")


def test_torch_group_reduces_flag():
    from unittest.mock import patch

    class _VoteDist(_FakeDist):
        def all_reduce(self, tensor, op=None):
            self.calls.append((list(tensor.values), op))
            tensor.values = [tensor.values[0] + 1]  # one peer said go

    fake_dist = _VoteDist()
    fake_torch = _FakeTorch(fake_dist)
    with patch.dict(sys.modules, {"torch": fake_torch, "torch.distributed": fake_dist}):
        group = TorchProcessGroup(DistributedConfig(True, 0, 2))
        assert group.all_reduce_flag(1) == 2
        group.close()
    assert fake_dist.calls == [([1], "SUM")]
    # gloo reduces only CPU tensors, so the vote is built on the CPU.
    assert fake_torch.devices == ["cpu"], fake_torch.devices
    print("FLAG_REDUCE_OK")


try:
    from torch_farm import Runner, TorchFarm, main_async, parse_args

    HAVE_TORCH = True
except ImportError as exc:
    print(f"TORCH_FARM_SKIP (no torch: {exc})")
    HAVE_TORCH = False

if HAVE_TORCH:

    def _torch_args(weights, best):
        return argparse.Namespace(
            name_prefix="T",
            url="ws://127.0.0.1:9",
            weights=weights,
            best_weights=best,
            steps=100,
            save_every=10,
            rnd_lambda=1.0,
            rnd_lambda_min=0.1,
            rnd_decay_steps=100000,
            rnd_lr=1e-3,
            spawn_spread=False,
            td_norm=True,
            td_clip=5.0,
            reward_formula=None,
            distributed=False,
            dist_backend="gloo",
        )

    def test_farm_default_path_unchanged():
        _set_env(RANK=2, WORLD_SIZE=4)
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w.pt")
            best = os.path.join(tmp, "b.pt")
            farm = TorchFarm(_torch_args(weights, best))
            assert farm.agent.name == "TShared"
            assert farm.agent.gradient_sync is None
            assert farm.step_limit == 100
            assert farm.dist.should_write_checkpoints
            assert Runner(2, farm).name == "T2"
            asyncio.run(farm.checkpoint(force=True))
            assert os.path.exists(weights)
        print("FARM_DEFAULT_PATH_OK")

    def test_farm_rank_one_skips_writes():
        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w1.pt")
            best = os.path.join(tmp, "b1.pt")
            context = DistributedContext(
                DistributedConfig(True, 1, 2), FakeProcessGroup(1, 2)
            )
            farm = TorchFarm(_torch_args(weights, best), dist_context=context)
            assert farm.agent.name == "T_r1Shared"
            assert farm.agent.gradient_sync is not None
            assert farm.step_limit == 50
            assert Runner(2, farm).name == "T_r1_2"
            asyncio.run(farm.checkpoint(force=True))
            assert not os.path.exists(weights)
            assert not os.path.exists(weights + ".farm.json")
            assert not os.path.exists(best)
        print("FARM_RANK_ONE_SKIPS_WRITES_OK")

    def test_farm_rank_zero_writes():
        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w0.pt")
            best = os.path.join(tmp, "b0.pt")
            context = DistributedContext(
                DistributedConfig(True, 0, 2), FakeProcessGroup(0, 2)
            )
            farm = TorchFarm(_torch_args(weights, best), dist_context=context)
            asyncio.run(farm.checkpoint(force=True))
            assert os.path.exists(weights)
            assert os.path.exists(weights + ".farm.json")
        print("FARM_RANK_ZERO_WRITES_OK")

    def test_farm_forces_cpu_on_gloo_even_when_cuda_is_available():
        import torch
        from unittest.mock import patch

        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w.pt")
            best = os.path.join(tmp, "b.pt")
            context = DistributedContext(
                DistributedConfig(True, 0, 2), FakeProcessGroup(0, 2)
            )
            # A CUDA host used to move the model to the GPU while gloo can only
            # reduce CPU tensors, so the first collective failed (#1417).
            with patch.object(torch.cuda, "is_available", return_value=True):
                farm = TorchFarm(_torch_args(weights, best), dist_context=context)
            assert farm.agent.device.type == "cpu", farm.agent.device
        print("FARM_DISTRIBUTED_CPU_OK")

    def test_checkpoint_saves_without_collectives_when_misaligned():
        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "misaligned.pt")
            best = os.path.join(tmp, "misaligned_best.pt")
            pg = FakeProcessGroup(0, 2)
            context = DistributedContext(DistributedConfig(True, 0, 2), pg)
            farm = TorchFarm(_torch_args(weights, best), dist_context=context)
            farm.sync.reserve()
            # A reserved step with no collective must not block the save: the
            # group is going away, so no further collective is safe (#1419).
            asyncio.run(farm.checkpoint(force=True))
            assert os.path.exists(weights)
            assert os.path.exists(weights + ".farm.json")
            assert pg.pair_calls == 0
            assert pg.close_calls == 0
        print("MISALIGNED_CHECKPOINT_SAVED_OK")

    def test_sync_between_backward_and_optimizer_step():
        import torch
        from dqn_agent import TorchDQNAgent
        from ml_env import N_ACTIONS, OBS_SIZE

        agent = TorchDQNAgent(name="SyncOrder", rnd_lambda=0.0)
        agent.batch_size = 2
        transition = {
            "state": [0.0] * OBS_SIZE,
            "action": 0,
            "reward": 1.0,
            "next_state": [0.0] * OBS_SIZE,
            "next_mask": [1] * N_ACTIONS,
            "done": False,
            "gold_delta": 0.0,
            "loot_delta": 0.0,
            "market_pnl": 0.0,
            "quest_reward": 0.0,
            "quest_intrinsic": 0.0,
            "rnd_bonus": 0.0,
        }
        for _ in range(2):
            agent.store(transition)
        events = []
        original_step = agent.optimizer.step

        def step_hook(*args, **kwargs):
            events.append("step")
            return original_step(*args, **kwargs)

        agent.optimizer.step = step_hook
        before = agent.q.q_head.weight.detach().clone()

        def sync_hook(module, zero=False):
            assert not zero
            events.append("sync")
            assert events == ["sync"], events
            assert module.q_head.weight.grad is not None
            assert torch.equal(module.q_head.weight.detach(), before)

        agent.gradient_sync = sync_hook
        agent.learn()
        assert events == ["sync", "step"], events
        assert not torch.equal(agent.q.q_head.weight.detach(), before)
        print("SYNC_PLACEMENT_OK")

    def test_early_replay_warmup_applies_update():
        import torch
        from dqn_agent import TorchDQNAgent

        class _InstallPG(FakeProcessGroup):
            def all_reduce_grads(self, parameters, best=None):
                params = list(parameters)
                super().all_reduce_grads(params, best)
                for param in params:
                    if param.grad is None:
                        param.grad = torch.full_like(param, 0.01)
                return best

        agent = TorchDQNAgent(name="Warm", rnd_lambda=0.0)
        agent.batch_size = 2
        context = DistributedContext(DistributedConfig(True, 0, 2), _InstallPG(0, 2))
        agent.gradient_sync = StepSync(context).sync
        before = agent.q.q_head.weight.detach().clone()
        losses = agent.learn()
        assert losses["td"] is None
        assert context.pg.grad_calls == 1
        assert not torch.equal(agent.q.q_head.weight.detach(), before)
        print("WARMUP_STEP_OK")

    def test_lost_connection_applies_update():
        import torch
        from ml_env import CONNECTION_ERRORS, N_ACTIONS, OBS_SIZE

        assert ConnectionError in CONNECTION_ERRORS

        class _InstallPG(FakeProcessGroup):
            def all_reduce_grads(self, parameters, best=None):
                params = list(parameters)
                super().all_reduce_grads(params, best)
                for param in params:
                    if param.grad is None:
                        param.grad = torch.full_like(param, 0.01)
                return best

        class _LostEnv:
            async def step(self, action):
                raise ConnectionError("lost")

            def valid_action_mask(self):
                return [1] * N_ACTIONS

            async def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w.pt")
            best = os.path.join(tmp, "b.pt")
            pg = _InstallPG(0, 2)
            context = DistributedContext(DistributedConfig(True, 0, 2), pg)
            farm = TorchFarm(_torch_args(weights, best), dist_context=context)
            farm.step_limit = 1
            runner = Runner(0, farm)

            async def _reset():
                runner.features = [0.0] * OBS_SIZE
                runner.obs = {"score_raw": 0.0}

            runner.reset = _reset
            runner.env = _LostEnv()
            before = farm.agent.q.q_head.weight.detach().clone()
            asyncio.run(runner.run())
            assert pg.grad_calls == 1
            assert "lost" in runner.last_error
            assert not torch.equal(farm.agent.q.q_head.weight.detach(), before)
        print("LOST_CONNECTION_STEP_OK")

    def test_duck_typed_farm_without_dist_updates_best():
        from types import SimpleNamespace

        from dqn_agent import TorchDQNAgent
        from ml_env import N_ACTIONS, OBS_SIZE
        from torch_farm import TextMMOEnv

        next_obs = TextMMOEnv("stub")._build_obs()
        next_obs.update(gold_raw=0.0, inv_names=[], own_orders=[], score_raw=10.0)

        class _ScoringEnv:
            async def step(self, action):
                return dict(next_obs), 1.0, False, {}

            def valid_action_mask(self):
                return [1] * N_ACTIONS

            async def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            best = os.path.join(tmp, "b.pt")
            agent = TorchDQNAgent(name="Duck", rnd_lambda=0.0)
            farm = SimpleNamespace(
                args=SimpleNamespace(
                    name_prefix="T",
                    url="ws://127.0.0.1:9",
                    reward_formula=None,
                    best_weights=best,
                ),
                agent=agent,
                spawn_rooms=[],
                spawn_room_for=lambda index: None,
                stop=asyncio.Event(),
                steps=0,
                last_best_score=0.0,
            )

            def reserve_step():
                farm.steps += 1
                return farm.steps <= 1

            async def checkpoint(force=False):
                return None

            farm.reserve_step = reserve_step
            farm.checkpoint = checkpoint
            runner = Runner(0, farm)

            async def _reset():
                runner.features = [0.0] * OBS_SIZE
                runner.obs = {"score_raw": 0.0}

            runner.reset = _reset
            runner.env = _ScoringEnv()
            asyncio.run(runner.run())
            assert farm.last_best_score == 10.0
            assert agent.best_score == 10.0
        print("DUCK_FARM_BEST_OK")

    def test_two_rank_zero_gradient_applies_same_update():
        import threading

        import torch
        from dqn_agent import TorchDQNAgent
        from ml_env import N_ACTIONS, OBS_SIZE

        hub = {"barrier": threading.Barrier(2), "grads": {}, "params": {}}

        class _PairPG(FakeProcessGroup):
            def all_reduce_grads(self, parameters, best=None):
                params = list(parameters)
                hub["params"][self.rank] = params
                hub["grads"][self.rank] = [p.grad for p in params]
                hub["barrier"].wait(timeout=20)
                averaged = []
                for index, param in enumerate(params):
                    left = hub["grads"][0][index]
                    right = hub["grads"][1][index]
                    if left is None and right is None:
                        averaged.append(None)
                    else:
                        a = left if left is not None else torch.zeros_like(param)
                        b = right if right is not None else torch.zeros_like(param)
                        averaged.append(((a + b) / 2).clone())
                for rank in (0, 1):
                    for param, grad in zip(hub["params"][rank], averaged, strict=True):
                        param.grad = grad
                return best

        torch.manual_seed(31)
        agents = [TorchDQNAgent(name=f"Pair{rank}", rnd_lambda=0.0) for rank in (0, 1)]
        agents[1].q.load_state_dict(agents[0].q.state_dict())
        for agent in agents:
            agent.batch_size = 2
        transition = {
            "state": [0.0] * OBS_SIZE,
            "action": 0,
            "reward": 1.0,
            "next_state": [0.0] * OBS_SIZE,
            "next_mask": [1] * N_ACTIONS,
            "done": False,
            "gold_delta": 0.0,
            "loot_delta": 0.0,
            "market_pnl": 0.0,
            "quest_reward": 0.0,
            "quest_intrinsic": 0.0,
            "rnd_bonus": 0.0,
        }
        for _ in range(2):
            agents[0].store(transition)
        before = agents[0].q.q_head.weight.detach().clone()
        for rank, agent in enumerate(agents):
            context = DistributedContext(
                DistributedConfig(True, rank, 2), _PairPG(rank, 2)
            )
            agent.gradient_sync = StepSync(context).sync

        errors = []

        def with_data():
            try:
                agents[0].learn()
            except BaseException as exc:
                errors.append(exc)

        def without_data():
            try:
                agents[1].sync_gradients()
            except BaseException as exc:
                errors.append(exc)

        workers = [
            threading.Thread(target=with_data),
            threading.Thread(target=without_data),
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=30)
        assert not any(worker.is_alive() for worker in workers), "collective stalled"
        assert not errors, errors
        for left, right in zip(
            agents[0].q.parameters(), agents[1].q.parameters(), strict=True
        ):
            assert torch.equal(left, right)
        assert not torch.equal(agents[0].q.q_head.weight.detach(), before)
        print("ZERO_GRADIENT_UPDATE_OK")

    def test_skipped_learn_does_not_step_optimizer():
        # #2129: the warmup path ran Adam with explicit zero gradients, so
        # every weight moved on its momentum and the step counter advanced.
        import torch
        from dqn_agent import TorchDQNAgent
        from ml_env import N_ACTIONS, OBS_SIZE

        class _ZeroPG(FakeProcessGroup):
            def all_reduce_grads(self, parameters, best=None):
                params = list(parameters)
                super().all_reduce_grads(params, best)
                for param in params:
                    if param.grad is None:
                        param.grad = torch.zeros_like(param)
                return best

        agent = TorchDQNAgent(name="Skip", rnd_lambda=0.0)
        agent.batch_size = 2
        transition = {
            "state": [0.0] * OBS_SIZE,
            "action": 0,
            "reward": 1.0,
            "next_state": [0.0] * OBS_SIZE,
            "next_mask": [1] * N_ACTIONS,
            "done": False,
            "gold_delta": 0.0,
            "loot_delta": 0.0,
            "market_pnl": 0.0,
            "quest_reward": 0.0,
            "quest_intrinsic": 0.0,
            "rnd_bonus": 0.0,
        }
        for _ in range(2):
            agent.store(transition)
        agent.learn()  # builds Adam momentum
        context = DistributedContext(DistributedConfig(True, 0, 2), _ZeroPG(0, 2))
        sync = StepSync(context)
        agent.gradient_sync = sync.sync
        sync.reserve()
        before = [param.detach().clone() for param in agent.q.parameters()]
        steps_before = [
            float(value["step"])
            for value in agent.optimizer.state.values()
            if "step" in value
        ]
        agent.sync_gradients()
        for param, saved in zip(agent.q.parameters(), before, strict=True):
            assert torch.equal(param.detach(), saved)
        steps_after = [
            float(value["step"])
            for value in agent.optimizer.state.values()
            if "step" in value
        ]
        assert steps_after == steps_before, (steps_before, steps_after)
        print("SKIPPED_LEARN_NO_OPTIMIZER_STEP_OK")

    class _BroadcastPG(FakeProcessGroup):
        def __init__(self, rank, world, tmp):
            super().__init__(rank, world)
            self.tmp = tmp

        def broadcast_state(self, agent):
            import torch

            super().broadcast_state(agent)
            state_path = os.path.join(self.tmp, "q_state.pt")
            marker = os.path.join(self.tmp, "ready")
            if self.rank == 0:
                torch.save(agent.q.state_dict(), state_path)
                pending = marker + ".tmp"
                with open(pending, "w", encoding="ascii") as handle:
                    handle.write("ready")
                os.replace(pending, marker)
                return
            deadline = time.monotonic() + 20
            while not os.path.exists(marker):
                if time.monotonic() > deadline:
                    raise AssertionError("rank 0 did not publish its state")
                time.sleep(0.05)
            agent.q.load_state_dict(torch.load(state_path, weights_only=True))

    def _broadcast_worker(rank, seed, tmp):
        import torch
        from dqn_agent import TorchDQNAgent

        torch.manual_seed(seed)
        baseline = TorchDQNAgent(name=f"base{rank}", rnd_lambda=0.0)
        with open(
            os.path.join(tmp, f"fresh{rank}.json"), "w", encoding="ascii"
        ) as handle:
            json.dump(
                [float(p.detach().sum()) for p in baseline.q.parameters()], handle
            )
        weights = os.path.join(tmp, f"w{rank}.pt")
        args = _torch_args(weights, os.path.join(tmp, f"b{rank}.pt"))
        pg = _BroadcastPG(rank, 2, tmp)
        context = DistributedContext(DistributedConfig(True, rank, 2), pg)
        farm = TorchFarm(args, dist_context=context)
        with open(
            os.path.join(tmp, f"sig{rank}.json"), "w", encoding="ascii"
        ) as handle:
            json.dump(
                [float(p.detach().sum()) for p in farm.agent.q.parameters()], handle
            )
        with open(
            os.path.join(tmp, f"calls{rank}.json"), "w", encoding="ascii"
        ) as handle:
            json.dump(pg.broadcast_calls, handle)

    def test_initial_model_broadcast_from_rank_zero():
        # The Manager event stalled under Linux fork after torch import, so
        # the ranks hand off state through files in the shared temp directory.
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with tempfile.TemporaryDirectory() as tmp:
            workers = [
                ctx.Process(target=_broadcast_worker, args=(rank, rank + 1, tmp))
                for rank in (0, 1)
            ]
            try:
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(timeout=60)
                assert all(not w.is_alive() for w in workers), [
                    w.name for w in workers if w.is_alive()
                ]
                assert all(w.exitcode == 0 for w in workers), [
                    w.exitcode for w in workers
                ]

                def _read(name):
                    with open(os.path.join(tmp, name), encoding="ascii") as handle:
                        return json.load(handle)

                assert _read("calls0.json") == 1
                assert _read("calls1.json") == 1
                assert _read("sig0.json") == _read("sig1.json")
                assert _read("fresh1.json") != _read("sig1.json")
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join(timeout=5)
                    if worker.is_alive():
                        worker.kill()
                        worker.join(timeout=5)
        print("INITIAL_BROADCAST_OK")

    class _OneProcessDist(_FakeDist):
        """Two-rank broadcast in one process: rank 0's payload is the input
        the next rank sees."""

        def __init__(self):
            super().__init__()
            self.payload = None

        def broadcast_object_list(self, objects, src=0):
            if objects[0] is None:
                objects[0] = self.payload
            else:
                self.payload = objects[0]

    class _State:
        def __init__(self, value):
            self.value = value

        def state_dict(self):
            return {"value": self.value}

        def load_state_dict(self, state):
            self.value = state["value"]

    class _CounterAgent:
        """Just the fields broadcast_state reads and writes."""

        def __init__(self):
            self.q = _State("q")
            self.target = _State("target")
            self.optimizer = _State("optimizer")
            self.rnd_pred = _State("rnd_pred")
            self.rnd_opt = _State("rnd_opt")
            self.rnd_target = _State("rnd_target")
            self._rnd_mean = 0.0
            self._rnd_var = 1.0
            self.best_score = -float("inf")
            self.t_step = 0
            self.learn_step = 0

    def test_broadcast_carries_resume_counters():
        # t_step and learn_step decide the step budget and the target
        # cadence, so a rank that missed the checkpoint must adopt rank 0's
        # values instead of keeping its zeros (#1513).
        from unittest.mock import patch

        primary = _CounterAgent()
        primary.t_step, primary.learn_step, primary.best_score = 41, 7, 12.5
        follower = _CounterAgent()
        fake_dist = _OneProcessDist()
        fake_torch = _FakeTorch(fake_dist)
        with patch.dict(
            sys.modules, {"torch": fake_torch, "torch.distributed": fake_dist}
        ):
            primary_group = TorchProcessGroup(DistributedConfig(True, 0, 2))
            follower_group = TorchProcessGroup(DistributedConfig(True, 1, 2))
            primary_group.broadcast_state(primary)
            follower_group.broadcast_state(follower)
            primary_group.close()
            follower_group.close()
        assert (primary.t_step, primary.learn_step) == (41, 7)
        assert (follower.t_step, follower.learn_step) == (41, 7)
        assert follower.best_score == 12.5
        print("BROADCAST_COUNTERS_OK")

    def test_skipped_learn_keeps_refresh_cadence_aligned():
        # A rank that skipped a learn used to stay one behind forever, so the
        # ranks refreshed their target networks on different absolute steps
        # and computed TD targets from different target nets (#1513).
        import torch

        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            farms = []
            for rank in (0, 1):
                context = DistributedContext(
                    DistributedConfig(True, rank, 2), FakeProcessGroup(rank, 2)
                )
                args = _torch_args(
                    os.path.join(tmp, f"w{rank}.pt"),
                    os.path.join(tmp, f"b{rank}.pt"),
                )
                farms.append(TorchFarm(args, dist_context=context))
            for farm in farms:
                farm.sync.steps = 98
                farm.sync.collectives = 98
            # The rank that lost a learn lags its peer by one local step.
            farms[0].agent.learn_step = 97
            farms[1].agent.learn_step = 98
            for farm in farms:
                farm.agent.target.load_state_dict(farm.agent.q.state_dict())
                with torch.no_grad():
                    farm.agent.q.q_head.bias.add_(1.0)

            for farm in farms:
                farm.sync.reserve()
                farm._distributed_sync(farm.agent.q)
            for farm in farms:
                assert farm.agent.learn_step == 99, farm.agent.learn_step
                assert not torch.equal(
                    farm.agent.target.q_head.bias, farm.agent.q.q_head.bias
                )
            for farm in farms:
                farm.sync.reserve()
                farm._distributed_sync(farm.agent.q)
            for farm in farms:
                assert farm.agent.learn_step == 100, farm.agent.learn_step
                assert torch.equal(
                    farm.agent.target.q_head.bias, farm.agent.q.q_head.bias
                )
        print("SKIPPED_LEARN_CADENCE_OK")

    class _SharingPG(FakeProcessGroup):
        """Shares rank 0's resume counters without a process group."""

        def __init__(self, rank, world, hub):
            super().__init__(rank, world)
            self.hub = hub

        def broadcast_state(self, agent):
            super().broadcast_state(agent)
            if self.rank == 0:
                self.hub["t_step"] = agent.t_step
                self.hub["learn_step"] = agent.learn_step
            else:
                agent.t_step = self.hub["t_step"]
                agent.learn_step = self.hub["learn_step"]

        def broadcast_counters(self, steps, last_save_step):
            if self.rank == 0:
                self.hub["steps"] = steps
                self.hub["last_save_step"] = last_save_step
            return (
                self.hub.get("steps", steps),
                self.hub.get("last_save_step", last_save_step),
            )

    def test_asymmetric_resume_seeds_one_step_budget():
        # A rank that cannot read the checkpoint still runs rank 0's budget:
        # otherwise the resumed rank stops first and leaves the collective.
        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w.pt")
            best = os.path.join(tmp, "b.pt")
            seed = TorchFarm(_torch_args(weights, best))
            seed.agent.t_step = 50
            seed.steps = 50
            asyncio.run(seed.checkpoint(force=True))
            hub = {}
            farms = []
            for rank in (0, 1):
                path = weights if rank == 0 else os.path.join(tmp, "missing.pt")
                context = DistributedContext(
                    DistributedConfig(True, rank, 2), _SharingPG(rank, 2, hub)
                )
                farms.append(
                    TorchFarm(
                        _torch_args(path, os.path.join(tmp, f"b{rank}.pt")),
                        dist_context=context,
                    )
                )
            assert [farm.steps for farm in farms] == [50, 50], [
                farm.steps for farm in farms
            ]
        print("ASYMMETRIC_RESUME_BUDGET_OK")

    def test_sidecar_ahead_by_lost_steps_resumes_one_budget():
        # Lost-connection steps reserve but never advance t_step, so the
        # sidecar can run ahead of the model by more than the agent count.
        # Every rank must adopt rank 0's counters anyway (#1734/#1732).
        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w.pt")
            best = os.path.join(tmp, "b.pt")
            seed = TorchFarm(_torch_args(weights, best))
            seed.agent.t_step = 100
            seed.steps = 110
            asyncio.run(seed.checkpoint(force=True))
            hub = {}
            farms = []
            for rank in (0, 1):
                path = weights if rank == 0 else os.path.join(tmp, "missing.pt")
                context = DistributedContext(
                    DistributedConfig(True, rank, 2), _SharingPG(rank, 2, hub)
                )
                farms.append(
                    TorchFarm(
                        _torch_args(path, os.path.join(tmp, f"b{rank}.pt")),
                        dist_context=context,
                    )
                )
            assert [farm.steps for farm in farms] == [110, 110], [
                farm.steps for farm in farms
            ]
            assert [farm.last_save_step for farm in farms] == [110, 110], [
                farm.last_save_step for farm in farms
            ]
        print("SIDECAR_AHEAD_ONE_BUDGET_OK")

    def test_small_step_budgets_stop_instead_of_running_forever():
        for total in (1, 2, 3):
            with tempfile.TemporaryDirectory() as tmp:
                weights = os.path.join(tmp, "w.pt")
                best = os.path.join(tmp, "b.pt")
                context = DistributedContext(
                    DistributedConfig(True, 0, 4), FakeProcessGroup(0, 4)
                )
                farm = TorchFarm(_torch_args(weights, best), dist_context=context)
                farm.step_limit = step_budget(total, DistributedConfig(True, 0, 4))
                assert farm.step_limit == 0
                assert farm.should_stop()
                assert not farm.reserve_step()
                assert farm.steps == 0
        print("SMALL_BUDGET_STOP_OK")

    def test_small_distributed_steps_rejected_by_cli():
        from unittest.mock import patch

        _set_env(RANK=0, WORLD_SIZE=4)
        for total in (1, 2, 3):
            argv = ["torch_farm.py", "--distributed", "--steps", str(total)]
            with patch.object(sys, "argv", argv):
                try:
                    parse_args()
                except SystemExit as exc:
                    assert exc.code == 2
                else:
                    raise AssertionError(f"--steps {total} was not rejected")
        argv = ["torch_farm.py", "--distributed", "--steps", "4"]
        with patch.object(sys, "argv", argv):
            assert parse_args().steps == 4
        print("SMALL_STEPS_CLI_OK")

    def test_non_primary_best_score_is_saved_by_rank_zero():
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w.pt")
            best = os.path.join(tmp, "b.pt")
            pg = FakeProcessGroup(0, 2)
            farms = []
            for rank in (0, 1):
                context = DistributedContext(DistributedConfig(True, rank, 2), pg)
                farms.append(
                    TorchFarm(_torch_args(weights, best), dist_context=context)
                )
            primary, peer = farms
            module = type("Module", (), {"parameters": lambda self: iter([])})()

            peer.pending_best = 42.0
            pg.rank = 1
            peer._distributed_sync(module, zero=False)
            assert peer.last_best_score == 42.0
            assert not os.path.exists(best)

            primary.pending_best = float("-inf")
            pg.rank = 0
            primary._distributed_sync(module, zero=False)
            assert primary.last_best_score == 42.0
            assert primary.agent.best_score == 42.0
            assert os.path.exists(best)
            saved = torch.load(best, weights_only=True)
            assert saved["best_score"] == 42.0
        print("GLOBAL_BEST_SAVED_OK")

    def test_misaligned_shutdown_still_saves_checkpoint():
        from unittest.mock import patch

        from runlog import start_run

        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w.pt")
            best = os.path.join(tmp, "b.pt")
            runs_dir = os.path.join(tmp, "runs")
            args = _torch_args(weights, best)
            args.agents = 0
            args.run_record = True
            args.runs_dir = runs_dir
            pg = FakeProcessGroup(0, 2)
            context = DistributedContext(DistributedConfig(True, 0, 2), pg)
            farm = TorchFarm(args, dist_context=context)
            # The state a cancelled runner leaves: a reserved step whose
            # collective never ran. The shutdown must save, not fail (#1419).
            farm.sync.reserve()
            run = start_run("torch_farm", root=runs_dir, seed=None, hparams=vars(args))
            with (
                patch("torch_farm.TorchFarm", return_value=farm),
                patch("torch_farm.open_run", return_value=run),
            ):
                rc = asyncio.run(main_async(args))
            assert rc == 0, rc
            assert pg.close_calls == 1
            assert pg.pair_calls == 0
            assert os.path.exists(weights)
            assert run.manifest["status"] == "finished", run.manifest
            with open(os.path.join(run.path, "run.json")) as handle:
                saved = json.load(handle)
            assert saved["status"] == "finished", saved
        print("MISALIGNED_SHUTDOWN_SAVES_OK")

    class _VotePG(FakeProcessGroup):
        """Two ranks in one process: the go/no-go sees both flags."""

        def __init__(self, rank, world, hub):
            super().__init__(rank, world)
            self.hub = hub
            self.flag_calls = 0

        def all_reduce_flag(self, value):
            self.flag_calls += 1
            self.hub[self.rank] = int(value)
            return sum(self.hub.values())

    def test_misaligned_peer_skips_final_collectives():
        # A rank that is aligned must not enter the final best/RND reduces
        # while a peer still holds a reserved step: the peer never joins and
        # the aligned rank blocks forever. One go/no-go all-reduce decides.
        from unittest.mock import patch

        from runlog import start_run

        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w.pt")
            best = os.path.join(tmp, "b.pt")
            runs_dir = os.path.join(tmp, "runs")
            args = _torch_args(weights, best)
            args.agents = 0
            args.run_record = True
            args.runs_dir = runs_dir
            # This rank is aligned; the peer's vote is already a no.
            hub = {1: 0}
            pg = _VotePG(0, 2, hub)
            context = DistributedContext(DistributedConfig(True, 0, 2), pg)
            farm = TorchFarm(args, dist_context=context)
            run = start_run("torch_farm", root=runs_dir, seed=None, hparams=vars(args))
            with (
                patch("torch_farm.TorchFarm", return_value=farm),
                patch("torch_farm.open_run", return_value=run),
            ):
                rc = asyncio.run(main_async(args))
            assert rc == 0, rc
            assert pg.flag_calls == 1, pg.flag_calls
            # No final collective ran: the peer would never join it.
            assert pg.grad_calls == 0, pg.grad_calls
            assert pg.pair_calls == 0, pg.pair_calls
            assert pg.close_calls == 1
            assert os.path.exists(weights)
        print("MISALIGNED_PEER_SKIPS_FINAL_OK")

    class _LaunchPG(FakeProcessGroup):
        """Two ranks in one process: rank 0's launch digest reaches rank 1."""

        def __init__(self, rank, world, hub):
            super().__init__(rank, world)
            self.hub = hub

        def broadcast_object(self, value):
            if self.rank == 0:
                self.hub["launch"] = value
                return value
            return self.hub["launch"]

    def test_launch_config_mismatch_refuses():
        # --steps is divided locally: ranks with different values stop
        # reserving at different points and deadlock in the next collective.
        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            hub = {}
            shared = _torch_args(os.path.join(tmp, "w0.pt"), os.path.join(tmp, "b0.pt"))
            TorchFarm(
                shared,
                dist_context=DistributedContext(
                    DistributedConfig(True, 0, 2), _LaunchPG(0, 2, hub)
                ),
            )
            for mutate in (
                lambda args: setattr(args, "steps", 200),
                lambda args: setattr(args, "her", True),
            ):
                other = _torch_args(
                    os.path.join(tmp, "w1.pt"), os.path.join(tmp, "b1.pt")
                )
                mutate(other)
                try:
                    TorchFarm(
                        other,
                        dist_context=DistributedContext(
                            DistributedConfig(True, 1, 2), _LaunchPG(1, 2, hub)
                        ),
                    )
                except RuntimeError as exc:
                    assert "disagree" in str(exc), exc
                else:
                    raise AssertionError("a launch mismatch was not refused")
            # The same launch proceeds.
            same = _torch_args(os.path.join(tmp, "w2.pt"), os.path.join(tmp, "b2.pt"))
            TorchFarm(
                same,
                dist_context=DistributedContext(
                    DistributedConfig(True, 1, 2), _LaunchPG(1, 2, hub)
                ),
            )
        print("LAUNCH_MISMATCH_REFUSED_OK")

    def test_failed_step_closes_its_collective():
        # An exception between reserve and learn must still run this step's
        # collective, or the ranks' counts drift and shutdown deadlocks.
        from ml_env import N_ACTIONS, OBS_SIZE

        class _BrokenEnv:
            async def step(self, action):
                raise RuntimeError("boom")

            def valid_action_mask(self):
                return [1] * N_ACTIONS

            async def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "w.pt")
            best = os.path.join(tmp, "b.pt")
            pg = FakeProcessGroup(0, 2)
            context = DistributedContext(DistributedConfig(True, 0, 2), pg)
            farm = TorchFarm(_torch_args(weights, best), dist_context=context)
            farm.step_limit = 1
            runner = Runner(0, farm)

            async def _reset():
                runner.features = [0.0] * OBS_SIZE
                runner.obs = {"score_raw": 0.0}

            runner.reset = _reset
            runner.env = _BrokenEnv()
            try:
                asyncio.run(runner.run())
            except RuntimeError as exc:
                assert "boom" in str(exc)
            else:
                raise AssertionError("the runner hid its env failure")
            assert farm.sync.aligned(), (farm.sync.collectives, farm.sync.steps)
            assert pg.grad_calls == 1, pg.grad_calls
        print("FAILED_STEP_COLLECTIVE_CLOSED_OK")

    class _BestHubPG(FakeProcessGroup):
        """Shares the reduced best across ranks without a process group."""

        def __init__(self, rank, world, hub):
            super().__init__(rank, world)
            self.hub = hub

        def all_reduce_grads(self, parameters, best=None):
            super().all_reduce_grads(list(parameters), best)
            if best is None:
                return None
            self.hub[self.rank] = float(best)
            return max(self.hub.values())

    def _final_best_run(tmp, distributed, hub=None, rank=0):
        from unittest.mock import patch

        import torch
        from ml_env import N_ACTIONS
        from torch_farm import TextMMOEnv

        tag = f"dist{rank}" if distributed else "local"
        weights = os.path.join(tmp, f"w_{tag}.pt")
        best = os.path.join(tmp, f"b_{tag}.pt")
        args = _torch_args(weights, best)
        args.agents = 1
        args.steps = 2 if distributed else 1
        args.run_record = True
        args.runs_dir = os.path.join(tmp, "runs")
        args.seed = None
        config = (
            DistributedConfig(True, rank, 2) if distributed else DistributedConfig()
        )
        pg = _BestHubPG(rank, 2, hub) if distributed else FakeProcessGroup()
        farm = TorchFarm(args, dist_context=DistributedContext(config, pg))
        obs = TextMMOEnv("stub")._build_obs()
        obs.update(gold_raw=0.0, inv_names=[], own_orders=[], score_raw=0.0)
        scored = dict(obs, score_raw=500.0)

        class _ScoringEnv:
            async def reset(self):
                return dict(obs)

            async def step(self, action):
                return dict(scored), 1.0, False, {}

            def valid_action_mask(self):
                return [1] * N_ACTIONS

            async def close(self):
                pass

        with (
            patch("torch_farm.TorchFarm", return_value=farm),
            patch("torch_farm.TextMMOEnv", return_value=_ScoringEnv()),
        ):
            rc = asyncio.run(main_async(args))
        assert rc == 0, rc
        saved = os.path.exists(best)
        metrics = None if farm.run is None else farm.run.manifest["metrics"]
        return {
            "farm": farm,
            "pg": pg,
            "saved": saved,
            "file_score": (
                torch.load(best, weights_only=True)["best_score"] if saved else None
            ),
            "manifest_score": None if metrics is None else metrics["best_score"],
        }

    def test_final_step_best_is_flushed_in_distributed_mode():
        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            hub = {}
            result = _final_best_run(tmp, True, hub, rank=0)
            farm, pg = result["farm"], result["pg"]
            assert farm.sync.aligned()
            assert pg.grad_calls == 2, pg.grad_calls
            assert farm.pending_best == float("-inf")
            assert farm.last_best_score == 500.0
            assert farm.agent.best_score == 500.0
            assert result["saved"]
            assert result["file_score"] == 500.0
            assert result["manifest_score"] == 500.0

            peer = _final_best_run(tmp, True, hub, rank=1)
            assert peer["farm"].sync.aligned()
            assert peer["pg"].grad_calls == 2
            assert peer["pg"].best[1] == float("-inf")
            assert not peer["saved"]
            assert peer["farm"].run is None
        print("FINAL_BEST_FLUSH_OK")

    def test_final_step_best_matches_local_farm():
        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            distributed = _final_best_run(tmp, True, {}, rank=0)
            local = _final_best_run(tmp, False, rank=0)
            assert distributed["saved"] and local["saved"]
            assert distributed["file_score"] == local["file_score"] == 500.0
            assert distributed["manifest_score"] == local["manifest_score"] == 500.0
        print("FINAL_BEST_LOCAL_PARITY_OK")


# --- scale evidence (#1238) -------------------------------------------------
# Pure layer: no torch, no server, no timing assertions. The wall-clock
# comparison is recorded for review, never asserted as a test.

import ml.balance as balance  # noqa: E402


def _balance_measurement(
    seed=700,
    fingerprint="abc123",
    episodes=70,
    alive=8,
    score=1000,
    max_steps=500,
):
    return {
        "meta": {
            "seed": seed,
            "agents": 10,
            "duration_s": 600.0,
            "max_steps": max_steps,
            "started_at_utc": "2026-11-24T13:50:51Z",
            "finished_at_utc": "2026-11-24T14:00:51Z",
        },
        "samples": [{"state": {"total_score": score}}],
        "derived": {
            "determinism": {"fingerprint": fingerprint, "episodes": episodes},
            "liveness": {"final_alive": alive},
        },
    }


def test_fingerprint_separates_wall_clock():
    tables = {
        "treasury": 700.0,
        "bank": {"last_tick": 100.0, "total": 50},
        "npc_ai": {"since": 10.0, "time_in_combat_s": 12.0, "aggro_acquired": 4},
        "intel": {
            "since": 5.0,
            "ages": {"oldest_age_s": 3.0},
            "counters": {"logged": 2},
        },
        "acquisition": {
            "sources": {
                "boss": {
                    "earned": 1,
                    "first_earn_at": 20.0,
                    "first_earn_s": 15.0,
                }
            }
        },
    }
    shifted = copy.deepcopy(tables)
    shifted["bank"]["last_tick"] = 999.0
    shifted["npc_ai"]["since"] = 888.0
    shifted["npc_ai"]["time_in_combat_s"] = 98.0
    shifted["intel"]["since"] = 777.0
    shifted["intel"]["ages"] = {"oldest_age_s": 1.0}
    shifted["acquisition"]["sources"]["boss"]["first_earn_at"] = 666.0
    shifted["acquisition"]["sources"]["boss"]["first_earn_s"] = 14.0
    assert balance.fingerprint(tables, [70]) == balance.fingerprint(shifted, [70])

    changed = copy.deepcopy(tables)
    changed["treasury"] = 701.0
    assert balance.fingerprint(tables, [70]) != balance.fingerprint(changed, [70])

    gauges = balance.wall_clock_tables(tables)
    assert gauges["bank.last_tick"] == 100.0
    assert gauges["npc_ai.since"] == 10.0
    assert gauges["npc_ai.time_in_combat_s"] == 12.0
    assert gauges["intel.since"] == 5.0
    assert gauges["acquisition.sources.first_earn_at"] == {"boss": 20.0}
    assert gauges["acquisition.sources.first_earn_s"] == {"boss": 15.0}
    state = balance.simulation_tables(tables)
    assert "last_tick" not in state["bank"]
    assert "ages" not in state["intel"]
    assert state["intel"]["counters"] == {"logged": 2}
    assert state["npc_ai"] == {"aggro_acquired": 4}
    boss = state["acquisition"]["sources"]["boss"]
    assert "first_earn_at" not in boss
    assert "first_earn_s" not in boss
    assert boss["earned"] == 1
    print("SCALE_FINGERPRINT_OK")


def test_scale_budget_matches_distributed_rounding():
    for total in (0, 1, 10, 500, 2000):
        for ranks in (1, 2, 4):
            config = DistributedConfig(ranks > 1, 0, ranks)
            assert balance.per_agent_steps(total, ranks) == step_budget(total, config)
    print("SCALE_BUDGET_OK")


def test_scale_ranks_are_positive_integers():
    for ranks in (0, -1, 1.5, True, "4"):
        try:
            balance.per_agent_steps(2000, ranks)
        except ValueError as exc:
            assert "positive integer" in str(exc)
        else:
            raise AssertionError(f"rank {ranks!r} was not rejected")
    try:
        balance.scale_run(_balance_measurement(), 0, 2000, 500)
    except ValueError as exc:
        assert "positive integer" in str(exc)
    else:
        raise AssertionError("scale_run accepted zero ranks")
    assert balance.per_agent_steps(2000, 4) == 500
    print("SCALE_RANKS_OK")


def test_distributed_scale_evidence_records_comparisons():
    single = balance.scale_run(_balance_measurement(), 1, None, 500)
    multi = balance.scale_run(_balance_measurement(), 4, 2000, 500)
    # The elapsed span comes from fixed UTC strings, not a live stopwatch.
    assert single["elapsed_s"] == 600.0
    report = balance.distributed_scale_evidence(single, multi)
    assert report["schema"] == balance.SCALE_EVIDENCE_SCHEMA
    assert report["seed"] == 700
    assert report["determinism"]["fingerprint_match"] is True
    assert report["step_budget"]["match"] is True
    assert report["step_budget"]["observed_match"] is True
    assert report["step_budget"]["complete"] is True
    assert report["step_budget"]["reason"] is None
    assert report["step_budget"]["observed"] == {"single": 500, "multi": 500}
    assert report["step_budget"]["per_agent"] == {"single": 500, "multi": 500}
    assert report["determinism"]["within_tolerance"]["episodes"] is True
    # The throughput ratio is evidence for review, never a timing assertion.
    assert report["throughput"]["informational"] is True
    assert isinstance(report["throughput"]["multi_over_single"], (int, float))
    assert report["accepted_nondeterminism"]

    drifted = balance.scale_run(
        _balance_measurement(fingerprint="deadbeef", episodes=40, alive=2, score=400),
        4,
        2000,
        500,
    )
    changed = balance.distributed_scale_evidence(single, drifted)
    assert changed["determinism"]["fingerprint_match"] is False
    assert changed["determinism"]["within_tolerance"]["episodes"] is False
    assert changed["step_budget"]["match"] is True

    short = balance.scale_run(_balance_measurement(), 4, 2000, 499)
    short_report = balance.distributed_scale_evidence(single, short)
    assert short_report["step_budget"]["observed_match"] is False
    assert short_report["step_budget"]["complete"] is False
    assert "differ" in short_report["step_budget"]["reason"]

    blind_single = balance.scale_run(_balance_measurement(), 1)
    blind_multi = balance.scale_run(_balance_measurement(), 4, 2000)
    blind = balance.distributed_scale_evidence(blind_single, blind_multi)
    assert blind["step_budget"]["match"] is True
    assert blind["step_budget"]["observed"] == {"single": None, "multi": None}
    assert blind["step_budget"]["observed_match"] is None
    assert blind["step_budget"]["complete"] is False
    assert "missing" in blind["step_budget"]["reason"]

    other_seed = balance.scale_run(_balance_measurement(seed=701), 4, 2000, 500)
    try:
        balance.distributed_scale_evidence(single, other_seed)
    except ValueError as exc:
        assert "same seed" in str(exc)
    else:
        raise AssertionError("seed mismatch was not rejected")
    print("SCALE_EVIDENCE_OK")


def test_gate_seed_skip_and_repeat_default_unchanged():
    assert balance.parse_args(["run"]).repeats == 1
    entries = [
        {"seed": seed, "measurements": _balance_measurement(seed=seed)}
        for seed in (700, 701, 702)
    ]
    report = balance.evaluate_profile(
        entries, balance.load_thresholds(profile="gate"), "gate"
    )
    rows = {
        check["id"]: check
        for check in report["checks"]
        if check["id"].startswith("determinism.same_seed.")
    }
    for seed in (700, 701, 702):
        row = rows[f"determinism.same_seed.{seed}"]
        assert row["status"] == "skip", row
        assert "repeats 2" in row["detail"], row
    print("GATE_SKIP_UNCHANGED_OK")


def test_scale_evidence_cli_writes_json():
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name in ("single", "multi"):
            path = os.path.join(tmp, f"{name}.json")
            with open(path, "w", encoding="ascii") as handle:
                json.dump(_balance_measurement(), handle)
            paths.append(path)

        def argv_for(single_path, output, actual=None, ranks=(1, 4)):
            argv = [
                "scale-evidence",
                "--single",
                single_path,
                "--multi",
                paths[1],
                "--single-ranks",
                str(ranks[0]),
                "--multi-ranks",
                str(ranks[1]),
                "--multi-total-steps",
                "2000",
                "--out",
                output,
            ]
            if actual is not None:
                argv += [
                    "--single-actual-steps",
                    str(actual[0]),
                    "--multi-actual-steps",
                    str(actual[1]),
                ]
            return argv

        out = os.path.join(tmp, "evidence.json")
        assert balance.main(argv_for(paths[0], out, (500, 500))) == 0
        with open(out, encoding="utf-8") as handle:
            report = json.load(handle)
        assert report["schema"] == balance.SCALE_EVIDENCE_SCHEMA
        assert report["determinism"]["fingerprint_match"] is True
        budget = report["step_budget"]
        assert budget["match"] is True
        assert budget["observed"] == {"single": 500, "multi": 500}
        assert budget["observed_match"] is True
        assert budget["complete"] is True
        assert budget["reason"] is None

        missing_out = os.path.join(tmp, "missing.json")
        assert balance.main(argv_for(paths[0], missing_out)) == 2
        with open(missing_out, encoding="utf-8") as handle:
            missing_report = json.load(handle)
        assert missing_report["step_budget"]["match"] is True
        assert missing_report["step_budget"]["observed"] == {
            "single": None,
            "multi": None,
        }
        assert missing_report["step_budget"]["observed_match"] is None
        assert missing_report["step_budget"]["complete"] is False
        assert "missing" in missing_report["step_budget"]["reason"]

        wrong_out = os.path.join(tmp, "wrong.json")
        assert balance.main(argv_for(paths[0], wrong_out, (500, 499))) == 2
        with open(wrong_out, encoding="utf-8") as handle:
            wrong_report = json.load(handle)
        assert wrong_report["step_budget"]["observed_match"] is False
        assert wrong_report["step_budget"]["complete"] is False
        assert "differ" in wrong_report["step_budget"]["reason"]

        bad_ranks = os.path.join(tmp, "bad-ranks.json")
        assert balance.main(argv_for(paths[0], bad_ranks, (500, 500), (0, 4))) == 2

        mismatch = os.path.join(tmp, "other.json")
        with open(mismatch, "w", encoding="ascii") as handle:
            json.dump(_balance_measurement(seed=701), handle)
        assert balance.main(argv_for(mismatch, out, (500, 500))) == 2
    print("SCALE_EVIDENCE_CLI_OK")


def test_farm_defaults_live_in_data_dir():
    """#1799: farm weights default beside the server's data, not the package."""
    from unittest.mock import patch

    from server import DATA_DIR
    from torch_farm import parse_args

    with patch.object(sys, "argv", ["torch_farm.py"]):
        args = parse_args()
    data = os.path.abspath(DATA_DIR)
    assert os.path.dirname(os.path.abspath(args.weights)) == data, args.weights
    assert (
        os.path.dirname(os.path.abspath(args.best_weights)) == data
    ), args.best_weights
    print("FARM_DEFAULTS_DATA_DIR_OK")


def main():
    test_default_path_ignores_torchrun_env()
    test_enabled_rank_derivation()
    test_env_flag_opt_in()
    test_gradient_sync_uses_fake_collective()
    test_rnd_stats_reconciled()
    test_rank_zero_only_writes_with_fakes()
    test_uneven_step_budgets_are_equal()
    test_device_policy_follows_backend()
    test_zero_buffer_all_reduce_keeps_collective_order()
    test_two_farms_uneven_steps_stay_paired()
    test_misaligned_sync_fails_before_collective()
    test_torch_group_uses_pooled_variance()
    test_torch_group_reduces_flag()
    test_scalar_collectives_follow_backend_device()
    test_missing_gradient_receives_reduced_buffer()
    if HAVE_TORCH:
        test_farm_default_path_unchanged()
        test_farm_rank_one_skips_writes()
        test_farm_rank_zero_writes()
        test_farm_forces_cpu_on_gloo_even_when_cuda_is_available()
        test_checkpoint_saves_without_collectives_when_misaligned()
        test_sync_between_backward_and_optimizer_step()
        test_early_replay_warmup_applies_update()
        test_lost_connection_applies_update()
        test_duck_typed_farm_without_dist_updates_best()
        test_two_rank_zero_gradient_applies_same_update()
        test_skipped_learn_does_not_step_optimizer()
        test_initial_model_broadcast_from_rank_zero()
        test_broadcast_carries_resume_counters()
        test_skipped_learn_keeps_refresh_cadence_aligned()
        test_asymmetric_resume_seeds_one_step_budget()
        test_sidecar_ahead_by_lost_steps_resumes_one_budget()
        test_small_step_budgets_stop_instead_of_running_forever()
        test_small_distributed_steps_rejected_by_cli()
        test_farm_defaults_live_in_data_dir()
        test_non_primary_best_score_is_saved_by_rank_zero()
        test_misaligned_shutdown_still_saves_checkpoint()
        test_misaligned_peer_skips_final_collectives()
        test_launch_config_mismatch_refuses()
        test_failed_step_closes_its_collective()
        test_final_step_best_is_flushed_in_distributed_mode()
        test_final_step_best_matches_local_farm()
    test_fingerprint_separates_wall_clock()
    test_scale_budget_matches_distributed_rounding()
    test_scale_ranks_are_positive_integers()
    test_distributed_scale_evidence_records_comparisons()
    test_gate_seed_skip_and_repeat_default_unchanged()
    test_scale_evidence_cli_writes_json()
    _restore_env()
    print("ALL_DISTRIBUTED_OK")


if __name__ == "__main__":
    main()

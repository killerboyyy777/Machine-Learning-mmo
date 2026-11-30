"""Rank-aware training layer (#70), with fakes for the default CI job.

Run from the repo root:  python tests/test_distributed.py

The first half imports only src/torch_agents/distributed.py, so it needs
neither torch nor a server. The second half imports TorchFarm when torch is
installed and proves the rank-0-only checkpoint guard on the real farm.
"""

import argparse
import asyncio
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "torch_agents"))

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
        self.grad_params = None

    def is_primary(self):
        return self.rank == 0

    def barrier(self):
        self.barrier_calls += 1

    def all_reduce_grads(self, parameters):
        self.grad_calls += 1
        self.grad_params = list(parameters)

    def average_pair(self, first, second):
        self.pair_calls += 1
        if not self.rnd_peers:
            return first, second
        means = [values[0] for values in self.rnd_peers.values()]
        variances = [values[1] for values in self.rnd_peers.values()]
        return (
            sum(means) / len(means),
            sum(variances) / len(variances),
        )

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

    def div_(self, divisor):
        self.values = [value / divisor for value in self.values]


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

    def __init__(self):
        self.calls = []
        self.closed = False

    def init_process_group(self, **kwargs):
        pass

    def all_reduce(self, tensor, op=None):
        self.calls.append((list(tensor.values), op))

    def destroy_process_group(self):
        self.closed = True


class _FakeTorch:
    def __init__(self, dist):
        self.distributed = dist

    def zeros_like(self, param):
        size = 1
        for dim in param.shape:
            size *= dim
        return _FakeTensor([0.0] * size)


def test_default_path_ignores_torchrun_env():
    _set_env(RANK=3, WORLD_SIZE=4, LOCAL_RANK=2)
    config = config_from_env(False)
    assert config == DistributedConfig()
    assert not config.is_distributed
    context = DistributedContext(config, FakeProcessGroup())
    assert context.name("T", 2) == "T2"
    assert context.shared_name("T") == "TShared"
    assert context.step_budget(10) == 10
    assert context.step_budget(0) == 0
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
        assert (agent._rnd_mean, agent._rnd_var) == (2.0, 6.0)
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
    assert step_budget(0, DistributedConfig(True, 0, 4)) == 0
    assert step_budget(10, DistributedConfig()) == 10
    print("EVEN_BUDGET_OK")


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

        def all_reduce_grads(self, parameters):
            params = list(parameters)
            super().all_reduce_grads(params)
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
    print("ALIGNMENT_FAIL_FAST_OK")


try:
    from torch_farm import Runner, TorchFarm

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

    def test_checkpoint_rejects_misaligned_farm():
        _set_env()
        with tempfile.TemporaryDirectory() as tmp:
            weights = os.path.join(tmp, "misaligned.pt")
            best = os.path.join(tmp, "misaligned_best.pt")
            pg = FakeProcessGroup(0, 2)
            context = DistributedContext(DistributedConfig(True, 0, 2), pg)
            farm = TorchFarm(_torch_args(weights, best), dist_context=context)
            farm.sync.reserve()
            try:
                asyncio.run(farm.checkpoint(force=True))
            except RuntimeError as exc:
                assert "misaligned" in str(exc)
            else:
                raise AssertionError("misaligned checkpoint did not raise")
            assert not os.path.exists(weights)
            assert pg.pair_calls == 0
        print("CHECKPOINT_ALIGNMENT_OK")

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


def main():
    test_default_path_ignores_torchrun_env()
    test_enabled_rank_derivation()
    test_env_flag_opt_in()
    test_gradient_sync_uses_fake_collective()
    test_rnd_stats_reconciled()
    test_rank_zero_only_writes_with_fakes()
    test_uneven_step_budgets_are_equal()
    test_zero_buffer_all_reduce_keeps_collective_order()
    test_two_farms_uneven_steps_stay_paired()
    test_misaligned_sync_fails_before_collective()
    if HAVE_TORCH:
        test_farm_default_path_unchanged()
        test_farm_rank_one_skips_writes()
        test_farm_rank_zero_writes()
        test_checkpoint_rejects_misaligned_farm()
        test_sync_between_backward_and_optimizer_step()
    _restore_env()
    print("ALL_DISTRIBUTED_OK")


if __name__ == "__main__":
    main()

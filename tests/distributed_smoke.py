"""Two-process torchrun smoke for the distributed layer (#70).

Run from the repo root:

    python -m torch.distributed.run --nproc_per_node=2 \
        tests/distributed_smoke.py --rounds 2

Every rank builds the same tiny module, backpropagates on different inputs and
checks that the Q-network gradient sync leaves both ranks with the mean
gradient. The ranks then check RND stat reconciliation and that only rank 0
writes a checkpoint marker. No game server is involved.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "torch_agents"))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from distributed import build_context, config_from_env  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="gloo")
    parser.add_argument("--rounds", type=int, default=2)
    return parser.parse_args()


class _Agent:
    pass


def main():
    args = parse_args()
    config = config_from_env(True, args.backend)
    if config.world_size != 2:
        raise SystemExit(f"smoke expects world_size=2, got {config.world_size}")
    context = build_context(config)

    work = ROOT / "dist_smoke_tmp"
    if context.should_write_checkpoints:
        work.mkdir(exist_ok=True)
    context.barrier()

    module = torch.nn.Linear(4, 2)
    for round_index in range(args.rounds):
        module.zero_grad()
        inputs = torch.full((2, 4), float(config.rank + 1 + round_index))
        module(inputs).sum().backward()
        local_grad = module.weight.grad.detach().clone()
        gathered = [torch.empty_like(local_grad) for _ in range(config.world_size)]
        dist.all_gather(gathered, local_grad)
        expected = torch.stack(gathered).mean(dim=0)
        context.sync_q_gradients(module)
        if not torch.allclose(module.weight.grad, expected, atol=1e-6):
            raise AssertionError(
                f"rank {config.rank}: gradient sync round {round_index}"
            )

    # One rank has no gradient. The collective must still run with a zero
    # buffer, and both ranks must receive the reduced update.
    module.zero_grad(set_to_none=True)
    if config.rank == 1:
        module.weight.grad = torch.full_like(module.weight, 2.0)
    context.sync_q_gradients(module)
    if not torch.allclose(module.weight.grad, torch.ones_like(module.weight)):
        raise AssertionError(f"rank {config.rank}: zero-buffer update")

    from dqn_agent import TorchDQNAgent

    model = TorchDQNAgent(name=f"r{config.rank}", rnd_lambda=0.0)
    with torch.no_grad():
        for param in model.q.parameters():
            param.add_(float(config.rank))
    context.broadcast_model(model)
    signature = torch.tensor(
        [sum(float(p.detach().sum()) for p in model.q.parameters())],
        dtype=torch.float64,
    )
    gathered_signatures = [
        torch.zeros_like(signature) for _ in range(config.world_size)
    ]
    dist.all_gather(gathered_signatures, signature)
    if not all(
        torch.allclose(value, gathered_signatures[0]) for value in gathered_signatures
    ):
        raise AssertionError(f"rank {config.rank}: initial model broadcast")

    agent = _Agent()
    agent._rnd_mean = float(config.rank + 1)
    agent._rnd_var = float((config.rank + 1) * 2)
    context.reconcile_rnd(agent)
    local_stats = torch.tensor([agent._rnd_mean, agent._rnd_var], dtype=torch.float64)
    gathered_stats = [
        torch.zeros(2, dtype=torch.float64) for _ in range(config.world_size)
    ]
    dist.all_gather(gathered_stats, local_stats)
    expected_stats = torch.tensor([1.5, 3.25], dtype=torch.float64)
    for stats in gathered_stats:
        if not torch.allclose(stats, expected_stats):
            raise AssertionError(f"rank {config.rank}: RND stats {stats.tolist()}")

    marker = work / "rank0.marker"
    if context.should_write_checkpoints:
        marker.write_text(f"written by rank {config.rank}\n", encoding="ascii")
    else:
        assert not context.should_write_checkpoints
    context.barrier()
    text = marker.read_text(encoding="ascii").strip() if marker.exists() else ""
    if text != "written by rank 0":
        raise AssertionError(f"rank {config.rank}: marker {text!r}")

    context.barrier()
    if context.should_write_checkpoints:
        marker.unlink()
        work.rmdir()
    context.close()
    print(f"DIST_SMOKE_OK rank={config.rank} rounds={args.rounds}")


if __name__ == "__main__":
    main()

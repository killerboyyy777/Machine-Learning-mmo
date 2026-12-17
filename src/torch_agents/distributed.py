"""Opt-in rank-aware coordination for multi-process TorchFarm runs.

torchrun exports RANK, WORLD_SIZE and LOCAL_RANK. This module turns those
values into rank-scoped character names, per-rank step budgets and a
gradient-sync hook. A plain single-process run ignores the torchrun variables
and keeps its original names, budget and checkpoint behavior.

Four farms under torchrun, with identical arguments on every rank:

    torchrun --nproc_per_node=4 src/torch_agents/torch_farm.py --distributed ...

The layer uses gloo gradient all-reduce, so a CPU install is enough and no
package beyond torch is needed. gloo reduces only CPU tensors, so a distributed
run on a CUDA host trains on CPU unless the backend is nccl (see
checkpoint.resolve_device()). Under nccl the model stays on its rank's GPU and
the scalar collectives are allocated there too. All ranks must launch the same
argument set. Each reserved farm step contributes exactly one collective. Per-rank
budgets are equal, so an uneven --steps total cannot leave one rank short. A
step with no learn, such as a lost connection, contributes a zero gradient
instead of skipping its collective.

A rank or runner failure invalidates the run. Restart the full torchrun group
rather than resuming from a checkpoint. A local alignment check spots a
reserved step whose collective never ran; on shutdown the farm closes any
still-reserved step, then one go/no-go all-reduce decides the final best/RND
collectives together, so an aligned rank cannot block behind a misaligned
peer. The checkpoint is written before them regardless (see torch_farm).
"""

import os
from dataclasses import dataclass

try:
    import checkpoint
except ImportError:  # imported as torch_agents.distributed
    from . import checkpoint

DEFAULT_BACKEND = "gloo"
ENV_FLAG = "TEXTMMO_DISTRIBUTED"


@dataclass(frozen=True)
class DistributedConfig:
    enabled: bool = False
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    backend: str = DEFAULT_BACKEND

    @property
    def is_distributed(self):
        return self.enabled and self.world_size > 1

    @property
    def is_primary(self):
        return self.rank == 0


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def config_from_env(enabled=False, backend=DEFAULT_BACKEND):
    """Read torchrun variables only after an explicit opt-in.

    Without --distributed or TEXTMMO_DISTRIBUTED=1 the config is rank 0 of a
    single rank run, even when RANK is set. A plain trainer launch therefore
    behaves the same on a machine that exports torchrun variables.
    """
    if not enabled and os.environ.get(ENV_FLAG) != "1":
        return DistributedConfig()
    rank = max(0, _env_int("RANK", 0))
    world_size = max(1, _env_int("WORLD_SIZE", 1))
    local_rank = max(0, _env_int("LOCAL_RANK", 0))
    return DistributedConfig(
        enabled=True,
        rank=min(rank, world_size - 1),
        world_size=world_size,
        local_rank=local_rank,
        backend=backend,
    )


def agent_name(prefix, index, config):
    if not config.is_distributed:
        return f"{prefix}{index}"
    return f"{prefix}_r{config.rank}_{index}"


def shared_agent_name(prefix, config):
    if not config.is_distributed:
        return f"{prefix}Shared"
    return f"{prefix}_r{config.rank}Shared"


def step_budget(total, config):
    """Give every rank the same finite budget, or None for unlimited.

    A remainder would let low ranks take one extra step, and their extra
    collective would wait forever for peers that already finished. An uneven
    total below the world size is rejected at the CLI; if one reaches here its
    zero budget stops the run instead of turning into an unlimited one.
    """
    if not config.is_distributed:
        return None if total <= 0 else total
    if total <= 0:
        return None
    return total // config.world_size


def episode_id(runner_index, episode_count, config):
    """HER episode key. The rank prefix stops cross-rank suffix links."""
    if not config.is_distributed:
        return f"{runner_index}:{episode_count}"
    return f"r{config.rank}:{runner_index}:{episode_count}"


class ProcessGroup:
    """Collective operations used by the farm, with a no-op default.

    Tests inject a fake with the same methods, so the offline suite needs
    neither torch nor a second process.
    """

    def is_primary(self):
        return True

    def barrier(self):
        pass

    def broadcast_state(self, agent):
        pass

    def broadcast_counters(self, steps, last_save_step):
        return steps, last_save_step

    def all_reduce_grads(self, parameters, best=None):
        return best

    def all_reduce_flag(self, value):
        return value

    def broadcast_object(self, value):
        return value

    def average_pair(self, first, second):
        return first, second

    def close(self):
        pass


class TorchProcessGroup(ProcessGroup):
    """gloo-backed collectives, imported lazily to keep torch optional."""

    def __init__(self, config):
        import torch.distributed as dist

        self._dist = dist
        self.config = config
        self._open = False
        dist.init_process_group(
            backend=config.backend,
            rank=config.rank,
            world_size=config.world_size,
        )
        self._open = True

    def _device(self):
        """Device for scalar collectives: the backend decides, not the host."""
        # A process group only exists for a distributed launch; the CPU
        # fallback covers a directly constructed one, where gloo collects.
        return checkpoint.resolve_device("cpu", self.config)

    def is_primary(self):
        return self.config.is_primary

    def barrier(self):
        self._dist.barrier()

    def broadcast_state(self, agent):
        if self.config.is_primary:
            state = {
                "q": agent.q.state_dict(),
                "target": agent.target.state_dict(),
                "optimizer": agent.optimizer.state_dict(),
                "rnd_pred": agent.rnd_pred.state_dict(),
                "rnd_opt": agent.rnd_opt.state_dict(),
                "rnd_target": agent.rnd_target.state_dict(),
                "rnd_mean": agent._rnd_mean,
                "rnd_var": agent._rnd_var,
                "best_score": agent.best_score,
                # Counters decide the step budget and the target-refresh
                # cadence, so a rank that failed to read the checkpoint must
                # adopt rank 0's view instead of running its own (#1513).
                "t_step": agent.t_step,
                "learn_step": agent.learn_step,
            }
        else:
            state = None
        objects = [state]
        self._dist.broadcast_object_list(objects, src=0)
        if self.config.is_primary:
            return
        state = objects[0]
        agent.q.load_state_dict(state["q"])
        agent.target.load_state_dict(state["target"])
        agent.optimizer.load_state_dict(state["optimizer"])
        agent.rnd_pred.load_state_dict(state["rnd_pred"])
        agent.rnd_opt.load_state_dict(state["rnd_opt"])
        agent.rnd_target.load_state_dict(state["rnd_target"])
        agent._rnd_mean = state["rnd_mean"]
        agent._rnd_var = state["rnd_var"]
        agent.best_score = state["best_score"]
        agent.t_step = state["t_step"]
        agent.learn_step = state["learn_step"]

    def broadcast_counters(self, steps, last_save_step):
        """Share the resume counters rank 0 read from the sidecar.

        The sidecar lives beside the weights, which only rank 0 may be able
        to see. A rank that resumes a different budget stops reserving first
        and deadlocks the peer's next collective (#1732).
        """
        if self.config.is_primary:
            state = [int(steps), int(last_save_step)]
        else:
            state = None
        objects = [state]
        self._dist.broadcast_object_list(objects, src=0)
        return tuple(objects[0])

    def all_reduce_grads(self, parameters, best=None):
        import torch

        world = self.config.world_size
        grad_device = None
        for param in parameters:
            grad = param.grad
            missing = grad is None
            if missing:
                # A missing gradient still needs a collective. Skipping it
                # would shift every later all-reduce out of order on this rank.
                grad = torch.zeros_like(param)
            if grad_device is None:
                grad_device = getattr(grad, "device", None)
            self._dist.all_reduce(grad, op=self._dist.ReduceOp.SUM)
            grad.div_(world)
            if missing:
                param.grad = grad
        if best is not None:
            # A CPU scalar is rejected by an nccl reduce and a CUDA one by
            # gloo: follow the gradients, else the backend's device.
            device = grad_device if grad_device is not None else self._device()
            value = torch.tensor([float(best)], dtype=torch.float64, device=device)
            self._dist.all_reduce(value, op=self._dist.ReduceOp.MAX)
            best = float(value[0])
        return best

    def all_reduce_flag(self, value):
        """Sum a small integer across ranks, e.g. a go/no-go vote."""
        import torch

        tensor = torch.tensor([int(value)], dtype=torch.int64, device=self._device())
        self._dist.all_reduce(tensor, op=self._dist.ReduceOp.SUM)
        return int(tensor[0])

    def broadcast_object(self, value):
        """Rank 0's value to every rank, over the same group."""
        objects = [value if self.config.is_primary else None]
        self._dist.broadcast_object_list(objects, src=0)
        return objects[0]

    def average_pair(self, first, second):
        import torch

        values = torch.tensor(
            [float(first), float(second) + float(first) ** 2],
            dtype=torch.float64,
            device=self._device(),
        )
        self._dist.all_reduce(values, op=self._dist.ReduceOp.SUM)
        values /= self.config.world_size
        mean = float(values[0])
        variance = float(values[1]) - mean**2
        return mean, variance

    def close(self):
        if self._open:
            self._dist.destroy_process_group()
            self._open = False


class DistributedContext:
    """Binds rank configuration to the collective backend."""

    def __init__(self, config, process_group=None):
        self.config = config
        self.pg = process_group if process_group is not None else ProcessGroup()
        self._closed = False

    @property
    def should_write_checkpoints(self):
        return self.config.is_primary and self.pg.is_primary()

    def name(self, prefix, index):
        return agent_name(prefix, index, self.config)

    def shared_name(self, prefix):
        return shared_agent_name(prefix, self.config)

    def step_budget(self, total):
        return step_budget(total, self.config)

    def episode_id(self, runner_index, episode_count):
        return episode_id(runner_index, episode_count, self.config)

    def broadcast_model(self, agent):
        if self.config.is_distributed:
            self.pg.broadcast_state(agent)

    def broadcast_counters(self, steps, last_save_step):
        if not self.config.is_distributed:
            return steps, last_save_step
        return self.pg.broadcast_counters(steps, last_save_step)

    def broadcast_launch(self, values):
        """Rank 0's launch digest to every rank, or the local one alone."""
        if not self.config.is_distributed:
            return values
        return tuple(self.pg.broadcast_object(tuple(values)))

    def all_reduce_flag(self, value):
        """Sum a flag across ranks; single-rank runs leave it unchanged."""
        if not self.config.is_distributed:
            return value
        return self.pg.all_reduce_flag(value)

    def sync_q_gradients(self, q_module, best=None):
        if self.config.is_distributed:
            parameters = () if q_module is None else q_module.parameters()
            return self.pg.all_reduce_grads(parameters, best)
        return best

    def reconcile_rnd(self, agent):
        """Average RND running stats across ranks into every local agent."""
        if not self.config.is_distributed:
            return
        checkpoint.reconcile_rnd(agent, self.pg.average_pair)

    def barrier(self):
        self.pg.barrier()

    def close(self):
        # Misalignment closes here and the run's finally closes again; only
        # the first call should reach the process group.
        if self._closed:
            return
        self._closed = True
        self.pg.close()


class StepSync:
    """One collective per reserved farm step, entered in step order.

    The farm reserves a step once per runner loop turn. A successful learn
    contributes its gradient and a skipped step contributes zeros. Both paths
    use the same hook, so a lost connection cannot shift collective order.
    """

    def __init__(self, context):
        self.context = context
        self.steps = 0
        self.collectives = 0

    def reserve(self):
        self.steps += 1

    def sync(self, module, zero=False, best=None):
        """Perform this step's collective. Zero means no learn ran this step."""
        if zero:
            module.zero_grad(set_to_none=True)
        reduced_best = self.context.sync_q_gradients(module, best=best)
        self.collectives += 1
        return reduced_best

    def flush_best(self, best):
        """Reduce a final best as a step, so the shutdown check stays aligned."""
        self.check_aligned()
        self.reserve()
        reduced = self.context.sync_q_gradients(None, best=best)
        self.collectives += 1
        return reduced

    def aligned(self):
        return self.collectives == self.steps

    def agreed(self, can):
        """One all-reduce so every rank makes the same final-collective call.

        A local alignment check is not enough: an aligned rank that enters
        the final best/RND reduces while a peer still holds a reserved step
        blocks forever. Every rank votes once, and only a unanimous go enters.
        """
        total = self.context.all_reduce_flag(1 if can else 0)
        return total == self.context.config.world_size

    def check_aligned(self):
        """Fail fast rather than enter another collective out of order."""
        if not self.aligned():
            # A failed rank cannot rejoin the group; release it at the point
            # of detection so callers that only check alignment clean up too.
            self.context.close()
            raise RuntimeError(
                f"distributed collectives misaligned: {self.collectives} synced "
                f"for {self.steps} reserved steps. A rank or runner failed. "
                f"Restart the full torchrun group before training again."
            )


def build_context(config=None, process_group=None):
    """Create a context. Only an enabled multi-rank config opens torch."""
    if config is None:
        config = DistributedConfig()
    if process_group is not None:
        return DistributedContext(config, process_group)
    if config.is_distributed:
        return DistributedContext(config, TorchProcessGroup(config))
    return DistributedContext(config)

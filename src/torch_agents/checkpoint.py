"""One owner for checkpoint bytes, the farm sidecar and device choice.

The torch agent hands over its live state; this module decides what a save
contains, what a resume accepts, where the farm's step counters persist and
which device tensors live on. Farm, distributed and eval cross this one
interface, so the schema, the sidecar staleness window and the RND restore
chain cannot drift apart between call sites.

Torch and the ml/ helpers are imported inside the functions that need them:
distributed.py imports this module on machines without torch.
"""

import copy
import errno
import json
import math
import os
import threading
import time

# The torch agent's own names. They must not match the linear trainers'
# (ml_client and ml_botfarm use ml_weights.json / ml_best.json): each
# loader refuses the other format and the next save overwrites it (#2013).
WEIGHTS_NAME = "ml_torch_weights.pt"
BEST_NAME = "ml_torch_best.pt"
# The pre-split names the torch agent shared with the linear trainers. Read
# once when the new file is absent; every save targets the new name.
LEGACY_WEIGHTS_NAME = "ml_weights.json"
LEGACY_BEST_NAME = "ml_best.json"

# The largest step counter a float holds exactly. Epsilon decay and the RND
# decay horizon divide the counter as a float, so a larger value is no longer
# exact and a far larger one overflows them (#2039).
MAX_COUNTER = 2**53

FARM_WEIGHTS_NAME = "ml_farm_weights.pt"
FARM_BEST_NAME = "ml_farm_best.pt"
SIDECAR_SUFFIX = ".farm.json"

# OSErrors that mean a local file failed, not that the server is down. The
# CLI wrappers print a friendly connection message for everything else.
_LOCAL_IO_ERRNOS = frozenset({errno.ENOSPC, errno.EROFS, errno.EDQUOT, errno.EFBIG})


def is_local_io_error(exc):
    """True when an OSError is a local file failure rather than a connection."""
    if isinstance(
        exc,
        (
            FileNotFoundError,
            PermissionError,
            IsADirectoryError,
            NotADirectoryError,
            FileExistsError,
        ),
    ):
        return True
    return exc.errno in _LOCAL_IO_ERRNOS


def default_weights_path():
    """Where a single agent saves when the caller names no path.

    Beside the server's mutable data files, never inside the installed
    package: a read-only install fails the first save and a pip upgrade
    deletes the weights (#1614).
    """
    from server import DATA_DIR

    return os.path.join(DATA_DIR, WEIGHTS_NAME)


def default_best_path():
    """The single agent's peak snapshot, beside its weights."""
    from server import DATA_DIR

    return os.path.join(DATA_DIR, BEST_NAME)


def default_farm_paths():
    """Farm weights and best snapshot, under the same #1614 policy."""
    from server import DATA_DIR

    return (
        os.path.join(DATA_DIR, FARM_WEIGHTS_NAME),
        os.path.join(DATA_DIR, FARM_BEST_NAME),
    )


def sidecar_path(weights):
    """Farm counters live next to the weights they describe."""
    return str(weights) + SIDECAR_SUFFIX


def _legacy_weights_path(weights):
    """The pre-rename .json file that still holds a .pt checkpoint's state."""
    stem, ext = os.path.splitext(str(weights))
    if ext != ".pt":
        return None
    legacy = stem + ".json"
    return legacy if os.path.exists(legacy) else None


def weights_present(weights):
    """True when a checkpoint exists under its current or legacy name."""
    if not weights:
        return False
    return os.path.exists(weights) or _legacy_weights_path(weights) is not None


def resolve_read_path(path):
    """The file to read for a checkpoint name, including the pre-split name.

    Before the torch agent got its own checkpoint names it wrote the linear
    trainers' ml_weights.json / ml_best.json. When the new file is absent,
    read the old one as a fallback; a load never writes it back (#2013).
    Paths with any other name are returned unchanged.
    """
    if not path or weights_present(path):
        return path
    name = os.path.basename(str(path))
    legacy_name = {
        WEIGHTS_NAME: LEGACY_WEIGHTS_NAME,
        BEST_NAME: LEGACY_BEST_NAME,
    }.get(name)
    if legacy_name is None:
        return path
    legacy = os.path.join(os.path.dirname(str(path)), legacy_name)
    return legacy if os.path.exists(legacy) else path


def resolve_device(override=None, config=None):
    """The one answer for where tensors live, as a torch device string.

    A distributed launch follows the collective backend: gloo reduces only
    CPU tensors and nccl only CUDA ones, so the model must train where its
    gradients can be reduced, on the rank's own GPU under torchrun. A plain
    launch honors an explicit override, then cuda-if-available.
    """
    if config is not None and config.is_distributed:
        if config.backend == "nccl":
            return f"cuda:{config.local_rank}"
        return "cpu"
    if override:
        return str(override)
    try:
        import torch
    except ImportError:
        # No tensor library, so no accelerator can be in play.
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _payload(agent):
    from ml_env import N_ACTIONS, OBS_SIZE
    from root_paths import asset_root
    from versioning import CHECKPOINT_FORMAT_VERSION, checkpoint_version

    return {
        "q_state_dict": agent.q.state_dict(),
        "target_state_dict": agent.target.state_dict(),
        "optimizer_state_dict": agent.optimizer.state_dict(),
        "rnd_pred_state_dict": agent.rnd_pred.state_dict(),
        "rnd_target_state_dict": agent.rnd_target.state_dict(),
        "rnd_opt_state_dict": agent.rnd_opt.state_dict(),
        "rnd_mean": agent._rnd_mean,
        "rnd_var": agent._rnd_var,
        "epsilon": agent._epsilon(),
        # #2522: the schedule defines the exploration policy these weights
        # were trained under, so a resume under different --steps keeps it.
        "epsilon_start": float(agent.epsilon_start),
        "epsilon_end": float(agent.epsilon_end),
        "epsilon_decay_steps": int(agent.epsilon_decay_steps),
        "training_steps": agent.t_step,
        "learn_step": agent.learn_step,
        "best_score": agent.best_score,
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "obs_size": OBS_SIZE,
        "n_actions": N_ACTIONS,
        "policy_input_size": agent.policy_input_size,
        "her": bool(agent.her),
        "version": checkpoint_version(OBS_SIZE, N_ACTIONS, root=str(asset_root())),
        # #416b provenance: the conditioning is part of the objective these
        # weights were fit under, so it travels with the weights. Per-batch
        # statistics deliberately stay out.
        "td_norm": bool(agent.td_norm),
        "td_clip": float(agent.td_clip),
        "noop_penalty": float(agent.noop_penalty),
    }


def _replace_with_retry(src, dst, attempts=10, delay=0.2):
    """os.replace, waiting out a reader that holds the destination open.

    On Windows the rename needs delete access on the destination, so a
    reader (the conductor's checkpoint watcher, eval, a dashboard) makes it
    raise PermissionError for as long as its handle lives (#2017). The
    destination stays intact until the rename lands, so retrying is safe.
    """
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            # A directory destination or a missing parent never clears up by
            # waiting; only an existing file can be released by its reader.
            if attempt + 1 >= attempts or not os.path.isfile(dst):
                raise
            time.sleep(delay)


def save(agent, path=None):
    """Write the agent's full checkpoint atomically."""
    if path is None:
        path = default_weights_path()
    import torch

    # One temp name per writer: overlapping saves (the batch loop's four
    # workers, the farm's checkpoint thread) would otherwise interleave their
    # bytes in one file and leave a corrupt checkpoint behind the rename.
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        torch.save(_payload(agent), tmp)
        # A crash can make the rename durable while the file data is not, so
        # the contents reach the disk before the live path is replaced (#1797).
        with open(tmp, "rb+") as handle:
            os.fsync(handle.fileno())
        _replace_with_retry(tmp, path)
    except BaseException:
        # The serialize step can fail too (a full disk, a bad tensor), and a
        # partial .tmp beside the weights is exactly what recovery must not
        # find. BaseException includes interrupts; the bare raise re-raises.
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    print(f"Weights saved to {path} (epsilon={agent._epsilon():.3f})")


def _snapshot(agent):
    """Live fields a failed load must put back exactly (#990)."""
    return {
        "q": copy.deepcopy(agent.q.state_dict()),
        "target": copy.deepcopy(agent.target.state_dict()),
        "optimizer": copy.deepcopy(agent.optimizer.state_dict()),
        "rnd_pred": copy.deepcopy(agent.rnd_pred.state_dict()),
        "rnd_target": copy.deepcopy(agent.rnd_target.state_dict()),
        "rnd_opt": copy.deepcopy(agent.rnd_opt.state_dict()),
        "rnd_mean": agent._rnd_mean,
        "rnd_var": agent._rnd_var,
        "ckpt_version": agent.ckpt_version,
        "epsilon_start": agent.epsilon_start,
        "epsilon_end": agent.epsilon_end,
        "epsilon_decay_steps": agent.epsilon_decay_steps,
        "t_step": agent.t_step,
        "learn_step": agent.learn_step,
        "best_score": agent.best_score,
    }


def _restore(agent, snapshot):
    # These state dicts came from the live modules, so restoring cannot
    # fail on a shape mismatch the way the checkpoint itself can.
    agent.q.load_state_dict(snapshot["q"])
    agent.target.load_state_dict(snapshot["target"])
    agent.optimizer.load_state_dict(snapshot["optimizer"])
    agent.rnd_pred.load_state_dict(snapshot["rnd_pred"])
    agent.rnd_target.load_state_dict(snapshot["rnd_target"])
    agent.rnd_opt.load_state_dict(snapshot["rnd_opt"])
    agent._rnd_mean = snapshot["rnd_mean"]
    agent._rnd_var = snapshot["rnd_var"]
    agent.ckpt_version = snapshot["ckpt_version"]
    agent.epsilon_start = snapshot["epsilon_start"]
    agent.epsilon_end = snapshot["epsilon_end"]
    agent.epsilon_decay_steps = snapshot["epsilon_decay_steps"]
    agent.t_step = snapshot["t_step"]
    agent.learn_step = snapshot["learn_step"]
    agent.best_score = snapshot["best_score"]


def _usable_saved_value(saved, live):
    """Whether a saved hyperparameter has the shape the live one needs.

    A scalar where Adam unpacks a pair (``betas=0.9``) raises on the first
    update, and a string where it divides (``lr="0.001"``) is no better. The
    live group's own value says which shape is usable (#2036, #2136). A
    non-finite number or a value of another type poisons the first update
    even when the shape matches (#2224).
    """
    if saved is None:
        return False
    if isinstance(live, (tuple, list)):
        return (
            isinstance(saved, (tuple, list))
            and len(saved) == len(live)
            and all(
                _usable_saved_value(value, default)
                for value, default in zip(saved, live, strict=True)
            )
        )
    if isinstance(live, bool):
        return isinstance(saved, bool)
    if isinstance(live, (int, float)):
        if not isinstance(saved, (int, float)) or isinstance(saved, bool):
            return False
        try:
            return math.isfinite(saved)
        except OverflowError:
            # An int too large for a float is not usable optimizer math.
            return False
    if isinstance(live, str):
        return isinstance(saved, str)
    if live is None:
        # An option the live optimizer leaves unset takes nothing else.
        return False
    return True


def _usable_param_state(entry, param):
    """Whether a saved per-parameter optimizer entry can serve the live param.

    A None or wrong-shaped moment crashes the first update, and a NaN one
    silently makes every weight non-finite, while ``load`` reports success
    (#2179). The entry is kept only when every tensor matches the parameter
    and is finite, and the step is a usable scalar.
    """
    if not isinstance(entry, dict):
        return False
    if not {"step", "exp_avg", "exp_avg_sq"} <= entry.keys():
        return False
    import torch

    for key, value in entry.items():
        if key == "step":
            if torch.is_tensor(value):
                if (
                    value.numel() != 1
                    or not bool(torch.isfinite(value).all())
                    or bool((value < 0).any())
                ):
                    return False
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if not math.isfinite(value) or value < 0:
                    return False
            else:
                return False
        elif torch.is_tensor(value):
            if value.shape != param.shape:
                return False
            if not bool(torch.isfinite(value).all()):
                return False
            # A squared-gradient accumulator is never negative; a negative
            # one turns the weights non-finite on the first update.
            if key in ("exp_avg_sq", "max_exp_avg_sq") and not bool((value >= 0).all()):
                return False
        else:
            return False
    return True


def _reconcile_optimizer_state(optimizer, state):
    """Fill keys a saved param group omits or leaves unusable.

    ``Optimizer.load_state_dict`` replaces each saved group wholesale and
    only re-points ``params``, so a group saved without e.g. ``lr``, or with
    ``lr=None``, leaves Adam.step() reading None and crashing on the first
    update after a load that looked successful (#1980, #2036). Missing keys
    and values whose type or shape cannot serve the live one, including a
    None inside a tuple such as ``betas``, take the live value (#2136). A
    tuple ``param_groups`` is reconciled as a list.
    """
    if not isinstance(state, dict):
        return state
    groups = state.get("param_groups")
    if isinstance(groups, tuple):
        groups = state["param_groups"] = list(groups)
    if not isinstance(groups, list):
        return state
    live = optimizer.param_groups
    for index, group in enumerate(groups):
        if index >= len(live) or not isinstance(group, dict):
            continue
        for key, value in live[index].items():
            if key == "params":
                continue
            if not _usable_saved_value(group.get(key), value):
                group[key] = value
    # load_state_dict re-points params positionally, so the saved ids map to
    # the live params in group order. A per-parameter entry that cannot serve
    # its param is dropped whole: a partial entry (exp_avg without step, say)
    # crashes the first update instead of being re-initialized.
    saved_params = state.get("state")
    if isinstance(saved_params, dict):
        live_by_saved_id = {}
        for saved_group, live_group in zip(groups, live, strict=False):
            if not isinstance(saved_group, dict):
                continue
            ids = saved_group.get("params")
            if not isinstance(ids, (list, tuple)):
                continue
            for saved_id, param in zip(
                ids, live_group.get("params") or (), strict=False
            ):
                live_by_saved_id[saved_id] = param
        for key in list(saved_params):
            param = live_by_saved_id.get(key)
            if param is None or not _usable_param_state(saved_params[key], param):
                del saved_params[key]
    return state


def _load_rnd(agent, ckpt, path):
    """Reconcile the RND group as one unit.

    The predictor, its Adam state and the running stats only mean anything
    against the frozen target they were fit to. Load the target first, and
    when it is absent or mismatched keep the whole RND state fresh instead of
    pairing an old predictor with a new target (#1420). A failed
    load_state_dict has already copied the matching tensors, so each attempt
    restores its snapshot before giving up.
    """
    rnd_target_ok = False
    target_before = copy.deepcopy(agent.rnd_target.state_dict())
    if "rnd_target_state_dict" in ckpt:
        try:
            agent.rnd_target.load_state_dict(ckpt["rnd_target_state_dict"])
            rnd_target_ok = True
        except (RuntimeError, AttributeError, TypeError) as e:
            agent.rnd_target.load_state_dict(target_before)
            print(f"rnd_target_state_dict unusable, starting fresh: {e}")
    else:
        print(
            f"Checkpoint {path} predates RND target state; the fresh "
            f"target defines a new novelty feature space."
        )
    rnd_pred_ok = False
    pred_before = copy.deepcopy(agent.rnd_pred.state_dict())
    if rnd_target_ok and "rnd_pred_state_dict" in ckpt:
        try:
            agent.rnd_pred.load_state_dict(ckpt["rnd_pred_state_dict"])
            rnd_pred_ok = True
        except (RuntimeError, AttributeError, TypeError) as e:
            agent.rnd_pred.load_state_dict(pred_before)
            print(f"rnd_pred_state_dict unusable, starting fresh: {e}")
    if not rnd_pred_ok:
        # The target was adopted above, but the predictor that pairs with it
        # was not: keeping the file's target against the live predictor is a
        # matched-shape, mismatched feature space (#2038).
        agent.rnd_target.load_state_dict(target_before)
    if rnd_pred_ok and "rnd_opt_state_dict" in ckpt:
        # The optimizer state carries its own lr; keep the user's --rnd-lr
        # from being discarded without a word (#1908).
        requested_lr = agent.rnd_opt.param_groups[0].get("lr")
        try:
            agent.rnd_opt.load_state_dict(
                _reconcile_optimizer_state(agent.rnd_opt, ckpt["rnd_opt_state_dict"])
            )
        except (RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            pass
        else:
            loaded_lr = agent.rnd_opt.param_groups[0].get("lr")
            if requested_lr is not None and loaded_lr != requested_lr:
                print(
                    f"Checkpoint {path} restored rnd lr={loaded_lr}, "
                    f"overriding the requested {requested_lr}."
                )
    if rnd_pred_ok:
        try:
            mean = float(ckpt.get("rnd_mean", 0.0))
            var = float(ckpt.get("rnd_var", 1.0))
        except (TypeError, ValueError, OverflowError) as e:
            print(f"rnd_mean/rnd_var unreadable ({e}); using fresh defaults")
            mean, var = 0.0, 1.0
        # Checkpoints are untrusted input: a non-finite or negative running
        # variance would poison every later bonus (#1790).
        if not (math.isfinite(mean) and math.isfinite(var) and var >= 0.0):
            print(f"RND stats {mean}/{var} unusable; using fresh defaults")
            mean, var = 0.0, 1.0
        agent._rnd_mean = mean
        agent._rnd_var = var
    else:
        # The stats normalize this predictor's error, so a fresh predictor
        # starts from a fresh distribution too.
        agent._rnd_mean = 0.0
        agent._rnd_var = 1.0


def _counter_refusal(ckpt):
    """The first unusable step counter, or None.

    Epsilon and RND decay divide the counter as a float: above MAX_COUNTER
    it stops being exact, and far above it the division overflows, crashing
    every later use and save (#2039). A bool or a fractional float is not a
    step count either; int(True) is 1 and int(2.9) is 2, which would shift
    the decay schedules silently (#2356).
    """
    for key in ("training_steps", "learn_step"):
        raw = ckpt.get(key, 0)
        if isinstance(raw, bool):
            return f"{key}={raw!r} is not an integer"
        if isinstance(raw, str):
            return f"{key}={raw!r} is not an integer"
        if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
            return f"{key}={raw!r} is not an integer"
        try:
            value = int(raw)
        except (TypeError, ValueError, OverflowError, RuntimeError):
            return f"{key}={raw!r} is not an integer"
        if value < 0 or value > MAX_COUNTER:
            return f"{key}={raw!r} is outside 0..{MAX_COUNTER}"
    return None


def _float_field(ckpt, key, path):
    """A numeric metadata field, or None (with a warning) when unusable."""
    raw = ckpt.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool):
        # bool is an int: float(True) is 1.0, but a flag is not a number (#2356).
        print(f"Checkpoint {path} has a non-numeric {key}={raw!r}; ignoring it.")
        return None
    try:
        number = float(raw)
    except (TypeError, ValueError, OverflowError):
        print(f"Checkpoint {path} has a non-numeric {key}={raw!r}; ignoring it.")
        return None
    if not math.isfinite(number):
        print(f"Checkpoint {path} has a non-finite {key}={number}; ignoring it.")
        return None
    return number


def _warn_objective_drift(agent, ckpt, path):
    """Warn when the weights were fit under different conditioning.

    It is not an error, warm-up still moves the objective, but silently
    resuming across the switch is how a pilot concludes normalization
    "does nothing" when the first N steps were spent unlearning the old fit.
    """
    saved_norm = ckpt.get("td_norm")
    if saved_norm is None:
        if agent.td_norm:
            print(
                f"Checkpoint {path} predates td_norm provenance; it was "
                f"fit unconditioned, this run uses td_norm=True."
            )
    else:
        try:
            saved_norm_flag = bool(saved_norm)
        except (RuntimeError, ValueError, TypeError):
            # A multi-element tensor is not a flag; ignore the field.
            print(f"Checkpoint {path} has an unreadable td_norm; ignoring it.")
        else:
            if saved_norm_flag != bool(agent.td_norm):
                print(
                    f"Checkpoint {path} was saved with td_norm={saved_norm_flag} "
                    f"but this run uses td_norm={bool(agent.td_norm)}; the loaded "
                    f"weights were fit under a different TD conditioning."
                )
    saved_clip = _float_field(ckpt, "td_clip", path)
    if saved_clip is not None and saved_clip != float(agent.td_clip) and agent.td_norm:
        print(
            f"Checkpoint {path} used td_clip={saved_clip}, this run "
            f"uses {agent.td_clip}."
        )
    saved_noop = _float_field(ckpt, "noop_penalty", path)
    if ckpt.get("noop_penalty") is None:
        if agent.noop_penalty:
            print(
                f"Checkpoint {path} predates noop penalty provenance; it "
                f"was fit unpenalized, this run uses "
                f"noop_penalty={agent.noop_penalty}."
            )
    elif saved_noop is not None and saved_noop != float(agent.noop_penalty):
        print(
            f"Checkpoint {path} was saved with "
            f"noop_penalty={saved_noop}, this run uses "
            f"{agent.noop_penalty}; the loaded weights were fit under a "
            f"different TD target."
        )


def _dim_int(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(number) or number != int(number):
        return None
    return int(number)


def _load_epsilon_schedule(agent, ckpt, path):
    """Restore the saved exploration schedule, or hold the scalar epsilon.

    Checkpoints written before #2522 carry no schedule fields; resuming them
    at their stored epsilon keeps the old exploration rate instead of silently
    adopting the live run's --steps horizon.
    """
    keys = ("epsilon_start", "epsilon_end", "epsilon_decay_steps")
    if all(ckpt.get(key) is None for key in keys):
        saved_epsilon = _float_field(ckpt, "epsilon", path)
        if saved_epsilon is not None and 0.0 <= saved_epsilon <= 1.0:
            agent.epsilon_start = saved_epsilon
            agent.epsilon_end = saved_epsilon
            agent.epsilon_decay_steps = 1
        elif saved_epsilon is not None:
            print(
                f"Checkpoint {path} has an out-of-range epsilon={saved_epsilon}; "
                "ignoring it."
            )
        return
    start = _float_field(ckpt, "epsilon_start", path)
    end = _float_field(ckpt, "epsilon_end", path)
    decay = _dim_int(ckpt.get("epsilon_decay_steps"))
    if (
        start is None
        or end is None
        or decay is None
        or not 1 <= decay <= MAX_COUNTER
        or not (0.0 <= start <= 1.0 and 0.0 <= end <= start)
    ):
        bad = tuple(ckpt.get(key) for key in keys)
        print(
            f"Checkpoint {path} has an unusable epsilon schedule {bad!r}; "
            "using stored epsilon."
        )
        saved_epsilon = _float_field(ckpt, "epsilon", path)
        if saved_epsilon is not None and 0.0 <= saved_epsilon <= 1.0:
            agent.epsilon_start = saved_epsilon
            agent.epsilon_end = saved_epsilon
            agent.epsilon_decay_steps = 1
        return
    agent.epsilon_start = start
    agent.epsilon_end = end
    agent.epsilon_decay_steps = decay


# The checkpoint contract a resume checks: the fields _refusal() names.
# Two agents can share agent_type "torch" and still disagree on these.
FORMAT_METADATA_KEYS = (
    "format_version",
    "obs_size",
    "n_actions",
    "policy_input_size",
    "her",
    "td_norm",
    "td_clip",
    "noop_penalty",
)


def read_format_metadata(path):
    """The format contract of a checkpoint, or None when it cannot be read.

    PBT overwrites one agent's checkpoint with another's. Comparing these
    fields first keeps a winner the loser's plugin would refuse from
    replacing the loser's own weights (#2052).
    """
    try:
        import torch

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # No torch, or bytes that are not a torch checkpoint: the format is
        # unknown, so the caller keeps the old copy path.
        return None
    if not isinstance(ckpt, dict):
        return None
    return {key: ckpt.get(key) for key in FORMAT_METADATA_KEYS}


def _refusal(agent, ckpt):
    """The first named reason this checkpoint cannot resume the agent.

    Every reason names the field it is about (format_version, obs_size,
    n_actions, policy_input_size, her or a step counter), so a log line
    identifies the contract that was broken. A payload without a
    format_version is format 1.
    """
    from gcrl import checkpoint_refusal
    from ml_env import N_ACTIONS, OBS_SIZE
    from versioning import CHECKPOINT_FORMAT_VERSION

    saved_format = ckpt.get("format_version", 1)
    if _dim_int(saved_format) != CHECKPOINT_FORMAT_VERSION:
        return (
            f"format_version={saved_format!r} but this build reads "
            f"{CHECKPOINT_FORMAT_VERSION}"
        )
    saved_obs = ckpt.get("obs_size")
    if saved_obs is not None and _dim_int(saved_obs) != OBS_SIZE:
        return f"obs_size={saved_obs!r} but this build has {OBS_SIZE}"
    saved_actions = ckpt.get("n_actions")
    if saved_actions is not None and _dim_int(saved_actions) != N_ACTIONS:
        return f"n_actions={saved_actions!r} but this build has {N_ACTIONS}"
    counter = _counter_refusal(ckpt)
    if counter:
        return counter
    refusal = checkpoint_refusal(ckpt, agent.her)
    if refusal:
        return refusal
    saved_width = _dim_int(ckpt.get("policy_input_size"))
    if not agent.her and saved_width is not None and saved_width > OBS_SIZE:
        return (
            f"policy_input_size={saved_width} was saved for goal-conditioned "
            f"input, this run has her=False and width {OBS_SIZE}"
        )
    return None


def load(agent, path=None):
    """Resume the agent from a checkpoint.

    Returns False, with the agent unchanged, when the file is missing,
    refuses this policy shape, or cannot be read. Every applied field is
    reconciled here so a partial checkpoint cannot leave a half-resumed
    agent (#990).
    """
    if path is None:
        path = default_weights_path()
    path = resolve_read_path(path)
    if not weights_present(path):
        print(f"No weights file at {path}, starting fresh.")
        return False
    if not os.path.exists(path):
        path = _legacy_weights_path(path)
    import torch
    from ml_env import N_ACTIONS, OBS_SIZE
    from versioning import epsilon_schedule_notes, version_notes

    snapshot = _snapshot(agent)
    live_schedule = {
        "epsilon_start": agent.epsilon_start,
        "epsilon_end": agent.epsilon_end,
        "epsilon_decay_steps": agent.epsilon_decay_steps,
    }
    try:
        ckpt = torch.load(path, map_location=agent.device, weights_only=True)
        refusal = _refusal(agent, ckpt)
        if refusal:
            print(f"Refusing checkpoint {path}: {refusal}; starting fresh.")
            return False
        agent.q.load_state_dict(ckpt["q_state_dict"])
        if "target_state_dict" in ckpt:
            agent.target.load_state_dict(ckpt["target_state_dict"])
        else:
            agent.target.load_state_dict(agent.q.state_dict())
        if "optimizer_state_dict" in ckpt:
            agent.optimizer.load_state_dict(
                _reconcile_optimizer_state(
                    agent.optimizer, ckpt["optimizer_state_dict"]
                )
            )
        _load_rnd(agent, ckpt, path)
        agent.ckpt_version = ckpt.get("version")
        notes = version_notes(agent.ckpt_version, OBS_SIZE, N_ACTIONS)
        notes += epsilon_schedule_notes(ckpt, live_schedule)
        if notes:
            print(f"Checkpoint {path} version notes: " + "; ".join(notes))
        _load_epsilon_schedule(agent, ckpt, path)
        agent.t_step = int(ckpt.get("training_steps", 0))
        agent.learn_step = int(ckpt.get("learn_step", 0))
        raw_best = ckpt.get("best_score")
        if raw_best is not None:
            try:
                saved_best = float(raw_best)
            except (TypeError, ValueError, OverflowError):
                saved_best = None
            # nan never compares greater and inf can never be beaten, so
            # either one would stop the best file from ever being written
            # again (#1946). -inf is the documented "no peak" value.
            if saved_best is not None and (
                math.isfinite(saved_best) or saved_best == float("-inf")
            ):
                agent.best_score = saved_best
            else:
                print(
                    f"Checkpoint {path} has an unusable "
                    f"best_score={raw_best!r}; ignoring it."
                )
        _warn_objective_drift(agent, ckpt, path)
    except Exception as e:
        # Checkpoint bytes are untrusted: a shape mismatch, a truncated
        # file, or plain garbage can surface as any number of exception
        # types across torch versions. Restore every live field first: a
        # failed load must not leave the agent half-resumed (#990).
        _restore(agent, snapshot)
        print(
            f"Weights at {path} don't match current obs/action size "
            f"(OBS_SIZE={OBS_SIZE}, N_ACTIONS={N_ACTIONS}), starting fresh: {e}"
        )
        return False
    print(f"Weights loaded from {path}")
    return True


def read_best_score(path, agent=None):
    """The peak a checkpoint records, or -inf when it cannot be read.

    The best file is written on every new peak while the primary waits for
    its next save, so a crash in between leaves the primary's best_score
    behind the best file. Resume seeds the running peak from both, and a
    later worse score must not overwrite the true peak (#1512).

    With an agent, a best file that refuses this policy shape is ignored:
    a leftover from another run must not pin the peak forever.
    """
    path = resolve_read_path(path)
    if not weights_present(path):
        return float("-inf")
    if not os.path.exists(path):
        path = _legacy_weights_path(path)
    import torch

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if agent is not None and _refusal(agent, ckpt):
            return float("-inf")
        value = ckpt.get("best_score")
        if value is None:
            return float("-inf")
        value = float(value)
        # The best file is untrusted too: inf would pin the peak forever and
        # nan would poison every later comparison (#1946).
        return value if math.isfinite(value) else float("-inf")
    except Exception:
        # Same untrusted bytes as load(): a truncated or foreign file only
        # means there is no peak to adopt.
        return float("-inf")


def resume(agent, weights, best_weights=None):
    """Load the farm's weights, falling back to the best file.

    Returns (loaded, from_best). The best file is only a fallback, so a
    fresh primary is never masked by an older peak. Its recorded peak still
    counts when the primary loads: the primary may predate the best save.
    """
    weights = resolve_read_path(weights)
    best_weights = resolve_read_path(best_weights)
    if load(agent, weights):
        agent.best_score = max(agent.best_score, read_best_score(best_weights, agent))
        return True, False
    if best_weights and weights_present(best_weights) and load(agent, best_weights):
        return True, True
    return False, False


def read_farm_state(weights, model_steps, window):
    """Resume the farm's lifetime counters from the sidecar, or None.

    Persisted counters survive restarts: --steps is a lifetime total, so
    resume continues the count instead of restarting it. The sidecar can
    outlive the weights it described, so one that names another model step is
    stale. A sidecar from this model may lead it by any number of reserved
    attempts: in-flight steps plus steps lost to a dropped connection never
    advance t_step. Legacy sidecars without a model step keep the old window
    rule, where a lead past the window means the model's own lifetime is the
    only honest count and the stale save mark would suppress the next
    checkpoint.
    """
    try:
        paths = [sidecar_path(weights)]
        legacy = _legacy_weights_path(weights)
        if legacy is not None:
            paths.append(sidecar_path(legacy))
        state = None
        for path in paths:
            try:
                with open(path) as f:
                    state = json.load(f)
                break
            except OSError:
                continue
        if state is None:
            return None
        if not isinstance(state, dict):
            raise TypeError("sidecar root must be an object")
        saved = int(state.get("steps", 0))
        saved_model = state.get("model_steps")
        if saved_model is not None:
            # The sidecar names the model it was saved with. A match means
            # the lead is reserved attempts (in flight plus lost connections,
            # which never advance t_step), however large; a different model
            # makes it stale (#1734).
            if int(saved_model) == int(model_steps) and saved >= int(model_steps):
                return saved, int(state.get("last_save_step", -1))
            return None
        # A zero window is zero tolerance (an exact match), not one step.
        if 0 <= saved - int(model_steps) <= max(0, int(window)):
            return saved, int(state.get("last_save_step", -1))
    except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
        pass
    return None


def write_farm_state(weights, steps, model_steps=None):
    """Persist the counters the saved weights describe, ignoring a full disk."""
    payload = {"steps": steps, "last_save_step": steps}
    if model_steps is not None:
        payload["model_steps"] = int(model_steps)
    path = sidecar_path(weights)
    # One temp name per writer: two overlapping checkpoint calls would
    # otherwise interleave their bytes in one file (#1909).
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        # Truncating the sidecar in place would destroy the last good counters
        # when the write fails, so the new payload lands through a rename.
        with open(tmp, "w") as f:
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass


def reconcile_rnd(agent, average_pair):
    """Average RND running stats across ranks into every local agent."""
    mean, var = average_pair(agent._rnd_mean, agent._rnd_var)
    agent._rnd_mean = mean
    # E[x^2] - mean^2 can round below zero; a negative variance would be
    # persisted and then rejected on the next load (#1790).
    agent._rnd_var = max(0.0, var)

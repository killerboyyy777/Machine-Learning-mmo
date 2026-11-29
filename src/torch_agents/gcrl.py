"""Goal-conditioned Q learning helpers (#39).

The goal stays trainer-side. TextMMOEnv keeps its observation and action
spaces; the policy input is the flattened observation concatenated with a
goal vector built here. Achieved goals come from ``info["reward_vector"]``
and desired goals from this module's sampler, which excludes novelty because
the env never reports a novelty flow.

Sparse reward rule: an axis has a target when its desired weight is
positive. The achieved value is the running sum of that axis's reward
vector flow within the episode. The step pays 1.0 when every targeted axis
has reached ``threshold * desired[axis]`` and 0.0 otherwise. An axis with
no target is ignored, and a goal with no targeted axis pays 0.0.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))

from ml_env import GOAL_AXES, OBS_SIZE  # noqa: E402

GOAL_DIM = len(GOAL_AXES)
GOAL_THRESHOLD = 1.0
POLICY_INPUT_KEY = "policy_input_size"
NOVELTY_AXIS = "novelty"
USABLE_AXES = tuple(axis for axis in GOAL_AXES if axis != NOVELTY_AXIS)


def sample_goal(rng=None):
    """Dirichlet weights over the achievable axes, novelty pinned to 0.0.

    The env reports no novelty flow, so a novelty target can never be met.
    Sampling only the usable axes keeps sparse rewards reachable while the
    goal keeps all seven keys for the widened policy input.
    """
    r = rng or random
    draws = [r.gammavariate(1.0, 1.0) for _ in USABLE_AXES]
    total = sum(draws) or 1.0
    weights = dict(zip(USABLE_AXES, (draw / total for draw in draws)))
    return {"w_" + axis: float(weights.get(axis, 0.0)) for axis in GOAL_AXES}


def goal_vector(goal):
    """Goal dict ``{"w_<axis>": weight}`` to a fixed-order float list.

    Novelty is forced to zero even when a registry or PBT goal carries a
    weight for it: the env reports no novelty flow, so such a target is
    unreachable.
    """
    return [
        float((goal or {}).get("w_" + axis, 0.0)) if axis != NOVELTY_AXIS else 0.0
        for axis in GOAL_AXES
    ]


def flows_vector(vector):
    """``info["reward_vector"]`` to a fixed-order float list."""
    return [float((vector or {}).get(axis, 0.0)) for axis in GOAL_AXES]


def add_vectors(left, right):
    return [float(a) + float(b) for a, b in zip(left, right)]


def sparse_reward(achieved, desired, threshold=GOAL_THRESHOLD):
    """1.0 when every targeted axis meets its threshold, else 0.0.

    An axis is targeted when ``desired[axis] > 0``. Axes without a target
    are ignored so a sparse goal can commit to a subset of the reward axes.
    """
    targeted = [float(d) for d in desired if float(d) > 0.0]
    if not targeted:
        return 0.0
    for got, want in zip(achieved, desired):
        if float(want) > 0.0 and float(got) < threshold * float(want):
            return 0.0
    return 1.0


def policy_input_size(her=False):
    """Width of the network input: obs alone, or obs plus the goal."""
    return OBS_SIZE + (GOAL_DIM if her else 0)


def her_relabel(transition, achieved=None):
    """Copy a transition with the desired goal replaced by an achieved one.

    A failed episode's achieved goal is a goal the agent did reach, so the
    same trajectory can supervise success without another env step. The
    original transition is left untouched for the replay buffer.
    """
    out = dict(transition)
    out["goal"] = list(
        achieved if achieved is not None else transition.get("next_achieved", [])
    )
    out["reward"] = sparse_reward(out.get("next_achieved", []), out["goal"])
    out["relabeled"] = True
    return out


def checkpoint_refusal(checkpoint, her=False):
    """Reason a checkpoint cannot be loaded, or None when it can.

    Enabling her widens the network input, so weights saved by a plain run
    carry a first linear layer of the old shape and cannot be resumed.
    """
    if not her:
        return None
    saved = checkpoint.get(POLICY_INPUT_KEY) if checkpoint else None
    if saved is None:
        return (
            f"checkpoint has no {POLICY_INPUT_KEY} metadata; it was saved "
            f"without goal-conditioned input and cannot be resumed with her=True"
        )
    if int(saved) != policy_input_size(True):
        return (
            f"checkpoint {POLICY_INPUT_KEY}={int(saved)} but this run needs "
            f"{policy_input_size(True)} with her=True"
        )
    return None


def has_positive_goal(vector):
    """True when at least one axis carries a usable target."""
    return any(float(value) > 0.0 for value in vector or [])


def her_candidates(batch, transition):
    """Later, non-terminal transitions from the same episode.

    A goal reached after the transition is the only honest hindsight goal:
    an earlier step has not reached it yet, and a terminal step cannot lead
    anywhere. Replay batches mix episodes, so identity filters first.
    """
    episode = transition.get("episode")
    step = transition.get("step", -1)
    return [
        t
        for t in batch
        if t.get("episode") == episode
        and not t.get("done", False)
        and t.get("step", -1) > step
        and t.get("next_achieved")
    ]


def sample_her_goal(candidates, rng=None):
    """Pick one achieved goal from a list of eligible transitions."""
    goals = [t["next_achieved"] for t in candidates if t.get("next_achieved")]
    if not goals:
        return None
    r = rng or random
    return list(r.choice(goals))

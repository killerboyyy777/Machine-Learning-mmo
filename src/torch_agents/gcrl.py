"""Goal-conditioned Q learning helpers (#39).

The goal stays trainer-side. TextMMOEnv keeps its observation and action
spaces; the policy input is the flattened observation concatenated with a
goal vector built here. Achieved goals come from ``info["reward_vector"]``
and desired goals from this module's sampler, which excludes novelty because
the env reports no novelty flow and excludes social unless group play opts in.

Sparse reward rule: an axis has a target when its desired weight is
positive. The achieved value is the running sum of that axis's reward
vector flow within the episode. The step pays 1.0 when every targeted axis
has reached ``threshold * desired[axis]`` and 0.0 otherwise. An axis with
no target is ignored, and a goal with no targeted axis pays 0.0.
"""

import bisect
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))

from ml_env import GOAL_AXES, OBS_SIZE  # noqa: E402

GOAL_DIM = len(GOAL_AXES)
GOAL_THRESHOLD = 1.0
POLICY_INPUT_KEY = "policy_input_size"
NOVELTY_AXIS = "novelty"
SOCIAL_AXIS = "social"
SOLO_AXES = tuple(axis for axis in GOAL_AXES if axis not in (NOVELTY_AXIS, SOCIAL_AXIS))
GROUP_AXES = tuple(axis for axis in GOAL_AXES if axis != NOVELTY_AXIS)
# A trainer has no second player by default, so social must be opt-in: a
# Dirichlet draw assigns every chosen axis a positive target, and solo runs
# report zero social flow forever.
USABLE_AXES = SOLO_AXES


def sample_goal(rng=None, axes=None):
    """Dirichlet weights over achievable axes, all goal keys present.

    Novelty is never sampled because the env reports no novelty flow. Social
    is left at zero unless the caller supplies ``GROUP_AXES``: a solo run
    cannot produce that flow, so a positive target would be impossible.
    """
    usable = tuple(axes) if axes is not None else USABLE_AXES
    r = rng or random
    draws = [r.gammavariate(1.0, 1.0) for _ in usable]
    total = sum(draws) or 1.0
    weights = dict(zip(usable, (draw / total for draw in draws), strict=False))
    return {"w_" + axis: float(weights.get(axis, 0.0)) for axis in GOAL_AXES}


def goal_for_seed(seed, axes=None):
    """Goal dict derived only from a seed, for paired evaluation.

    Paired runs call this before either policy acts, so load order cannot
    give the champion and baseline different goal-conditioned inputs.
    """
    return sample_goal(rng=random.Random(seed), axes=axes)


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


def normalize_goal(vector):
    """Raw achieved flows on the scale of sampled goal weights.

    Sampled goals are Dirichlet weights, so each axis is at most 1 and the
    vector sums to 1. Achieved flows are running reward sums that can reach
    hundreds, and both feed the same policy input. Dividing by the positive
    total puts relabeled goals in the sampled space. Negative flow cannot be
    a reachable target and floors at zero.
    """
    values = [max(0.0, float(v)) for v in vector or []]
    total = sum(values)
    if total <= 0.0:
        return [0.0] * len(values)
    return [v / total for v in values]


def flows_vector(vector):
    """``info["reward_vector"]`` to a fixed-order float list."""
    return [float((vector or {}).get(axis, 0.0)) for axis in GOAL_AXES]


def add_vectors(left, right):
    return [float(a) + float(b) for a, b in zip(left, right, strict=False)]


def sparse_reward(achieved, desired, threshold=GOAL_THRESHOLD):
    """1.0 when every targeted axis meets its threshold, else 0.0.

    An axis is targeted when ``desired[axis] > 0``. Axes without a target
    are ignored so a sparse goal can commit to a subset of the reward axes.
    """
    targeted = [float(d) for d in desired if float(d) > 0.0]
    if not targeted:
        return 0.0
    for got, want in zip(achieved, desired, strict=False):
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
    original transition is left untouched for the replay buffer. The policy
    sees the normalized goal while the reward still compares raw flows, so
    hindsight credit keeps its original meaning.
    """
    out = dict(transition)
    raw_goal = list(
        achieved if achieved is not None else transition.get("next_achieved", [])
    )
    out["goal"] = normalize_goal(raw_goal)
    out["achieved_goal"] = raw_goal
    out["reward"] = sparse_reward(out.get("next_achieved", []), raw_goal)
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
    try:
        width = int(saved)
    except (TypeError, ValueError, OverflowError):
        width = None
    if isinstance(saved, bool) or (
        isinstance(saved, float) and width is not None and saved != width
    ):
        width = None
    if width is None:
        return (
            f"checkpoint {POLICY_INPUT_KEY}={saved!r} is not a whole number; "
            f"this run needs {policy_input_size(True)} with her=True"
        )
    if width != policy_input_size(True):
        return (
            f"checkpoint {POLICY_INPUT_KEY}={width} but this run needs "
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


def sample_her_candidate(candidates, rng=None):
    """Pick one eligible later transition; None when there is no candidate."""
    eligible = [t for t in candidates if t.get("next_achieved")]
    if not eligible:
        return None
    r = rng or random
    return r.choice(eligible)


def sample_her_goal(candidates, rng=None):
    """Pick one achieved goal from a list of eligible transitions."""
    candidate = sample_her_candidate(candidates, rng)
    return list(candidate["next_achieved"]) if candidate is not None else None


def build_episode_index(replay):
    """Index replay by episode for suffix lookups.

    A batch can relabel up to batch_size transitions, so grouping once here
    removes a full replay scan and sort from each lookup (#1150).
    """
    grouped = {}
    for t in replay:
        if t is None:
            continue
        grouped.setdefault(t.get("episode"), []).append(t)
    index = {}
    for episode, items in grouped.items():
        items.sort(key=lambda t: t.get("step", -1))
        index[episode] = ([t.get("step", -1) for t in items], items)
    return index


def her_segment(replay, transition, achieved, index=None):
    """Transitions from ``transition`` through the first one reaching a goal.

    The goal comes from a later transition, so only relabelling that suffix
    gives the step that actually reached the goal a hindsight success reward.
    Replay order is not episode order, so step numbers decide the segment.
    An empty result means no transition in the episode reaches the goal.
    """
    episode = transition.get("episode")
    start = transition.get("step", -1)
    if index is not None:
        entry = index.get(episode)
        steps, items = entry if entry is not None else ([], [])
        later = items[bisect.bisect_right(steps, start) :]
    else:
        later = sorted(
            (
                t
                for t in replay
                if t is not None
                and t.get("episode") == episode
                and t.get("step", -1) > start
            ),
            key=lambda t: t.get("step", -1),
        )
    segment = [transition]
    for candidate in later:
        segment.append(candidate)
        if sparse_reward(candidate.get("next_achieved", []), achieved) == 1.0:
            return segment
    return []

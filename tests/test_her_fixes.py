"""HER goal scale, episode indexing, and noop penalty regressions (#1149-#1151).

Run from the repo root: python tests/test_her_fixes.py
No server or data directory is needed. Torch is required for the learn checks.
"""

import inspect
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "torch_agents"))

import torch  # noqa: E402
from dqn_agent import TorchDQNAgent, _noop_mask  # noqa: E402
from gcrl import (  # noqa: E402
    GOAL_DIM,
    goal_vector,
    her_relabel,
    her_segment,
    normalize_goal,
    sample_goal,
)
from ml_env import N_ACTIONS, OBS_SIZE  # noqa: E402

torch.manual_seed(0)


def test_sampled_and_relabeled_goals_share_scale():
    sampled = goal_vector(sample_goal())
    assert len(sampled) == GOAL_DIM
    assert abs(sum(sampled) - 1.0) < 1e-6
    assert all(0.0 <= v <= 1.0 for v in sampled)

    raw = [0.0] * GOAL_DIM
    raw[0] = 250.0
    raw[1] = 750.0
    transition = {"next_achieved": list(raw), "goal": list(sampled), "reward": 0.0}
    relabeled = her_relabel(transition, raw)
    goal = relabeled["goal"]
    assert len(goal) == GOAL_DIM
    assert abs(sum(goal) - 1.0) < 1e-6
    assert all(0.0 <= v <= 1.0 for v in goal)
    assert relabeled["achieved_goal"] == raw
    assert relabeled["reward"] == 1.0
    assert transition["goal"] == sampled and transition["reward"] == 0.0

    assert normalize_goal([0.0] * GOAL_DIM) == [0.0] * GOAL_DIM
    negative = [-5.0, 3.0] + [0.0] * (GOAL_DIM - 2)
    assert normalize_goal(negative)[0] == 0.0
    assert abs(sum(normalize_goal(negative)) - 1.0) < 1e-6
    print("HER_GOAL_SCALE_OK")


def test_goal_conditioned_learn_with_both_goal_kinds():
    agent = TorchDQNAgent(
        her=True,
        hidden=8,
        replay_size=8,
        batch_size=8,
        rnd_hidden=8,
        rnd_dim=4,
        rnd_lambda=0.0,
    )
    flat = [0.0] * OBS_SIZE
    shifted = [0.1] * OBS_SIZE
    sampled = goal_vector(sample_goal())
    raw = [12.0] + [0.0] * (GOAL_DIM - 1)
    relabeled_goal = normalize_goal(raw)
    for i in range(8):
        agent.store(
            {
                "state": list(flat),
                "action": i % N_ACTIONS,
                "reward": 0.0,
                "next_state": list(shifted if i % 2 else flat),
                "next_mask": [1] * N_ACTIONS,
                "done": False,
                "goal": list(sampled if i % 2 == 0 else relabeled_goal),
                "achieved": [0.0] * GOAL_DIM,
                "next_achieved": list(raw),
                "episode": 1,
                "step": i,
            }
        )
    losses = agent.learn()
    assert all(v is not None for v in losses.values()), losses
    assert all(v == v for v in losses.values() if isinstance(v, float)), losses
    assert agent.policy_input_size == OBS_SIZE + GOAL_DIM
    print("HER_GOAL_LEARN_OK")


def test_episode_index_preserves_relabeling_candidates():
    def row(episode, step, score):
        return {
            "episode": episode,
            "step": step,
            "done": False,
            "next_achieved": [float(score)] + [0.0] * (GOAL_DIM - 1),
        }

    replay = [
        row("a", 3, 3.0),
        row("b", 0, 1.0),
        None,
        row("a", 0, 0.0),
        row("a", 2, 2.0),
        row("a", 1, 1.0),
    ]
    grouped = {}
    for t in replay:
        if t is not None:
            grouped.setdefault(t.get("episode"), []).append(t)
    index = {}
    for episode, items in grouped.items():
        items.sort(key=lambda t: t.get("step", -1))
        index[episode] = ([t.get("step", -1) for t in items], items)
    assert set(index) == {"a", "b"}
    for t in replay:
        if t is None:
            continue
        for goal in (t["next_achieved"], [9.0] + [0.0] * (GOAL_DIM - 1)):
            before = her_segment(replay, t, goal)
            after = her_segment(replay, t, goal, index=index)
            assert after == before, (t, goal, before, after)
    goal = replay[0]["next_achieved"]
    expected = [replay[3], replay[5], replay[4], replay[0]]
    assert her_segment(replay, replay[3], goal, index=index) == expected
    assert her_segment(replay, replay[3], goal) == expected
    print("HER_EPISODE_INDEX_OK")


def test_done_noop_is_not_penalized():
    states = torch.tensor([[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]])
    next_states = torch.tensor([[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]])
    dones = torch.tensor([0.0, 1.0, 0.0])
    mask = _noop_mask(states, next_states, dones)
    assert torch.allclose(mask, torch.tensor([1.0, 0.0, 1.0])), mask

    def probe(done):
        torch.manual_seed(3)
        agent = TorchDQNAgent(
            replay_size=8,
            batch_size=8,
            hidden=8,
            rnd_dim=4,
            rnd_lambda=0.0,
            noop_penalty=1.0,
            td_norm=False,
            alpha=0.2,
            gamma=0.9,
        )
        with torch.no_grad():
            for net in (agent.q, agent.target):
                for param in net.trunk.parameters():
                    param.zero_()
                net.q_head.weight.zero_()
                net.q_head.bias.fill_(10.0)
        state = [0.0] * OBS_SIZE
        state[0] = 1.0
        x = torch.tensor([state], dtype=torch.float32)
        with torch.no_grad():
            action = int(agent.q.get_q(x)[0].argmax())
        for _ in range(8):
            agent.store(
                {
                    "state": list(state),
                    "action": action,
                    "reward": 0.0,
                    "next_state": list(state),
                    "done": done,
                }
            )
        for _ in range(80):
            agent.learn()
        with torch.no_grad():
            return float(agent.q.get_q(x)[0][action])

    live_q = probe(0.0)
    terminal_q = probe(1.0)
    assert live_q < -0.5, live_q
    assert terminal_q > live_q + 0.5, (terminal_q, live_q)
    print("HER_NOOP_DONE_OK")


def test_no_unreachable_post_relabel_guard():
    """Relabelling only appends, so a short-batch guard after it can never
    fire; the warm-up guard belongs before sampling (#1612)."""
    source = inspect.getsource(TorchDQNAgent.learn)
    relabel = source.index("batch = batch + relabeled")
    assert (
        "len(batch) < self.batch_size" not in source[relabel:]
    ), "the post-relabel guard is unreachable"
    print("HER_NO_DEAD_GUARD_OK")


def test_replay_fill_counter_and_episode_index():
    """learn() must not rescan or re-sort the whole buffer per step (#1623):
    store keeps the fill count and the episode index current."""
    agent = TorchDQNAgent(
        her=True,
        hidden=8,
        replay_size=4,
        batch_size=2,
        rnd_hidden=8,
        rnd_dim=4,
        rnd_lambda=0.0,
    )
    assert agent.replay_filled == 0 and agent._episode_index == {}

    def row(step, episode="e"):
        return {
            "state": [0.0] * OBS_SIZE,
            "action": 0,
            "reward": 0.0,
            "next_state": [0.0] * OBS_SIZE,
            "done": False,
            "goal": goal_vector(sample_goal()),
            "next_achieved": [0.0] * GOAL_DIM,
            "episode": episode,
            "step": step,
        }

    for step in (0, 1):
        agent.store(row(step))
    assert agent.replay_filled == 2
    assert agent._episode_index["e"][0] == [0, 1]
    for step in (2, 3):
        agent.store(row(step))
    assert agent.replay_filled == 4
    # The ring overwrites the oldest slot: its index entry must go with it.
    agent.store(row(9, episode="f"))
    assert agent.replay_filled == 4
    assert agent._episode_index["e"][0] == [1, 2, 3]
    assert agent._episode_index["f"][0] == [9]
    losses = agent.learn()
    assert all(v is not None for v in losses.values()), losses
    print("HER_REPLAY_INDEX_OK")


def test_episode_index_is_her_only():
    """The HER rescan index costs nothing when HER is off (#1792)."""
    agent = TorchDQNAgent(
        her=False,
        hidden=8,
        replay_size=4,
        batch_size=2,
        rnd_hidden=8,
        rnd_dim=4,
        rnd_lambda=0.0,
    )
    row = {
        "state": [0.0] * OBS_SIZE,
        "action": 0,
        "reward": 0.0,
        "next_state": [0.0] * OBS_SIZE,
        "done": False,
        "episode": "e",
        "step": 0,
    }
    for _ in range(10):
        agent.store(dict(row))
    assert agent._episode_index == {}
    print("HER_INDEX_OFF_OK")


def test_her_stores_tensors_and_dedups_segments():
    """Store observation tensors once and cache overlapping HER suffixes."""
    import dqn_agent as dqn_module

    agent = TorchDQNAgent(
        her=True,
        hidden=8,
        replay_size=8,
        batch_size=5,
        rnd_hidden=8,
        rnd_dim=4,
        rnd_lambda=0.0,
    )
    achieved = [0.0] * GOAL_DIM
    achieved[0] = 10.0
    for step in range(5):
        partial = [0.0] * GOAL_DIM
        partial[0] = float(step + 1)
        agent.store(
            {
                "state": [float(step)] * OBS_SIZE,
                "action": 0,
                "reward": 0.0,
                "next_state": [float(step + 1)] * OBS_SIZE,
                "done": False,
                "goal": list(achieved),
                "next_achieved": list(achieved if step == 4 else partial),
                "episode": "e",
                "step": step,
            }
        )
    assert torch.is_tensor(agent.replay[0]["state"]), type(agent.replay[0]["state"])
    assert torch.is_tensor(agent.replay[0]["next_state"]), type(
        agent.replay[0]["next_state"]
    )
    assert not agent.replay[0]["state"].requires_grad

    original_sample = dqn_module.sample_her_candidate
    original_segment = dqn_module.her_segment
    original_relabel = dqn_module.her_relabel
    calls = []
    relabeled = []

    def fixed_sample(candidates, rng=None):
        return max(candidates, key=lambda t: t["step"]) if candidates else None

    def counted_segment(replay, transition, goal, index=None):
        calls.append(transition["step"])
        return original_segment(replay, transition, goal, index=index)

    def counted_relabel(transition, goal):
        relabeled.append((id(transition), tuple(float(v) for v in goal)))
        return original_relabel(transition, goal)

    import random

    # Start the sampled batch at step 0 so one cached suffix covers the rest.
    seed = 0
    while True:
        random.seed(seed)
        if random.sample(range(agent.replay_filled), 5)[0] == 0:
            break
        seed += 1
    random.seed(seed)
    try:
        dqn_module.sample_her_candidate = fixed_sample
        dqn_module.her_segment = counted_segment
        dqn_module.her_relabel = counted_relabel
        losses = agent.learn()
    finally:
        dqn_module.sample_her_candidate = original_sample
        dqn_module.her_segment = original_segment
        dqn_module.her_relabel = original_relabel

    assert all(v is not None for v in losses.values()), losses
    random.seed(seed)
    batch = [agent.replay[i] for i in random.sample(range(agent.replay_filled), 5)]
    seen = set()
    expected = []
    for t in batch:
        candidates = dqn_module.her_candidates(batch, t)
        if not candidates:
            continue
        future = fixed_sample(candidates)
        goal = list(future["next_achieved"])
        goal_key = tuple(float(v) for v in goal)
        for original in original_segment(
            agent.replay, t, goal, index=agent._episode_index
        ):
            marker = (id(original), goal_key)
            if marker in seen:
                continue
            seen.add(marker)
            expected.append(marker)
    assert relabeled == expected, (relabeled, expected)
    assert len(calls) == 1, calls
    print("HER_TENSOR_SEGMENT_DEDUP_OK")


def test_her_repeated_goal_keeps_full_suffix():
    """A start that already reaches the goal must keep scanning for the next."""
    import random

    import dqn_agent as dqn_module

    agent = TorchDQNAgent(
        her=True,
        hidden=8,
        replay_size=4,
        batch_size=3,
        rnd_hidden=8,
        rnd_dim=4,
        rnd_lambda=0.0,
    )
    goal = [0.0] * GOAL_DIM
    goal[0] = 4.0
    for step, score in enumerate((1.0, 4.0, 4.0)):
        achieved = [0.0] * GOAL_DIM
        achieved[0] = score
        agent.store(
            {
                "state": [float(step)] * OBS_SIZE,
                "action": 0,
                "reward": 0.0,
                "next_state": [float(step + 1)] * OBS_SIZE,
                "done": False,
                "goal": list(goal),
                "next_achieved": achieved,
                "episode": "e",
                "step": step,
            }
        )
    seed = 0
    while True:
        random.seed(seed)
        if random.sample(range(agent.replay_filled), 3) == [0, 1, 2]:
            break
        seed += 1
    original_sample = dqn_module.sample_her_candidate
    original_relabel = dqn_module.her_relabel
    relabeled = []

    def fixed_sample(candidates, rng=None):
        return max(candidates, key=lambda t: t["step"]) if candidates else None

    def counted_relabel(transition, achieved):
        relabeled.append((id(transition), tuple(float(v) for v in achieved)))
        return original_relabel(transition, achieved)

    random.seed(seed)
    try:
        dqn_module.sample_her_candidate = fixed_sample
        dqn_module.her_relabel = counted_relabel
        losses = agent.learn()
    finally:
        dqn_module.sample_her_candidate = original_sample
        dqn_module.her_relabel = original_relabel

    assert all(v is not None for v in losses.values()), losses
    seen = set()
    expected = []
    goal_key = tuple(float(v) for v in goal)
    for t in agent.replay[:3]:
        for original in her_segment(agent.replay, t, goal, index=agent._episode_index):
            marker = (id(original), goal_key)
            if marker not in seen:
                seen.add(marker)
                expected.append(marker)
    assert relabeled == expected, (relabeled, expected)
    assert len(expected) == 3, expected
    print("HER_REPEATED_GOAL_OK")


def test_her_cache_matches_uncached_on_duplicate_steps():
    """Cached suffixes must respect bisect_right on duplicate steps."""
    import random

    import dqn_agent as dqn_module

    agent = TorchDQNAgent(
        her=True,
        hidden=8,
        replay_size=4,
        batch_size=3,
        rnd_hidden=8,
        rnd_dim=4,
        rnd_lambda=0.0,
    )
    scores = (1.0, 0.0, 3.0, 3.0)
    steps = (0, 1, 1, 3)
    for step, score in zip(steps, scores, strict=True):
        achieved = [0.0] * GOAL_DIM
        achieved[0] = score
        agent.store(
            {
                "state": [float(step)] * OBS_SIZE,
                "action": 0,
                "reward": 0.0,
                "next_state": [float(step + 1)] * OBS_SIZE,
                "done": False,
                "goal": [1.0] + [0.0] * (GOAL_DIM - 1),
                "next_achieved": achieved,
                "episode": "e",
                "step": step,
            }
        )
    seed = 0
    while True:
        random.seed(seed)
        if random.sample(range(agent.replay_filled), 3) == [0, 1, 3]:
            break
        seed += 1
    original_sample = dqn_module.sample_her_candidate
    original_relabel = dqn_module.her_relabel
    relabeled = []

    def fixed_sample(candidates, rng=None):
        return (
            max(candidates, key=lambda t: sum(t["next_achieved"]))
            if candidates
            else None
        )

    def counted_relabel(transition, achieved):
        relabeled.append((id(transition), tuple(float(v) for v in achieved)))
        return original_relabel(transition, achieved)

    random.seed(seed)
    try:
        dqn_module.sample_her_candidate = fixed_sample
        dqn_module.her_relabel = counted_relabel
        losses = agent.learn()
    finally:
        dqn_module.sample_her_candidate = original_sample
        dqn_module.her_relabel = original_relabel

    assert all(v is not None for v in losses.values()), losses
    random.seed(seed)
    batch = [agent.replay[i] for i in random.sample(range(agent.replay_filled), 3)]
    seen = set()
    expected = []
    for t in batch:
        candidates = dqn_module.her_candidates(batch, t)
        if not candidates:
            continue
        goal = list(fixed_sample(candidates)["next_achieved"])
        goal_key = tuple(float(v) for v in goal)
        for original in her_segment(agent.replay, t, goal, index=agent._episode_index):
            marker = (id(original), goal_key)
            if marker not in seen:
                seen.add(marker)
                expected.append(marker)
    assert relabeled == expected, (relabeled, expected)
    print("HER_DUPLICATE_STEP_CACHE_OK")


def main():
    test_sampled_and_relabeled_goals_share_scale()
    test_goal_conditioned_learn_with_both_goal_kinds()
    test_episode_index_preserves_relabeling_candidates()
    test_done_noop_is_not_penalized()
    test_no_unreachable_post_relabel_guard()
    test_replay_fill_counter_and_episode_index()
    test_episode_index_is_her_only()
    test_her_stores_tensors_and_dedups_segments()
    test_her_repeated_goal_keeps_full_suffix()
    test_her_cache_matches_uncached_on_duplicate_steps()
    print("ALL_HER_FIXES_OK")


if __name__ == "__main__":
    main()

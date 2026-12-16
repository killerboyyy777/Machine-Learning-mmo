"""#469: reward-mode evaluation must report the reward the env paid.

The old eval_seed returned obs["score_raw"] and discarded the step reward,
so --reward-mode changed the learning signal but never the reported number.
These tests pin both halves of the fix: eval_seed returns a separate reward
total, and the CLI writes it into the run record. No live server needed --
the env and the checkpoint loader are replaced with fakes.
"""

import asyncio
import io
import json
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, os.path.join(ROOT, "torch_agents"))
sys.path.insert(0, ROOT)

import eval as ev  # noqa: E402


class FakeEnv:
    """Three steps: score_raw climbs, reward is a distinct constant."""

    def __init__(
        self,
        name,
        url=None,
        max_steps=None,
        reward_mode=None,
        reward_formula=None,
        **kwargs,
    ):
        self.name = name
        self.url = url
        self.max_steps = max_steps
        self.reward_mode = reward_mode
        self.reward_formula = reward_formula
        self.steps = 0

    async def reset(self):
        return {"score_raw": 10.0}

    def valid_action_mask(self):
        return [True]

    async def step(self, action):
        self.steps += 1
        return (
            {"score_raw": 10.0 + self.steps},
            2.5,
            self.steps >= 3,
            {"reward_vector": {"score": 2.5}},
        )

    async def close(self):
        pass


def test_eval_seed_reports_reward_distinct_from_score():
    saved_env = ev.TextMMOEnv
    saved_flat = ev.flatten_obs
    made = []
    try:
        ev.TextMMOEnv = lambda *a, **k: made.append(FakeEnv(*a, **k)) or made[-1]
        ev.flatten_obs = lambda obs: obs
        result = asyncio.run(
            ev.eval_seed(
                lambda feats, mask: 0,
                "ws://unused",
                7,
                3,
                "xp",
                tag="T",
                reward_formula="xp_delta * 2",
            )
        )
    finally:
        ev.TextMMOEnv = saved_env
        ev.flatten_obs = saved_flat

    assert result["score"] == 13.0, result
    assert result["reward"] == 7.5, result
    assert result["reward"] != result["score"]
    assert made[0].reward_mode == "xp"
    assert made[0].reward_formula == "xp_delta * 2"
    assert made[0].name.startswith("Eval"), made[0].name
    assert len(made[0].name) == 24, made[0].name
    print("EVAL_SEED_REWARD_OK")


def test_evaluate_collects_parallel_score_and_reward_lists():
    saved_env = ev.TextMMOEnv
    saved_flat = ev.flatten_obs
    saved_load = ev._load_agent
    made = []
    try:
        ev.TextMMOEnv = lambda *a, **k: made.append(FakeEnv(*a, **k)) or made[-1]
        ev.flatten_obs = lambda obs: obs
        ev._load_agent = lambda policy, cp, her=False: lambda feats, mask: 0
        result = asyncio.run(
            ev.evaluate(
                "weights.pt",
                "torch",
                "ws://unused",
                [0, 1],
                3,
                "econ",
                run_id="same-run",
            )
        )
    finally:
        ev.TextMMOEnv = saved_env
        ev.flatten_obs = saved_flat
        ev._load_agent = saved_load

    assert result["scores"] == [13.0, 13.0], result
    assert result["rewards"] == [7.5, 7.5], result
    assert result["evaluation_id"] == "same-run", result
    assert len({env.name for env in made}) == 2, [env.name for env in made]
    assert all(len(env.name) == 24 for env in made), [env.name for env in made]
    print("EVALUATE_REWARD_LISTS_OK")


def test_main_writes_rewards_and_formula_to_run_record(tmp_path=None):
    saved_eval = ev.evaluate
    saved_report = ev.report
    saved_argv = sys.argv
    seen = {}

    async def fake_evaluate(*args, **kwargs):
        seen["reward_formula"] = kwargs.get("reward_formula")
        seen["run_id"] = kwargs.get("run_id")
        return {"scores": [1.0, 2.0], "rewards": [3.0, 4.0]}

    if tmp_path is None:
        tmp = tempfile.TemporaryDirectory()
        folder = tmp.name
    else:
        folder = tmp_path
    out = os.path.join(folder, "_eval_rewards_record.json")
    try:
        ev.evaluate = fake_evaluate
        ev.report = lambda name, scores: (0.0, 0.0)
        sys.argv = [
            "eval",
            "--checkpoint",
            "weights.pt",
            "--reward-formula",
            "xp_delta * 2",
            "--test",
            "none",
            "--out",
            out,
        ]
        ev.main()
        with open(out, encoding="utf-8") as fh:
            record = json.load(fh)
    finally:
        ev.evaluate = saved_eval
        ev.report = saved_report
        sys.argv = saved_argv

    assert seen["reward_formula"] == "xp_delta * 2", seen
    assert seen["run_id"] == record["evaluation_id"], (seen, record)
    assert len(record["evaluation_id"]) == 12, record
    assert record["challenger"] == [1.0, 2.0], record
    assert record["challenger_rewards"] == [3.0, 4.0], record
    assert record["reward_formula"] == "xp_delta * 2", record
    assert record["comparison"] is None, record
    print("EVAL_RECORD_REWARDS_OK")


def test_eval_names_are_unique_across_runs_and_checkpoint_paths():
    first = ev._eval_character_name("weightsabc123", "run-one", 7)
    second = ev._eval_character_name("weightsabc123", "run-two", 7)
    other_checkpoint = ev._eval_character_name("otherabc123", "run-one", 7)
    assert first != second
    assert first != other_checkpoint
    assert len(first) == len(second) == len(other_checkpoint) == 24
    assert first.isalnum() and second.isalnum() and other_checkpoint.isalnum()
    assert ev._run_tag("a/model.pt") != ev._run_tag("b/model.pt")
    print("EVAL_NAMES_RUN_SCOPED_OK")


def test_main_rejects_non_positive_seed_count():
    saved_eval = ev.evaluate
    saved_report = ev.report
    saved_argv = sys.argv
    saved_stderr = sys.stderr
    seen = {}

    async def fake_evaluate(*args, **kwargs):
        seen["seeds"] = args[3]
        return {"scores": [1.0], "rewards": [2.0]}

    try:
        ev.evaluate = fake_evaluate
        ev.report = lambda name, scores: (0.0, 0.0)
        err = io.StringIO()
        sys.stderr = err

        sys.argv = ["eval", "--checkpoint", "weights.pt", "--seeds", "0"]
        try:
            ev.main()
        except SystemExit as exc:
            assert exc.code == 2, exc.code
        else:
            raise AssertionError("--seeds 0 must be rejected by argparse")
        assert "--seeds must be >= 1" in err.getvalue(), err.getvalue()
        assert "Traceback" not in err.getvalue(), err.getvalue()
        assert "seeds" not in seen, seen

        sys.argv = ["eval", "--checkpoint", "weights.pt", "--seeds", "3"]
        ev.main()
        assert seen["seeds"] == [0, 1, 2], seen
    finally:
        ev.evaluate = saved_eval
        ev.report = saved_report
        sys.argv = saved_argv
        sys.stderr = saved_stderr
    print("EVAL_SEED_COUNT_OK")


def _fake_dqn_module():
    import types

    fake = types.ModuleType("torch_agents.dqn_agent")

    class FakeDQN:
        created = []
        load_result = False

        def __init__(self, her=False):
            self.her = her
            FakeDQN.created.append(self)

        def load_weights(self, checkpoint):
            return FakeDQN.load_result

        def act(self, features, epsilon, mask):
            return 0

    fake.TorchDQNAgent = FakeDQN
    saved = sys.modules.get("torch_agents.dqn_agent")
    sys.modules["torch_agents.dqn_agent"] = fake
    return saved, FakeDQN


def _restore_dqn_module(saved):
    if saved is None:
        sys.modules.pop("torch_agents.dqn_agent", None)
    else:
        sys.modules["torch_agents.dqn_agent"] = saved


def test_load_agent_refuses_unloaded_and_honors_her():
    saved, fake = _fake_dqn_module()
    try:
        try:
            ev._load_agent("torch", "goal.pt", her=True)
        except ValueError as exc:
            assert "did not load" in str(exc)
            assert "her=True" in str(exc)
        else:
            raise AssertionError("a refused load must not yield an act function")
        assert fake.created[-1].her is True

        fake.load_result = True
        act_fn = ev._load_agent("torch", "goal.pt", her=True)
        assert callable(act_fn)
        assert fake.created[-1].her is True
    finally:
        _restore_dqn_module(saved)
    print("EVAL_LOAD_GUARD_OK")


def test_load_agent_rejects_her_for_linear():
    """--her with the linear policy is refused, not silently ignored (#1791)."""
    try:
        ev._load_agent("linear", "whatever.json", her=True)
    except ValueError as exc:
        assert "--her needs --policy torch" in str(exc), exc
    else:
        raise AssertionError("linear + her must be refused")
    print("EVAL_LINEAR_HER_REFUSED_OK")


def test_main_rejects_her_for_linear():
    """The CLI refuses --her with the linear policy (#1791)."""
    saved_argv = sys.argv
    sys.argv = [
        "eval.py",
        "--checkpoint",
        "whatever.json",
        "--policy",
        "linear",
        "--her",
    ]
    try:
        ev.main()
    except SystemExit as exc:
        assert exc.code == 2, exc.code
    else:
        raise AssertionError("linear + --her must be refused by the CLI")
    finally:
        sys.argv = saved_argv
    print("EVAL_CLI_LINEAR_HER_REFUSED_OK")


def test_main_threads_her_to_evaluate():
    saved_eval = ev.evaluate
    saved_report = ev.report
    saved_argv = sys.argv
    seen = {}

    async def fake_evaluate(*args, **kwargs):
        seen["her"] = kwargs.get("her")
        return {"scores": [1.0], "rewards": [2.0]}

    try:
        ev.evaluate = fake_evaluate
        ev.report = lambda name, scores: (0.0, 0.0)
        sys.argv = ["eval", "--checkpoint", "goal.pt", "--seeds", "2", "--her"]
        ev.main()
        assert seen["her"] is True, seen
    finally:
        ev.evaluate = saved_eval
        ev.report = saved_report
        sys.argv = saved_argv
    print("EVAL_HER_THREAD_OK")


def test_main_gives_champion_and_baseline_distinct_tags():
    saved_eval = ev.evaluate
    saved_report = ev.report
    saved_argv = sys.argv
    tags = []

    async def fake_evaluate(*args, **kwargs):
        tags.append(args[6])
        return {"scores": [1.0], "rewards": [2.0]}

    try:
        ev.evaluate = fake_evaluate
        ev.report = lambda name, scores: (0.0, 0.0)
        sys.argv = [
            "eval",
            "--checkpoint",
            "same.pt",
            "--baseline",
            "same.pt",
            "--seeds",
            "1",
            "--test",
            "none",
        ]
        ev.main()
    finally:
        ev.evaluate = saved_eval
        ev.report = saved_report
        sys.argv = saved_argv
    assert len(tags) == 2 and tags[0] != tags[1], tags
    print("EVAL_ROLE_TAGS_OK")


class _GoalAct:
    def __init__(self):
        self.goal = []

    def __call__(self, feats, mask):
        return 0

    def set_goal(self, goal):
        self.goal = list(goal.values()) if goal else []
        return self.goal


def _goal_seed(seen):
    async def seed(
        act_fn,
        url,
        seed,
        steps,
        reward_mode,
        tag="",
        reward_formula=None,
        run_id=None,
        goal=None,
    ):
        setter = getattr(act_fn, "set_goal", None)
        if goal is not None and setter is not None:
            setter(goal)
        seen.append((seed, list(act_fn.goal)))
        return {"score": 1.0, "reward": 1.0}

    return seed


def test_evaluate_pairs_identical_goal_per_seed():
    saved_load, saved_seed = ev._load_agent, ev.eval_seed
    seen_champ, seen_base = [], []
    try:
        ev._load_agent = lambda policy, checkpoint, her=False: _GoalAct()
        ev.eval_seed = _goal_seed(seen_champ)
        champ = asyncio.run(
            ev.evaluate("A.pt", "torch", "ws://x", [0, 1], 2, "score", her=True)
        )
        ev.eval_seed = _goal_seed(seen_base)
        base = asyncio.run(
            ev.evaluate("B.pt", "torch", "ws://x", [0, 1], 2, "score", her=True)
        )
    finally:
        ev._load_agent, ev.eval_seed = saved_load, saved_seed

    assert len(seen_champ) == len(seen_base) == 2
    assert seen_champ == seen_base
    assert champ["goals"] == base["goals"] == [goal for _, goal in seen_champ]
    assert all(goal for _, goal in seen_champ)
    print("EVAL_GOAL_PAIR_OK")


def test_cli_exits_nonzero_when_unreachable():
    """#2132: an unreachable server used to exit 0."""
    saved = ev.main

    def refuse():
        raise ConnectionRefusedError("refused")

    def missing():
        raise FileNotFoundError("missing.pt")

    try:
        ev.main = refuse
        try:
            ev.cli()
        except SystemExit as exc:
            assert exc.code == 2, exc.code
        else:
            raise AssertionError("unreachable server must exit nonzero")
        # A local file failure is not a connection problem: keep its traceback.
        ev.main = missing
        try:
            ev.cli()
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("local file error must propagate")
    finally:
        ev.main = saved
    print("EVAL_CLI_EXIT_OK")


if __name__ == "__main__":
    test_eval_seed_reports_reward_distinct_from_score()
    test_main_rejects_non_positive_seed_count()
    test_eval_names_are_unique_across_runs_and_checkpoint_paths()
    test_evaluate_collects_parallel_score_and_reward_lists()
    test_main_writes_rewards_and_formula_to_run_record()
    test_load_agent_refuses_unloaded_and_honors_her()
    test_load_agent_rejects_her_for_linear()
    test_main_rejects_her_for_linear()
    test_main_threads_her_to_evaluate()
    test_main_gives_champion_and_baseline_distinct_tags()
    test_evaluate_pairs_identical_goal_per_seed()
    test_cli_exits_nonzero_when_unreachable()
    print("ALL_EVAL_REWARDS_OK")

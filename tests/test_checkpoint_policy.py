"""Checkpoint and device policy unit tests (architecture candidate 7).

Run from the repo root: python tests/test_checkpoint_policy.py
The device, sidecar and reconcile checks are stdlib only. The checkpoint
round-trip needs torch: it covers the save schema and the RND restore chain
once, through the checkpoint module's interface.
"""

import os
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "torch_agents"))

import checkpoint  # noqa: E402
from distributed import DistributedConfig  # noqa: E402


def test_device_policy():
    # A distributed launch follows the collective backend.
    assert (
        checkpoint.resolve_device(config=DistributedConfig(True, 1, 2, 1, "gloo"))
        == "cpu"
    )
    assert (
        checkpoint.resolve_device(config=DistributedConfig(True, 1, 2, 1, "nccl"))
        == "cuda:1"
    )
    # The backend wins over an explicit override: gloo cannot reduce CUDA.
    assert (
        checkpoint.resolve_device("cuda:0", DistributedConfig(True, 1, 2, 1, "gloo"))
        == "cpu"
    )
    # A plain launch honors the override.
    assert checkpoint.resolve_device("cpu", DistributedConfig()) == "cpu"
    print("DEVICE_POLICY_OK")


def test_device_policy_without_torch():
    from unittest.mock import patch

    # The offline CI job has no torch; the policy must still answer.
    with patch.dict(sys.modules, {"torch": None}):
        assert checkpoint.resolve_device() == "cpu"
    print("DEVICE_NO_TORCH_OK")


def test_sidecar_window(tmp):
    weights = os.path.join(tmp, "weights.pt")
    assert checkpoint.sidecar_path(weights) == weights + ".farm.json"
    assert checkpoint.read_farm_state(weights, 100, 4) is None
    checkpoint.write_farm_state(weights, 104)
    assert checkpoint.read_farm_state(weights, 100, 4) == (104, 104)
    # One reserved step per runner may be in flight; beyond that it is stale.
    assert checkpoint.read_farm_state(weights, 100, 3) is None
    # A sidecar behind the model cannot lower the lifetime count.
    assert checkpoint.read_farm_state(weights, 105, 4) is None
    # A zero window still tolerates one step.
    assert checkpoint.read_farm_state(weights, 103, 0) == (104, 104)
    # Foreign or torn sidecars are ignored, not raised.
    for payload in ("[1]", "{", '{"steps": "x"}'):
        with open(checkpoint.sidecar_path(weights), "w") as handle:
            handle.write(payload)
        assert checkpoint.read_farm_state(weights, 100, 4) is None, payload
    print("SIDECAR_WINDOW_OK")


def test_rnd_stats_reconcile_once():
    agent = SimpleNamespace(_rnd_mean=1.0, _rnd_var=4.0)
    seen = []

    def average_pair(first, second):
        seen.append((first, second))
        return 2.0, 7.0

    checkpoint.reconcile_rnd(agent, average_pair)
    assert seen == [(1.0, 4.0)], seen
    assert (agent._rnd_mean, agent._rnd_var) == (2.0, 7.0)
    print("RND_RECONCILE_ONCE_OK")


try:
    import torch  # noqa: E402
    from dqn_agent import TorchDQNAgent  # noqa: E402
    from ml_env import N_ACTIONS, OBS_SIZE  # noqa: E402

    HAVE_TORCH = True
except ImportError as e:
    print(f"CHECKPOINT_POLICY_TORCH_SKIP (no torch: {e})")
    HAVE_TORCH = False


if HAVE_TORCH:
    SCHEMA_KEYS = {
        "q_state_dict",
        "target_state_dict",
        "optimizer_state_dict",
        "rnd_pred_state_dict",
        "rnd_target_state_dict",
        "rnd_opt_state_dict",
        "rnd_mean",
        "rnd_var",
        "epsilon",
        "training_steps",
        "learn_step",
        "best_score",
        "obs_size",
        "n_actions",
        "policy_input_size",
        "her",
        "version",
        "td_norm",
        "td_clip",
        "noop_penalty",
    }

    def test_plain_device_default():
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        assert checkpoint.resolve_device() == expected
        assert checkpoint.resolve_device("cpu") == "cpu"
        print("PLAIN_DEVICE_OK")

    def test_save_schema_and_round_trip(tmp):
        agent = TorchDQNAgent(rnd_lambda=0.1)
        agent.t_step = 456
        agent.learn_step = 17
        agent.best_score = 89.5
        agent._rnd_mean, agent._rnd_var = 0.75, 2.5
        path = os.path.join(tmp, "schema.pt")
        checkpoint.save(agent, path)

        saved = torch.load(path, weights_only=True)
        assert set(saved) == SCHEMA_KEYS, sorted(set(saved) ^ SCHEMA_KEYS)
        assert saved["obs_size"] == OBS_SIZE and saved["n_actions"] == N_ACTIONS
        assert saved["training_steps"] == 456 and saved["best_score"] == 89.5

        fresh = TorchDQNAgent(rnd_lambda=0.1)
        assert checkpoint.load(fresh, path)
        assert (fresh.t_step, fresh.learn_step, fresh.best_score) == (456, 17, 89.5)
        assert (fresh._rnd_mean, fresh._rnd_var) == (0.75, 2.5)
        assert torch.equal(fresh.q.q_head.bias.detach(), agent.q.q_head.bias.detach())
        print("SAVE_SCHEMA_OK")

    def _partial(agent, **overrides):
        ckpt = {
            "q_state_dict": agent.q.state_dict(),
            "target_state_dict": agent.target.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "training_steps": 0,
            "learn_step": 0,
            "best_score": 0.0,
            "obs_size": OBS_SIZE,
        }
        ckpt.update(overrides)
        return ckpt

    def test_rnd_restore_chain(tmp):
        source = TorchDQNAgent(rnd_lambda=0.1)
        source._rnd_mean, source._rnd_var = 0.75, 2.5

        # A predictor without its target is meaningless: keep all RND fresh.
        path = os.path.join(tmp, "no-target.pt")
        torch.save(
            _partial(
                source,
                rnd_pred_state_dict=source.rnd_pred.state_dict(),
                rnd_opt_state_dict=source.rnd_opt.state_dict(),
                rnd_mean=5.0,
                rnd_var=6.0,
            ),
            path,
        )
        agent = TorchDQNAgent(rnd_lambda=0.1)
        kept_pred = {k: v.clone() for k, v in agent.rnd_pred.state_dict().items()}
        assert checkpoint.load(agent, path)
        for key, value in kept_pred.items():
            assert torch.equal(agent.rnd_pred.state_dict()[key], value), key
        assert (agent._rnd_mean, agent._rnd_var) == (0.0, 1.0)

        # A mismatched target leaves even the target unmodified.
        bad_target = {k: v.clone() for k, v in source.rnd_target.state_dict().items()}
        bad_target[next(iter(bad_target))] = torch.zeros(1)
        path = os.path.join(tmp, "bad-target.pt")
        torch.save(
            _partial(
                source,
                rnd_target_state_dict=bad_target,
                rnd_pred_state_dict=source.rnd_pred.state_dict(),
                rnd_mean=5.0,
                rnd_var=6.0,
            ),
            path,
        )
        agent = TorchDQNAgent(rnd_lambda=0.1)
        kept_target = {k: v.clone() for k, v in agent.rnd_target.state_dict().items()}
        kept_pred = {k: v.clone() for k, v in agent.rnd_pred.state_dict().items()}
        assert checkpoint.load(agent, path)
        for key, value in kept_target.items():
            assert torch.equal(agent.rnd_target.state_dict()[key], value), key
        for key, value in kept_pred.items():
            assert torch.equal(agent.rnd_pred.state_dict()[key], value), key
        assert (agent._rnd_mean, agent._rnd_var) == (0.0, 1.0)

        # A bad RND optimizer is not fatal: predictor and stats still restore,
        # because they are the state the frozen target was fit against.
        path = os.path.join(tmp, "bad-opt.pt")
        torch.save(
            _partial(
                source,
                rnd_target_state_dict=source.rnd_target.state_dict(),
                rnd_pred_state_dict=source.rnd_pred.state_dict(),
                rnd_opt_state_dict={},
                rnd_mean=0.75,
                rnd_var=2.5,
            ),
            path,
        )
        agent = TorchDQNAgent(rnd_lambda=0.1)
        assert checkpoint.load(agent, path)
        for key, value in source.rnd_pred.state_dict().items():
            assert torch.equal(agent.rnd_pred.state_dict()[key], value), key
        assert (agent._rnd_mean, agent._rnd_var) == (0.75, 2.5)

        # A complete checkpoint restores the whole RND group.
        path = os.path.join(tmp, "full.pt")
        checkpoint.save(source, path)
        agent = TorchDQNAgent(rnd_lambda=0.1)
        assert checkpoint.load(agent, path)
        for key, value in source.rnd_target.state_dict().items():
            assert torch.equal(agent.rnd_target.state_dict()[key], value), key
        for key, value in source.rnd_pred.state_dict().items():
            assert torch.equal(agent.rnd_pred.state_dict()[key], value), key
        assert (agent._rnd_mean, agent._rnd_var) == (0.75, 2.5)
        print("RND_RESTORE_CHAIN_OK")

    def test_resume_prefers_primary_and_falls_back(tmp):
        best = os.path.join(tmp, "best.pt")
        peak = TorchDQNAgent()
        peak.best_score = 12.5
        checkpoint.save(peak, best)
        primary = os.path.join(tmp, "weights.pt")

        agent = TorchDQNAgent()
        assert checkpoint.resume(agent, primary, best) == (True, True)
        assert agent.best_score == 12.5

        current = TorchDQNAgent()
        current.best_score = 3.0
        checkpoint.save(current, primary)
        agent = TorchDQNAgent()
        assert checkpoint.resume(agent, primary, best) == (True, False)
        assert agent.best_score == 3.0

        # A missing pair loads nothing and writes nothing.
        agent = TorchDQNAgent()
        assert checkpoint.resume(agent, primary + ".x", best + ".x") == (False, False)
        print("RESUME_FALLBACK_OK")

    def test_failed_load_leaves_agent_untouched(tmp):
        path = os.path.join(tmp, "good.pt")
        checkpoint.save(TorchDQNAgent(), path)
        good = torch.load(path, weights_only=True)
        bad = os.path.join(tmp, "bad-meta.pt")
        torch.save(dict(good, training_steps="not-an-int"), bad)

        agent = TorchDQNAgent(rnd_lambda=0.1)
        agent.t_step, agent.learn_step, agent.best_score = 9, 4, 1.5
        agent._rnd_mean, agent._rnd_var = 0.5, 1.5
        before_q = {k: v.clone() for k, v in agent.q.state_dict().items()}
        assert not checkpoint.load(agent, bad)
        for key, value in before_q.items():
            assert torch.equal(agent.q.state_dict()[key], value), key
        assert (agent.t_step, agent.learn_step, agent.best_score) == (9, 4, 1.5)
        assert (agent._rnd_mean, agent._rnd_var) == (0.5, 1.5)
        print("FAILED_LOAD_ROLLBACK_OK")


with tempfile.TemporaryDirectory() as folder:
    test_device_policy()
    test_device_policy_without_torch()
    test_sidecar_window(folder)
    test_rnd_stats_reconcile_once()
    if HAVE_TORCH:
        test_plain_device_default()
        test_save_schema_and_round_trip(folder)
        test_rnd_restore_chain(folder)
        test_resume_prefers_primary_and_falls_back(folder)
        test_failed_load_leaves_agent_untouched(folder)
print("ALL_CHECKPOINT_POLICY_OK")

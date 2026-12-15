"""RND curiosity unit tests (no live server needed).

Run from the repo root: python tests/test_rnd.py
Covers #35: bonus is non-negative and finite, the predictor learns
(error shrinks with updates), and RND state survives save/load.
"""

import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "torch_agents"))

import torch  # noqa: E402
from dqn_agent import TorchDQNAgent  # noqa: E402
from ml_env import OBS_SIZE  # noqa: E402

# Seeded init so the novelty ordering below is reproducible (#378).
torch.manual_seed(0)

agent = TorchDQNAgent(rnd_lambda=0.1)
obs = [0.1 * ((i % 7) + 1) for i in range(OBS_SIZE)]

# --- bonus is non-negative and finite ---
b = agent.rnd_bonus(obs)
assert b >= 0.0 and b != float("inf") and b == b, b  # noqa: PLR0124 (NaN-proof)
print(f"RND_BONUS_OK ({b:.4f})")

# --- predictor learns: error shrinks after updates on the same state ---
x = torch.tensor([obs], dtype=torch.float32)
with torch.no_grad():
    tgt = agent.rnd_target(x)
err0 = float((((agent.rnd_pred(x) - tgt) ** 2).mean()).item())
for _ in range(30):
    agent.update_rnd(x)
err1 = float((((agent.rnd_pred(x) - tgt) ** 2).mean()).item())
assert err1 < err0, (err0, err1)
print(f"RND_LEARNS_OK ({err0:.4f} -> {err1:.4f})")

# --- novel states pay more than the trained one (#245, #378): bonus-level
# ordering, not just non-negativity ---
b_seen = agent.rnd_bonus(obs)
novels = [[(0.9 - v + 0.05 * k) % 1.0 for v in obs] for k in range(3)]
b_novels = [agent.rnd_bonus(n) for n in novels]
assert min(b_novels) > b_seen, (b_seen, b_novels)
# Ordering on raw predictor error: training provably shrank the seen
# error above (RND_LEARNS_OK), so untouched regions must score higher.
with torch.no_grad():
    err_seen = float(agent._rnd_error(x).item())
    err_novels = [
        float(agent._rnd_error(torch.tensor([n], dtype=torch.float32)).item())
        for n in novels
    ]
assert min(err_novels) > err_seen, (err_seen, err_novels)
print(
    f"RND_NOVELTY_OK (seen={b_seen:.4f} novel_mean={sum(b_novels)/len(b_novels):.4f})"
)

# --- RND state survives save/load, including the frozen target ---
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "rnd.pt")
    before_pred = {k: v.clone() for k, v in agent.rnd_pred.state_dict().items()}
    before_target = {k: v.clone() for k, v in agent.rnd_target.state_dict().items()}
    probe = [0.2 * ((i % 5) + 1) for i in range(OBS_SIZE)]
    agent.save_weights(path)
    saved_mean, saved_var = agent._rnd_mean, agent._rnd_var
    bonus_before = agent.rnd_bonus(probe)

    torch.manual_seed(999)
    fresh = TorchDQNAgent(rnd_lambda=0.1)
    assert any(
        not torch.equal(fresh.rnd_target.state_dict()[k], v)
        for k, v in before_target.items()
    )
    assert fresh.load_weights(path)
    for k, v in before_pred.items():
        assert torch.equal(fresh.rnd_pred.state_dict()[k], v), k
    for k, v in before_target.items():
        assert torch.equal(fresh.rnd_target.state_dict()[k], v), k
    assert fresh._rnd_mean == saved_mean
    assert fresh._rnd_var == saved_var
    assert fresh.rnd_bonus(probe) == bonus_before
print("RND_PERSISTENCE_OK")

# --- rnd_lambda=0 disables curiosity: learn() reports rnd 0.0 and the
# predictor is untouched ---
off = TorchDQNAgent(rnd_lambda=0, replay_size=32, batch_size=8)
flat = [0.0] * OBS_SIZE
for _ in range(32):
    off.store(
        {"state": flat, "action": 0, "reward": 0.0, "next_state": flat, "done": False}
    )
off.t_step = 32
pred_before = {k: v.clone() for k, v in off.rnd_pred.state_dict().items()}
losses = off.learn()
assert losses["rnd"] == 0.0, losses
for k, v in pred_before.items():
    assert torch.equal(off.rnd_pred.state_dict()[k], v), k
print("RND_DISABLE_OK")

# --- pre-curiosity checkpoints still load (RND stays fresh) ---
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "old.pt")
    torch.save(
        {
            "q_state_dict": agent.q.state_dict(),
            "target_state_dict": agent.target.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "training_steps": 0,
            "learn_step": 0,
            "best_score": 0.0,
            "obs_size": OBS_SIZE,
        },
        path,
    )
    old = TorchDQNAgent()
    assert old.load_weights(path)
print("RND_BACKWARD_COMPAT_OK")

# --- a predictor-only checkpoint keeps the fresh frozen target, and the
# predictor, its optimizer and the running stats stay fresh with it (#1420):
# they were fit against a target that no longer exists.
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "old_target.pt")
    torch.save(
        {
            "q_state_dict": agent.q.state_dict(),
            "target_state_dict": agent.target.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "rnd_pred_state_dict": agent.rnd_pred.state_dict(),
            "rnd_opt_state_dict": agent.rnd_opt.state_dict(),
            "rnd_mean": agent._rnd_mean,
            "rnd_var": agent._rnd_var,
            "training_steps": 0,
            "learn_step": 0,
            "best_score": 0.0,
            "obs_size": OBS_SIZE,
        },
        path,
    )
    legacy = TorchDQNAgent(rnd_lambda=0.1)
    kept_target = {k: v.clone() for k, v in legacy.rnd_target.state_dict().items()}
    kept_pred = {k: v.clone() for k, v in legacy.rnd_pred.state_dict().items()}
    assert legacy.load_weights(path)
    for k, v in kept_target.items():
        assert torch.equal(legacy.rnd_target.state_dict()[k], v), k
    for k, v in kept_pred.items():
        assert torch.equal(legacy.rnd_pred.state_dict()[k], v), k
    assert (legacy._rnd_mean, legacy._rnd_var) == (0.0, 1.0)
print("RND_TARGET_BACKWARD_COMPAT_OK")

# --- a target that fails to load (shape change) also keeps the predictor
# and stats fresh instead of pairing them with the new target (#1420).
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "bad_target.pt")
    bad_target = {k: v.clone() for k, v in agent.rnd_target.state_dict().items()}
    bad_target[next(iter(bad_target))] = torch.zeros(1)
    torch.save(
        {
            "q_state_dict": agent.q.state_dict(),
            "target_state_dict": agent.target.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "rnd_pred_state_dict": agent.rnd_pred.state_dict(),
            "rnd_target_state_dict": bad_target,
            "rnd_mean": 5.0,
            "rnd_var": 6.0,
            "training_steps": 0,
            "learn_step": 0,
            "best_score": 0.0,
            "obs_size": OBS_SIZE,
        },
        path,
    )
    mismatch = TorchDQNAgent(rnd_lambda=0.1)
    kept_pred = {k: v.clone() for k, v in mismatch.rnd_pred.state_dict().items()}
    kept_target = {k: v.clone() for k, v in mismatch.rnd_target.state_dict().items()}
    assert mismatch.load_weights(path)
    for k, v in kept_pred.items():
        assert torch.equal(mismatch.rnd_pred.state_dict()[k], v), k
    # A rejected load must not leave the target half copied from the file.
    for k, v in kept_target.items():
        assert torch.equal(mismatch.rnd_target.state_dict()[k], v), k
    assert (mismatch._rnd_mean, mismatch._rnd_var) == (0.0, 1.0)
print("RND_TARGET_MISMATCH_OK")

# --- a predictor that fails to load (shape change) must not keep the
# checkpoint target either: the pair is one feature space (#2038).
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "bad_pred.pt")
    bad_pred = {k: v.clone() for k, v in agent.rnd_pred.state_dict().items()}
    bad_pred[next(iter(bad_pred))] = torch.zeros(1)
    other_target = {k: v + 1 for k, v in agent.rnd_target.state_dict().items()}
    torch.save(
        {
            "q_state_dict": agent.q.state_dict(),
            "target_state_dict": agent.target.state_dict(),
            "optimizer_state_dict": agent.optimizer.state_dict(),
            "rnd_pred_state_dict": bad_pred,
            "rnd_target_state_dict": other_target,
            "rnd_mean": 5.0,
            "rnd_var": 6.0,
            "training_steps": 0,
            "learn_step": 0,
            "best_score": 0.0,
            "obs_size": OBS_SIZE,
        },
        path,
    )
    mismatch = TorchDQNAgent(rnd_lambda=0.1)
    kept_pred = {k: v.clone() for k, v in mismatch.rnd_pred.state_dict().items()}
    kept_target = {k: v.clone() for k, v in mismatch.rnd_target.state_dict().items()}
    assert mismatch.load_weights(path)
    for k, v in kept_pred.items():
        assert torch.equal(mismatch.rnd_pred.state_dict()[k], v), k
    for k, v in kept_target.items():
        assert torch.equal(mismatch.rnd_target.state_dict()[k], v), k
    assert (mismatch._rnd_mean, mismatch._rnd_var) == (0.0, 1.0)
print("RND_PRED_MISMATCH_OK")

# --- #1908: a resume says when it overrides the requested --rnd-lr ---
import contextlib  # noqa: E402
import io  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "lr.pt")
    TorchDQNAgent(rnd_lr=1e-3).save_weights(path)
    resumed = TorchDQNAgent(rnd_lr=0.5)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert resumed.load_weights(path)
    assert "restored rnd lr=0.001" in out.getvalue(), out.getvalue()
    assert resumed.rnd_opt.param_groups[0]["lr"] == 1e-3
print("RND_LR_DRIFT_OK")

print("ALL_RND_OK")

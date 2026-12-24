"""Training-loop smokes with synthetic transitions (no live server needed).

Run from the repo root:  python tests/test_training_loops.py
Covers the core learning loops, which had zero repo tests: the linear
online update (ml_client), the shared-farm policy math (ml_botfarm), and
-- where torch is installed -- the DQN store/learn/save cycle
(torch_agents). Torch sections skip cleanly without torch so this file
runs in the offline CI job too.
"""

import os
import random
import sys
import tempfile
import types

sys.path.insert(
    0,
    os.path.join(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
        ),
        "ml",
    ),
)
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml_client import LinearQAgent
from ml_env import N_ACTIONS, OBS_SIZE

random.seed(7)

# --- linear online update: TD error contracts on a repeated transition ---
lin = LinearQAgent(6, 3)
feats = [0.1] * 6
assert lin.act(feats, 0.0, None) == 0  # zeroed weights: greedy takes first valid
assert lin.act(feats, 0.0, [0, 1, 1]) == 1  # mask respected
d1 = lin.update(feats, 0, 2.5, feats, True)
d2 = lin.update(feats, 0, 2.5, feats, True)
assert isinstance(d1, float) and abs(d2) < abs(d1), (d1, d2)
print("LINEAR_UPDATE_OK")


# --- masked bootstrap: update() maxes over mask-valid actions only ---
def _mask_probe(_mask):
    _m = LinearQAgent(4, 3)
    _m.weights = [[10.0] * 4, [0.0] * 4, [0.0] * 4]
    _m.bias = [0.0] * 3
    return _m.update([1, 0, 0, 0], 0, 0.0, [1, 0, 0, 0], False, mask=_mask)


_d_unmasked = _mask_probe([1, 1, 1])
_d_masked = _mask_probe([0, 0, 1])
assert round(_d_unmasked, 3) == -1.0 and round(_d_masked, 3) == -10.0, (
    _d_unmasked,
    _d_masked,
)
print("MASK_BOOTSTRAP_OK")

# --- linear mini training loop: act/update/save/load round-trip ---
tmpdir = tempfile.mkdtemp()
agent = LinearQAgent(OBS_SIZE, N_ACTIONS)
for _step in range(20):
    f = [random.uniform(-1.0, 1.0) for _ in range(OBS_SIZE)]
    nf = [random.uniform(-1.0, 1.0) for _ in range(OBS_SIZE)]
    a = agent.act(f, 0.0, None)
    assert 0 <= a < N_ACTIONS
    agent.update(f, a, random.uniform(-1.0, 1.0), nf, False)
    agent.training_steps += 1
assert agent.training_steps == 20
path = os.path.join(tmpdir, "lin.json")
agent.save(path)
loaded = LinearQAgent(OBS_SIZE, N_ACTIONS)
assert loaded.load(path)
probe = [0.25] * OBS_SIZE
assert loaded.q_values(probe) == agent.q_values(probe)
assert loaded.training_steps == 20
print("LINEAR_LOOP_OK")

# --- shared-farm policy math (no server): epsilon schedule, fitness gate ---
import ml_botfarm as farm_mod  # noqa: E402

farm_mod.BEST_FILE = os.path.join(tmpdir, "best.json")
farm_mod.WEIGHTS_FILE = os.path.join(tmpdir, "farm_weights.json")
args = types.SimpleNamespace(
    name_prefix="T",
    url="ws://x:1",
    scripted="none",
    reward_window=200,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay_steps=100,
    weights=os.path.join(tmpdir, "missing.json"),
    checkpoint_every=50,
    eval_every=9999,
    steps=0,
    bots=2,
)
farm = farm_mod.Farm(args)
assert farm.best_fitness == float("-inf")  # fresh start, no checkpoints
assert farm.epsilon_now() == 1.0
farm.agent.training_steps = 100
assert abs(farm.epsilon_now() - 0.05) < 1e-9  # fully decayed
bot = farm_mod.BotRunner(0, farm)
assert bot.policy is None  # scripted=none -> training path
assert bot.fitness() is None  # not enough recent data yet
bot.recent_rewards = [0.5] * 200
assert bot.fitness() == 0.5
farm.promote(0.5, 10.0)
assert farm.best_fitness == 0.5
import json as _json  # noqa: E402

assert _json.load(open(farm_mod.BEST_FILE))["fitness"] == 0.5
farm.save_weights()
assert os.path.isfile(args.weights)
print("FARM_MATH_OK")

# --- torch DQN store/learn/save (skips cleanly without torch) ---
try:
    sys.path.insert(
        0,
        os.path.join(
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
            ),
            "torch_agents",
        ),
    )
    from dqn_agent import TorchDQNAgent

    HAVE_TORCH = True
except ImportError as e:
    print(f"TORCH_LOOP_SKIP (no torch: {e})")
    HAVE_TORCH = False

if HAVE_TORCH:
    import asyncio as _asyncio

    from torch_farm import TorchFarm

    def _farm_args(_w):
        class _A:
            pass

        _a = _A()
        _a.name_prefix = "T"
        _a.url = "ws://127.0.0.1:9"
        _a.weights = _w
        _a.best_weights = _w + ".best"
        _a.steps = 100
        _a.save_every = 10
        _a.agents = 1
        _a.rnd_lambda = 1.0
        _a.rnd_lambda_min = 0.1
        _a.rnd_decay_steps = 100000
        _a.rnd_lr = 1e-3
        _a.spawn_spread = False
        _a.td_norm = True
        _a.td_clip = 5.0
        return _a

    # sidecar round-trip + corrupt cases (null/list/string) fall back to
    # the model's own lifetime instead of crashing startup
    _fw = os.path.join(tmpdir, "sidecar_w.json")
    _f1 = TorchFarm(_farm_args(_fw))
    _f1.steps = 42
    _f1.agent.t_step = 42
    _asyncio.run(_f1.checkpoint(force=True))
    _f2 = TorchFarm(_farm_args(_fw))
    assert (_f2.steps, _f2.last_save_step) == (42, 42), (_f2.steps, _f2.last_save_step)
    for _bad in ("null", "[1, 2]", '"steps"', "{oops"):
        with open(_fw + ".farm.json", "w") as _bf:
            _bf.write(_bad)
        _fb = TorchFarm(_farm_args(_fw))
        assert (_fb.steps, _fb.last_save_step) == (42, -1), _bad
    print("SIDECAR_OK")

    # --- #2414: the torch CLIs expose the epsilon schedule and fit the run ---
    import dqn_agent as _dqn_mod
    import torch_farm as _farm_cli_mod
    from unittest.mock import patch as _patch

    assert _dqn_mod.epsilon_decay_for_steps(2000) == 2000
    assert _dqn_mod.epsilon_decay_for_steps(10**6) == 50000
    assert _dqn_mod.epsilon_decay_for_steps(0) == 50000

    def _farm_parse(argv):
        with _patch.object(sys, "argv", ["torch_farm.py"] + argv):
            return _farm_cli_mod.parse_args()

    _parsed = _farm_parse(["--steps", "2000"])
    assert _parsed.epsilon_decay_steps == 2000, _parsed.epsilon_decay_steps
    assert (_parsed.epsilon_start, _parsed.epsilon_end) == (1.0, 0.05), _parsed
    assert _farm_parse(["--steps", "0"]).epsilon_decay_steps == 50000
    assert (
        _farm_parse(
            [
                "--epsilon-start",
                "0.9",
                "--epsilon-end",
                "0.1",
                "--epsilon-decay-steps",
                "123",
            ]
        ).epsilon_decay_steps
        == 123
    )

    _cli = {}

    class _CliAgent:
        def __init__(self, **kwargs):
            _cli.update(kwargs)
            self.weights = None
            self.run = None

        async def train(self, **kwargs):
            pass

    with (
        _patch.object(_dqn_mod, "TorchDQNAgent", _CliAgent),
        _patch.object(_dqn_mod, "load_startup_weights", lambda agent: None),
        _patch.object(_dqn_mod.asyncio, "run", lambda coro: coro.close()),
        _patch.object(
            sys, "argv", ["dqn_agent.py", "--steps", "2000", "--no-run-record"]
        ),
    ):
        _dqn_mod.main()
    assert _cli["epsilon_decay_steps"] == 2000, _cli
    assert (_cli["epsilon_start"], _cli["epsilon_end"]) == (1.0, 0.05), _cli
    print("EPSILON_SCHEDULE_CLI_OK")
    tagent = TorchDQNAgent(replay_size=64, batch_size=8)
    assert 0 <= tagent.act([0.0] * OBS_SIZE, 0.0, None) < N_ACTIONS
    assert tagent.rnd_bonus([0.0] * OBS_SIZE) >= 0.0
    # A negative running variance must not reach the square root (#1790).
    _clamp = TorchDQNAgent(replay_size=64, batch_size=8)
    _clamp._rnd_var = -1.0
    assert _clamp.rnd_bonus([0.0] * OBS_SIZE) >= 0.0
    for _ in range(64):
        tagent.store(
            {
                "state": [random.uniform(-1.0, 1.0) for _ in range(OBS_SIZE)],
                "action": random.randrange(N_ACTIONS),
                "reward": random.uniform(-1.0, 1.0),
                "next_state": [random.uniform(-1.0, 1.0) for _ in range(OBS_SIZE)],
                "done": False,
                "gold_delta": 0.0,
                "loot_delta": 0.0,
                "market_pnl": 0.0,
                "quest_reward": 0.0,
                "quest_intrinsic": 0.0,
                "rnd_bonus": 0.0,
            }
        )
    tagent.t_step = 64
    losses = tagent.learn()
    assert set(losses) == {
        "td",
        "gold",
        "loot",
        "market",
        "quest",
        "rnd",
        "adv_scale",
        "adv_clip_frac",
    }, losses
    assert all(isinstance(v, float) for v in losses.values()), losses
    tpath = os.path.join(tmpdir, "torch.pt")
    tagent.save_weights(tpath)
    tloaded = TorchDQNAgent(replay_size=64, batch_size=8)
    assert tloaded.load_weights(tpath)
    assert (
        tloaded.q.q_head.bias.detach().tolist()
        == tagent.q.q_head.bias.detach().tolist()
    )
    print("TORCH_LOOP_OK")

    # --- RND curiosity schedule: linear start->floor over
    # rnd_decay_steps by t_step; zero start disables entirely.
    _ragent = TorchDQNAgent(rnd_lambda=1.0, rnd_lambda_min=0.1, rnd_decay_steps=100)
    _ragent.t_step = 0
    assert _ragent._rnd_weight() == 1.0
    _ragent.t_step = 50
    assert abs(_ragent._rnd_weight() - 0.55) < 1e-9
    _ragent.t_step = 1000
    assert abs(_ragent._rnd_weight() - 0.1) < 1e-9
    _zagent = TorchDQNAgent(rnd_lambda=0.0)
    _zagent.t_step = 1000
    assert _zagent._rnd_weight() == 0.0
    print("RND_SCHEDULE_OK")

    # --- TD target excludes turn-in points: quest_reward already lives
    # inside the score-delta reward, so adding it again double-counts
    # quest chains ~2x (#378). gamma/lambdas zeroed => target == reward.
    # Seeded so the replay sample (and fresh nets) are reproducible.
    from unittest.mock import patch as _patch

    import torch as _torch

    random.seed(1234)
    _torch.manual_seed(1234)
    dagent = TorchDQNAgent(replay_size=16, batch_size=8)
    dagent.gamma = 0.0
    dagent.intrinsic_lambda = 0.0
    dagent.rnd_lambda = 0.0
    for _ in range(16):
        dagent.store(
            {
                "state": [0.1] * OBS_SIZE,
                "action": 0,
                "reward": 1.0,
                "next_state": [0.1] * OBS_SIZE,
                "done": False,
                "gold_delta": 0.0,
                "loot_delta": 0.0,
                "market_pnl": 0.0,
                "quest_reward": 100.0,
                "quest_intrinsic": 0.0,
                "rnd_bonus": 0.0,
            }
        )
    dagent.t_step = 16
    # Isolate the target arithmetic from #416b's advantage conditioning:
    # with normalization off and gamma=0 the fit target is the raw TD target,
    # which for reward=1.0 must be exactly 1.0 -- no quest_reward.
    dagent.td_norm = False
    _seen = {}
    _real_smooth = _torch.nn.functional.smooth_l1_loss

    def _spy(inp, tgt, *a, **k):
        _seen["tgt"] = tgt.detach().clone()
        return _real_smooth(inp, tgt, *a, **k)

    with _patch.object(_torch.nn.functional, "smooth_l1_loss", _spy):
        dlosses = dagent.learn()
    assert _seen, "td loss never computed"
    assert _torch.allclose(_seen["tgt"], _torch.ones_like(_seen["tgt"])), _seen["tgt"]
    # ... while the nonzero quest_reward still supervises the aux quest
    # head (quest shapes representation only, post-#378).
    assert dlosses["quest"] > 0.0, dlosses

    # #378 still holds with #416b on: the normalized fit stays anchored to
    # q, so a 100-point quest bonus cannot leak into the TD signal either.
    dagent2 = TorchDQNAgent(replay_size=16, batch_size=8)
    dagent2.gamma = 0.0
    dagent2.intrinsic_lambda = 0.0
    dagent2.rnd_lambda = 0.0
    dagent2.td_norm = True
    for _ in range(16):
        dagent2.store(
            {
                "state": [0.1] * OBS_SIZE,
                "action": 0,
                "reward": 1.0,
                "next_state": [0.1] * OBS_SIZE,
                "done": False,
                "gold_delta": 0.0,
                "loot_delta": 0.0,
                "market_pnl": 0.0,
                "quest_reward": 100.0,
                "quest_intrinsic": 0.0,
                "rnd_bonus": 0.0,
            }
        )
    dagent2.t_step = 16
    _seen2 = {}

    def _spy2(inp, tgt, *a, **k):
        _seen2["tgt"] = tgt.detach().clone()
        return _real_smooth(inp, tgt, *a, **k)

    with _patch.object(_torch.nn.functional, "smooth_l1_loss", _spy2):
        _l2 = dagent2.learn()
    assert _seen2, "normalized td loss never computed"
    assert (
        _seen2["tgt"].abs().max() < 5.0 + 1e-3
    ), f"normalized fit must stay inside the clip: {_seen2['tgt']}"
    print("TD_DEDUP_OK")

    # --- #991: the Bellman bootstrap must max over next-state valid
    # actions only. Target Q: action 0 = 100 (masked out), action 1 = 10,
    # action 2 = 5. gamma = 0.5, reward = 0, td_norm off => fit target is
    # exactly gamma * bootstrap.
    def _masked_target(mask, done=False, omit_mask=False):
        probe = TorchDQNAgent(replay_size=16, batch_size=8)
        probe.gamma = 0.5
        probe.intrinsic_lambda = 0.0
        probe.rnd_lambda = 0.0
        probe.td_norm = False
        with _torch.no_grad():
            probe.target.q_head.weight.zero_()
            probe.target.q_head.bias.zero_()
            probe.target.q_head.bias[0].fill_(100.0)
            probe.target.q_head.bias[1].fill_(10.0)
            probe.target.q_head.bias[2].fill_(5.0)
            probe.q.q_head.weight.zero_()
            probe.q.q_head.bias.zero_()
        for _ in range(8):
            row = {
                "state": [0.1] * OBS_SIZE,
                "action": 0,
                "reward": 0.0,
                "next_state": [0.1] * OBS_SIZE,
                "done": done,
            }
            if not omit_mask:
                row["next_mask"] = list(mask)
            probe.store(row)
        seen = {}
        real_loss = _torch.nn.functional.smooth_l1_loss

        def spy(inp, tgt, *a, **k):
            seen["tgt"] = tgt.detach().clone()
            return real_loss(inp, tgt, *a, **k)

        with _patch.object(_torch.nn.functional, "smooth_l1_loss", spy):
            probe.learn()
        assert seen, "td loss never computed"
        return seen["tgt"]

    _all_valid = [1] * N_ACTIONS
    _masked = [0, 1] + [1] * (N_ACTIONS - 2)
    # Negative control: with no mask the 100-value invalid action wins.
    assert _torch.allclose(
        _masked_target(_all_valid), _torch.full((8,), 50.0)
    ), "unmasked bootstrap must still take the invalid action"
    # Regression: the same 100-value action is excluded in the next state.
    assert _torch.allclose(
        _masked_target(_masked), _torch.full((8,), 5.0)
    ), "masked invalid action must not set the TD target"
    # Terminal and no-valid-action rows have no reachable future.
    assert _torch.allclose(
        _masked_target(_all_valid, done=True), _torch.zeros(8)
    ), "terminal transition must not bootstrap"
    assert _torch.allclose(
        _masked_target([0] * N_ACTIONS), _torch.zeros(8)
    ), "no-valid-action state must not bootstrap from -inf"
    # Legacy replay rows without a mask keep the old all-valid behaviour.
    assert _torch.allclose(
        _masked_target(_all_valid, omit_mask=True), _torch.full((8,), 50.0)
    ), "mask-less transitions must stay loadable"
    print("MASKED_BELLMAN_OK")

    # --- #991: both replay writers supply the post-step action mask. The
    # farm is checked against a different act-time mask so a reused mask
    # cannot pass by accident.
    import torch_farm as _farm_mod  # noqa: E402

    class _MaskEnv:
        def __init__(self):
            self.masks = [_all_valid, _masked]
            self.calls = 0

        def valid_action_mask(self):
            mask = self.masks[min(self.calls, len(self.masks) - 1)]
            self.calls += 1
            return list(mask)

        async def step(self, action):
            return (
                {"gold_raw": 0.0, "inv_names": [], "score_raw": 1.0, "room_id": "x"},
                0.0,
                True,
                {},
            )

        async def close(self):
            pass

    class _MaskAgent:
        def __init__(self):
            self.stored = []
            self.acts = []
            self.t_step = 0
            self.rnd_lambda = 0.0
            self.intrinsic_accept = 0.1
            self.intrinsic_progress = 0.2

        def _epsilon(self):
            return 0.0

        def act(self, features, epsilon, mask):
            self.acts.append(list(mask))
            return 0

        def _rnd_weight(self):
            return 0.0

        def store(self, transition):
            self.stored.append(transition)

        def learn(self):
            pass

    env = _MaskEnv()
    agent = _MaskAgent()
    reserves = []

    def _reserve_step():
        reserves.append(1)
        return len(reserves) == 1

    async def _checkpoint(force=False):
        pass

    farm = types.SimpleNamespace(
        stop=_asyncio.Event(),
        agent=agent,
        args=types.SimpleNamespace(
            name_prefix="T", url="ws://127.0.0.1:9", reward_formula=None
        ),
        reserve_step=_reserve_step,
        checkpoint=_checkpoint,
        last_best_score=100.0,
        run=None,
        spawn_room_for=lambda index: None,
    )

    async def _fake_reset(self):
        self.features = [0.0] * OBS_SIZE
        self.obs = {"gold_raw": 0.0, "inv_names": [], "score_raw": 0.0}

    with (
        _patch.object(_farm_mod, "TextMMOEnv", lambda *a, **k: env),
        _patch.object(_farm_mod, "flatten_obs", lambda obs: [0.0] * OBS_SIZE),
        _patch.object(_farm_mod.Runner, "reset", _fake_reset),
    ):
        runner = _farm_mod.Runner(0, farm)
        _asyncio.run(runner.run())
    assert len(agent.stored) == 1, agent.stored
    assert agent.acts[0] == _all_valid, agent.acts
    assert agent.stored[0]["next_mask"] == _masked, agent.stored[0]
    print("FARM_NEXT_MASK_OK")

    # --- #1423: an interrupted train() closes the env and fails the run ---
    import dqn_agent as _dqn_mod

    class _InterruptEnv:
        def __init__(self, *a, **k):
            self.closed = False

        def valid_action_mask(self):
            return [True]

        async def step(self, action):
            raise _asyncio.CancelledError("interrupt")

        async def close(self):
            self.closed = True

    class _Run:
        def __init__(self):
            self.manifest = {"status": "running"}
            self.finished = []

        def record(self, **metrics):
            pass

        def finish(self, status="finished", **extra):
            self.manifest["status"] = status
            self.finished.append((status, extra))

    _ienv, _irun = _InterruptEnv(), _Run()
    _iagent = TorchDQNAgent(replay_size=8, batch_size=4)
    _iagent.run = _irun
    _iagent.act = lambda feats, eps, mask: 0

    async def _ireset(env):
        return {"score_raw": 0.0, "gold_raw": 0.0, "inv_names": []}

    _iagent.reset_env = _ireset
    try:
        with (
            _patch.object(_dqn_mod, "TextMMOEnv", lambda *a, **k: _ienv),
            _patch.object(_dqn_mod, "flatten_obs", lambda obs: [0.0] * OBS_SIZE),
        ):
            _asyncio.run(_iagent.train(total_steps=3))
    except _asyncio.CancelledError:
        pass
    else:
        raise AssertionError("train() swallowed the interrupt")
    assert _ienv.closed, "interrupted train() leaked the env"
    assert _irun.manifest["status"] == "failed", _irun.manifest
    assert _irun.finished and "CancelledError" in _irun.finished[0][1]["error"]
    print("TRAIN_INTERRUPT_OK")

    # --- #1512: the single-agent loop seeds its peak from the best file, so a
    # crash between saves cannot make a later worse score overwrite it.
    import checkpoint as _ckpt

    class _ScoringEnv:
        def valid_action_mask(self):
            return [True] * N_ACTIONS

        async def step(self, action):
            return (
                {"score_raw": 450.0, "gold_raw": 0.0, "inv_names": []},
                0.0,
                False,
                {},
            )

        async def close(self):
            pass

    with tempfile.TemporaryDirectory() as tmp:
        best = os.path.join(tmp, "ml_best.json")
        peak = TorchDQNAgent(replay_size=8, batch_size=4)
        peak.best_score = 500.0
        peak.save_weights(best)
        agent = TorchDQNAgent(replay_size=8, batch_size=4)
        agent.best_score = 400.0
        agent.act = lambda feats, eps, mask: 0
        env = _ScoringEnv()

        async def _scoring_reset(env):
            return {"score_raw": 0.0, "gold_raw": 0.0, "inv_names": []}

        agent.reset_env = _scoring_reset
        _real_save = agent.save_weights

        def _redirected(path=None):
            return _real_save(path or os.path.join(tmp, "w.json"))

        agent.save_weights = _redirected
        with (
            _patch.object(_dqn_mod, "BEST_WEIGHTS", best),
            _patch.object(_dqn_mod, "TextMMOEnv", lambda *a, **k: env),
            _patch.object(_dqn_mod, "flatten_obs", lambda obs: [0.0] * OBS_SIZE),
        ):
            _asyncio.run(agent.train(total_steps=1, save_every=1))
        assert agent.best_score == 500.0, agent.best_score
        assert _ckpt.read_best_score(best) == 500.0
    print("TRAIN_BEST_PEAK_OK")

    # --- #1733: a peak between save boundaries is still the saved best ---
    class _SeqScoringEnv:
        def __init__(self, scores):
            self.scores = list(scores)

        def valid_action_mask(self):
            return [True] * N_ACTIONS

        async def step(self, action):
            score = self.scores.pop(0)
            return (
                {"score_raw": score, "gold_raw": 0.0, "inv_names": []},
                0.0,
                False,
                {},
            )

        async def close(self):
            pass

    with tempfile.TemporaryDirectory() as tmp:
        best = os.path.join(tmp, "ml_best.json")
        agent = TorchDQNAgent(replay_size=8, batch_size=4)
        agent.act = lambda feats, eps, mask: 0
        env = _SeqScoringEnv([100.0, 3.0])

        async def _seq_reset(env):
            return {"score_raw": 0.0, "gold_raw": 0.0, "inv_names": []}

        agent.reset_env = _seq_reset
        _real_save = agent.save_weights

        def _redirected(path=None):
            return _real_save(path or os.path.join(tmp, "w.json"))

        agent.save_weights = _redirected
        with (
            _patch.object(_dqn_mod, "BEST_WEIGHTS", best),
            _patch.object(_dqn_mod, "TextMMOEnv", lambda *a, **k: env),
            _patch.object(_dqn_mod, "flatten_obs", lambda obs: [0.0] * OBS_SIZE),
        ):
            _asyncio.run(agent.train(total_steps=2, save_every=2))
        assert agent.best_score == 100.0, agent.best_score
        assert _ckpt.read_best_score(best) == 100.0
    print("TRAIN_BEST_BETWEEN_BOUNDARIES_OK")

    def _truncated_bootstrap_loss(truncated):
        import torch as _torch

        _a = TorchDQNAgent(replay_size=4, batch_size=1, gamma=0.9, td_norm=False)
        _a.target.get_q = lambda states: _torch.full(
            (len(states), N_ACTIONS), 10.0, dtype=_torch.float32
        )
        _a.store(
            {
                "state": [0.0] * OBS_SIZE,
                "action": 0,
                "reward": 0.0,
                "next_state": [0.0] * OBS_SIZE,
                "done": True,
                "truncated": truncated,
            }
        )
        return _a.learn()["td"]

    _trunc_td = _truncated_bootstrap_loss(True)
    _terminal_td = _truncated_bootstrap_loss(False)
    assert _trunc_td > 1.0 and _terminal_td < 0.01, (_trunc_td, _terminal_td)
    print("TRUNCATED_TD_BOOTSTRAP_OK")

print("ALL_TRAINING_LOOPS_OK")

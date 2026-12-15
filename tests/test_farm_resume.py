"""Farm checkpoint resume (#231): no server needed.

Run from the repo root:  python tests/test_farm_resume.py
Covers: Farm.save_weights round-trips training_steps (and dims/version)
so a restarted farm resumes the epsilon schedule instead of jumping
back to epsilon_start. Also covers TorchFarm checkpoint/resume: farm
steps and best_score survive restart (torch-gated, skips without torch).
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile

sys.path.insert(
    0,
    os.path.join(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
        ),
        "ml",
    ),
)

import ml_botfarm
from ml_botfarm import Farm


def _args(weights):
    return argparse.Namespace(
        weights=weights,
        checkpoint_every=200,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=5000,
        bots=1,
    )


def test_save_resumes_epsilon():
    with tempfile.TemporaryDirectory() as tmp:
        w = os.path.join(tmp, "ml_weights.json")
        ml_botfarm.WEIGHTS_FILE = w
        ml_botfarm.BEST_FILE = os.path.join(tmp, "ml_best.json")
        farm = Farm(_args(w))
        farm.agent.training_steps = 2500  # halfway through decay
        eps_before = farm.epsilon_now()
        assert 0.05 < eps_before < 1.0, eps_before
        farm.save_weights()
        # Fresh farm on the same file resumes, not restarts.
        farm2 = Farm(_args(w))
        assert farm2.agent.training_steps == 2500, farm2.agent.training_steps
        assert abs(farm2.epsilon_now() - eps_before) < 1e-9
        print(f"FARM_RESUME_OK (steps=2500 eps={eps_before:.3f})")


test_save_resumes_epsilon()


def test_best_meta_is_auxiliary():
    # #1944: the best file is a hint, not a contract. A malformed one must
    # not abort startup or poison the evaluator's peak comparison.
    with tempfile.TemporaryDirectory() as tmp:
        w = os.path.join(tmp, "ml_weights.json")
        best = os.path.join(tmp, "ml_best.json")
        ml_botfarm.WEIGHTS_FILE = w
        ml_botfarm.BEST_FILE = best
        Farm(_args(w)).save_weights()
        for bad in (
            "[1]",
            "[" * 200000,
            '{"fitness": "high"}',
            '{"fitness": NaN}',
            '{"fitness": %s}' % ("9" * 400),
            '{"fitness": true, "best_score": false}',
            '{"best_score": "high"}',
        ):
            with open(best, "w") as f:
                f.write(bad)
            farm = Farm(_args(w))
            assert farm.best_fitness == float("-inf"), (bad, farm.best_fitness)
            assert farm.best_score == float("-inf"), (bad, farm.best_score)
            assert max([1.0]) > farm.best_fitness + 1e-6
        with open(best, "wb") as f:
            f.write(b"\x81")
        assert Farm(_args(w)).best_fitness == float("-inf")
        os.remove(best)
        os.makedirs(best)
        try:
            assert Farm(_args(w)).best_fitness == float("-inf")
        finally:
            os.rmdir(best)
        with open(best, "w") as f:
            json.dump({"fitness": 1.5, "best_score": 3.0}, f)
        farm = Farm(_args(w))
        assert (farm.best_fitness, farm.best_score) == (1.5, 3.0)
        print("FARM_BEST_META_OK")


test_best_meta_is_auxiliary()

# --- TorchFarm save/resume: steps + best_score survive restart ---
# Torch-gated (HAVE_TORCH pattern like tests/test_training_loops.py):
# importing torch_farm pulls in torch via dqn_agent, so skip cleanly
# where torch is not installed.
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
    from torch_farm import TorchFarm

    HAVE_TORCH = True
except ImportError as e:
    print(f"TORCH_FARM_RESUME_SKIP (no torch: {e})")
    HAVE_TORCH = False

if HAVE_TORCH:

    def _torch_args(weights, best):
        return argparse.Namespace(
            name_prefix="T",
            url="ws://127.0.0.1:9",
            weights=weights,
            best_weights=best,
            steps=0,
            save_every=10,
            agents=2,
            rnd_lambda=1.0,
            rnd_lambda_min=0.1,
            rnd_decay_steps=100000,
            rnd_lr=1e-3,
            spawn_spread=False,
            td_norm=True,
            td_clip=5.0,
        )

    def test_torchfarm_resume():
        with tempfile.TemporaryDirectory() as tmp:
            w = os.path.join(tmp, "farm.pt")
            b = os.path.join(tmp, "farm_best.pt")
            farm = TorchFarm(_torch_args(w, b))
            # A couple of reserved steps in flight at save time is normal.
            farm.steps = 2501
            farm.agent.t_step = 2500
            farm.agent.best_score = 12.5
            farm.last_best_score = 12.5
            asyncio.run(farm.checkpoint(force=True))
            resumed = TorchFarm(_torch_args(w, b))
            assert resumed.steps == 2501, resumed.steps
            assert resumed.last_save_step == 2501, resumed.last_save_step
            assert resumed.agent.t_step == 2500, resumed.agent.t_step
            assert resumed.agent.best_score == 12.5, resumed.agent.best_score
            assert resumed.last_best_score == 12.5, resumed.last_best_score
            print("TORCHFARM_RESUME_OK (steps=2501 t_step=2500 best=12.5)")

    def test_torchfarm_ignores_sidecar_without_weights():
        # A sidecar that outlived its weights used to stop the farm on the
        # first reserve_step, training nothing (#1418).
        with tempfile.TemporaryDirectory() as tmp:
            w = os.path.join(tmp, "farm.pt")
            b = os.path.join(tmp, "farm_best.pt")
            with open(w + ".farm.json", "w") as f:
                json.dump({"steps": 1_000_000, "last_save_step": 999_990}, f)
            fresh = TorchFarm(_torch_args(w, b))
            assert (fresh.steps, fresh.last_save_step) == (0, -1), (
                fresh.steps,
                fresh.last_save_step,
            )
            assert fresh.reserve_step()
            print("TORCHFARM_STALE_SIDECAR_OK")

    def test_torchfarm_model_lifetime_is_a_floor():
        # When the sidecar lags the model it is stale: its save mark would
        # also suppress the next checkpoint (#1418).
        with tempfile.TemporaryDirectory() as tmp:
            w = os.path.join(tmp, "farm.pt")
            b = os.path.join(tmp, "farm_best.pt")
            farm = TorchFarm(_torch_args(w, b))
            farm.agent.t_step = 7
            asyncio.run(farm.checkpoint(force=True))
            with open(w + ".farm.json", "w") as f:
                json.dump({"steps": 3, "last_save_step": 3}, f)
            resumed = TorchFarm(_torch_args(w, b))
            assert resumed.steps == 7, resumed.steps
            assert resumed.last_save_step == -1, resumed.last_save_step
            print("TORCHFARM_LIFETIME_FLOOR_OK")

    def test_torchfarm_resume_keeps_best_peak():
        # A crash between the best save and the next primary save leaves the
        # primary's best_score behind the best file. Resume must adopt the
        # peak, or a later worse score overwrites the best weights (#1512).
        with tempfile.TemporaryDirectory() as tmp:
            w = os.path.join(tmp, "farm.pt")
            b = os.path.join(tmp, "farm_best.pt")
            peak = TorchFarm(_torch_args(w, b))
            peak.agent.best_score = 500.0
            peak.last_best_score = 500.0
            asyncio.run(peak.checkpoint(force=True))
            with open(w, "rb") as src, open(b, "wb") as dst:
                dst.write(src.read())
            lagging = TorchFarm(_torch_args(w, b))
            lagging.agent.best_score = 400.0
            lagging.last_best_score = 400.0
            asyncio.run(lagging.checkpoint(force=True))

            resumed = TorchFarm(_torch_args(w, b))
            assert resumed.agent.best_score == 500.0, resumed.agent.best_score
            assert resumed.last_best_score == 500.0, resumed.last_best_score
            resumed._apply_best(450.0)
            assert resumed.last_best_score == 500.0, resumed.last_best_score
            # The best file itself must still hold the peak.
            assert TorchFarm(_torch_args(w, b)).agent.best_score == 500.0
            print("TORCHFARM_BEST_PEAK_OK")

    def test_torchfarm_keeps_sidecar_ahead_by_lost_steps():
        # Lost-connection steps reserve without advancing t_step, so a
        # sidecar can legitimately lead the model by more than the agent
        # count; a sidecar that names another model is still stale (#1734).
        with tempfile.TemporaryDirectory() as tmp:
            w = os.path.join(tmp, "farm.pt")
            b = os.path.join(tmp, "farm_best.pt")
            farm = TorchFarm(_torch_args(w, b))
            farm.agent.t_step = 100
            farm.steps = 110
            asyncio.run(farm.checkpoint(force=True))
            resumed = TorchFarm(_torch_args(w, b))
            assert resumed.steps == 110, resumed.steps
            assert resumed.last_save_step == 110, resumed.last_save_step
            with open(w + ".farm.json", "w") as f:
                json.dump(
                    {"steps": 1_000, "last_save_step": 1_000, "model_steps": 50}, f
                )
            stale = TorchFarm(_torch_args(w, b))
            assert stale.steps == 100, stale.steps
            print("TORCHFARM_RESERVED_AHEAD_OK")

    def test_torchfarm_ignores_malformed_sidecar():
        # Non-finite counters and deeply nested JSON raise OverflowError and
        # RecursionError, not ValueError, and must not abort startup (#1888).
        with tempfile.TemporaryDirectory() as tmp:
            w = os.path.join(tmp, "farm.pt")
            b = os.path.join(tmp, "farm_best.pt")
            farm = TorchFarm(_torch_args(w, b))
            farm.agent.t_step = 7
            asyncio.run(farm.checkpoint(force=True))
            for bad in (
                '{"steps": Infinity, "last_save_step": 5, "model_steps": 10}',
                "[" * 200000,
            ):
                with open(w + ".farm.json", "w") as f:
                    f.write(bad)
                resumed = TorchFarm(_torch_args(w, b))
                assert resumed.steps == 7, resumed.steps
                assert resumed.last_save_step == -1, resumed.last_save_step
            print("TORCHFARM_MALFORMED_SIDECAR_OK")

    def test_torchfarm_ignores_nan_best():
        # #1946: a nan peak makes every comparison false, so the best file
        # would never be written again after a resume.
        import checkpoint
        from dqn_agent import TorchDQNAgent

        with tempfile.TemporaryDirectory() as tmp:
            w = os.path.join(tmp, "farm.pt")
            b = os.path.join(tmp, "farm_best.pt")
            agent = TorchDQNAgent(rnd_lambda=1.0)
            agent.best_score = float("nan")
            checkpoint.save(agent, w)
            resumed = TorchFarm(_torch_args(w, b))
            assert resumed.last_best_score == float("-inf"), resumed.last_best_score
            resumed._apply_best(999.0)
            assert resumed.last_best_score == 999.0
            assert os.path.exists(b), "best file never written after resume"
            print("TORCHFARM_NAN_BEST_OK")

    test_torchfarm_resume()
    test_torchfarm_keeps_sidecar_ahead_by_lost_steps()
    test_torchfarm_ignores_sidecar_without_weights()
    test_torchfarm_model_lifetime_is_a_floor()
    test_torchfarm_resume_keeps_best_peak()
    test_torchfarm_ignores_malformed_sidecar()
    test_torchfarm_ignores_nan_best()

print("ALL_FARM_RESUME_OK")

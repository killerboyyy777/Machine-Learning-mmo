"""Botfarm checkpoint defects #1211, #1212 and #1213.

Run from the repo root: python tests/test_botfarm_checkpoint_defects.py
No server and no torch needed. The module paths under test stay real; only
their checkpoint targets and the environment are redirected to temp storage.
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
from unittest.mock import patch

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, ROOT)

import ml_botfarm  # noqa: E402
from ml_env import N_ACTIONS, OBS_SIZE  # noqa: E402


def _args(tmp, weights, **overrides):
    values = dict(
        name_prefix="BF",
        url="ws://127.0.0.1:9",
        scripted="none",
        roles=None,
        reward_window=200,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=100,
        weights=weights,
        checkpoint_every=1,
        eval_every=0.01,
        steps=0,
        bots=1,
        run_record=False,
        runs_dir=tmp,
        seed=None,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


class _Env:
    """Enough of TextMMOEnv for a bot to be constructed and closed."""

    def __init__(self, name, **_kwargs):
        self.name = name
        self.closed = 0

    async def reset(self):
        return {"score_raw": 0.0}

    def valid_action_mask(self):
        return [1] * N_ACTIONS

    async def step(self, _action):
        return {"score_raw": 0.0}, 0.0, False, {}

    async def close(self):
        self.closed += 1


class _BoomEnv(_Env):
    """Two good steps, then a failure that is not a connection error."""

    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)
        self.steps = 0

    async def step(self, _action):
        self.steps += 1
        if self.steps > 2:
            raise RuntimeError("step exploded")
        return {"score_raw": float(self.steps)}, 1.0, False, {}


async def _stop_after(farm, delay):
    await asyncio.sleep(delay)
    farm.stop.set()


async def _run_evaluator(farm):
    stopper = asyncio.create_task(_stop_after(farm, 0.05))
    await ml_botfarm.evaluator(farm)
    await stopper


def _manifests(tmp):
    out = []
    for name in os.listdir(tmp):
        path = os.path.join(tmp, name, "run.json")
        if os.path.isfile(path):
            with open(path) as handle:
                out.append(json.load(handle))
    return out


def test_configured_weights_path_governs_save():
    with tempfile.TemporaryDirectory() as tmp:
        weights = os.path.join(tmp, "custom.json")
        default = os.path.join(tmp, "module_default.json")
        with patch.object(ml_botfarm, "WEIGHTS_FILE", default):
            farm = ml_botfarm.Farm(_args(tmp, weights))
            farm.agent.training_steps = 7
            farm.save_weights()
        assert os.path.isfile(weights), weights
        assert not os.path.exists(default), default
        with open(weights) as handle:
            saved = json.load(handle)
        assert saved["training_steps"] == 7, saved
    print("BOTFARM_WEIGHTS_PATH_SAVE_OK")


def test_run_record_points_at_configured_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        weights = os.path.join(tmp, "custom.json")
        default = os.path.join(tmp, "module_default.json")
        with patch.object(ml_botfarm, "WEIGHTS_FILE", default):
            farm = ml_botfarm.Farm(
                _args(tmp, weights, run_record=True, eval_every=0.01)
            )
            asyncio.run(_run_evaluator(farm))
        manifests = _manifests(tmp)
        assert len(manifests) == 1, manifests
        assert manifests[0]["checkpoint"] == weights, manifests[0]["checkpoint"]
    print("BOTFARM_WEIGHTS_PATH_RECORD_OK")


def _evaluator_farm(tmp, scripted):
    best = os.path.join(tmp, "best.json")
    weights = os.path.join(tmp, "weights.json")
    with (
        patch.object(ml_botfarm, "BEST_FILE", best),
        patch.object(ml_botfarm, "WEIGHTS_FILE", weights),
        patch.object(ml_botfarm, "TextMMOEnv", _Env),
    ):
        farm = ml_botfarm.Farm(
            _args(
                tmp,
                weights,
                scripted=scripted,
                bots=1,
                checkpoint_every=1,
            )
        )
        farm.bots = [ml_botfarm.BotRunner(0, farm)]
        farm.bots[0].recent_rewards = [1.0] * 200
        farm.bots[0].score = 42.0
        farm.steps = 5
        asyncio.run(_run_evaluator(farm))
    return farm, best


def test_scripted_run_cannot_promote_rl_weights():
    with tempfile.TemporaryDirectory() as tmp:
        farm, best = _evaluator_farm(tmp, "gather")
        assert not os.path.exists(best), best
        assert farm.best_fitness == float("-inf"), farm.best_fitness
    print("BOTFARM_SCRIPTED_NO_PROMOTE_OK")


def test_rl_run_still_promotes_best():
    with tempfile.TemporaryDirectory() as tmp:
        farm, best = _evaluator_farm(tmp, "none")
        assert os.path.isfile(best), best
        with open(best) as handle:
            promoted = json.load(handle)
        assert promoted["fitness"] == 1.0, promoted
        assert farm.best_fitness == 1.0, farm.best_fitness
    print("BOTFARM_RL_PROMOTE_OK")


def test_runner_failure_saves_latest_and_records_failure():
    with tempfile.TemporaryDirectory() as tmp:
        weights = os.path.join(tmp, "custom.json")
        default = os.path.join(tmp, "module_default.json")
        envs = []

        def env_factory(name, **kwargs):
            env = _BoomEnv(name, **kwargs)
            envs.append(env)
            return env

        argv = [
            "ml_botfarm.py",
            "--bots",
            "1",
            "--weights",
            weights,
            "--runs-dir",
            tmp,
            "--eval-every",
            "0.01",
            "--checkpoint-every",
            "1",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(ml_botfarm, "WEIGHTS_FILE", default),
            patch.object(ml_botfarm, "TextMMOEnv", env_factory),
            patch.object(ml_botfarm, "flatten_obs", lambda _obs: [0.0] * OBS_SIZE),
        ):
            try:
                asyncio.run(ml_botfarm.main())
            except SystemExit as exc:
                code = exc.code
            except Exception as exc:
                code = f"exception: {exc!r}"
            else:
                code = None

        assert code == 1, code
        assert os.path.isfile(weights), weights
        assert not os.path.exists(default), default
        with open(weights) as handle:
            saved = json.load(handle)
        assert saved["training_steps"] == 2, saved
        assert len(envs) == 1, envs
        assert envs[0].closed == 1, envs[0].closed
        manifests = _manifests(tmp)
        assert len(manifests) == 1, manifests
        assert manifests[0]["status"] == "failed", manifests[0]
        assert "RuntimeError: step exploded" in manifests[0]["error"], manifests[0]
    print("BOTFARM_RUNNER_FAILURE_OK")


if __name__ == "__main__":
    test_configured_weights_path_governs_save()
    test_run_record_points_at_configured_checkpoint()
    test_scripted_run_cannot_promote_rl_weights()
    test_rl_run_still_promotes_best()
    test_runner_failure_saves_latest_and_records_failure()
    print("ALL_BOTFARM_CHECKPOINT_DEFECTS_OK")

"""Checkpoint and device policy unit tests (architecture candidate 7).

Run from the repo root: python tests/test_checkpoint_policy.py
The device, sidecar and reconcile checks are stdlib only. The checkpoint
round-trip needs torch: it covers the save schema and the RND restore chain
once, through the checkpoint module's interface.
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "torch_agents"))

import checkpoint  # noqa: E402
from distributed import DistributedConfig  # noqa: E402
from ml_env import N_ACTIONS, OBS_SIZE  # noqa: E402


def _tmp_leftovers(path):
    """Temp files a save of `path` left behind, whatever the writer suffix."""
    folder = os.path.dirname(path) or "."
    stem = os.path.basename(path)
    return [
        name
        for name in os.listdir(folder)
        if name.startswith(stem + ".") and name.endswith(".tmp")
    ]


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
    # A zero window is zero tolerance: only an exact match is accepted.
    assert checkpoint.read_farm_state(weights, 104, 0) == (104, 104)
    assert checkpoint.read_farm_state(weights, 103, 0) is None
    # Foreign or torn sidecars are ignored, not raised.
    for payload in ("[1]", "{", '{"steps": "x"}'):
        with open(checkpoint.sidecar_path(weights), "w") as handle:
            handle.write(payload)
        assert checkpoint.read_farm_state(weights, 100, 4) is None, payload
    print("SIDECAR_WINDOW_OK")


def test_sidecar_write_is_atomic(tmp):
    # #1798: a failed write keeps the last good counters readable.
    weights = os.path.join(tmp, "atomic.pt")
    checkpoint.write_farm_state(weights, 104)
    real_dump = json.dump

    def failing_dump(obj, fp, *args, **kwargs):
        fp.write('{"steps": 10')
        raise OSError(28, "No space left on device")

    json.dump = failing_dump
    try:
        checkpoint.write_farm_state(weights, 108)
    finally:
        json.dump = real_dump
    assert checkpoint.read_farm_state(weights, 104, 0) == (104, 104)
    assert not [n for n in os.listdir(tmp) if n.endswith(".tmp")]
    print("SIDECAR_ATOMIC_OK")


def test_sidecar_temp_is_per_writer(tmp):
    # #1909: two overlapping writes must not share one temp file.
    import threading

    weights = os.path.join(tmp, "concurrent.pt")
    barrier = threading.Barrier(2)
    seen = []
    lock = threading.Lock()
    real_dump = json.dump

    def slow_dump(obj, fp, *args, **kwargs):
        with lock:
            seen.append(fp.name)
        barrier.wait(5)
        return real_dump(obj, fp, *args, **kwargs)

    errors = []

    def writer(steps):
        try:
            checkpoint.write_farm_state(weights, steps, model_steps=steps)
        except BaseException as exc:
            errors.append(exc)

    json.dump = slow_dump
    try:
        threads = [threading.Thread(target=writer, args=(n,)) for n in (100, 150)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
    finally:
        json.dump = real_dump
    assert not errors, errors
    assert len(seen) == 2, seen
    assert len(set(seen)) == 2, seen
    with open(checkpoint.sidecar_path(weights)) as handle:
        payload = json.load(handle)
    assert payload["steps"] in (100, 150), payload
    assert payload["last_save_step"] == payload["steps"], payload
    assert payload["model_steps"] == payload["steps"], payload
    print("SIDECAR_PER_WRITER_OK")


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


def test_frozen_dims():
    # The 1.x checkpoint contract (#1493): changing either is a 2.0 change.
    assert (OBS_SIZE, N_ACTIONS) == (228, 69), (OBS_SIZE, N_ACTIONS)
    print("FROZEN_DIMS_OK")


def test_unversioned_is_format_one():
    """#1640: a payload without format_version is format 1, not current."""
    from unittest.mock import patch

    import versioning

    agent = SimpleNamespace(her=False)
    ckpt = {"obs_size": OBS_SIZE, "n_actions": N_ACTIONS}
    assert checkpoint._refusal(agent, ckpt) is None
    # On the next schema bump the unversioned payload must be refused.
    with patch.object(versioning, "CHECKPOINT_FORMAT_VERSION", 2):
        reason = checkpoint._refusal(agent, ckpt)
    assert reason and "format_version" in reason, reason
    print("UNVERSIONED_FORMAT_ONE_OK")


def test_legacy_json_resume(tmp):
    """#1649: a pre-rename .json checkpoint still resumes a .pt default."""
    weights = os.path.join(tmp, "ml_farm_weights.pt")
    legacy = os.path.join(tmp, "ml_farm_weights.json")
    assert not checkpoint.weights_present(weights)
    with open(legacy, "w", encoding="utf-8") as handle:
        handle.write("{}")
    assert checkpoint.weights_present(weights)
    # The sidecar written beside the legacy run is read through the .pt name.
    checkpoint.write_farm_state(legacy, 104)
    assert checkpoint.read_farm_state(weights, 100, 4) == (104, 104)
    # Once the .pt file exists it wins, and so does its own sidecar.
    with open(weights, "w", encoding="utf-8") as handle:
        handle.write("{}")
    checkpoint.write_farm_state(weights, 108)
    assert checkpoint.read_farm_state(weights, 104, 4) == (108, 108)
    print("LEGACY_JSON_RESUME_OK")


try:
    import torch  # noqa: E402
    from dqn_agent import TorchDQNAgent, epsilon_decay_for_steps  # noqa: E402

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
        "epsilon_start",
        "epsilon_end",
        "epsilon_decay_steps",
        "training_steps",
        "learn_step",
        "best_score",
        "format_version",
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

    def test_save_fsyncs_before_replace(tmp):
        path = os.path.join(tmp, "fsync.pt")
        calls = []
        real_fsync, real_replace = os.fsync, os.replace

        def record_fsync(fd):
            calls.append("fsync")
            return real_fsync(fd)

        def record_replace(src, dst):
            calls.append("replace")
            return real_replace(src, dst)

        os.fsync, os.replace = record_fsync, record_replace
        try:
            checkpoint.save(TorchDQNAgent(rnd_lambda=0.0), path)
        finally:
            os.fsync, os.replace = real_fsync, real_replace
        assert calls.index("fsync") < calls.index("replace"), calls
        print("SAVE_FSYNC_OK")

    def test_save_removes_tmp_when_replace_fails(tmp):
        agent = TorchDQNAgent()
        target = os.path.join(tmp, "not-a-file")
        os.makedirs(target)
        try:
            checkpoint.save(agent, target)
        except OSError:
            pass
        else:
            raise AssertionError("save over a directory must fail")
        assert not _tmp_leftovers(target), "orphaned .tmp checkpoint"
        print("SAVE_TMP_CLEANUP_OK")

    def test_save_removes_tmp_when_serialize_fails(tmp):
        agent = TorchDQNAgent()
        target = os.path.join(tmp, "torn.pt")

        def torn_save(payload, path):
            with open(path, "wb") as handle:
                handle.write(b"partial")
            raise OSError("disk full")

        real_save = torch.save
        torch.save = torn_save
        try:
            try:
                checkpoint.save(agent, target)
            except OSError:
                pass
            else:
                raise AssertionError("a failed torch.save must surface")
        finally:
            torch.save = real_save
        assert not _tmp_leftovers(target), "orphaned .tmp checkpoint"
        assert not os.path.exists(target)
        print("SAVE_TMP_CLEANUP_ON_SERIALIZE_FAILURE_OK")

    def test_save_retries_a_locked_destination(tmp):
        # #2017: on Windows a reader holding the checkpoint open makes
        # os.replace raise PermissionError; the save retries instead of
        # ending the farm.
        path = os.path.join(tmp, "retried.pt")
        checkpoint.save(TorchDQNAgent(rnd_lambda=0.0), path)
        real_replace = os.replace
        remaining = [2]

        def busy_replace(src, dst):
            if remaining[0]:
                remaining[0] -= 1
                raise PermissionError(13, "Access is denied")
            return real_replace(src, dst)

        os.replace = busy_replace
        try:
            checkpoint.save(TorchDQNAgent(rnd_lambda=0.0), path)
        finally:
            os.replace = real_replace
        assert remaining[0] == 0, remaining
        assert checkpoint.load(TorchDQNAgent(rnd_lambda=0.0), path)

        # Exhausted retries surface, and the temp file is still cleaned up.
        calls = []

        def always_busy(src, dst):
            calls.append(dst)
            raise PermissionError(13, "Access is denied")

        real_sleep = checkpoint.time.sleep
        checkpoint.time.sleep = lambda seconds: None
        os.replace = always_busy
        try:
            try:
                checkpoint.save(TorchDQNAgent(rnd_lambda=0.0), path)
            except PermissionError:
                pass
            else:
                raise AssertionError("an exhausted retry must surface")
        finally:
            os.replace = real_replace
            checkpoint.time.sleep = real_sleep
        assert len(calls) == 10, len(calls)
        assert not _tmp_leftovers(path), "orphaned .tmp after exhaustion"
        print("SAVE_RETRY_ON_LOCK_OK")

    def test_save_temp_is_per_writer(tmp):
        # #2261: overlapping saves must not share one temp file. The two
        # writers open with different first-chunk lengths, so a shared temp
        # leaves a mix of both payloads instead of one complete checkpoint.
        import threading
        from unittest.mock import patch

        path = os.path.join(tmp, "shared-writer.pt")
        first_chunk = {b"A" * 100: 10, b"B" * 100: 30}
        payloads = tuple(first_chunk)
        barrier = threading.Barrier(2)
        seen = []
        lock = threading.Lock()

        def interleaved_save(payload, target):
            with lock:
                seen.append(target)
            split = first_chunk[payload]
            with open(target, "wb") as handle:
                handle.write(payload[:split])
                handle.flush()
                barrier.wait(5)
                handle.write(payload[split:])

        errors = []

        def writer(payload):
            agent = SimpleNamespace(payload=payload, _epsilon=lambda: 0.0)
            try:
                checkpoint.save(agent, path)
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        with (
            patch.object(torch, "save", interleaved_save),
            patch.object(checkpoint, "_payload", lambda agent: agent.payload),
        ):
            threads = [threading.Thread(target=writer, args=(p,)) for p in payloads]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)

        assert not errors, errors
        assert len(seen) == 2 and len(set(seen)) == 2, seen
        with open(path, "rb") as handle:
            final = handle.read()
        assert final in payloads, final
        assert not _tmp_leftovers(path), _tmp_leftovers(path)
        print("SAVE_PER_WRITER_OK")

    def test_startup_resume_uses_the_best_file(tmp):
        # #2016: a crash between primary saves leaves only the best file.
        # Startup must resume it like the farm does, not adopt its peak
        # while running random weights.
        from unittest.mock import patch

        import dqn_agent

        primary = os.path.join(tmp, "primary-startup.pt")
        best = os.path.join(tmp, "best-startup.pt")
        peak = TorchDQNAgent(rnd_lambda=0.0)
        peak.best_score = 500.0
        peak.t_step = 4321
        with torch.no_grad():
            peak.q.q_head.bias.fill_(0.25)
        checkpoint.save(peak, best)

        agent = TorchDQNAgent(rnd_lambda=0.0)
        with (
            patch.object(checkpoint, "default_weights_path", lambda: primary),
            patch.object(dqn_agent, "BEST_WEIGHTS", best),
        ):
            assert dqn_agent.load_startup_weights(agent)
        assert agent.best_score == 500.0
        assert agent.t_step == 4321
        assert torch.equal(agent.q.q_head.bias.detach(), peak.q.q_head.bias.detach())
        print("STARTUP_RESUME_BEST_OK")

    def test_weights_paths_default_to_each_other(tmp):
        # A caller that names only --weights keeps its best file beside it,
        # not in the shared default, and load_weights() reads its own pair.
        from unittest.mock import patch

        import dqn_agent

        weights = os.path.join(tmp, "custom_weights.pt")
        agent = TorchDQNAgent(rnd_lambda=0.0, weights=weights)
        assert agent.weights == weights
        assert agent.best_weights == os.path.join(tmp, "custom_weights_best.pt")
        # No override: the single agent's default pair is unchanged.
        assert TorchDQNAgent(rnd_lambda=0.0).best_weights == dqn_agent.BEST_WEIGHTS
        # save/load round-trip through the agent's own pair, not the default.
        agent.t_step = 11
        checkpoint.save(agent, weights)
        fresh = TorchDQNAgent(rnd_lambda=0.0, weights=weights)
        with patch.object(
            checkpoint, "default_weights_path", lambda: os.path.join(tmp, "absent.pt")
        ):
            assert fresh.load_weights() is True
        assert fresh.t_step == 11
        print("WEIGHTS_PAIR_OK")

    def test_torch_checkpoint_names_do_not_collide(tmp):
        # #2013: the torch agent and the linear trainers must not share
        # ml_weights.json / ml_best.json.
        assert checkpoint.WEIGHTS_NAME != checkpoint.LEGACY_WEIGHTS_NAME
        assert checkpoint.BEST_NAME != checkpoint.LEGACY_BEST_NAME
        legacy = os.path.join(tmp, checkpoint.LEGACY_WEIGHTS_NAME)
        new = os.path.join(tmp, checkpoint.WEIGHTS_NAME)
        agent = TorchDQNAgent(rnd_lambda=0.0)
        agent.t_step = 7
        checkpoint.save(agent, legacy)
        with open(legacy, "rb") as handle:
            before = handle.read()

        fresh = TorchDQNAgent(rnd_lambda=0.0)
        # The pre-split file still resumes when the new one is absent...
        assert checkpoint.load(fresh, new)
        assert fresh.t_step == 7
        # ...but a save writes the new name and leaves it untouched.
        checkpoint.save(agent, new)
        with open(legacy, "rb") as handle:
            assert handle.read() == before

        best_new = os.path.join(tmp, checkpoint.BEST_NAME)
        best_legacy = os.path.join(tmp, checkpoint.LEGACY_BEST_NAME)
        peak = TorchDQNAgent(rnd_lambda=0.0)
        peak.best_score = 12.5
        checkpoint.save(peak, best_legacy)
        assert checkpoint.read_best_score(best_new) == 12.5
        print("TORCH_CHECKPOINT_NAMES_OK")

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
        # Non-default stats prove the reset, not just a fresh agent's defaults.
        agent._rnd_mean, agent._rnd_var = 0.5, 1.5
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
        agent._rnd_mean, agent._rnd_var = 0.5, 1.5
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
        # The primary's weights win, but the best file's peak is kept: after
        # a crash between the two saves it can be newer than the primary.
        assert agent.best_score == 12.5

        # A missing pair loads nothing and writes nothing.
        agent = TorchDQNAgent()
        assert checkpoint.resume(agent, primary + ".x", best + ".x") == (False, False)
        print("RESUME_FALLBACK_OK")

    def _matrix_agent(her=False):
        agent = TorchDQNAgent(her=her, rnd_lambda=0.1)
        agent.t_step, agent.learn_step, agent.best_score = 9, 4, 1.5
        agent._rnd_mean, agent._rnd_var = 0.5, 1.5
        return agent

    def _matrix_save(tmp, name, payload):
        path = os.path.join(tmp, name + ".pt")
        torch.save(payload, path)
        return path

    def _matrix_accepts(tmp, name, payload, her=False, source=None):
        path = _matrix_save(tmp, name, payload)
        agent = _matrix_agent(her)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert checkpoint.load(agent, path) is True, (name, out.getvalue())
        assert agent.t_step == payload.get("training_steps", 0), (name, agent.t_step)
        if source is not None:
            for key, value in source.q.state_dict().items():
                assert torch.equal(agent.q.state_dict()[key], value), (name, key)
            assert agent.policy_input_size == source.policy_input_size, name
        return out.getvalue()

    def _matrix_refuses(tmp, name, payload, her, needles):
        path = _matrix_save(tmp, name, payload)
        agent = _matrix_agent(her)
        before_q = {k: v.clone() for k, v in agent.q.state_dict().items()}
        before_target = {k: v.clone() for k, v in agent.target.state_dict().items()}
        before_rnd = {k: v.clone() for k, v in agent.rnd_pred.state_dict().items()}
        before_rnd_target = {
            k: v.clone() for k, v in agent.rnd_target.state_dict().items()
        }
        before_opt = repr(agent.optimizer.state_dict())
        before_rnd_opt = repr(agent.rnd_opt.state_dict())
        before_version = agent.ckpt_version
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert checkpoint.load(agent, path) is False, name
        message = out.getvalue()
        for needle in needles:
            assert needle in message, (name, needle, message)
        for key, value in before_q.items():
            assert torch.equal(agent.q.state_dict()[key], value), (name, key)
        for key, value in before_target.items():
            assert torch.equal(agent.target.state_dict()[key], value), (name, key)
        for key, value in before_rnd.items():
            assert torch.equal(agent.rnd_pred.state_dict()[key], value), (name, key)
        for key, value in before_rnd_target.items():
            assert torch.equal(agent.rnd_target.state_dict()[key], value), (
                name,
                key,
            )
        assert repr(agent.optimizer.state_dict()) == before_opt, name
        assert repr(agent.rnd_opt.state_dict()) == before_rnd_opt, name
        assert agent.ckpt_version == before_version, name
        assert (agent.t_step, agent.learn_step, agent.best_score) == (9, 4, 1.5), name
        assert (agent._rnd_mean, agent._rnd_var) == (0.5, 1.5), name

    def test_compatibility_matrix(tmp):
        source = _matrix_agent()
        source.t_step = 456
        full = checkpoint._payload(source)
        assert full["format_version"] == 1
        _matrix_accepts(tmp, "full", full, source=source)

        legacy = dict(full)
        del legacy["format_version"]
        _matrix_accepts(tmp, "legacy", legacy, source=source)

        no_rnd = dict(full)
        for key in (
            "rnd_pred_state_dict",
            "rnd_target_state_dict",
            "rnd_opt_state_dict",
            "rnd_mean",
            "rnd_var",
        ):
            no_rnd.pop(key)
        _matrix_accepts(tmp, "no-rnd", no_rnd, source=source)

        _matrix_accepts(
            tmp,
            "td-norm-flipped",
            dict(full, td_norm=not source.td_norm),
            source=source,
        )

        her_source = _matrix_agent(her=True)
        her_source.t_step = 456
        her_full = checkpoint._payload(her_source)
        _matrix_accepts(tmp, "her", her_full, her=True, source=her_source)
        _matrix_refuses(tmp, "her-into-plain", her_full, False, ["policy_input_size"])
        _matrix_refuses(tmp, "plain-into-her", full, True, ["her=True"])

        for bad in (2, 0, -1, True, None, 1.5, "x"):
            _matrix_refuses(
                tmp,
                "format-%s" % bad,
                dict(full, format_version=bad),
                False,
                ["format_version"],
            )
        _matrix_accepts(
            tmp, "format-float-ok", dict(full, format_version=1.0), source=source
        )
        _matrix_refuses(
            tmp,
            "obs-fraction",
            dict(full, obs_size=OBS_SIZE + 0.9),
            False,
            ["obs_size"],
        )
        _matrix_refuses(
            tmp,
            "actions-fraction",
            dict(full, n_actions=N_ACTIONS + 0.9),
            False,
            ["n_actions"],
        )
        _matrix_refuses(
            tmp,
            "width-garbage",
            dict(her_full, policy_input_size="x"),
            True,
            ["policy_input_size"],
        )
        _matrix_refuses(
            tmp,
            "width-fraction",
            dict(her_full, policy_input_size=her_source.policy_input_size + 0.5),
            True,
            ["policy_input_size"],
        )
        print("COMPATIBILITY_MATRIX_OK")

    def test_legacy_json_resume_with_torch(tmp):
        """#1649: a .json checkpoint still resumes through the .pt default."""
        agent = TorchDQNAgent(rnd_lambda=0.1)
        agent.t_step = 42
        legacy = os.path.join(tmp, "legacy_farm.json")
        checkpoint.save(agent, legacy)
        checkpoint.write_farm_state(legacy, 55)
        fresh = TorchDQNAgent(rnd_lambda=0.1)
        assert checkpoint.load(fresh, legacy[:-5] + ".pt")
        assert fresh.t_step == 42, fresh.t_step
        assert checkpoint.read_farm_state(legacy[:-5] + ".pt", 54, 4) == (55, 55)
        print("LEGACY_JSON_TORCH_OK")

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

    def test_optimizer_group_missing_key_is_filled(tmp):
        # #1980: load_state_dict replaces a group wholesale, so a saved
        # group without lr used to leave Adam.step() reading None.
        agent = TorchDQNAgent(rnd_lambda=0.1, batch_size=16)
        payload = checkpoint._payload(agent)
        main_state = payload["optimizer_state_dict"]
        main_group = dict(main_state["param_groups"][0])
        main_group.pop("lr")
        payload["optimizer_state_dict"] = {
            "state": main_state["state"],
            "param_groups": [main_group],
        }
        rnd_state = payload["rnd_opt_state_dict"]
        rnd_group = dict(rnd_state["param_groups"][0])
        rnd_group.pop("lr")
        payload["rnd_opt_state_dict"] = {
            "state": rnd_state["state"],
            "param_groups": [rnd_group],
        }
        path = os.path.join(tmp, "no-lr.pt")
        torch.save(payload, path)
        fresh = TorchDQNAgent(rnd_lambda=0.1, batch_size=16)
        assert checkpoint.load(fresh, path)
        assert fresh.optimizer.param_groups[0]["lr"] == (
            agent.optimizer.param_groups[0]["lr"]
        )
        assert (
            fresh.rnd_opt.param_groups[0]["lr"] == agent.rnd_opt.param_groups[0]["lr"]
        )
        for _ in range(16):
            fresh.store(
                {
                    "state": [0.1] * OBS_SIZE,
                    "action": 0,
                    "reward": 1.0,
                    "next_state": [0.1] * OBS_SIZE,
                    "next_mask": [1] * N_ACTIONS,
                    "done": False,
                }
            )
        fresh.learn()
        assert fresh.learn_step > 0, "learn did not reach the optimizer"
        fresh.update_rnd(torch.zeros(4, OBS_SIZE))
        print("OPTIMIZER_GROUP_KEYS_OK")

    def test_optimizer_group_unusable_value_is_replaced(tmp):
        # #2036: a None value survived setdefault and crashed the next update;
        # a tuple param_groups skipped reconciliation and raised KeyError.
        agent = TorchDQNAgent(rnd_lambda=0.1, batch_size=16)
        payload = checkpoint._payload(agent)
        main_state = payload["optimizer_state_dict"]
        main_group = dict(main_state["param_groups"][0])
        main_group["lr"] = None
        main_group["betas"] = (None, 0.999)
        payload["optimizer_state_dict"] = {
            "state": main_state["state"],
            "param_groups": [main_group],
        }
        rnd_state = payload["rnd_opt_state_dict"]
        rnd_group = dict(rnd_state["param_groups"][0])
        rnd_group.pop("lr")
        payload["rnd_opt_state_dict"] = {
            "state": rnd_state["state"],
            "param_groups": tuple([rnd_group]),
        }
        path = os.path.join(tmp, "unusable.pt")
        torch.save(payload, path)
        fresh = TorchDQNAgent(rnd_lambda=0.1, batch_size=16)
        assert checkpoint.load(fresh, path)
        assert fresh.optimizer.param_groups[0]["lr"] == (
            agent.optimizer.param_groups[0]["lr"]
        )
        assert fresh.optimizer.param_groups[0]["betas"] == (
            agent.optimizer.param_groups[0]["betas"]
        )
        assert (
            fresh.rnd_opt.param_groups[0]["lr"] == agent.rnd_opt.param_groups[0]["lr"]
        )
        for _ in range(16):
            fresh.store(
                {
                    "state": [0.1] * OBS_SIZE,
                    "action": 0,
                    "reward": 1.0,
                    "next_state": [0.1] * OBS_SIZE,
                    "next_mask": [1] * N_ACTIONS,
                    "done": False,
                }
            )
        fresh.learn()
        assert fresh.learn_step > 0, "learn did not reach the optimizer"
        print("OPTIMIZER_GROUP_VALUES_OK")

    def test_optimizer_group_malformed_value_is_replaced(tmp):
        # #2136: only None was reconciled; a scalar betas or a string lr
        # survived the load and crashed the first update.
        agent = TorchDQNAgent(rnd_lambda=0.1, batch_size=16)
        payload = checkpoint._payload(agent)
        main_state = payload["optimizer_state_dict"]
        main_group = dict(main_state["param_groups"][0])
        main_group["betas"] = 0.9
        main_group["lr"] = "0.001"
        payload["optimizer_state_dict"] = {
            "state": main_state["state"],
            "param_groups": [main_group],
        }
        rnd_state = payload["rnd_opt_state_dict"]
        rnd_group = dict(rnd_state["param_groups"][0])
        rnd_group["betas"] = (0.9,)
        rnd_group["eps"] = "1e-8"
        rnd_group["weight_decay"] = "0.1"
        payload["rnd_opt_state_dict"] = {
            "state": rnd_state["state"],
            "param_groups": [rnd_group],
        }
        path = os.path.join(tmp, "malformed.pt")
        torch.save(payload, path)
        fresh = TorchDQNAgent(rnd_lambda=0.1, batch_size=16)
        assert checkpoint.load(fresh, path)
        for key in ("betas", "lr"):
            assert (
                fresh.optimizer.param_groups[0][key]
                == agent.optimizer.param_groups[0][key]
            ), key
        for key in ("betas", "eps", "weight_decay"):
            assert (
                fresh.rnd_opt.param_groups[0][key] == agent.rnd_opt.param_groups[0][key]
            ), key
        for _ in range(16):
            fresh.store(
                {
                    "state": [0.1] * OBS_SIZE,
                    "action": 0,
                    "reward": 1.0,
                    "next_state": [0.1] * OBS_SIZE,
                    "next_mask": [1] * N_ACTIONS,
                    "done": False,
                }
            )
        fresh.learn()
        assert fresh.learn_step > 0, "learn did not reach the optimizer"
        fresh.update_rnd(torch.zeros(4, OBS_SIZE))
        print("OPTIMIZER_GROUP_MALFORMED_OK")

    def test_optimizer_param_state_unusable_is_dropped(tmp):
        # #2179: per-parameter Adam state was never validated, so a None or
        # wrong-shaped moment crashed the first update after a load that
        # returned True, and a NaN one made every weight non-finite.
        transition = {
            "state": [0.1] * OBS_SIZE,
            "action": 0,
            "reward": 1.0,
            "next_state": [0.1] * OBS_SIZE,
            "next_mask": [1] * N_ACTIONS,
            "done": False,
        }
        source = TorchDQNAgent(rnd_lambda=0.1, batch_size=4)
        for _ in range(4):
            source.store(transition)
        source.learn()
        source.learn()
        base = checkpoint._payload(source)

        def no_exp_avg(entry):
            entry["exp_avg"] = None

        def short_exp_avg(entry):
            entry["exp_avg"] = entry["exp_avg"].reshape(-1)[:1]

        def string_step(entry):
            entry["step"] = "5"

        def nan_exp_avg(entry):
            entry["exp_avg"] = torch.full_like(entry["exp_avg"], float("nan"))

        for mode, corrupt in (
            ("exp_avg-none", no_exp_avg),
            ("exp_avg-wrong-shape", short_exp_avg),
            ("step-str", string_step),
            ("exp_avg-nan", nan_exp_avg),
        ):
            payload = dict(base)
            for key in ("optimizer_state_dict", "rnd_opt_state_dict"):
                saved = base[key]
                state = {
                    param: dict(value) if isinstance(value, dict) else value
                    for param, value in saved["state"].items()
                }
                corrupt(state[next(iter(state))])
                payload[key] = {
                    "state": state,
                    "param_groups": saved["param_groups"],
                }
            path = os.path.join(tmp, f"bad-state-{mode}.pt")
            torch.save(payload, path)
            fresh = TorchDQNAgent(rnd_lambda=0.1, batch_size=4)
            for _ in range(4):
                fresh.store(transition)
            assert checkpoint.load(fresh, path), mode
            # Only the corrupted entry is dropped; the rest must survive.
            assert fresh.optimizer.state, mode
            assert fresh.rnd_opt.state, mode
            fresh.learn()
            assert all(
                bool(torch.isfinite(value).all())
                for value in fresh.q.state_dict().values()
            ), mode
            assert all(
                bool(torch.isfinite(value).all())
                for value in fresh.rnd_pred.state_dict().values()
            ), mode
        print("OPTIMIZER_PARAM_STATE_OK")

    def test_optimizer_group_non_finite_value_is_replaced(tmp):
        # #2224: a NaN lr or beta, or a string boolean option, loaded as
        # usable and poisoned the first update.
        import math

        agent = TorchDQNAgent(rnd_lambda=0.1, batch_size=16)
        payload = checkpoint._payload(agent)
        main_state = payload["optimizer_state_dict"]
        main_group = dict(main_state["param_groups"][0])
        main_group["lr"] = float("nan")
        main_group["betas"] = (0.9, float("nan"))
        main_group["capturable"] = "yes"
        # A huge int must be rejected, not raise out of the comparison.
        main_group["weight_decay"] = 10**400
        payload["optimizer_state_dict"] = {
            "state": main_state["state"],
            "param_groups": [main_group],
        }
        rnd_state = payload["rnd_opt_state_dict"]
        rnd_group = dict(rnd_state["param_groups"][0])
        rnd_group["eps"] = float("inf")
        payload["rnd_opt_state_dict"] = {
            "state": rnd_state["state"],
            "param_groups": [rnd_group],
        }
        path = os.path.join(tmp, "non-finite.pt")
        torch.save(payload, path)
        fresh = TorchDQNAgent(rnd_lambda=0.1, batch_size=16)
        assert checkpoint.load(fresh, path)
        for key in ("lr", "betas", "capturable", "weight_decay"):
            assert fresh.optimizer.param_groups[0].get(key) == (
                agent.optimizer.param_groups[0].get(key)
            ), key
        assert (
            fresh.rnd_opt.param_groups[0]["eps"] == agent.rnd_opt.param_groups[0]["eps"]
        )
        for _ in range(16):
            fresh.store(
                {
                    "state": [0.1] * OBS_SIZE,
                    "action": 0,
                    "reward": 1.0,
                    "next_state": [0.1] * OBS_SIZE,
                    "next_mask": [1] * N_ACTIONS,
                    "done": False,
                }
            )
        td = fresh.learn()["td"]
        assert td is not None and math.isfinite(td), td
        assert all(
            bool(torch.isfinite(value).all()) for value in fresh.q.state_dict().values()
        ), "non-finite Q weights after learn"
        fresh.update_rnd(torch.zeros(4, OBS_SIZE))
        print("OPTIMIZER_GROUP_FINITE_OK")

    def test_train_survives_a_locked_best_save(tmp):
        # #2137: a reader holding the best checkpoint open raised out of
        # train() and ended the run; the farm already guards this (#2017).
        import asyncio
        from unittest.mock import patch

        import dqn_agent
        from ml_env import TextMMOEnv

        obs = TextMMOEnv("stub")._build_obs()
        obs.update(gold_raw=0.0, inv_names=[], own_orders=[], score_raw=10.0)

        class _ScoringEnv:
            async def reset(self):
                return dict(obs)

            async def step(self, action):
                return dict(obs), 1.0, False, {}

            def valid_action_mask(self):
                return [1] * N_ACTIONS

            async def close(self):
                pass

        async def run():
            best = os.path.join(tmp, "locked_best.pt")
            weights = os.path.join(tmp, "weights.pt")
            agent = dqn_agent.TorchDQNAgent(rnd_lambda=0.0)
            checkpoint.save(agent, best)
            real_replace = os.replace

            def busy_best(src, dst):
                if os.path.abspath(dst) == os.path.abspath(best):
                    raise PermissionError(13, "Access is denied")
                return real_replace(src, dst)

            with (
                patch.object(dqn_agent, "BEST_WEIGHTS", best),
                patch.object(checkpoint, "default_weights_path", lambda: weights),
                patch.object(dqn_agent, "TextMMOEnv", lambda *a, **k: _ScoringEnv()),
                patch.object(checkpoint.time, "sleep", lambda seconds: None),
                patch.object(checkpoint.os, "replace", busy_best),
            ):
                await agent.train(total_steps=1, save_every=1)
            assert os.path.isfile(weights), "the run stopped at the locked best save"

        asyncio.run(run())
        print("TRAIN_SURVIVES_LOCKED_BEST_OK")

    def test_optional_metadata_does_not_discard_checkpoint(tmp):
        """#1945/#1946: a warning-only field must not reset the agent."""
        source = _matrix_agent()
        full = checkpoint._payload(source)
        cases = (
            ("td_clip", "not-a-number", True),
            ("noop_penalty", [1], True),
            ("td_clip", True, True),
            ("noop_penalty", True, True),
            ("rnd_opt_state_dict", [1], False),
            ("rnd_opt_state_dict", dict(full["rnd_opt_state_dict"], state=[]), False),
            ("version", torch.tensor([1, 2]), False),
            ("version", {"world_hash": torch.tensor([1, 2])}, False),
            ("best_score", float("nan"), True),
            ("best_score", float("inf"), True),
            ("td_clip", 10**400, True),
            ("best_score", 10**400, True),
            ("rnd_mean", 10**400, True),
            ("td_norm", torch.tensor([1, 2]), True),
            ("rnd_target_state_dict", "not-a-state-dict", True),
            ("rnd_pred_state_dict", "not-a-state-dict", True),
        )
        for i, (field, bad, warns) in enumerate(cases):
            path = _matrix_save(tmp, f"optional-{i}", dict(full, **{field: bad}))
            agent = _matrix_agent()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                assert checkpoint.load(agent, path) is True, (field, out.getvalue())
            assert agent.t_step == source.t_step, (field, agent.t_step)
            assert agent.best_score == 1.5, (field, agent.best_score)
            if warns:
                assert field in out.getvalue(), (field, out.getvalue())
        # The best file is untrusted too: a non-finite peak is no peak.
        peak = _matrix_agent()
        for bad in (float("inf"), float("nan")):
            peak.best_score = bad
            best = _matrix_save(tmp, f"best-{bad}", checkpoint._payload(peak))
            assert checkpoint.read_best_score(best) == float("-inf"), bad
        print("OPTIONAL_METADATA_OK")

    def test_plugin_epsilon_decay_fits_slot_steps():
        # #2521: the plugin's default agent must decay over the slot budget.
        from ml.plugins.torch_plugin import TorchPlugin

        plugin = TorchPlugin()
        assert plugin._agent.epsilon_decay_steps == epsilon_decay_for_steps(2000)
        plugin._agent.t_step = 2000
        assert abs(plugin._agent._epsilon() - 0.05) < 1e-9, plugin._agent._epsilon()
        print("PLUGIN_EPSILON_DECAY_OK")

    def test_epsilon_schedule_survives_resume(tmp):
        # #2522: resuming under a different --steps must keep the saved
        # exploration schedule and report the drift.
        source = TorchDQNAgent(epsilon_decay_steps=50000)
        source.t_step = 2000
        path = os.path.join(tmp, "schedule.pt")
        checkpoint.save(source, path)
        saved = torch.load(path, weights_only=True)
        assert saved["epsilon_start"] == 1.0
        assert saved["epsilon_end"] == 0.05
        assert saved["epsilon_decay_steps"] == 50000

        resumed = TorchDQNAgent(epsilon_decay_steps=2000)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert checkpoint.load(resumed, path)
        assert resumed.t_step == 2000
        assert (resumed.epsilon_start, resumed.epsilon_end) == (1.0, 0.05)
        assert resumed.epsilon_decay_steps == 50000
        assert abs(resumed._epsilon() - saved["epsilon"]) < 1e-9
        notes = out.getvalue()
        assert "50000" in notes and "2000" in notes and "epsilon" in notes, notes
        print("EPSILON_SCHEDULE_RESUME_OK")

    def test_legacy_checkpoint_keeps_stored_epsilon(tmp):
        # #2522: a checkpoint without schedule fields resumes at its scalar
        # epsilon and notes the missing schedule provenance.
        source = TorchDQNAgent(epsilon_decay_steps=50000)
        source.t_step = 2000
        full = checkpoint._payload(source)
        legacy = {
            k: v
            for k, v in full.items()
            if k not in ("epsilon_start", "epsilon_end", "epsilon_decay_steps")
        }
        path = _matrix_save(tmp, "legacy-schedule", legacy)
        resumed = TorchDQNAgent(epsilon_decay_steps=2000)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert checkpoint.load(resumed, path)
        assert abs(resumed._epsilon() - legacy["epsilon"]) < 1e-9
        assert "schedule" in out.getvalue(), out.getvalue()
        print("LEGACY_EPSILON_SCHEDULE_OK")

    def test_implausible_counters_are_refused(tmp):
        """#2039: an oversized or negative counter cannot break epsilon."""
        source = _matrix_agent()
        full = checkpoint._payload(source)
        cases = (
            ("training_steps", 10**400),
            ("training_steps", -5),
            ("learn_step", float("inf")),
            ("training_steps", True),
            ("learn_step", 2.9),
            ("training_steps", "5"),
            ("learn_step", float("nan")),
        )
        for i, (field, bad) in enumerate(cases):
            path = _matrix_save(tmp, f"counter-{i}", dict(full, **{field: bad}))
            agent = _matrix_agent()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                assert checkpoint.load(agent, path) is False, (field, out.getvalue())
            # A refused file leaves the agent untouched.
            assert (agent.t_step, agent.learn_step) == (9, 4), field
            assert agent._epsilon() >= 0.0, field
            assert field in out.getvalue(), (field, out.getvalue())
        print("IMPLAUSIBLE_COUNTERS_OK")


def test_default_weights_path_is_not_in_the_package(tmp):
    """#1614: a pip install must not write its weights into site-packages.
    Mutable state follows the server's data dir (TEXTMMO_DATA_DIR or cwd)."""
    env = dict(os.environ)
    data_dir = os.path.join(tmp, "data")
    os.makedirs(data_dir, exist_ok=True)
    # cwd and the env var differ, so the probe pins DATA_DIR, not cwd.
    env["TEXTMMO_DATA_DIR"] = data_dir
    env["PYTHONPATH"] = os.pathsep.join(
        [ROOT, os.path.join(ROOT, "ml"), os.path.join(ROOT, "torch_agents")]
    )
    code = "import checkpoint; print(checkpoint.default_weights_path())"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    path = proc.stdout.strip().splitlines()[-1]
    assert os.path.dirname(path) == os.path.abspath(data_dir), path
    package = os.path.abspath(os.path.join(ROOT, "torch_agents"))
    assert not os.path.abspath(path).startswith(package + os.sep), path
    print("DEFAULT_WEIGHTS_OUTSIDE_PACKAGE_OK")


with tempfile.TemporaryDirectory() as folder:
    test_device_policy()
    test_device_policy_without_torch()
    test_sidecar_window(folder)
    test_sidecar_write_is_atomic(folder)
    test_sidecar_temp_is_per_writer(folder)
    test_default_weights_path_is_not_in_the_package(folder)
    test_rnd_stats_reconcile_once()
    test_frozen_dims()
    test_unversioned_is_format_one()
    test_legacy_json_resume(folder)
    if HAVE_TORCH:
        test_plain_device_default()
        test_save_schema_and_round_trip(folder)
        test_save_fsyncs_before_replace(folder)
        test_save_removes_tmp_when_replace_fails(folder)
        test_save_removes_tmp_when_serialize_fails(folder)
        test_save_retries_a_locked_destination(folder)
        test_save_temp_is_per_writer(folder)
        test_startup_resume_uses_the_best_file(folder)
        test_weights_paths_default_to_each_other(folder)
        test_torch_checkpoint_names_do_not_collide(folder)
        test_rnd_restore_chain(folder)
        test_resume_prefers_primary_and_falls_back(folder)
        test_compatibility_matrix(folder)
        test_legacy_json_resume_with_torch(folder)
        test_failed_load_leaves_agent_untouched(folder)
        test_optimizer_group_missing_key_is_filled(folder)
        test_optimizer_group_unusable_value_is_replaced(folder)
        test_optimizer_group_malformed_value_is_replaced(folder)
        test_optimizer_group_non_finite_value_is_replaced(folder)
        test_optimizer_param_state_unusable_is_dropped(folder)
        test_train_survives_a_locked_best_save(folder)
        test_implausible_counters_are_refused(folder)
        test_optional_metadata_does_not_discard_checkpoint(folder)
        test_plugin_epsilon_decay_fits_slot_steps()
        test_epsilon_schedule_survives_resume(folder)
        test_legacy_checkpoint_keeps_stored_epsilon(folder)
print("ALL_CHECKPOINT_POLICY_OK")

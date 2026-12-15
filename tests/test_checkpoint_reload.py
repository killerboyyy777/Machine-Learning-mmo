"""Checkpoint hot-reload tests (#75): stdlib watcher plus conductor seam.

Run from the repo root:  python tests/test_checkpoint_reload.py
No server, no sockets, no torch: the watcher reads linear checkpoints and the
conductor seam uses a fake supervisor.
"""

import asyncio
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

from ml.conductor.conductor import Conductor  # noqa: E402
from ml.conductor.reload import CheckpointWatcher, canonical_path  # noqa: E402
from ml.ml_client import LinearQAgent  # noqa: E402
from ml.ml_env import N_ACTIONS, OBS_SIZE  # noqa: E402

SOAK_SRC = os.path.join(ROOT, "ml", "conductor", "soak.py")
_HEAVY_MARKER = 123456789.0


def _write_checkpoint(path, marker):
    agent = LinearQAgent(OBS_SIZE, N_ACTIONS)
    agent.weights[0][0] = marker
    agent.save(path)


def _reload_events(cond):
    cond.metrics.flush()
    if not os.path.isfile(cond.metrics.path):
        return []
    with open(cond.metrics.path) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if r.get("event") == "checkpoint_reload"]


def test_off_by_default():
    assert inspect.signature(Conductor.__init__).parameters["reload"].default is None
    with tempfile.TemporaryDirectory() as d:
        cond = Conductor(os.path.join(d, "run"), reload=None)
        assert cond._watcher is None
        assert _reload_events(cond) == []
    from ml.conductor.soak import _truthy_env

    os.environ.pop("TEXTMMO_RELOAD", None)
    assert _truthy_env("TEXTMMO_RELOAD") is False
    for value in ("1", "true", "yes", "on"):
        os.environ["TEXTMMO_RELOAD"] = value
        assert _truthy_env("TEXTMMO_RELOAD") is True
    os.environ.pop("TEXTMMO_RELOAD", None)
    print("OFF_OK")


def test_watcher_baseline_and_change():
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "weights.pt")
        _write_checkpoint(ckpt, 0.0)
        watcher = CheckpointWatcher(d, interval=0.0)
        assert watcher.poll() == []
        _write_checkpoint(ckpt, _HEAVY_MARKER)
        changed = watcher.poll()
        assert len(changed) == 1, changed
        path, digest = changed[0]
        assert path == canonical_path(ckpt)
        assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
        assert watcher.poll() == []
        with open(os.path.join(d, "scratch.tmp"), "w") as fh:
            fh.write("x")
        with open(os.path.join(d, ".hidden.json"), "w") as fh:
            fh.write("{}")
        assert watcher.poll() == []
        assert len(watcher._baseline) == 1
    print("WATCHER_OK")


def test_watcher_nested_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        agent_dir = os.path.join(d, "agent-1")
        os.makedirs(agent_dir)
        ckpt = os.path.join(agent_dir, "checkpoint.pt")
        _write_checkpoint(ckpt, 0.0)
        watcher = CheckpointWatcher(d, interval=0.0)
        assert watcher.poll() == []
        _write_checkpoint(ckpt, _HEAVY_MARKER)
        changed = watcher.poll()
        assert len(changed) == 1, changed
        assert changed[0][0] == canonical_path(ckpt)
        assert watcher.poll() == []
    print("NESTED_OK")


def test_watcher_interval_gate():
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "gated.pt")
        _write_checkpoint(ckpt, 0.0)
        watcher = CheckpointWatcher(d, interval=0.1)
        assert watcher.poll() == []
        _write_checkpoint(ckpt, _HEAVY_MARKER)
        watcher._last_scan = time.monotonic()
        assert watcher.poll() == []
        time.sleep(0.3)
        assert len(watcher.poll()) == 1
    print("GATE_OK")


def test_conductor_restarts_only_matching_agents():
    with tempfile.TemporaryDirectory() as d:
        watch_dir = os.path.join(d, "watch")
        os.makedirs(watch_dir)
        hot_ckpt = os.path.join(watch_dir, "hot.pt")
        cold_ckpt = os.path.join(watch_dir, "cold.pt")
        _write_checkpoint(hot_ckpt, 0.0)
        _write_checkpoint(cold_ckpt, 0.0)

        cond = Conductor(os.path.join(d, "run"), max_agents=3, reload=watch_dir)
        cond.registry.register("hot", "linear", checkpoint=hot_ckpt)
        cond.registry.register("cold", "linear", checkpoint=cold_ckpt)
        cond._watcher.interval = 0.0
        assert cond._watcher.poll() == []

        calls = []

        class FakeSupervisor:
            async def restart_agent(self, agent_id, hparams=None):
                calls.append((agent_id, hparams))
                return True

            def has_agent(self, agent_id):
                return True

        cond.supervisor = FakeSupervisor()
        _write_checkpoint(hot_ckpt, _HEAVY_MARKER)
        asyncio.run(cond._reload_checkpoints())
        assert calls == [("hot", None)], calls
        events = _reload_events(cond)
        assert len(events) == 1, events
        assert events[0]["agent_id"] == "hot"
        assert events[0]["path"] == canonical_path(hot_ckpt)
        assert len(events[0]["sha256"]) == 64
        asyncio.run(cond._reload_checkpoints())
        assert calls == [("hot", None)], calls
        assert len(_reload_events(cond)) == 1
    print("SEAM_OK")


def test_failed_reload_is_retried_and_logged_as_failed():
    """#1353: a refused restart is reported as failed and retried."""
    with tempfile.TemporaryDirectory() as d:
        watch_dir = os.path.join(d, "watch")
        os.makedirs(watch_dir)
        ckpt = os.path.join(watch_dir, "retry.pt")
        _write_checkpoint(ckpt, 0.0)

        cond = Conductor(os.path.join(d, "run"), max_agents=2, reload=watch_dir)
        cond.registry.register("retry", "linear", checkpoint=ckpt)
        cond._watcher.interval = 0.0
        assert cond._watcher.poll() == []

        outcomes = [False, True]
        calls = []

        class FakeSupervisor:
            async def restart_agent(self, agent_id, hparams=None):
                calls.append(agent_id)
                return outcomes.pop(0)

            def has_agent(self, agent_id):
                return True

        cond.supervisor = FakeSupervisor()
        _write_checkpoint(ckpt, _HEAVY_MARKER)
        asyncio.run(cond._reload_checkpoints())
        events = _reload_events(cond)
        assert calls == ["retry"], calls
        assert len(events) == 1 and events[0]["restarted"] is False, events

        # The baseline was requeued: the next poll retries the restart.
        asyncio.run(cond._reload_checkpoints())
        events = _reload_events(cond)
        assert calls == ["retry", "retry"], calls
        assert [e["restarted"] for e in events] == [False, True], events
        assert len(events[-1]["sha256"]) == 64

        # An applied change is not reported again.
        asyncio.run(cond._reload_checkpoints())
        assert calls == ["retry", "retry"], calls
    print("FAILED_RELOAD_RETRY_OK")


def test_pbt_self_write_does_not_reload():
    """A checkpoint the conductor wrote itself is not an external change (#1350)."""
    with tempfile.TemporaryDirectory() as d:
        watch_dir = os.path.join(d, "watch")
        os.makedirs(watch_dir)
        ckpt = os.path.join(watch_dir, "self.pt")
        _write_checkpoint(ckpt, 0.0)

        cond = Conductor(os.path.join(d, "run"), max_agents=2, pbt={}, reload=watch_dir)
        cond.registry.register("self", "linear", checkpoint=ckpt)
        cond._watcher.interval = 0.0
        assert cond._watcher.poll() == []

        class Saver:
            def save(self, path):
                _write_checkpoint(path, _HEAVY_MARKER)
                return True

        calls = []

        class FakeSupervisor:
            async def restart_agent(self, agent_id, hparams=None):
                calls.append(agent_id)
                return True

            def has_agent(self, agent_id):
                return True

        cond._agent_saves["self"] = Saver().save
        cond._save_pbt_checkpoint("self")
        cond.supervisor = FakeSupervisor()
        asyncio.run(cond._reload_checkpoints())
        assert calls == [], calls
        # An externally modified checkpoint still reloads.
        _write_checkpoint(ckpt, _HEAVY_MARKER + 1)
        asyncio.run(cond._reload_checkpoints())
        assert calls == ["self"], calls
    print("PBT_SELF_WRITE_OK")


def test_watcher_retries_after_transient_hash_error():
    import ml.conductor.reload as _reload

    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "flaky.pt")
        _write_checkpoint(ckpt, 0.0)
        watcher = CheckpointWatcher(d, interval=0.0)
        assert watcher.poll() == []
        _write_checkpoint(ckpt, _HEAVY_MARKER)
        saved_baseline = dict(watcher._baseline)
        real_hash = _reload._hash_file
        calls = []

        def flaky_hash(path):
            calls.append(path)
            raise OSError("transient read failure")

        _reload._hash_file = flaky_hash
        try:
            try:
                watcher.poll()
            except OSError:
                pass
            else:
                raise AssertionError("the hash error should surface")
        finally:
            _reload._hash_file = real_hash
        assert watcher._baseline == saved_baseline
        changed = watcher.poll()
        assert len(changed) == 1, changed
        assert changed[0][0] == canonical_path(ckpt)
        assert len(calls) == 1, calls
    print("WATCHER_RETRY_OK")


def test_watch_root_spelling_does_not_hide_reloads():
    """#1976: a C:/... or ./... watch root still matches checkpoint paths."""
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            for index in range(2):
                watch_dir = os.path.join(d, f"watch{index}")
                os.makedirs(watch_dir)
                ckpt = os.path.join(watch_dir, "hot.pt")
                _write_checkpoint(ckpt, 0.0)
                root = (
                    f"./watch{index}" if index == 0 else watch_dir.replace(os.sep, "/")
                )
                cond = Conductor(
                    os.path.join(d, f"run{index}"), max_agents=2, reload=root
                )
                cond.registry.register("hot", "linear", checkpoint=ckpt)
                cond._watcher.interval = 0.0
                assert cond._watcher.poll() == []

                calls = []

                class FakeSupervisor:
                    async def restart_agent(self, agent_id, hparams=None, calls=calls):
                        calls.append(agent_id)
                        return True

                    def has_agent(self, agent_id):
                        return True

                cond.supervisor = FakeSupervisor()
                _write_checkpoint(ckpt, _HEAVY_MARKER + index)
                asyncio.run(cond._reload_checkpoints())
                assert calls == ["hot"], (root, calls)
        finally:
            os.chdir(old)
    print("WATCH_ROOT_SPELLING_OK")


def test_self_write_matches_across_spellings():
    """#1976: note_write recognizes its own write whatever the root spelling."""
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            ckpt = os.path.join("registry", "a", "checkpoint.pt")
            os.makedirs(os.path.dirname(ckpt))
            with open(ckpt, "w") as fh:
                fh.write("v1")
            watcher = CheckpointWatcher("./registry", interval=0.0)
            assert watcher.poll() == []
            with open(ckpt, "w") as fh:
                fh.write("v2")
            watcher.note_write(os.path.join(d, "registry", "a", "checkpoint.pt"))
            assert watcher.poll() == []
        finally:
            os.chdir(old)
    print("SELF_WRITE_SPELLING_OK")


def test_canonical_path_aliases_root_spellings():
    """#2031: a junction or case variant is one watcher key, not two."""
    from ml.conductor.reload import canonical_path

    with tempfile.TemporaryDirectory() as d:
        real = os.path.join(d, "real")
        os.makedirs(real)
        link = os.path.join(d, "link")
        made = False
        try:
            os.symlink(real, link, target_is_directory=True)
            made = True
        except (OSError, NotImplementedError, AttributeError):
            if os.name == "nt":
                made = (
                    subprocess.run(
                        ["cmd", "/c", "mklink", "/J", link, real],
                        capture_output=True,
                    ).returncode
                    == 0
                )
        target = os.path.join(real, "a", "checkpoint.pt")
        alias = os.path.join(link if made else real, "a", "checkpoint.pt")
        assert canonical_path(alias) == canonical_path(target), (alias, target)
        if os.name == "nt":
            assert canonical_path(real.upper()) == canonical_path(real)
    print("CANONICAL_PATH_OK")


def test_refused_reload_without_task_is_not_retried():
    """#2034: a change no task can consume stops being retried and logged."""
    with tempfile.TemporaryDirectory() as d:
        watch_dir = os.path.join(d, "watch")
        os.makedirs(watch_dir)
        ckpt = os.path.join(watch_dir, "orphan.pt")
        _write_checkpoint(ckpt, 0.0)

        cond = Conductor(os.path.join(d, "run"), max_agents=2, reload=watch_dir)
        cond.registry.register("orphan", "linear", checkpoint=ckpt)
        cond._watcher.interval = 0.0
        assert cond._watcher.poll() == []

        calls = []

        class FakeSupervisor:
            async def restart_agent(self, agent_id, hparams=None):
                calls.append(agent_id)
                return False

            def has_agent(self, agent_id):
                return False

        cond.supervisor = FakeSupervisor()
        _write_checkpoint(ckpt, _HEAVY_MARKER)
        for _ in range(3):
            asyncio.run(cond._reload_checkpoints())
        assert calls == ["orphan"], calls
        assert len(_reload_events(cond)) == 1, _reload_events(cond)
    print("REFUSED_RELOAD_NO_TASK_OK")


def test_source_guard():
    with open(SOAK_SRC, encoding="utf-8") as fh:
        src = fh.read()
    assert "TEXTMMO_RELOAD" in src
    assert "--reload-dir" in src
    print("SOURCE_GUARD_OK")


if __name__ == "__main__":
    test_off_by_default()
    test_watcher_baseline_and_change()
    test_watcher_nested_checkpoint()
    test_watcher_interval_gate()
    test_watcher_retries_after_transient_hash_error()
    test_conductor_restarts_only_matching_agents()
    test_failed_reload_is_retried_and_logged_as_failed()
    test_pbt_self_write_does_not_reload()
    test_watch_root_spelling_does_not_hide_reloads()
    test_self_write_matches_across_spellings()
    test_canonical_path_aliases_root_spellings()
    test_refused_reload_without_task_is_not_retried()
    test_source_guard()
    print("ALL_CHECKPOINT_RELOAD_OK")

"""Offline tests for the bundle smoke launch retry (#1156).

Run from the repo root:  python tests/test_smoke_bundle.py
"""

import importlib.util
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "smoke_bundle", ROOT / "scripts" / "smoke_bundle.py"
)
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


def test_windows_launch_retries_transient_denial():
    calls = []

    def flaky(argv, **kwargs):
        calls.append(argv)
        if len(calls) < smoke.START_ATTEMPTS:
            raise PermissionError(5, "Access is denied")
        return object()

    with (
        mock.patch.object(smoke.subprocess, "Popen", flaky),
        mock.patch.object(
            smoke.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True
        ),
        mock.patch.object(smoke.time, "sleep") as sleep,
        mock.patch.object(smoke, "os", SimpleNamespace(name="nt")),
    ):
        proc = smoke.start_bundle(Path("bundle.exe"), Path("work"), object(), {})

    assert proc is not None
    assert len(calls) == smoke.START_ATTEMPTS
    assert sleep.call_count == smoke.START_ATTEMPTS - 1
    print("SMOKE_WINDOWS_RETRY_OK")


def test_posix_launch_does_not_retry():
    calls = []

    def fail(argv, **kwargs):
        calls.append(argv)
        raise PermissionError(13, "Permission denied")

    with (
        mock.patch.object(smoke.subprocess, "Popen", fail),
        mock.patch.object(smoke, "os", SimpleNamespace(name="posix")),
    ):
        try:
            smoke.start_bundle(Path("bundle"), Path("work"), object(), {})
        except PermissionError:
            pass
        else:
            raise AssertionError("expected the launch to fail")

    assert len(calls) == 1
    print("SMOKE_POSIX_NO_RETRY_OK")


def test_windows_launch_uses_its_own_process_group():
    # #1895: the console break can only target a new process group.
    recorded = {}

    def fake(argv, **kwargs):
        recorded.update(kwargs)
        return object()

    with (
        mock.patch.object(smoke.subprocess, "Popen", fake),
        mock.patch.object(
            smoke.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True
        ),
        mock.patch.object(smoke, "os", SimpleNamespace(name="nt")),
    ):
        smoke.start_bundle(Path("bundle.exe"), Path("work"), object(), {})
    assert recorded.get("creationflags") == 0x200, recorded
    print("SMOKE_WINDOWS_GROUP_OK")


def test_windows_stop_requests_a_console_break():
    sent = []

    class Proc:
        def poll(self):
            return None

        def send_signal(self, sig):
            sent.append(sig)

        def wait(self, timeout=None):
            return 0

    with (
        mock.patch.object(smoke, "os", SimpleNamespace(name="nt")),
        mock.patch.object(smoke, "signal", SimpleNamespace(CTRL_BREAK_EVENT=21)),
    ):
        assert smoke.stop(Proc()) == 0
    assert sent == [21], sent
    print("SMOKE_WINDOWS_STOP_OK")


def test_windows_stop_force_kills_a_hung_bundle():
    killed = []

    class Proc:
        pid = 4242

        def __init__(self):
            self.waits = 0

        def poll(self):
            return None

        def send_signal(self, sig):
            pass

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise smoke.subprocess.TimeoutExpired("bundle", timeout)
            return 1

    with (
        mock.patch.object(smoke, "os", SimpleNamespace(name="nt")),
        mock.patch.object(smoke, "signal", SimpleNamespace(CTRL_BREAK_EVENT=21)),
        mock.patch.object(
            smoke.subprocess, "run", lambda *a, **k: killed.append(a) or None
        ),
    ):
        assert smoke.stop(Proc()) == 1
    assert killed, "a hung bundle was left running"
    print("SMOKE_WINDOWS_KILL_OK")


def test_shutdown_checks_run_on_windows():
    # #1895: the Windows path used to skip both checks silently.
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)
        with mock.patch.object(smoke, "os", SimpleNamespace(name="nt")):
            for code, saved, want in (
                (1, True, "stop cleanly"),
                (0, False, "scores.json"),
            ):
                if saved:
                    (data / "scores.json").write_text("{}", encoding="utf-8")
                try:
                    smoke.check_shutdown(code, data)
                except RuntimeError as exc:
                    assert want in str(exc), (code, saved, str(exc))
                else:
                    raise AssertionError((code, saved))
                if saved:
                    (data / "scores.json").unlink()
            (data / "scores.json").write_text("{}", encoding="utf-8")
            smoke.check_shutdown(0, data)
    print("SMOKE_SHUTDOWN_CHECKS_OK")


def test_run_checks_shutdown_on_windows():
    # #1935: run() must call check_shutdown, not only the helper, or the
    # Windows guards can come back without a failing test.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "data").mkdir()
        bundle = root / "bundle.zip"
        bundle.write_bytes(b"")

        class Temp:
            def __enter__(self):
                return str(root)

            def __exit__(self, *exc):
                return False

        config = root / "data" / "server_config.json"
        config.write_text(
            json.dumps({"limits": {"MAX_PLAYERS_PER_ROOM": 13}}), encoding="utf-8"
        )

        def exercise(code, saved, want):
            shutil.rmtree(root / "work", ignore_errors=True)
            scores = root / "data" / "scores.json"
            if saved:
                scores.write_text("{}", encoding="utf-8")
            elif scores.exists():
                scores.unlink()
            with (
                mock.patch.object(smoke, "check_ports_free"),
                mock.patch.object(
                    smoke, "tempfile", SimpleNamespace(TemporaryDirectory=Temp)
                ),
                mock.patch.object(smoke.zipfile, "ZipFile"),
                mock.patch.object(smoke, "find_exe", lambda root: Path("bundle.exe")),
                mock.patch.object(smoke, "start_bundle", lambda *args: object()),
                mock.patch.object(smoke, "wait_until_ready"),
                mock.patch.object(
                    smoke, "config_edit", lambda *args: (200, {"ok": True})
                ),
                mock.patch.object(smoke, "stop", lambda proc: code),
                mock.patch.object(
                    smoke, "os", SimpleNamespace(name="nt", environ=os.environ)
                ),
            ):
                try:
                    smoke.run(bundle)
                except RuntimeError as exc:
                    assert want in str(exc), (code, saved, str(exc))
                else:
                    assert want is None, (code, saved)

        exercise(1, True, "stop cleanly")
        exercise(0, False, "scores.json")
        exercise(0, True, None)
    print("SMOKE_RUN_SHUTDOWN_OK")


def test_extract_checked_rejects_unsafe_members():
    # #2541: crafted release archives must not write outside the extraction root.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        root.mkdir()
        cases = (
            ("../escape.txt", 0o100644),
            ("/escape.txt", 0o100644),
            ("C:/escape.txt", 0o100644),
            ("sub/../../escape.txt", 0o100644),
            ("link", 0o120777),
        )
        for name, mode in cases:
            archive = Path(tmp) / "crafted.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = mode << 16
                zf.writestr(info, "payload")
            with zipfile.ZipFile(archive) as zf:
                try:
                    smoke.extract_checked(zf, root)
                except ValueError as exc:
                    assert "unsafe" in str(exc), str(exc)
                else:
                    raise AssertionError(f"accepted unsafe member {name!r}")
            assert not list(root.iterdir()), name
        benign = Path(tmp) / "ok.zip"
        with zipfile.ZipFile(benign, "w") as zf:
            zf.writestr("data/notes.txt", "ok")
        with zipfile.ZipFile(benign) as zf:
            smoke.extract_checked(zf, root)
        assert (root / "data" / "notes.txt").read_text(encoding="utf-8") == "ok"
    print("SMOKE_ARCHIVE_MEMBERS_OK")


def test_run_rejects_traversal_bundle():
    # #2541: run() extracts before find_exe, so a traversal member must be
    # refused before any file lands outside the temporary root.
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "root"
        root.mkdir()
        sentinel = base / "escape.txt"
        bundle = base / "small-text-mmo-crafted.zip"
        with zipfile.ZipFile(bundle, "w") as zf:
            zf.writestr("../escape.txt", "pwned")

        class Temp:
            def __enter__(self):
                return str(root)

            def __exit__(self, *exc):
                return False

        with (
            mock.patch.object(smoke, "check_ports_free"),
            mock.patch.object(
                smoke, "tempfile", SimpleNamespace(TemporaryDirectory=Temp)
            ),
        ):
            try:
                smoke.run(bundle)
            except (RuntimeError, ValueError):
                pass
        assert not sentinel.exists(), "crafted archive escaped the extraction root"
    print("SMOKE_RUN_TRAVERSAL_OK")


if __name__ == "__main__":
    test_windows_launch_retries_transient_denial()
    test_posix_launch_does_not_retry()
    test_windows_launch_uses_its_own_process_group()
    test_windows_stop_requests_a_console_break()
    test_windows_stop_force_kills_a_hung_bundle()
    test_shutdown_checks_run_on_windows()
    test_run_checks_shutdown_on_windows()
    test_extract_checked_rejects_unsafe_members()
    test_run_rejects_traversal_bundle()

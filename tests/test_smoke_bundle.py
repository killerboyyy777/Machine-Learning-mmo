"""Offline tests for the bundle smoke launch retry (#1156).

Run from the repo root:  python tests/test_smoke_bundle.py
"""

import importlib.util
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


if __name__ == "__main__":
    test_windows_launch_retries_transient_denial()
    test_posix_launch_does_not_retry()

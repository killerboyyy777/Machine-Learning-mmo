"""Botfarm shutdown defects #1815, #1818, #1819, #2126 and #2127.

Run from the repo root: python tests/test_botfarm_shutdown.py
No server and no torch needed: the environment and the bot loop are fakes.
"""

import asyncio
import io
import os
import signal
import sys
import tempfile
import threading
import time
from contextlib import nullcontext, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, ROOT)

import ml_botfarm  # noqa: E402
from ml_env import N_ACTIONS, OBS_SIZE  # noqa: E402


class _Env:
    """A room with no events, one slow step, so the farm keeps running."""

    def __init__(self, name, **_kwargs):
        self.name = name

    async def reset(self):
        return {"score_raw": 0.0}

    def valid_action_mask(self):
        return [1] * N_ACTIONS

    async def step(self, _action):
        await asyncio.sleep(0.01)
        return {"score_raw": 0.0}, 0.0, False, {}

    async def close(self):
        pass


class _Bot:
    """Runner stand-in: exits when the farm is stopped."""

    policy = None

    def __init__(self, index, farm):
        self.name = f"Fake{index}"
        self.farm = farm
        self.score = 0.0
        self.total_steps = 0

    def fitness(self):
        return 0.0

    async def run(self):
        await self.farm.stop.wait()


def _no_signal_handlers():
    """Force the fallback path the Windows event loop takes (#1815)."""
    if sys.platform == "win32":
        target = asyncio.BaseEventLoop
    else:
        from asyncio import unix_events

        target = unix_events._UnixSelectorEventLoop
    return patch.object(target, "add_signal_handler", side_effect=NotImplementedError)


def _run_main(tmp, extra, patches=None, timer_delay=None, no_signal_handlers=False):
    """Run ml_botfarm.main() and return (exit code, captured stdout, seconds)."""
    weights = os.path.join(tmp, "weights.json")
    argv = [
        "ml_botfarm.py",
        "--bots",
        "1",
        "--weights",
        weights,
        "--runs-dir",
        tmp,
        "--no-run-record",
        *extra,
    ]
    out = io.StringIO()
    timer = None
    if timer_delay is not None:
        timer = threading.Timer(timer_delay, signal.raise_signal, [signal.SIGINT])
    started = time.perf_counter()
    with (
        patch.object(sys, "argv", argv),
        patch.object(ml_botfarm, "BEST_FILE", os.path.join(tmp, "best.json")),
        patch.object(ml_botfarm, "TextMMOEnv", _Env),
        patch.object(ml_botfarm, "flatten_obs", lambda _obs: [0.0] * OBS_SIZE),
        patches or nullcontext(),
        _no_signal_handlers() if no_signal_handlers else nullcontext(),
        redirect_stdout(out),
    ):
        if timer is not None:
            timer.start()
        try:
            asyncio.run(ml_botfarm.main())
        except SystemExit as exc:
            code = exc.code
        except BaseException as exc:  # noqa: BLE001 - the defect is the type
            code = f"{type(exc).__name__}: {exc}"
        else:
            code = None
        finally:
            if timer is not None:
                timer.cancel()
    return code, out.getvalue(), time.perf_counter() - started


def test_interrupt_saves_weights_and_exits_nonzero():
    """#1815 and #2127: Ctrl-C must still print the summary and save."""
    with tempfile.TemporaryDirectory() as tmp:
        code, out, _elapsed = _run_main(
            tmp,
            ["--eval-every", "0.2"],
            patch.object(ml_botfarm, "BotRunner", _Bot),
            timer_delay=0.3,
        )
        assert code == 1, code
        assert "Farm summary" in out, out[-500:]
        assert os.path.isfile(os.path.join(tmp, "weights.json"))

    # Windows has no add_signal_handler, so the loop cancels the main task
    # instead; the same save must happen on that path (#1815).
    with tempfile.TemporaryDirectory() as tmp:
        code, out, _elapsed = _run_main(
            tmp,
            ["--eval-every", "0.2"],
            patch.object(ml_botfarm, "BotRunner", _Bot),
            timer_delay=0.3,
            no_signal_handlers=True,
        )
        assert code == 1, code
        assert "Farm summary" in out, out[-500:]
        assert os.path.isfile(os.path.join(tmp, "weights.json"))
    print("BOTFARM_INTERRUPT_SAVES_OK")


def test_start_wrapper_stops_after_interrupt():
    """#2341: one Ctrl+C during the child run must not restart the farm."""
    sys.path.insert(0, ROOT)
    import start

    class InterruptProc:
        def __init__(self):
            self.waits = 0

        def poll(self):
            return None

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise KeyboardInterrupt
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    old_popen = start.subprocess.Popen
    start.subprocess.Popen = lambda *a, **k: InterruptProc()
    try:
        assert start.run_child("probe.py", []) is None
    finally:
        start.subprocess.Popen = old_popen

    calls = []
    old_run = start.run_child
    start.run_child = lambda *a, **k: calls.append(1) or None
    try:
        with redirect_stdout(io.StringIO()) as out:
            code = start.cmd_botfarm(SimpleNamespace(url="ws://127.0.0.1:1", extra=[]))
    finally:
        start.run_child = old_run
    assert code == 0, code
    assert len(calls) == 1, calls
    assert "Restarting" not in out.getvalue(), out.getvalue()
    print("BOTFARM_CTRL_C_OK")


def test_evaluator_crash_exits_nonzero():
    """#1818: a crashed evaluator used to be swallowed and exit 0."""

    async def boom(_farm):
        raise RuntimeError("evaluator exploded")

    with tempfile.TemporaryDirectory() as tmp:
        code, out, _elapsed = _run_main(
            tmp,
            ["--steps", "3", "--eval-every", "0.01"],
            patch.object(ml_botfarm, "evaluator", boom),
        )
        assert code == 1, code
        assert "evaluator exploded" in out, out[-500:]
    print("BOTFARM_EVALUATOR_CRASH_OK")


def test_shutdown_does_not_wait_out_eval_sleep():
    """#1819: the evaluator's sleep must not delay exit after the step budget."""
    with tempfile.TemporaryDirectory() as tmp:
        code, _out, elapsed = _run_main(tmp, ["--steps", "3", "--eval-every", "2.0"])
        assert code == 0, code
        assert elapsed < 1.0, elapsed
    print("BOTFARM_EVAL_SLEEP_OK")


def test_shutdown_does_not_wait_out_stagger():
    """#2126: bots that never started must not serve their full start delay."""
    with tempfile.TemporaryDirectory() as tmp:
        code, _out, elapsed = _run_main(
            tmp,
            ["--bots", "3", "--eval-every", "0.2"],
            patch.object(ml_botfarm, "BotRunner", _Bot),
            timer_delay=0.3,
        )
        assert code == 1, code
        # Pre-fix the third bot slept 4s before the process could exit.
        assert elapsed < 2.0, elapsed
    print("BOTFARM_STAGGER_OK")


if __name__ == "__main__":
    test_interrupt_saves_weights_and_exits_nonzero()
    test_start_wrapper_stops_after_interrupt()
    test_evaluator_crash_exits_nonzero()
    test_shutdown_does_not_wait_out_eval_sleep()
    test_shutdown_does_not_wait_out_stagger()
    print("ALL_BOTFARM_SHUTDOWN_OK")

"""Bounded process exit after a timed-out policy (#992).

Run from the repo root: python tests/test_policy_exit.py
The wedged case runs in a child process with an outer deadline so a
regression cannot stall the main test runner.
"""

import os
import subprocess
import sys
import threading

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

CHILD = """
import asyncio
import sys
import tempfile
import time

sys.path.insert(0, {root!r})
from ml.conductor import Conductor

class Env:
    async def reset(self):
        await asyncio.sleep(0)
        return {{}}
    async def step(self, action):
        await asyncio.sleep(0)
        return {{}}, 1.0, True, {{}}
    async def close(self):
        pass

def policy(obs, agent_id):
{policy}

async def main():
    cond = Conductor(
        tempfile.mkdtemp(),
        max_agents=1,
        runners=[{{
            "env_factory": lambda aid: Env(),
            "policy_fn": policy,
            "policy_timeout": 0.1,
        }}],
        resume=False,
    )
    run = asyncio.ensure_future(
        cond.run(duration_seconds=1, wave_size=1, wave_delay=0)
    )
    await asyncio.sleep(0.4)
    cond.stop()
    await run
    print("CHILD_DONE", flush=True)

_t0 = time.monotonic()
asyncio.run(main())
print("CHILD_RUN_S", round(time.monotonic() - _t0, 3), flush=True)
"""

# The ml.conductor import dominates startup, so the bound measures the
# child's run and shutdown only, never the import (#2156). The outer timeout
# still catches a process the wedged policy holds open.
CHILD_TIMEOUT = 30
# Loaded CI runners can add seconds to conductor teardown; 12 s still sits
# well below CHILD_TIMEOUT, so a wedged exit cannot pass.
RUN_BOUND_S = 12


def _run_child(policy_body):
    script = CHILD.format(root=ROOT, policy=policy_body)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=CHILD_TIMEOUT,
    )
    run_s = None
    for line in proc.stdout.splitlines():
        if line.startswith("CHILD_RUN_S "):
            run_s = float(line.split()[1])
    assert run_s is not None, proc.stdout
    return proc, run_s


def test_wedged_policy_does_not_hold_the_interpreter_open():
    proc, run_s = _run_child("    while True:\n        time.sleep(0.05)")
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "CHILD_DONE" in proc.stdout, proc.stdout
    assert run_s < RUN_BOUND_S, run_s
    print("POLICY_EXIT_WEDGED_OK")


def test_healthy_policy_child_still_completes():
    proc, run_s = _run_child("    return 0")
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "CHILD_DONE" in proc.stdout, proc.stdout
    assert run_s < RUN_BOUND_S, run_s
    print("POLICY_EXIT_HEALTHY_OK")


def test_policy_worker_is_daemon_and_not_atexit_registered():
    import concurrent.futures.thread as cft
    from concurrent.futures import ThreadPoolExecutor

    from ml.conductor.supervisor import Supervisor

    class Registry:
        def get(self, agent_id):
            return None

    sup = Supervisor(Registry())
    policy = lambda obs, agent_id: 0  # noqa: E731
    executor = sup._executor_for(policy)
    try:
        worker = executor.submit(threading.current_thread).result(timeout=2)
        assert worker.daemon is True
        assert worker not in cft._threads_queues
    finally:
        executor.shutdown(wait=False)
    # Control: a stock pool worker is joined by the interpreter-exit hook.
    stock = ThreadPoolExecutor(max_workers=1)
    try:
        other = stock.submit(threading.current_thread).result(timeout=2)
        assert not other.daemon
        assert other in cft._threads_queues
    finally:
        stock.shutdown(wait=False)
    print("POLICY_EXIT_DAEMON_OK")


def test_system_exit_policy_does_not_end_the_conductor():
    # #1706: a policy calling sys.exit() is a plugin fault: the agent dies
    # and the conductor still reaches its own stop. Code 0 and a string
    # message share the handler with a nonzero code.
    for code in ("3", "0", '"boom"'):
        proc, run_s = _run_child(f"    sys.exit({code})")
        assert proc.returncode == 0, (code, proc.stdout, proc.stderr)
        assert "CHILD_DONE" in proc.stdout, (code, proc.stdout)
        assert run_s < RUN_BOUND_S, run_s
    print("POLICY_EXIT_SYSTEM_EXIT_OK")


if __name__ == "__main__":
    test_wedged_policy_does_not_hold_the_interpreter_open()
    test_healthy_policy_child_still_completes()
    test_policy_worker_is_daemon_and_not_atexit_registered()
    test_system_exit_policy_does_not_end_the_conductor()
    print("ALL_POLICY_EXIT_OK")

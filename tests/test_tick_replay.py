"""Deterministic tick replay (#1561) and churn replay (#1563).

Run from the repo root:  python tests/test_tick_replay.py

The integration part records a short live session into a trace, then replays
it twice in fresh server processes and requires identical per-tick digests.
It also shifts one recorded command by a tick and requires the digests to
differ: that is the check "fails without the fix", because the old live path
had no fixed command/tick interleaving to compare at all.
"""

import asyncio
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import websockets  # noqa: E402

import ml.balance as balance  # noqa: E402
from ml.conductor import ChurnManager, Registry  # noqa: E402
from ml.conductor.churn import geometric_lifetime, poisson_interval  # noqa: E402
from ml.tick_trace import (  # noqa: E402
    LogicalClock,
    TraceError,
    TraceWriter,
    events_by_tick,
    events_of_kind,
    last_tick,
    load_trace,
    new_trace,
    save_trace,
    trace_digest,
)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_trace_round_trip():
    trace = new_trace(seed=700, tick_seconds=3.0, start_time=100.0)
    trace["events"].append(
        {"tick": 2, "kind": "command", "session": 4, "msg": {"cmd": "look"}}
    )
    trace["events"].append({"tick": 2, "kind": "connect", "session": 4})
    trace["events"].append({"tick": 5, "kind": "spawn", "agent_id": "a1"})
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "nested", "trace.jsonl")
        written = save_trace(trace, path)
        assert written == os.path.abspath(path)
        loaded = load_trace(written)
        assert loaded["seed"] == 700
        assert loaded["tick_seconds"] == 3.0
        assert loaded["start_time"] == 100.0
        assert loaded["events"] == trace["events"]
        assert last_tick(loaded) == 5
        assert list(events_by_tick(loaded)) == [2, 5]
        assert [e["session"] for e in events_of_kind(loaded, "connect")] == [4]
        assert trace_digest(loaded) == trace_digest(trace)
        shifted = new_trace(seed=700, tick_seconds=3.0, start_time=100.0)
        shifted["events"] = [dict(e, tick=e["tick"] + 1) for e in trace["events"]]
        assert trace_digest(shifted) != trace_digest(trace)
    print("TRACE_ROUND_TRIP_OK")


def test_trace_rejects_junk():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "bad.jsonl")
        cases = [
            "",
            "{}\n" + json.dumps({"tick": -1, "kind": "command"}) + "\n",
            json.dumps({"schema": 1}) + "\nnot-json\n",
            json.dumps({"schema": 99}) + "\n",
        ]
        for text in cases:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            try:
                load_trace(path)
            except TraceError:
                pass
            else:
                raise AssertionError(f"trace accepted: {text!r}")
        try:
            load_trace(os.path.join(tmp, "absent.jsonl"))
        except TraceError:
            pass
        else:
            raise AssertionError("missing trace must raise")
    print("TRACE_REJECTS_JUNK_OK")


def test_logical_clock_is_a_function_of_the_tick():
    clock = LogicalClock(start_time=10.0, tick_seconds=3.0)
    assert clock.now() == 10.0
    assert clock.at(4) == 22.0
    assert clock.advance() == 25.0
    assert clock.tick == 5
    print("LOGICAL_CLOCK_OK")


def test_default_churn_path_is_unchanged():
    # No seed and no replay: the shared global stream and its exact draws.
    random.seed(3)
    expected_interval = random.expovariate(2.0 / 60.0)
    random.seed(3)
    assert poisson_interval(2.0) == expected_interval
    random.seed(3)
    expected_lifetime = max(1, int(random.expovariate(1.0 / 5.0)))
    random.seed(3)
    assert geometric_lifetime(5) == expected_lifetime
    with tempfile.TemporaryDirectory() as tmp:
        churn = ChurnManager(Registry(os.path.join(tmp, "reg"), max_agents=2))
        assert churn._rng is None
        assert churn.rng is random
        assert churn.replaying is False
        assert churn.replay_ticks == 0
    print("DEFAULT_CHURN_UNCHANGED_OK")


def test_churn_replay_uses_recorded_ids_and_private_streams():
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = os.path.join(tmp, "churn.trace.jsonl")
        writer = TraceWriter(trace_path, seed=11, tick_seconds=1.0)
        live = ChurnManager(
            Registry(os.path.join(tmp, "live"), max_agents=6),
            arrivals_per_minute=6000,
            mean_lifetime_episodes=3,
            trace=writer,
        )
        for _ in range(5):
            live.tick(1.0)
        writer.close()
        recorded = load_trace(trace_path)
        spawns = events_of_kind(recorded, "spawn")
        assert len(spawns) >= 2, spawns
        assert all(row["agent_id"] for row in spawns)
        assert [row["tick"] for row in spawns] == sorted(row["tick"] for row in spawns)

        def replay(global_seed):
            # The global stream starts somewhere else in each run: the
            # replay must not read it for identity or lifetimes.
            random.seed(global_seed)
            churn = ChurnManager(
                Registry(os.path.join(tmp, f"replay-{global_seed}"), max_agents=6),
                replay=spawns,
                seed=11,
            )
            arrived = []
            for _ in range(churn.replay_ticks):
                arrived.extend(churn.tick(1.0))
            return arrived, dict(churn._lifetimes)

        first = replay(1)
        second = replay(2)
        assert first == second, (first, second)
        assert first[0] == [row["agent_id"] for row in spawns]
        assert all(value >= 1 for value in first[1].values()), first[1]
    print("CHURN_REPLAY_OK")


def test_replay_retries_refused_expiry():
    """#2219: a replay tick retries an expiry the registry lock refused."""
    from ml.conductor.registry_backend import RegistryBusy

    class BusyOnceRegistry(Registry):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.refused = 0

        def mark_dead(self, agent_id):
            if self.refused == 0:
                self.refused += 1
                raise RegistryBusy("registry lock is held by a peer")
            return super().mark_dead(agent_id)

    with tempfile.TemporaryDirectory() as tmp:
        registry = BusyOnceRegistry(os.path.join(tmp, "reg"), max_agents=2)
        churn = ChurnManager(
            registry,
            replay=[{"tick": 0, "agent_id": "b", "agent_type": "linear"}],
            seed=11,
        )
        registry.register("a", "linear")
        churn._lifetimes["a"] = 1
        assert churn.report_episode("a") is False
        assert registry.get("a").alive is True, "the refused expiry marked it dead"
        assert churn._lifetimes.get("a") == 0
        churn.tick(1.0)
        assert registry.get("a").alive is False, "replay left the expired agent alive"
        assert "a" not in churn._lifetimes
    print("CHURN_REPLAY_EXPIRY_RETRY_OK")


def test_replay_advances_arena_matches():
    """#2215: the arena clock runs on the replay logical clock."""
    import server as srv

    trace = new_trace(seed=700, tick_seconds=3.0, start_time=1000.0)
    for session, name in ((1, "ReplayClockA"), (2, "ReplayClockB")):
        trace["events"].append({"tick": 0, "kind": "connect", "session": session})
        trace["events"].append(
            {
                "tick": 0,
                "kind": "command",
                "session": session,
                "msg": {"cmd": "login", "name": name},
            }
        )
        trace["events"].append(
            {
                "tick": 0,
                "kind": "command",
                "session": session,
                "msg": {"cmd": "arena", "action": "enter", "mode": "1v1"},
            }
        )
    for tick in range(1, 6):
        trace["events"].append(
            {
                "tick": tick,
                "kind": "command",
                "session": 1,
                "msg": {"cmd": "arena", "action": "status"},
            }
        )
    saved = {
        "matches": dict(srv.ARENA_MATCHES),
        "queues": {size: list(rows) for size, rows in srv.ARENA_QUEUES.items()},
        "ratings": dict(srv.ARENA_RATINGS),
        "history": list(srv.ARENA_HISTORY),
        "scores": dict(srv.SCORES),
    }
    try:
        # A local ladder may already hold these names behind a login token.
        for name in ("ReplayClockA", "ReplayClockB"):
            srv.SCORES.pop(name.lower(), None)
        asyncio.run(srv.replay_loop(trace=trace))
        match = next(iter(srv.ARENA_MATCHES.values()))
        assert match.round >= 1, (match.state, match.round)
        digest = srv.replay_digest()
        match.round += 1
        assert srv.replay_digest() != digest, "arena state is not in the snapshot"
    finally:
        srv.ARENA_MATCHES.clear()
        srv.ARENA_MATCHES.update(saved["matches"])
        for size, rows in saved["queues"].items():
            srv.ARENA_QUEUES[size][:] = rows
        srv.ARENA_RATINGS.clear()
        srv.ARENA_RATINGS.update(saved["ratings"])
        srv.ARENA_HISTORY[:] = saved["history"]
        srv.SCORES.clear()
        srv.SCORES.update(saved["scores"])
    print("REPLAY_ARENA_OK")


def _start_server(env_extra):
    ports = {"port": free_port(), "http": free_port(), "gm": free_port()}
    env = dict(os.environ)
    env.update(env_extra)
    proc = subprocess.Popen(
        [
            sys.executable,
            os.path.join(SRC, "server.py"),
            "--host",
            "127.0.0.1",
            "--port",
            str(ports["port"]),
            "--http-host",
            "127.0.0.1",
            "--http-port",
            str(ports["http"]),
            "--gm-port",
            str(ports["gm"]),
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 90
    while time.time() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"server exited early with {proc.returncode}")
        healthy = False
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{ports['http']}/health", timeout=1
            ) as response:
                healthy = response.status == 200
        except OSError:
            pass
        if healthy:
            # The dashboard binds before the game socket, so a healthy HTTP
            # port does not mean the game port accepts a connection yet.
            try:
                socket.create_connection(
                    ("127.0.0.1", ports["port"]), timeout=1
                ).close()
                return proc, ports
            except OSError:
                pass
        time.sleep(0.1)
    proc.kill()
    raise AssertionError("server never became healthy")


async def _record_session(port):
    async def drive(name, direction):
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:

            async def send(msg):
                await ws.send(json.dumps(msg))
                await asyncio.sleep(0.05)

            await send({"cmd": "login", "name": name})
            await send({"cmd": "stats"})
            await send({"cmd": "market_list"})
            await send({"cmd": "look"})
            await asyncio.sleep(3.3)
            await send({"cmd": "move", "dir": direction})
            await asyncio.sleep(3.3)
            await send({"cmd": "inventory"})
            await asyncio.sleep(0.3)

    # Two sessions at once: the trace must replay a real interleaving.
    await asyncio.gather(drive("Recorder", "north"), drive("Second", "east"))


def _stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def test_record_then_replay_is_exact():
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = os.path.join(tmp, "server.trace.jsonl")
        data_dir = os.path.join(tmp, "data")
        os.makedirs(data_dir)
        proc, ports = _start_server(
            {
                "TEXTMMO_DATA_DIR": data_dir,
                "TEXTMMO_GM_SEED": "700",
                "TEXTMMO_REPLAY_RECORD": trace_path,
                "TEXTMMO_LOG_FILE": os.path.join(tmp, "server.log"),
            }
        )
        try:
            asyncio.run(_record_session(ports["port"]))
            time.sleep(0.5)  # let the disconnect cleanup record itself
        finally:
            _stop(proc)

        trace = load_trace(trace_path)
        commands = events_of_kind(trace, "command")
        assert events_of_kind(trace, "connect"), "no connection recorded"
        assert any(row["msg"].get("cmd") == "move" for row in commands), commands
        assert all("token" not in row["msg"] for row in commands), "token leaked"
        assert len({row["tick"] for row in commands}) >= 2, "one tick only"
        assert last_tick(trace) >= 2

        _, results = balance.replay_runs(trace_path, repeats=2)
        fingerprints = [result["fingerprint"] for result in results]
        assert fingerprints[0] and fingerprints[0] == fingerprints[1], fingerprints
        assert results[0]["digests"] == results[1]["digests"]

        # The gate check itself passes in replay mode, and stays blocking
        # even though H0 keeps live equality as an observation (#1561).
        _, _, check = balance.replay_check(trace_path, repeats=2)
        assert check["id"] == "determinism.same_seed.700", check
        assert check["status"] == "pass" and check["blocking"] is True, check
        assert check.get("replay") is True and "out_of_scope" not in check, check

        # Sensitivity: one command moved by one tick changes the digests, so
        # a diverging interleaving can never pass this check.
        shifted = load_trace(trace_path)
        for event in shifted["events"]:
            if event.get("kind") == "command" and event["msg"].get("cmd") == "move":
                event["tick"] += 1
                break
        shifted_path = os.path.join(tmp, "shifted.trace.jsonl")
        save_trace(shifted, shifted_path)
        _, shifted_results = balance.replay_runs(shifted_path, repeats=1)
        assert (
            shifted_results[0]["digests"] != results[0]["digests"]
        ), "a shifted command must change the replay digest"
    print("RECORD_REPLAY_EXACT_OK")


def main():
    test_trace_round_trip()
    test_trace_rejects_junk()
    test_logical_clock_is_a_function_of_the_tick()
    test_default_churn_path_is_unchanged()
    test_churn_replay_uses_recorded_ids_and_private_streams()
    test_replay_retries_refused_expiry()
    test_replay_advances_arena_matches()
    test_record_then_replay_is_exact()
    print("ALL_TICK_REPLAY_OK")


if __name__ == "__main__":
    main()

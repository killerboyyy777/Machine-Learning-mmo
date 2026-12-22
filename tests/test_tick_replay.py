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
    append_event,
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
            json.dumps({"schema": True}) + "\n",
            json.dumps({"schema": 1.0}) + "\n",
            json.dumps({"schema": 1, "seed": "abc"}) + "\n",
            json.dumps({"schema": 1, "seed": float("inf")}) + "\n",
            json.dumps({"schema": 1, "tick_seconds": "oops"}) + "\n",
            json.dumps({"schema": 1, "tick_seconds": 0}) + "\n",
            json.dumps({"schema": 1, "tick_seconds": -1.0}) + "\n",
            json.dumps({"schema": 1, "start_time": "soon"}) + "\n",
            # A deeply nested line exhausts the parser's stack. That is a
            # RecursionError, not a ValueError, so it escaped as a
            # traceback instead of a TraceError (#2470).
            json.dumps({"schema": 1}) + "\n" + "[" * 100000 + "]" * 100000 + "\n",
            # An unknown kind is a silent no-op in replay and an unhashable
            # session crashes it, so both are refused at load (#2334).
            json.dumps({"schema": 1})
            + "\n"
            + json.dumps({"tick": 0, "kind": "commmand", "session": 1})
            + "\n",
            json.dumps({"schema": 1})
            + "\n"
            + json.dumps({"tick": 0, "kind": "connect", "session": []})
            + "\n",
            json.dumps({"schema": 1})
            + "\n"
            + json.dumps({"tick": 0, "kind": "command", "session": True})
            + "\n",
            json.dumps({"schema": 1})
            + "\n"
            + json.dumps({"tick": 0, "kind": "disconnect", "session": "1"})
            + "\n",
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
        with open(path, "wb") as handle:
            handle.write(json.dumps({"schema": 1}).encode("utf-8") + b"\n\xff\n")
        try:
            load_trace(path)
        except TraceError as exc:
            assert "UTF-8" in str(exc), exc
        else:
            raise AssertionError("invalid UTF-8 must raise TraceError")
        try:
            load_trace(os.path.join(tmp, "absent.jsonl"))
        except TraceError:
            pass
        else:
            raise AssertionError("missing trace must raise")
    print("TRACE_REJECTS_JUNK_OK")


def test_append_event_rejects_coerced_ticks():
    # int() turned True into 1 and 1.9 into 1, so a malformed tick was
    # recorded as a different one (#2334).
    for tick in (True, False, 1.0, 1.9, float("inf"), "3"):
        trace = new_trace()
        try:
            append_event(trace, tick, "command", session=1)
        except TraceError:
            pass
        else:
            raise AssertionError(f"append_event accepted tick {tick!r}")
        assert trace["events"] == []
    assert append_event(new_trace(), 3, "command", session=1)["tick"] == 3
    print("APPEND_EVENT_TICK_OK")


def test_replay_cli_reports_bad_traces_cleanly():
    with tempfile.TemporaryDirectory() as tmp:
        cases = {
            "bad_seed.jsonl": json.dumps({"schema": 1, "seed": "abc"}) + "\n",
            "bad_tick.jsonl": json.dumps({"schema": 1, "tick_seconds": "oops"}) + "\n",
        }
        for name, text in cases.items():
            path = os.path.join(tmp, name)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(SRC, "ml", "balance.py"),
                    "replay",
                    "--trace",
                    path,
                    "--repeats",
                    "1",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 2, (name, proc.returncode, proc.stderr)
            assert "Traceback" not in proc.stderr, proc.stderr
            assert "[balance] replay failed:" in proc.stderr, proc.stderr
        path = os.path.join(tmp, "bad_utf8.jsonl")
        with open(path, "wb") as handle:
            handle.write(json.dumps({"schema": 1}).encode("utf-8") + b"\n\xff\n")
        proc = subprocess.run(
            [
                sys.executable,
                os.path.join(SRC, "ml", "balance.py"),
                "replay",
                "--trace",
                path,
                "--repeats",
                "1",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2, (proc.returncode, proc.stderr)
        assert "Traceback" not in proc.stderr, proc.stderr
        assert "UTF-8" in proc.stderr, proc.stderr
    print("REPLAY_CLI_INPUT_OK")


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


async def _record_session(port, token=None):
    async def drive(name, direction):
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:

            async def send(msg):
                await ws.send(json.dumps(msg))
                await asyncio.sleep(0.05)

            login = {"cmd": "login", "name": name}
            if token is not None:
                login["token"] = token
            await send(login)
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


async def _record_relogin(port, name="Repeat", token="live-secret-012345"):
    """Two connections with the same name: the second meets the first token."""
    for _ in range(2):
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await ws.send(json.dumps({"cmd": "login", "name": name, "token": token}))
            await asyncio.sleep(0.2)
            await ws.send(json.dumps({"cmd": "look"}))
            await asyncio.sleep(0.1)
            await ws.send(json.dumps({"cmd": "move", "dir": "north"}))
            await asyncio.sleep(0.2)
        await asyncio.sleep(0.3)


def _stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def _replay_env(tmp, trace_path, out_path=None):
    """Child environment for a standalone replay, with no seed override."""
    env = dict(os.environ)
    env.pop("TEXTMMO_GM_SEED", None)
    env.pop("TEXTMMO_REPLAY_RECORD", None)
    env.update(
        TEXTMMO_DATA_DIR=os.path.join(tmp, "data"),
        TEXTMMO_REPLAY_PLAY=trace_path,
        TEXTMMO_REPLAY_OUT=out_path or os.path.join(tmp, "replay.json"),
        TEXTMMO_LOG_FILE=os.path.join(tmp, "server.log"),
    )
    return env


def _run_replay_server(env, timeout=180):
    return subprocess.run(
        [
            sys.executable,
            os.path.join(SRC, "server.py"),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--http-host",
            "127.0.0.1",
            "--http-port",
            "0",
            "--gm-port",
            "0",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _replay_runs_with_gate(trace_path):
    """replay_runs with TEXTMMO_REQUIRE_TOKEN=1 in the child, restored after."""
    previous = os.environ.get("TEXTMMO_REQUIRE_TOKEN")
    os.environ["TEXTMMO_REQUIRE_TOKEN"] = "1"
    try:
        _, results = balance.replay_runs(trace_path, repeats=1)
    finally:
        if previous is None:
            os.environ.pop("TEXTMMO_REQUIRE_TOKEN", None)
        else:
            os.environ["TEXTMMO_REQUIRE_TOKEN"] = previous
    return results


def test_standalone_replay_uses_the_trace_seed():
    # README's standalone play (no TEXTMMO_GM_SEED) must match the harness,
    # which seeds the child from the trace: treasury, claim stream and world
    # RNG all derive from the header seed.
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = os.path.join(tmp, "seed.trace.jsonl")
        # Fractional on purpose: the harness passes int(float(seed)) to the
        # child, so the standalone path must truncate the same way.
        trace = new_trace(seed=700.5, tick_seconds=1.0)
        trace["events"] = [
            {"tick": 0, "kind": "connect", "session": 1},
            {
                "tick": 0,
                "kind": "command",
                "session": 1,
                "msg": {"cmd": "login", "name": "SeedUser"},
            },
            {"tick": 0, "kind": "command", "session": 1, "msg": {"cmd": "look"}},
        ]
        save_trace(trace, trace_path)
        _, results = balance.replay_runs(trace_path, repeats=1)
        expected = results[0]
        assert expected["tables"]["treasury"] == 700.0, expected["tables"]
        out = os.path.join(tmp, "standalone.json")
        proc = _run_replay_server(_replay_env(tmp, trace_path, out))
        assert proc.returncode == 0, proc.stdout + proc.stderr
        with open(out, encoding="utf-8") as handle:
            standalone = json.load(handle)
        assert standalone["tables"]["treasury"] == 700.0, standalone["tables"]
        assert standalone["fingerprint"] == expected["fingerprint"], (
            standalone["fingerprint"],
            expected["fingerprint"],
        )
        assert standalone["digests"] == expected["digests"]
    print("STANDALONE_SEED_OK")


def test_failed_replay_exits_nonzero():
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = os.path.join(tmp, "bad.trace.jsonl")
        trace = new_trace(seed=700, tick_seconds=1.0)
        trace["events"] = [
            {"tick": 0, "kind": "command", "session": 999, "msg": {"cmd": "look"}}
        ]
        save_trace(trace, trace_path)
        out = os.path.join(tmp, "replay.json")
        proc = _run_replay_server(_replay_env(tmp, trace_path, out))
        assert proc.returncode != 0, proc.returncode
        assert not os.path.exists(out), "a failed replay must not write a result"
        with open(
            os.path.join(tmp, "server.log"), encoding="utf-8", errors="replace"
        ) as handle:
            log = handle.read()
        assert "[replay] failed" in log, log[-2000:]
    print("FAILED_REPLAY_EXIT_OK")


def test_token_gated_trace_replays_under_the_gate():
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = os.path.join(tmp, "gated.trace.jsonl")
        data_dir = os.path.join(tmp, "data")
        os.makedirs(data_dir)
        proc, ports = _start_server(
            {
                "TEXTMMO_DATA_DIR": data_dir,
                "TEXTMMO_GM_SEED": "700",
                "TEXTMMO_REQUIRE_TOKEN": "1",
                "TEXTMMO_REPLAY_RECORD": trace_path,
                "TEXTMMO_LOG_FILE": os.path.join(tmp, "server.log"),
            }
        )
        try:
            asyncio.run(_record_session(ports["port"], token="live-secret-012345"))
            time.sleep(0.5)
        finally:
            _stop(proc)
        trace = load_trace(trace_path)
        logins = [
            row
            for row in events_of_kind(trace, "command")
            if row["msg"].get("cmd") == "login"
        ]
        assert logins, "no login recorded"
        assert all("token" not in row["msg"] for row in logins), logins
        assert events_of_kind(trace, "auth"), "no authenticated login recorded"

        gated = _replay_runs_with_gate(trace_path)
        _, plain = balance.replay_runs(trace_path, repeats=1)
        assert gated[0]["fingerprint"] == plain[0]["fingerprint"], (
            gated[0]["fingerprint"],
            plain[0]["fingerprint"],
        )
    print("TOKEN_GATED_REPLAY_OK")


def test_repeated_login_replays_under_the_gate():
    # A second login of the same name meets the unconfirmed token the first
    # one minted. Under the gate only the recorded auth marker lets it through,
    # so stripping the marker must make the gated replay diverge.
    with tempfile.TemporaryDirectory() as tmp:
        trace_path = os.path.join(tmp, "relogin.trace.jsonl")
        data_dir = os.path.join(tmp, "data")
        os.makedirs(data_dir)
        proc, ports = _start_server(
            {
                "TEXTMMO_DATA_DIR": data_dir,
                "TEXTMMO_GM_SEED": "700",
                "TEXTMMO_REQUIRE_TOKEN": "1",
                "TEXTMMO_REPLAY_RECORD": trace_path,
                "TEXTMMO_LOG_FILE": os.path.join(tmp, "server.log"),
            }
        )
        try:
            asyncio.run(_record_relogin(ports["port"]))
            time.sleep(0.5)
        finally:
            _stop(proc)
        trace = load_trace(trace_path)
        logins = [
            row
            for row in events_of_kind(trace, "command")
            if row["msg"].get("cmd") == "login"
        ]
        assert len(logins) == 2, logins
        assert len(events_of_kind(trace, "auth")) == 2, events_of_kind(trace, "auth")
        assert all("token" not in row["msg"] for row in logins), logins

        gated = _replay_runs_with_gate(trace_path)
        _, plain = balance.replay_runs(trace_path, repeats=1)
        assert gated[0]["fingerprint"] == plain[0]["fingerprint"], (
            gated[0]["fingerprint"],
            plain[0]["fingerprint"],
        )
        print("RELOGIN_GATED_OK")

        stripped = load_trace(trace_path)
        stripped["events"] = [
            event for event in stripped["events"] if event.get("kind") != "auth"
        ]
        stripped_path = os.path.join(tmp, "relogin-stripped.trace.jsonl")
        save_trace(stripped, stripped_path)
        gated = _replay_runs_with_gate(stripped_path)
        _, plain = balance.replay_runs(stripped_path, repeats=1)
        assert gated[0]["fingerprint"] != plain[0]["fingerprint"], (
            "the gate must reject logins without the auth marker",
            gated[0]["fingerprint"],
        )
    print("AUTH_MARKER_REQUIRED_OK")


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
    test_append_event_rejects_coerced_ticks()
    test_replay_cli_reports_bad_traces_cleanly()
    test_logical_clock_is_a_function_of_the_tick()
    test_default_churn_path_is_unchanged()
    test_churn_replay_uses_recorded_ids_and_private_streams()
    test_replay_retries_refused_expiry()
    test_replay_advances_arena_matches()
    test_record_then_replay_is_exact()
    test_standalone_replay_uses_the_trace_seed()
    test_failed_replay_exits_nonzero()
    test_token_gated_trace_replays_under_the_gate()
    test_repeated_login_replays_under_the_gate()
    print("ALL_TICK_REPLAY_OK")


if __name__ == "__main__":
    main()

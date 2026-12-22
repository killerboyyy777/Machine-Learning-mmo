"""Cross-platform launcher for the text MMO engine + bots (stdlib only).

Replaces all 7 Windows-only .bat launchers with subcommands that work on
Windows, Linux, and macOS. `serve` keeps start.bat parity (banner,
verbose logs, default ports) and adds what the .bat could not do: an
optional bot farm alongside the server and fail-fast port-taken errors.

Usage:
    python src/start.py                                   # serve, defaults
    python src/start.py serve --roles "gather:8,dungeon:4,market:3,commissioner:2"
    python src/start.py tui                               # terminal dashboard (TUI)
    python src/start.py botfarm -- --bots 8 --steps 10000  # extra args pass through
    python src/start.py client -- --name MLAgent --steps 5000
    python src/start.py torch-bot [-- --demo]
    python src/start.py torch-farm [-- --agents 4 --steps 1000000]
    python src/start.py torch-batch-loop [steps] [rounds]  # stops on a failed worker
"""

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable or "python3"

GAME_PORT = 8765
HTTP_PORT = 8766
GM_PORT = 8767
DEFAULT_URL = "ws://localhost:8765"
_TORCH_BATCH_POLL_SECONDS = 5.0
# An abandoned batch-loop directory is pruned after this age. A live loop
# keeps writing to its directory, so its mtime stays fresh (#2331).
_TORCH_BATCH_STALE_SECONDS = 24 * 3600

SERVICES = (
    ("game server", "--port"),
    ("dashboard", "--http-port"),
    ("GM stream", "--gm-port"),
)


def launch_name(argv0=None):
    """The command a user can type to start the server again (#2383).

    A wheel install runs the small-text-mmo console script; a checkout runs
    this file, where the console script may not be installed.
    """
    name = os.path.basename(argv0 or sys.argv[0]).lower()
    if name.startswith("small-text-mmo"):
        return "small-text-mmo"
    return "python src/start.py"


def port_taken(port):
    """True when nothing can bind 127.0.0.1:port (i.e. it is in use)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def check_ports(game, http, gm):
    """Fail fast naming the taken service, port, and override flag."""
    taken = [
        (name, flag, port)
        for (name, flag), port in zip(SERVICES, (game, http, gm), strict=False)
        if port_taken(port)
    ]
    if not taken:
        return True
    for name, _flag, port in taken:
        print(f"error: port {port} ({name}) is already in use.", file=sys.stderr)
    print("Stop the other process, or move this server, e.g.:", file=sys.stderr)
    print(
        f"  {launch_name()} --port 8770 --http-port 8771 --gm-port 8772",
        file=sys.stderr,
    )
    return False


def port_number(value):
    """argparse type for a TCP port, so bind() never sees an overflow."""
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid port: {value!r}") from None
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"port must be 0-65535, got {port}")
    return port


def _url_host(host=None):
    """The dashboard host to print and probe (#2157).

    The child server reads TEXTMMO_HTTP_HOST, which may name ::1 or a LAN
    address where 127.0.0.1 answers nothing. A wildcard bind still answers on
    loopback, so probe that.
    """
    host = host or os.environ.get("TEXTMMO_HTTP_HOST") or "127.0.0.1"
    host = str(host).strip("[]")
    if host == "0.0.0.0":
        host = "127.0.0.1"
    elif host == "::":
        # The IPv6 wildcard can be v6-only (the Windows default), so loopback
        # v4 proves nothing; [::1] answers under both settings.
        host = "::1"
    if ":" in host:
        # A zone id is not a legal URL character before the escape.
        host = f"[{host.replace('%', '%25')}]"
    return host


def health_url(http_port, host=None):
    """The /health URL for the address the dashboard actually binds."""
    return f"http://{_url_host(host)}:{http_port}/health"


def dashboard_url(http_port, host=None):
    """The dashboard URL for that same address, shown in the banner (#2209)."""
    return f"http://{_url_host(host)}:{http_port}/"


def wait_healthy(http_port, proc, timeout=15.0, host=None):
    """Wait for /health (or an early server exit) after launch."""
    url = health_url(http_port, host)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            print(
                f"error: server exited early with code {proc.poll()}.",
                file=sys.stderr,
            )
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            time.sleep(0.5)
    print("error: server did not answer /health in time.", file=sys.stderr)
    return False


def stop(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _set_stop_signals(handler):
    """Install handler for SIGTERM/SIGHUP, returning what to restore."""
    saved = {}
    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            saved[sig] = signal.signal(sig, handler)
        except (OSError, ValueError, RuntimeError):
            # Not the main thread, or the platform refuses this signal.
            continue
    return saved


def _install_stop_signals():
    """Route SIGTERM/SIGHUP through the Ctrl+C path (#2411).

    serve's cleanup runs from the KeyboardInterrupt handler, so a service
    manager's SIGTERM must raise it too, or the server and farm are orphaned.
    Install before spawning anything: a signal in the spawn window would
    otherwise kill the launcher and leave the child behind (#2451).
    Returns the handlers to restore.
    """

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    return _set_stop_signals(interrupt)


def _restore_stop_signals(saved):
    for sig, handler in saved.items():
        try:
            signal.signal(sig, handler)
        except (OSError, ValueError, RuntimeError):
            pass


def run_child(script, args, env_extra=None, banner_lines=(), cwd=None):
    """Run a repo script once, echoing its exit code (bat parity)."""
    for line in banner_lines:
        print(line)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.update(env_extra or {})
    proc = subprocess.Popen([PYTHON, script] + args, cwd=cwd or os.getcwd(), env=env)
    try:
        code = proc.wait()
    except KeyboardInterrupt:
        print()
        stop(proc)
        # None marks an interruption, so a caller that restarts on a clean
        # exit (the bot farm) can tell the two apart (#2341).
        return None
    print()
    print(f"exited with code {code}.")
    return code or 0


def cmd_serve(args):
    os.environ["TEXTMMO_VERBOSE"] = "1"
    print("=" * 60)
    print(" Text MMO Engine + Live Dashboard")
    print("=" * 60)
    print()
    print(f"  Game server:    ws://localhost:{args.port}")
    print(f"  Live dashboard: {dashboard_url(args.http_port)}")
    print(
        f"  GM stream:      ws://127.0.0.1:{args.gm_port}"
        " (dashboard GM tab, loopback-only)"
    )
    print()
    cmd = launch_name()
    print(f"  Train the ML bot:    {cmd} client    (single agent)")
    print(f"                       {cmd} botfarm   (N concurrent bots)")
    print(f"                       {cmd} torch-bot      (PyTorch DQN, single)")
    print(f"                       {cmd} torch-farm     (PyTorch DQN, N agents)")
    print(f"                       {cmd} torch-batch-loop (4 agents, batches)")
    print("  GM console:          the dashboard's GM tab  (local, no auth)")
    print()
    if args.roles:
        print(
            f"  Bot farm:          roles={args.roles}"
            f" bots={args.bots or 'farm default'}"
        )
        print()
    print("  This window shows live logs (every command, HTTP hits,")
    print("  connections). Press Ctrl+C to stop the whole thing.")
    print("=" * 60)
    print()
    if not check_ports(args.port, args.http_port, args.gm_port):
        return 2
    saved_signals = _install_stop_signals()
    server = None
    farm = None
    try:
        server = subprocess.Popen(
            [
                PYTHON,
                os.path.join(HERE, "server.py"),
                "--port",
                str(args.port),
                "--http-port",
                str(args.http_port),
                "--gm-port",
                str(args.gm_port),
            ],
            # A wheel lives in site-packages; keep mutable state in the caller's cwd.
            cwd=os.getcwd(),
        )
        if not wait_healthy(args.http_port, server):
            stop(server)
            return 1
        if args.roles:
            farm_cmd = [
                PYTHON,
                os.path.join(HERE, "ml", "ml_botfarm.py"),
                "--roles",
                args.roles,
                "--url",
                f"ws://127.0.0.1:{args.port}",
                "--name-prefix",
                "StartFarm",
            ]
            if args.bots is not None:
                farm_cmd += ["--bots", str(args.bots)]
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            farm = subprocess.Popen(farm_cmd, cwd=os.getcwd(), env=env)
            print(f"bot farm starting (roles={args.roles})")
        farm_reported = False
        while True:
            code = server.poll()
            if code is not None:
                break
            # A dead farm would otherwise sit as a zombie until the server
            # stops, and the launcher would never say it died (#2412).
            if farm is not None and not farm_reported and farm.poll() is not None:
                farm_reported = True
                print(
                    f"bot farm exited with code {farm.returncode};"
                    " the server keeps running.",
                    flush=True,
                )
            time.sleep(0.5)
        print()
        print("Server stopped (it may have crashed, or the port is in use).")
        return code or 0
    except KeyboardInterrupt:
        print()
        print("Stopping...")
        return 0
    finally:
        # A second SIGTERM must not interrupt the cleanup and skip a child
        # (#2451); ignore stop signals until both are stopped.
        _set_stop_signals(signal.SIG_IGN)
        try:
            stop(farm)
            stop(server)
        finally:
            _restore_stop_signals(saved_signals)


def cmd_client(args):
    return run_child(
        os.path.join(HERE, "ml", "ml_client.py"),
        ["--url", args.url] + args.extra,
        banner_lines=(
            "=" * 60,
            " ML Client - online Q-learning agent (trains a character)",
            "=" * 60,
            "",
            f" Make sure the engine is running ({launch_name()}).",
            "",
        ),
    )


def cmd_tui(args):
    return run_child(
        "-m",
        ["tui"] + args.extra,
        # tui is a package beside this script, not an installed one: the
        # child needs src/ as its working directory to import it.
        cwd=HERE,
        banner_lines=(
            "=" * 60,
            " Text MMO Terminal UI",
            "=" * 60,
            "",
            " Reads the dashboard /api/state. Make sure the engine is running.",
            "",
        ),
    )


def cmd_botfarm(args):
    print("=" * 60)
    print(" ML Bot Farm - train bots, restart only on normal exit")
    print("=" * 60)
    print()
    print(f" Make sure the engine is running ({launch_name()}).")
    print(" Default: 4 bots until stopped.")
    print()
    base = ["--url", args.url] + args.extra
    while True:
        code = run_child(os.path.join(HERE, "ml", "ml_botfarm.py"), base)
        if code is None:
            print("Bot farm stopped.")
            return 0
        if code != 0:
            print("Bot farm stopped.")
            return code
        print()
        print("Restarting bot farm in 5 seconds... (Ctrl+C stops it)")
        try:
            time.sleep(5)
        except KeyboardInterrupt:
            print()
            print("Bot farm stopped.")
            return 0


def cmd_torch_bot(args):
    return run_child(
        os.path.join(HERE, "torch_agents", "dqn_agent.py"),
        ["--url", args.url] + args.extra,
        banner_lines=(
            "=" * 60,
            " PyTorch DQN Agent for Text MMO",
            "=" * 60,
            "",
            f" Requires: server running ({launch_name()}) and PyTorch installed.",
            "",
        ),
    )


def _extra_option(extra, name, default):
    for index, token in enumerate(extra):
        if token == name and index + 1 < len(extra):
            return extra[index + 1]
        if token.startswith(name + "="):
            return token.split("=", 1)[1]
    return default


def cmd_torch_farm(args):
    agents = _extra_option(args.extra, "--agents", "4")
    return run_child(
        os.path.join(HERE, "torch_agents", "torch_farm.py"),
        ["--url", args.url] + args.extra,
        banner_lines=(
            "=" * 60,
            " Shared Torch DQN Farm",
            "=" * 60,
            f" Agents: {agents} (one policy, one checkpoint writer).",
            f" Server: {args.url} (must be running first)",
            "",
        ),
    )


def _spawn_dqn_child(name, steps, url, pid_file=None, weights=None, best_weights=None):
    """The DQN trainer is a direct child of the worker so its exit code is
    known and its lifetime can be bounded by the worker's finally block."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    argv = [
        PYTHON,
        os.path.join(HERE, "torch_agents", "dqn_agent.py"),
        "--name",
        name,
        "--steps",
        str(steps),
        "--url",
        url,
    ]
    # Each batch worker owns its checkpoint pair: four trainers sharing one
    # data directory otherwise overwrite each other's weights and best file.
    if weights:
        argv += ["--weights", weights]
    if best_weights:
        argv += ["--best-weights", best_weights]
    child = subprocess.Popen(
        argv,
        cwd=os.getcwd(),
        env=env,
    )
    if pid_file:
        try:
            with open(pid_file, "w") as f:
                f.write(str(child.pid))
        except OSError:
            pass
    return child


def cmd_torch_batch_worker(args):
    """One batch worker: own the DQN child, always write its exit code."""
    code = 1
    child = None
    pid_file = args.done_file + ".pid"
    try:
        child = _spawn_dqn_child(
            args.name,
            args.steps,
            args.url,
            pid_file,
            getattr(args, "weights", None),
            getattr(args, "best_weights", None),
        )
        code = child.wait()
    except KeyboardInterrupt:
        print()
        print(f"[torch-batch-worker] {args.name}: interrupted", file=sys.stderr)
    finally:
        if child is not None:
            try:
                stop(child)
            except OSError:
                pass
        # A live child pid on disk means this worker died without reaping it.
        try:
            os.remove(pid_file)
        except OSError:
            pass
    try:
        with open(args.done_file, "w") as f:
            f.write(str(code))
    except OSError as e:
        print(f"warning: could not write done marker: {e}", file=sys.stderr)
    return code


def _torch_worker_popen_kwargs():
    """Isolate workers so the loop can signal their whole process group/tree."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _spawn_torch_batch_worker(
    name, steps, done, url, log, weights=None, best_weights=None
):
    argv = [
        PYTHON,
        os.path.join(HERE, "start.py"),
        "torch-batch-worker",
        name,
        str(steps),
        done,
        "--url",
        url,
    ]
    if weights:
        argv += ["--weights", weights]
    if best_weights:
        argv += ["--best-weights", best_weights]
    with open(log, "w") as lf:
        return subprocess.Popen(
            argv,
            cwd=os.getcwd(),
            stdout=lf,
            stderr=subprocess.STDOUT,
            **_torch_worker_popen_kwargs(),
        )


def _torch_group_alive(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_child_by_pid(pid_file):
    """On Windows the worker's DQN child cannot be reached through a dead
    wrapper's process group, so the worker records its pid for this path."""
    if not pid_file:
        return
    try:
        with open(pid_file) as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return
    try:
        subprocess.run(
            ["taskkill", "/F", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        pass


def _kill_process_tree(proc, child_pid_file=None):
    """Stop a worker and its DQN child, even after the wrapper has exited.

    A SIGKILLed wrapper leaves its child alive: POSIX keeps the isolated
    process group, while Windows needs the child pid the worker recorded.
    """
    if proc is None:
        return
    pid = getattr(proc, "pid", None)
    if pid is not None:
        if os.name == "nt":
            if proc.poll() is None:
                try:
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                except OSError:
                    pass
            _kill_child_by_pid(child_pid_file)
        else:
            # Never gate killpg on proc.poll(): the group outlives its leader.
            try:
                os.killpg(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            else:
                deadline = time.monotonic() + 1.0
                while _torch_group_alive(pid) and time.monotonic() < deadline:
                    time.sleep(0.05)
                if _torch_group_alive(pid):
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                    proc.wait()
                    deadline = time.monotonic() + 1.0
                    while _torch_group_alive(pid) and time.monotonic() < deadline:
                        time.sleep(0.05)
    if proc.poll() is None:
        try:
            stop(proc)
        except OSError:
            pass


def _torch_done_code(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def cmd_torch_batch_loop(args):
    steps = args.steps if args.steps >= 1 else 2000
    rounds = max(args.rounds, 0)
    # One stable root, one subdirectory per loop: a fixed run dir let a second
    # concurrent loop wipe the first loop's live logs and done markers
    # (#2331). A live run keeps touching its directory, so only an abandoned
    # one older than a day is pruned, and only one per new run.
    root_dir = os.path.join(tempfile.gettempdir(), "textmmo_torch_batch")
    os.makedirs(root_dir, exist_ok=True)
    now = time.time()
    stale = []
    for name in os.listdir(root_dir):
        path = os.path.join(root_dir, name)
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        if now - mtime >= _TORCH_BATCH_STALE_SECONDS:
            stale.append((mtime, path))
    if stale:
        shutil.rmtree(min(stale)[1], ignore_errors=True)
    run_dir = tempfile.mkdtemp(prefix="run_", dir=root_dir)
    print("=" * 60)
    print(" Torch Agent Batch Loop")
    print("=" * 60)
    print()
    print(f" Server:       {args.url} (must be running first)")
    print(" Batch size:   4 concurrent agents")
    print(f" Steps/agent:  {steps}")
    print(f" Rounds:       {rounds} (0 = forever)")
    print(f" Logs/markers: {run_dir}")
    print()
    print(" Each completed batch is replaced by four fresh characters.")
    print(" Press Ctrl+C to stop the loop and its current agents.")
    print("=" * 60)
    print()
    procs = []
    failed = False
    try:
        rnd = 0
        while rounds <= 0 or rnd < rounds:
            names = [f"TorchBatch{rnd}_{i}" for i in range(4)]
            print(f"Starting batch {rnd} ...")
            procs = []
            for name in names:
                log = os.path.join(run_dir, name + ".log")
                done = os.path.join(run_dir, name + ".done")
                try:
                    os.remove(done)
                except OSError:
                    pass
                print(f"  Launching {name} > {log}")
                weights = os.path.join(run_dir, name + "_weights.pt")
                best_weights = os.path.join(run_dir, name + "_best.pt")
                procs.append(
                    {
                        "name": name,
                        "log": log,
                        "done": done,
                        "proc": _spawn_torch_batch_worker(
                            name, steps, done, args.url, log, weights, best_weights
                        ),
                    }
                )
            while True:
                try:
                    time.sleep(_TORCH_BATCH_POLL_SECONDS)
                except KeyboardInterrupt:
                    print()
                    print("Stopping loop and current agents...")
                    return 0
                finished = 0
                failure = None
                for rec in procs:
                    if os.path.exists(rec["done"]):
                        code = _torch_done_code(rec["done"])
                        if code != 0:
                            failure = (rec, f"exit code {code}")
                            break
                        finished += 1
                        continue
                    code = rec["proc"].poll()
                    if code is not None:
                        failure = (
                            rec,
                            f"exit code {code} without writing a done marker",
                        )
                        break
                if failure is not None:
                    rec, why = failure
                    failed = True
                    print(
                        f"Batch {rnd} failed: worker {rec['name']} {why}; "
                        f"log: {rec['log']}",
                        file=sys.stderr,
                    )
                    return 1
                if finished == len(procs):
                    break
            print(f"Batch {rnd} finished. Logs are in {run_dir}.")
            rnd += 1
        print(f"Requested batch count reached. Logs are in {run_dir}.")
        return 0
    finally:
        for rec in procs:
            _kill_process_tree(rec["proc"], rec["done"] + ".pid")
        # A failed batch keeps its logs for the message above; the next run
        # prunes that directory as its stale sibling.
        if not failed:
            shutil.rmtree(run_dir, ignore_errors=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Cross-platform launcher for the text MMO (replaces all .bat files)."
    )
    sub = ap.add_subparsers(dest="cmd")

    p_serve = sub.add_parser(
        "serve", help="engine + dashboard (default, start.bat parity)"
    )
    # SUPPRESS: a subparser default would overwrite a flag given before the
    # subcommand, since `serve` shares these options with the top-level parser.
    p_serve.add_argument("--port", type=port_number, default=argparse.SUPPRESS)
    p_serve.add_argument("--http-port", type=port_number, default=argparse.SUPPRESS)
    p_serve.add_argument("--gm-port", type=port_number, default=argparse.SUPPRESS)
    p_serve.add_argument("--roles", default=argparse.SUPPRESS)
    p_serve.add_argument("--bots", type=int, default=argparse.SUPPRESS)
    p_serve.set_defaults(func=cmd_serve)

    def add_runner(name, help_text, func, url=True):
        p = sub.add_parser(name, help=help_text)
        if url:
            p.add_argument("--url", default=DEFAULT_URL)
        p.add_argument("extra", nargs=argparse.REMAINDER)
        p.set_defaults(func=func)
        return p

    add_runner("client", "single Q-learning agent (ml_client.bat parity)", cmd_client)
    add_runner("botfarm", "N concurrent bots, restart on clean exit", cmd_botfarm)
    add_runner("torch-bot", "PyTorch DQN single agent", cmd_torch_bot)
    add_runner("torch-farm", "PyTorch DQN shared farm", cmd_torch_farm)

    p_tui = sub.add_parser("tui", help="terminal dashboard over /api/state")
    p_tui.add_argument("extra", nargs=argparse.REMAINDER)
    p_tui.set_defaults(func=cmd_tui)

    p_loop = sub.add_parser("torch-batch-loop", help="batches of 4 torch agents")
    p_loop.add_argument("--url", default=DEFAULT_URL)
    p_loop.add_argument("steps", type=int, nargs="?", default=2000)
    p_loop.add_argument("rounds", type=int, nargs="?", default=0)
    p_loop.set_defaults(func=cmd_torch_batch_loop)

    p_worker = sub.add_parser(
        "torch-batch-worker", help="one batch worker (spawned by the loop)"
    )
    p_worker.add_argument("--url", default=DEFAULT_URL)
    p_worker.add_argument("name")
    p_worker.add_argument("steps", type=int)
    p_worker.add_argument("done_file")
    p_worker.add_argument("--weights", default=None)
    p_worker.add_argument("--best-weights", default=None)
    p_worker.set_defaults(func=cmd_torch_batch_worker)

    # No subcommand: serve with top-level serve flags (backward compatible).
    ap.add_argument("--port", type=port_number, default=GAME_PORT)
    ap.add_argument("--http-port", type=port_number, default=HTTP_PORT)
    ap.add_argument("--gm-port", type=port_number, default=GM_PORT)
    ap.add_argument("--roles", default=None)
    ap.add_argument("--bots", type=int, default=None)
    args = ap.parse_args(argv)
    if args.cmd is None:
        args.func = cmd_serve
    extra = getattr(args, "extra", None)
    if extra and extra[0] == "--":
        args.extra = extra[1:]  # REMAINDER keeps the separator; children don't need it
    return args


def main(argv=None):
    args = parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

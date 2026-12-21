"""Nightly soak driver (#60): run the conductor with N agents for T seconds.

Builds a Conductor from --slot specs (default: one linear slot using
ml_best.json when present, fresh weights otherwise; repeat a slot to
weight it), runs it, then writes soak_report.json (server table sizes
via gm_tables, treasury values, log error counts, per-type rewards) and
applies the pass/fail gate: alive >= --min-agents, at least one step ran,
the tables snapshot answered, the server log has no errors, and the
supervisor was running. Prints a verdict line for CI logs and exits
nonzero on failure.

Smoke test (needs the server)::

    python src/ml/conductor/soak.py --agents 2 --duration 20 --min-agents 1

Nightly (CI):: see .github/workflows/soak.yml (server on the short-TTL
overlay src/ml/conductor/soak_server_config.json, mixed role slots, 1 hour).
"""

import argparse
import asyncio
import contextlib
import faulthandler
import json
import math
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from root_paths import asset_root, data_dir, plugin_dir  # noqa: E402

sys.path.insert(0, asset_root())

from ml.conductor.conductor import Conductor
from ml.conductor.retention import rotate_log
from ml.runlog import new_session_id, seed_everything, start_run
from ml.structured_log import StructuredLog
from ml.telemetry import Telemetry

PLUGIN_DIR = plugin_dir()


class _Tee:
    """Write to the console stream and the soak log at once.

    Replacing sys.stdout/sys.stderr outright sent every print, including the
    PASS/FAIL verdict, only to soak.log; the console kept nothing (#1357).
    """

    def __init__(self, primary, logf):
        self._primary = primary
        self._logf = logf

    def write(self, data):
        self._primary.write(data)
        return self._logf.write(data)

    def flush(self):
        self._primary.flush()
        self._logf.flush()

    def __getattr__(self, name):
        # isatty, encoding, fileno, ... stay the console stream's answers.
        return getattr(self._primary, name)


def setup_file_logging(base_dir):
    """Mirror all output into <base-dir>/soak.log and arm crash diagnostics.

    faulthandler covers fatal crashes (segfault/abort); sys.excepthook and
    the asyncio handler cover Python-level deaths; a periodic traceback
    dump covers silent event-loop wedges. Returns the log file object."""
    os.makedirs(base_dir, exist_ok=True)
    # Shift an oversized log before opening it: appending forever is how the
    # base dir grew without bound (#2242).
    rotate_log(os.path.join(base_dir, "soak.log"))
    # Long-lived handle by design (the whole run logs here); not a leak.
    logf = open(os.path.join(base_dir, "soak.log"), "a", buffering=1)  # noqa: SIM115
    faulthandler.enable(file=logf)
    # Hang watchdog: dump every 30min even when healthy -- the only trace
    # a wedged loop leaves behind.
    faulthandler.dump_traceback_later(1800, repeat=True, file=logf)

    def _excepthook(t, v, tb):
        text = "".join(traceback.format_exception(t, v, tb))
        # stderr is already teed into the log, so a crash shows on the
        # console instead of dying silently in soak.log (#2054).
        try:
            sys.stderr.write(text)
            sys.stderr.flush()
        except Exception:  # noqa: BLE001 - stderr may be gone at shutdown
            logf.write(text)
            logf.flush()

    sys.excepthook = _excepthook
    sys.stdout = _Tee(sys.stdout, logf)
    sys.stderr = _Tee(sys.stderr, logf)
    return logf


def _truthy_env(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _validate_args(p, args):
    """Reject operator errors before seeding RNGs or building a conductor."""
    numeric = (
        "duration",
        "step_timeout",
        "policy_timeout",
        "arrivals",
        "wave_delay",
        "status_every",
    )
    for name in numeric:
        if not math.isfinite(getattr(args, name)):
            p.error(f"--{name.replace('_', '-')} must be a finite number")
    if args.agents < 1:
        p.error("--agents must be >= 1")
    if args.duration < 0:
        p.error("--duration must be >= 0")
    if args.min_agents < 0 or args.min_agents > args.agents:
        p.error("--min-agents must be between 0 and --agents")
    if args.max_steps < 1:
        p.error("--max-steps must be >= 1")
    if args.step_timeout <= 0:
        p.error("--step-timeout must be > 0")
    if args.policy_timeout < 0:
        p.error("--policy-timeout must be >= 0 (0 disables the budget)")
    if args.arrivals < 0:
        p.error("--arrivals must be >= 0")
    if args.lifetime < 1:
        p.error("--lifetime must be >= 1")
    if args.wave_size < 1:
        p.error("--wave-size must be >= 1")
    if args.wave_delay < 0:
        p.error("--wave-delay must be >= 0")
    if args.status_every < 0:
        p.error("--status-every must be >= 0 (0 disables status logs)")


def parse_args():
    p = argparse.ArgumentParser(description="Conductor soak test.")
    p.add_argument("--agents", type=int, default=50)
    p.add_argument("--duration", type=float, default=3600.0, help="seconds")
    p.add_argument("--url", default="ws://localhost:8765")
    p.add_argument(
        "--gm-url",
        default="ws://localhost:8767",
        help="loopback GM stream for the end-of-run tables snapshot",
    )
    p.add_argument(
        "--server-log",
        default=None,
        help="server stdout log path; when given, the report counts "
        "handler-error lines and tracebacks in it",
    )
    p.add_argument("--base-dir", default="soak_run")
    p.add_argument(
        "--min-agents",
        type=int,
        default=40,
        help="FAIL when fewer agents are alive at the end",
    )
    p.add_argument("--reward-mode", default="score", choices=("score", "xp", "econ"))
    p.add_argument(
        "--max-steps",
        type=int,
        default=500,
        help="env steps per episode (episodes drive mixer/status)",
    )
    p.add_argument("--step-timeout", type=float, default=30.0)
    p.add_argument(
        "--policy-timeout",
        type=float,
        default=5.0,
        help="wall-clock seconds a policy may take per step; 0 runs it "
        "inline on the event loop like a plugin written before #176",
    )
    p.add_argument(
        "--arrivals",
        type=float,
        default=5.0,
        help="arrivals per minute (default 5: episode-driven deaths "
        "run ~2.2/min at 50 agents, so 2/min bleeds -- 5 holds "
        "the cap with headroom for churn dips; see #214)",
    )
    p.add_argument(
        "--lifetime",
        type=int,
        default=15,
        help="mean lifetime in completed episodes (episode-based "
        "churn: ~15 episodes sustains turnover in an hour)",
    )
    p.add_argument("--wave-size", type=int, default=10, help="agents per startup wave")
    p.add_argument(
        "--wave-delay", type=float, default=2.0, help="seconds between waves"
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="linear weights (default: ml_best.json in the data dir when present)",
    )
    p.add_argument(
        "--slot",
        action="append",
        default=None,
        metavar="SPEC",
        help="agent slot: NAME[:key=val,...] with env_* keys routed "
        "to the env (repeat a slot to raise its weight). "
        "Default: one linear slot. "
        "Example: --slot gather --slot torch:checkpoint=X,epsilon=0.1",
    )
    p.add_argument(
        "--plugin-dir",
        default=PLUGIN_DIR,
        help="directory of drop-in AgentPlugin *.py files "
        "(default: the checkout's plugins/, or <data dir>/plugins when installed)",
    )
    p.add_argument(
        "--status-every",
        type=float,
        default=300.0,
        help="seconds between status snapshots (0 disables)",
    )
    p.add_argument(
        "--status-file",
        default=None,
        help="JSONL status log (default: <base-dir>/soak_status.jsonl)",
    )
    p.add_argument(
        "--reset",
        default="none",
        choices=("none", "lineage", "cell", "all"),
        help="pre-run wipe ladder over the registry tree (#290): none "
        "resumes as-is (default); lineage forgets ancestry; cell "
        "additionally forgets learned weights; all starts fresh.",
    )
    p.add_argument(
        "--resume",
        dest="resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="resume the previous run's population (default on; "
        "--no-resume starts empty; --reset all implies fresh).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed, recorded in the run record so two soaks are comparable (#65)",
    )
    p.add_argument(
        "--runs-dir",
        default=None,
        help="run-record index directory (default <repo>/runs)",
    )
    p.add_argument(
        "--transcript-dir",
        default=None,
        help="directory for per-agent action-level transcripts (#624); "
        "off by default so a normal run (and the gate) writes nothing. "
        "Each file rotates at 64 MB keeping two older segments (#2374)",
    )
    p.add_argument(
        "--telemetry-dir",
        default=None,
        help="directory for telemetry.jsonl / telemetry.json (#73); "
        "off by default unless TEXTMMO_TELEMETRY is truthy",
    )
    p.add_argument(
        "--reload-dir",
        default=None,
        help="directory to watch for checkpoint changes (#75); off by "
        "default unless TEXTMMO_RELOAD is truthy",
    )
    p.add_argument(
        "--structured-log-dir",
        default=None,
        help="directory for structured.jsonl (#316); off by default "
        "unless TEXTMMO_STRUCTURED_LOG is truthy",
    )
    p.add_argument(
        "--no-run-record",
        dest="run_record",
        action="store_false",
        default=True,
        help="do not write a run record to the dashboard index (#65)",
    )
    p.add_argument(
        "--pbt",
        action="store_true",
        help="opt-in PBT (population-based training). Enroll agents, report "
        "one fitness per episode, and run exploit/explore rounds "
        "(off by default)",
    )
    args = p.parse_args()
    _validate_args(p, args)
    # Before any agent is built: churn and the mixer both draw from random.
    seed_everything(args.seed)
    return args


def _baseline(cond):
    """Per-agent counters at soak start.

    Registry rows are cumulative across runs, so a resumed soak would
    report the previous run's episodes as its own without this (#1879).
    """
    return cond.resume_baseline()


def _delta(st, baseline):
    """This run's raw episodes, reward and per-type totals since baseline.

    A baseline value is (created_at, episodes, total_reward) or the older
    (episodes, total_reward) pair. A row whose created_at differs is a new
    incarnation of the id, so the old counters belong to another agent
    (#1948, #2053).
    """
    episodes = 0
    reward = 0.0
    by_type = {}
    for agent in st["registry"]["agents"]:
        old = baseline.get(agent["agent_id"])
        old_created = None
        old_episodes, old_reward = 0, 0.0
        if old is not None:
            if len(old) == 3:
                old_created, old_episodes, old_reward = old
            else:
                old_episodes, old_reward = old
        row_episodes = agent["episodes"]
        row_reward = agent.get("total_reward", agent["mean_reward"] * agent["episodes"])
        row_created = agent.get("created_at")
        if row_episodes < old_episodes or (
            old_created is not None
            and row_created is not None
            and row_created != old_created
        ):
            # The row was re-registered after a reset, so the baseline
            # belongs to another incarnation. Start this one from zero
            # instead of clamping a real loss to it (#1948). created_at
            # catches the reuse even after the new count passed the old.
            old_episodes, old_reward = 0, 0.0
        own_episodes = row_episodes - old_episodes
        own_reward = row_reward - old_reward
        episodes += own_episodes
        reward += own_reward
        cell = by_type.setdefault(agent["agent_type"], [0, 0.0, 0])
        cell[0] += own_episodes
        cell[1] += own_reward
        if agent["alive"]:
            cell[2] += 1
    return episodes, reward, by_type


def _attributed(st, baseline):
    """This run's episodes, reward and per-type totals, shaped like status().

    Each agent contributes only what it added since the baseline, so a
    resumed population does not double-count the previous run (#1879).
    """
    episodes, reward, by_type = _delta(st, baseline)
    shaped = {}
    for name, (own_episodes, own_reward, alive) in by_type.items():
        shaped[name] = {
            "alive": alive,
            "episodes": own_episodes,
            "mean_reward": round(own_reward / max(1, own_episodes), 4),
        }
    return episodes, reward, shaped


class _Attribution:
    """This run's counters, folded as the population changes.

    A resumed soak starts from a baseline, but history retires rows and an
    id can be minted again while it runs. One final subtraction loses a
    retired row's work and misreads a reused id; folding each observation
    into a running total keeps the first and rebases the second (#2053).
    """

    def __init__(self, baseline):
        self._baseline = dict(baseline)
        self._episodes = 0
        self._reward = 0.0
        self._by_type = {}

    def fold(self, st):
        """Add what the population did since the last fold; return totals."""
        episodes, reward, by_type = _delta(st, self._baseline)
        self._episodes += episodes
        self._reward += reward
        # A type whose last row retired must not keep its old alive count.
        for cell in self._by_type.values():
            cell["alive"] = 0
        for name, (own_episodes, own_reward, alive) in by_type.items():
            cell = self._by_type.setdefault(
                name, {"alive": 0, "episodes": 0, "reward": 0.0}
            )
            cell["episodes"] += own_episodes
            cell["reward"] += own_reward
            cell["alive"] = alive
        self._baseline = {
            agent["agent_id"]: (
                agent.get("created_at"),
                agent["episodes"],
                agent.get("total_reward", agent["mean_reward"] * agent["episodes"]),
            )
            for agent in st["registry"]["agents"]
        }
        return self.totals()

    def totals(self):
        """The folded report, shaped like _attributed's by_type."""
        by_type = {
            name: {
                "alive": cell["alive"],
                "episodes": cell["episodes"],
                "mean_reward": round(cell["reward"] / max(1, cell["episodes"]), 4),
            }
            for name, cell in self._by_type.items()
        }
        return self._episodes, self._reward, by_type


def summarize(cond, baseline=None, attribution=None):
    """Lean status snapshot for the overnight log (aggregates only -- the
    full per-agent registry is saved by the conductor at the end)."""
    st = cond.status()
    if attribution is None:
        if baseline is None:
            baseline = cond.resume_baseline()
        attribution = _Attribution(baseline)
    episodes, reward, _by_type = attribution.fold(st)
    mean_r = reward / max(1, episodes)
    return {
        "ts": time.time(),
        "uptime": round(st["uptime"], 1),
        "alive": st["registry"]["alive"],
        "total": st["registry"]["total"],
        "episodes": episodes,
        "mean_reward": round(mean_r, 4),
        "supervisor_running": st["supervisor"]["running"],
        "mixer": st["mixer"],
    }


def _append_jsonl(path, obj):
    """Append one JSON line (sync helper: keeps blocking file IO out of
    async bodies)."""
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


async def status_logger(
    cond, path, interval, run=None, baseline=None, attribution=None
):
    """Append summarize() lines until the run ends, plus a final snapshot.

    One attribution is folded across the whole run, so its lines are
    cumulative and a row retired mid-run keeps what it did (#2053).
    """
    if attribution is None:
        attribution = _Attribution(
            baseline if baseline is not None else cond.resume_baseline()
        )
    warned = False

    def write_snapshot(snap):
        # The status log is telemetry, not the run: a bad path or a full
        # disk must not skip the report and verdict (#2330).
        nonlocal warned
        try:
            _append_jsonl(path, snap)
        except OSError as exc:
            if not warned:
                warned = True
                print(f"[soak] status log {path} unwritable: {exc}", flush=True)

    def record_snapshot(snap):
        nonlocal warned
        if run is None:
            return
        # One run-log sample per status line (#65): a soak is hours long,
        # so this is the only thing that makes its progress comparable
        # against a shorter run.
        try:
            run.record(
                episodes=snap["episodes"],
                mean_reward=snap["mean_reward"],
                alive=snap["alive"],
                duration=snap["uptime"],
            )
        except OSError as exc:
            if not warned:
                warned = True
                print(f"[soak] run sample log unwritable: {exc}", flush=True)

    await asyncio.sleep(min(interval, 5.0))
    while cond.status()["running"]:
        snap = summarize(cond, attribution=attribution)
        write_snapshot(snap)
        record_snapshot(snap)
        # Sliced so a run that ends mid-interval does not hold the process
        # (and the caller's gather) open for the rest of it: the default
        # 300s interval otherwise adds five idle minutes to every smoke run.
        slept = 0.0
        while cond.status()["running"] and slept < interval:
            step = min(1.0, interval - slept)
            await asyncio.sleep(step)
            slept += step
    final = summarize(cond, attribution=attribution)
    write_snapshot(final)
    # The loop exits without one more record, so a soak's last sample
    # would otherwise be up to interval seconds stale -- and with
    # --status-every large enough to be the whole run, the run would
    # record nothing at all and compare as a flat line.
    record_snapshot(final)


async def gm_tables_snapshot(gm_url, timeout=10.0):
    """One gm_tables reply from the loopback GM stream; {"error": ...} when
    the server is gone or silent (the report records it and the gate fails
    on it: a run with no server is not a passing soak)."""
    try:
        import websockets

        ws = await asyncio.wait_for(websockets.connect(gm_url), timeout)
        try:
            await ws.send(json.dumps({"cmd": "gm_tables"}))
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout)
                msg = json.loads(raw)
                if msg.get("type") == "tables":
                    return msg
        finally:
            try:
                await ws.close()
            except Exception:
                pass
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def count_server_errors(log_path):
    """Cheap log scan: handler-error one-liners + tracebacks. No --server-log
    yields None. A named file that cannot be read is reported as unreadable
    so the gate fails it: absence of evidence is not evidence of absence."""
    if not log_path:
        return None
    try:
        with open(log_path, errors="replace") as f:
            text = f.read()
    except OSError as e:
        return {"unreadable": os.path.basename(log_path), "error": str(e)[-300:]}
    return {
        "handler_errors": text.count("handler error on"),
        "tracebacks": text.count("Traceback (most recent call last)"),
    }


def count_metric_events(base_dir, names, session_id):
    """Count this session's named metric events for the report.

    MetricsLogger appends, and a soak reuses its base directory by default,
    so filtering by session_id keeps earlier runs out of the counters.
    Rotation moves older events into numbered siblings, so every retained
    segment is read (#1828).
    """
    counts = {name: 0 for name in names}
    try:
        segments = sorted(
            name
            for name in os.listdir(base_dir)
            if name == "metrics.jsonl"
            or (
                name.startswith("metrics.jsonl.")
                and name[len("metrics.jsonl.") :].isdigit()
            )
        )
    except OSError:
        return counts
    for segment in segments:
        try:
            with open(os.path.join(base_dir, segment), errors="replace") as f:
                for line in f:
                    try:
                        event = json.loads(line)
                    except (ValueError, RecursionError):
                        continue
                    if not isinstance(event, dict):
                        continue
                    name = event.get("event")
                    if (
                        isinstance(name, str)
                        and name in counts
                        and event.get("session_id") == session_id
                    ):
                        counts[name] += 1
        except OSError:
            continue
    return counts


def gate_failures(report, min_agents):
    """Reasons the soak verdict fails; an empty list is a PASS.

    Liveness alone cannot tell a working fleet from one stuck in reconnect
    backoff (#1603): the report already records whether any step ran, whether
    the tables snapshot answered, what the server log held, and what the
    supervisor looked like before teardown. A run that did nothing must not
    pass on a registry count.
    """
    fails = []
    if report["alive"] < min_agents:
        fails.append(f"alive {report['alive']} < min {min_agents}")
    if report.get("steps", 0) == 0:
        fails.append("no steps taken")
    tables = report.get("tables") or {}
    if isinstance(tables, dict) and "error" in tables:
        fails.append(f"tables snapshot failed: {tables['error']}")
    errors = report.get("server_log_errors")
    if isinstance(errors, dict):
        if errors.get("unreadable"):
            fails.append(f"server log unreadable: {errors['unreadable']}")
        bad = errors.get("handler_errors", 0) + errors.get("tracebacks", 0)
        if bad:
            fails.append(f"server log has {bad} error(s)")
    if report["alive"] > 0 and report.get("supervisor_running", 0) == 0:
        fails.append("supervisor not running with agents alive")
    return fails


def default_checkpoint():
    """Linear weights to start from: the data dir's best, when saved."""
    cand = os.path.join(data_dir(), "ml_best.json")
    return cand if os.path.isfile(cand) else None


async def main():
    args = parse_args()
    logf = setup_file_logging(args.base_dir)
    telemetry = None
    telemetry_dir = args.telemetry_dir
    if telemetry_dir is not None or _truthy_env("TEXTMMO_TELEMETRY"):
        telemetry_dir = telemetry_dir or args.base_dir
        os.makedirs(telemetry_dir, exist_ok=True)
        telemetry = Telemetry(True, os.path.join(telemetry_dir, "telemetry.jsonl"))
    reload_dir = None
    if args.reload_dir is not None or _truthy_env("TEXTMMO_RELOAD"):
        reload_dir = args.reload_dir or os.path.join(args.base_dir, "registry")
        os.makedirs(reload_dir, exist_ok=True)
    structured_log = None
    structured_dir = args.structured_log_dir
    if structured_dir is not None or _truthy_env("TEXTMMO_STRUCTURED_LOG"):
        structured_dir = structured_dir or args.base_dir
        os.makedirs(structured_dir, exist_ok=True)
        structured_path = os.path.join(structured_dir, "structured.jsonl")
        rotate_log(structured_path)
        structured_log = StructuredLog(structured_path)
    loop = asyncio.get_running_loop()

    def _async_handler(loop, context):
        logf.write(
            f"asyncio: {context.get('message')} " f"{context.get('exception', '')}\n"
        )
        logf.flush()

    loop.set_exception_handler(_async_handler)
    ckpt = args.checkpoint if args.checkpoint is not None else default_checkpoint()
    from ml.plugins import get, load_plugins, parse_slot

    admitted, rejected = load_plugins(args.plugin_dir)
    for name, why in rejected:
        print(f"plugin {name!r} rejected: {why}", file=sys.stderr)
    if admitted:
        print(f"plugins admitted: {', '.join(admitted)}")
    if args.slot:
        try:
            slots = [parse_slot(spec) for spec in args.slot]
            for slot in slots:
                get(slot["plugin"])
        except (KeyError, ValueError) as e:
            # parse_args is already gone, so mirror its bad-argument report on
            # the console instead of dying into soak.log only (#2054).
            message = e.args[0] if e.args else e
            print(f"error: --slot: {message}", file=sys.stderr, flush=True)
            raise SystemExit(2) from None
        # soak-level env/step defaults apply unless the slot overrides them
        for slot in slots:
            slot["env"].setdefault("reward_mode", args.reward_mode)
            slot["env"].setdefault("max_steps", args.max_steps)
            slot.setdefault("step_timeout", args.step_timeout)
            # 0 disables the budget (the old inline call); anything else is
            # the wall-clock ceiling for one policy step.
            slot.setdefault("policy_timeout", args.policy_timeout or None)
    else:
        slots = [
            {
                "plugin": "linear",
                "config": {"checkpoint": ckpt, "epsilon": 0.05},
                "env": {"reward_mode": args.reward_mode, "max_steps": args.max_steps},
                "weight": 1,
                "step_timeout": args.step_timeout,
                "policy_timeout": args.policy_timeout or None,
            }
        ]
    session_id = new_session_id()
    cond = Conductor(
        args.base_dir,
        max_agents=args.agents,
        arrivals_per_minute=args.arrivals,
        mean_lifetime_episodes=args.lifetime,
        runners=slots,
        url=args.url,
        resume=args.resume and args.reset != "all",
        reset=args.reset,
        transcript_dir=args.transcript_dir,
        telemetry=telemetry,
        reload=reload_dir,
        structured_log=structured_log,
        pbt={"session_id": session_id} if args.pbt else None,
    )
    # Taken before the run starts: a resumed population's counters are
    # already in the rows, and only what this run adds belongs to it (#1879).
    baseline = _baseline(cond)
    # One folding attribution for the whole run: the periodic lines and the
    # final report share it, so a row retired mid-run is not lost (#2053).
    attribution = _Attribution(baseline)
    if args.reset == "all":
        # Registry tree is wiped by reset_state; metrics live outside
        # it, so clear them here for a truly fresh population.
        try:
            os.remove(os.path.join(args.base_dir, "metrics.jsonl"))
        except OSError:
            pass
    status_file = args.status_file or os.path.join(args.base_dir, "soak_status.jsonl")
    rotate_log(status_file)
    print(
        f"[soak] {args.agents} agents for {args.duration:.0f}s "
        f"(checkpoint={ckpt or 'fresh'})",
        flush=True,
    )
    print(f"[soak] settings: {vars(args)}", flush=True)
    if structured_log is not None:
        structured_log.log(
            "startup",
            agents=args.agents,
            duration=args.duration,
            checkpoint=ckpt or "fresh",
            pbt=args.pbt,
        )
    run = None
    if args.run_record:
        run = start_run(
            "soak",
            root=args.runs_dir or None,
            label=f"{args.agents} agents {args.duration:.0f}s",
            seed=args.seed,
            hparams=vars(args),
            session_id=session_id,
        )
        print(f"[soak] run record: {run.run_id} ({run.path})", flush=True)
    print(f"[soak] session: {session_id}", flush=True)
    with contextlib.ExitStack() as stack:
        if run is not None:
            stack.enter_context(run)
        tasks = [
            cond.run(
                duration_seconds=args.duration,
                wave_size=args.wave_size,
                wave_delay=args.wave_delay,
            )
        ]
        if args.status_every > 0:
            tasks.append(
                status_logger(
                    cond,
                    status_file,
                    args.status_every,
                    run=run,
                    baseline=baseline,
                    attribution=attribution,
                )
            )
        try:
            await asyncio.gather(*tasks)
        except (KeyboardInterrupt, asyncio.CancelledError):
            # Under asyncio.run, a Ctrl-C cancels the main task instead of
            # raising KeyboardInterrupt inside the coroutine; run()'s finally
            # has already stopped the agents and saved the registry.
            print("[soak] Interrupted, shutting down...")
            cond.stop()
        st = cond.status()
        alive = st["registry"]["alive"]
        # status() after run() is post-teardown: stop_all emptied the
        # supervisor and every count reads 0. The snapshot Conductor kept
        # just before it is the last real state (#1604).
        end = st.get("supervisor_at_end") or st["supervisor"]
        running = end.get("running", 0)
        steps = sum(a.get("steps", 0) for a in (end.get("agents") or {}).values())
        print(
            f"[soak] end: alive={alive}/{args.agents} running={running} steps={steps}"
        )
        if structured_log is not None:
            structured_log.log(
                "run_complete",
                scope="soak",
                agents=args.agents,
                alive=alive,
                supervisor_running=running,
            )
        episodes, reward, by_type = attribution.fold(st)
        for ptype, cell in sorted(by_type.items()):
            print(
                f"[soak]   {ptype}: alive={cell['alive']} "
                f"episodes={cell['episodes']} mean_reward={cell['mean_reward']}"
            )
        # Snapshot report (phase 1 of the correctness gate): server table
        # sizes, treasury values, and log error counts, plus per-type reward
        # windows. Informational only -- the verdict stays liveness-based
        # until the snapshot version catches a real drift.
        tables = await gm_tables_snapshot(args.gm_url)
        log_errors = count_server_errors(args.server_log)
        pbt_snap = st.get("pbt")
        pbt_members = len(pbt_snap) if pbt_snap else 0
        pbt_counts = count_metric_events(
            args.base_dir,
            ("pbt_exploit", "pbt_reload", "pbt_checkpoint"),
            session_id,
        )
        print(f"[soak] tables: {tables}", flush=True)
        print(f"[soak] server_log_errors: {log_errors}", flush=True)
        print(f"[soak] pbt: {args.pbt} members={pbt_members}", flush=True)
        report = {
            "session_id": session_id,
            "run_id": run.run_id if run is not None else "",
            "seed": args.seed,
            "ts": time.time(),
            "duration": args.duration,
            "agents": args.agents,
            "alive": alive,
            "supervisor_running": running,
            "steps": steps,
            "episodes": episodes,
            "by_type": {
                k: {
                    "alive": c.get("alive"),
                    "episodes": c.get("episodes"),
                    "mean_reward": c.get("mean_reward"),
                }
                for k, c in by_type.items()
            },
            "tables": tables,
            "server_log_errors": log_errors,
            "pbt": {
                "enabled": args.pbt,
                "members": pbt_members,
                "exploits": pbt_counts["pbt_exploit"],
                "reloads": pbt_counts["pbt_reload"],
                "checkpoints": pbt_counts["pbt_checkpoint"],
                "fitness": (
                    {
                        aid: (
                            round(m["fitness"], 4)
                            if math.isfinite(m["fitness"])
                            else None
                        )
                        for aid, m in pbt_snap.items()
                    }
                    if pbt_snap
                    else {}
                ),
            },
        }
        report_path = os.path.join(args.base_dir, "soak_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"[soak] report: {report_path}", flush=True)
        fails = gate_failures(report, args.min_agents)
        if telemetry is not None:
            raw_path = telemetry.flush()
            telemetry_report = telemetry.write_report(
                os.path.join(telemetry_dir, "telemetry.json")
            )
            print(f"[soak] telemetry: {raw_path} {telemetry_report}", flush=True)
        if run is not None:
            # Recorded before the verdict so a FAIL still leaves a comparable row.
            run.finish(
                "failed" if fails else "finished",
                episodes=report["episodes"],
                mean_reward=round(reward / max(1, episodes), 4),
                alive=alive,
                duration=report["duration"],
                report=report_path,
            )
            print(f"[soak] run {run.run_id} -> {run.manifest['status']}", flush=True)
    if fails:
        print(f"[soak] FAIL: {'; '.join(fails)}")
        return 1
    print("[soak] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

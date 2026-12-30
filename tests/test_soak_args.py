"""Soak CLI numeric contract (#996).

Run from the repo root: python tests/test_soak_args.py
Invalid settings must end in argparse with a clear message before any RNG
seeding or conductor construction.
"""

import asyncio
import contextlib
import faulthandler
import io
import json
import os
import subprocess
import sys
import tempfile
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

from ml.conductor import soak  # noqa: E402


def _parse(extra=()):
    old = sys.argv
    sys.argv = ["soak.py", *extra]
    try:
        return soak.parse_args()
    finally:
        sys.argv = old


def test_defaults_and_accepted_boundaries():
    with mock.patch.object(soak, "seed_everything") as seed:
        args = _parse()
    assert seed.call_count == 1
    assert args.agents == 50 and args.wave_size == 10 and args.policy_timeout == 5.0
    boundary = [
        "--agents",
        "1",
        "--duration",
        "0",
        "--min-agents",
        "0",
        "--max-steps",
        "1",
        "--step-timeout",
        "0.001",
        "--policy-timeout",
        "0",
        "--arrivals",
        "0",
        "--lifetime",
        "1",
        "--wave-size",
        "1",
        "--wave-delay",
        "0",
        "--status-every",
        "0",
    ]
    args = _parse(boundary)
    assert args.agents == 1 and args.duration == 0 and args.min_agents == 0
    assert args.max_steps == 1 and args.policy_timeout == 0  # 0 disables the budget
    assert args.lifetime == 1 and args.wave_size == 1 and args.status_every == 0
    print("SOAK_ARGS_BOUNDARIES_OK")


def test_invalid_values_fail_before_startup():
    cases = (
        (["--agents", "0"], "--agents must be >= 1"),
        (["--agents", "-2"], "--agents must be >= 1"),
        (["--duration", "-1"], "--duration must be >= 0"),
        (["--duration", "nan"], "--duration must be a finite number"),
        (["--min-agents", "-1"], "--min-agents must be between 0 and --agents"),
        (["--min-agents", "51"], "--min-agents must be between 0 and --agents"),
        (["--max-steps", "0"], "--max-steps must be >= 1"),
        (["--max-steps", "-3"], "--max-steps must be >= 1"),
        (["--step-timeout", "0"], "--step-timeout must be > 0"),
        (["--step-timeout", "-2"], "--step-timeout must be > 0"),
        (["--step-timeout", "inf"], "--step-timeout must be a finite number"),
        (["--policy-timeout", "-1"], "--policy-timeout must be >= 0"),
        (["--policy-timeout", "nan"], "--policy-timeout must be a finite number"),
        (["--arrivals", "-0.1"], "--arrivals must be >= 0"),
        (["--lifetime", "0"], "--lifetime must be >= 1"),
        (["--wave-size", "0"], "--wave-size must be >= 1"),
        (["--wave-delay", "-1"], "--wave-delay must be >= 0"),
        (["--status-every", "-1"], "--status-every must be >= 0"),
    )
    for extra, fragment in cases:
        with mock.patch.object(
            soak, "seed_everything", side_effect=AssertionError("startup ran")
        ):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                try:
                    _parse(extra)
                except SystemExit as exc:
                    assert exc.code == 2, (extra, exc.code)
                else:
                    raise AssertionError(f"invalid setting accepted: {extra}")
        assert fragment in err.getvalue(), (extra, err.getvalue())
    print("SOAK_ARGS_INVALID_OK")


def test_pbt_is_opt_in():
    """--pbt is the only way the shipped soak enables PBT (#1226)."""
    with mock.patch.object(soak, "seed_everything"):
        assert _parse().pbt is False
        assert _parse(["--pbt"]).pbt is True
    print("SOAK_PBT_OPT_IN_OK")


def test_pbt_event_counts_are_session_scoped():
    """A reused base directory keeps earlier runs out of the report (#1300)."""
    base = tempfile.mkdtemp()
    with open(os.path.join(base, "metrics.jsonl"), "w") as f:
        for event, session_id in (
            ("pbt_exploit", "old"),
            ("pbt_reload", "old"),
            ("pbt_exploit", "new"),
        ):
            f.write(json.dumps({"event": event, "session_id": session_id}) + "\n")
    names = ("pbt_exploit", "pbt_reload", "pbt_checkpoint")
    assert soak.count_metric_events(base, names, "new") == {
        "pbt_exploit": 1,
        "pbt_reload": 0,
        "pbt_checkpoint": 0,
    }
    assert soak.count_metric_events(base, names, "old") == {
        "pbt_exploit": 1,
        "pbt_reload": 1,
        "pbt_checkpoint": 0,
    }
    # A rotated segment still holds this session's events (#1828).
    with open(os.path.join(base, "metrics.jsonl.1"), "w") as f:
        f.write(json.dumps({"event": "pbt_exploit", "session_id": "new"}) + "\n")
    assert soak.count_metric_events(base, names, "new")["pbt_exploit"] == 2
    print("SOAK_PBT_EVENT_SCOPING_OK")


def test_metric_event_counts_skip_bad_lines():
    """Non-object, unhashable and deeply nested lines are skipped (#2117)."""
    base = tempfile.mkdtemp()
    with open(os.path.join(base, "metrics.jsonl"), "w") as f:
        f.write("123\n")
        f.write(json.dumps({"event": [], "session_id": "s"}) + "\n")
        f.write("[" * 100000 + "]" * 100000 + "\n")
        f.write(json.dumps({"event": "pbt_exploit", "session_id": "s"}) + "\n")
    assert soak.count_metric_events(base, ("pbt_exploit",), "s") == {"pbt_exploit": 1}
    print("SOAK_METRIC_BAD_LINES_OK")


def test_help_documents_opt_in_pbt():
    with (
        mock.patch.object(soak, "seed_everything") as seed,
        contextlib.redirect_stdout(io.StringIO()) as out,
    ):
        try:
            _parse(["--help"])
        except SystemExit as exc:
            assert exc.code == 0
        else:
            raise AssertionError("--help did not exit")
    assert seed.call_count == 0
    text = " ".join(out.getvalue().split())
    assert "--max-steps" in text and "mixer/status" in text
    assert "--pbt" in text and "PBT" in text and "off by default" in text
    print("SOAK_HELP_PBT_OK")


def test_setup_file_logging_mirrors_the_console():
    """The verdict must reach CI logs and soak.log (#1357)."""
    import faulthandler

    base = tempfile.mkdtemp()
    console = io.StringIO()
    real_out, real_err = sys.stdout, sys.stderr
    real_hook = sys.excepthook
    try:
        with contextlib.redirect_stdout(console):
            logf = soak.setup_file_logging(base)
            print("[soak] PASS")
        faulthandler.cancel_dump_traceback_later()
    finally:
        sys.stdout, sys.stderr = real_out, real_err
        sys.excepthook = real_hook
        logf.close()
    assert "[soak] PASS" in console.getvalue(), console.getvalue()
    with open(os.path.join(base, "soak.log")) as f:
        assert "[soak] PASS" in f.read()
    print("SOAK_LOGGING_MIRROR_OK")


def test_gate_reads_the_report_evidence():
    """Each piece of evidence in the report can fail the verdict (#1603)."""
    healthy = {
        "alive": 2,
        "steps": 10,
        "supervisor_running": 2,
        "tables": {"type": "tables"},
        "server_log_errors": {"handler_errors": 0, "tracebacks": 0},
    }
    assert soak.gate_failures(healthy, 1) == []
    cases = (
        ({**healthy, "alive": 0}, "alive 0 < min 1"),
        ({**healthy, "steps": 0}, "no steps taken"),
        ({**healthy, "tables": {"error": "OSError: refused"}}, "tables snapshot"),
        (
            {**healthy, "server_log_errors": {"handler_errors": 2, "tracebacks": 1}},
            "3 error",
        ),
        ({**healthy, "supervisor_running": 0}, "supervisor not running"),
    )
    for broken, fragment in cases:
        fails = soak.gate_failures(broken, 1)
        assert any(fragment in f for f in fails), (broken, fails)
    # #1884: a named log that cannot be read fails the gate instead of
    # looking like "no log given".
    missing = os.path.join(tempfile.mkdtemp(), "nope.log")
    errors = soak.count_server_errors(missing)
    assert errors and errors.get("unreadable") == "nope.log", errors
    fails = soak.gate_failures({**healthy, "server_log_errors": errors}, 1)
    assert any("server log unreadable: nope.log" in f for f in fails), fails
    assert soak.count_server_errors(None) is None
    print("SOAK_GATE_EVIDENCE_OK")


def test_refused_port_exits_nonzero():
    """A run that cannot reach the server must not pass (#1603), and the
    report's supervisor count must be the pre-teardown one (#1604)."""
    base = tempfile.mkdtemp()
    old_argv = sys.argv
    real_out, real_err, real_hook = sys.stdout, sys.stderr, sys.excepthook
    sys.argv = [
        "soak.py",
        "--agents",
        "1",
        "--duration",
        "2",
        "--min-agents",
        "0",
        "--url",
        "ws://127.0.0.1:9",
        "--gm-url",
        "ws://127.0.0.1:9",
        "--base-dir",
        base,
        "--status-every",
        "0",
        "--no-run-record",
        "--seed",
        "1",
    ]
    try:
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = asyncio.run(soak.main())
    finally:
        sys.argv = old_argv
        tee = sys.stdout
        sys.stdout, sys.stderr, sys.excepthook = real_out, real_err, real_hook
        faulthandler.cancel_dump_traceback_later()
        faulthandler.disable()
        logf = getattr(tee, "_logf", None)
        if logf is not None:
            logf.close()
    assert code == 1, code
    with open(os.path.join(base, "soak_report.json")) as f:
        report = json.load(f)
    assert report["steps"] == 0, report
    assert "error" in report["tables"], report["tables"]
    # One agent is registered and its supervisor task is alive: the count is
    # captured before teardown, so it is 1 and not the post-stop 0.
    assert report["supervisor_running"] == 1, report["supervisor_running"]
    print("SOAK_REFUSED_PORT_OK")


def test_bad_slot_prints_a_console_error():
    """An unknown --slot plugin fails on the console, not only in soak.log (#2054)."""
    with tempfile.TemporaryDirectory() as d:
        for spec, expected in (
            ("nosuchplugin", "unknown agent plugin"),
            ("linear:oops", "bad slot param"),
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(ROOT, "ml", "conductor", "soak.py"),
                    "--slot",
                    spec,
                    "--base-dir",
                    os.path.join(d, "run"),
                    "--duration",
                    "0",
                    "--status-every",
                    "0",
                    "--no-run-record",
                ],
                capture_output=True,
                text=True,
                timeout=180,
                cwd=os.path.dirname(ROOT),
            )
            assert proc.returncode == 2, (spec, proc.returncode)
            assert expected in proc.stderr, (spec, proc.stderr)
    print("SOAK_BAD_SLOT_CONSOLE_OK")


def test_resumed_soak_reports_only_its_own_episodes():
    """A resumed population's counters are not attributed to the new run (#1879)."""

    class FakeCond:
        def resume_baseline(self):
            return {"a": (10, 5.0)}

        def status(self):
            return {
                "uptime": 1.0,
                "registry": {
                    "alive": 1,
                    "total": 1,
                    "agents": [
                        {
                            "agent_id": "a",
                            "agent_type": "linear",
                            "alive": True,
                            "episodes": 13,
                            "total_reward": 8.0,
                            "mean_reward": 8.0 / 13,
                        }
                    ],
                },
                "supervisor": {"running": 1},
                "mixer": {},
            }

    snap = soak.summarize(FakeCond())
    assert snap["episodes"] == 3, snap
    assert snap["mean_reward"] == 1.0, snap
    episodes, reward, by_type = soak._Attribution(FakeCond().resume_baseline()).fold(
        FakeCond().status()
    )
    assert (episodes, reward) == (3, 3.0), (episodes, reward)
    assert by_type["linear"] == {"alive": 1, "episodes": 3, "mean_reward": 1.0}, by_type
    print("SOAK_RESUME_ATTRIBUTION_OK")


def test_status_log_write_failure_keeps_running():
    """#2330: an unwritable status log must not end the soak or skip its report."""

    class _Cond:
        def __init__(self):
            self.calls = 0

        def status(self):
            self.calls += 1
            return {
                "running": self.calls <= 2,
                "uptime": 0.0,
                "registry": {"alive": 0, "total": 0, "agents": []},
                "supervisor": {"running": 0},
                "mixer": {},
            }

        def resume_baseline(self):
            return {}

    class _Run:
        def __init__(self):
            self.calls = 0

        def record(self, **metrics):
            self.calls += 1
            raise OSError("disk full")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "missing", "status.jsonl")
        run = _Run()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            asyncio.run(soak.status_logger(_Cond(), path, 0.01, run=run))
        assert run.calls == 2, run.calls  # periodic and final, both survived
        assert not os.path.exists(path)
        message = out.getvalue().strip()
        assert "status log" in message and "unwritable" in message, message
        assert len(message.splitlines()) == 1, message
    print("STATUS_LOG_FAILURE_OK")


def test_attribution_keeps_a_negative_delta():
    """A run that lost reward reports the loss instead of zero (#1948)."""
    st = {
        "registry": {
            "alive": 1,
            "total": 1,
            "agents": [
                {
                    "agent_id": "a",
                    "agent_type": "linear",
                    "alive": True,
                    "episodes": 12,
                    "total_reward": 2.0,
                    "mean_reward": 2.0 / 12,
                }
            ],
        }
    }
    episodes, reward, by_type = soak._Attribution({"a": (10, 5.0)}).fold(st)
    assert (episodes, reward) == (2, -3.0), (episodes, reward)
    assert by_type["linear"] == {
        "alive": 1,
        "episodes": 2,
        "mean_reward": -1.5,
    }, by_type
    print("SOAK_NEGATIVE_ATTRIBUTION_OK")


def test_attribution_resets_a_re_registered_row():
    """A row re-registered after a reset starts from zero (#1948)."""
    st = {
        "registry": {
            "alive": 1,
            "total": 1,
            "agents": [
                {
                    "agent_id": "a",
                    "agent_type": "linear",
                    "alive": True,
                    "episodes": 2,
                    "total_reward": 1.0,
                    "mean_reward": 0.5,
                }
            ],
        }
    }
    episodes, reward, _ = soak._Attribution({"a": (10, 5.0)}).fold(st)
    assert (episodes, reward) == (2, 1.0), (episodes, reward)
    print("SOAK_REREGISTERED_ATTRIBUTION_OK")


def test_attribution_resets_a_reused_id_after_it_passes_the_old_count():
    """A re-minted id starts from zero even once it passed the old count (#2053)."""
    st = {
        "registry": {
            "alive": 1,
            "total": 1,
            "agents": [
                {
                    "agent_id": "a",
                    "agent_type": "linear",
                    "alive": True,
                    "episodes": 25,
                    "total_reward": 20.0,
                    "mean_reward": 0.8,
                    "created_at": 2.0,
                }
            ],
        }
    }
    episodes, reward, _ = soak._Attribution({"a": (1.0, 10, 5.0)}).fold(st)
    assert (episodes, round(reward, 6)) == (25, 20.0), (episodes, reward)
    print("SOAK_REUSED_ID_ATTRIBUTION_OK")


def test_attribution_keeps_a_retired_row():
    """A row retired mid-run keeps what it did before it vanished (#2053)."""
    attribution = soak._Attribution({"a": (1.0, 10, 5.0)})
    live = {
        "registry": {
            "agents": [
                {
                    "agent_id": "a",
                    "agent_type": "linear",
                    "alive": True,
                    "episodes": 13,
                    "total_reward": 7.1,
                    "mean_reward": 7.1 / 13,
                    "created_at": 1.0,
                }
            ]
        }
    }
    episodes, reward, by_type = attribution.fold(live)
    assert (episodes, round(reward, 6)) == (3, 2.1), (episodes, reward)
    assert by_type["linear"]["episodes"] == 3, by_type
    gone = {"registry": {"agents": []}}
    episodes, reward, by_type = attribution.fold(gone)
    assert (episodes, round(reward, 6)) == (3, 2.1), (episodes, reward)
    assert by_type["linear"]["alive"] == 0, by_type
    print("SOAK_RETIRED_ROW_ATTRIBUTION_OK")


if __name__ == "__main__":
    test_defaults_and_accepted_boundaries()
    test_invalid_values_fail_before_startup()
    test_pbt_is_opt_in()
    test_bad_slot_prints_a_console_error()
    test_pbt_event_counts_are_session_scoped()
    test_metric_event_counts_skip_bad_lines()
    test_help_documents_opt_in_pbt()
    test_setup_file_logging_mirrors_the_console()
    test_gate_reads_the_report_evidence()
    test_refused_port_exits_nonzero()
    test_resumed_soak_reports_only_its_own_episodes()
    test_status_log_write_failure_keeps_running()
    test_attribution_keeps_a_negative_delta()
    test_attribution_resets_a_re_registered_row()
    test_attribution_resets_a_reused_id_after_it_passes_the_old_count()
    test_attribution_keeps_a_retired_row()
    print("ALL_SOAK_ARGS_OK")

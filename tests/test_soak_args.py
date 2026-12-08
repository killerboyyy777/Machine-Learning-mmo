"""Soak CLI numeric contract (#996).

Run from the repo root: python tests/test_soak_args.py
Invalid settings must end in argparse with a clear message before any RNG
seeding or conductor construction.
"""

import contextlib
import io
import json
import os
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
    print("SOAK_PBT_EVENT_SCOPING_OK")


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


if __name__ == "__main__":
    test_defaults_and_accepted_boundaries()
    test_invalid_values_fail_before_startup()
    test_pbt_is_opt_in()
    test_pbt_event_counts_are_session_scoped()
    test_help_documents_opt_in_pbt()
    test_setup_file_logging_mirrors_the_console()
    print("ALL_SOAK_ARGS_OK")

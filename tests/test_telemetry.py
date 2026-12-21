"""Telemetry export contract tests (#73): offline, no sockets.

Run from the repo root:  python tests/test_telemetry.py
Covers flag-off defaults, JSONL/aggregate shapes, the WebSocket RTT helper,
and the guarded timing pattern in the supervisor task loop.
"""

import ast
import asyncio
import inspect
import json
import os
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

from ml.conductor import AgentTask, Conductor, Supervisor  # noqa: E402
from ml.conductor.soak import _truthy_env  # noqa: E402
from ml.ml_env import TextMMOEnv  # noqa: E402
from ml.telemetry import (  # noqa: E402
    METRIC_NAMES,
    SAMPLE_BUFFER,
    Telemetry,
    main,
    record_ws_rtt,
    rtt_ms,
    summarize,
)

SUPERVISOR_SRC = os.path.join(ROOT, "ml", "conductor", "supervisor.py")
TELEMETRY_SRC = os.path.join(ROOT, "ml", "telemetry.py")
ENV_SRC = os.path.join(ROOT, "ml", "ml_env.py")
SOAK_SRC = os.path.join(ROOT, "ml", "conductor", "soak.py")
WORKFLOW = os.path.join(os.path.dirname(ROOT), ".github", "workflows", "tests.yml")


def test_jsonl_rotation_bounds_disk():
    # #2389: the JSONL rotates at a size cap instead of growing forever, and
    # the report still counts every retained row.
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "telemetry.jsonl")
        collector = Telemetry(True, path)
        collector.max_bytes = 512
        collector.backups = 2
        for index in range(100):
            collector.record("agent_step_ms", float(index))
        files = [path + f".{index}" for index in (2, 1)] + [path]
        sizes = [os.path.getsize(name) for name in files if os.path.exists(name)]
        assert len(sizes) == 3, sizes
        assert max(sizes) < 512 + 256, sizes
        rows = 0
        values = []
        for name in files:
            if os.path.exists(name):
                with open(name, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            rows += 1
                            values.append(json.loads(line)["value_ms"])
        assert 0 < rows < 100, rows
        # The retained rows are the newest suffix of the run, in order.
        assert values == sorted(values), values
        assert values[-1] == 99.0 and values[0] > 0, values
        out = os.path.join(d, "report.json")
        collector.write_report(out)
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        assert report["metrics"]["agent_step_ms"]["count"] == rows, (report, rows)
    print("JSONL_ROTATION_OK")


def test_default_off():
    saved = os.environ.pop("TEXTMMO_TELEMETRY", None)
    try:
        assert _truthy_env("TEXTMMO_TELEMETRY") is False
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "telemetry.jsonl")
            collector = Telemetry(_truthy_env("TEXTMMO_TELEMETRY"), path)
            assert collector.enabled is False
            collector.record("agent_step_ms", 12.0, agent_id="a")
            assert collector.samples == []
            assert os.listdir(d) == []
    finally:
        if saved is not None:
            os.environ["TEXTMMO_TELEMETRY"] = saved
    assert inspect.signature(Conductor.__init__).parameters["telemetry"].default is None
    assert (
        inspect.signature(TextMMOEnv.__init__).parameters["telemetry"].default is None
    )
    assert inspect.signature(AgentTask.__init__).parameters["telemetry"].default is None
    print("DEFAULT_OFF_OK")


def test_on_records_json_safe():
    with tempfile.TemporaryDirectory() as d:
        raw = os.path.join(d, "telemetry.jsonl")
        out = os.path.join(d, "nested", "telemetry.json")
        collector = Telemetry(True, raw)
        for value in (10.0, 20.0, 30.0):
            collector.record(
                "agent_step_ms", value, agent_id="agent-1", episode=2, step=3
            )
        collector.record("env_reset_ms", 5.0, agent_id="agent-1")
        collector.record("ws_rtt_ms", 0.012, agent_id="agent-1")
        collector.flush()
        with open(raw, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        assert len(rows) == 5
        assert all(row["schema_version"] == 1 for row in rows)
        assert all("agent_id" in row for row in rows)
        assert rows[0]["episode"] == 2 and rows[0]["step"] == 3

        report = summarize(collector.samples)
        json.dumps(report, sort_keys=True)
        assert report["schema_version"] == 1
        assert report["enabled"] is True
        assert set(report["metrics"]) == set(METRIC_NAMES)
        step = report["metrics"]["agent_step_ms"]
        assert step["count"] == 3
        assert step["mean_ms"] == 20.0
        assert step["p50_ms"] == 20.0
        assert step["p95_ms"] == 30.0
        assert step["max_ms"] == 30.0

        path = collector.write_report(out)
        assert path == os.path.abspath(out)
        with open(out, encoding="utf-8") as fh:
            text = fh.read()
        assert text.endswith("\n")
        saved = json.loads(text)
        assert saved["schema_version"] == 1
        assert saved["enabled"] is True
        assert set(saved["metrics"]) == set(METRIC_NAMES)
        blob = json.dumps(saved, sort_keys=True)
        assert "agent_id" not in blob
        assert "agent-1" not in blob
        assert "prev_obs" not in blob and "action" not in blob

        offline = os.path.join(d, "offline.json")
        assert main(["--input", raw, "--out", offline]) == 0
        with open(offline, encoding="utf-8") as fh:
            assert json.load(fh)["metrics"]["ws_rtt_ms"]["count"] == 1
    print("ON_RECORD_OK")


def test_incomplete_rows_skipped():
    good = {"event": "agent_step_ms", "schema_version": 1, "value_ms": 12.0}
    bad_rows = [
        {"event": "agent_step_ms", "schema_version": 1},
        "not-a-dict",
        {"event": "agent_step_ms", "schema_version": 1, "value_ms": "fast"},
        {"event": "agent_step_ms", "schema_version": 1, "value_ms": True},
        {"event": ["agent_step_ms"], "schema_version": 1, "value_ms": 1.0},
    ]
    report = summarize([good] + bad_rows)
    step = report["metrics"]["agent_step_ms"]
    assert step["count"] == 1
    assert step["mean_ms"] == 12.0
    assert step["p50_ms"] == 12.0
    assert step["p95_ms"] == 12.0
    assert step["max_ms"] == 12.0

    with tempfile.TemporaryDirectory() as d:
        raw = os.path.join(d, "telemetry.jsonl")
        out = os.path.join(d, "report.json")
        with open(raw, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(good) + "\n")
            for row in bad_rows:
                fh.write(json.dumps(row) + "\n")
        assert main(["--input", raw, "--out", out]) == 0
        with open(out, encoding="utf-8") as fh:
            saved = json.load(fh)
        step = saved["metrics"]["agent_step_ms"]
        assert step["count"] == 1
        assert step["mean_ms"] == 12.0
        assert step["max_ms"] == 12.0
    print("INCOMPLETE_ROWS_OK")


class _StubWS:
    def __init__(self, seconds=0.012):
        self.seconds = seconds
        self.calls = 0

    async def ping(self):
        self.calls += 1

        async def pong():
            return self.seconds

        return pong()


class _FailingWS:
    async def ping(self):
        raise ConnectionError("gone")


def test_nonfinite_samples_skipped():
    collector = Telemetry(True)
    for value in (float("nan"), float("inf"), float("-inf")):
        collector.record("agent_step_ms", value)
    assert collector.samples == []

    good = {"event": "agent_step_ms", "value_ms": 12.0}
    bad = [
        {"event": "agent_step_ms", "value_ms": float("nan")},
        {"event": "agent_step_ms", "value_ms": float("inf")},
        {"event": "agent_step_ms", "value_ms": float("-inf")},
    ]
    report = summarize([good] + bad)
    step = report["metrics"]["agent_step_ms"]
    assert step["count"] == 1
    assert step["mean_ms"] == step["p50_ms"] == step["p95_ms"] == step["max_ms"] == 12.0
    json.dumps(report, allow_nan=False)

    with tempfile.TemporaryDirectory() as d:
        raw = os.path.join(d, "telemetry.jsonl")
        out = os.path.join(d, "report.json")
        with open(raw, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(good) + "\n")
            for row in bad:
                fh.write(json.dumps(row) + "\n")
        assert main(["--input", raw, "--out", out]) == 0
        with open(out, encoding="utf-8") as fh:
            saved_text = fh.read()
        assert "NaN" not in saved_text and "Infinity" not in saved_text

        def reject_constant(value):
            raise ValueError(value)

        saved = json.loads(saved_text, parse_constant=reject_constant)
        assert saved["metrics"]["agent_step_ms"]["count"] == 1
    print("NONFINITE_SAMPLES_OK")


def test_rtt_stub():
    assert rtt_ms(0.012) == 12.0
    with tempfile.TemporaryDirectory() as d:
        collector = Telemetry(True, os.path.join(d, "telemetry.jsonl"))
        ws = _StubWS()
        asyncio.run(record_ws_rtt(collector, ws, agent_id="a"))
        assert ws.calls == 1
        assert len(collector.samples) == 1
        assert collector.samples[0]["event"] == "ws_rtt_ms"
        assert collector.samples[0]["value_ms"] == 12.0

        off_ws = _StubWS()
        asyncio.run(record_ws_rtt(None, off_ws, agent_id="a"))
        assert off_ws.calls == 0

        asyncio.run(record_ws_rtt(collector, _FailingWS(), agent_id="a"))
        assert len(collector.samples) == 1
    print("RTT_STUB_OK")


def test_source_guard():
    with open(SUPERVISOR_SRC, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    task = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AgentTask"
    )
    run = next(
        n for n in task.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "run"
    )
    calls = []

    def walk(node, guarded):
        if isinstance(node, ast.If) and ast.unparse(node.test) == (
            "self.telemetry is not None"
        ):
            guarded = True
        if isinstance(node, ast.Call) and ast.unparse(node.func) == (
            "time.perf_counter_ns"
        ):
            calls.append((node.lineno, guarded))
        for child in ast.iter_child_nodes(node):
            walk(child, guarded)

    walk(run, False)
    assert len(calls) == 4, calls
    assert all(guarded for _, guarded in calls), calls

    with open(SUPERVISOR_SRC, encoding="utf-8") as fh:
        supervisor_src = fh.read()
    assert "self.telemetry.record(" in supervisor_src
    assert '"env_reset_ms"' in supervisor_src
    assert '"agent_step_ms"' in supervisor_src
    with open(TELEMETRY_SRC, encoding="utf-8") as fh:
        telemetry_src = fh.read()
    assert "await (await ws.ping())" in telemetry_src
    with open(ENV_SRC, encoding="utf-8") as fh:
        env_src = fh.read()
    assert "await record_ws_rtt(self.telemetry, self.ws" in env_src
    with open(SOAK_SRC, encoding="utf-8") as fh:
        soak_src = fh.read()
    assert "TEXTMMO_TELEMETRY" in soak_src
    assert "--telemetry-dir" in soak_src
    with open(WORKFLOW, encoding="utf-8") as fh:
        workflow = fh.read()
    assert (
        workflow.index("test_metrics_route.py")
        < workflow.index("test_telemetry.py")
        < workflow.index("test_source_policy.py")
    )
    print("SOURCE_GUARD_OK")


class _RestartEnv:
    """One step per episode; suspends so the task loop can advance."""

    async def reset(self):
        await asyncio.sleep(0)
        return {"obs": 0}

    async def step(self, action):
        await asyncio.sleep(0)
        return {"obs": 1}, 1.0, True, {}


class _RestartRegistry:
    def __init__(self):
        self.entry = type(
            "Entry", (), {"alive": True, "goal": None, "checkpoint_path": ""}
        )()

    def get(self, agent_id):
        return self.entry

    def record_episode(self, agent_id, reward):
        pass


def test_survives_restart():
    def file_rows(path):
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    async def run():
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "telemetry.jsonl")
            collector = Telemetry(True, path)
            sup = Supervisor(_RestartRegistry())
            started = await sup.start_agent(
                "restart-1",
                lambda aid: _RestartEnv(),
                lambda obs, aid: 0,
                max_steps=1,
                telemetry=collector,
            )
            assert started is True
            assert sup._tasks["restart-1"].telemetry is collector
            await asyncio.sleep(0.05)
            # The file is the record; the in-memory buffer is capped.
            before = [
                row for row in file_rows(path) if row.get("agent_id") == "restart-1"
            ]
            assert before, collector.samples
            assert {row["event"] for row in before} >= {
                "env_reset_ms",
                "agent_step_ms",
            }

            assert await sup.restart_agent("restart-1") is True
            assert sup._tasks["restart-1"].telemetry is collector
            assert sup._specs["restart-1"][8] is collector
            await asyncio.sleep(0.05)
            after = [
                row for row in file_rows(path) if row.get("agent_id") == "restart-1"
            ]
            assert len(after) > len(before), (len(before), len(after))
            assert {row["event"] for row in after[len(before) :]} >= {
                "env_reset_ms",
                "agent_step_ms",
            }
            # The bounded buffer is the file's prefix, in order.
            assert file_rows(path)[: len(collector.samples)] == collector.samples

            # No telemetry arg means no telemetry, before and after restart.
            plain = Supervisor(_RestartRegistry())
            assert (
                await plain.start_agent(
                    "off-1",
                    lambda aid: _RestartEnv(),
                    lambda obs, aid: 0,
                    max_steps=1,
                )
                is True
            )
            assert plain._specs["off-1"][8] is None
            assert await plain.restart_agent("off-1") is True
            assert plain._tasks["off-1"].telemetry is None
            await plain.stop_all()
            await sup.stop_all()

    asyncio.run(run())
    print("TELEMETRY_RESTART_OK")


def test_long_run_memory_is_bounded():
    # The JSONL file is the record; memory keeps only a bounded prefix, and
    # the report reads the file back so it still covers every row (#1534).
    with tempfile.TemporaryDirectory() as d:
        raw = os.path.join(d, "telemetry.jsonl")
        out = os.path.join(d, "report.json")
        # A row from an earlier run in the same directory must not leak into
        # this run's report.
        with open(raw, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": "agent_step_ms", "value_ms": 999.0}) + "\n")
        collector = Telemetry(True, raw)
        total = SAMPLE_BUFFER + 250
        for index in range(total):
            collector.record("agent_step_ms", float(index % 10))
        assert len(collector.samples) == SAMPLE_BUFFER, len(collector.samples)
        with open(raw, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        assert len(rows) == total, len(rows)
        assert collector.flush() == os.path.abspath(raw)
        collector.write_report(out)
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        assert report["metrics"]["agent_step_ms"]["count"] == total
    print("BOUNDED_MEMORY_OK")


def test_report_falls_back_to_buffer():
    # #2123: a failed JSONL open or append must not blank the report.
    with tempfile.TemporaryDirectory() as d:
        collector = Telemetry(True, d)  # a directory: open() fails
        collector.record("agent_step_ms", 5.0)
        out = os.path.join(d, "report.json")
        collector.write_report(out)
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        assert report["metrics"]["agent_step_ms"]["count"] == 1, report
    print("TELEMETRY_BUFFER_FALLBACK_OK")


def test_report_merges_rows_that_failed_to_persist():
    # #2123: a later append can fail after some rows reached the file; the
    # report must keep both the file rows and the buffered tail.
    import stat

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "telemetry.jsonl")
        collector = Telemetry(True, path)
        collector.record("agent_step_ms", 1.0)
        collector.record("agent_step_ms", 2.0)
        os.chmod(path, stat.S_IREAD)
        try:
            collector.record("agent_step_ms", 3.0)  # append fails
            collector.record("agent_step_ms", 4.0)
            out = os.path.join(d, "report.json")
            collector.write_report(out)
            with open(out, encoding="utf-8") as fh:
                report = json.load(fh)
        finally:
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
        assert report["metrics"]["agent_step_ms"]["count"] == 4, report
    print("TELEMETRY_PARTIAL_PERSIST_OK")


def test_report_keeps_rows_after_a_transient_append_failure():
    # #2123: one failed append between two successful ones must not drop that
    # row or count its successor twice.
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "telemetry.jsonl")
        collector = Telemetry(True, path)
        real_open = open
        calls = {"n": 0}

        def flaky_open(name, mode="r", *args, **kwargs):
            if mode == "a" and os.path.abspath(name) == os.path.abspath(path):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise PermissionError("transient")
            return real_open(name, mode, *args, **kwargs)

        with patch("builtins.open", flaky_open):
            collector.record("agent_step_ms", 1.0)
            collector.record("agent_step_ms", 2.0)  # append fails
            collector.record("agent_step_ms", 3.0)
        out = os.path.join(d, "report.json")
        collector.write_report(out)
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        stats = report["metrics"]["agent_step_ms"]
        assert stats["count"] == 3, report
        assert stats["mean_ms"] == 2.0, report
    print("TELEMETRY_TRANSIENT_APPEND_OK")


def test_flush_then_report_does_not_duplicate():
    # #2123: soak flushes before reporting; rows the flush wrote must not be
    # summarized a second time from the buffer.
    import stat

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "telemetry.jsonl")
        collector = Telemetry(True, path)
        os.chmod(path, stat.S_IREAD)
        try:
            collector.record("agent_step_ms", 1.0)
            collector.record("agent_step_ms", 2.0)
        finally:
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
        collector.flush()
        out = os.path.join(d, "report.json")
        collector.write_report(out)
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        assert report["metrics"]["agent_step_ms"]["count"] == 2, report
    print("TELEMETRY_FLUSH_REPORT_OK")


def test_deeply_nested_line_is_skipped():
    # #2125: json.loads raises RecursionError on deep nesting, which escaped
    # the reader and broke the report.
    from ml.telemetry import _read_samples

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "telemetry.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("[" * 100000 + "]" * 100000 + "\n")
            fh.write(json.dumps({"event": "agent_step_ms", "value_ms": 1.0}) + "\n")
        assert list(_read_samples(path)) == [
            {"event": "agent_step_ms", "value_ms": 1.0}
        ]
    print("TELEMETRY_DEEP_LINE_OK")


def test_invalid_utf8_byte_is_skipped():
    # #2222: one invalid byte raised out of the reader and broke the report.
    from ml.telemetry import Telemetry, _read_samples

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "telemetry.jsonl")
        collector = Telemetry(True, path)
        collector.record("agent_step_ms", 1.0)
        collector.flush()
        with open(path, "ab") as fh:
            fh.write(b'{"event": "agent_step_ms", "value_ms": 2.0}\n\xff\n')
        rows = list(_read_samples(path))
        assert [row["value_ms"] for row in rows] == [1.0, 2.0], rows
        out = os.path.join(d, "report.json")
        collector.write_report(out)
        with open(out, encoding="utf-8") as fh:
            report = json.load(fh)
        assert report["metrics"]["agent_step_ms"]["count"] == 2, report
    print("TELEMETRY_INVALID_UTF8_OK")


if __name__ == "__main__":
    test_jsonl_rotation_bounds_disk()
    test_default_off()
    test_on_records_json_safe()
    test_incomplete_rows_skipped()
    test_nonfinite_samples_skipped()
    test_rtt_stub()
    test_source_guard()
    test_survives_restart()
    test_long_run_memory_is_bounded()
    test_report_falls_back_to_buffer()
    test_report_merges_rows_that_failed_to_persist()
    test_report_keeps_rows_after_a_transient_append_failure()
    test_flush_then_report_does_not_duplicate()
    test_deeply_nested_line_is_skipped()
    test_invalid_utf8_byte_is_skipped()
    print("ALL_TELEMETRY_OK")

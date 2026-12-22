"""Size-bounded rotation for transcripts and run samples (#2374).

Run from the repo root:  python tests/test_log_rotation.py

A long soak used to write both logs without a cap. The budget here is a few
hundred bytes, so the rotation happens in a short run and the assertions
cover the segment count and the total bytes, not just that a file moved.
"""

import os
import sys
import tempfile
import threading
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

from ml import runlog  # noqa: E402
from ml.logrotate import rotate  # noqa: E402
from ml.transcript import TranscriptWriter, read_transcript  # noqa: E402


def _segments(path):
    names = [path] + [f"{path}.{i}" for i in range(1, 10)]
    return [name for name in names if os.path.exists(name)]


def test_transcript_rotates_at_the_budget():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "agent.jsonl")
        writer = TranscriptWriter(path, max_bytes=2000, keep=2)
        for step in range(300):
            writer.record(step=step, obs=[0.125] * 20)
        segments = _segments(path)
        assert len(segments) == 3, segments  # current + two kept
        assert len(_segments(path + ".9")) == 0
        for name in segments:
            size = os.path.getsize(name)
            assert size <= 2000 + 512, (name, size)
        total = sum(os.path.getsize(name) for name in segments)
        assert total < 3 * 2000 + 3 * 512, total
        rows = read_transcript(path)
        assert rows and rows[-1]["step"] == 299, rows[-1]
    print("TRANSCRIPT_ROTATION_OK")


def test_run_samples_rotate_and_keep_the_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        saved = (runlog.SAMPLES_ROTATE_BYTES, runlog.SAMPLES_KEEP)
        runlog.SAMPLES_ROTATE_BYTES, runlog.SAMPLES_KEEP = 500, 1
        try:
            run = runlog.start_run("probe", root=os.path.join(tmp, "runs"))
            for i in range(100):
                run.record(score=float(i))
            run.finish()
        finally:
            runlog.SAMPLES_ROTATE_BYTES, runlog.SAMPLES_KEEP = saved
        samples = run.samples_path
        assert os.path.exists(samples + ".1"), _segments(samples)
        assert not os.path.exists(samples + ".2"), _segments(samples)
        assert os.path.getsize(samples) <= 500 + 256, os.path.getsize(samples)
        # The manifest folds every sample, so rotation loses no summary.
        assert run.manifest["metrics"]["score"] == 99.0, run.manifest["metrics"]
    print("RUN_SAMPLES_ROTATION_OK")


def test_rotated_transcript_reads_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "agent.jsonl")
        writer = TranscriptWriter(path, max_bytes=2000, keep=2)
        for step in range(300):
            writer.record(step=step, obs=[0.125] * 20)
        assert os.path.exists(path + ".1"), _segments(path)
        rows = read_transcript(path)
        steps = [row["step"] for row in rows]
        # Rotation keeps a window, not all history: the window must be
        # contiguous and end at the newest step, across every segment.
        assert steps[-1] == 299, steps[-1]
        assert steps == list(range(steps[0], 300)), steps[:3]
        assert len(steps) > 20, len(steps)
    print("READ_END_TO_END_OK")


def test_non_step_rows_are_skipped_in_every_segment():
    # #2333's shape check must survive rotation: a junk JSON row in a rotated
    # segment is not a step either.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "agent.jsonl")
        with open(path + ".1", "w", encoding="utf-8") as fh:
            fh.write('{"not": "a step"}\n')
            fh.write('{"step": 1, "incarnation": 1, "elapsed_s": 1.0}\n')
        with open(path, "w", encoding="utf-8") as fh:
            fh.write('{"step": 2, "incarnation": 1, "elapsed_s": 2.0}\n')
            fh.write('{"junk": true}\n')
        rows = read_transcript(path)
        assert [row["step"] for row in rows] == [1, 2], rows
    print("NON_STEP_ROWS_SKIPPED_OK")


def test_restart_inherits_the_timeline():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "agent.jsonl")
        first = TranscriptWriter(path, incarnation=2, started=time.time() - 50)
        first.record(step=0)
        second = TranscriptWriter(path)
        assert second.incarnation == 2, second.incarnation
        assert 50 <= time.time() - second.started < 60, second.started
    print("RESTART_INHERITS_OK")


def test_restart_after_a_rotation_crash():
    # A crash between the rename and the next append leaves only path.1:
    # the restart must still continue the same incarnation and clock.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "agent.jsonl")
        writer = TranscriptWriter(
            path, incarnation=3, started=time.time() - 100, max_bytes=400, keep=2
        )
        for step in range(50):
            writer.record(step=step, obs=[0.25] * 20)
            if os.path.exists(path + ".1"):
                break
        assert os.path.exists(path + ".1"), _segments(path)
        os.remove(path)  # the crash: rename happened, append did not
        resumed = TranscriptWriter(path)
        assert resumed.incarnation == 3, resumed.incarnation
        assert 100 <= time.time() - resumed.started < 110, resumed.started
        resumed.record(step=999)
        assert read_transcript(path)[-1]["incarnation"] == 3
    print("ROTATION_CRASH_INHERITS_OK")


def test_oversized_line_still_writes():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "agent.jsonl")
        writer = TranscriptWriter(path, max_bytes=100, keep=1)
        writer.record(step=0, obs=[0] * 100)  # one line over the budget
        writer.record(step=1, obs=[0] * 100)  # rotates, then writes
        rows = read_transcript(path)
        assert [row["step"] for row in rows] == [0, 1], rows
    print("OVERSIZED_LINE_OK")


def test_reader_mid_rotation():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "agent.jsonl")
        writer = TranscriptWriter(path, max_bytes=1500, keep=2)
        done = threading.Event()

        def write():
            try:
                for step in range(800):
                    writer.record(step=step, obs=[0.5] * 30)
            finally:
                done.set()

        thread = threading.Thread(target=write)
        thread.start()
        reads = 0
        try:
            for _ in range(500):
                rows = read_transcript(path)
                reads += 1
                steps = [row["step"] for row in rows if "step" in row]
                assert steps == sorted(steps), "segments were read out of order"
                if done.is_set() and reads > 1:
                    break
        finally:
            thread.join()
        assert reads > 1, reads
    print("READER_MID_ROTATION_OK")


def test_rotate_is_best_effort():
    with tempfile.TemporaryDirectory() as tmp:
        assert rotate(os.path.join(tmp, "missing", "x.jsonl"), 1, 2) is False
        path = os.path.join(tmp, "x.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("x" * 10)
        assert rotate(path, 0, 2) is False  # a zero budget disables rotation
        assert rotate(path, 5, 2) is True
        assert os.path.exists(path + ".1")
    print("ROTATE_BEST_EFFORT_OK")


def main():
    test_transcript_rotates_at_the_budget()
    test_run_samples_rotate_and_keep_the_manifest()
    test_rotated_transcript_reads_end_to_end()
    test_non_step_rows_are_skipped_in_every_segment()
    test_restart_inherits_the_timeline()
    test_restart_after_a_rotation_crash()
    test_oversized_line_still_writes()
    test_reader_mid_rotation()
    test_rotate_is_best_effort()
    return 0


if __name__ == "__main__":
    sys.exit(main())

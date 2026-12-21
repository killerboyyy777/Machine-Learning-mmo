"""Size-bounded rotation for transcripts and run samples (#2374).

Run from the repo root:  python tests/test_log_rotation.py

A long soak used to write both logs without a cap. The budget here is a few
hundred bytes, so the rotation happens in a short run and the assertions
cover the segment count and the total bytes, not just that a file moved.
"""

import os
import sys
import tempfile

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
    test_rotate_is_best_effort()
    return 0


if __name__ == "__main__":
    sys.exit(main())

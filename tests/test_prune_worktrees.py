"""Checks for the wave prune helper (#2232).

Run from the repo root:  python tests/test_prune_worktrees.py
"""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent

PORCELAIN = """worktree C:/main
HEAD aaaaaaaaaaaa
branch refs/heads/master

worktree C:/tmp/wave
HEAD bbbbbbbbbbbb
detached

worktree C:/tmp/gone
HEAD cccccccccccc
detached
prunable gitdir file points to non-existent location
"""


def _prune():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import prune_worktrees
    finally:
        sys.path.pop(0)
    return prune_worktrees


def _make_repo(tmp):
    repo = Path(tmp, "repo")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.email=test@example.com",
            "-c",
            "user.name=test",
            "commit",
            "--allow-empty",
            "-q",
            "-m",
            "init",
        ],
        check=True,
    )
    wave = Path(tmp, "wave")
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "worktree",
            "add",
            "-q",
            "--detach",
            str(wave),
            "HEAD",
        ],
        check=True,
    )
    return repo, wave


def _refused(prune, call):
    try:
        call()
    except prune.Refused as exc:
        return str(exc)
    raise AssertionError("expected Refused")


def test_parse_worktrees():
    prune = _prune()
    entries = prune.parse_worktrees(PORCELAIN)
    assert [entry["path"] for entry in entries] == [
        "C:/main",
        "C:/tmp/wave",
        "C:/tmp/gone",
    ], entries
    assert entries[0]["branch"] == "refs/heads/master"
    assert entries[1]["detached"] and not entries[1]["prunable"]
    assert entries[2]["prunable"]
    print("PARSE_WORKTREES_OK")


def test_campaign_index():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        assert prune.campaign_index(out) is None
        horizon = out / "campaign-core-H0-determinism-1h.json"
        horizon.write_text("{}", encoding="utf-8")
        assert prune.campaign_index(out) is None, "a horizon report is not the index"
        (out / "campaign-core.json").write_text("{}", encoding="utf-8")
        assert prune.campaign_index(out).name == "campaign-core.json"
    print("CAMPAIGN_INDEX_OK")


def test_in_use_matches_whole_names():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp, "campaign-10")
        target.mkdir()
        longer = [(900001, None, [str(Path(tmp, "campaign-10e-out", "runs"))])]
        assert not prune.in_use(target, longer), "a longer name matched"
        suffixed = [(900001, None, [str(target) + "-probe"])]
        assert not prune.in_use(target, suffixed), "a suffixed name matched"
        held = [(900001, None, [str(target) + os.sep + "runs"])]
        assert prune.in_use(target, held)
        quoted = [(900001, None, ['"' + str(target) + '"'])]
        assert prune.in_use(target, quoted)
        assert not prune.in_use(target, [(os.getpid(), None, [str(target)])])
        chain = [
            (os.getpid(), 900002, [str(target)]),
            (900002, None, []),
        ]
        assert not prune.in_use(target, chain), "an ancestor of the helper is no holder"
    print("IN_USE_OK")


def test_in_use_sees_a_live_process():
    if os.name != "nt" and not Path("/proc").is_dir():
        print("IN_USE_LIVE_SKIPPED (no /proc)")
        return
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)", tmp]
        )
        try:
            assert prune.in_use(tmp), "a live process with the path in argv was missed"
        finally:
            child.terminate()
            child.wait(timeout=30)
    print("IN_USE_LIVE_OK")


def test_posix_process_scan():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        proc = Path(tmp, "proc")
        entry = proc / "1234"
        entry.mkdir(parents=True)
        held = str(Path(tmp, "held"))
        (entry / "cmdline").write_bytes(b"python\0--path\0" + held.encode() + b"\0")
        (entry / "stat").write_text(
            "1234 (python) S 1 1234 1234 0 -1", encoding="utf-8"
        )
        (proc / "not-a-pid").mkdir()
        processes = prune._posix_processes(str(proc))
        assert len(processes) == 1, processes
        pid, ppid, texts = processes[0]
        assert pid == 1234 and ppid == 1, (pid, ppid)
        assert held in texts, texts
        try:
            prune._posix_processes(str(Path(tmp, "missing")))
        except RuntimeError as exc:
            assert "process table" in str(exc), exc
        else:
            raise AssertionError("a missing process table must refuse, not pass")
        root = os.path.abspath(os.sep)
        assert prune._inside(os.path.join(root, "tmp"), root), "root is not a parent"
    print("POSIX_SCAN_OK")


def test_ps_fallback_without_proc():
    # #2395: macOS has no /proc, so the POSIX scan falls back to ps.
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        missing = str(Path(tmp, "missing-proc"))

        class _Done:
            returncode = 0
            stderr = ""
            stdout = (
                "  1234     1 /usr/bin/python3 /tmp/run.py\n"
                "  not-a-pid line\n"
                "  5678  1234 node /tmp/app.js\n"
            )

        seen = {}

        def fake_run(argv, **kwargs):
            seen["argv"] = argv
            return _Done()

        with patch.object(prune.subprocess, "run", side_effect=fake_run):
            processes = prune._posix_paths(missing)
        assert seen["argv"] == ["ps", "-axo", "pid=,ppid=,command="], seen
        assert processes == [
            (1234, 1, ["/usr/bin/python3 /tmp/run.py"]),
            (5678, 1234, ["node /tmp/app.js"]),
        ], processes

        _Done.returncode = 1
        _Done.stderr = "ps: illegal option -- x"
        with patch.object(prune.subprocess, "run", return_value=_Done()):
            try:
                prune._posix_paths(missing)
            except RuntimeError as exc:
                assert "illegal option" in str(exc), exc
            else:
                raise AssertionError("a failed ps scan must refuse, not pass")
    print("PS_FALLBACK_OK")


def test_windows_process_scan():
    prune = _prune()

    class _Done:
        returncode = 0
        stderr = ""
        stdout = (
            '[{"ProcessId": 12, "ParentProcessId": 4, '
            '"ExecutablePath": "C:/x/python.exe", '
            '"CommandLine": "python C:/x/run.py"}]'
        )

    with patch.object(prune.subprocess, "run", return_value=_Done()):
        processes = prune._windows_processes()
    assert processes == [(12, 4, ["C:/x/python.exe", "python C:/x/run.py"])], processes

    _Done.stdout = (
        '{"ProcessId": 13, "ParentProcessId": 12, '
        '"ExecutablePath": null, "CommandLine": "python C:/x/other.py"}'
    )
    with patch.object(prune.subprocess, "run", return_value=_Done()):
        processes = prune._windows_processes()
    assert processes == [(13, 12, ["python C:/x/other.py"])], processes
    print("WINDOWS_SCAN_OK")


def test_drop_caches():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "src" / "__pycache__").mkdir(parents=True)
        (root / "src" / "__pycache__" / "module.pyc").write_bytes(b"x")
        (root / ".pytest_cache").mkdir()
        (root / "pkg" / ".ruff_cache").mkdir(parents=True)
        (root / "src" / "keep.py").write_text("x", encoding="utf-8")
        removed = prune.drop_caches(root)
        assert len(removed) == 3, removed
        assert not (root / "src" / "__pycache__").exists()
        assert not (root / ".pytest_cache").exists()
        assert not (root / "pkg" / ".ruff_cache").exists()
        assert (root / "src" / "keep.py").exists()
    print("DROP_CACHES_OK")


def test_prune_campaign_keeps_index_and_measurements():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "measurements-gate-700.json").write_text("{}", encoding="utf-8")
        run = out / "runs" / "H2-gate-12h-700-r0"
        (run / "measurements").mkdir(parents=True)
        (run / "measurements" / "balance_report.json").write_text(
            "{}", encoding="utf-8"
        )
        (run / "conductor").mkdir()
        (out / "campaign-core.json").write_text("{}", encoding="utf-8")
        line = prune.prune_campaign(out, processes=[])
        assert "removed 1 run(s)" in line, line
        assert not (out / "runs").exists()
        assert (out / "campaign-core.json").exists()
        assert (out / "measurements-gate-700.json").exists()
    print("PRUNE_CAMPAIGN_OK")


def test_prune_campaign_keeps_runs_newer_than_the_index():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        run = out / "runs" / "fresh"
        run.mkdir(parents=True)
        (run / "metrics.jsonl").write_text("x", encoding="utf-8")
        index = out / "campaign-core.json"
        index.write_text("{}", encoding="utf-8")
        past = time.time() - 3600
        os.utime(index, (past, past))
        line = prune.prune_campaign(out, processes=[])
        assert "removed 0 run(s)" in line and "kept 1" in line, line
        assert run.exists(), "a run newer than the index belongs to a re-run"
    print("PRUNE_CAMPAIGN_INDEX_MTIME_OK")


def test_prune_campaign_refuses_without_index():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "runs" / "H0").mkdir(parents=True)
        message = _refused(prune, lambda: prune.prune_campaign(out, processes=[]))
        assert "index" in message, message
        assert (out / "runs" / "H0").exists()
    print("PRUNE_CAMPAIGN_INDEX_GUARD_OK")


def test_prune_campaign_refuses_a_held_dir():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "campaign-core.json").write_text("{}", encoding="utf-8")
        run = out / "runs" / "H0"
        run.mkdir(parents=True)
        processes = [(900001, None, [str(run)])]
        message = _refused(
            prune, lambda: prune.prune_campaign(out, processes=processes)
        )
        assert "running process" in message, message
        assert run.exists()
    print("PRUNE_CAMPAIGN_IN_USE_OK")


def test_prune_campaign_older_than_days():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        old = out / "runs" / "old"
        new = out / "runs" / "new"
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        marker = old / "metrics.jsonl"
        marker.write_text("x", encoding="utf-8")
        past = time.time() - 9 * 86400
        os.utime(marker, (past, past))
        os.utime(old, (past, past))
        (out / "campaign-core.json").write_text("{}", encoding="utf-8")
        line = prune.prune_campaign(out, older_than_days=7, processes=[])
        assert "removed 1 run(s)" in line and "kept 1" in line, line
        assert not old.exists()
        assert new.exists()
    print("PRUNE_CAMPAIGN_AGE_OK")


def test_prune_campaign_refuses_negative_age():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        recent = out / "runs" / "recent"
        older = out / "runs" / "older"
        for run, days in ((recent, 2), (older, 9)):
            run.mkdir(parents=True)
            marker = run / "metrics.jsonl"
            marker.write_text("x", encoding="utf-8")
            past = time.time() - days * 86400
            os.utime(marker, (past, past))
            os.utime(run, (past, past))
        (out / "campaign-core.json").write_text("{}", encoding="utf-8")

        message = _refused(
            prune,
            lambda: prune.prune_campaign(out, older_than_days=-1, processes=[]),
        )
        assert "negative" in message, message
        assert recent.exists() and older.exists()
        with patch.object(prune, "process_paths", return_value=[]):
            assert prune.main(["campaign", str(out), "--older-than-days", "-1"]) == 1
        assert recent.exists() and older.exists()

        for value in ("nan", "inf", "-inf"):
            message = _refused(
                prune,
                lambda value=value: prune.prune_campaign(
                    out, older_than_days=float(value), processes=[]
                ),
            )
            assert "finite" in message, message
            assert recent.exists() and older.exists()
            stdout = io.StringIO()
            with patch.object(prune, "process_paths", return_value=[]):
                with contextlib.redirect_stdout(stdout):
                    assert (
                        prune.main(["campaign", str(out), f"--older-than-days={value}"])
                        == 1
                    )
            assert "REFUSED" in stdout.getvalue() and "finite" in stdout.getvalue()
            assert recent.exists() and older.exists()

        line = prune.prune_campaign(out, older_than_days=7, processes=[])
        assert "removed 1 run(s)" in line and "kept 1" in line, line
        assert not older.exists() and recent.exists()
        line = prune.prune_campaign(out, older_than_days=0, processes=[])
        assert "removed 1 run(s)" in line, line
        assert not recent.exists()
    print("PRUNE_CAMPAIGN_NEGATIVE_AGE_OK")


def test_prune_campaign_dry_run_changes_nothing():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        run = out / "runs" / "H0"
        run.mkdir(parents=True)
        (out / "campaign-core.json").write_text("{}", encoding="utf-8")
        line = prune.prune_campaign(out, processes=[], dry_run=True)
        assert "would remove 1 run(s)" in line, line
        assert run.exists()
    print("PRUNE_CAMPAIGN_DRY_RUN_OK")


def test_prune_worktree_removes_a_clean_wave():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        repo, wave = _make_repo(tmp)
        message = _refused(
            prune, lambda: prune.prune_worktree(repo, repo=repo, processes=[])
        )
        assert "main" in message, message
        line = prune.prune_worktree(wave, repo=repo, processes=[])
        assert "removed" in line, line
        assert not wave.exists()
        assert len(prune.list_worktrees(repo)) == 1
    print("PRUNE_WORKTREE_OK")


def test_prune_worktree_refuses_dirty():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        repo, wave = _make_repo(tmp)
        (wave / "uncommitted.txt").write_text("x", encoding="utf-8")
        message = _refused(
            prune, lambda: prune.prune_worktree(wave, repo=repo, processes=[])
        )
        assert "uncommitted" in message, message
        assert wave.exists()
    print("PRUNE_WORKTREE_DIRTY_OK")


def test_prune_worktree_drops_caches_before_the_dirty_check():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        repo, wave = _make_repo(tmp)
        (wave / ".pytest_cache").mkdir()
        (wave / ".pytest_cache" / "CACHEDIR.TAG").write_text("x", encoding="utf-8")
        line = prune.prune_worktree(wave, repo=repo, processes=[])
        assert "removed" in line, line
        assert not wave.exists()
    print("PRUNE_WORKTREE_CACHE_OK")


def test_prune_worktree_refuses_in_use():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        repo, wave = _make_repo(tmp)
        processes = [(900001, None, [str(wave)])]
        message = _refused(
            prune,
            lambda: prune.prune_worktree(wave, repo=repo, processes=processes),
        )
        assert "running process" in message, message
        assert wave.exists()
    print("PRUNE_WORKTREE_IN_USE_OK")


def _fake_worktrees(target, **flags):
    main = {
        "path": str(Path(target).parent / "main"),
        "branch": "refs/heads/master",
        "detached": False,
        "locked": False,
        "prunable": False,
    }
    entry = {
        "path": str(target),
        "branch": None,
        "detached": True,
        "locked": False,
        "prunable": False,
    }
    entry.update(flags)
    return [main, entry]


def test_prune_worktree_refuses_locked_and_prunable():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp, "wave")
        target.mkdir()
        for flag, word in (("locked", "locked"), ("prunable", "prunable")):
            entries = _fake_worktrees(target, **{flag: True})
            with patch.object(prune, "list_worktrees", return_value=entries):
                message = _refused(
                    prune, lambda: prune.prune_worktree(target, processes=[])
                )
            assert word in message, message
    print("PRUNE_WORKTREE_FLAGS_OK")


def test_prune_worktree_refuses_cwd_inside():
    prune = _prune()
    target = Path(os.getcwd())
    entries = _fake_worktrees(target)
    with patch.object(prune, "list_worktrees", return_value=entries):
        message = _refused(prune, lambda: prune.prune_worktree(target, processes=[]))
    assert "current directory" in message, message
    print("PRUNE_WORKTREE_CWD_OK")


def test_prune_caches_refuses_in_use():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "__pycache__"
        cache.mkdir()
        processes = [(900001, None, [tmp])]
        message = _refused(prune, lambda: prune.prune_caches(tmp, processes=processes))
        assert "running process" in message, message
        assert cache.exists()
    print("PRUNE_CACHES_IN_USE_OK")


def test_main_reports_refusals():
    prune = _prune()
    with tempfile.TemporaryDirectory() as tmp:
        with patch.object(prune, "process_paths", return_value=[]):
            assert prune.main(["caches", tmp, "--dry-run"]) == 0
            assert prune.main(["caches", str(Path(tmp, "missing"))]) == 1
    print("MAIN_OK")


if __name__ == "__main__":
    test_parse_worktrees()
    test_campaign_index()
    test_in_use_matches_whole_names()
    test_in_use_sees_a_live_process()
    test_posix_process_scan()
    test_ps_fallback_without_proc()
    test_windows_process_scan()
    test_drop_caches()
    test_prune_campaign_keeps_index_and_measurements()
    test_prune_campaign_keeps_runs_newer_than_the_index()
    test_prune_campaign_refuses_without_index()
    test_prune_campaign_refuses_a_held_dir()
    test_prune_campaign_older_than_days()
    test_prune_campaign_refuses_negative_age()
    test_prune_campaign_dry_run_changes_nothing()
    test_prune_worktree_removes_a_clean_wave()
    test_prune_worktree_drops_caches_before_the_dirty_check()
    test_prune_worktree_refuses_dirty()
    test_prune_worktree_refuses_in_use()
    test_prune_worktree_refuses_locked_and_prunable()
    test_prune_worktree_refuses_cwd_inside()
    test_prune_caches_refuses_in_use()
    test_main_reports_refusals()

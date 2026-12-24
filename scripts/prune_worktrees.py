"""Prune finished worktrees, campaign runs and caches (#2232).

A wave leaves worktrees, campaign output and caches behind. This helper
removes them only when no running process holds the path and no work is
uncommitted:

    python scripts/prune_worktrees.py worktree <path> [<path> ...]
    python scripts/prune_worktrees.py campaign <out-dir> [<out-dir> ...]
    python scripts/prune_worktrees.py caches <path> [<path> ...]

Worktree mode removes a linked worktree only when git lists it, it is clean
after caches are dropped, and it is idle. Campaign mode needs the published
index (campaign-*.json), keeps it and every measurement beside it, and
deletes only runs/. --older-than-days keeps the newest runs. Every mode
takes --dry-run.

A path held by a running process is refused. The scan reads /proc on Linux,
`ps` where /proc is absent (macOS), and Win32_Process on Windows, where it
sees command lines and executable paths but not working directories. When
the scan cannot run, nothing is pruned.
"""

import argparse
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIRS = ("__pycache__", ".pytest_cache", ".ruff_cache")
CAMPAIGN_INDEX = re.compile(r"^campaign-[A-Za-z0-9_]+\.json$")


class Refused(RuntimeError):
    """The path is not safe to prune."""


def _normal(path):
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _same_path(left, right):
    return _normal(left) == _normal(right)


def _inside(child, parent):
    child = _normal(child)
    parent = _normal(parent)
    if parent.endswith(os.sep):
        return child.startswith(parent)
    return child == parent or child.startswith(parent + os.sep)


def _mentions(text, target):
    """True when text names target, and not a longer name that starts with it."""
    haystack = os.path.normcase(text)
    start = 0
    while True:
        index = haystack.find(target, start)
        if index < 0:
            return False
        end = index + len(target)
        if end == len(haystack):
            return True
        following = haystack[end]
        if not following.isalnum() and following not in "-_.":
            return True
        start = end


def _ancestors(processes, pid):
    parents = {proc_pid: ppid for proc_pid, ppid, _texts in processes}
    seen = set()
    while pid in parents and pid not in seen:
        seen.add(pid)
        pid = parents[pid]
    return seen


def in_use(path, processes=None):
    """True when a running process outside this one's ancestry holds path."""
    if processes is None:
        processes = process_paths()
    targets = {_normal(path), _normal(os.path.realpath(path))}
    ignore = _ancestors(processes, os.getpid())
    ignore.add(os.getpid())
    for pid, _ppid, texts in processes:
        if pid in ignore:
            continue
        for text in texts:
            if any(_mentions(text, target) for target in targets):
                return True
    return False


def _proc_texts(pid_dir):
    texts = []
    for name in ("cwd", "exe"):
        try:
            texts.append(os.readlink(os.path.join(pid_dir, name)))
        except OSError:
            pass
    try:
        with open(os.path.join(pid_dir, "cmdline"), "rb") as handle:
            raw = handle.read()
    except OSError:
        raw = b""
    texts.extend(part.decode("utf-8", "replace") for part in raw.split(b"\0") if part)
    fd_dir = os.path.join(pid_dir, "fd")
    try:
        fds = os.listdir(fd_dir)
    except OSError:
        fds = []
    for fd in fds:
        try:
            texts.append(os.readlink(os.path.join(fd_dir, fd)))
        except OSError:
            pass
    return texts


def _proc_parent(pid_dir):
    try:
        with open(
            os.path.join(pid_dir, "stat"), encoding="utf-8", errors="replace"
        ) as handle:
            fields = handle.read().rpartition(")")[2].split()
    except OSError:
        return None
    try:
        return int(fields[1])
    except (IndexError, ValueError):
        return None


def _posix_processes(proc_root="/proc"):
    processes = []
    try:
        names = os.listdir(proc_root)
    except OSError as exc:
        raise RuntimeError(f"no process table at {proc_root}: {exc}") from exc
    for name in names:
        if not name.isdigit():
            continue
        pid_dir = os.path.join(proc_root, name)
        processes.append((int(name), _proc_parent(pid_dir), _proc_texts(pid_dir)))
    return processes


def _windows_processes():
    script = (
        "try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}; "
        "Get-CimInstance Win32_Process | "
        "Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine | "
        "ConvertTo-Json -Compress"
    )
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "process scan failed")
    rows = json.loads(completed.stdout.strip() or "[]")
    if isinstance(rows, dict):
        rows = [rows]
    processes = []
    for row in rows:
        texts = [
            value
            for value in (row.get("ExecutablePath"), row.get("CommandLine"))
            if value
        ]
        processes.append((row.get("ProcessId"), row.get("ParentProcessId"), texts))
    return processes


def _ps_processes():
    """(pid, parent pid, path texts) from ps, for hosts without /proc.

    macOS has no /proc, so the POSIX scan falls back to ps (#2395).
    """
    completed = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,command="],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "process scan failed")
    processes = []
    for line in completed.stdout.splitlines():
        fields = line.split(None, 2)
        if len(fields) < 3 or not fields[0].isdigit() or not fields[1].isdigit():
            continue
        processes.append((int(fields[0]), int(fields[1]), [fields[2]]))
    return processes


def _posix_paths(proc_root="/proc"):
    if os.path.isdir(proc_root):
        return _posix_processes(proc_root)
    return _ps_processes()


def process_paths():
    """(pid, parent pid, path texts) for every running process."""
    if os.name == "nt":
        return _windows_processes()
    return _posix_paths()


def _rmtree(path):
    def _retry(function, target, _error):
        mode = os.stat(target).st_mode
        extra = stat.S_IWUSR | stat.S_IRUSR
        if stat.S_ISDIR(mode):
            extra |= stat.S_IXUSR
        os.chmod(target, mode | extra)
        function(target)

    shutil.rmtree(path, onexc=_retry)


def cache_dirs(root):
    """Yield cache directories under root without descending into them."""
    for base, dirs, _files in os.walk(root):
        for name in list(dirs):
            if name in CACHE_DIRS:
                dirs.remove(name)
                yield Path(base, name)


def drop_caches(root):
    removed = []
    for path in cache_dirs(root):
        _rmtree(path)
        removed.append(path)
    return removed


def _safe_mtime(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _newest_mtime(root):
    newest = _safe_mtime(root)
    for base, _dirs, files in os.walk(root):
        for name in files:
            newest = max(newest, _safe_mtime(Path(base, name)))
    return newest


def _cache_path(path):
    return any(part in CACHE_DIRS for part in Path(path).parts)


def _dirty_paths(worktree):
    completed = subprocess.run(
        ["git", "-C", str(worktree), "status", "--porcelain", "-z"],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", "replace").strip()
        raise Refused(message or "git status failed")
    parts = completed.stdout.split(b"\0")
    paths = []
    index = 0
    while index < len(parts):
        entry = parts[index]
        index += 1
        if not entry:
            continue
        status = entry[:2]
        paths.append(entry[3:].decode("utf-8", "replace"))
        if b"R" in status or b"C" in status:
            index += 1
    return paths


def _git(repo, *args):
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        raise Refused(completed.stderr.strip() or "git " + " ".join(args) + " failed")
    return completed.stdout


def parse_worktrees(porcelain):
    """Parse `git worktree list --porcelain` into dicts."""
    entries = []
    current = None
    for line in porcelain.splitlines():
        key, _, value = line.partition(" ")
        if key == "worktree":
            current = {
                "path": value,
                "branch": None,
                "detached": False,
                "locked": False,
                "prunable": False,
            }
            entries.append(current)
        elif current is None:
            continue
        elif key == "branch":
            current["branch"] = value
        elif key in ("detached", "locked", "prunable"):
            current[key] = True
    return entries


def list_worktrees(repo=ROOT):
    return parse_worktrees(_git(repo, "worktree", "list", "--porcelain"))


def prune_worktree(path, repo=ROOT, processes=None, dry_run=False):
    """Remove one clean, idle linked worktree and return a report line."""
    target = Path(os.path.abspath(path))
    entries = list_worktrees(repo)
    match = next(
        (entry for entry in entries if _same_path(entry["path"], target)), None
    )
    if match is None:
        raise Refused(f"not a worktree of {repo}")
    if match is entries[0]:
        raise Refused("the main worktree")
    if match["locked"]:
        raise Refused("locked by git")
    if match["prunable"]:
        raise Refused("already prunable, git worktree prune reclaims it")
    if _inside(os.getcwd(), target):
        raise Refused("the current directory is inside it")
    if in_use(target, processes):
        raise Refused("a running process holds it")
    dirty = [path for path in _dirty_paths(target) if not _cache_path(path)]
    if dirty:
        raise Refused(f"{len(dirty)} uncommitted path(s), first {dirty[0]}")
    if dry_run:
        return f"would remove {target}"
    dropped = drop_caches(target)
    _git(repo, "worktree", "remove", match["path"])
    return f"removed {target} ({len(dropped)} cache dir(s) dropped)"


def campaign_index(out_dir):
    """The published campaign index in out_dir, or None before it exists."""
    for path in sorted(Path(out_dir).glob("campaign-*.json")):
        if CAMPAIGN_INDEX.match(path.name):
            return path
    return None


def prune_campaign(out_dir, older_than_days=0.0, processes=None, dry_run=False):
    """Delete runs/ under a finished campaign out dir and return a report line."""
    if not math.isfinite(older_than_days) or older_than_days < 0:
        raise Refused("older_than_days must be finite and nonnegative")
    target = Path(out_dir)
    if not target.is_dir():
        raise Refused("not a directory")
    index = campaign_index(target)
    if index is None:
        raise Refused("no campaign index yet")
    if in_use(target, processes):
        raise Refused("a running process holds it")
    runs = target / "runs"
    if not runs.is_dir():
        return f"{target}: no runs/ to prune"
    cutoff = time.time() - older_than_days * 86400.0
    index_mtime = _safe_mtime(index)
    removed = 0
    kept = 0
    failed = []
    for run in sorted(path for path in runs.iterdir() if path.is_dir()):
        newest = _newest_mtime(run)
        # A run newer than the index belongs to a re-run that has not
        # published its own index yet, so it is never pruned (#2232 review).
        if newest >= cutoff or newest > index_mtime:
            kept += 1
            continue
        if not dry_run:
            try:
                _rmtree(run)
            except OSError as exc:
                failed.append(f"{run.name}: {exc}")
                continue
        removed += 1
    if not dry_run:
        if not any(runs.iterdir()):
            runs.rmdir()
        drop_caches(target)
    verb = "would remove" if dry_run else "removed"
    if failed:
        raise Refused(
            f"{target}: {verb} {removed} run(s), kept {kept}, "
            f"{len(failed)} failed, first {failed[0]}"
        )
    return f"{target}: {verb} {removed} run(s), kept {kept} (index {index.name})"


def prune_caches(path, processes=None, dry_run=False):
    """Drop caches under one path and return a report line."""
    target = Path(path)
    if not target.exists():
        raise Refused("does not exist")
    if in_use(target, processes):
        raise Refused("a running process holds it")
    if dry_run:
        return f"would remove {sum(1 for _ in cache_dirs(target))} cache dir(s) under {target}"
    removed = drop_caches(target)
    return f"removed {len(removed)} cache dir(s) under {target}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prune finished worktrees, campaign runs and caches (#2232)."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("worktree", "remove linked worktrees that are clean and idle"),
        ("campaign", "delete runs/ under a campaign out dir with a published index"),
        ("caches", "drop __pycache__, .pytest_cache and .ruff_cache"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("paths", nargs="+", type=Path)
        command.add_argument(
            "--dry-run", action="store_true", help="report without deleting"
        )
        if name == "campaign":
            command.add_argument(
                "--older-than-days",
                type=float,
                default=0.0,
                help="remove runs whose newest file is older than this many days"
                " (default 0: every run)",
            )
    args = parser.parse_args(argv)
    try:
        processes = process_paths()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"ERROR: cannot inspect running processes: {exc}", file=sys.stderr)
        return 1
    failures = 0
    for path in args.paths:
        try:
            if args.command == "worktree":
                line = prune_worktree(path, processes=processes, dry_run=args.dry_run)
            elif args.command == "campaign":
                line = prune_campaign(
                    path,
                    older_than_days=args.older_than_days,
                    processes=processes,
                    dry_run=args.dry_run,
                )
            else:
                line = prune_caches(path, processes=processes, dry_run=args.dry_run)
        except Refused as exc:
            print(f"REFUSED {path}: {exc}")
            failures += 1
            continue
        except OSError as exc:
            print(f"FAILED {path}: {exc}")
            failures += 1
            continue
        print(line)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

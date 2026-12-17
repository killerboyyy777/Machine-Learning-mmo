"""Persistence and lineage store shared by the registry backends.

The in-process and Redis backends differ only in where agent rows live.
Everything they do to disk (the registry snapshot, lineage directories, the
reset ladder's file half) is the same policy, so it lives here once: a new
backend is an adapter over its row source, not a second copy of this code.
"""

import json
import os
import shutil
import threading
from pathlib import Path

from durable_state import fsync_dir, fsync_file


_WINDOWS_DEVICE_NAMES = frozenset(
    ["con", "prn", "aux", "nul"]
    # The console handles are devices too, and a directory named after one
    # cannot be created (#2144).
    + ["conin$", "conout$"]
    + [f"com{index}" for index in range(1, 10)]
    + [f"lpt{index}" for index in range(1, 10)]
    # Windows reserves the superscript 1-3 forms (COM\u00b9, LPT\u00b3, ...)
    # as devices too (#2029).
    + [f"com{suffix}" for suffix in "\u00b9\u00b2\u00b3"]
    + [f"lpt{suffix}" for suffix in "\u00b9\u00b2\u00b3"]
)

# One lineage directory holds temp siblings named after it
# (<id>.<pid>.<tid>.tmp), so a long id overruns the 255-unit Windows
# component limit even when the registry tree is shallow (#2029).
_MAX_AGENT_ID_LENGTH = 128


def _utf16_length(text):
    """Windows measures a name in UTF-16 code units, not code points.

    An astral character is one code point but two units, so a code-point
    count would let 128 emoji through as 256 units (#2029).
    """
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


# Characters Windows refuses in a file or directory name. A lineage
# directory is named after the id, so an id with one can never be written
# there (#1940).
_WINDOWS_INVALID_CHARS = frozenset('<>:"/\\|?*')

# Names the registry tree itself uses. An agent id that matches one would
# collide with the snapshot file or the lineage root (#1943).
_RESERVED_AGENT_IDS = frozenset(["registry.json", "lineages"])


def is_safe_agent_id(agent_id):
    """True when an id can be one directory name inside a registry tree.

    Windows also refuses its device names (with or without an extension),
    strips a trailing dot or space, rejects a set of punctuation and control
    characters, and caps a name's length, so those forms would crash a
    lineage write or alias another agent's directory (#1811, #1940, #2029).
    The tree's own names are reserved too (#1943).
    """
    if not isinstance(agent_id, str) or not agent_id:
        return False
    if _utf16_length(agent_id) > _MAX_AGENT_ID_LENGTH:
        return False
    if agent_id in (".", ".."):
        return False
    if any(char in _WINDOWS_INVALID_CHARS or ord(char) < 32 for char in agent_id):
        return False
    if agent_id != agent_id.rstrip(" ."):
        return False
    if agent_id.casefold() in _RESERVED_AGENT_IDS:
        return False
    base = agent_id.split(".")[0].rstrip(" ")
    return base.lower() not in _WINDOWS_DEVICE_NAMES


def case_variant_of(agent_id, known_ids):
    """The known id that differs from this one only by case, or None.

    NTFS and APFS fold case, so two such ids would share one lineage
    directory and overwrite each other; the registry refuses the second
    (#1941).
    """
    folded = agent_id.casefold()
    for other in known_ids:
        if other != agent_id and other.casefold() == folded:
            return other
    return None


def _tmp_beside(target):
    """A temp path unique to this writer: concurrent saves must not share one."""
    return target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def _replace_durable(tmp, path):
    """Flush the temp file's bytes, publish it, then flush the rename.

    A crash can make the rename durable while the data is not, and the
    registry snapshot is the only resume record (#2018). A failed write
    removes its temp file so a later read never finds a torn payload.
    """
    try:
        fsync_file(tmp)
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    fsync_dir(os.path.dirname(path) or ".")


def lineage_dir(base_dir, agent_id):
    """Resolve a lineage dir under base_dir, refusing ids that escape it."""
    if not is_safe_agent_id(agent_id):
        raise ValueError(f"agent_id {agent_id!r} is not a safe path component")
    root = Path(base_dir).resolve() / "lineages"
    target = (root / agent_id).resolve()
    if target == root or root not in target.parents:
        raise ValueError(f"agent_id {agent_id!r} escapes the lineage directory")
    return target


class RegistryStore:
    """Disk half of a registry backend: snapshot, lineages and reset files."""

    def __init__(self, base_dir, allow_external_checkpoints=False):
        self.base_dir = Path(base_dir)
        # Explicit opt-in for a deployment that keeps checkpoints outside the
        # registry root. Persisted rows get no such trust by themselves.
        self.allow_external_checkpoints = bool(allow_external_checkpoints)

    def _contained_checkpoint(self, checkpoint_path):
        """Resolve a checkpoint path, or None when it leaves the registry root.

        A lexical relative_to() check accepts "root/../victim", but the
        filesystem follows ".." and symlinks on use, so containment is decided
        on the resolved path (#1486).
        """
        if not checkpoint_path:
            return None
        try:
            root = self.base_dir.resolve()
            target = Path(checkpoint_path).resolve()
            target.relative_to(root)
        except (OSError, RuntimeError, ValueError):
            return None
        return target

    def contained_checkpoint(self, checkpoint_path):
        """Resolve a checkpoint path inside the registry root, or None.

        Every write path for a row's checkpoint asks this first: a corrupt
        or crafted persisted row must not reach a file outside the root.
        """
        if not checkpoint_path:
            return None
        if self.allow_external_checkpoints:
            return Path(checkpoint_path)
        return self._contained_checkpoint(checkpoint_path)

    def registry_path(self, path=None):
        return path or str(self.base_dir / "registry.json")

    def snapshot_readable(self, path=None):
        """False when a registry snapshot exists but cannot be trusted.

        Retention uses this: a corrupt snapshot means the live ids are
        unknown, so nothing may be treated as an orphan. A missing file is
        fine, a fresh dir has nothing to keep.
        """
        path = self.registry_path(path)
        if not os.path.exists(path):
            return True
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError, RecursionError):
            return False
        return isinstance(data, dict) and isinstance(data.get("agents"), list)

    def write_snapshot(self, snapshot, path=None):
        """Write the snapshot atomically: a crash never leaves a torn file.

        The directory is recreated first: a reset can delete the registry
        root, and teardown still has to save (and flush its metrics) after
        it (#1744)."""
        path = self.registry_path(path)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = _tmp_beside(Path(path))
        with open(tmp, "w") as f:
            json.dump(snapshot, f, indent=2)
        _replace_durable(tmp, path)

    def read_snapshot(self, path=None):
        """Return the persisted agent rows, or None after warning on a bad file."""
        path = self.registry_path(path)
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError, RecursionError) as e:
            print(
                f"Warning: {os.path.basename(path)} is unreadable ({e}); "
                "starting with an empty registry"
            )
            return None
        agents = data.get("agents", []) if isinstance(data, dict) else None
        if not isinstance(agents, list):
            print(
                f"Warning: {os.path.basename(path)} has an unexpected shape; "
                "starting with an empty registry"
            )
            return None
        return agents

    def lineage_dir(self, agent_id):
        return lineage_dir(self.base_dir, agent_id)

    def save_lineage(self, agent_id, goal=None, parent_id=None, checkpoint_path=None):
        """Write one lineage record: goal, parent link and checkpoint copy.

        Every file lands through a temp file and a rename, so a crash keeps
        the previous complete record instead of a torn one (#1810). A
        checkpoint that vanished since the row was read clears the stale
        copy instead of keeping it forever.
        """
        d = self.lineage_dir(agent_id)
        d.mkdir(parents=True, exist_ok=True)
        goal_tmp = _tmp_beside(d / "goal.json")
        with open(goal_tmp, "w", encoding="utf-8") as f:
            json.dump(goal or {}, f, indent=2)
        _replace_durable(goal_tmp, d / "goal.json")
        parent_tmp = _tmp_beside(d / "parent_id")
        # UTF-8 like goal.json; surrogateescape keeps a record written in
        # the old locale encoding byte-exact instead of corrupting it (#2030).
        with open(parent_tmp, "w", encoding="utf-8", errors="surrogateescape") as f:
            f.write(parent_id or "")
        _replace_durable(parent_tmp, d / "parent_id")
        ckpt = self._contained_checkpoint(checkpoint_path)
        if ckpt is None:
            return
        if not ckpt.is_file():
            try:
                os.remove(d / "ckpt")
            except OSError:
                # Locked or already gone: the next save retries the removal.
                pass
            return
        ckpt_tmp = _tmp_beside(d / "ckpt")
        try:
            shutil.copyfile(ckpt, ckpt_tmp)
            _replace_durable(ckpt_tmp, d / "ckpt")
        except OSError:
            try:
                os.remove(ckpt_tmp)
            except OSError:
                pass
            raise

    def load_lineage(self, agent_id):
        """Read back a lineage record, or None when there is none."""
        d = self.lineage_dir(agent_id)
        if not d.is_dir():
            return None
        try:
            with open(d / "goal.json", encoding="utf-8") as f:
                goal = json.load(f)
        except (OSError, ValueError, RecursionError):
            goal = {}
        try:
            with open(d / "parent_id", encoding="utf-8", errors="surrogateescape") as f:
                # Only a line ending is trimmed: a leading space is a legal
                # part of an agent id, and strip() would point the lineage
                # link at a different agent (#2155).
                parent_id = f.read().rstrip("\r\n") or None
        except OSError:
            parent_id = None
        ckpt = d / "ckpt"
        return {
            "goal": goal,
            "parent_id": parent_id,
            "ckpt": str(ckpt) if ckpt.is_file() else None,
        }

    def prune_lineages(self, known_ids):
        """Drop lineage dirs for ids no longer in the registry."""
        base = self.base_dir / "lineages"
        if not base.is_dir():
            return 0
        pruned = 0
        known = {str(agent_id).casefold() for agent_id in known_ids}
        for child in base.iterdir():
            # Compare folded: a re-registered variant writes the same
            # directory under its old on-disk case (#1941).
            if child.name.casefold() not in known:
                shutil.rmtree(child, ignore_errors=True)
                pruned += 1
        return pruned

    def lineage_sizes(self):
        """Bytes per lineage dir, checkpoint copies included."""
        base = self.base_dir / "lineages"
        sizes = {}
        if not base.is_dir():
            return sizes
        for child in base.iterdir():
            if not child.is_dir():
                continue
            total = 0
            for root, _dirs, files in os.walk(child):
                for name in files:
                    try:
                        total += os.path.getsize(os.path.join(root, name))
                    except OSError:
                        continue
            sizes[child.name] = total
        return sizes

    def remove_agent_checkpoint(self, checkpoint_path, keep_paths=()):
        """Delete a retired row's checkpoint and its per-agent dir.

        Only the file itself and a directory directly under the registry
        root go: a custom nested layout keeps its parents, and so does a
        dir another row still points into.
        """
        target = self._contained_checkpoint(checkpoint_path)
        if target is None:
            return 0
        removed = 0
        if target.is_file():
            try:
                os.remove(target)
                removed += 1
            except OSError:
                return removed
        root = self.base_dir.resolve()
        parent = target.parent
        if parent == root or parent.parent != root or not parent.is_dir():
            return removed
        keep = set()
        for path in keep_paths:
            try:
                keep.add(Path(path).resolve())
            except (OSError, RuntimeError):
                continue
        if any(path == parent or parent in path.parents for path in keep):
            return removed
        shutil.rmtree(parent, ignore_errors=True)
        return removed + 1

    def prune_orphan_agent_dirs(self, known_ids, keep_paths=()):
        """Delete per-agent dirs no row references that hold the default
        checkpoint.

        A custom layout is left alone: its name alone is not proof it is
        conductor state. Returns the number of dirs removed.
        """
        root = self.base_dir.resolve()
        known = {str(agent_id).casefold() for agent_id in known_ids}
        keep = set()
        for path in keep_paths:
            try:
                keep.add(Path(path).resolve())
            except (OSError, RuntimeError):
                continue
        removed = 0
        try:
            children = list(root.iterdir())
        except OSError:
            return 0
        for child in children:
            if not child.is_dir() or child.name.casefold() in known:
                continue
            if child.name.casefold() == "lineages":
                continue
            if not (child / "checkpoint.pt").is_file():
                continue
            resolved = child.resolve()
            if any(p == resolved or resolved in p.parents for p in keep):
                continue
            shutil.rmtree(child, ignore_errors=True)
            removed += 1
        return removed

    def remove_lineages(self):
        """Delete the lineage tree for a reset; returns the removed path."""
        lin = self.base_dir / "lineages"
        if lin.is_dir():
            shutil.rmtree(lin, ignore_errors=True)
            return str(lin)
        return None

    def clear_snapshot_parent_links(self):
        """Clear parent links in registry.json for a reset, keeping torn rows."""
        reg_path = self.base_dir / "registry.json"
        if not reg_path.is_file():
            return
        try:
            with open(reg_path, encoding="utf-8") as f:
                data = json.load(f)
            agents = data.get("agents", []) if isinstance(data, dict) else None
            if not isinstance(agents, list):
                print(
                    f"Warning: {reg_path.name} has an unexpected shape; "
                    "parent links not cleared"
                )
            else:
                for row in agents:
                    if not isinstance(row, dict):
                        print(
                            f"Warning: {reg_path.name}: skipping malformed "
                            "agent entry during reset"
                        )
                        continue
                    row["parent_id"] = None
                tmp = _tmp_beside(reg_path)
                with open(tmp, "w") as f:
                    json.dump(data, f, indent=2)
                _replace_durable(tmp, reg_path)
        except (OSError, ValueError, TypeError, RecursionError):
            pass

    def remove_checkpoint(self, checkpoint_path):
        """Delete a checkpoint owned by the registry; returns its path."""
        target = self._contained_checkpoint(checkpoint_path)
        if target is None or not target.is_file():
            return None
        os.remove(target)
        return checkpoint_path

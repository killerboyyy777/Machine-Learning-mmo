"""Persistence and lineage store shared by the registry backends.

The in-process and Redis backends differ only in where agent rows live.
Everything they do to disk (the registry snapshot, lineage directories, the
reset ladder's file half) is the same policy, so it lives here once: a new
backend is an adapter over its row source, not a second copy of this code.
"""

import json
import os
import shutil
from pathlib import Path


def is_safe_agent_id(agent_id):
    """True when an id is one path component that cannot escape a directory."""
    return (
        isinstance(agent_id, str)
        and bool(agent_id)
        and agent_id not in (".", "..")
        and not any(char in agent_id for char in ("/", "\\", ":", "\0"))
    )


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

    def write_snapshot(self, snapshot, path=None):
        """Write the snapshot atomically: a crash never leaves a torn file.

        The directory is recreated first: a reset can delete the registry
        root, and teardown still has to save (and flush its metrics) after
        it (#1744)."""
        path = self.registry_path(path)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            json.dump(snapshot, f, indent=2)
        os.replace(tmp, path)

    def read_snapshot(self, path=None):
        """Return the persisted agent rows, or None after warning on a bad file."""
        path = self.registry_path(path)
        if not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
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

        Overwrites in place, so each lineage holds the latest snapshot only.
        """
        d = self.lineage_dir(agent_id)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "goal.json", "w") as f:
            json.dump(goal or {}, f, indent=2)
        with open(d / "parent_id", "w") as f:
            f.write(parent_id or "")
        ckpt = self._contained_checkpoint(checkpoint_path)
        if ckpt is not None and ckpt.is_file():
            shutil.copyfile(ckpt, d / "ckpt")

    def load_lineage(self, agent_id):
        """Read back a lineage record, or None when there is none."""
        d = self.lineage_dir(agent_id)
        if not d.is_dir():
            return None
        try:
            with open(d / "goal.json", encoding="utf-8") as f:
                goal = json.load(f)
        except (OSError, ValueError):
            goal = {}
        try:
            with open(d / "parent_id") as f:
                parent_id = f.read().strip() or None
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
        for child in base.iterdir():
            if child.name not in known_ids:
                shutil.rmtree(child, ignore_errors=True)
                pruned += 1
        return pruned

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
                tmp = f"{reg_path}.tmp"
                with open(tmp, "w") as f:
                    json.dump(data, f, indent=2)
                os.replace(tmp, reg_path)
        except (OSError, ValueError, TypeError):
            pass

    def remove_checkpoint(self, checkpoint_path):
        """Delete a checkpoint owned by the registry; returns its path."""
        target = self._contained_checkpoint(checkpoint_path)
        if target is None or not target.is_file():
            return None
        os.remove(target)
        return checkpoint_path

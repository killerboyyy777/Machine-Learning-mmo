"""Shared-state registry backend backed by Redis.

The client is imported only inside :meth:`RedisRegistry.__init__`, and a
prebuilt client can be passed instead, so tests need neither the package nor
a server. Nothing imports this module unless the backend is selected.
"""

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from . import registry as _registry
from .registry import RESET_MODES, AgentEntry
from .registry_backend import REDIS_URL_ENV, RegistryBackend


def _text(value):
    """Decode redis-py byte replies; test doubles already return strings."""
    return value.decode("utf-8") if isinstance(value, bytes) else value


class _SharedEntry(AgentEntry):
    """Entry that mirrors in-place field writes back to Redis.

    The conductor stack sets `alive` and `agent_type` on entries it gets from
    the registry. Without this hook those writes would stay in one process
    and a shared registry would drift apart.
    """

    __slots__ = ("_backend",)
    _MIRRORED = frozenset(
        (
            "agent_type",
            "branch",
            "checkpoint_path",
            "goal",
            "character",
            "parent_id",
            "episodes",
            "total_reward",
            "last_active",
            "alive",
        )
    )

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        if name == "_backend":
            return
        backend = getattr(self, "_backend", None)
        if backend is not None and name in self._MIRRORED:
            backend._write_field(self.agent_id, name, value)


def _row(entry):
    data = entry.to_dict()
    data["created_at"] = entry.created_at
    data["last_active"] = entry.last_active
    return data


def _entry(row, backend=None):
    """Rebuild an entry from one stored row, skipping torn fields."""
    entry = _registry._entry_from_row(row, _SharedEntry)
    entry.created_at = row.get("created_at", entry.created_at)
    entry.last_active = row.get("last_active", entry.last_active)
    if backend is not None:
        entry._backend = backend
    return entry


def _safe_entry(row, backend=None):
    """Decode a row, or return None when an external writer tore its fields."""
    try:
        return _entry(row, backend)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _alive_rows(rows):
    """Count only rows with a boolean alive flag; a torn string is not alive."""
    return [
        row
        for row in rows.values()
        if isinstance(row, dict) and row.get("alive", True) is True
    ]


def _taken_characters(rows):
    """Ignore role values a writer tore, since they cannot name a role."""
    return {
        row["character"]
        for row in rows
        if isinstance(row.get("character"), str) and row["character"]
    }


class RedisRegistry(RegistryBackend):
    """Registry whose rows live in a Redis hash shared by conductors.

    Keys are namespaced by the resolved base directory so two runs with the
    same defaults do not share a population. Every read-modify-write is held
    under one Redis lock; that makes the cap and role pool atomic across
    processes. Disk files remain a per-process snapshot and lineage copy.
    """

    def __init__(self, base_dir, max_agents=50, url=None, client=None, prefix=None):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.max_agents = max_agents
        if client is None:
            import redis

            client = redis.Redis.from_url(
                url or os.environ.get(REDIS_URL_ENV) or "redis://localhost:6379/0"
            )
        self._client = client
        digest = hashlib.sha1(str(self.base_dir.resolve()).encode()).hexdigest()[:12]
        self.prefix = prefix or f"textmmo:registry:{digest}"
        self._agents_key = f"{self.prefix}:agents"
        self._order_key = f"{self.prefix}:order"
        self._lock_name = f"{self.prefix}:lock"

    def _lock(self):
        return self._client.lock(self._lock_name, timeout=10, blocking_timeout=10)

    def _rows(self):
        raw = self._client.hgetall(self._agents_key) or {}
        rows = {}
        for key, value in raw.items():
            try:
                rows[_text(key)] = json.loads(_text(value))
            except (TypeError, ValueError):
                continue
        return rows

    def _row_or_none(self, agent_id):
        raw = self._client.hget(self._agents_key, agent_id)
        if raw is None:
            return None
        try:
            return json.loads(_text(raw))
        except (TypeError, ValueError):
            return None

    def _put(self, agent_id, row):
        self._client.hset(self._agents_key, agent_id, json.dumps(row))

    def _write_field(self, agent_id, name, value):
        with self._lock():
            row = self._row_or_none(agent_id)
            if row is None:
                return
            key = "checkpoint" if name == "checkpoint_path" else name
            row[key] = value
            self._put(agent_id, row)

    def register(
        self,
        agent_id,
        agent_type,
        branch="experimental",
        checkpoint=None,
        goal=None,
        character=None,
        parent_id=None,
    ):
        if not _registry._is_safe_agent_id(agent_id):
            raise ValueError(f"agent_id {agent_id!r} is not a safe path component")
        with self._lock():
            rows = self._rows()
            if agent_id in rows:
                return _safe_entry(rows[agent_id], self)
            live = _alive_rows(rows)
            if len(live) >= self.max_agents:
                raise RuntimeError(f"Registry full ({self.max_agents} agents)")
            taken = _taken_characters(live)
            # A taken role is reassigned here, unlike the default backend:
            # two processes can claim the same free role before either row
            # lands, and the second claim must still get a distinct name.
            if character in taken:
                character = None
                for i in range(self.max_agents):
                    name = f"role_{i}"
                    if name not in taken:
                        character = name
                        break
            cp_dir = self.base_dir / agent_id
            cp_dir.mkdir(parents=True, exist_ok=True)
            cp = checkpoint or str(cp_dir / "checkpoint.pt")
            entry = AgentEntry(
                agent_id,
                agent_type,
                branch,
                cp,
                goal=goal,
                character=character,
                parent_id=parent_id,
            )
            data = _row(entry)
            self._put(agent_id, data)
            self._client.rpush(self._order_key, agent_id)
            return _entry(data, self)

    def alloc_character(self):
        with self._lock():
            rows = self._rows()
            taken = _taken_characters(_alive_rows(rows))
            for i in range(self.max_agents):
                name = f"role_{i}"
                if name not in taken:
                    return name
            return None

    def get(self, agent_id):
        return _safe_entry(self._row_or_none(agent_id), self)

    def alive_agents(self, agent_type=None, branch=None):
        agents = []
        for row in self._rows().values():
            entry = _safe_entry(row, self)
            if entry is None or not entry.alive:
                continue
            if agent_type and entry.agent_type != agent_type:
                continue
            if branch and entry.branch != branch:
                continue
            agents.append(entry)
        return agents

    def record_episode(self, agent_id, reward):
        with self._lock():
            row = self._row_or_none(agent_id)
            if row is None:
                return
            row["episodes"] = row.get("episodes", 0) + 1
            row["total_reward"] = row.get("total_reward", 0) + reward
            row["last_active"] = time.time()
            self._put(agent_id, row)

    def promote(self, agent_id):
        with self._lock():
            row = self._row_or_none(agent_id)
            if row is None or row.get("branch") != "experimental":
                return False
            row["branch"] = "stable"
            self._put(agent_id, row)
            return True

    def demote(self, agent_id):
        with self._lock():
            row = self._row_or_none(agent_id)
            if row is None or row.get("branch") != "stable":
                return False
            row["branch"] = "experimental"
            self._put(agent_id, row)
            return True

    def remove(self, agent_id):
        with self._lock():
            row = self._row_or_none(agent_id)
            if row is None:
                return None
            self._client.hdel(self._agents_key, agent_id)
            self._client.lrem(self._order_key, 1, agent_id)
            entry = _safe_entry(row)
            if entry is not None:
                entry.alive = False
            return entry

    def mark_dead(self, agent_id):
        with self._lock():
            row = self._row_or_none(agent_id)
            if row is None:
                return None
            row["alive"] = False
            self._put(agent_id, row)
            return _safe_entry(row, self)

    def snapshot(self):
        rows = self._rows()
        ids = [_text(value) for value in self._client.lrange(self._order_key, 0, -1)]
        ids.extend(agent_id for agent_id in rows if agent_id not in ids)
        agents = []
        for agent_id in ids:
            if agent_id in rows:
                entry = _safe_entry(rows[agent_id])
                if entry is not None:
                    agents.append(entry.to_dict())
        return {
            "total": len(agents),
            "alive": sum(1 for agent in agents if agent["alive"]),
            "agents": agents,
        }

    def save(self, path=None):
        with self._lock():
            path = path or str(self.base_dir / "registry.json")
            data = self.snapshot()
            tmp = f"{path}.tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, path)
            for row in self._rows().values():
                entry = _safe_entry(row)
                if entry is not None:
                    self.save_lineage(entry.agent_id)
            self.prune_lineages()

    def load(self, path=None):
        path = path or str(self.base_dir / "registry.json")
        if not os.path.exists(path):
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            print(
                f"Warning: {os.path.basename(path)} is unreadable ({e}); "
                "starting with an empty registry"
            )
            return
        agents = data.get("agents", []) if isinstance(data, dict) else None
        if not isinstance(agents, list):
            print(
                f"Warning: {os.path.basename(path)} has an unexpected shape; "
                "starting with an empty registry"
            )
            return
        with self._lock():
            rows = self._rows()
            for row in agents:
                try:
                    entry = _entry(row)
                except (AttributeError, KeyError, TypeError, ValueError) as e:
                    print(
                        f"Warning: {os.path.basename(path)}: skipping malformed "
                        f"agent entry ({e})"
                    )
                    continue
                agent_id = entry.agent_id
                if agent_id in rows:
                    continue
                self._put(agent_id, _row(entry))
                self._client.rpush(self._order_key, agent_id)

    def lineage_dir(self, agent_id):
        return _registry._lineage_dir(self.base_dir, agent_id)

    def save_lineage(self, agent_id):
        entry = _safe_entry(self._row_or_none(agent_id))
        if entry is None:
            return False
        d = self.lineage_dir(agent_id)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "goal.json", "w") as f:
            json.dump(entry.goal or {}, f, indent=2)
        with open(d / "parent_id", "w") as f:
            f.write(entry.parent_id or "")
        checkpoint = entry.checkpoint_path
        if checkpoint and os.path.isfile(checkpoint):
            shutil.copyfile(checkpoint, d / "ckpt")
        return True

    def load_lineage(self, agent_id):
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

    def prune_lineages(self):
        base = self.base_dir / "lineages"
        if not base.is_dir():
            return 0
        known = set(self._rows())
        pruned = 0
        for child in base.iterdir():
            if child.name not in known:
                shutil.rmtree(child, ignore_errors=True)
                pruned += 1
        return pruned

    def reset_state(self, mode="none"):
        if mode not in RESET_MODES:
            raise ValueError(f"unknown reset mode {mode!r} (want one of {RESET_MODES})")
        removed = []
        with self._lock():
            if mode == "none":
                return removed
            if mode == "all":
                self._client.delete(self._agents_key)
                self._client.delete(self._order_key)
                shutil.rmtree(self.base_dir, ignore_errors=True)
                removed.append(str(self.base_dir))
                return removed
            lin = self.base_dir / "lineages"
            if lin.is_dir():
                shutil.rmtree(lin, ignore_errors=True)
                removed.append(str(lin))
            rows = self._rows()
            for agent_id, row in rows.items():
                entry = _safe_entry(row)
                if entry is None or entry.parent_id is None:
                    continue
                row["parent_id"] = None
                self._put(agent_id, row)
            reg_path = self.base_dir / "registry.json"
            if reg_path.is_file():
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
            if mode == "cell":
                for row in rows.values():
                    entry = _safe_entry(row)
                    if entry is None:
                        continue
                    checkpoint = entry.checkpoint_path
                    if not checkpoint or not os.path.isfile(checkpoint):
                        continue
                    try:
                        Path(checkpoint).relative_to(self.base_dir)
                    except ValueError:
                        continue
                    os.remove(checkpoint)
                    removed.append(checkpoint)
        return removed

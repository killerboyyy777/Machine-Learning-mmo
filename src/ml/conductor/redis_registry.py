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

from .registry import RESET_MODES, AgentEntry, _is_number
from .registry_backend import RegistryBackend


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
    entry = _SharedEntry(
        row["agent_id"],
        row["agent_type"],
        row.get("branch", "experimental"),
        row.get("checkpoint", ""),
        goal=row.get("goal"),
        character=row.get("character"),
        parent_id=row.get("parent_id"),
    )
    entry.created_at = row.get("created_at", entry.created_at)
    entry.last_active = row.get("last_active", entry.last_active)
    entry.episodes = row.get("episodes", 0)
    total = row.get("total_reward")
    if total is None:
        total = row.get("mean_reward", 0) * entry.episodes
    entry.total_reward = total
    entry.alive = row.get("alive", True)
    if backend is not None:
        entry._backend = backend
    return entry


def _valid_row(row):
    """Apply the same field checks as Registry.load to one snapshot row."""
    if not isinstance(row, dict):
        return False
    if not isinstance(row.get("agent_id"), str):
        return False
    if not isinstance(row.get("agent_type"), str):
        return False
    if not isinstance(row.get("branch", "experimental"), str):
        return False
    for name in ("character", "parent_id"):
        value = row.get(name)
        if value is not None and not isinstance(value, str):
            return False
    if row.get("goal") is not None and not isinstance(row["goal"], dict):
        return False
    if not _is_number(row.get("episodes", 0)):
        return False
    if "total_reward" in row:
        return _is_number(row["total_reward"])
    return _is_number(row.get("mean_reward", 0))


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
                url or os.environ.get("TEXTMMO_REDIS_URL") or "redis://localhost:6379/0"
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
        with self._lock():
            rows = self._rows()
            if agent_id in rows:
                return _entry(rows[agent_id], self)
            alive = sum(1 for row in rows.values() if row.get("alive", True))
            if alive >= self.max_agents:
                raise RuntimeError(f"Registry full ({self.max_agents} agents)")
            taken = {
                row.get("character")
                for row in rows.values()
                if row.get("alive", True) and row.get("character")
            }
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
            taken = {
                row.get("character")
                for row in rows.values()
                if row.get("alive", True) and row.get("character")
            }
            for i in range(self.max_agents):
                name = f"role_{i}"
                if name not in taken:
                    return name
            return None

    def get(self, agent_id):
        row = self._row_or_none(agent_id)
        if row is None:
            return None
        try:
            return _entry(row, self)
        except (KeyError, TypeError, ValueError):
            return None

    def alive_agents(self, agent_type=None, branch=None):
        agents = []
        for row in self._rows().values():
            if not row.get("alive", True):
                continue
            if agent_type and row.get("agent_type") != agent_type:
                continue
            if branch and row.get("branch") != branch:
                continue
            agents.append(_entry(row, self))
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
            entry = _entry(row)
            entry.alive = False
            return entry

    def mark_dead(self, agent_id):
        with self._lock():
            row = self._row_or_none(agent_id)
            if row is None:
                return None
            row["alive"] = False
            self._put(agent_id, row)
            return _entry(row, self)

    def snapshot(self):
        rows = self._rows()
        ids = [_text(value) for value in self._client.lrange(self._order_key, 0, -1)]
        ids.extend(agent_id for agent_id in rows if agent_id not in ids)
        agents = []
        for agent_id in ids:
            if agent_id in rows:
                agents.append(_entry(rows[agent_id]).to_dict())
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
                self.save_lineage(row["agent_id"])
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
                if not _valid_row(row):
                    print(
                        f"Warning: {os.path.basename(path)}: skipping malformed "
                        "agent entry"
                    )
                    continue
                agent_id = row["agent_id"]
                if agent_id in rows:
                    continue
                self._put(agent_id, _row(_entry(row)))
                self._client.rpush(self._order_key, agent_id)

    def lineage_dir(self, agent_id):
        return self.base_dir / "lineages" / agent_id

    def save_lineage(self, agent_id):
        row = self._row_or_none(agent_id)
        if row is None:
            return False
        d = self.lineage_dir(agent_id)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "goal.json", "w") as f:
            json.dump(row.get("goal") or {}, f, indent=2)
        with open(d / "parent_id", "w") as f:
            f.write(row.get("parent_id") or "")
        checkpoint = row.get("checkpoint")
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
                if row.get("parent_id") is not None:
                    row["parent_id"] = None
                    self._put(agent_id, row)
            reg_path = self.base_dir / "registry.json"
            if reg_path.is_file():
                try:
                    with open(reg_path, encoding="utf-8") as f:
                        data = json.load(f)
                    for row in data.get("agents", []):
                        row["parent_id"] = None
                    tmp = f"{reg_path}.tmp"
                    with open(tmp, "w") as f:
                        json.dump(data, f, indent=2)
                    os.replace(tmp, reg_path)
                except (OSError, ValueError):
                    pass
            if mode == "cell":
                for row in rows.values():
                    checkpoint = row.get("checkpoint")
                    if not checkpoint or not os.path.isfile(checkpoint):
                        continue
                    try:
                        Path(checkpoint).relative_to(self.base_dir)
                    except ValueError:
                        continue
                    os.remove(checkpoint)
                    removed.append(checkpoint)
        return removed

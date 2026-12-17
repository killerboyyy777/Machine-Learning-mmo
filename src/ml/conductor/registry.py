"""Agent registry: tracks linear/torch agents with stable/experimental branches.

Each agent type (linear, torch) has two branches:
  - stable: the last known-good checkpoint (used for production runs)
  - experimental: the current training branch (evaluated via holdouts)

Holdout episodes alternate between branches to score which is better.
When experimental outperforms stable over a window, it gets promoted.
"""

import math
import os
import shutil
import threading
import time
from collections import deque
from pathlib import Path

from .registry_backend import RegistryBackend
from .registry_store import RegistryStore, case_variant_of, is_safe_agent_id
from .retention import KEEP_FINISHED, MAX_LINEAGE_BYTES

# Reset ladder for the resume CLI (#290, slice 6/6): increasing wipe
# scope over the registry tree, applied before load. Modes after `none`
# are cumulative: lineage forgets ancestry, cell additionally forgets
# learned weights (agents restart fresh), all wipes the whole tree.
# Metrics live outside the registry tree; the caller clears them on all.
RESET_MODES = ("none", "lineage", "cell", "all")

# The run's in-memory history and lineage views are rings and its dead rows
# are retired past the same cap, so a long soak cannot pin every id it has
# ever seen (#759, #1358).
REGISTRY_HISTORY_CAP = 512


def _is_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _bounded_nesting(value, limit=64):
    """False when a JSON value nests deeper than limit.

    A goal is a flat {axis: weight} object. A crafted, deeply nested one
    still loads but cannot be re-serialized, which would wedge every later
    save (#1939).
    """
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > limit:
            return False
        if isinstance(item, dict):
            stack.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            stack.extend((child, depth + 1) for child in item)
    return True


def _accumulate_reward(total, value):
    """Add one episode reward, ignoring values the accumulator cannot keep.

    Rewards are environment output: inf, nan or an overflowing sum would be
    persisted as a non-standard JSON token, and the next load drops the
    whole row (#1809).
    """
    try:
        reward = float(value)
    except (TypeError, ValueError, OverflowError):
        return total
    if not math.isfinite(reward):
        return total
    base = total if _is_number(total) else 0.0
    candidate = base + reward
    return candidate if math.isfinite(candidate) else base


class AgentEntry:
    """One agent in the registry, as a read-only value.

    Backends change rows through their RegistryBackend transitions; a caller
    that holds an entry never writes it. ``_apply`` is the backends' internal
    hook for that, not part of the interface.
    """

    __slots__ = (
        "agent_id",
        "agent_type",
        "alive",
        "branch",
        "character",
        "checkpoint_path",
        "created_at",
        "episodes",
        "goal",
        "last_active",
        "parent_id",
        "total_reward",
    )

    def __init__(
        self,
        agent_id,
        agent_type,
        branch,
        checkpoint_path,
        goal=None,
        character=None,
        parent_id=None,
    ):
        object.__setattr__(self, "agent_id", agent_id)
        object.__setattr__(self, "agent_type", agent_type)  # "linear" or "torch"
        object.__setattr__(self, "branch", branch)  # "stable" or "experimental"
        object.__setattr__(self, "checkpoint_path", checkpoint_path)
        # Inheritable goal weights (#162 Phase 1): {w_axis: float} simplex,
        # sampled/mutated at spawn, persisted below, logged per episode.
        object.__setattr__(self, "goal", dict(goal) if goal else None)
        # Stable role name (#291, slice 2/6): the server-side character
        # this incarnation plays as. Incarnation ids stay unique per
        # spawn (collision-proof since #277); the character name is what
        # persists across deaths so server scores/XP keep continuity.
        object.__setattr__(self, "character", character)
        # Lineage parent (#293, slice 4/6): agent_id this entry mutated from,
        # None for fresh Dirichlet samples. Persisted per lineage on disk.
        object.__setattr__(self, "parent_id", parent_id)
        object.__setattr__(self, "created_at", time.time())
        object.__setattr__(self, "episodes", 0)
        object.__setattr__(self, "total_reward", 0.0)
        object.__setattr__(self, "last_active", time.time())
        object.__setattr__(self, "alive", True)

    def __setattr__(self, name, value):
        raise AttributeError(
            f"AgentEntry is read-only; {name!r} changes through a "
            "RegistryBackend transition"
        )

    def __delattr__(self, name):
        raise AttributeError(
            f"AgentEntry is read-only; {name!r} changes through a "
            "RegistryBackend transition"
        )

    def _apply(self, **changes):
        """Backend-internal transition; callers use RegistryBackend methods."""
        for name, value in changes.items():
            object.__setattr__(self, name, value)
        return self

    @property
    def mean_reward(self):
        return self.total_reward / max(1, self.episodes)

    def to_dict(self):
        return {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "branch": self.branch,
            "checkpoint": self.checkpoint_path,
            "episodes": self.episodes,
            "mean_reward": round(self.mean_reward, 4),
            # Full-precision accumulator: load() prefers this over
            # reconstructing from the rounded mean (see #46).
            "total_reward": self.total_reward,
            "alive": self.alive,
            "goal": dict(self.goal) if self.goal else None,
            "character": self.character,
            "parent_id": self.parent_id,
            # Incarnation identity: a reused id compares it to tell a fresh
            # agent from the row a resumed run counted (#2053).
            "created_at": self.created_at,
        }


def _entry_from_row(row, entry_cls=AgentEntry):
    """Rebuild an entry from one persisted row, raising on torn fields.

    Both registry backends decode rows through this function so their field
    checks cannot drift. Callers catch the errors and skip the row. Alive
    must be a real boolean: the string "false" is truthy in Python, so
    coercing it would resurrect a dead agent after a restart (#1263).
    """
    agent_id = row["agent_id"]
    agent_type = row["agent_type"]
    branch = row.get("branch", "experimental")
    checkpoint = row.get("checkpoint", "")
    character = row.get("character")
    parent_id = row.get("parent_id")
    goal = row.get("goal")
    if not is_safe_agent_id(agent_id):
        raise TypeError("agent_id must be a single safe path component")
    if not isinstance(agent_type, str):
        raise TypeError("agent_type must be a string")
    if not isinstance(branch, str):
        raise TypeError("branch must be a string")
    # Null means a spawn with no saved weights yet. Lineage saves pass any
    # other value to os.path.isfile, so a non-string would raise there (#1265).
    if checkpoint is not None and not isinstance(checkpoint, str):
        raise TypeError("checkpoint must be a string or null")
    for name, value in (("character", character), ("parent_id", parent_id)):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name} must be a string or null")
    if goal is not None and not isinstance(goal, dict):
        raise TypeError("goal must be an object or null")
    if goal is not None and not _bounded_nesting(goal):
        raise TypeError("goal is nested too deeply")
    episodes = row.get("episodes", 0)
    if not _is_number(episodes):
        raise TypeError("episodes must be a number")
    alive = row.get("alive", True)
    if not isinstance(alive, bool):
        raise TypeError("alive must be a boolean")
    if "total_reward" in row:
        total_reward = row["total_reward"]
        if not _is_number(total_reward):
            raise TypeError("total_reward must be a number")
    else:
        # Pre-#46 snapshots only stored the rounded mean.
        mean_reward = row.get("mean_reward", 0)
        if not _is_number(mean_reward):
            raise TypeError("mean_reward must be a number")
        total_reward = mean_reward * episodes
        if not _is_number(total_reward):
            # A huge mean times the episode count overflows to inf, which
            # saves as the non-standard token Infinity and drops the whole
            # row on the next load (#1975). Reject it here instead.
            raise ValueError("total_reward overflow from mean_reward * episodes")
    entry = entry_cls(
        agent_id,
        agent_type,
        branch,
        checkpoint,
        goal=goal,
        character=character,
        parent_id=parent_id,
    )
    entry._apply(episodes=episodes, total_reward=total_reward, alive=alive)
    # Incarnation identity must survive a restart: a resumed soak compares
    # it to tell a reused id from the row it counted (#2053).
    created_at = row.get("created_at")
    if created_at is not None:
        if not _is_number(created_at):
            raise TypeError("created_at must be a number")
        entry._apply(created_at=created_at)
    return entry


def _drop_escaping_checkpoint(store, entry, label):
    """Null a loaded checkpoint path that leaves the registry root.

    Checkpoint paths are persisted state: a corrupt or crafted row must not
    steer a later write (PBT copy, per-episode save) outside the root. An
    in-process register with an explicit path stays trusted; only what was
    decoded from disk is checked (#1742).
    """
    path = entry.checkpoint_path
    if not path or store.contained_checkpoint(path) is not None:
        return entry
    print(
        f"Warning: {label}: checkpoint for {entry.agent_id} is outside the "
        "registry root; dropping it"
    )
    entry._apply(checkpoint_path=None)
    return entry


class Registry(RegistryBackend):
    """Central registry for all conductor-managed agents.

    This is the default backend. State stays in one process and persists to
    one JSON file. The conductor stack only depends on the backend contract.
    """

    def __init__(self, base_dir, max_agents=50, allow_external_checkpoints=False):
        self.base_dir = Path(base_dir)
        self.max_agents = max_agents
        self._store = RegistryStore(
            self.base_dir, allow_external_checkpoints=allow_external_checkpoints
        )
        self._agents = {}  # agent_id -> AgentEntry
        self._history = deque(maxlen=REGISTRY_HISTORY_CAP)
        self._lineages = deque(maxlen=REGISTRY_HISTORY_CAP)
        self._lock = threading.RLock()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _retire_history(self):
        """Drop the oldest dead rows once the table outgrows the history cap.

        Churn spawns forever, so without this every corpse stays in memory
        and in the shutdown lineage copy. Live entries are never dropped:
        the cap bounds history, not the population. Caller holds the lock.
        """
        overflow = len(self._agents) - REGISTRY_HISTORY_CAP
        if overflow <= 0:
            return
        for agent_id in list(self._agents):
            if overflow <= 0:
                break
            if self._agents[agent_id].alive:
                continue
            del self._agents[agent_id]
            overflow -= 1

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
        """Register a new agent. Returns the AgentEntry."""
        if not is_safe_agent_id(agent_id):
            raise ValueError(f"agent_id {agent_id!r} is not a safe path component")
        with self._lock:
            if agent_id in self._agents:
                return self._agents[agent_id]
            variant = case_variant_of(agent_id, self._agents)
            if variant is not None:
                raise ValueError(
                    f"agent_id {agent_id!r} differs only by case from {variant!r}"
                )
            # Cap counts LIVE agents only: churn-killed entries stay in the
            # dict as history, so counting corpses would wedge long runs
            # (no arrivals ever again once max_agents have died).
            alive = sum(1 for a in self._agents.values() if a.alive)
            if alive >= self.max_agents:
                raise RuntimeError(f"Registry full ({self.max_agents} agents)")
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
            self._agents[agent_id] = entry
            self._history.append(agent_id)
            self._retire_history()
            return entry

    def alloc_character(self):
        """Claim the smallest free stable role name (role_0, role_1, ...).

        A name is free when no ALIVE entry holds it; dead entries keep
        their history rows but release the name, so the next incarnation
        respawns as the same server-side character (#291). Returns None
        when the pool (sized by max_agents) is full -- callers fall back
        to the incarnation id as the login name."""
        with self._lock:
            taken = {
                a.character for a in self._agents.values() if a.alive and a.character
            }
            for i in range(self.max_agents):
                name = f"role_{i}"
                if name not in taken:
                    return name
            return None

    def get(self, agent_id):
        with self._lock:
            return self._agents.get(agent_id)

    def alive_agents(self, agent_type=None, branch=None):
        with self._lock:
            agents = [a for a in self._agents.values() if a.alive]
            if agent_type:
                agents = [a for a in agents if a.agent_type == agent_type]
            if branch:
                agents = [a for a in agents if a.branch == branch]
            return list(agents)

    def record_episode(self, agent_id, reward):
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry:
                entry._apply(
                    episodes=entry.episodes + 1,
                    total_reward=_accumulate_reward(entry.total_reward, reward),
                    last_active=time.time(),
                )

    def promote(self, agent_id):
        """Promote experimental -> stable."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry and entry.branch == "experimental":
                entry._apply(branch="stable")
                return True
            return False

    def demote(self, agent_id):
        """Demote stable -> experimental."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry and entry.branch == "stable":
                entry._apply(branch="experimental")
                return True
            return False

    def set_agent_type(self, agent_id, agent_type):
        """Record the type of the slot an entry actually runs under."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry is None:
                return None
            return entry._apply(agent_type=agent_type)

    def remove(self, agent_id):
        with self._lock:
            entry = self._agents.pop(agent_id, None)
            if entry:
                entry._apply(alive=False)
                return entry
            return None

    def mark_dead(self, agent_id):
        """Kill an entry that will never run (failed starts, #230)."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry:
                entry._apply(alive=False)
                self._retire_history()
            return entry

    def snapshot(self):
        """Return a JSON-serializable snapshot of the registry."""
        with self._lock:
            return {
                "total": len(self._agents),
                "alive": sum(1 for a in self._agents.values() if a.alive),
                "agents": [a.to_dict() for a in self._agents.values()],
            }

    def save(self, path=None):
        path = self._store.registry_path(path)
        with self._lock:
            data = self.snapshot()
        self._store.write_snapshot(data, path)
        with self._lock:
            for aid in self._agents:
                self.save_lineage(aid)
            self.prune_lineages()

    def save_snapshot(self):
        """Write registry.json only; lineage copies stay in save()."""
        with self._lock:
            data = self.snapshot()
        self._store.write_snapshot(data)

    def lineage_dir(self, agent_id):
        """On-disk lineage record for one agent."""
        return self._store.lineage_dir(agent_id)

    def save_lineage(self, agent_id):
        """Persist one agent's lineage: goal weights, parent link, and a
        copy of the current checkpoint file (when one exists yet -- fresh
        spawns have none until their first save).

        Overwrites in place, so each lineage holds the LATEST snapshot
        only: the disk guard against unbounded ckpt growth. Returns True
        on success, False for unknown ids."""
        with self._lock:
            entry = self._agents.get(agent_id)
            if entry is None:
                return False
            goal = dict(entry.goal) if entry.goal else {}
            parent_id = entry.parent_id
            checkpoint_path = entry.checkpoint_path
        self._store.save_lineage(agent_id, goal, parent_id, checkpoint_path)
        self._lineages.append(agent_id)
        return True

    def load_lineage(self, agent_id):
        """Read back a lineage record. Returns None for unknown ids."""
        return self._store.load_lineage(agent_id)

    def prune_lineages(self):
        """Drop lineage dirs for ids no longer in the registry (removed
        entries must not pin disk forever). Returns the pruned count."""
        with self._lock:
            known = set(self._agents)
        return self._store.prune_lineages(known)

    def _retire_finished(self, keep):
        """Pop the oldest dead rows past keep; returns the removed entries.

        Caller holds the lock. Alive rows are resume state and never go.
        """
        dead = [aid for aid, entry in self._agents.items() if not entry.alive]
        excess = len(dead) - max(0, keep)
        if excess <= 0:
            return []
        return [self._agents.pop(aid) for aid in dead[:excess]]

    def retain_finished(self, keep=KEEP_FINISHED, max_bytes=MAX_LINEAGE_BYTES):
        """Prune history-only state left by finished runs (#2242).

        Live rows, their lineages and their checkpoints always stay: they
        are what a resume restarts. The oldest dead rows past `keep` go,
        then more while the lineage tree exceeds `max_bytes`. The caller
        holds the base-dir run lock, so no live process is writing here.
        """
        if not self._store.snapshot_readable():
            # Without a trustworthy row table, every lineage looks like an
            # orphan: keep them all until the snapshot can be read.
            return {
                "rows": 0,
                "lineages": 0,
                "checkpoints": 0,
                "orphans": 0,
                "skipped": "registry.json unreadable",
            }
        retired = []
        with self._lock:
            retired.extend(self._retire_finished(keep))
            sizes = {
                name.casefold(): size
                for name, size in self._store.lineage_sizes().items()
            }
            total = sum(sizes.values())
            while total > max_bytes:
                dead = [entry for entry in self._agents.values() if not entry.alive]
                if not dead:
                    break
                entry = self._agents.pop(dead[0].agent_id)
                retired.append(entry)
                total -= sizes.pop(entry.agent_id.casefold(), 0)
            snapshot = self.snapshot() if retired else None
            known = set(self._agents)
            kept = set()
            for entry in self._agents.values():
                if entry.checkpoint_path:
                    try:
                        kept.add(Path(entry.checkpoint_path).resolve())
                    except (OSError, RuntimeError):
                        continue
        if snapshot is not None:
            self._store.write_snapshot(snapshot)
        checkpoints = 0
        for entry in retired:
            path = entry.checkpoint_path
            if path:
                try:
                    if Path(path).resolve() in kept:
                        continue
                except (OSError, RuntimeError):
                    pass
            checkpoints += self._store.remove_agent_checkpoint(path, kept)
        lineages = self._store.prune_lineages(known)
        orphans = self._store.prune_orphan_agent_dirs(known, kept)
        return {
            "rows": len(retired),
            "lineages": lineages,
            "checkpoints": checkpoints,
            "orphans": orphans,
        }

    def reset_state(self, mode="none"):
        """Wipe persisted state per the reset ladder. Returns the list of
        removed paths (for logging). Unknown modes fail fast."""
        if mode not in RESET_MODES:
            raise ValueError(f"unknown reset mode {mode!r} (want one of {RESET_MODES})")
        removed = []
        with self._lock:
            if mode == "none":
                return removed
            if mode == "all":
                shutil.rmtree(self.base_dir, ignore_errors=True)
                removed.append(str(self.base_dir))
                self._agents.clear()
                return removed
            lin = self._store.remove_lineages()
            if lin:
                removed.append(lin)
            for entry in self._agents.values():
                entry._apply(parent_id=None)
            self._store.clear_snapshot_parent_links()
            if mode == "cell":
                for entry in self._agents.values():
                    cp = self._store.remove_checkpoint(entry.checkpoint_path)
                    if cp:
                        removed.append(cp)
                # A --no-resume start never loaded the snapshot, but the
                # ladder promises to forget learned weights: also remove the
                # checkpoints the persisted rows still reference (#1827).
                for row in self._store.read_snapshot() or []:
                    if not isinstance(row, dict):
                        continue
                    checkpoint = row.get("checkpoint")
                    if not isinstance(checkpoint, str):
                        continue
                    cp = self._store.remove_checkpoint(checkpoint)
                    if cp:
                        removed.append(cp)
        return removed

    def load(self, path=None):
        path = self._store.registry_path(path)
        agents = self._store.read_snapshot(path)
        if agents is None:
            return
        with self._lock:
            for a in agents:
                try:
                    entry = _entry_from_row(a)
                except (AttributeError, KeyError, TypeError, ValueError) as e:
                    # One torn row must not keep the rest of the population
                    # (or the whole run) from starting.
                    print(
                        f"Warning: {os.path.basename(path)}: skipping malformed "
                        f"agent entry ({e})"
                    )
                    continue
                entry = _drop_escaping_checkpoint(
                    self._store, entry, os.path.basename(path)
                )
                variant = case_variant_of(entry.agent_id, self._agents)
                if variant is not None:
                    print(
                        f"Warning: {os.path.basename(path)}: skipping agent "
                        f"{entry.agent_id!r}, which differs only by case from "
                        f"{variant!r}"
                    )
                    continue
                self._agents[entry.agent_id] = entry
            self._retire_history()

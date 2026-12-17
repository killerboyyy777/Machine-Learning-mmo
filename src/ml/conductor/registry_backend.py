"""Registry backend contract and selection.

The conductor stack talks to one registry object. A backend is that object.
The in-process :class:`~ml.conductor.registry.Registry` is the default, and a
shared backend can replace it without changing orchestration code. Selection
happens once at construction, from an injected object or two environment
variables, so no default path imports an optional client.
"""

import os
from abc import ABC, abstractmethod
from pathlib import Path

from .retention import KEEP_FINISHED, MAX_LINEAGE_BYTES

BACKEND_ENV = "TEXTMMO_REGISTRY_BACKEND"
REDIS_URL_ENV = "TEXTMMO_REDIS_URL"
MEMORY_BACKENDS = ("", "memory", "inprocess", "in-process")


class RegistryBusy(RuntimeError):
    """A shared backend's lock is held by a peer, so retry on the next tick.

    RuntimeError on purpose: churn and the startup wave already treat a full
    registry as transient, and lock contention is the same "try later".
    redis-py's LockError is a ValueError, which those guards would miss
    (#2014).
    """


class RegistryBackend(ABC):
    """Surface the conductor stack needs from an agent registry.

    Entries returned by :meth:`get` and :meth:`alive_agents` are read-only
    values. Every state change goes through a method here, so each backend
    owns where and how the change lands instead of callers writing fields.
    Implementations own the agent rows, the cap and role allocation, and the
    persistence hooks used at startup and shutdown. `max_agents` is an
    integer attribute; the concrete backends set it in their constructors.
    """

    max_agents = 0

    @abstractmethod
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
        """Add an agent or return the existing row."""

    @abstractmethod
    def alloc_character(self):
        """Claim a free role name, or None when the pool is full."""

    @abstractmethod
    def get(self, agent_id):
        """Return the entry for one id, or None."""

    @abstractmethod
    def alive_agents(self, agent_type=None, branch=None):
        """Return live entries, optionally filtered by type and branch."""

    @abstractmethod
    def record_episode(self, agent_id, reward):
        """Charge one episode to an agent."""

    @abstractmethod
    def promote(self, agent_id):
        """Move an experimental entry to stable."""

    @abstractmethod
    def demote(self, agent_id):
        """Move a stable entry to experimental."""

    @abstractmethod
    def set_agent_type(self, agent_id, agent_type):
        """Record the type of the slot an entry runs under.

        Returns the updated entry, or None for an unknown id.
        """

    @abstractmethod
    def remove(self, agent_id):
        """Drop an entry and return it, or None."""

    @abstractmethod
    def mark_dead(self, agent_id):
        """Mark an entry dead; past the history cap its row may be retired."""

    @abstractmethod
    def snapshot(self):
        """Return a JSON-serializable view of the registry."""

    @abstractmethod
    def save(self, path=None):
        """Persist the registry and its lineages."""

    def save_snapshot(self):
        """Persist the row table without the lineage copies.

        Called while a run is live, so a kill that skips unwinding still
        leaves a resumable population; the full save() runs at shutdown.
        """
        self.save()

    @abstractmethod
    def load(self, path=None):
        """Restore persisted state."""

    @abstractmethod
    def save_lineage(self, agent_id):
        """Persist one agent's lineage record."""

    @abstractmethod
    def load_lineage(self, agent_id):
        """Read back one agent's lineage record."""

    @abstractmethod
    def prune_lineages(self):
        """Drop lineage records for ids no longer in the registry."""

    def retain_finished(self, keep=KEEP_FINISHED, max_bytes=MAX_LINEAGE_BYTES):
        """Prune finished-run history under the local registry root.

        The default keeps everything: a backend that owns no local tree
        has nothing to prune.
        """
        return None

    @abstractmethod
    def reset_state(self, mode="none"):
        """Wipe persisted state per the reset ladder."""

    def claim_agent(self, agent_id, owner_id):
        """Reserve a live row for this conductor; True when it may run it.

        False means a peer holds the row (or it is gone), so starting it
        here would charge the same agent twice. Only a backend shared
        between conductors refuses; the default backend is single-process,
        so every row is its own.
        """
        return True

    # How often a conductor must renew its claims; None for a backend
    # without a lease.
    owner_refresh_interval = None

    def refresh_owner(self, owner_id):
        """Keep this conductor's claims alive (no-op without a lease)."""
        return None

    def release_owner(self, owner_id):
        """Drop this conductor's claims so the next conductor resumes them."""
        return None

    def claimable_agents(self):
        """Live ids whose recorded owner holds no lease (none by default)."""
        return []

    def owned_elsewhere(self, agent_id, owner_id):
        """True when a peer conductor holds this row's lease (never here)."""
        return False

    def retire_orphans(self):
        """Drop rows no live owner can resume; a fresh run starts without them.

        Only a backend shared across processes keeps rows after their process
        is gone. The default backend holds one process's rows, so there is
        nothing to retire.
        """
        return []


def create_registry_backend(base_dir, max_agents, backend=None):
    """Return the registry backend for one conductor.

    An injected `backend` wins. Without one, the memory backend keeps the
    existing behavior and only an explicit `TEXTMMO_REGISTRY_BACKEND=redis`
    loads the shared backend. `TEXTMMO_REDIS_URL` supplies its client URL.
    """
    if backend is not None:
        return backend
    name = os.environ.get(BACKEND_ENV, "").strip().lower()
    if name in MEMORY_BACKENDS:
        from .registry import Registry

        return Registry(str(Path(base_dir) / "registry"), max_agents)
    if name == "redis":
        from .redis_registry import RedisRegistry

        return RedisRegistry(
            str(Path(base_dir) / "registry"),
            max_agents,
            url=os.environ.get(REDIS_URL_ENV),
        )
    raise ValueError(f"unknown registry backend {name!r} (want memory or redis)")

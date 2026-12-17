"""Shared-state registry backend backed by Redis.

The client is imported only inside :meth:`RedisRegistry.__init__`, and a
prebuilt client can be passed instead, so tests need neither the package nor
a server. Nothing imports this module unless the backend is selected.
"""

import contextlib
import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path

from . import registry as _registry
from .registry import RESET_MODES, AgentEntry
from .registry_backend import REDIS_URL_ENV, RegistryBackend, RegistryBusy
from .registry_store import RegistryStore, case_variant_of, is_safe_agent_id
from .retention import KEEP_FINISHED, MAX_LINEAGE_BYTES


def _raise_if_lock_error(exc):
    """Translate redis-py LockError into a retryable RegistryBusy.

    Matched by name because the redis package is an optional dependency
    imported only when the backend is selected, the same way the renewer
    recognizes LockNotOwnedError.
    """
    if type(exc).__name__ == "LockError":
        raise RegistryBusy(f"registry lock is held by a peer: {exc}") from exc


class _LockGuard:
    """A redis-py Lock whose contention surfaces as RegistryBusy (#2014).

    Everything else proxies to the real lock, so the renewing save still
    extends, reads the timeout and releases the same object.
    """

    def __init__(self, lock):
        self._lock = lock

    def __getattr__(self, name):
        return getattr(self._lock, name)

    def acquire(self, *args, **kwargs):
        try:
            return self._lock.acquire(*args, **kwargs)
        except Exception as exc:
            _raise_if_lock_error(exc)
            raise

    def __enter__(self):
        try:
            self._lock.__enter__()
        except Exception as exc:
            _raise_if_lock_error(exc)
            raise
        return self

    def __exit__(self, *exc):
        return self._lock.__exit__(*exc)


def _text(value):
    """Decode redis-py byte replies; test doubles already return strings."""
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _row(entry):
    data = entry.to_dict()
    data["created_at"] = entry.created_at
    data["last_active"] = entry.last_active
    return data


def _entry(row):
    """Rebuild an entry from one stored row, skipping torn fields."""
    entry = _registry._entry_from_row(row)
    entry._apply(
        # A legacy row has no created_at. The constructor minted one from
        # the wall clock during this read, and soak's baseline would take
        # each read for a new incarnation (#2151). Zero is stable.
        created_at=row.get("created_at", 0.0),
        last_active=row.get("last_active", entry.last_active),
    )
    return entry


def _safe_entry(row):
    """Decode a row, or return None when an external writer tore its fields."""
    try:
        return _entry(row)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _alive_rows(rows):
    """Rows that decode to a live entry.

    A torn or poisoned row is not a running agent: counting it would hold a
    capacity slot that nothing can release (#1809).
    """
    alive = []
    for row in rows.values():
        if not isinstance(row, dict):
            continue
        entry = _safe_entry(row)
        if entry is not None and entry.alive:
            alive.append(row)
    return alive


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

    def __init__(
        self,
        base_dir,
        max_agents=50,
        url=None,
        client=None,
        prefix=None,
        allow_external_checkpoints=False,
    ):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.max_agents = max_agents
        self._store = RegistryStore(
            self.base_dir, allow_external_checkpoints=allow_external_checkpoints
        )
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
        # thread_local=False: the TTL watchdog extends the lock from another
        # thread, and redis-py keeps the owner token in a threading.local by
        # default, where the renewer cannot see it (#1974).
        return _LockGuard(
            self._client.lock(
                self._lock_name, timeout=10, blocking_timeout=10, thread_local=False
            )
        )

    @contextlib.contextmanager
    def _renewing_lock(self):
        """Hold the registry lock with its TTL renewed for long work.

        ``save`` writes a snapshot, copies one checkpoint per history row
        and prunes lineages while holding the lock, which easily outlasts
        the lock's timeout. Without renewal the lock expires mid-section
        and a peer mutates the shared hash under it (#1974).
        """
        lock = self._lock()
        if not lock.acquire():
            raise TimeoutError(f"could not acquire registry lock {self._lock_name!r}")
        stop = threading.Event()
        lost = threading.Event()

        def renew():
            interval = max(0.05, lock.timeout / 3.0)
            while not stop.wait(interval):
                try:
                    lock.extend(lock.timeout, replace_ttl=True)
                except Exception as exc:
                    if type(exc).__name__ == "LockNotOwnedError":
                        # A peer owns the lock now, so the rest of this
                        # section is not exclusive. Surface it on exit.
                        lost.set()
                        return
                    # A transient client error is not proof the lock is
                    # gone; retry until stop. A lost lock reports itself
                    # as LockNotOwnedError on a later attempt.
                    continue

        renewer = threading.Thread(target=renew, name="registry-lock", daemon=True)
        renewer.start()
        try:
            yield lock
        finally:
            stop.set()
            renewer.join(timeout=5)
            try:
                lock.release()
            except Exception:
                if not lost.is_set():
                    raise
        if lost.is_set():
            raise RuntimeError("registry lock was lost during a long save")

    # A conductor keeps its claim on live rows through this lease. The key
    # outlives a crashed process by OWNER_TTL seconds, so a peer can adopt
    # its rows only after it is really gone (#1807).
    OWNER_TTL = 120
    owner_refresh_interval = OWNER_TTL / 4

    def _owner_key(self, owner_id):
        return f"{self.prefix}:owner:{owner_id}"

    def claim_agent(self, agent_id, owner_id):
        """Reserve a row for one conductor.

        False while a peer holds it, and false for a row that no longer
        exists: either way there is nothing to start here.
        """
        with self._lock():
            row = self._mutable_row(agent_id)
            if row is None:
                return False
            owner = row.get("owner")
            if owner is not None and not isinstance(owner, str):
                return False
            if (
                owner
                and owner != owner_id
                and self._client.exists(self._owner_key(owner))
            ):
                return False
            row["owner"] = owner_id
            self._put(agent_id, row)
            self._client.set(self._owner_key(owner_id), "1", ex=self.OWNER_TTL)
            return True

    def refresh_owner(self, owner_id):
        """Renew this conductor's lease; False once it has lapsed."""
        renewed = self._client.set(
            self._owner_key(owner_id), "1", ex=self.OWNER_TTL, xx=True
        )
        return bool(renewed)

    def claimable_agents(self):
        """Live ids no conductor currently owns.

        A row can be left behind by a peer that crashed or exited after this
        conductor started, so the conductor rescans instead of trusting its
        startup snapshot (#1807). A row with no owner is unclaimed by anyone:
        claim_agent accepts it, and skipping it here stranded it while it held
        a capacity slot (#1869).
        """
        claimable = []
        for agent_id, row in self._rows().items():
            if not isinstance(row, dict):
                continue
            owner = row.get("owner")
            if owner is not None and not isinstance(owner, str):
                # Torn owner: claim_agent refuses it, so retrying forever
                # would only burn the peer's scan (#1942).
                continue
            if owner and self._client.exists(self._owner_key(owner)):
                continue
            entry = _safe_entry(row)
            if entry is not None and entry.alive:
                claimable.append(agent_id)
        return claimable

    def release_owner(self, owner_id):
        """Drop this conductor's lease so the next one resumes its rows."""
        self._client.delete(self._owner_key(owner_id))

    def owned_elsewhere(self, agent_id, owner_id):
        """True when a peer conductor holds this row's lease."""
        row = self._row_or_none(agent_id)
        if not isinstance(row, dict):
            return False
        owner = row.get("owner")
        if not owner or owner == owner_id:
            return False
        return bool(self._client.exists(self._owner_key(owner)))

    def retire_orphans(self):
        """Drop live rows no conductor can still be running.

        A fresh run (resume=False) must not inherit a previous population
        that the shared hash keeps across processes: those rows hold cap
        slots and the retry scan would adopt them anyway (#1874). A row
        under a live owner lease stays, since a peer runs it, and an
        ownerless row younger than OWNER_TTL stays too, since a peer may be
        between register and claim. Returns the retired ids.
        """
        retired = []
        now = time.time()
        with self._lock():
            for agent_id, row in self._rows().items():
                if not isinstance(row, dict):
                    continue
                entry = _safe_entry(row)
                if entry is None or not entry.alive:
                    continue
                owner = row.get("owner")
                if owner and self._client.exists(self._owner_key(owner)):
                    continue
                created = row.get("created_at")
                if (
                    not owner
                    and isinstance(created, (int, float))
                    and now - created < self.OWNER_TTL
                ):
                    continue
                self._client.hdel(self._agents_key, agent_id)
                self._client.lrem(self._order_key, 1, agent_id)
                retired.append(agent_id)
            if retired:
                self._retire_history()
        return retired

    def _rows(self):
        raw = self._client.hgetall(self._agents_key) or {}
        rows = {}
        for key, value in raw.items():
            try:
                rows[_text(key)] = json.loads(_text(value))
            except (TypeError, ValueError, RecursionError):
                continue
        return rows

    def _row_or_none(self, agent_id):
        raw = self._client.hget(self._agents_key, agent_id)
        if raw is None:
            return None
        try:
            return json.loads(_text(raw))
        except (TypeError, ValueError, RecursionError):
            return None

    def _mutable_row(self, agent_id):
        """A row a mutation can edit, or None when it is missing or torn."""
        row = self._row_or_none(agent_id)
        if not isinstance(row, dict) or _safe_entry(row) is None:
            return None
        return row

    def _order_ids(self):
        return [_text(value) for value in self._client.lrange(self._order_key, 0, -1)]

    def _push_order(self, agent_id):
        """Append the id once; a stale order entry must not duplicate (#1814)."""
        if agent_id not in self._order_ids():
            self._client.rpush(self._order_key, agent_id)

    def _retire_history(self):
        """Drop the oldest dead rows once the table outgrows the history cap.

        The in-process backend bounds churn history (#1358); the shared hash
        needs the same bound or every agent ever spawned stays forever
        (#1765). Live rows are never dropped. Caller holds the lock.
        """
        ids = self._order_ids()
        overflow = len(ids) - _registry.REGISTRY_HISTORY_CAP
        if overflow <= 0:
            return
        rows = self._rows()
        # Bound one sweep to a cap's worth: a long backlog must not hold the
        # shared lock (10s TTL) for hundreds of round trips.
        retired = 0
        for agent_id in ids:
            if overflow <= 0 or retired >= _registry.REGISTRY_HISTORY_CAP:
                break
            if agent_id not in rows:
                # _rows() skips a hash value it cannot decode, so this sweep
                # is the only place its field can leave with its order entry
                # (#2152).
                self._client.hdel(self._agents_key, agent_id)
                self._client.lrem(self._order_key, 1, agent_id)
                overflow -= 1
                retired += 1
                continue
            row = rows[agent_id]
            entry = _safe_entry(row) if isinstance(row, dict) else None
            if entry is not None and entry.alive:
                continue
            self._client.hdel(self._agents_key, agent_id)
            self._client.lrem(self._order_key, 1, agent_id)
            overflow -= 1
            retired += 1

    def _put(self, agent_id, row):
        self._client.hset(self._agents_key, agent_id, json.dumps(row))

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
        if not is_safe_agent_id(agent_id):
            raise ValueError(f"agent_id {agent_id!r} is not a safe path component")
        with self._lock():
            rows = self._rows()
            if agent_id in rows:
                return self._contained_entry(_safe_entry(rows[agent_id]))
            variant = case_variant_of(agent_id, rows)
            if variant is not None:
                raise ValueError(
                    f"agent_id {agent_id!r} differs only by case from {variant!r}"
                )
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
            self._push_order(agent_id)
            self._retire_history()
            return _entry(data)

    def alloc_character(self):
        with self._lock():
            rows = self._rows()
            taken = _taken_characters(_alive_rows(rows))
            for i in range(self.max_agents):
                name = f"role_{i}"
                if name not in taken:
                    return name
            return None

    def _contained_entry(self, entry):
        """Apply the checkpoint containment policy to a decoded row (#1742)."""
        if entry is None:
            return None
        return _registry._drop_escaping_checkpoint(
            self._store, entry, self._store.base_dir.name or "registry"
        )

    def get(self, agent_id):
        return self._contained_entry(_safe_entry(self._row_or_none(agent_id)))

    def alive_agents(self, agent_type=None, branch=None):
        agents = []
        for row in self._rows().values():
            entry = self._contained_entry(_safe_entry(row))
            if entry is None or not entry.alive:
                continue
            if agent_type and entry.agent_type != agent_type:
                continue
            if branch and entry.branch != branch:
                continue
            agents.append(entry)
        return agents

    def record_episode(self, agent_id, reward):
        try:
            with self._lock():
                row = self._mutable_row(agent_id)
                if row is None:
                    return
                row["episodes"] = row.get("episodes", 0) + 1
                row["total_reward"] = _registry._accumulate_reward(
                    row.get("total_reward", 0), reward
                )
                row["last_active"] = time.time()
                self._put(agent_id, row)
        except RegistryBusy:
            # A peer's long save holds the lock. These counters are
            # telemetry, and the next report updates the row; killing the
            # agent task over one lost update is worse (#2014).
            return

    def promote(self, agent_id):
        with self._lock():
            row = self._mutable_row(agent_id)
            if row is None or row.get("branch") != "experimental":
                return False
            row["branch"] = "stable"
            self._put(agent_id, row)
            return True

    def demote(self, agent_id):
        with self._lock():
            row = self._mutable_row(agent_id)
            if row is None or row.get("branch") != "stable":
                return False
            row["branch"] = "experimental"
            self._put(agent_id, row)
            return True

    def set_agent_type(self, agent_id, agent_type):
        with self._lock():
            row = self._mutable_row(agent_id)
            if row is None:
                return None
            row["agent_type"] = agent_type
            self._put(agent_id, row)
            return self._contained_entry(_safe_entry(row))

    def remove(self, agent_id):
        with self._lock():
            row = self._mutable_row(agent_id)
            if row is None:
                return None
            self._client.hdel(self._agents_key, agent_id)
            self._client.lrem(self._order_key, 1, agent_id)
            entry = _safe_entry(row)
            if entry is not None:
                entry._apply(alive=False)
            return self._contained_entry(entry)

    def mark_dead(self, agent_id):
        with self._lock():
            row = self._mutable_row(agent_id)
            if row is None:
                return None
            row["alive"] = False
            self._put(agent_id, row)
            self._retire_history()
            return self._contained_entry(_safe_entry(row))

    def snapshot(self):
        rows = self._rows()
        ids = []
        seen = set()
        for agent_id in self._order_ids():
            if agent_id in seen:
                continue
            seen.add(agent_id)
            ids.append(agent_id)
        ids.extend(agent_id for agent_id in rows if agent_id not in seen)
        agents = []
        for agent_id in ids:
            if agent_id in rows:
                entry = self._contained_entry(_safe_entry(rows[agent_id]))
                if entry is not None:
                    agents.append(entry.to_dict())
        return {
            "total": len(agents),
            "alive": sum(1 for agent in agents if agent["alive"]),
            "agents": agents,
        }

    def save(self, path=None):
        with self._renewing_lock():
            path = self._store.registry_path(path)
            data = self.snapshot()
            self._store.write_snapshot(data, path)
            for row in self._rows().values():
                entry = _safe_entry(row)
                if entry is not None:
                    self.save_lineage(entry.agent_id)
            self.prune_lineages()

    def save_snapshot(self):
        """Rows already live in Redis, so a crash cannot lose them."""
        return None

    def load(self, path=None):
        path = self._store.registry_path(path)
        agents = self._store.read_snapshot(path)
        if agents is None:
            return
        with self._lock():
            rows = self._rows()
            order = set(self._order_ids())
            for row in agents:
                try:
                    entry = _entry(row)
                except (AttributeError, KeyError, TypeError, ValueError) as e:
                    print(
                        f"Warning: {os.path.basename(path)}: skipping malformed "
                        f"agent entry ({e})"
                    )
                    continue
                entry = _registry._drop_escaping_checkpoint(
                    self._store, entry, os.path.basename(path)
                )
                agent_id = entry.agent_id
                torn = agent_id not in rows or _safe_entry(rows[agent_id]) is None
                if torn:
                    variant = case_variant_of(agent_id, rows)
                    if variant is not None:
                        print(
                            f"Warning: {os.path.basename(path)}: skipping agent "
                            f"{agent_id!r}, which differs only by case from "
                            f"{variant!r}"
                        )
                        continue
                    # A torn row must not mask the snapshot's good copy (#1813).
                    data = _row(entry)
                    raw = rows.get(agent_id)
                    if isinstance(raw, dict) and isinstance(raw.get("owner"), str):
                        # The snapshot row carries no owner, but this row's
                        # owner lease may still be live: dropping it lets a
                        # peer claim and run the same agent twice (#2140).
                        data["owner"] = raw["owner"]
                    self._put(agent_id, data)
                    rows[agent_id] = data
                if agent_id not in order:
                    # A row whose order entry was lost must be listed again.
                    self._client.rpush(self._order_key, agent_id)
                    order.add(agent_id)
            self._retire_history()

    def lineage_dir(self, agent_id):
        return self._store.lineage_dir(agent_id)

    def save_lineage(self, agent_id):
        entry = _safe_entry(self._row_or_none(agent_id))
        if entry is None:
            return False
        self._store.save_lineage(
            entry.agent_id, entry.goal, entry.parent_id, entry.checkpoint_path
        )
        return True

    def load_lineage(self, agent_id):
        return self._store.load_lineage(agent_id)

    def prune_lineages(self):
        return self._store.prune_lineages(set(self._rows()))

    def retain_finished(self, keep=KEEP_FINISHED, max_bytes=MAX_LINEAGE_BYTES):
        """Prune disk history no Redis row references (#2242).

        The rows live in Redis and are shared with peers, so retention
        never deletes one: it only clears the lineages and default agent
        dirs left on this machine.
        """
        rows = self._rows()
        known = set(rows)
        kept = set()
        for row in rows.values():
            entry = _safe_entry(row)
            if entry is not None and entry.checkpoint_path:
                kept.add(entry.checkpoint_path)
        lineages = self._store.prune_lineages(known)
        orphans = self._store.prune_orphan_agent_dirs(known, kept)
        return {
            "rows": 0,
            "lineages": lineages,
            "checkpoints": 0,
            "orphans": orphans,
        }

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
            lin = self._store.remove_lineages()
            if lin:
                removed.append(lin)
            rows = self._rows()
            for agent_id, row in rows.items():
                entry = _safe_entry(row)
                if entry is None or entry.parent_id is None:
                    continue
                row["parent_id"] = None
                self._put(agent_id, row)
            self._store.clear_snapshot_parent_links()
            if mode == "cell":
                for row in rows.values():
                    entry = _safe_entry(row)
                    if entry is None:
                        continue
                    checkpoint = self._store.remove_checkpoint(entry.checkpoint_path)
                    if checkpoint:
                        removed.append(checkpoint)
                # A --no-resume start never loaded the snapshot, but the
                # ladder promises to forget learned weights: also remove the
                # checkpoints the persisted rows still reference (#1827, #1878).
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

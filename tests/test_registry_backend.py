"""Pluggable registry backend tests (#74).

Run from the repo root:  python tests/test_registry_backend.py

Covers the unchanged in-process default, injected backends, env selection,
and the Redis backend against a fake client. The optional redis package and
a Redis server are never needed or contacted.
"""

import asyncio
import io
import json
import os
import sys
import tempfile
import threading
import types
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

from ml.conductor import Conductor, Registry  # noqa: E402
from ml.conductor.registry_backend import (  # noqa: E402
    BACKEND_ENV,
    REDIS_URL_ENV,
    RegistryBackend,
    create_registry_backend,
)

MODULE = "ml.conductor.redis_registry"


@contextmanager
def registry_env(backend=None, url=None):
    """Set only the two backend variables and restore them afterwards."""
    keys = (BACKEND_ENV, REDIS_URL_ENV)
    saved = {key: os.environ.get(key) for key in keys}
    for key in keys:
        os.environ.pop(key, None)
    if backend is not None:
        os.environ[BACKEND_ENV] = backend
    if url is not None:
        os.environ[REDIS_URL_ENV] = url
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def expect_raises(error, call):
    try:
        call()
    except error:
        return
    raise AssertionError(f"expected {error.__name__}")


class FakeLock:
    def __init__(self):
        self.held = False
        self.timeout = 10
        self.extends = 0

    def acquire(self, blocking=True, blocking_timeout=None):
        if self.held:
            raise AssertionError("reentrant lock")
        self.held = True
        return True

    def release(self):
        self.held = False

    def extend(self, additional_time, replace_ttl=False):
        self.extends += 1
        return True

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


class LockError(Exception):
    """Same name as redis-py's LockError, which the backend matches by name."""


class BlockingLock(FakeLock):
    """Lock that refuses while a peer owns it, like redis-py with a timeout."""

    def __init__(self):
        super().__init__()
        self.owner = None

    def acquire(self, blocking=True, blocking_timeout=None):
        if self.owner is not None:
            return False
        self.owner = object()
        return True

    def release(self):
        self.owner = None

    def __enter__(self):
        if self.acquire():
            return self
        raise LockError("Unable to acquire lock within the time specified")

    def __exit__(self, *exc):
        self.release()
        return False


class LimitedLock(BlockingLock):
    """Lock that grants at most `limit` acquisitions until the limit moves."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit
        self.grants = 0

    def acquire(self, blocking=True, blocking_timeout=None):
        if self.owner is None and self.grants < self.limit:
            self.grants += 1
            self.owner = object()
            return True
        return False


class FakeRedis:
    """Small in-memory stand-in for the redis-py calls the backend uses."""

    def __init__(self):
        self.hashes = {}
        self.lists = {}
        self.locks = {}
        self.strings = {}

    def lock(self, name, **kwargs):
        self.lock_kwargs = kwargs
        return self.locks.setdefault(name, FakeLock())

    def set(self, name, value, ex=None, xx=False):
        if xx and name not in self.strings:
            return None
        self.strings[name] = value
        return True

    def exists(self, name):
        return 1 if name in self.strings else 0

    def hget(self, name, key):
        return self.hashes.get(name, {}).get(key)

    def hset(self, name, key, value):
        bucket = self.hashes.setdefault(name, {})
        existed = key in bucket
        bucket[key] = value
        return 0 if existed else 1

    def hgetall(self, name):
        return dict(self.hashes.get(name, {}))

    def hdel(self, name, key):
        bucket = self.hashes.get(name, {})
        if key not in bucket:
            return 0
        del bucket[key]
        return 1

    def rpush(self, name, value):
        bucket = self.lists.setdefault(name, [])
        bucket.append(value)
        return len(bucket)

    def lrange(self, name, start, end):
        bucket = self.lists.get(name, [])
        return list(bucket[start : None if end == -1 else end + 1])

    def lrem(self, name, count, value):
        bucket = self.lists.get(name, [])
        before = len(bucket)
        bucket[:] = [item for item in bucket if item != value]
        return before - len(bucket)

    def delete(self, name):
        strings = 1 if self.strings.pop(name, None) is not None else 0
        hashes = len(self.hashes.pop(name, {}))
        lists = len(self.lists.pop(name, []))
        return strings + hashes + lists


def test_default_path(tmp):
    """No env and no injection keeps the exact in-process behavior."""
    assert MODULE not in sys.modules
    with registry_env():
        backend = create_registry_backend(tmp, 3)
        assert isinstance(backend, Registry)
        assert isinstance(backend, RegistryBackend)
        cond = Conductor(tmp, max_agents=2)
        assert isinstance(cond.registry, Registry)
        reg = cond.registry
        reg.register("a", "linear")
        reg.register("b", "torch")
        assert len(reg.alive_agents()) == 2
        assert reg.alloc_character() in ("role_0", "role_1")
        expect_raises(RuntimeError, lambda: reg.register("c", "linear"))
        reg.save()
        path = os.path.join(tmp, "registry", "registry.json")
        assert os.path.isfile(path)
        assert not os.path.exists(path + ".tmp")
        restored = Registry(os.path.join(tmp, "registry"), 2)
        restored.load()
        assert restored.get("a") is not None
        assert len(restored.alive_agents()) == 2
    assert MODULE not in sys.modules
    print("DEFAULT_PATH_OK")


def test_default_without_redis_package(tmp):
    """The default path never attempts a redis import."""
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "redis" or name.startswith("redis."):
            raise AssertionError("default path imported redis")
        return real_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", blocked), registry_env():
        cond = Conductor(tmp, max_agents=2, resume=False)
        cond.registry.register("x", "linear")
        assert len(cond.registry.alive_agents()) == 1
    assert MODULE not in sys.modules
    print("NO_REDIS_IMPORT_OK")


def test_injected_backend(tmp):
    """Conductor and every consumer use the backend object it was given."""
    backend = Registry(os.path.join(tmp, "registry"), 2)
    with registry_env():
        cond = Conductor(tmp, max_agents=2, registry_backend=backend)
    assert cond.registry is backend
    assert cond.mixer.registry is backend
    assert cond.churn.registry is backend
    assert cond.supervisor.registry is backend
    assert cond.pbt is None
    print("INJECTED_BACKEND_OK")


def test_env_selection(tmp):
    """Env selection reaches the conductor without touching defaults."""

    class CaptureRegistry(Registry):
        instances = []

        def __init__(self, base_dir, max_agents=50, url=None):
            super().__init__(base_dir, max_agents)
            self.url = url
            CaptureRegistry.instances.append(self)

    fake_module = types.ModuleType(MODULE)
    fake_module.RedisRegistry = CaptureRegistry
    with (
        registry_env("redis", "redis://fake/0"),
        patch.dict(sys.modules, {MODULE: fake_module}),
    ):
        cond = Conductor(tmp, max_agents=2)
    assert isinstance(cond.registry, CaptureRegistry)
    assert cond.registry.url == "redis://fake/0"
    assert cond.registry.base_dir == Path(tmp) / "registry"
    expect_raises(ValueError, lambda: _unknown_backend(tmp))
    print("ENV_SELECTION_OK")


def _unknown_backend(tmp):
    with registry_env("bogus"):
        create_registry_backend(tmp, 2)


def test_redis_backend_with_fake(tmp):
    """Core operations, cap, roles and persistence work on a fake client."""
    assert "redis" not in sys.modules
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=2, client=client)
    assert isinstance(backend, RegistryBackend)
    first_role = backend.alloc_character()
    assert first_role == "role_0"
    backend.register("a1", "linear", character=first_role)
    second_role = backend.alloc_character()
    assert second_role == "role_1"
    backend.register("a2", "torch", character=second_role)
    assert backend.alloc_character() is None
    expect_raises(RuntimeError, lambda: backend.register("a3", "linear"))
    assert len(backend.alive_agents()) == 2
    assert len(backend.alive_agents(agent_type="torch")) == 1
    assert len(backend.alive_agents(branch="experimental")) == 2

    backend.mark_dead("a1")
    assert len(backend.alive_agents()) == 1
    assert backend.alloc_character() == "role_0"
    backend.register("a3", "linear", character="role_0")

    backend.record_episode("a2", 5.0)
    backend.record_episode("a2", 7.0)
    entry = backend.get("a2")
    assert entry.episodes == 2
    assert entry.total_reward == 12.0
    assert entry.mean_reward == 6.0
    assert backend.promote("a2") is True
    assert backend.get("a2").branch == "stable"
    assert backend.demote("a2") is True
    assert backend.get("a2").branch == "experimental"
    backend.mark_dead("a2")
    assert backend.get("a2").alive is False

    snap = backend.snapshot()
    assert snap["total"] == 3
    assert snap["alive"] == 1
    backend.save()
    path = os.path.join(tmp, "registry.json")
    assert os.path.isfile(path)
    assert not os.path.exists(path + ".tmp")

    restored = RedisRegistry(
        os.path.join(tmp, "restored"), max_agents=2, client=FakeRedis()
    )
    restored.load(path)
    assert len(restored.alive_agents()) == 1
    assert restored.get("a3") is not None
    assert restored.get("a2").alive is False

    shared = FakeRedis()
    p1 = RedisRegistry(
        os.path.join(tmp, "p1"), max_agents=2, client=shared, prefix="shared"
    )
    p2 = RedisRegistry(
        os.path.join(tmp, "p2"), max_agents=2, client=shared, prefix="shared"
    )
    assert p1.alloc_character() == "role_0"
    assert p2.alloc_character() == "role_0"
    p1.register("s1", "linear", character="role_0")
    p2.register("s2", "linear", character="role_0")
    assert p2.get("s2").character == "role_1"
    assert len(p2.alive_agents()) == 2

    # #1742: a crafted row already in Redis never steers a write outside
    # the registry root, and the explicit opt-in keeps an external path.
    victim = os.path.join(tmp, "victim.txt")
    with open(victim, "w") as f:
        f.write("keep me")
    row = p2._row_or_none("s2")
    row["checkpoint"] = victim
    p2._put("s2", row)
    assert p2.get("s2").checkpoint_path is None
    assert all(
        e.checkpoint_path is None for e in p2.alive_agents() if e.agent_id == "s2"
    )
    opted = RedisRegistry(
        os.path.join(tmp, "redis-opt"),
        max_agents=2,
        client=FakeRedis(),
        allow_external_checkpoints=True,
    )
    opted.register("o1", "linear", checkpoint=victim)
    assert opted.get("o1").checkpoint_path == victim

    removed = backend.remove("a3")
    assert removed is not None and removed.alive is False
    assert backend.get("a3") is None
    assert "redis" not in sys.modules
    print("REDIS_FAKE_OK")


def _both_backends(tmp):
    """One file backend and one Redis backend over a fake client."""
    from ml.conductor.redis_registry import RedisRegistry

    return (
        Registry(os.path.join(tmp, "file"), max_agents=2),
        RedisRegistry(os.path.join(tmp, "redis"), max_agents=2, client=FakeRedis()),
    )


def test_entries_are_read_only(tmp):
    """Callers cannot write entry fields; transitions are backend methods."""
    for backend in _both_backends(tmp):
        backend.register("a", "linear")
        entry = backend.get("a")
        for name, value in (("alive", False), ("branch", "stable"), ("episodes", 3)):
            try:
                setattr(entry, name, value)
            except AttributeError:
                continue
            raise AssertionError(f"{type(backend).__name__}: {name} was writable")
        current = backend.get("a")
        assert current.alive is True
        assert current.branch == "experimental"
        assert current.episodes == 0
    print("ENTRY_READ_ONLY_OK")


def test_set_agent_type_is_a_transition(tmp):
    """The slot retag lands in each backend's own storage."""
    for backend in _both_backends(tmp):
        entry = backend.register("a", "linear")
        assert entry.agent_type == "linear"
        updated = backend.set_agent_type("a", "torch")
        assert updated.agent_type == "torch"
        assert backend.get("a").agent_type == "torch"
        assert [e.agent_id for e in backend.alive_agents(agent_type="torch")] == ["a"]
        assert backend.alive_agents(agent_type="linear") == []
        assert backend.set_agent_type("missing", "torch") is None
    print("SET_AGENT_TYPE_OK")


def test_backends_share_persistence_policy(tmp):
    """Both backends write the same snapshot, lineage and checkpoint copy."""
    snapshots, goals, parents, copies = [], [], [], []
    for backend in _both_backends(tmp):
        ckpt = os.path.join(backend.base_dir, "shared.pt")
        os.makedirs(backend.base_dir, exist_ok=True)
        with open(ckpt, "w") as f:
            f.write("weights")
        backend.register(
            "a",
            "linear",
            goal={"w_score": 1.0},
            character="role_0",
            checkpoint=ckpt,
            parent_id="root",
        )
        backend.record_episode("a", 2.5)
        backend.save()
        with open(os.path.join(backend.base_dir, "registry.json")) as f:
            snapshots.append(json.load(f))
        lineage = os.path.join(backend.base_dir, "lineages", "a")
        with open(os.path.join(lineage, "goal.json")) as f:
            goals.append(json.load(f))
        with open(os.path.join(lineage, "parent_id")) as f:
            parents.append(f.read())
        with open(os.path.join(lineage, "ckpt")) as f:
            copies.append(f.read())
    for snapshot in snapshots:
        for agent in snapshot["agents"]:
            agent["checkpoint"] = "<ckpt>"
            # Wall-clock spawn time differs between the two backends.
            agent["created_at"] = "<ts>"
    assert snapshots[0] == snapshots[1], snapshots
    assert goals == [{"w_score": 1.0}, {"w_score": 1.0}], goals
    assert parents == ["root", "root"], parents
    assert copies == ["weights", "weights"], copies
    print("SHARED_PERSISTENCE_OK")


def test_lineage_parent_id_round_trips_unicode(tmp):
    """#2030: a parent id outside the locale encoding stays exact on disk."""
    parent = "parent\u4e2d"
    for backend in _both_backends(tmp):
        backend.register("a", "linear", parent_id=parent)
        backend.save()
        lineage = os.path.join(backend.base_dir, "lineages", "a")
        with open(os.path.join(lineage, "parent_id"), "rb") as f:
            assert f.read() == parent.encode("utf-8")
        assert backend.load_lineage("a")["parent_id"] == parent
        # A record written in the old locale encoding keeps its bytes.
        with open(os.path.join(lineage, "parent_id"), "wb") as f:
            f.write(b"legacy\xe9")
        assert backend.load_lineage("a")["parent_id"] == "legacy\udce9"
    print("LINEAGE_PARENT_UTF8_OK")


def test_redis_load_validates_rows(tmp):
    """Snapshot load rejects the malformed rows the default backend rejects."""
    from ml.conductor.redis_registry import RedisRegistry

    path = os.path.join(tmp, "registry.json")
    with open(path, "w") as f:
        json.dump(
            {
                "agents": [
                    {
                        "agent_id": "good",
                        "agent_type": "linear",
                        "branch": "experimental",
                        "checkpoint": "",
                        "episodes": 1,
                        "total_reward": 2.0,
                        "alive": True,
                    },
                    {
                        "agent_id": "bad",
                        "agent_type": 123,
                        "episodes": 1,
                        "total_reward": None,
                    },
                ]
            },
            f,
        )
    backend = RedisRegistry(tmp, max_agents=3, client=FakeRedis())
    backend.load(path)
    assert backend.get("good") is not None
    assert backend.get("bad") is None
    assert len(backend.alive_agents()) == 1
    print("REDIS_LOAD_VALIDATION_OK")


def test_redis_url_uses_shared_constant(tmp):
    """The client URL comes from REDIS_URL_ENV, not a literal (#1179)."""
    from ml.conductor import redis_registry

    captured = {}

    class _Client:
        @staticmethod
        def from_url(url):
            captured["url"] = url
            return object()

    fake_redis = types.ModuleType("redis")
    fake_redis.Redis = _Client
    with (
        patch.dict(sys.modules, {"redis": fake_redis}),
        patch.object(redis_registry, "REDIS_URL_ENV", "TEXTMMO_TEST_URL_ENV"),
        patch.dict(os.environ, {"TEXTMMO_TEST_URL_ENV": "redis://from-env/2"}),
    ):
        redis_registry.RedisRegistry(tmp)
    assert captured["url"] == "redis://from-env/2"
    print("REDIS_URL_CONSTANT_OK")


def test_created_at_round_trips(tmp):
    """A reloaded row keeps its incarnation stamp (#2053)."""
    from ml.conductor.registry import Registry

    registry = Registry(tmp)
    stamp = registry.register("a", "linear").created_at
    registry.save()
    reloaded = Registry(tmp)
    reloaded.load()
    assert reloaded.get("a").created_at == stamp
    print("CREATED_AT_ROUND_TRIP_OK")


def test_redis_torn_rows_are_skipped(tmp):
    """A valid-JSON row with torn fields must not raise from read paths (#1179)."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=5, client=client)
    rows = [
        (
            "good",
            {
                "agent_id": "good",
                "agent_type": "linear",
                "episodes": 1,
                "total_reward": 1.0,
            },
        ),
        ("bad-shape", ["not", "a", "row"]),
        ("bad-type", {"agent_id": "no-type", "episodes": 1, "total_reward": 1.0}),
        (
            "bad-goal",
            {
                "agent_id": "bad-goal",
                "agent_type": "linear",
                "goal": 7,
                "episodes": 1,
                "total_reward": 1.0,
            },
        ),
    ]
    for key, row in rows:
        client.hset(backend._agents_key, key, json.dumps(row))
        client.rpush(backend._order_key, key)

    assert [e.agent_id for e in backend.alive_agents()] == ["good"]
    assert backend.get("bad-shape") is None
    assert backend.remove("bad-goal") is None
    assert backend.mark_dead("bad-type") is None
    snap = backend.snapshot()
    assert snap["total"] == 1 and snap["agents"][0]["agent_id"] == "good"
    print("REDIS_TORN_ROWS_OK")


def test_redis_history_is_capped(tmp):
    """#1765: the shared hash retires dead rows like the file backend."""
    from ml.conductor import registry as registry_mod
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=3, client=client)
    cap = registry_mod.REGISTRY_HISTORY_CAP
    try:
        registry_mod.REGISTRY_HISTORY_CAP = 5
        backend.register("live", "linear")
        for cycle in range(4):
            for i in range(2):
                backend.register(f"a{cycle}_{i}", "linear")
                backend.mark_dead(f"a{cycle}_{i}")
    finally:
        registry_mod.REGISTRY_HISTORY_CAP = cap
    order = client.lrange(backend._order_key, 0, -1)
    assert len(order) == 5, order
    assert "live" in order, order
    assert "a0_0" not in order and "a1_1" not in order, order
    assert "a2_0" in order and "a3_1" in order, order
    assert len(client.hashes[backend._agents_key]) == 5
    snap = backend.snapshot()
    assert snap["total"] == 5 and snap["alive"] == 1, snap
    print("REDIS_HISTORY_CAP_OK")


def test_redis_history_retires_invalid_live_row(tmp):
    """#2051: a row that cannot decode is retired past the cap, not kept."""
    from ml.conductor import registry as registry_mod
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=5, client=client)
    cap = registry_mod.REGISTRY_HISTORY_CAP
    try:
        registry_mod.REGISTRY_HISTORY_CAP = 3
        client.hset(
            backend._agents_key,
            "torn",
            json.dumps({"agent_id": "torn", "agent_type": 123, "alive": True}),
        )
        client.rpush(backend._order_key, "torn")
        for i in range(5):
            backend.register(f"d{i}", "linear")
            backend.mark_dead(f"d{i}")
        assert "torn" not in client.hgetall(backend._agents_key)
        entry = backend.register("torn", "linear")
        assert entry is not None and entry.agent_id == "torn", entry
    finally:
        registry_mod.REGISTRY_HISTORY_CAP = cap
    print("REDIS_HISTORY_TORN_OK")


def test_redis_load_replaces_torn_row(tmp):
    """#1813: a torn row must not mask the snapshot's good copy."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=5, client=client)
    torn = {"agent_id": "a", "agent_type": 123, "episodes": 1, "total_reward": 1.0}
    client.hset(backend._agents_key, "a", json.dumps(torn))
    client.rpush(backend._order_key, "a")
    good = {
        "agent_id": "a",
        "agent_type": "linear",
        "branch": "experimental",
        "checkpoint": "",
        "episodes": 7,
        "total_reward": 9.0,
        "alive": True,
    }
    path = os.path.join(tmp, "snapshot.json")
    with open(path, "w") as f:
        json.dump({"agents": [good]}, f)
    backend.load(path)
    entry = backend.get("a")
    assert entry is not None and entry.episodes == 7, entry
    assert client.lrange(backend._order_key, 0, -1) == ["a"]
    print("REDIS_TORN_SNAPSHOT_OK")


def test_redis_load_repair_keeps_the_owner(tmp):
    """#2140: a repaired torn row keeps its owner, so no peer runs it twice."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=5, client=client)
    backend.register("a", "linear")
    assert backend.claim_agent("a", "owner-1") is True
    raw = json.loads(client.hget(backend._agents_key, "a"))
    raw["episodes"] = "5"  # a torn property field, as an external writer leaves it
    client.hset(backend._agents_key, "a", json.dumps(raw))
    good = {
        "agent_id": "a",
        "agent_type": "linear",
        "branch": "experimental",
        "checkpoint": "",
        "episodes": 7,
        "total_reward": 9.0,
        "alive": True,
    }
    path = os.path.join(tmp, "snapshot.json")
    with open(path, "w") as f:
        json.dump({"agents": [good]}, f)
    backend.load(path)
    assert backend.get("a").episodes == 7
    repaired = json.loads(client.hget(backend._agents_key, "a"))
    assert repaired.get("owner") == "owner-1", repaired
    assert backend.claimable_agents() == []
    assert backend.claim_agent("a", "owner-2") is False
    print("REDIS_LOAD_REPAIR_KEEPS_OWNER_OK")


def test_redis_mutations_skip_torn_rows(tmp):
    """#1813, #1942: mutations skip a torn row the way reads do."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=5, client=client)
    client.hset(backend._agents_key, "bad-shape", json.dumps([1, 2, 3]))
    results = (
        backend.record_episode("bad-shape", 1.0),
        backend.mark_dead("bad-shape"),
        backend.promote("bad-shape"),
        backend.demote("bad-shape"),
        backend.set_agent_type("bad-shape", "torch"),
        backend.remove("bad-shape"),
    )
    assert results == (None, None, False, False, None, None), results
    assert client.hget(backend._agents_key, "bad-shape") is not None

    torn = {
        "agent_id": "torn",
        "agent_type": "linear",
        "branch": "experimental",
        "checkpoint": "",
        "episodes": "5",
        "total_reward": 1.0,
        "alive": True,
    }
    client.hset(backend._agents_key, "torn", json.dumps(torn))
    assert backend.record_episode("torn", 1.0) is None
    assert json.loads(client.hget(backend._agents_key, "torn"))["episodes"] == "5"

    junk = {"agent_id": "junk", "agent_type": "linear", "owner": ["owner-1"]}
    client.hset(backend._agents_key, "junk", json.dumps(junk))
    assert backend.claim_agent("junk", "owner-1") is False
    assert "junk" not in backend.claimable_agents()
    assert json.loads(client.hget(backend._agents_key, "junk"))["owner"] == ["owner-1"]
    print("REDIS_TORN_MUTATIONS_OK")


def test_redis_deeply_nested_rows_are_skipped(tmp):
    """#1939: a deeply nested hash value is a torn row, not a crash."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=5, client=client)
    client.hset(backend._agents_key, "deep", "[" * 200000)
    assert backend._rows() == {}
    assert backend._row_or_none("deep") is None
    assert backend.alive_agents() == []
    print("REDIS_DEEPLY_NESTED_OK")


def test_redis_order_has_no_duplicates(tmp):
    """#1814: a stale order entry must not list one agent twice."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=5, client=client)
    backend.register("a", "linear")
    client.hdel(backend._agents_key, "a")  # crash between hdel and lrem
    backend.register("a", "linear")
    assert client.lrange(backend._order_key, 0, -1) == ["a"]
    snap = backend.snapshot()
    assert snap["total"] == 1 and snap["alive"] == 1, snap
    path = os.path.join(tmp, "snap.json")
    backend.save(path)
    with open(path) as f:
        assert [row["agent_id"] for row in json.load(f)["agents"]] == ["a"]
    print("REDIS_ORDER_UNIQUE_OK")


def test_redis_uses_shared_row_decoder(tmp):
    """Both backends decode rows through one function (#1179)."""
    from ml.conductor import registry
    from ml.conductor.redis_registry import RedisRegistry

    real = registry._entry_from_row
    seen = []

    def spy(row, entry_cls=registry.AgentEntry):
        seen.append(row)
        return real(row, entry_cls)

    with patch.object(registry, "_entry_from_row", spy):
        client = FakeRedis()
        backend = RedisRegistry(tmp, client=client)
        client.hset(
            backend._agents_key,
            "a",
            json.dumps(
                {
                    "agent_id": "a",
                    "agent_type": "linear",
                    "episodes": 0,
                    "total_reward": 0.0,
                }
            ),
        )
        assert backend.get("a") is not None
    assert len(seen) == 1
    print("REDIS_SHARED_DECODER_OK")


def test_redis_register_torn_row_is_skipped(tmp):
    """An existing torn row cannot raise when an agent is re-registered."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=2, client=client)
    torn = {
        "agent_id": "torn",
        "agent_type": "linear",
        "episodes": 2.0,
        "mean_reward": "oops",
    }
    client.hset(backend._agents_key, "torn", json.dumps(torn))
    assert backend.register("torn", "linear") is None

    fresh = backend.register("fresh", "linear")
    assert fresh is not None and fresh.agent_id == "fresh"
    assert backend.register("fresh", "torch").agent_id == "fresh"
    print("REDIS_TORN_REREGISTER_OK")


def test_redis_save_skips_non_dict_rows(tmp):
    """A non-dict row cannot raise while saving a snapshot."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=3, client=client)
    backend.register("good", "linear")
    client.hset(backend._agents_key, "junk", json.dumps([1, 2, 3]))
    backend.save()
    path = os.path.join(tmp, "registry.json")
    with open(path) as f:
        data = json.load(f)
    assert [a["agent_id"] for a in data["agents"]] == ["good"], data
    assert backend.get("good") is not None
    print("REDIS_SAVE_NON_DICT_OK")


def test_redis_save_renews_the_lock(tmp):
    """#1974: a save longer than the lock TTL keeps its critical section."""
    import time as _time
    from ml.conductor.redis_registry import RedisRegistry

    class ExpiringLock:
        """Lock whose hold lapses after its timeout unless extended.

        ``token_shared`` mirrors redis-py's ``thread_local``: with the
        default a token is visible only to the thread that acquired, so an
        extend from the renewer thread must fail like the real library.
        """

        def __init__(self, timeout, token_shared, lose=False):
            self.timeout = timeout
            self.token_shared = token_shared
            self.lose = lose
            self.expires = 0.0
            self.owner = None
            self.owner_thread = None
            self.extends = 0
            self._mu = threading.Lock()

        def acquire(self, blocking=True, blocking_timeout=None):
            deadline = _time.monotonic() + (
                blocking_timeout if blocking_timeout is not None else 1.0
            )
            while True:
                now = _time.monotonic()
                with self._mu:
                    if self.owner is None or self.expires <= now:
                        self.owner = object()
                        self.owner_thread = threading.current_thread()
                        self.expires = now + self.timeout
                        return True
                if _time.monotonic() >= deadline:
                    return False
                _time.sleep(0.01)

        def extend(self, additional_time, replace_ttl=False):
            with self._mu:
                if self.owner is None:
                    raise AssertionError("extended an unheld lock")
                if (
                    not self.token_shared
                    and threading.current_thread() is not self.owner_thread
                ):
                    raise RuntimeError("lock token is thread local")
                if self.lose:
                    raise LockNotOwnedError("lock was lost")
                self.extends += 1
                self.expires = _time.monotonic() + additional_time
                return True

        def release(self):
            with self._mu:
                self.owner = None

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *exc):
            self.release()
            return False

    class LockNotOwnedError(Exception):
        pass

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=3, client=client)
    backend._lock()  # real construction, recorded by the fake client
    shared = client.lock_kwargs.get("thread_local") is False
    lock = ExpiringLock(timeout=0.3, token_shared=shared)
    backend._lock = lambda: lock
    backend.register("a", "linear")
    real_save_lineage = backend._store.save_lineage

    def slow_save_lineage(*args, **kwargs):
        _time.sleep(1.0)
        return real_save_lineage(*args, **kwargs)

    backend._store.save_lineage = slow_save_lineage
    saver = threading.Thread(target=backend.save)
    saver.start()
    _time.sleep(0.5)  # past the lock's TTL unless the save renewed it
    started = _time.monotonic()
    backend.register("b", "linear")
    waited = _time.monotonic() - started
    saver.join()
    assert lock.extends >= 1, lock.extends
    assert waited >= 0.3, waited

    # A lock a peer took over is reported, not ignored.
    lost = ExpiringLock(timeout=0.3, token_shared=True, lose=True)
    backend._lock = lambda: lost
    try:
        backend.save()
    except RuntimeError as exc:
        assert "lost" in str(exc), exc
    else:
        raise AssertionError("a lost lock did not surface")
    print("REDIS_LOCK_RENEWED_OK")


def test_legacy_reward_overflow_is_rejected_at_load(tmp):
    """#1975: a reconstruction that overflows must not persist Infinity."""
    from ml.conductor.registry import Registry

    base = os.path.join(tmp, "registry")
    os.makedirs(base)
    path = os.path.join(base, "registry.json")
    row = {
        "agent_id": "legacy",
        "agent_type": "linear",
        "branch": "experimental",
        "checkpoint": "",
        "episodes": 10,
        "mean_reward": 1e308,
        "alive": True,
    }
    with open(path, "w") as f:
        json.dump({"agents": [row]}, f)
    reg = Registry(base, max_agents=3)
    out = io.StringIO()
    with redirect_stdout(out):
        reg.load()
    assert reg.get("legacy") is None
    assert "skipping malformed" in out.getvalue(), out.getvalue()
    reg.save()
    with open(path) as f:
        raw = f.read()
    assert "Infinity" not in raw, raw
    again = Registry(base, max_agents=3)
    out = io.StringIO()
    with redirect_stdout(out):
        again.load()
    assert out.getvalue().strip() == "", out.getvalue()
    print("LEGACY_REWARD_OVERFLOW_OK")


def test_redis_capacity_count_tolerates_non_dict_row(tmp):
    """A junk row under another key must not break the capacity count."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=1, client=client)
    client.hset(backend._agents_key, "junk", json.dumps([1, 2, 3]))

    entry = backend.register("new", "linear")
    assert entry is not None and entry.agent_id == "new"
    expect_raises(RuntimeError, lambda: backend.register("second", "linear"))
    print("REDIS_CAPACITY_NON_DICT_OK")


def test_redis_role_pool_tolerates_broken_rows(tmp):
    """Broken rows must not break role allocation from the shared pool."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=1, client=client)
    client.hset(backend._agents_key, "junk", json.dumps([1, 2, 3]))
    assert backend.alloc_character() == "role_0"

    other = FakeRedis()
    other_backend = RedisRegistry(
        os.path.join(tmp, "other"), max_agents=2, client=other
    )
    torn = {
        "agent_id": "torn",
        "agent_type": "linear",
        "character": ["role_0"],
        "alive": True,
    }
    other.hset(other_backend._agents_key, "torn", json.dumps(torn))
    assert other_backend.alloc_character() == "role_0"
    entry = other_backend.register("new", "linear", character="role_0")
    assert entry.character == "role_0"
    print("REDIS_ROLE_POOL_BROKEN_ROWS_OK")


def _decoder_row(agent_id, **overrides):
    row = {
        "agent_id": agent_id,
        "agent_type": "linear",
        "branch": "experimental",
        "checkpoint": "",
        "episodes": 1,
        "total_reward": 2.0,
        "alive": True,
    }
    row.update(overrides)
    return row


def _reject_json_constant(value):
    raise AssertionError(f"non-standard JSON token {value}")


def _non_finite_rows():
    rows = []
    for field, value in (
        ("total_reward", float("inf")),
        ("total_reward", float("nan")),
        ("episodes", float("inf")),
        ("episodes", float("nan")),
        ("mean_reward", float("inf")),
        ("mean_reward", float("nan")),
    ):
        row = _decoder_row(f"{field}-{value}")
        if field == "mean_reward":
            row.pop("total_reward")
        row[field] = value
        rows.append(row)
    return rows


def test_decoder_requires_boolean_alive():
    """A string alive flag must never become a live entry (#1263)."""
    from ml.conductor import registry

    base = _decoder_row("old")
    assert registry._entry_from_row(base).alive is True
    assert registry._entry_from_row(_decoder_row("old", alive=False)).alive is False
    legacy = {key: value for key, value in base.items() if key != "alive"}
    assert registry._entry_from_row(legacy).alive is True
    for value in ("false", "true", "", 0, 1, None, [], {}):
        try:
            registry._entry_from_row(_decoder_row("old", alive=value))
        except TypeError:
            continue
        raise AssertionError(f"alive {value!r} was accepted")
    print("DECODER_BOOLEAN_ALIVE_OK")


def test_decoder_requires_string_checkpoint():
    """Malformed checkpoint values must not reach path uses (#1265)."""
    from ml.conductor import registry

    entry = registry._entry_from_row(_decoder_row("old", checkpoint="ck.pt"))
    assert entry.checkpoint_path == "ck.pt"
    for value in ("", None):
        entry = registry._entry_from_row(_decoder_row("old", checkpoint=value))
        assert entry.checkpoint_path == value
    for value in ({"not": "a path"}, ["ck.pt"], 7, True):
        try:
            registry._entry_from_row(_decoder_row("old", checkpoint=value))
        except TypeError:
            continue
        raise AssertionError(f"checkpoint {value!r} was accepted")
    print("DECODER_STRING_CHECKPOINT_OK")


def test_file_backend_skips_malformed_decoder_rows(tmp):
    """File load, save and reset stay safe with torn alive and checkpoint (#1263, #1265)."""
    path = os.path.join(tmp, "registry.json")
    with open(path, "w") as f:
        json.dump(
            {
                "agents": [
                    _decoder_row("good"),
                    _decoder_row("string-false", alive="false"),
                    _decoder_row("string-true", alive="true"),
                    _decoder_row("dict-checkpoint", checkpoint={"not": "a path"}),
                    _decoder_row("list-checkpoint", checkpoint=["ck.pt"]),
                ]
            },
            f,
        )
    reg = Registry(tmp, max_agents=2)
    reg.load(path)
    assert [e.agent_id for e in reg.alive_agents()] == ["good"]
    assert reg.get("string-false") is None
    assert reg.get("dict-checkpoint") is None
    assert reg.alloc_character() == "role_0"
    assert reg.reset_state("cell") == []
    reg.save()
    with open(path) as f:
        saved = json.load(f)
    assert [a["agent_id"] for a in saved["agents"]] == ["good"]
    assert saved["alive"] == 1
    print("FILE_DECODER_REGRESSIONS_OK")


def test_redis_backend_skips_malformed_decoder_rows(tmp):
    """Redis load, save and reset stay safe with torn alive and checkpoint (#1263, #1265)."""
    from ml.conductor.redis_registry import RedisRegistry

    path = os.path.join(tmp, "registry.json")
    with open(path, "w") as f:
        json.dump(
            {
                "agents": [
                    _decoder_row("good"),
                    _decoder_row("string-false", alive="false"),
                    _decoder_row("string-true", alive="true"),
                    _decoder_row("dict-checkpoint", checkpoint={"not": "a path"}),
                    _decoder_row("list-checkpoint", checkpoint=["ck.pt"]),
                ]
            },
            f,
        )
    backend = RedisRegistry(tmp, max_agents=2, client=FakeRedis())
    backend.load(path)
    assert [e.agent_id for e in backend.alive_agents()] == ["good"]
    assert backend.get("string-false") is None
    assert backend.get("dict-checkpoint") is None
    assert backend.reset_state("cell") == []
    backend.save()
    with open(path) as f:
        saved = json.load(f)
    assert [a["agent_id"] for a in saved["agents"]] == ["good"]
    assert saved["alive"] == 1
    print("REDIS_DECODER_REGRESSIONS_OK")


def test_redis_raw_rows_skip_malformed_checkpoints(tmp):
    """Out-of-band object checkpoints must never reach os.path.isfile (#1272)."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=3, client=client)
    poisoned = {}
    for agent_id, checkpoint in (
        ("dict-checkpoint", {"path": "ck.pt"}),
        ("list-checkpoint", ["ck.pt"]),
    ):
        row = _decoder_row(
            agent_id, checkpoint=checkpoint, goal={"w_score": 1.0}, parent_id="root"
        )
        client.hset(backend._agents_key, agent_id, json.dumps(row))
        poisoned[agent_id] = row

    for agent_id in poisoned:
        assert backend.save_lineage(agent_id) is False
        assert not (backend.lineage_dir(agent_id) / "goal.json").exists()

    assert backend.reset_state("cell") == []
    for agent_id, row in poisoned.items():
        assert json.loads(client.hget(backend._agents_key, agent_id)) == row

    ckpt = Path(tmp) / "good.pt"
    ckpt.write_text("weights", encoding="utf-8")
    good = _decoder_row("good", checkpoint=str(ckpt), parent_id="root")
    client.hset(backend._agents_key, "good", json.dumps(good))
    assert backend.save_lineage("good") is True
    assert (backend.lineage_dir("good") / "ckpt").is_file()
    assert str(ckpt) in backend.reset_state("cell")


def test_checkpoint_traversal_stays_inside(tmp):
    """A crafted checkpoint must not copy or delete outside the root (#1486)."""
    for case in ("traversal", "symlink", "legit"):
        for backend in _both_backends(os.path.join(tmp, case)):
            root = Path(backend.base_dir)
            root.mkdir(parents=True, exist_ok=True)
            outside = root.parent / "victim.txt"
            outside.write_text("keep", encoding="utf-8")
            if case == "traversal":
                # Lexically under the root, resolved outside it.
                checkpoint = str(root / "lineages" / ".." / ".." / outside.name)
            elif case == "symlink":
                checkpoint = str(root / "link.txt")
                try:
                    os.symlink(outside, checkpoint)
                except (OSError, NotImplementedError):
                    continue
            else:
                checkpoint = str(root / "inside.pt")
                Path(checkpoint).write_text("weights", encoding="utf-8")
            backend.register("agent", "linear", checkpoint=checkpoint, parent_id="root")
            assert backend.save_lineage("agent") is True
            copied = backend.lineage_dir("agent") / "ckpt"
            if case == "legit":
                assert copied.read_text(encoding="utf-8") == "weights"
                assert checkpoint in backend.reset_state("cell")
                assert not os.path.exists(checkpoint)
            else:
                assert not copied.exists(), copied
                assert checkpoint not in backend.reset_state("cell")
                assert outside.read_text(encoding="utf-8") == "keep"
    print("CHECKPOINT_TRAVERSAL_OK")


def test_redis_reset_cell_removes_snapshot_checkpoints(tmp):
    """--reset cell forgets weights only the snapshot still references (#1878)."""
    from ml.conductor.redis_registry import RedisRegistry

    base = os.path.join(tmp, "snapshot-reset")
    ckpt = os.path.join(base, "keep", "checkpoint.pt")
    os.makedirs(os.path.dirname(ckpt))
    with open(ckpt, "w") as f:
        f.write("weights")
    row = {
        "agent_id": "keep",
        "agent_type": "linear",
        "branch": "experimental",
        "checkpoint": ckpt,
        "episodes": 1,
        "total_reward": 1.0,
        "alive": True,
    }
    with open(os.path.join(base, "registry.json"), "w") as f:
        json.dump({"agents": [row]}, f)
    backend = RedisRegistry(base, max_agents=2, client=FakeRedis())
    assert ckpt in backend.reset_state("cell")
    assert not os.path.isfile(ckpt)
    print("REDIS_RESET_CELL_SNAPSHOT_OK")


def test_file_backend_skips_non_finite_rows(tmp):
    """Inf and NaN fields are skipped before save can write invalid JSON (#1274)."""
    path = os.path.join(tmp, "registry.json")
    rows = [_decoder_row("good", total_reward=1.5)] + _non_finite_rows()
    with open(path, "w") as f:
        json.dump({"agents": rows}, f)
    reg = Registry(tmp, max_agents=7)
    with redirect_stdout(io.StringIO()) as out:
        reg.load(path)
    message = out.getvalue()
    assert message.count("skipping malformed agent entry") == 6, message
    assert [e.agent_id for e in reg.alive_agents()] == ["good"]
    saved = os.path.join(tmp, "saved.json")
    reg.save(saved)
    with open(saved) as f:
        data = json.loads(f.read(), parse_constant=_reject_json_constant)
    assert [a["agent_id"] for a in data["agents"]] == ["good"]
    assert data["agents"][0]["mean_reward"] == 1.5
    print("FILE_NON_FINITE_SKIPPED_OK")


def test_redis_hash_skips_non_finite_rows(tmp):
    """A Redis hash with non-finite fields must not poison the snapshot (#1274)."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=7, client=client)
    client.hset(
        backend._agents_key,
        "good",
        json.dumps(_decoder_row("good", total_reward=1.5)),
    )
    for row in _non_finite_rows():
        client.hset(backend._agents_key, row["agent_id"], json.dumps(row))
    assert [e.agent_id for e in backend.alive_agents()] == ["good"]
    path = os.path.join(tmp, "registry.json")
    backend.save(path)
    with open(path) as f:
        data = json.loads(f.read(), parse_constant=_reject_json_constant)
    assert [a["agent_id"] for a in data["agents"]] == ["good"]
    assert data["agents"][0]["mean_reward"] == 1.5
    print("REDIS_NON_FINITE_SKIPPED_OK")


def test_redis_capacity_ignores_string_alive(tmp):
    """A string alive flag in a raw Redis row takes no capacity or role (#1263)."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=1, client=client)
    for agent_id, value in (("string-false", "false"), ("string-true", "true")):
        client.hset(
            backend._agents_key,
            agent_id,
            json.dumps(_decoder_row(agent_id, alive=value, character="role_0")),
        )
    assert backend.alloc_character() == "role_0"
    entry = backend.register("new", "linear")
    assert entry is not None and entry.agent_id == "new"
    print("REDIS_STRING_ALIVE_CAPACITY_OK")


def test_decoder_rejects_unsafe_agent_id():
    """A crafted agent id must stay one safe path component (#1266)."""
    from ml.conductor import registry

    valid = "agent_00001_000002"
    assert registry._entry_from_row(_decoder_row(valid)).agent_id == valid
    unsafe = (
        "../../outside",
        "/tmp/outside",
        "..\\outside",
        "C:\\outside",
        ".",
        "..",
        "",
        7,
    )
    for value in unsafe:
        try:
            registry._entry_from_row(_decoder_row(value))
        except TypeError:
            continue
        raise AssertionError(f"agent_id {value!r} was accepted")
    print("DECODER_SAFE_AGENT_ID_OK")


def test_file_backend_lineage_stays_inside(tmp):
    """File load and save cannot write a lineage outside the registry (#1266)."""
    base = os.path.join(tmp, "registry")
    valid = "agent_00001_000002"
    absolute = os.path.join(tmp, "absolute")
    path = os.path.join(base, "registry.json")
    os.makedirs(base)
    with open(path, "w") as f:
        json.dump(
            {
                "agents": [
                    _decoder_row(valid),
                    _decoder_row("../../outside"),
                    _decoder_row(absolute),
                ]
            },
            f,
        )
    reg = Registry(base, max_agents=3)
    reg.load(path)
    assert [e.agent_id for e in reg.alive_agents()] == [valid]
    reg.save()
    assert not os.path.exists(os.path.join(tmp, "outside"))
    assert not os.path.exists(absolute)
    lineage = Path(base) / "lineages" / valid / "goal.json"
    assert lineage.is_file()
    for value in ("../../outside", absolute):
        expect_raises(ValueError, lambda value=value: reg.lineage_dir(value))
    expect_raises(ValueError, lambda: reg.register("../../outside", "linear"))
    print("FILE_LINEAGE_CONTAINMENT_OK")


def test_redis_lineage_stays_inside(tmp):
    """Redis rows cannot write a lineage outside the registry (#1266)."""
    from ml.conductor.redis_registry import RedisRegistry

    base = os.path.join(tmp, "registry")
    valid = "agent_00001_000002"
    absolute = os.path.join(tmp, "absolute")
    client = FakeRedis()
    backend = RedisRegistry(base, max_agents=3, client=client)
    for agent_id in (valid, "../../outside", absolute):
        client.hset(backend._agents_key, agent_id, json.dumps(_decoder_row(agent_id)))
        client.rpush(backend._order_key, agent_id)
    assert [e.agent_id for e in backend.alive_agents()] == [valid]
    backend.save()
    assert not os.path.exists(os.path.join(tmp, "outside"))
    assert not os.path.exists(absolute)
    lineage = Path(base) / "lineages" / valid / "goal.json"
    assert lineage.is_file()
    for value in ("../../outside", absolute):
        expect_raises(ValueError, lambda value=value: backend.lineage_dir(value))
    expect_raises(ValueError, lambda: backend.register("../../outside", "linear"))
    print("REDIS_LINEAGE_CONTAINMENT_OK")


def test_lineage_copy_is_atomic(tmp):
    """#1810: a torn copy cannot replace the last good lineage checkpoint."""
    from ml.conductor import registry_store as store_mod

    reg = Registry(os.path.join(tmp, "registry"), max_agents=5)
    entry = reg.register("a", "linear", goal={"w_score": 1.0})
    os.makedirs(os.path.dirname(entry.checkpoint_path), exist_ok=True)
    with open(entry.checkpoint_path, "wb") as f:
        f.write(b"v1-weights")
    reg.save()
    assert open(reg.load_lineage("a")["ckpt"], "rb").read() == b"v1-weights"

    with open(entry.checkpoint_path, "wb") as f:
        f.write(b"v2-weights-long")
    real_copy = store_mod.shutil.copyfile

    def torn_copy(src, dst):
        with open(dst, "wb") as handle:
            handle.write(b"v2")
        raise OSError("simulated crash during copy")

    store_mod.shutil.copyfile = torn_copy
    try:
        expect_raises(OSError, reg.save)
    finally:
        store_mod.shutil.copyfile = real_copy
    lineage = reg.load_lineage("a")
    assert open(lineage["ckpt"], "rb").read() == b"v1-weights"
    leftovers = [
        name
        for name in os.listdir(os.path.dirname(lineage["ckpt"]))
        if name.endswith(".tmp")
    ]
    assert leftovers == [], leftovers

    os.remove(entry.checkpoint_path)
    reg.save()
    assert reg.load_lineage("a")["ckpt"] is None, "stale lineage copy kept"
    print("LINEAGE_ATOMIC_OK")


def test_concurrent_snapshot_saves_keep_one_snapshot(tmp):
    """Two savers must not share one temp file and mix registry.json (#1875)."""
    from ml.conductor import registry_store as store_mod

    store = store_mod.RegistryStore(tmp)
    path = os.path.join(tmp, "registry.json")
    snap_a = {"total": 1, "alive": 1, "agents": [{"agent_id": "a" * 32}]}
    snap_b = {"total": 1, "alive": 1, "agents": [{"agent_id": "b" * 32}]}
    real_dump = store_mod.json.dump
    barrier = threading.Barrier(2, timeout=10)
    temp_names = []
    errors = []

    def recording_dump(obj, f, **kwargs):
        # Both writers are inside their dump, so both files are open.
        temp_names.append(str(f.name))
        barrier.wait()
        real_dump(obj, f, **kwargs)

    def saver(snapshot, name):
        try:
            store.write_snapshot(snapshot)
        except Exception as exc:  # the losing shared replace raises on Windows
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    store_mod.json.dump = recording_dump
    real_replace = store_mod.os.replace
    replace_lock = threading.Lock()

    def locked_replace(src, dst):
        # The registry lock serializes saves in production; the test only
        # probes the temp name, so keep the destination replace serialized.
        with replace_lock:
            real_replace(src, dst)

    store_mod.os.replace = locked_replace
    try:
        threads = [
            threading.Thread(target=saver, args=(snap_a, "A")),
            threading.Thread(target=saver, args=(snap_b, "B")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        store_mod.json.dump = real_dump
        store_mod.os.replace = real_replace

    assert len(temp_names) == 2, temp_names
    assert len(set(temp_names)) == 2, temp_names
    assert errors == [], errors
    with open(path, encoding="utf-8") as f:
        final = json.load(f)
    assert final in (snap_a, snap_b), final
    print("CONCURRENT_SNAPSHOT_OK")


def test_windows_device_names_are_rejected(tmp):
    """#1811, #2029: device names, aliases and over-long ids are not safe."""
    from ml.conductor.registry_store import is_safe_agent_id

    for bad in (
        "con",
        "CON",
        "aux",
        "nul",
        "com1",
        "lpt9",
        # Windows reserves the superscript device forms too (#2029).
        "COM\u00b9",
        "com\u00b2.txt",
        "LPT\u00b3",
        # The console handles are devices as well (#2144).
        "CONIN$",
        "conout$",
        "ConIn$.txt",
        "con.txt",
        "a.",
        "a ",
        "a..",
        # The lineage dir nests temp files named after the id (#2029).
        "x" * 300,
        # Windows counts UTF-16 units, so 128 astral chars are 256 units.
        "\U0001F600" * 128,
    ):
        assert not is_safe_agent_id(bad), bad
    for good in ("a", "con1", "console", "agent_1", "com10", "x" * 128, "\u4e2d" * 128):
        assert is_safe_agent_id(good), good

    base = os.path.join(tmp, "device")
    os.makedirs(base)
    row = {
        "agent_id": "con",
        "agent_type": "linear",
        "branch": "experimental",
        "checkpoint": "",
        "episodes": 1,
        "total_reward": 1.0,
        "alive": True,
    }
    keeper = dict(row, agent_id="keeper")
    with open(os.path.join(base, "registry.json"), "w") as f:
        json.dump({"agents": [row, keeper]}, f)
    reg = Registry(base, max_agents=5)
    reg.load()
    assert [entry.agent_id for entry in reg.alive_agents()] == ["keeper"]
    reg.save()

    reg2 = Registry(os.path.join(tmp, "alias"), max_agents=5)
    reg2.register("a", "linear", goal={"w_score": 1.0})
    expect_raises(ValueError, lambda: reg2.register("a.", "linear"))
    # The register itself refuses, so no later lineage write can abort a save.
    expect_raises(ValueError, lambda: reg2.register("CONIN$", "linear"))
    print("WINDOWS_DEVICE_NAMES_OK")


def test_windows_invalid_characters_are_rejected(tmp):
    """#1940: characters Windows refuses in a name are not safe ids."""
    from ml.conductor.registry_store import is_safe_agent_id

    for bad in ("a*b", "a?b", "a<b", "a>b", "a|b", 'a"b', "a\x01b", "a\tb"):
        assert not is_safe_agent_id(bad), repr(bad)
    for good in ("a b", "a-b", "a_b", "a.b", "agent_1"):
        assert is_safe_agent_id(good), good

    reg = Registry(os.path.join(tmp, "chars"), max_agents=5)
    expect_raises(ValueError, lambda: reg.register("a*b", "linear"))
    print("WINDOWS_INVALID_CHARS_OK")


def test_registry_reserved_ids_are_rejected(tmp):
    """#1943: an id may not name the snapshot file or the lineage root."""
    from ml.conductor.registry_store import is_safe_agent_id

    for bad in ("registry.json", "REGISTRY.JSON", "lineages"):
        assert not is_safe_agent_id(bad), bad
    reg = Registry(os.path.join(tmp, "reserved"), max_agents=5)
    for bad in ("registry.json", "lineages"):
        expect_raises(ValueError, lambda bad=bad: reg.register(bad, "linear"))
    reg.register("keep", "linear")
    reg.save()
    assert reg.get("keep") is not None
    print("REGISTRY_RESERVED_IDS_OK")


def test_case_variant_ids_are_rejected(tmp):
    """#1941: ids that differ only by case would share one lineage dir."""
    from ml.conductor.redis_registry import RedisRegistry

    base = os.path.join(tmp, "case")
    reg = Registry(base, max_agents=5)
    reg.register("agent_x", "linear", parent_id="parent_a")
    expect_raises(
        ValueError, lambda: reg.register("AGENT_X", "linear", parent_id="parent_b")
    )
    reg.save_lineage("agent_x")
    assert reg.load_lineage("agent_x")["parent_id"] == "parent_a"

    row = {
        "agent_id": "AGENT_X",
        "agent_type": "linear",
        "branch": "experimental",
        "checkpoint": "",
        "episodes": 1,
        "total_reward": 1.0,
        "alive": True,
    }
    path = os.path.join(base, "registry.json")
    with open(path, "w") as f:
        json.dump({"agents": [dict(row, agent_id="agent_x"), row]}, f)
    again = Registry(base, max_agents=5)
    with redirect_stdout(io.StringIO()) as out:
        again.load(path)
    assert "differs only by case" in out.getvalue(), out.getvalue()
    assert again.snapshot()["total"] == 1

    client = FakeRedis()
    shared = RedisRegistry(os.path.join(tmp, "redis-case"), max_agents=5, client=client)
    shared.register("agent_y", "linear")
    expect_raises(ValueError, lambda: shared.register("AGENT_Y", "linear"))

    snap = os.path.join(tmp, "redis-snapshot.json")
    with open(snap, "w") as f:
        json.dump(
            {"agents": [dict(row, agent_id="agent_y"), dict(row, agent_id="AGENT_Y")]},
            f,
        )
    empty = RedisRegistry(
        os.path.join(tmp, "redis-load"), max_agents=5, client=FakeRedis()
    )
    with redirect_stdout(io.StringIO()) as out:
        empty.load(snap)
    assert "differs only by case" in out.getvalue(), out.getvalue()
    assert [e.agent_id for e in empty.alive_agents()] == ["agent_y"]
    assert empty._client.lrange(empty._order_key, 0, -1) == ["agent_y"]
    print("CASE_VARIANT_IDS_OK")


def _reset_shapes():
    """Registry shapes that used to crash reset_state before load (#1277)."""
    return (
        ("dict", {"a": _decoder_row("a", parent_id="root")}),
        ("list", [_decoder_row("good", parent_id="root"), "junk"]),
    )


def _write_reset_registry(base, agents):
    reg_dir = os.path.join(base, "registry")
    os.makedirs(reg_dir, exist_ok=True)
    path = os.path.join(reg_dir, "registry.json")
    with open(path, "w") as f:
        json.dump({"agents": agents}, f)
    return path


def test_reset_survives_torn_agent_shapes(tmp):
    """Reset keeps valid parent clears despite torn registry rows (#1277)."""
    from ml.conductor.redis_registry import RedisRegistry

    for shape, agents in _reset_shapes():
        file_base = os.path.join(tmp, f"file-{shape}")
        path = _write_reset_registry(file_base, agents)
        reg = Registry(os.path.join(file_base, "registry"), max_agents=3)
        with redirect_stdout(io.StringIO()) as out:
            reg.reset_state("lineage")
        message = out.getvalue()
        assert "Warning" in message, message
        with open(path) as f:
            saved = json.load(f)
        if shape == "dict":
            assert "unexpected shape" in message, message
            assert saved["agents"]["a"]["parent_id"] == "root"
        else:
            assert "skipping malformed agent entry" in message, message
            assert saved["agents"][0]["parent_id"] is None

        redis_base = os.path.join(tmp, f"redis-{shape}")
        path = _write_reset_registry(redis_base, agents)
        backend = RedisRegistry(
            os.path.join(redis_base, "registry"), max_agents=3, client=FakeRedis()
        )
        backend._client.hset(
            backend._agents_key,
            "live",
            json.dumps(_decoder_row("live", parent_id="root")),
        )
        with redirect_stdout(io.StringIO()) as out:
            backend.reset_state("lineage")
        message = out.getvalue()
        assert "Warning" in message, message
        with open(path) as f:
            saved = json.load(f)
        row = json.loads(backend._client.hget(backend._agents_key, "live"))
        assert row["parent_id"] is None
        if shape == "dict":
            assert "unexpected shape" in message, message
            assert saved["agents"]["a"]["parent_id"] == "root"
        else:
            assert "skipping malformed agent entry" in message, message
            assert saved["agents"][0]["parent_id"] is None
    print("RESET_TORN_SHAPES_OK")


def test_conductor_reset_survives_torn_registry(tmp):
    """Conductor starts on torn rows under both backends and reset modes (#1277)."""
    from ml.conductor.redis_registry import RedisRegistry

    for mode in ("lineage", "cell"):
        for shape, agents in _reset_shapes():
            for name in ("file", "redis"):
                base = os.path.join(tmp, f"conductor-{mode}-{shape}-{name}")
                _write_reset_registry(base, agents)
                backend = None
                if name == "redis":
                    backend = RedisRegistry(
                        os.path.join(base, "registry"),
                        max_agents=3,
                        client=FakeRedis(),
                    )
                with redirect_stdout(io.StringIO()) as out:
                    cond = Conductor(
                        base,
                        max_agents=3,
                        resume=True,
                        reset=mode,
                        registry_backend=backend,
                    )
                assert "Warning" in out.getvalue(), out.getvalue()
                assert cond.registry.snapshot()["total"] == (
                    0 if shape == "dict" else 1
                )
    print("CONDUCTOR_RESET_TORN_OK")


def _runner():
    class _Env:
        def __init__(self):
            self._n = 0

        async def reset(self):
            await asyncio.sleep(0)
            self._n = 0
            return {"obs": 0}

        async def step(self, action):
            await asyncio.sleep(0)
            self._n += 1
            return {"obs": self._n}, 1.0, True, {}

        async def close(self):
            pass

    return {
        "env_factory": lambda aid: _Env(),
        "policy_fn": lambda obs, aid: 0,
        "weight": 1,
    }


def test_shared_registry_resume_is_owned(tmp):
    """A second conductor must not run a peer's live agents (#1807)."""
    from ml.conductor.redis_registry import RedisRegistry

    async def scenario():
        client = FakeRedis()
        first = RedisRegistry(os.path.join(tmp, "shared"), max_agents=4, client=client)
        second = RedisRegistry(os.path.join(tmp, "shared"), max_agents=4, client=client)
        cond1 = Conductor(
            tmp,
            max_agents=4,
            arrivals_per_minute=0,
            mean_lifetime_episodes=10**9,
            runners=[_runner()],
            registry_backend=first,
            resume=False,
        )
        aid = cond1.churn._spawn_one()
        assert await cond1._maybe_start(aid) is True
        assert aid in cond1.supervisor._tasks

        cond2 = Conductor(
            tmp,
            max_agents=4,
            arrivals_per_minute=0,
            mean_lifetime_episodes=10**9,
            runners=[_runner()],
            registry_backend=second,
        )
        assert aid in cond2._pending_resume
        await cond2._resume_live_entries()
        assert aid not in cond2.supervisor._tasks
        assert cond2._unclaimed == [aid]

        # The owner crashes: its task is gone and its lease lapses.
        await cond1.supervisor.stop_agent(aid)
        client.delete(first._owner_key(cond1._owner_id))
        await cond2._retry_unclaimed()
        assert aid in cond2.supervisor._tasks
        assert cond2._unclaimed == []

        # A row a peer creates after cond2 started is found by the scan and
        # adopted once that peer is gone.
        late = cond1.churn._spawn_one()
        assert await cond1._maybe_start(late) is True
        await cond1.supervisor.stop_agent(late)
        client.delete(first._owner_key(cond1._owner_id))
        await cond2._retry_unclaimed()
        assert late in cond2.supervisor._tasks

        await cond1.supervisor.stop_all()
        await cond2.supervisor.stop_all()

    asyncio.run(scenario())
    print("SHARED_REGISTRY_RESUME_OWNED_OK")


def test_owner_lease(tmp):
    """One live lease per row; a lapsed lease frees it for a peer (#1807)."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    first = RedisRegistry(os.path.join(tmp, "lease"), max_agents=2, client=client)
    second = RedisRegistry(os.path.join(tmp, "lease"), max_agents=2, client=client)
    first.register("a", "linear")
    assert first.claim_agent("a", "owner-1") is True
    assert second.claim_agent("a", "owner-2") is False
    assert first.refresh_owner("owner-1") is True
    assert second.claim_agent("a", "owner-2") is False
    client.delete(first._owner_key("owner-1"))
    assert first.refresh_owner("owner-1") is False
    assert second.claim_agent("a", "owner-2") is True
    assert first.claim_agent("a", "owner-1") is False
    second.release_owner("owner-2")
    assert first.claim_agent("a", "owner-1") is True
    print("OWNER_LEASE_OK")


def test_ownerless_live_row_is_claimable(tmp):
    """A live row nobody owns is adopted by a running peer (#1869)."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(os.path.join(tmp, "ownerless"), max_agents=1, client=client)
    backend.register("stuck", "linear")
    assert backend.claimable_agents() == ["stuck"]
    try:
        backend.register("next", "linear")
    except RuntimeError as exc:
        assert "Registry full" in str(exc)
    else:
        raise AssertionError("the ownerless row should hold the only slot")
    assert backend.claim_agent("stuck", "peer") is True
    assert backend.claimable_agents() == []
    print("OWNERLESS_ROW_CLAIMABLE_OK")


def test_owner_lease_reconciles_after_lapse(tmp):
    """A row a peer took over is stopped, not run twice (#1807)."""
    from ml.conductor.redis_registry import RedisRegistry

    async def scenario():
        client = FakeRedis()
        first = RedisRegistry(os.path.join(tmp, "reclaim"), max_agents=4, client=client)
        second = RedisRegistry(
            os.path.join(tmp, "reclaim"), max_agents=4, client=client
        )
        cond1 = Conductor(
            tmp,
            max_agents=4,
            arrivals_per_minute=0,
            mean_lifetime_episodes=10**9,
            runners=[_runner()],
            registry_backend=first,
            resume=False,
            pbt={},
        )
        aid = cond1.churn._spawn_one()
        assert await cond1._maybe_start(aid) is True
        assert aid in cond1.pbt.snapshot()
        assert aid in cond1.churn._lifetimes
        # The lease lapses and a peer claims the row before the heartbeat
        # notices.
        client.delete(first._owner_key(cond1._owner_id))
        assert second.claim_agent(aid, "peer-owner") is True
        await cond1._reclaim_lease()
        assert aid not in cond1.supervisor._tasks
        assert aid not in cond1._agent_slots
        # #1862: the peer's row leaves this conductor's PBT and churn books,
        # so a later exploit cannot overwrite the peer's checkpoint.
        assert aid not in cond1.pbt.snapshot()
        assert aid not in cond1.churn._lifetimes
        # Once the peer releases it, the retry scan picks the row up again.
        second.release_owner("peer-owner")
        await cond1._retry_unclaimed()
        assert aid in cond1.supervisor._tasks
        await cond1.supervisor.stop_all()

    asyncio.run(scenario())
    print("OWNER_LEASE_RECONCILED_OK")


def test_peer_owned_row_is_not_reloaded(tmp):
    """A peer conductor's row is skipped, not requeued and logged forever (#1877)."""
    from ml.conductor.redis_registry import RedisRegistry

    async def scenario():
        client = FakeRedis()
        base = os.path.join(tmp, "reload")
        regdir = os.path.join(base, "registry")
        ckpt = os.path.join(regdir, "peer", "checkpoint.pt")
        os.makedirs(os.path.dirname(ckpt))
        with open(ckpt, "w") as f:
            f.write("weights")

        backend = RedisRegistry(regdir, 2, client=client)
        backend.register("peer", "linear", checkpoint=ckpt)
        assert backend.claim_agent("peer", "peer-owner") is True

        cond = Conductor(
            base,
            max_agents=2,
            arrivals_per_minute=0,
            runners=[_runner()],
            registry_backend=RedisRegistry(regdir, 2, client=client),
            reload=regdir,
        )
        cond._watcher.interval = 0.0
        assert cond._watcher.poll() == []

        calls = []

        class FakeSupervisor:
            async def restart_agent(self, agent_id, hparams=None):
                calls.append(agent_id)
                return False

        cond.supervisor = FakeSupervisor()
        with open(ckpt, "w") as f:
            f.write("weights v2")
        await cond._reload_checkpoints()
        assert calls == [], calls
        cond.metrics.flush()
        rows = []
        if os.path.exists(cond.metrics.path):
            with open(cond.metrics.path) as f:
                rows = [json.loads(line) for line in f if line.strip()]
        assert [r for r in rows if r.get("event") == "checkpoint_reload"] == []
        # The path stays committed: the next poll does not report it again.
        assert cond._watcher.poll() == []

    asyncio.run(scenario())
    print("PEER_ROW_NOT_RELOADED_OK")


def test_no_resume_retires_orphans(tmp):
    """A fresh run does not inherit the previous population (#1874)."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    base = os.path.join(tmp, "fresh")
    previous = RedisRegistry(base, max_agents=2, client=client)
    previous.register("old", "linear")
    assert previous.claim_agent("old", "old-owner") is True
    previous.release_owner("old-owner")  # clean exit: row alive, lease gone
    peer = RedisRegistry(base, max_agents=2, client=client)
    peer.register("peer_row", "linear")
    assert peer.claim_agent("peer_row", "peer-owner") is True

    cond = Conductor(
        tmp,
        max_agents=2,
        registry_backend=RedisRegistry(base, max_agents=2, client=client),
        resume=False,
    )
    left = [a.agent_id for a in cond.registry.alive_agents()]
    assert left == ["peer_row"], left
    assert cond.registry.get("old") is None
    # The retired row frees its slot for the fresh population.
    assert cond.registry.register("next", "linear") is not None
    print("NO_RESUME_RETIRES_ORPHANS_OK")


def test_file_backend_keeps_non_finite_reward_row(tmp):
    """A bad reward no longer erases its row on the next load (#1809)."""
    base = os.path.join(tmp, "reward")
    reg = Registry(base, max_agents=2)
    reg.register("victim", "linear")
    for reward in (float("inf"), float("nan"), 1e308, 1e308):
        reg.record_episode("victim", reward)
    reg.save()
    again = Registry(base, max_agents=2)
    with redirect_stdout(io.StringIO()) as out:
        again.load()
    assert out.getvalue() == "", out.getvalue()
    entry = again.get("victim")
    assert entry is not None and entry.episodes == 4, entry
    assert entry.total_reward == 1e308, entry.total_reward
    print("FILE_NONFINITE_REWARD_KEPT_OK")


def test_redis_backend_keeps_non_finite_reward_row(tmp):
    """A poisoned Redis row no longer holds a capacity slot (#1809)."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(
        os.path.join(tmp, "redis-reward"), max_agents=1, client=client
    )
    backend.register("victim", "linear")
    for reward in (float("nan"), float("inf"), 1e308, 1e308):
        backend.record_episode("victim", reward)
    row = json.loads(client.hget(backend._agents_key, "victim"))
    assert row["episodes"] == 4 and row["total_reward"] == 1e308, row
    assert backend.get("victim") is not None

    # A row poisoned by an older writer stays invisible and takes no slot.
    row["total_reward"] = float("nan")
    client.hset(backend._agents_key, "victim", json.dumps(row))
    entry = backend.register("new", "linear")
    assert entry is not None and entry.agent_id == "new"
    print("REDIS_NONFINITE_REWARD_OK")


def test_snapshot_save_fsyncs_before_replace(tmp):
    """#2018: a rename can be durable while the snapshot bytes are not."""
    from ml.conductor import registry_store as store_mod

    store = store_mod.RegistryStore(tmp)
    calls = []
    real_fsync, real_replace = store_mod.os.fsync, store_mod.os.replace

    def record_fsync(fd):
        calls.append("fsync")
        return real_fsync(fd)

    def record_replace(src, dst):
        calls.append("replace")
        return real_replace(src, dst)

    store_mod.os.fsync, store_mod.os.replace = record_fsync, record_replace
    try:
        store.write_snapshot({"total": 1, "alive": 1, "agents": [{"agent_id": "a"}]})
    finally:
        store_mod.os.fsync, store_mod.os.replace = real_fsync, real_replace
    assert "fsync" in calls, calls
    assert calls.index("fsync") < calls.index("replace"), calls
    if os.name != "nt":
        # The rename's directory entry is flushed after it, on POSIX.
        assert calls.count("fsync") >= 2, calls
        assert calls[-1] == "fsync", calls
    print("SNAPSHOT_FSYNC_OK")


def test_churn_tick_survives_a_held_registry_lock(tmp):
    """#2014: a peer's long save must not end the run from churn.tick."""
    from ml.conductor.churn import ChurnManager
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=4, client=client)
    lock = BlockingLock()
    client.locks[backend._lock_name] = lock
    assert lock.acquire()  # a peer holds the registry lock
    try:
        churn = ChurnManager(backend, arrivals_per_minute=100000)
        assert churn.tick(1.0) == []
    finally:
        lock.release()
    print("CHURN_LOCK_CONTENTION_OK")


def test_record_episode_survives_a_held_registry_lock(tmp):
    """#2014: a lost counter update must not kill the agent task."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=2, client=client)
    backend.register("a", "linear")
    lock = BlockingLock()
    client.locks[backend._lock_name] = lock
    assert lock.acquire()
    try:
        backend.record_episode("a", 2.5)
    finally:
        lock.release()
    print("RECORD_EPISODE_CONTENTION_OK")


def test_refused_churn_expiry_is_retried(tmp):
    """#2141: a busy mark_dead keeps the lifetime row so tick retries it."""
    from ml.conductor.churn import ChurnManager
    from ml.conductor.registry import Registry
    from ml.conductor.registry_backend import RegistryBusy

    class BusyOnceRegistry(Registry):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.refused = 0

        def mark_dead(self, agent_id):
            if self.refused == 0:
                self.refused += 1
                raise RegistryBusy("registry lock is held by a peer")
            return super().mark_dead(agent_id)

    reg = BusyOnceRegistry(os.path.join(tmp, "busy-churn"), max_agents=2)
    churn = ChurnManager(reg, arrivals_per_minute=0, top_up_per_tick=0)
    reg.register("a", "linear")
    churn._lifetimes["a"] = 1
    assert churn.report_episode("a") is False
    assert reg.get("a").alive is True, "a refused expiry marked the row dead"
    assert "a" in churn._lifetimes, "the refused expiry dropped its lifetime row"
    churn.tick(1.0)
    assert reg.get("a").alive is False
    assert "a" not in churn._lifetimes
    print("CHURN_EXPIRY_RETRY_OK")


def test_maybe_start_defers_instead_of_retiring(tmp):
    """#2014: contention after a claim keeps the row for the retry pass."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(tmp, max_agents=2, client=client)
    runner = {
        "env_factory": lambda aid: None,
        "policy_fn": lambda obs, aid: 0,
        "weight": 1,
    }
    cond = Conductor(
        os.path.join(tmp, "defer"),
        max_agents=2,
        arrivals_per_minute=0,
        runners=[runner],
        registry_backend=backend,
        resume=False,
    )
    backend.register("a", "linear")
    lock = LimitedLock(limit=1)  # the claim gets the lock, the next call does not
    client.locks[backend._lock_name] = lock
    started = asyncio.run(cond._maybe_start("a"))
    assert started is False
    assert "a" in cond._deferred_starts
    assert backend.get("a").alive is True, "a busy start retired a healthy row"
    # The lease keeps the row out of claimable_agents, so the deferred set is
    # what lets the retry pass find it again.
    assert backend.claimable_agents() == []
    lock.limit = 100
    asyncio.run(cond._retry_unclaimed())
    assert "a" not in cond._deferred_starts
    print("MAYBE_START_DEFERS_OK")


def test_resume_claim_busy_start_is_deferred(tmp):
    """#2139: a busy start after the resume claim is retried, not stranded."""
    from ml.conductor.redis_registry import RedisRegistry

    async def scenario():
        client = FakeRedis()
        backend = RedisRegistry(
            os.path.join(tmp, "stranded"), max_agents=4, client=client
        )
        backend.register("a", "linear")
        cond = Conductor(
            tmp,
            max_agents=4,
            arrivals_per_minute=0,
            runners=[_runner()],
            registry_backend=backend,
            url="ws://localhost:9",
        )
        lock = LimitedLock(limit=1)  # the resume claim only
        client.locks[backend._lock_name] = lock
        await cond._resume_live_entries()
        assert "a" in cond._deferred_starts, cond._deferred_starts
        entry = backend.get("a")
        assert entry.alive and not cond.supervisor.has_agent("a")
        lock.limit = 100
        await cond._retry_unclaimed()
        assert cond.supervisor.has_agent("a")
        assert "a" not in cond._deferred_starts
        await cond.supervisor.stop_all()

    asyncio.run(scenario())
    print("RESUME_CLAIM_BUSY_DEFERRED_OK")


def test_failed_start_retries_a_busy_retire(tmp):
    """#2139: a claimed row whose retire was refused is retried, not stranded."""

    def exploding_env(agent_id):
        raise RuntimeError("env factory failed")

    async def scenario():
        from ml.conductor.redis_registry import RedisRegistry

        client = FakeRedis()
        backend = RedisRegistry(
            os.path.join(tmp, "failed-start"), max_agents=4, client=client
        )
        cond = Conductor(
            tmp,
            max_agents=4,
            arrivals_per_minute=0,
            runners=[
                {
                    "env_factory": exploding_env,
                    "policy_fn": lambda obs, aid: 0,
                    "weight": 1,
                }
            ],
            registry_backend=backend,
            resume=False,
            url="ws://localhost:9",
        )
        backend.register("a", "linear")
        lock = LimitedLock(limit=2)  # claim and set_agent_type pass, mark_dead does not
        client.locks[backend._lock_name] = lock
        assert await cond._maybe_start("a") is False
        assert "a" in cond._deferred_starts
        assert backend.get("a").alive is True
        lock.limit = 100
        await cond._retry_unclaimed()
        retired = backend.get("a")
        assert retired is not None and retired.alive is False
        assert "a" not in cond._deferred_starts
        await cond.supervisor.stop_all()

    asyncio.run(scenario())
    print("FAILED_START_BUSY_RETIRE_OK")


def test_deferred_resume_keeps_offset_and_checkpoint(tmp):
    """#2142: the retry path resumes the row's episodes and saved weights."""
    from ml.conductor.redis_registry import RedisRegistry

    async def scenario():
        client = FakeRedis()
        base = os.path.join(tmp, "deferred-resume")
        regdir = os.path.join(base, "shared")
        backend = RedisRegistry(regdir, max_agents=4, client=client)
        os.makedirs(regdir, exist_ok=True)
        ckpt = os.path.join(regdir, "a.pt")
        with open(ckpt, "w") as f:
            f.write("saved weights")
        backend.register("a", "linear", checkpoint=ckpt)
        for _ in range(5):
            backend.record_episode("a", 1.0)
        cond = Conductor(
            base,
            max_agents=4,
            arrivals_per_minute=0,
            runners=[_runner()],
            registry_backend=backend,
            url="ws://localhost:9",
        )
        restarts = []
        real_restart = cond.supervisor.restart_agent

        async def counting_restart(agent_id, *args, **kwargs):
            restarts.append(agent_id)
            return await real_restart(agent_id, *args, **kwargs)

        cond.supervisor.restart_agent = counting_restart
        lock = LimitedLock(limit=1)  # the claim, then set_agent_type is refused
        client.locks[backend._lock_name] = lock
        await cond._resume_live_entries()
        assert "a" in cond._deferred_starts
        lock.limit = 100
        await cond._retry_unclaimed()
        task = cond.supervisor._tasks["a"]
        assert task.episodes == 5, task.episodes
        assert restarts == ["a"], restarts
        await cond.supervisor.stop_all()

    asyncio.run(scenario())
    print("DEFERRED_RESUME_KEEPS_OFFSET_OK")


def test_startup_defers_a_busy_registry_lock(tmp):
    """#2143: a peer's save at construction defers startup instead of ending it."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    base = os.path.join(tmp, "startup-busy")
    seeder = RedisRegistry(os.path.join(base, "shared"), max_agents=2, client=client)
    seeder.register("a", "linear")
    seeder.save()
    backend = RedisRegistry(os.path.join(base, "shared"), max_agents=2, client=client)
    lock = BlockingLock()
    client.locks[backend._lock_name] = lock
    assert lock.acquire()  # a peer holds the registry lock
    try:
        cond = Conductor(base, max_agents=2, registry_backend=backend)
        assert cond._startup_registry_pending is True
        assert cond._pending_resume == []
    finally:
        lock.release()
    # The run loop replays the startup sequence before any agent starts.
    asyncio.run(cond.run(duration_seconds=0))
    assert cond._startup_registry_pending is False
    assert cond._pending_resume == ["a"]
    print("STARTUP_BUSY_DEFERRED_OK")


def test_startup_replay_does_not_repeat_a_reset(tmp):
    """#2143: a replay resumes at the refused step, not at the reset."""
    from ml.conductor.redis_registry import RedisRegistry

    class CountingRegistry(RedisRegistry):
        resets = 0
        retires = 0

        def reset_state(self, mode="none"):
            type(self).resets += 1
            return super().reset_state(mode)

        def retire_orphans(self):
            type(self).retires += 1
            return super().retire_orphans()

    client = FakeRedis()
    base = os.path.join(tmp, "startup-replay")
    backend = CountingRegistry(
        os.path.join(base, "shared"), max_agents=2, client=client
    )
    lock = LimitedLock(limit=1)  # the reset gets the lock, retire_orphans does not
    client.locks[backend._lock_name] = lock
    cond = Conductor(
        base, max_agents=2, registry_backend=backend, resume=False, reset="all"
    )
    assert CountingRegistry.resets == 1
    assert CountingRegistry.retires == 1
    assert cond._startup_registry_pending is True
    lock.limit = 100
    asyncio.run(cond.run(duration_seconds=0))
    assert CountingRegistry.resets == 1, "the replay repeated the reset"
    assert CountingRegistry.retires == 2
    print("STARTUP_REPLAY_RESUMES_OK")


def test_deferred_restart_failure_is_retried(tmp):
    """#2139: a failed resume restart with a busy retire is retried, not hidden."""
    from ml.conductor.redis_registry import RedisRegistry

    async def scenario():
        client = FakeRedis()
        regdir = os.path.join(tmp, "restart-defer")
        backend = RedisRegistry(regdir, max_agents=4, client=client)
        os.makedirs(regdir, exist_ok=True)
        ckpt = os.path.join(regdir, "a.pt")
        with open(ckpt, "w") as f:
            f.write("weights")
        backend.register("a", "linear", checkpoint=ckpt)
        cond = Conductor(
            tmp,
            max_agents=4,
            arrivals_per_minute=0,
            runners=[_runner()],
            registry_backend=backend,
            url="ws://localhost:9",
        )
        calls = {"restart": 0}
        real_restart = cond.supervisor.restart_agent

        async def failing_once(agent_id, *args, **kwargs):
            calls["restart"] += 1
            if calls["restart"] == 1:
                return False
            return await real_restart(agent_id, *args, **kwargs)

        cond.supervisor.restart_agent = failing_once
        lock = LimitedLock(limit=2)  # claim and set_agent_type pass, mark_dead does not
        client.locks[backend._lock_name] = lock
        await cond._resume_live_entries()
        assert "a" in cond._deferred_starts
        # The stopped task's slot must not hide the queued row.
        assert "a" not in cond._agent_slots
        lock.limit = 100
        await cond._retry_unclaimed()
        assert "a" not in cond._deferred_starts
        assert cond.supervisor.has_agent("a")
        assert calls["restart"] == 2, calls
        await cond.supervisor.stop_all()

    asyncio.run(scenario())
    print("DEFERRED_RESTART_RETRY_OK")


def test_startup_wave_stops_at_a_full_shared_registry(tmp):
    """#2035: a peer filling the registry must not end the other's run."""
    from ml.conductor.redis_registry import RedisRegistry

    class FakeEnv:
        async def reset(self):
            await asyncio.sleep(0)
            return {"obs": 0}

        async def step(self, action):
            await asyncio.sleep(0)
            return {"obs": 1}, 1.0, True, {}

        async def close(self):
            pass

    def runner():
        return {
            "env_factory": lambda aid: FakeEnv(),
            "policy_fn": lambda obs, aid: 0,
            "weight": 1,
        }

    async def run_pair():
        client = FakeRedis()
        cap = 4
        conds = [
            Conductor(
                os.path.join(tmp, f"c{rank}"),
                max_agents=cap,
                arrivals_per_minute=0,
                runners=[runner()],
                registry_backend=RedisRegistry(
                    os.path.join(tmp, "shared"), max_agents=cap, client=client
                ),
                resume=False,
                url="ws://localhost:9",
            )
            for rank in (0, 1)
        ]
        results = await asyncio.gather(
            *(c.run(duration_seconds=0.3, wave_size=1, wave_delay=0.0) for c in conds),
            return_exceptions=True,
        )
        for cond in conds:
            await cond.supervisor.stop_all()
        return results

    results = asyncio.run(run_pair())
    failures = [result for result in results if isinstance(result, BaseException)]
    assert failures == [], failures
    print("STARTUP_WAVE_CAP_OK")


def test_redis_contained_checkpoint_on_every_read(tmp):
    """A tampered row must not leak an out-of-tree checkpoint (#2128, #2192)."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(os.path.join(tmp, "contain"), max_agents=5, client=client)
    backend.register("a0", "linear")
    row = json.loads(client.hget(backend._agents_key, "a0"))
    row["checkpoint"] = os.path.join(tmp, "victim.pt")
    client.hset(backend._agents_key, "a0", json.dumps(row))
    assert backend.get("a0").checkpoint_path is None
    assert backend.set_agent_type("a0", "linear").checkpoint_path is None
    assert backend.snapshot()["agents"][0]["checkpoint"] is None
    assert backend.register("a0", "linear").checkpoint_path is None
    assert backend.mark_dead("a0").checkpoint_path is None
    assert backend.remove("a0").checkpoint_path is None
    print("REDIS_CONTAINED_READS_OK")


def test_redis_legacy_created_at_is_stable(tmp):
    """A row without created_at must not look like a new incarnation (#2151)."""
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(
        os.path.join(tmp, "legacy-created"), max_agents=5, client=client
    )
    row = {
        "agent_id": "legacy",
        "agent_type": "linear",
        "branch": "experimental",
        "checkpoint": "",
        "episodes": 40,
        "total_reward": 10.0,
        "alive": True,
    }
    client.hset(backend._agents_key, "legacy", json.dumps(row))
    client.rpush(backend._order_key, "legacy")
    first = backend.snapshot()["agents"][0]["created_at"]
    second = backend.snapshot()["agents"][0]["created_at"]
    assert first == second, (first, second)
    print("REDIS_LEGACY_CREATED_AT_STABLE_OK")


def test_redis_torn_hash_value_is_retired(tmp):
    """A hash value that is not JSON leaves with its order entry (#2152)."""
    from ml.conductor import registry as registry_mod
    from ml.conductor.redis_registry import RedisRegistry

    client = FakeRedis()
    backend = RedisRegistry(os.path.join(tmp, "torn-hash"), max_agents=5, client=client)
    saved_cap = registry_mod.REGISTRY_HISTORY_CAP
    registry_mod.REGISTRY_HISTORY_CAP = 2
    try:
        client.hset(backend._agents_key, "junk", "[not json")
        client.rpush(backend._order_key, "junk")
        for i in range(3):
            backend.register(f"d{i}", "linear")
            backend.mark_dead(f"d{i}")
        assert "junk" not in client.hgetall(backend._agents_key)
        assert "junk" not in client.lrange(backend._order_key, 0, -1)
    finally:
        registry_mod.REGISTRY_HISTORY_CAP = saved_cap
    print("REDIS_TORN_HASH_RETIRED_OK")


def test_lineage_parent_id_keeps_leading_space(tmp):
    """A legal id with a leading space must round-trip unchanged (#2155)."""
    reg = Registry(os.path.join(tmp, "lineage-space"), max_agents=5)
    reg.register(" root", "linear")
    reg.register("root", "linear")
    reg.register("child", "linear", parent_id=" root")
    reg.save()
    assert reg._store.load_lineage("child")["parent_id"] == " root"
    print("LINEAGE_PARENT_ID_ROUNDTRIP_OK")


def test_reclaim_stops_inflight_restart(tmp):
    """A restart in flight must not resurrect a row a peer reclaimed (#2160)."""

    class SlowCloseEnv:
        def __init__(self, close_gate, closing):
            self._n = 0
            self._close_gate = close_gate
            self._closing = closing

        async def reset(self):
            await asyncio.sleep(0)
            self._n = 0
            return {"obs": 0}

        async def step(self, action):
            await asyncio.sleep(0)
            self._n += 1
            return ({"obs": self._n}, 1.0, True, {})

        async def close(self):
            self._closing.set()
            await self._close_gate.wait()

    async def scenario():
        close_gate = asyncio.Event()
        closing = asyncio.Event()
        cond = Conductor(
            os.path.join(tmp, "reclaim-restart"),
            max_agents=2,
            arrivals_per_minute=0,
            runners=[
                {
                    "env_factory": lambda aid: SlowCloseEnv(close_gate, closing),
                    "policy_fn": lambda o, a: 0,
                    "weight": 1,
                }
            ],
            url="ws://localhost:9",
            resume=False,
        )
        cond.registry.register("a", "linear")
        assert await cond._maybe_start("a") is True
        real_claim = cond.registry.claim_agent
        lost = {"done": False}

        def claim(agent_id, owner_id):
            if agent_id == "a" and lost["done"]:
                return False
            return real_claim(agent_id, owner_id)

        cond.registry.claim_agent = claim
        restart = asyncio.ensure_future(cond.supervisor.restart_agent("a"))
        await asyncio.wait_for(closing.wait(), 5.0)
        lost["done"] = True
        await cond._reclaim_lease()
        close_gate.set()
        assert await asyncio.wait_for(restart, 10.0) is False
        assert not cond.supervisor.has_agent("a")
        assert sum(v.count("a") for v in cond.mixer._floor_agents.values()) == 0
        await cond.supervisor.stop_all()

    asyncio.run(scenario())
    print("RECLAIM_STOPS_RESTART_OK")


def test_deferred_dead_row_is_not_restarted(tmp):
    """#2139: a dead row left in the deferred queue gets no second task."""

    async def scenario():
        cond = Conductor(
            tmp,
            max_agents=2,
            arrivals_per_minute=0,
            runners=[_runner()],
            resume=False,
            url="ws://localhost:9",
        )
        cond.registry.register("a", "linear")
        cond.registry.mark_dead("a")
        cond._deferred_starts["a"] = 0
        await cond._retry_unclaimed()
        assert not cond.supervisor.has_agent("a")
        assert "a" not in cond._deferred_starts
        await cond.supervisor.stop_all()

    asyncio.run(scenario())
    print("DEFERRED_DEAD_ROW_NOT_RESTARTED_OK")


if __name__ == "__main__":
    test_default_path(tempfile.mkdtemp())
    test_default_without_redis_package(tempfile.mkdtemp())
    test_injected_backend(tempfile.mkdtemp())
    test_env_selection(tempfile.mkdtemp())
    test_redis_backend_with_fake(tempfile.mkdtemp())
    test_entries_are_read_only(tempfile.mkdtemp())
    test_set_agent_type_is_a_transition(tempfile.mkdtemp())
    test_backends_share_persistence_policy(tempfile.mkdtemp())
    test_lineage_parent_id_round_trips_unicode(tempfile.mkdtemp())
    test_redis_load_validates_rows(tempfile.mkdtemp())
    test_redis_url_uses_shared_constant(tempfile.mkdtemp())
    test_created_at_round_trips(tempfile.mkdtemp())
    test_redis_torn_rows_are_skipped(tempfile.mkdtemp())
    test_redis_history_is_capped(tempfile.mkdtemp())
    test_redis_history_retires_invalid_live_row(tempfile.mkdtemp())
    test_redis_load_replaces_torn_row(tempfile.mkdtemp())
    test_redis_load_repair_keeps_the_owner(tempfile.mkdtemp())
    test_redis_mutations_skip_torn_rows(tempfile.mkdtemp())
    test_redis_deeply_nested_rows_are_skipped(tempfile.mkdtemp())
    test_redis_order_has_no_duplicates(tempfile.mkdtemp())
    test_redis_uses_shared_row_decoder(tempfile.mkdtemp())
    test_redis_register_torn_row_is_skipped(tempfile.mkdtemp())
    test_redis_save_skips_non_dict_rows(tempfile.mkdtemp())
    test_redis_save_renews_the_lock(tempfile.mkdtemp())
    test_legacy_reward_overflow_is_rejected_at_load(tempfile.mkdtemp())
    test_redis_capacity_count_tolerates_non_dict_row(tempfile.mkdtemp())
    test_redis_role_pool_tolerates_broken_rows(tempfile.mkdtemp())
    test_decoder_requires_boolean_alive()
    test_decoder_requires_string_checkpoint()
    test_file_backend_skips_malformed_decoder_rows(tempfile.mkdtemp())
    test_redis_backend_skips_malformed_decoder_rows(tempfile.mkdtemp())
    test_redis_raw_rows_skip_malformed_checkpoints(tempfile.mkdtemp())
    test_checkpoint_traversal_stays_inside(tempfile.mkdtemp())
    test_redis_reset_cell_removes_snapshot_checkpoints(tempfile.mkdtemp())
    test_file_backend_skips_non_finite_rows(tempfile.mkdtemp())
    test_redis_hash_skips_non_finite_rows(tempfile.mkdtemp())
    test_redis_capacity_ignores_string_alive(tempfile.mkdtemp())
    test_decoder_rejects_unsafe_agent_id()
    test_file_backend_lineage_stays_inside(tempfile.mkdtemp())
    test_redis_lineage_stays_inside(tempfile.mkdtemp())
    test_lineage_copy_is_atomic(tempfile.mkdtemp())
    test_concurrent_snapshot_saves_keep_one_snapshot(tempfile.mkdtemp())
    test_snapshot_save_fsyncs_before_replace(tempfile.mkdtemp())
    test_churn_tick_survives_a_held_registry_lock(tempfile.mkdtemp())
    test_record_episode_survives_a_held_registry_lock(tempfile.mkdtemp())
    test_refused_churn_expiry_is_retried(tempfile.mkdtemp())
    test_maybe_start_defers_instead_of_retiring(tempfile.mkdtemp())
    test_resume_claim_busy_start_is_deferred(tempfile.mkdtemp())
    test_failed_start_retries_a_busy_retire(tempfile.mkdtemp())
    test_deferred_resume_keeps_offset_and_checkpoint(tempfile.mkdtemp())
    test_startup_defers_a_busy_registry_lock(tempfile.mkdtemp())
    test_startup_replay_does_not_repeat_a_reset(tempfile.mkdtemp())
    test_deferred_restart_failure_is_retried(tempfile.mkdtemp())
    test_deferred_dead_row_is_not_restarted(tempfile.mkdtemp())
    test_startup_wave_stops_at_a_full_shared_registry(tempfile.mkdtemp())
    test_windows_device_names_are_rejected(tempfile.mkdtemp())
    test_windows_invalid_characters_are_rejected(tempfile.mkdtemp())
    test_registry_reserved_ids_are_rejected(tempfile.mkdtemp())
    test_case_variant_ids_are_rejected(tempfile.mkdtemp())
    test_reset_survives_torn_agent_shapes(tempfile.mkdtemp())
    test_conductor_reset_survives_torn_registry(tempfile.mkdtemp())
    test_shared_registry_resume_is_owned(tempfile.mkdtemp())
    test_owner_lease(tempfile.mkdtemp())
    test_ownerless_live_row_is_claimable(tempfile.mkdtemp())
    test_owner_lease_reconciles_after_lapse(tempfile.mkdtemp())
    test_no_resume_retires_orphans(tempfile.mkdtemp())
    test_peer_owned_row_is_not_reloaded(tempfile.mkdtemp())
    test_file_backend_keeps_non_finite_reward_row(tempfile.mkdtemp())
    test_redis_backend_keeps_non_finite_reward_row(tempfile.mkdtemp())
    test_redis_contained_checkpoint_on_every_read(tempfile.mkdtemp())
    test_redis_legacy_created_at_is_stable(tempfile.mkdtemp())
    test_redis_torn_hash_value_is_retired(tempfile.mkdtemp())
    test_lineage_parent_id_keeps_leading_space(tempfile.mkdtemp())
    test_reclaim_stops_inflight_restart(tempfile.mkdtemp())
    print("REGISTRY_BACKEND_OK")

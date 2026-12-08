"""Runtime coverage for the opt-in Redis registry backend (#1249).

Run from the repo root with redis-py installed:
    pip install -r requirements-redis.txt
    python tests/test_registry_redis_client.py

A RESP peer runs in this process, so no Redis service is needed. Redis-py stays
opt-in: outside CI the module skips with REDIS_CLIENT_SKIPPED when it is not
installed, while CI fails because the redis-client job installs it.
"""

import hashlib
import os
import socket
import sys
import tempfile
import threading

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

try:
    import redis
except ImportError:
    if os.environ.get("CI"):
        # The redis-client CI job installs requirements-redis.txt, so a missing
        # import there is a broken install, not an optional local skip.
        raise SystemExit(
            "REDIS_CLIENT_MISSING: requirements-redis.txt is installed in CI"
        ) from None
    print("REDIS_CLIENT_SKIPPED")
    sys.exit(0)


def _bulk(value):
    if value is None:
        return b"$-1\r\n"
    if isinstance(value, str):
        value = value.encode()
    return b"$" + str(len(value)).encode() + b"\r\n" + value + b"\r\n"


def _array(values):
    return b"*" + str(len(values)).encode() + b"\r\n" + b"".join(values)


class MiniRedis:
    """A loopback RESP peer that serves just the registry's commands."""

    def __init__(self):
        self.hashes = {}
        self.lists = {}
        self.scripts = set()
        self.commands = set()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.thread = threading.Thread(target=self._accept_loop, daemon=True)
        self.thread.start()

    def close(self):
        self.sock.close()
        self.thread.join(timeout=5)

    def _accept_loop(self):
        try:
            while True:
                conn, _ = self.sock.accept()
                worker = threading.Thread(target=self._serve, args=(conn,), daemon=True)
                worker.start()
        except OSError:
            return

    def _read(self, stream):
        line = stream.readline()
        if not line:
            return None
        if not line.startswith(b"*"):
            raise ValueError("unexpected RESP frame: " + repr(line))
        parts = []
        for _ in range(int(line[1:])):
            header = stream.readline()
            if not header.startswith(b"$"):
                raise ValueError("unexpected bulk header: " + repr(header))
            size = int(header[1:])
            parts.append(stream.read(size))
            stream.read(2)
        return [part.decode("utf-8", "replace") for part in parts]

    def _serve(self, conn):
        resp3 = False
        with conn, conn.makefile("rb") as stream:
            while True:
                try:
                    parts = self._read(stream)
                except (OSError, ValueError):
                    return
                if parts is None:
                    return
                name = parts[0].upper()
                self.commands.add(name)
                reply = self._reply(name, parts, resp3)
                if name == "HELLO" and len(parts) > 1 and parts[1] == "3":
                    resp3 = True
                try:
                    conn.sendall(reply)
                except OSError:
                    return

    def _reply(self, name, parts, resp3):
        args = parts[1:]
        if name in ("CLIENT", "SELECT"):
            return b"+OK\r\n"
        if name == "PING":
            return b"+PONG\r\n"
        if name == "HELLO":
            return (
                b"%3\r\n$6\r\nserver\r\n$5\r\nredis\r\n$7\r\nversion\r\n$5\r\n7.2.0"
                b"\r\n$5\r\nproto\r\n:3\r\n"
            )
        if name == "SET":
            key, token = args[0], args[1]
            if "NX" in [a.upper() for a in args[2:]] and key in self.hashes:
                return b"$-1\r\n" if not resp3 else b"_\r\n"
            self.hashes[key] = {"__lock__": token.encode()}
            return b"+OK\r\n"
        if name == "SCRIPT":
            script = args[1].encode()
            sha = hashlib.sha1(script).hexdigest()
            self.scripts.add(sha)
            return _bulk(sha.encode())
        if name == "EVALSHA":
            if args[0] not in self.scripts:
                return b"-NOSCRIPT No matching script. Please use EVAL.\r\n"
            self.hashes.pop(args[2], None)
            return b":1\r\n"
        if name == "HSET":
            key, field, value = args[0], args[1], args[2]
            bucket = self.hashes.setdefault(key, {})
            new = field not in bucket
            bucket[field] = value.encode()
            return b":1\r\n" if new else b":0\r\n"
        if name == "HGET":
            value = self.hashes.get(args[0], {}).get(args[1])
            if value is None:
                return b"_\r\n" if resp3 else b"$-1\r\n"
            return _bulk(value)
        if name == "HGETALL":
            pairs = sorted(self.hashes.get(args[0], {}).items())
            flat = [part for pair in pairs for part in (_bulk(pair[0]), _bulk(pair[1]))]
            if resp3:
                return b"%" + str(len(pairs)).encode() + b"\r\n" + b"".join(flat)
            return _array(flat)
        if name == "RPUSH":
            bucket = self.lists.setdefault(args[0], [])
            bucket.extend(value.encode() for value in args[1:])
            return b":" + str(len(bucket)).encode() + b"\r\n"
        if name == "LRANGE":
            bucket = self.lists.get(args[0], [])
            start, end = int(args[1]), int(args[2])
            if end < 0:
                end += len(bucket)
            return _array([_bulk(value) for value in bucket[start : end + 1]])
        if name == "LREM":
            bucket = self.lists.get(args[0], [])
            before = len(bucket)
            value = args[2].encode()
            self.lists[args[0]] = [item for item in bucket if item != value]
            return b":" + str(before - len(self.lists[args[0]])).encode() + b"\r\n"
        if name == "HDEL":
            bucket = self.hashes.get(args[0], {})
            removed = 1 if bucket.pop(args[1], None) is not None else 0
            return b":" + str(removed).encode() + b"\r\n"
        if name == "DEL":
            removed = 0
            for key in args:
                if key in self.hashes:
                    del self.hashes[key]
                    removed += 1
                if key in self.lists:
                    del self.lists[key]
                    removed += 1
            return b":" + str(removed).encode() + b"\r\n"
        raise AssertionError("unhandled Redis command: " + repr(parts))


def run():
    from ml.conductor.registry_backend import (
        BACKEND_ENV,
        REDIS_URL_ENV,
        create_registry_backend,
    )
    from ml.conductor.redis_registry import RedisRegistry

    peer = MiniRedis()
    saved = {key: os.environ.get(key) for key in (BACKEND_ENV, REDIS_URL_ENV)}
    try:
        os.environ[BACKEND_ENV] = "redis"
        os.environ[REDIS_URL_ENV] = f"redis://127.0.0.1:{peer.port}/0"
        with tempfile.TemporaryDirectory() as root:
            first_dir = os.path.join(root, "first")
            second_dir = os.path.join(root, "second")
            backend = create_registry_backend(first_dir, max_agents=2)
            assert isinstance(backend, RedisRegistry), type(backend)
            assert isinstance(backend._client, redis.Redis), type(backend._client)
            backend.register("a1", "linear")
            backend.save()
            assert os.path.isfile(os.path.join(first_dir, "registry", "registry.json"))

            restored = create_registry_backend(second_dir, max_agents=2)
            snapshot_path = os.path.join(first_dir, "registry", "registry.json")
            restored.load(snapshot_path)
            assert restored.get("a1") is not None
            assert restored.alive_agents(), restored.snapshot()
            assert restored.snapshot()["total"] == 1

            restored.remove("a1")
            assert restored.get("a1") is None
            restored.reset_state("all")
            backend._client.close()
            restored._client.close()
        expected = {
            "CLIENT",
            "SET",
            "EVALSHA",
            "SCRIPT",
            "HGETALL",
            "HGET",
            "HSET",
            "RPUSH",
            "LRANGE",
            "HDEL",
            "LREM",
            "DEL",
        }
        missing = sorted(expected - peer.commands)
        assert not missing, "commands not exercised: " + ", ".join(missing)
        print("REDIS_CLIENT_RUNTIME_OK")
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        peer.close()


if __name__ == "__main__":
    run()

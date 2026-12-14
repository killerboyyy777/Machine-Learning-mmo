"""Dashboard exposure tests (#1146, #1579): loopback bind, subscriber quota, framing.

Run from the repo root:  python tests/test_dashboard_exposure.py
The test needs no live server. A child interpreter probes the bind flags. The
test compiles the stream method out of server.py with a gated queue.
"""

import ast
import io
import os
import subprocess
import sys
import threading
import time
import types

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(BASE, "src")
sys.path.insert(0, ROOT)
import server as srv  # noqa: E402

SRC = os.path.join(ROOT, "server.py")


def bind_probe(extra_env):
    env = dict(os.environ)
    env.pop("TEXTMMO_HTTP_HOST", None)
    env.update(extra_env)
    env["PROBE_SRC"] = ROOT
    code = (
        "import os, sys; sys.path.insert(0, os.environ['PROBE_SRC']);"
        " import server as s;"
        " print(s.HOST, s.GM_HOST, s.HTTP_HOST, s.parse_args([]).http_host,"
        " s.parse_args(['--http-host', '0.0.0.0']).http_host)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip().splitlines()[-1].split()


def test_bind_defaults():
    game, gm, host, default, flag = bind_probe({})
    assert (game, gm, host, default) == (
        "0.0.0.0",
        "127.0.0.1",
        "127.0.0.1",
        "127.0.0.1",
    )
    assert flag == "0.0.0.0"
    _, _, from_env, _, _ = bind_probe({"TEXTMMO_HTTP_HOST": "0.0.0.0"})
    assert from_env == "0.0.0.0"
    print("DASHBOARD_BIND_OK")


class GateQueue:
    made = []

    def __init__(self, size):
        self.size = size
        self.gate = threading.Event()
        GateQueue.made.append(self)

    def get(self, timeout=None):
        self.gate.wait(timeout)
        raise BrokenPipeError()


class QueueEmpty(Exception):
    pass


class Stub:
    def __init__(self, peer):
        self.path = "/api/activity/stream?since=0"
        self.headers = {}
        self.client_address = (peer, 12345)
        self.wfile = io.BytesIO()
        self.close_connection = False
        self.status = None
        self.error = None

    def send_response(self, code):
        self.status = code

    def send_header(self, key, value):
        pass

    def end_headers(self):
        pass

    def send_error(self, code, *args, **kwargs):
        self.status = code

    def run(self, method):
        try:
            method(self)
        except Exception as exc:
            self.error = exc


def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def stream_namespace():
    with open(SRC, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    start = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "start_dashboard"
    )
    handler = next(
        n for n in start.body if isinstance(n, ast.ClassDef) and n.name == "Handler"
    )
    method = next(
        n
        for n in handler.body
        if isinstance(n, ast.FunctionDef) and n.name == "_serve_activity_stream"
    )
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    ns = dict(srv.__dict__)
    ns.update(
        {
            "ACTIVITY_STREAM_MAX_SECONDS": 60,
            "ACTIVITY_STREAM_SIZE": 8,
            "ACTIVITY_STREAM_MAX_SUBSCRIBERS": 16,
            "ACTIVITY_STREAM_MAX_PER_CLIENT": 2,
            "activity_subscribers": [],
            "_activity_peer_counts": {},
            "_activity_subscribers_lock": threading.Lock(),
            "command_log": [],
            "activity_seq": 0,
            "queue": types.SimpleNamespace(Queue=GateQueue, Empty=QueueEmpty),
        }
    )
    exec(compile(module, SRC, "exec"), ns)
    return ns


def start_viewer(method, peer):
    stub = Stub(peer)
    thread = threading.Thread(target=stub.run, args=(method,))
    thread.start()
    return stub, thread


def test_activity_stream_per_client_quota():
    GateQueue.made = []
    ns = stream_namespace()
    method = ns["_serve_activity_stream"]
    held = [start_viewer(method, "127.0.0.1") for _ in range(2)]
    assert wait_until(
        lambda: len(ns["activity_subscribers"]) == 2
        and all(stub.status == 200 for stub, _ in held)
    ), "local viewers did not subscribe"

    refused = Stub("127.0.0.1")
    refused.run(method)
    assert refused.status == 503, refused.status
    assert len(ns["activity_subscribers"]) == 2

    other, other_thread = start_viewer(method, "127.0.0.2")
    assert wait_until(
        lambda: len(ns["activity_subscribers"]) == 3 and other.status == 200
    ), "a second peer was blocked"
    assert ns["_activity_peer_counts"] == {
        "127.0.0.1": 2,
        "127.0.0.2": 1,
    }, ns["_activity_peer_counts"]

    for q in GateQueue.made:
        q.gate.set()
    for _, thread in held + [(other, other_thread)]:
        thread.join(timeout=2.0)
        assert not thread.is_alive()
    for stub, _ in held + [(other, None), (refused, None)]:
        assert stub.error is None, stub.error
    assert ns["activity_subscribers"] == [], ns["activity_subscribers"]
    assert ns["_activity_peer_counts"] == {}, ns["_activity_peer_counts"]

    again, again_thread = start_viewer(method, "127.0.0.1")
    assert wait_until(
        lambda: len(ns["activity_subscribers"]) == 1 and again.status == 200
    ), "released slot was not reusable"
    GateQueue.made[-1].gate.set()
    again_thread.join(timeout=2.0)
    assert not again_thread.is_alive()
    assert again.error is None, again.error
    print("ACTIVITY_PEER_QUOTA_OK")


class HeaderStub:
    def __init__(self):
        self.headers = {}
        self.wfile = io.BytesIO()

    def send_response(self, code):
        self.status = code

    def send_header(self, key, value):
        self.headers[key] = value

    def end_headers(self):
        pass


def handler_method(name):
    with open(SRC, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    start = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "start_dashboard"
    )
    handler = next(
        n for n in start.body if isinstance(n, ast.ClassDef) and n.name == "Handler"
    )
    method = next(
        n for n in handler.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    ns = dict(srv.__dict__)
    exec(compile(module, SRC, "exec"), ns)
    return ns[name]


def test_responses_refuse_framing():
    send = handler_method("_send")
    for body, content_type in (
        (b"<html></html>", "text/html; charset=utf-8"),
        (b"{}", "application/json"),
    ):
        stub = HeaderStub()
        send(stub, body, content_type)
        assert stub.headers.get("X-Frame-Options") == "DENY", stub.headers
        assert (
            stub.headers.get("Content-Security-Policy") == "frame-ancestors 'none'"
        ), stub.headers
        assert stub.wfile.getvalue() == body
    print("DASHBOARD_FRAMING_OK")


def test_exposure_wiring():
    with open(SRC, encoding="utf-8") as fh:
        src = fh.read()
    assert 'os.environ.get("TEXTMMO_HTTP_HOST", "127.0.0.1")' in src
    assert '"--http-host"' in src
    assert "HTTP_HOST, HTTP_PORT = _args.http_host, _args.http_port" in src
    assert 'elif path == "/metrics" and METRICS_ENABLED:' in src
    for rel, token in (
        ("README.md", "TEXTMMO_HTTP_HOST"),
        ("SECURITY.md", "--http-host"),
        ("compose.yaml", 'TEXTMMO_HTTP_HOST: "0.0.0.0"'),
        (".github/workflows/docker.yml", "--env TEXTMMO_HTTP_HOST=0.0.0.0"),
    ):
        with open(os.path.join(BASE, rel), encoding="utf-8") as fh:
            assert token in fh.read(), rel
    print("EXPOSURE_WIRING_OK")


if __name__ == "__main__":
    test_bind_defaults()
    test_activity_stream_per_client_quota()
    test_responses_refuse_framing()
    test_exposure_wiring()
    print("DASHBOARD_EXPOSURE_OK")

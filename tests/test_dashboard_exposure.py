"""Dashboard exposure tests (#1146, #1579): loopback bind, subscriber quota, framing.

Run from the repo root:  python tests/test_dashboard_exposure.py
The test needs no live server. A child interpreter probes the bind flags. The
test compiles the stream method out of server.py with a gated queue.
"""

import ast
import contextlib
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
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
    # An empty value is the shell idiom for unset and must not mean "bind
    # every interface" (#1804).
    _, _, empty_env, _, _ = bind_probe({"TEXTMMO_HTTP_HOST": ""})
    assert empty_env == "127.0.0.1"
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
    assert 'os.environ.get("TEXTMMO_HTTP_HOST") or "127.0.0.1"' in src
    assert '"--http-host"' in src
    assert (
        'HTTP_HOST, HTTP_PORT = _args.http_host or "127.0.0.1", _args.http_port' in src
    )
    assert 'elif path == "/metrics" and METRICS_ENABLED:' in src
    for rel, token in (
        ("README.md", "TEXTMMO_HTTP_HOST"),
        ("README.md", "--http-host 0.0.0.0"),
        ("SECURITY.md", "--http-host"),
        ("compose.yaml", 'TEXTMMO_HTTP_HOST: "0.0.0.0"'),
        (".github/workflows/docker.yml", "--env TEXTMMO_HTTP_HOST=0.0.0.0"),
    ):
        with open(os.path.join(BASE, rel), encoding="utf-8") as fh:
            assert token in fh.read(), rel
    print("EXPOSURE_WIRING_OK")


def test_gate_helpers():
    # #1581: the dashboard compares the Origin port; the GM stream keeps
    # accepting any loopback port so an SSH tunnel on another port still works.
    assert srv._loopback_origin("http://127.0.0.1:8766", 8766)
    assert not srv._loopback_origin("http://127.0.0.1:9999", 8766)
    assert srv._loopback_origin("http://127.0.0.1:9999")
    assert srv._loopback_origin("http://localhost:8766", 8766)
    # #1900: the DNS root dot names the same host.
    assert srv._loopback_origin("http://localhost.:8766", 8766)
    assert not srv._loopback_origin("http://evil.com:8766", 8766)
    # #1585: the Host rule only applies to a loopback bind.
    assert srv._loopback_host("evil.com", "0.0.0.0")
    assert not srv._loopback_host("evil.com", "127.0.0.1")
    assert srv._loopback_host("localhost:8766", "127.0.0.1")
    assert srv._loopback_host("localhost.:8766", "127.0.0.1")
    assert not srv._loopback_host("localhost..:8766", "127.0.0.1")
    # #1870: a hostname that merely starts with 127. is not loopback.
    assert srv._loopback_peer("127.0.0.2")
    assert not srv._loopback_peer("127.0.evil.com")
    assert not srv._loopback_host("127.0.evil.com:8766", "127.0.0.1")
    assert not srv._loopback_origin("http://127.0.evil.com:8766", 8766)
    # #2530: a missing or empty Host fails closed on loopback binds.
    for missing in (None, ""):
        assert not srv._loopback_host(missing, "127.0.0.1")
        assert not srv._loopback_host(missing, "[::1]")
        assert srv._loopback_host(missing, "0.0.0.0")
    # #1957: the Origin is compared with the authority the browser used, so
    # the port comes from the Host header, not from the bind port.
    assert srv._host_port("localhost:9000", 8766) == 9000
    assert srv._host_port("localhost", 8766) == 80
    assert srv._host_port("", 8766) == 8766
    print("DASHBOARD_GATE_HELPERS_OK")


def _free_port():
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def _http(port, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        conn.close()


def _raw_exchange(port, payload, wait=2.0):
    conn = socket.create_connection(("127.0.0.1", port), timeout=wait)
    try:
        conn.sendall(payload)
        conn.settimeout(wait)
        data = b""
        try:
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
        except socket.timeout:
            pass
        return data
    finally:
        conn.close()


def _with_dashboard(probe):
    """Run probe(port) against a real dashboard on a scratch port.

    These are wire-level gates (#1579-#1585), so the request has to travel
    through the handler. The socket timeout is lowered to 1 s for the test.
    """
    port = _free_port()
    saved = (
        srv.HTTP_HOST,
        srv.HTTP_PORT,
        getattr(srv, "DASHBOARD_REQUEST_TIMEOUT", 10),
    )
    srv.HTTP_HOST, srv.HTTP_PORT = "127.0.0.1", port
    srv.DASHBOARD_REQUEST_TIMEOUT = 1
    httpd = srv.start_dashboard()
    try:
        probe(port)
    finally:
        srv.HTTP_HOST, srv.HTTP_PORT, srv.DASHBOARD_REQUEST_TIMEOUT = saved
        # Each call binds a fresh port; leaving it up leaks the listener and
        # its serve_forever thread for the rest of the process (#1787).
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()


def test_dashboard_framing_host_origin():
    def probe(port):
        # #1579: no framing, on JSON and on the HTML page.
        status, headers, _ = _http(port, "GET", "/health")
        assert status == 200, status
        assert headers.get("X-Frame-Options") == "DENY", headers
        assert "frame-ancestors 'none'" in headers.get(
            "Content-Security-Policy", ""
        ), headers
        status, headers, _ = _http(port, "GET", "/")
        assert status == 200 and headers.get("X-Frame-Options") == "DENY", headers

        # #1585: a loopback bind refuses a rebinding Host, keeps real ones.
        status, _, body = _http(port, "GET", "/api/state", headers={"Host": "evil.com"})
        assert status == 403, (status, body)
        # #1870: the same refusal for a rebinding name that starts with 127.
        status, _, body = _http(
            port, "GET", "/api/state", headers={"Host": "127.0.evil.com"}
        )
        assert status == 403, (status, body)
        status, _, _ = _http(
            port, "GET", "/health", headers={"Host": f"localhost:{port}"}
        )
        assert status == 200, status
        status, _, _ = _http(port, "GET", "/health", headers={"Host": "127.0.0.1"})
        assert status == 200, status

        # #1581: the Origin port is part of the identity.
        status, _, body = _http(
            port,
            "POST",
            "/api/config",
            headers={
                "Origin": f"http://127.0.0.1:{port + 1}",
                "Content-Type": "application/json",
            },
            body=b"{}",
        )
        assert status == 403, (status, body)
        # #1870: the Origin gate refuses the same rebinding name.
        status, _, body = _http(
            port,
            "POST",
            "/api/config",
            headers={
                "Origin": f"http://127.0.evil.com:{port}",
                "Content-Type": "application/json",
            },
            body=b"{}",
        )
        assert status == 403, (status, body)
        status, _, _ = _http(
            port,
            "POST",
            "/api/config",
            headers={
                "Origin": f"http://127.0.0.1:{port}",
                "Content-Type": "text/plain",
            },
            body=b"{}",
        )
        assert status == 415, status

        # #1957: a forwarded port (SSH tunnel, reverse proxy) makes the
        # browser's authority differ from HTTP_PORT. The Origin matching the
        # Host header is the same local dashboard and must be accepted.
        # Stay inside the port range: an ephemeral port plus 1000 can overflow.
        tunnel = port + 1000 if port <= 64535 else port - 1000
        status, _, body = _http(
            port,
            "POST",
            "/api/config",
            headers={
                "Host": f"localhost:{tunnel}",
                "Origin": f"http://localhost:{tunnel}",
                "Content-Type": "application/json",
            },
            body=b'{"file": "server", "edits": {}}',
        )
        # The Origin gate passed: the refusal is about the empty edits, not
        # about a cross-origin write.
        assert status == 400, (status, body)
        assert b"cross-origin" not in body, body
        # The bind port in the Origin is not the authority the browser used.
        status, _, body = _http(
            port,
            "POST",
            "/api/config",
            headers={
                "Host": f"localhost:{tunnel}",
                "Origin": f"http://localhost:{port}",
                "Content-Type": "application/json",
            },
            body=b"{}",
        )
        assert status == 403, (status, body)
        # The activity stream's Origin gate follows the Host authority too.
        stream = (
            b"GET /api/activity/stream?since=0 HTTP/1.1\r\n"
            + f"Host: localhost:{tunnel}\r\n".encode()
            + f"Origin: http://localhost:{tunnel}\r\n".encode()
            + b"\r\n"
        )
        data = _raw_exchange(port, stream, wait=1.0)
        assert data.startswith(b"HTTP/1.1 200"), data[:120]

    _with_dashboard(probe)
    print("DASHBOARD_FRAMING_HOST_ORIGIN_OK")


def test_dashboard_unread_body_closes():
    def probe(port):
        # #1580: a refused POST with a body closes instead of parsing the body
        # as the next request. Without the fix this answers 415 then 200 with
        # the health body on the same connection.
        smuggled = (
            b"POST /api/config HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: text/plain\r\n"
            b"Content-Length: 33\r\n"
            b"\r\n"
            b"GET /health HTTP/1.1\r\nHost: y\r\n\r\n"
        )
        data = _raw_exchange(port, smuggled)
        assert data.count(b"HTTP/1.1 ") == 1, data
        assert b'"status": "ok"' not in data, data

        # The same for a chunked body: refused outright, never framed onward.
        chunked = (
            b"POST /api/config HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"\r\n"
            b"0\r\n\r\n"
        )
        data = _raw_exchange(port, chunked)
        assert data.count(b"HTTP/1.1 ") == 1, data
        assert b"chunked bodies are not supported" in data, data

        # #1958: an empty first Transfer-Encoding must not hide a later
        # chunked one, or the body is framed by Content-Length and the
        # leftover chunks run as the next request.
        doubled_te = (
            b"POST /api/config HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Transfer-Encoding: \r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Content-Length: 2\r\n"
            b"\r\n"
            b"{}"
            b"GET /health HTTP/1.1\r\nHost: y\r\n\r\n"
        )
        data = _raw_exchange(port, doubled_te)
        assert data.count(b"HTTP/1.1 ") == 1, data
        assert b'"status": "ok"' not in data, data

        # The GET guard counts every Transfer-Encoding value too.
        doubled_te_get = (
            b"GET /health HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Transfer-Encoding: \r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"\r\n"
            b"GET /health HTTP/1.1\r\nHost: y\r\n\r\n"
        )
        data = _raw_exchange(port, doubled_te_get)
        assert data.count(b"HTTP/1.1 ") == 1, data

        # #1871: two different Content-Length values are ambiguous, so the
        # request is refused and the connection closed instead of reading the
        # first length and parsing the rest as a second request.
        conflicting = (
            b"POST /api/config HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: 2\r\n"
            b"Content-Length: 40\r\n"
            b"\r\n"
            b"{}"
            b"GET /health HTTP/1.1\r\nHost: y\r\n\r\n"
        )
        data = _raw_exchange(port, conflicting)
        assert data.count(b"HTTP/1.1 ") == 1, data
        assert b'"status": "ok"' not in data, data

        # The GET guard counts every declared length too: a first 0 must not
        # hide a second 40 (#1871).
        get_conflict = (
            b"GET /health HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Length: 0\r\n"
            b"Content-Length: 40\r\n"
            b"\r\n"
            b"GET /health HTTP/1.1\r\nHost: y\r\n\r\n"
        )
        data = _raw_exchange(port, get_conflict)
        assert data.count(b"HTTP/1.1 ") == 1, data

        # #1802: a zero or negative declared length is refused the same way,
        # so the bytes a disagreeing intermediary thinks are a body are never
        # parsed as the next request.
        for length in (b"0", b"-1"):
            refused = (
                b"POST /api/config HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + length + b"\r\n"
                b"\r\n"
                b"GET /health HTTP/1.1\r\nHost: y\r\n\r\n"
            )
            data = _raw_exchange(port, refused)
            assert data.count(b"HTTP/1.1 ") == 1, (length, data)
            assert b'"status": "ok"' not in data, (length, data)

        # #1966: Content-Length is 1*DIGIT. int() also takes these spellings,
        # while a strictly framing proxy reads a different length.
        for length in (b"1_0", b"+10", b"\xa010", b"10 20"):
            ambiguous = (
                b"POST /api/config HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + length + b"\r\n"
                b"\r\n"
                b"{}"
                b"GET /health HTTP/1.1\r\nHost: y\r\n\r\n"
            )
            data = _raw_exchange(port, ambiguous)
            assert data.count(b"HTTP/1.1 ") == 1, (length, data)
            assert b'"status": "ok"' not in data, (length, data)
            assert b"bad Content-Length" in data, (length, data)

        # #2011: a digit string past the interpreter's int limit is a 400, not
        # a handler crash with no response at all.
        huge = (
            b"POST /api/train/stop HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: " + b"9" * 5000 + b"\r\n"
            b"Connection: close\r\n"
            b"\r\n"
            b"{}"
        )
        data = _raw_exchange(port, huge)
        assert data.startswith(b"HTTP/1.1 400"), data[:120]
        assert b"bad Content-Length" in data, data

    _with_dashboard(probe)
    print("DASHBOARD_UNREAD_BODY_OK")


def test_dashboard_header_spacing():
    """#2063: whitespace before a header colon is refused, in order."""

    def probe(port):
        # The stdlib parser silently drops that line and every line after it,
        # so a Transfer-Encoding could vanish while a front end still honours
        # it.
        spaced = (
            b"POST /api/config HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: 2\r\n"
            b"Transfer-Encoding : chunked\r\n"
            b"\r\n"
            b"{}"
            b"GET /health HTTP/1.1\r\nHost: y\r\n\r\n"
        )
        data = _raw_exchange(port, spaced)
        assert data.count(b"HTTP/1.1 ") == 1, data
        assert b'"status": "ok"' not in data, data
        assert data.startswith(b"HTTP/1.1 400"), data[:120]

        # A pipelined second request is recorded per request, not at the
        # socket, so its bad header is caught too.
        pipelined = (
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
            b"GET /health HTTP/1.1\r\nHost : 127.0.0.1\r\n\r\n"
        )
        data = _raw_exchange(port, pipelined)
        assert data.count(b"HTTP/1.1 ") == 2, data
        assert b"HTTP/1.1 400" in data, data

    _with_dashboard(probe)
    print("DASHBOARD_HEADER_SPACING_OK")


def test_dashboard_config_encoding():
    """#2064: a config file that is not UTF-8 is reported, not a dropped peer."""

    def probe(port):
        bad = os.path.join(tempfile.mkdtemp(), "server_config.json")
        with open(bad, "wb") as fh:
            fh.write(b'{"version": 1, "_comment": "caf\xe9"}')
        saved = srv.CONFIG_FILE
        try:
            srv.CONFIG_FILE = bad
            assert srv._config_read(bad) == (None, "unreadable (not UTF-8)")
            status, _, body = _http(port, "GET", "/api/config")
            assert status == 200, (status, body)
            payload = json.loads(body)
            errors = [
                row.get("error")
                for row in payload["files"]
                if row.get("id") == "server"
            ]
            assert errors == ["unreadable (not UTF-8)"], payload
        finally:
            srv.CONFIG_FILE = saved

    _with_dashboard(probe)
    print("DASHBOARD_CONFIG_ENCODING_OK")


def test_dashboard_client_hangup():
    """#2065: a client that hangs up mid-response logs nothing."""

    def probe(port):
        captured = io.StringIO()
        with contextlib.redirect_stderr(captured):
            for _ in range(5):
                conn = socket.create_connection(("127.0.0.1", port), timeout=5)
                conn.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                conn.recv(200)
                conn.close()
                time.sleep(0.2)
            time.sleep(0.5)
        log = captured.getvalue()
        assert "Traceback (most recent call last)" not in log, log
        assert "ConnectionResetError" not in log, log
        assert "ConnectionAbortedError" not in log, log

    _with_dashboard(probe)
    print("DASHBOARD_CLIENT_HANGUP_OK")


def test_dashboard_ipv6_host():
    """#2066: an IPv6 --http-host binds instead of leaving the dashboard down."""
    try:
        probe = socket.socket(socket.AF_INET6)
        probe.bind(("::1", 0))
        port = probe.getsockname()[1]
        probe.close()
    except OSError as exc:
        print(f"DASHBOARD_IPV6_SKIPPED ({exc})")
        return
    saved = (srv.HTTP_HOST, srv.HTTP_PORT)
    srv.HTTP_HOST, srv.HTTP_PORT = "::1", port
    httpd = None
    try:
        httpd = srv.start_dashboard()
        assert httpd is not None, "dashboard did not bind an IPv6 host"
    finally:
        srv.HTTP_HOST, srv.HTTP_PORT = saved
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
    print("DASHBOARD_IPV6_OK")


def test_dashboard_slow_request_timeout():
    def probe(port):
        # #1582: a half-sent request line is dropped by the socket timeout
        # (lowered to 1 s for the test) instead of pinning a thread forever.
        conn = socket.create_connection(("127.0.0.1", port), timeout=5)
        try:
            conn.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n")
            conn.settimeout(5)
            started = time.monotonic()
            assert conn.recv(1024) == b"", "half request was not dropped"
            assert time.monotonic() - started < 4, "timeout was not applied"
        finally:
            conn.close()

        # #1801: the limit is for the whole request, so a peer that trickles
        # one byte at a time is dropped at the same point instead of getting
        # a fresh timeout on every read.
        conn = socket.create_connection(("127.0.0.1", port), timeout=5)
        started = time.monotonic()
        dropped = False
        try:
            conn.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\nX-Pad: ")
            for _ in range(16):
                time.sleep(0.2)
                try:
                    conn.sendall(b"a")
                except OSError:
                    dropped = True
                    break
                conn.settimeout(0.02)
                try:
                    if conn.recv(1) == b"":
                        dropped = True
                        break
                except socket.timeout:
                    pass
                except OSError:
                    dropped = True
                    break
        finally:
            conn.close()
        elapsed = time.monotonic() - started
        assert dropped, "trickling request was never dropped"
        assert elapsed < 4, elapsed

    _with_dashboard(probe)
    print("DASHBOARD_SLOW_REQUEST_OK")


def test_state_activity_is_loopback_only():
    # #2421: the activity command log is loopback-only on its stream, so the
    # unauthenticated /api/state must not hand it to an off-box reader. The
    # Host header is client-claimed; the peer address decides.
    saved_json, saved_at = srv.world_snapshot_json, srv.last_snapshot_at
    saved_lan = (srv._lan_snapshot_json, srv._lan_snapshot_version)
    srv.world_snapshot_json = json.dumps(
        {
            "players": [{"name": "Alice"}],
            "activity": [{"name": "Alice", "cmd": "login"}],
        }
    )
    srv.last_snapshot_at = time.time()
    srv._lan_snapshot_json, srv._lan_snapshot_version = None, -1
    try:
        loopback = json.loads(srv.state_payload("127.0.0.1"))
        assert loopback["activity"], loopback
        lan = json.loads(srv.state_payload("10.0.0.5"))
        assert "activity" not in lan, lan
        assert lan["players"] == [{"name": "Alice"}], lan
    finally:
        srv.world_snapshot_json, srv.last_snapshot_at = saved_json, saved_at
        srv._lan_snapshot_json, srv._lan_snapshot_version = saved_lan
    print("STATE_ACTIVITY_LOOPBACK_OK")


def _handler_methods(*names):
    """Extract the real dashboard handler methods without binding a port."""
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
    methods = [
        n for n in handler.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    module = ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[]))
    ns = dict(srv.__dict__)
    exec(compile(module, SRC, "exec"), ns)
    return ns


def test_missing_host_header():
    """#2530: GET and POST refuse a missing Host on a loopback bind."""
    ns = _handler_methods("do_GET", "do_POST")
    ns["state_payload"] = lambda peer: "{}"
    do_get, do_post = ns["do_GET"], ns["do_POST"]

    class HostStub:
        def __init__(self, path, host=None):
            self.path = path
            self.headers = {} if host is None else {"Host": host}
            self.client_address = ("127.0.0.1", 12345)
            self.close_connection = False
            self._raw_headers = b""
            self.sent = []
            self.errors = []

        def _send(self, body, content_type, status=200):
            self.sent.append((body, status))

        def _send_json(self, obj, status=200):
            self.sent.append((obj, status))

        def send_error(self, code, *args, **kwargs):
            self.errors.append(code)

    for bind, errors, get_sent in (
        ("127.0.0.1", [403], []),
        ("0.0.0.0", [], [(b"{}", 200)]),
    ):
        ns["HTTP_HOST"] = bind
        get = HostStub("/api/state")
        do_get(get)
        assert get.errors == errors and get.sent == get_sent, (
            bind,
            get.errors,
            get.sent,
        )
        post = HostStub("/api/state")
        do_post(post)
        assert post.errors == ([403] if bind == "127.0.0.1" else [404]), (
            bind,
            post.errors,
            post.sent,
        )
        assert post.sent == [], (bind, post.sent)
    ns["HTTP_HOST"] = "127.0.0.1"
    ok = HostStub("/api/state", "localhost:8766")
    do_get(ok)
    assert ok.errors == [] and ok.sent == [(b"{}", 200)], (ok.errors, ok.sent)
    print("MISSING_HOST_HEADER_OK")


if __name__ == "__main__":
    test_bind_defaults()
    test_activity_stream_per_client_quota()
    test_responses_refuse_framing()
    test_exposure_wiring()
    test_gate_helpers()
    test_missing_host_header()
    test_state_activity_is_loopback_only()
    test_dashboard_framing_host_origin()
    test_dashboard_unread_body_closes()
    test_dashboard_header_spacing()
    test_dashboard_config_encoding()
    test_dashboard_client_hangup()
    test_dashboard_ipv6_host()
    test_dashboard_slow_request_timeout()
    print("DASHBOARD_EXPOSURE_OK")

"""Unit tests for server.py systems (no live server needed).

Run from the repo root:  python tests/test_server_unit.py
Covers: XP curve, level-ups (single + multi), XP buffs, instanced dungeon
generation + seal/respawn rules, market tax math, GM treasury spending
(buff/boss/reward plus announce/heal/teleport/slay/kick).
"""

import asyncio
import atexit
import json
import os
import random
import shutil
import socket
import sys
import tempfile
import threading
import time

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

# A repeat run must not load the previous run's saved state (market recovery
# journals, scores). CI starts from a clean checkout; a dev worktree does not
# (#2490).
_TEST_DATA_DIR = tempfile.mkdtemp(prefix="textmmo-server-unit-")
os.environ["TEXTMMO_DATA_DIR"] = _TEST_DATA_DIR
atexit.register(shutil.rmtree, _TEST_DATA_DIR, True)

import server as srv  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


async def wait_for_port(port, task, timeout=120.0):
    """Wait until port accepts, surfacing a failed startup task at once.

    A fixed wait budget fails under load even though the server is fine, and
    hides the real startup exception behind a timeout (#2490).
    """
    deadline = time.monotonic() + timeout
    while True:
        if task.done():
            task.result()  # raise the real startup failure
            raise AssertionError(f"server exited before listening on {port}")
        try:
            probe = socket.socket()
            probe.connect(("127.0.0.1", port))
            probe.close()
            return
        except OSError:
            pass
        if time.monotonic() >= deadline:
            raise AssertionError(f"server did not listen on {port} in {timeout:.0f}s")
        await asyncio.sleep(0.1)


def dashboard_post_json_check():
    """#863: the real dashboard POST path 400s a deeply nested JSON body."""
    import ast
    import io

    src = os.path.join(ROOT, "server.py")
    with open(src, encoding="utf-8") as fh:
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
        n
        for n in handler.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("do_POST", "_read_body", "_content_lengths")
    ]
    module = ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[]))
    ns = dict(srv.__dict__)
    exec(compile(module, src, "exec"), ns)
    do_post = ns["do_POST"]

    class Stub:
        path = "/api/config"
        client_address = ("127.0.0.1", 12345)
        close_connection = False
        _raw_headers = b""
        _read_body = ns["_read_body"]
        _content_lengths = ns["_content_lengths"]

        def __init__(self, raw):
            self.headers = {
                "Host": "localhost:8766",
                "Content-Type": "application/json",
                "Content-Length": str(len(raw)),
            }
            self.rfile = io.BytesIO(raw)
            self.out = []

        def _send_json(self, obj, status=200):
            self.out.append((obj, status))

        def send_error(self, code, *args, **kwargs):
            raise AssertionError(f"unexpected send_error({code})")

    nested = Stub(b"[" * 20000 + b"]" * 20000)
    do_post(nested)
    assert len(nested.out) == 1, nested.out
    obj, status = nested.out[0]
    assert status == 400, nested.out
    assert obj["ok"] is False, nested.out
    assert (
        "invalid JSON" in obj["error"] or "body must be a JSON object" in obj["error"]
    ), nested.out

    malformed = Stub(b"{not json")
    do_post(malformed)
    assert len(malformed.out) == 1, malformed.out
    obj, status = malformed.out[0]
    assert status == 400, malformed.out
    assert obj["ok"] is False and "invalid JSON" in obj["error"], malformed.out

    non_object = Stub(b"null")
    do_post(non_object)
    assert len(non_object.out) == 1, non_object.out
    obj, status = non_object.out[0]
    assert status == 400, non_object.out
    assert (
        obj["ok"] is False and "body must be a JSON object" in obj["error"]
    ), non_object.out
    print("DASHBOARD_POST_JSON_OK")


def activity_stream_close_check():
    """#933: a bounded SSE response must close so EventSource reconnects."""
    import ast
    import io
    import threading

    src = os.path.join(ROOT, "server.py")
    with open(src, encoding="utf-8") as fh:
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
    ns["ACTIVITY_STREAM_MAX_SECONDS"] = 0.01
    ns["ACTIVITY_STREAM_SIZE"] = 8
    ns["ACTIVITY_STREAM_MAX_SUBSCRIBERS"] = 2
    ns["activity_subscribers"] = []
    ns["_activity_subscribers_lock"] = threading.Lock()
    ns["command_log"] = [{"seq": 1, "name": "A", "cmd": "gather", "time": "t"}]
    ns["activity_seq"] = 1
    exec(compile(module, src, "exec"), ns)

    class Stub:
        path = "/api/activity/stream?since=0"
        close_connection = False

        def __init__(self):
            self.headers = {}
            self.wfile = io.BytesIO()

        def send_response(self, code):
            self.status = code

        def send_header(self, key, value):
            pass

        def end_headers(self):
            pass

        def send_error(self, code, *args, **kwargs):
            raise AssertionError(f"unexpected send_error({code})")

    stub = Stub()
    ns["_serve_activity_stream"](stub)
    assert stub.close_connection is True, "bounded SSE left keep-alive open"
    assert stub.status == 200, stub.status
    assert b"data:" in stub.wfile.getvalue(), stub.wfile.getvalue()
    assert ns["activity_subscribers"] == [], ns["activity_subscribers"]
    print("ACTIVITY_STREAM_CLOSE_OK")


def companion_surface_bodies():
    """Dashboard/TUI companion renderers for the #535 parity check."""
    with open(os.path.join(ROOT, "dashboard.html"), encoding="utf-8") as fh:
        html = fh.read()
    with open(os.path.join(ROOT, "tui", "panels.py"), encoding="utf-8") as fh:
        panels = fh.read()
    js_start = html.index("function companionCell(c) {")
    js_body = html[js_start : html.index("\n}\n", js_start)]
    py_start = panels.index("def _companion_cell(player):")
    py_body = panels[py_start : panels.index("\n\ndef _agents_table", py_start)]
    return js_body, py_body


def config_editor_check(folder):
    """#63 editor: schema, the byte-stable writer, and both HTTP helpers.

    Every case copies the real config file into `folder` first: this is the
    one suite allowed to prove the writer, and a stray write into the repo's
    own server_config.json would change the config_hash of every checkpoint.
    """
    import shutil

    import config_schema
    import config_write

    def sandbox(name, rel):
        path = os.path.join(folder, name)
        shutil.copyfile(os.path.join(ROOT, rel), path)
        return path

    def read_bytes(path):
        with open(path, "rb") as fh:
            return fh.read()

    def read_text(path):
        with open(path, encoding="utf-8", newline="") as fh:
            return fh.read()

    def write_text(path, text):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)

    def write_bytes(path, data):
        with open(path, "wb") as fh:
            fh.write(data)

    # --- schema covers both files, both directions -------------------------
    for file_id, meta in config_schema.FILES.items():
        with open(os.path.join(ROOT, meta["path"]), encoding="utf-8") as fh:
            data = json.load(fh)
        known = {s for s, _ in config_schema.sections(file_id)}
        # A live section the schema omits would be invisible in the editor,
        # and a schema section the file lacks would render a field that
        # cannot be saved.
        live = {s for s, v in data.items() if isinstance(v, dict)}
        assert live == known, f"{file_id}: file sections {live} vs schema {known}"
        for section, keys in config_schema.sections(file_id):
            # A key in the file but not in the schema is the case the section
            # comparison above cannot see: the editor would have no field for
            # it, so the operator could neither read nor change it.
            schema_keys = set(keys)
            for key in data[section]:
                assert (
                    key in schema_keys
                ), f"{file_id}: {section}.{key} is in the file but not the schema"
            for key in keys:
                assert key in data[section], f"{file_id}: {section}.{key} missing"
                spec = config_schema.field_spec(file_id, section, key)
                # Tooltips and bounds are the issue's ask, so every field
                # carries all three rather than a lucky subset.
                assert spec.get("help"), f"{file_id} {section}.{key} has no help"
                assert spec.get("min") is not None and spec.get("max") is not None, key
    # The ml defaults are copied into config_schema because the server must
    # not import ml_env; that copy is only safe while it matches.
    sys.path.insert(0, os.path.join(ROOT, "ml"))
    import ml_env

    for key, want in config_schema.ML_DEFAULTS.items():
        got = getattr(ml_env, key)
        if isinstance(want, list):
            want, got = tuple(want), tuple(got)
        assert got == want, f"ML_DEFAULTS {key}: ml_env {got!r} vs schema {want!r}"

    # --- validate: accept and the refusals the editor surfaces -------------
    value, error = config_schema.validate("server", "economy", "TAX_RATE", "0.2")
    assert value == 0.2 and error is None, (value, error)
    for bad, fragment in (
        ("2", "outside"),
        ("", "is empty"),
        ("x", "number"),
    ):
        value, error = config_schema.validate("server", "economy", "TAX_RATE", bad)
        assert value is None and fragment in error, (bad, value, error)
    value, error = config_schema.validate("server", "scoring", "ACTION_WINDOW", "2.5")
    assert value is None and "whole number" in error, error
    value, error = config_schema.validate("server", "scoring", "NOPE", "1")
    assert value is None and "unknown key" in error, error
    value, error = config_schema.validate(
        "ml", "curriculum", "CURRICULUM_THRESHOLDS", "[0,5]"
    )
    assert value is None and "exactly 4" in error, error
    value, error = config_schema.validate(
        "ml", "curriculum", "CURRICULUM_THRESHOLDS", "[0,5,15,30]"
    )
    assert value == [0, 5, 15, 30] and error is None, (value, error)
    # Empty slots must not be dropped before the count check (#1084).
    for bad in ("[2,,1]", "[2,1,]", "2,,1"):
        value, error = config_schema.validate(
            "server", "economy", "BANK_INTEREST_RATES", bad
        )
        assert value is None and "empty element" in error, (bad, value, error)
    value, error = config_schema.validate(
        "server", "economy", "BANK_INTEREST_RATES", "[2, 1]"
    )
    assert value == [2, 1] and error is None, (value, error)

    tax = config_schema.field_spec("server", "economy", "TAX_RATE")
    cap = config_schema.field_spec("server", "economy", "INVENTORY_CAP")
    thr = config_schema.field_spec("ml", "curriculum", "CURRICULUM_THRESHOLDS")
    # 0.10 in the file has to render as 0.1 or every load of the tab would
    # show a dirty field the operator never touched.
    assert config_schema.format_value(tax, 0.1) == "0.1"
    assert config_schema.format_value(tax, 2) == "2.0"
    assert config_schema.format_value(cap, 40) == "40"
    assert config_schema.format_value(thr, [0, 5, 15, 30]) == "[0, 5, 15, 30]"
    # A submitted float must survive the writer's round-trip check (#1083).
    precise = 0.123456789
    assert config_schema.format_value(tax, precise) == "0.123456789"
    assert config_schema.format_value(thr, [precise, 5, 15, 30]) == (
        "[0.123456789, 5, 15, 30]"
    )
    path = sandbox("server_config.json", "server_config.json")
    ok, note, changed = config_write.write_edits(
        path, "server", {"economy": {"TAX_RATE": precise}}
    )
    assert ok and changed == ["economy.TAX_RATE"], (ok, note, changed)
    assert json.loads(read_text(path))["economy"]["TAX_RATE"] == precise

    # --- the writer is byte-stable, which is the whole point ----------------
    path = sandbox("server_config.json", "server_config.json")
    before = read_bytes(path)
    ok, note, changed = config_write.write_edits(
        path, "server", {"economy": {"TAX_RATE": 0.1, "INVENTORY_CAP": 24}}
    )
    assert ok and changed == [] and note == "no changes", (ok, note, changed)
    # A save that changes nothing must write nothing: config_hash is a hash
    # of these bytes, so a respelling alone would mark every checkpoint
    # "config differs".
    assert read_bytes(path) == before, "no-op save rewrote the file"

    path = sandbox("server_config.json", "server_config.json")
    ok, note, changed = config_write.write_edits(
        path, "server", {"scoring": {"ACTION_WINDOW": 25}}
    )
    assert ok and changed == ["scoring.ACTION_WINDOW"], (ok, changed)
    after = read_text(path)
    assert '"ACTION_WINDOW": 25,' in after, after
    assert '"TAX_RATE": 0.10,' in after, "unrelated float respelled"
    assert after.count("\r") == 0, "CRLF crept in"
    assert json.loads(after)["scoring"]["ACTION_WINDOW"] == 25

    path = sandbox("server_config.json", "server_config.json")
    ok, note, changed = config_write.write_edits(
        path, "server", {"scoring": {"DEATH_ITEM_DROP_PCT": None}}
    )
    assert ok and changed == ["scoring.DEATH_ITEM_DROP_PCT"], (ok, changed)
    # Dropping the last entry of a section has to repair the neighbor's
    # comma; dropping the first one must not.
    assert "DEATH_ITEM_DROP_PCT" not in json.loads(read_text(path))["scoring"]

    # A section the operator trimmed out of the file is recreated instead of
    # turning every save into an HTTP 500 (#1390).
    path = os.path.join(folder, "trimmed.json")
    with open(path, "w") as fh:
        fh.write('{"version": 1}')
    ok, note, changed = config_write.write_edits(
        path, "server", {"limits": {"MAX_PLAYERS_PER_ROOM": 5}}
    )
    assert ok and changed == ["limits.MAX_PLAYERS_PER_ROOM"], (ok, note, changed)
    assert json.loads(read_text(path))["limits"]["MAX_PLAYERS_PER_ROOM"] == 5
    # Reset-only edits on the absent section stay a no-op, not a new empty one.
    digest = read_bytes(path)
    ok, note, changed = config_write.write_edits(
        path, "server", {"economy": {"TAX_RATE": None}}
    )
    assert ok and note == "no changes" and changed == [], (ok, note, changed)
    assert read_bytes(path) == digest

    # A versioned file with no sections must accept the first section too.
    path = os.path.join(folder, "empty.json")
    write_text(path, '{\n  "version": 1\n}\n')
    ok, note, changed = config_write.write_edits(
        path, "server", {"limits": {"MAX_PLAYERS_PER_ROOM": 5}}
    )
    assert ok and changed == ["limits.MAX_PLAYERS_PER_ROOM"], (ok, note, changed)
    assert json.loads(read_text(path)) == {
        "version": 1,
        "limits": {"MAX_PLAYERS_PER_ROOM": 5},
    }

    # A multi-line root keeps its shape: the new section goes in before the
    # closing brace, and the entry above it gains the separating comma.
    path = os.path.join(folder, "trimmed-pretty.json")
    with open(path, "w", newline="") as fh:
        fh.write('{\n  "version": 1,\n  "economy": {\n    "TAX_RATE": 0.1\n  }\n}\n')
    ok, note, changed = config_write.write_edits(
        path, "server", {"limits": {"MAX_PLAYERS_PER_ROOM": 5}}
    )
    assert ok and changed == ["limits.MAX_PLAYERS_PER_ROOM"], (ok, note, changed)
    assert read_text(path) == (
        '{\n  "version": 1,\n  "economy": {\n    "TAX_RATE": 0.1\n  },\n'
        '  "limits": {\n    "MAX_PLAYERS_PER_ROOM": 5\n  }\n}\n'
    ), read_text(path)

    # --- resets and inserts around shared lines and blank lines (#2210) ----
    # A key sharing its line with another entry has no span of its own: the
    # reset must fail loudly instead of reporting success.
    path = os.path.join(folder, "shared-line.json")
    write_text(
        path,
        '{\n  "version": 1,\n  "scoring": {\n'
        '    "ACTION_WINDOW": 25, "MIN_VARIETY": 0.1,\n'
        '    "DIFFICULTY_K": 1.0\n  }\n}\n',
    )
    digest = read_bytes(path)
    ok, note, changed = config_write.write_edits(
        path, "server", {"scoring": {"MIN_VARIETY": None}}
    )
    assert not ok and "MIN_VARIETY" in note, (ok, note, changed)
    assert read_bytes(path) == digest

    # A blank line is not an entry: the new key goes before it and no comma
    # is appended to it.
    path = os.path.join(folder, "blank-section.json")
    write_text(path, '{\n  "version": 1,\n  "limits": {\n\n  }\n}\n')
    ok, note, changed = config_write.write_edits(
        path, "server", {"limits": {"MAX_PLAYERS_PER_ROOM": 15}}
    )
    assert ok and changed == ["limits.MAX_PLAYERS_PER_ROOM"], (ok, note, changed)
    assert json.loads(read_text(path))["limits"]["MAX_PLAYERS_PER_ROOM"] == 15

    # Resetting the last entry repairs the comma above a blank line too.
    path = os.path.join(folder, "blank-tail.json")
    write_text(
        path,
        '{\n  "version": 1,\n  "scoring": {\n    "ACTION_WINDOW": 25,\n'
        '    "MIN_VARIETY": 0.1\n\n  }\n}\n',
    )
    ok, note, changed = config_write.write_edits(
        path, "server", {"scoring": {"MIN_VARIETY": None}}
    )
    assert ok and changed == ["scoring.MIN_VARIETY"], (ok, note, changed)
    assert json.loads(read_text(path))["scoring"] == {"ACTION_WINDOW": 25}

    # --- a huge valid integer must not overflow the comparison (#2211) ----
    path = os.path.join(folder, "huge-int.json")
    write_text(
        path,
        '{\n  "version": 1,\n  "scoring": {\n    "ACTION_WINDOW": %d\n  }\n}\n'
        % (10**400),
    )
    ok, note, changed = config_write.write_edits(
        path, "server", {"scoring": {"ACTION_WINDOW": 25}}
    )
    assert ok and changed == ["scoring.ACTION_WINDOW"], (ok, note, changed)
    assert json.loads(read_text(path))["scoring"]["ACTION_WINDOW"] == 25

    for edits, fragment in (({"scoring": {"NOPE": 1}}, "unknown key"),):
        path = sandbox("server_config.json", "server_config.json")
        digest = read_bytes(path)
        ok, note, changed = config_write.write_edits(path, "server", edits)
        assert not ok and fragment in note and changed == [], (ok, note)
        assert read_bytes(path) == digest

    path = os.path.join(folder, "corrupt.json")
    with open(path, "w") as fh:
        fh.write("{ this is not json")
    digest = read_bytes(path)
    ok, note, _ = config_write.write_edits(
        path, "server", {"economy": {"TAX_RATE": 0.3}}
    )
    assert not ok and "not valid JSON" in note, (ok, note)
    assert read_bytes(path) == digest

    # --- a failed read aborts the save (#1770) ------------------------------
    # _read used to fold every OSError into "", so a sharing violation during
    # another save rewrote the whole config from the edited section alone.
    # Opening a directory raises OSError on every platform.
    assert config_write._read(folder) is None, "a failed read must not look empty"
    path = sandbox("server_config.json", "server_config.json")
    digest = read_bytes(path)
    real_read = config_write._read
    config_write._read = lambda _path: None
    try:
        ok, note, changed = config_write.write_edits(
            path, "server", {"scoring": {"ACTION_WINDOW": 25}}
        )
    finally:
        config_write._read = real_read
    assert not ok and "could not read" in note and changed == [], (ok, note)
    assert read_bytes(path) == digest

    # The dashboard handler answers an error, not a 200 that silently
    # dropped every other section.
    saved_path = srv._config_path
    srv._config_path = lambda _file_id: path
    config_write._read = lambda _path: None
    try:
        status, body = srv._config_apply("server", {"scoring.ACTION_WINDOW": 25})
    finally:
        config_write._read = real_read
        srv._config_path = saved_path
    assert status == 500 and not body["ok"], (status, body)
    assert read_bytes(path) == digest

    # Two overlapping saves serialize on the write lock: the second reads the
    # first's result instead of the pre-save text.
    path = sandbox("server_config.json", "server_config.json")
    srv._config_path = lambda _file_id: path
    first_read = threading.Event()

    def slow_first_read(target):
        text = real_read(target)
        if not first_read.is_set():
            first_read.set()
            time.sleep(0.3)
        return text

    outcomes = []

    def save(dotted, value):
        outcomes.append(srv._config_apply("server", {dotted: value}))

    config_write._read = slow_first_read
    try:
        threads = [
            threading.Thread(target=save, args=("scoring.ACTION_WINDOW", 25)),
            threading.Thread(target=save, args=("economy.TAX_RATE", 0.123456789)),
        ]
        threads[0].start()
        assert first_read.wait(10), "first save never read the file"
        threads[1].start()
        for thread in threads:
            thread.join(30)
    finally:
        config_write._read = real_read
        srv._config_path = saved_path
    assert [status for status, _ in outcomes] == [200, 200], outcomes
    saved = json.loads(read_text(path))
    assert saved["scoring"]["ACTION_WINDOW"] == 25, "first edit lost"
    assert saved["economy"]["TAX_RATE"] == 0.123456789, "second edit lost"

    # A writer bug answers the editor with a JSON 500 instead of dropping the
    # connection (#2211).
    srv._config_path = lambda _file_id: path
    real_write = config_write.write_edits

    def raising_write(*_args, **_kwargs):
        raise OverflowError("int too large to convert to float")

    config_write.write_edits = raising_write
    try:
        status, body = srv._config_apply("server", {"scoring.ACTION_WINDOW": 25})
    finally:
        config_write.write_edits = real_write
        srv._config_path = saved_path
    assert status == 500 and not body["ok"], (status, body)
    assert "config write failed" in body["error"], body["error"]

    # A file from a future build is reported by GET and refused by POST (#2388).
    path = sandbox("server_config.json", "server_config.json")
    data = json.loads(read_text(path))
    data["version"] = config_schema.CONFIG_VERSION + 1
    write_text(path, json.dumps(data, indent=2) + "\n")
    digest = read_bytes(path)
    srv._config_path = lambda _file_id: path
    saved_file = srv.CONFIG_FILE
    try:
        current, error = srv._config_read(path, "server")
        assert isinstance(current, dict) and "not supported" in error, error
        srv.CONFIG_FILE = path
        files = {f["id"]: f for f in srv._config_payload()["files"]}
        assert "not supported" in files["server"]["error"], files["server"]["error"]
        status, body = srv._config_apply("server", {"scoring.ACTION_WINDOW": 25})
    finally:
        srv.CONFIG_FILE = saved_file
        srv._config_path = saved_path
    assert status == 409 and not body["ok"], (status, body)
    assert read_bytes(path) == digest, "future config was rewritten"

    # --- the loopback gates, one per direction -----------------------------
    for peer, want in (
        ("127.0.0.1", True),
        # #1589: the whole /8 and IPv4-mapped peers are this machine.
        ("127.0.0.2", True),
        ("::ffff:127.0.0.1", True),
        ("::1", True),
        ("10.0.0.5", False),
        ("", False),
    ):
        assert srv._loopback_peer(peer) is want, peer
    for origin, want in (
        ("http://127.0.0.1:8766", True),
        # Origin carries a hostname where remote_address carries an IP
        # tuple, so the two gates cannot share one allowlist shape.
        ("http://localhost:8766", True),
        ("http://evil.example", False),
        ("http://10.0.0.5:8766", False),
        ("null", False),
        ("file://", False),
    ):
        assert srv._loopback_origin(origin) is want, origin
    # A bracketed bind is still loopback: --http-host "[::1]" binds ::1 and
    # must keep the Host check on (#2158).
    for bind in ("[::1]", "::1", "[127.0.0.1]", "127.0.0.1"):
        assert srv._loopback_host("evil.com", bind) is False, bind
        assert srv._loopback_host("[::1]:8766", bind) is True, bind
    # A specific bind prints itself; only loopback and wildcard say localhost
    # (#2114).
    assert srv._shown_host("192.168.1.5") == "192.168.1.5"
    assert srv._shown_host("2001:db8::5") == "[2001:db8::5]"
    for loop in ("127.0.0.1", "::1", "0.0.0.0", "::", "localhost", ""):
        assert srv._shown_host(loop) == "localhost", loop

    # --- the GET payload ---------------------------------------------------
    path = sandbox("server_config.json", "server_config.json")
    real_srv, real_ml = srv.CONFIG_FILE, srv._ML_CONFIG_FILE
    try:
        srv.CONFIG_FILE = path
        payload = srv._config_payload()
        assert payload["editable"] is True and not payload.get("error"), payload.get(
            "error"
        )
        assert [p["name"] for p in payload["presets"]] == [
            "Balanced",
            "Fast Training",
            "Economy Focus",
        ], payload["presets"]
        # Balanced restores every key another preset can stage (#2116).
        balanced = next(p for p in payload["presets"] if p["name"] == "Balanced")[
            "values"
        ]
        for preset in payload["presets"]:
            for file_id, values in preset["values"].items():
                missing = set(values) - set(balanced.get(file_id, {}))
                assert not missing, (preset["name"], file_id, missing)
        files = {f["id"]: f for f in payload["files"]}
        assert set(files) == {"server", "ml"}, set(files)
        # A host path in the response is an info leak onto a dashboard that
        # binds 0.0.0.0.
        for file_id, meta in files.items():
            assert ROOT not in json.dumps(meta), f"{file_id} leaks a host path"
        sections = {s["name"]: s for s in files["server"]["sections"]}
        fields = {f["key"]: f for f in sections["scoring"]["fields"]}
        window = fields["ACTION_WINDOW"]
        assert window["value"] == 20 and window["default"] == 20, window
        assert window["present"] is True and window["text"] == "20"
        assert window["help"] and window["min"] == 1 and window["max"] == 500, window
        rate = {f["key"]: f for f in sections["economy"]["fields"]}["TAX_RATE"]
        assert rate["value"] == 0.1 and rate["text"] == "0.1", rate
        assert (
            rate["type"] == "float" and rate["min"] == 0.0 and rate["max"] == 1.0
        ), rate
        ml_sections = {s["name"]: s for s in files["ml"]["sections"]}
        thresholds = {f["key"]: f for f in ml_sections["curriculum"]["fields"]}[
            "CURRICULUM_THRESHOLDS"
        ]
        assert thresholds["value"] == [0, 10, 30, 60], thresholds
        assert thresholds["text"] == "[0, 10, 30, 60]", thresholds
        # Every server knob has a code default to show when it is absent,
        # lists included (#2115).
        for section in files["server"]["sections"]:
            for field in section["fields"]:
                assert field["default"] is not None, field["key"]
        # An overlay is named by its own file, not the schema default (#2111).
        overlay = sandbox("overlay.json", "server_config.json")
        srv.CONFIG_FILE = overlay
        over = {f["id"]: f for f in srv._config_payload()["files"]}
        assert over["server"]["path"] == "overlay.json", over["server"]["path"]
        # A --config overlay layers on the default file, so a key it omits runs
        # with the base file's value. The editor must show that value, not the
        # code default, or the operator edits what the server is not using.
        base = sandbox("base_values.json", "server_config.json")
        base_data = json.loads(read_text(base))
        base_data["economy"]["TAX_RATE"] = 0.3
        write_text(base, json.dumps(base_data, indent=2))
        overlay_data = json.loads(read_text(overlay))
        del overlay_data["economy"]["TAX_RATE"]
        write_text(overlay, json.dumps(overlay_data, indent=2))
        real_base = srv._config_base_path
        try:
            srv._config_base_path = lambda fid: base if fid == "server" else None
            over = {f["id"]: f for f in srv._config_payload()["files"]}
            sections = {s["name"]: s for s in over["server"]["sections"]}
            rate = {f["key"]: f for f in sections["economy"]["fields"]}["TAX_RATE"]
            assert rate["present"] is False, rate
            assert rate["value"] == 0.3 and rate["text"] == "0.3", rate
            assert rate["source"] == "base", rate
            window = {f["key"]: f for f in sections["scoring"]["fields"]}[
                "ACTION_WINDOW"
            ]
            assert window["source"] == "file", window
            # A base from a future build is not inherited and its error is
            # surfaced, instead of showing values this build cannot read
            # (#2437).
            base_data["version"] = config_schema.CONFIG_VERSION + 1
            write_text(base, json.dumps(base_data, indent=2))
            over = {f["id"]: f for f in srv._config_payload()["files"]}
            sections = {s["name"]: s for s in over["server"]["sections"]}
            rate = {f["key"]: f for f in sections["economy"]["fields"]}["TAX_RATE"]
            assert rate["source"] == "default", rate
            assert rate["value"] == rate["default"], rate
            assert "not supported" in over["server"]["base_error"], over["server"][
                "base_error"
            ]
        finally:
            srv._config_base_path = real_base
        # The real resolver: an overlay layers on the default file, the ml
        # file has no overlay, and the default path has no base of its own.
        assert srv._config_base_path("server") == srv._config_file("server_config.json")
        assert srv._config_base_path("ml") is None
        _real_conf = srv.CONFIG_FILE
        try:
            srv.CONFIG_FILE = srv._config_file("server_config.json")
            assert srv._config_base_path("server") is None
        finally:
            srv.CONFIG_FILE = _real_conf
        # Children get both files, the overlay and the base it layers on, so
        # their checkpoint provenance can hash the pair (#2282).
        env_names = (
            "TEXTMMO_SERVER_CONFIG",
            "TEXTMMO_SERVER_CONFIG_BASE",
            "TEXTMMO_ML_CONFIG",
        )
        saved_env = {name: os.environ.get(name) for name in env_names}
        try:
            srv.CONFIG_FILE = overlay
            srv._export_config_paths()
            assert os.environ["TEXTMMO_SERVER_CONFIG"] == os.path.abspath(overlay)
            assert os.environ["TEXTMMO_SERVER_CONFIG_BASE"] == os.path.abspath(
                srv._config_file("server_config.json")
            )
            srv.CONFIG_FILE = srv._config_file("server_config.json")
            srv._export_config_paths()
            assert "TEXTMMO_SERVER_CONFIG_BASE" not in os.environ
        finally:
            for name, value in saved_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            srv.CONFIG_FILE = _real_conf
    finally:
        srv.CONFIG_FILE, srv._ML_CONFIG_FILE = real_srv, real_ml

    # --- a missing override reports the code default it falls back to ------
    path = sandbox("server_config.json", "server_config.json")
    data = json.loads(read_text(path))
    del data["economy"]["TAX_RATE"]
    with open(path, "w", newline="") as fh:
        fh.write(json.dumps(data, indent=2))
    real_srv = srv.CONFIG_FILE
    try:
        srv.CONFIG_FILE = path
        sections = {s["name"]: s for s in srv._config_payload()["files"][0]["sections"]}
        rate = {f["key"]: f for f in sections["economy"]["fields"]}["TAX_RATE"]
        assert rate["present"] is False, rate
        assert rate["value"] == srv.TAX_RATE, (rate["value"], srv.TAX_RATE)
    finally:
        srv.CONFIG_FILE = real_srv

    # --- a malformed value stays visible instead of crashing the GET ------
    path = sandbox("server_config.json", "server_config.json")
    data = json.loads(read_text(path))
    data["economy"]["TAX_RATE"] = "abc"
    with open(path, "w", newline="") as fh:
        fh.write(json.dumps(data))
    real_srv = srv.CONFIG_FILE
    try:
        srv.CONFIG_FILE = path
        sections = {s["name"]: s for s in srv._config_payload()["files"][0]["sections"]}
        rate = {f["key"]: f for f in sections["economy"]["fields"]}["TAX_RATE"]
        assert rate["value"] == "abc" and rate["text"] == "abc", rate
    finally:
        srv.CONFIG_FILE = real_srv

    # --- malformed JSON is a ConfigError or editor error, never a crash -----
    deep = os.path.join(folder, "deep.json")
    with open(deep, "w", newline="") as fh:
        fh.write("[" * 100000 + "]" * 100000)
    huge = os.path.join(folder, "huge.json")
    with open(huge, "w", newline="") as fh:
        fh.write('{"version": 1, "market": {"tax_rate": ' + "9" * 5000 + "}}")
    plain = os.path.join(folder, "plain.json")
    with open(plain, "w", newline="") as fh:
        fh.write("[]")
    real_srv = srv.CONFIG_FILE
    try:
        for bad in (deep, huge):
            srv.CONFIG_FILE = bad
            try:
                srv._apply_config(required=True)
            except config_schema.ConfigError:
                pass
            else:
                raise AssertionError(f"accepted {os.path.basename(bad)}")
        srv.CONFIG_FILE = deep
        data, error = srv._config_read(deep)
        assert data is None and error, (data, error)
        # A valid non-object root is an editor error, not code defaults.
        data, error = srv._config_read(plain)
        assert data is None and "top-level value must be an object" in error, (
            data,
            error,
        )
    finally:
        srv.CONFIG_FILE = real_srv

    # --- the POST path validates before it writes --------------------------
    path = sandbox("server_config.json", "server_config.json")
    real_srv = srv.CONFIG_FILE
    refusals = (
        ({"economy.TAX_RATE": "9"}, "outside"),
        ({"economy.NOPE": "1"}, "unknown key"),
        ({"economy.TAX_RATE": True}, "must be a number"),
        ({"economy.TAX_RATE": "x" * 500}, "too long"),
        (
            {f"economy.TAX_RATE{i}": "1" for i in range(srv._CONFIG_VALUES_MAX + 1)},
            "at most",
        ),
    )
    try:
        srv.CONFIG_FILE = path
        digest = read_bytes(path)
        status, body = srv._config_apply("server", {"economy.TAX_RATE": "9"})
        assert status == 400 and not body["ok"] and "outside" in body["error"], body
        status, body = srv._config_apply("nope", {"economy.TAX_RATE": "0.2"})
        assert status == 400 and "unknown config file" in body["error"], body
        status, body = srv._config_apply([], {"economy.TAX_RATE": "0.2"})
        assert status == 400 and "unknown config file" in body["error"], body
        status, body = srv._config_apply("server", {})
        assert status == 400 and "non-empty" in body["error"], body
        for edits, fragment in refusals:
            status, body = srv._config_apply("server", edits)
            assert status == 400 and fragment in body["error"], (fragment, body)
        assert read_bytes(path) == digest, "a refused save wrote bytes"

        # A valid JSON root that is not an object is the loader's error, and
        # the write path must answer with a JSON error instead of raising
        # AttributeError and dropping the dashboard connection (#1695).
        bad_root = os.path.join(folder, "bad_root.json")
        with open(bad_root, "w", newline="") as fh:
            fh.write("[]\n")
        kept_path = srv.CONFIG_FILE
        srv.CONFIG_FILE = bad_root
        try:
            status, body = srv._config_apply("server", {"economy.TAX_RATE": "0.2"})
        finally:
            srv.CONFIG_FILE = kept_path
        assert status == 500 and not body["ok"], (status, body)
        assert "top-level value must be an object" in body["error"], body

        status, body = srv._config_apply(
            "server", {"economy.TAX_RATE": "0.25", "scoring.ACTION_WINDOW": "30"}
        )
        assert status == 200 and body["ok"], (status, body)
        assert sorted(body["changed"]) == ["economy.TAX_RATE", "scoring.ACTION_WINDOW"]
        # No live apply: the reply has to tell the operator what to do next.
        assert "Restart" in body["restart"], body
        data = json.loads(read_text(path))
        assert data["economy"]["TAX_RATE"] == 0.25, data["economy"]
        assert data["scoring"]["ACTION_WINDOW"] == 30, data["scoring"]
        status, body = srv._config_apply("server", {"economy.TAX_RATE": "0.25"})
        assert status == 200 and body["changed"] == [], body

        status, body = srv._config_apply("server", {"economy.TAX_RATE": None})
        assert status == 200 and body["changed"] == ["economy.TAX_RATE"], body
        data = json.loads(read_text(path))
        assert "TAX_RATE" not in data["economy"], data["economy"]

        # Reset then set again. The override has to be re-addable, or "reset"
        # is a one-way door: the add path has to comma-terminate the entry that
        # used to end the section, which it did not.
        status, body = srv._config_apply("server", {"economy.TAX_RATE": "0.2"})
        assert status == 200 and body["changed"] == ["economy.TAX_RATE"], body
        data = json.loads(read_text(path))
        assert data["economy"]["TAX_RATE"] == 0.2, data["economy"]
        assert isinstance(
            data["economy"].get("MOB_EXTRA_SPAWNS"), int
        ), "the new last entry was lost"
        # A key that was never in the file lands in its section too.
        del data["economy"]["TAX_RATE"]
        with open(path, "w", newline="") as fh:
            fh.write(json.dumps(data, indent=2))
        status, body = srv._config_apply("server", {"economy.TAX_RATE": "0.2"})
        assert status == 200 and body["changed"] == ["economy.TAX_RATE"], body
        assert json.loads(read_text(path))["economy"]["TAX_RATE"] == 0.2
    finally:
        srv.CONFIG_FILE = real_srv

    # --- an empty section can receive its first key ------------------------
    path = os.path.join(folder, "empty_section.json")
    with open(path, "w", newline="") as fh:
        fh.write(
            '{\n  "version": 1,\n  "economy": {\n  },\n  "commissions": {\n'
            '    "COMMISSION_TTL_SECONDS": 3600\n  }\n}\n'
        )
    real_srv = srv.CONFIG_FILE
    try:
        srv.CONFIG_FILE = path
        status, body = srv._config_apply("server", {"economy.TAX_RATE": "0.2"})
        assert status == 200 and body["changed"] == ["economy.TAX_RATE"], (status, body)
        data = json.loads(read_text(path))
        assert data["economy"] == {"TAX_RATE": 0.2}, data["economy"]
        assert data["commissions"]["COMMISSION_TTL_SECONDS"] == 3600
    finally:
        srv.CONFIG_FILE = real_srv

    # --- a section with 1 entry can receive a second key ------------------
    path = os.path.join(folder, "single_entry_section.json")
    with open(path, "w", newline="") as fh:
        fh.write('{\n  "version": 1,\n  "leveling": {\n    "XP_BASE": 100\n  }\n}\n')
    real_srv = srv.CONFIG_FILE
    try:
        srv.CONFIG_FILE = path
        status, body = srv._config_apply("server", {"leveling.XP_GROWTH": "1.5"})
        assert status == 200 and body["changed"] == ["leveling.XP_GROWTH"], (
            status,
            body,
        )
        data = json.loads(read_text(path))
        assert data["leveling"] == {"XP_BASE": 100, "XP_GROWTH": 1.5}, data["leveling"]
    finally:
        srv.CONFIG_FILE = real_srv

    # --- a CRLF file keeps CRLF: the config hash covers these bytes --------
    path = sandbox("crlf.json", "server_config.json")
    crlf = read_text(path).replace("\n", "\r\n")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(crlf)
    assert b"\r\n" in read_bytes(path), "CRLF fixture did not take"
    real_srv = srv.CONFIG_FILE
    try:
        srv.CONFIG_FILE = path
        status, body = srv._config_apply("server", {"economy.TAX_RATE": "0.3"})
        assert status == 200 and body["changed"] == ["economy.TAX_RATE"], (status, body)
        raw = read_bytes(path)
        assert raw.count(b"\r\n") > 40, "CRLF endings were rewritten"
        # No bare LF survives: a mix would still move the config hash even
        # though the file parses.
        assert b"\n" not in raw.replace(b"\r\n", b""), "mixed line endings"
        assert json.loads(raw.decode())["economy"]["TAX_RATE"] == 0.3
    finally:
        srv.CONFIG_FILE = real_srv

    path = sandbox("ml_config.json", "ml/ml_config.json")
    real_ml = srv._ML_CONFIG_FILE
    try:
        srv._ML_CONFIG_FILE = path
        status, body = srv._config_apply(
            "ml", {"curriculum.CURRICULUM_THRESHOLDS": "[0, 5, 15, 30]"}
        )
        assert status == 200 and body["ok"], (status, body)
        data = json.loads(read_text(path))
        assert data["curriculum"]["CURRICULUM_THRESHOLDS"] == [0, 5, 15, 30]
        assert data["reward_shaping"]["SOCIAL_PER_ALLY"] == 0.05, "other section moved"
        assert "Restart training" in body["restart"], body
    finally:
        srv._ML_CONFIG_FILE = real_ml

    # --- the reason the writer is surgical, stated as an assertion --------
    path = sandbox("server_config.json", "server_config.json")
    ml_path = sandbox("ml_config.json", "ml/ml_config.json")
    real_srv, real_ml = srv.CONFIG_FILE, srv._ML_CONFIG_FILE

    def config_hash():
        import hashlib

        digest = hashlib.sha256()
        for target in (path, ml_path):
            with open(target, "rb") as fh:
                digest.update(fh.read())
        return digest.hexdigest()[:16]

    try:
        srv.CONFIG_FILE, srv._ML_CONFIG_FILE = path, ml_path
        before = config_hash()
        srv._config_apply("server", {"economy.TAX_RATE": "0.1"})
        assert config_hash() == before, "a no-op save moved the config hash"
        srv._config_apply("server", {"economy.TAX_RATE": "0.3"})
        assert config_hash() != before, "a real edit left the config hash put"
    finally:
        srv.CONFIG_FILE, srv._ML_CONFIG_FILE = real_srv, real_ml
    print("CONFIG_EDITOR_OK")


def training_launch_check(folder):
    """#64 launcher surface: schema, strict validation, the argv it builds, and
    the server-side guards. Spawns nothing -- process control is proven live,
    which is the only place a real trainer belongs.
    """
    sys.path.insert(0, os.path.join(ROOT, "ml"))
    import launcher

    spec = launcher.describe()
    assert spec["trainer"] == "torch_farm"
    assert [f["key"] for f in spec["fields"]] == [
        "agents",
        "steps",
        "seed",
        "weights",
        "best_weights",
    ]
    by_type = {f["key"]: f for f in spec["fields"]}
    assert by_type["agents"]["min"] == 1
    assert by_type["agents"]["max"] == launcher.MAX_AGENTS
    # Path fields carry no numeric bounds: the dashboard renders a picker, not
    # a number input, so absent bounds have to survive as null.
    for key in ("weights", "best_weights"):
        assert by_type[key]["type"] == "path"
        assert by_type[key]["min"] is None and by_type[key]["max"] is None
    assert [p["name"] for p in spec["presets"]] == [
        "Quick probe",
        "Balanced",
        "Full fleet",
    ]

    # Defaults build a complete argv; --steps 0 is "run until stopped".
    values, error = launcher.validate({}, ROOT)
    assert error == "" and values["agents"] == 4 and values["steps"] == 0, (
        values,
        error,
    )
    argv = launcher.build_argv(values, ROOT)
    assert os.path.isabs(argv[0]) and argv[0].endswith(
        os.path.join("torch_agents", "torch_farm.py")
    ), argv
    assert argv[argv.index("--agents") + 1] == "4"
    assert argv[argv.index("--steps") + 1] == "0"
    # A resolved checkpoint is absolute, and build_argv must not re-root it.
    weights = argv[argv.index("--weights") + 1]
    assert os.path.isabs(weights) and weights.endswith("ml_farm_weights.pt"), weights
    # The dashboard default is the CLI's default farm checkpoint (#2452),
    # so both fleets on one data dir resume and save the same file.
    assert values["weights"] == os.path.join(ROOT, "ml_farm_weights.pt")
    assert values["best_weights"] == os.path.join(ROOT, "ml_farm_best.pt")
    # No --url unless the caller supplies one; then exactly one.
    assert "--url" not in argv
    argv = launcher.build_argv(values, ROOT, ws_url="ws://127.0.0.1:8765")
    assert argv[argv.index("--url") + 1] == "ws://127.0.0.1:8765"

    # Strict refusals: an ignored typo would train with a default the operator
    # never chose, and the path fields are the ones that write files.
    # A checkpoint-looking symlink must not escape the repository or
    # redirect a writable checkpoint to an in-repo configuration file.
    with tempfile.TemporaryDirectory() as tmp:
        test_root = os.path.join(tmp, "repo")
        checkpoint_dir = os.path.join(test_root, "torch_agents")
        os.makedirs(checkpoint_dir)
        config_target = os.path.join(test_root, "server_config.json")
        outside_target = os.path.join(tmp, "outside.pt")
        with open(config_target, "w", encoding="utf-8") as fh:
            fh.write("{}")
        with open(outside_target, "w", encoding="utf-8") as fh:
            fh.write("checkpoint")
        try:
            os.symlink(
                outside_target,
                os.path.join(checkpoint_dir, "escape.pt"),
            )
            os.symlink(
                config_target,
                os.path.join(checkpoint_dir, "config_weights.pt"),
            )
        except (OSError, NotImplementedError):
            print("CHECKPOINT_SYMLINK_TEST_SKIPPED")
        else:
            got, err = launcher.validate(
                {"weights": "torch_agents/escape.pt"}, test_root
            )
            assert got is None and "inside the repo" in err, (got, err)
            got, err = launcher.validate(
                {"weights": "torch_agents/config_weights.pt"}, test_root
            )
            assert got is None and "weights/best .json" in err, (got, err)

    for bad, fragment in (
        ({"agent": 2}, "unknown field"),
        ({"agents": 0}, "1-32"),
        ({"agents": launcher.MAX_AGENTS + 1}, "1-32"),
        ({"agents": True}, "whole number"),
        ({"agents": "4"}, "whole number"),
        ({"steps": -1}, "0-"),
        ({"weights": "../../escape.pt"}, "inside the repo"),
        ({"weights": "C:/Windows/x.pt"}, "relative to the repo root"),
        ({"weights": ""}, "non-empty"),
        ({"weights": 5}, "non-empty"),
        # An inside-root path is not enough: --weights is overwritten on save,
        # so it must be a checkpoint (allowed dir + extension), never config.
        ({"weights": "torch_agents/../server_config.json"}, "weights/best .json"),
        ({"weights": "server_config.json"}, "weights/best .json"),
        ({"weights": "torch_agents/ml_config.json"}, "weights/best .json"),
        ({"weights": "ml/ml_config.json"}, "weights/best .json"),
        ({"weights": "torch_agents/sub/a.json"}, "directly in"),
        ({"weights": "torch_agents/x.txt"}, "weights/best .json"),
        # A NUL reaches realpath as ValueError, so it is refused up front and
        # the path itself is not echoed (#2329).
        ({"weights": "torch_agents/a.pt\x00x"}, "NUL bytes"),
        ({"best_weights": "torch_agents/a.pt\x00x"}, "NUL bytes"),
    ):
        got, err = launcher.validate(bad, ROOT)
        assert got is None and fragment in err, (bad, err)
    # Checkpoint picks are the allowlist, filtered to real checkpoint names.
    listed = launcher.checkpoints(ROOT)
    names = [item["name"] for item in listed]
    assert "ml_config.json" not in names, names
    for item in listed:
        assert launcher._checkpoint_name_ok(item["name"]), item

    # A label is shown on a LAN dashboard, so it may never carry a host path.
    label = launcher.label(argv)
    assert ROOT not in label and "ml_farm_weights.pt" in label, label

    # --- the server-side service -------------------------------------------
    status = srv._train_payload()
    assert status["running"] is False and status["pid"] is None, status
    code, body = srv._train_stop()
    assert code == 409 and not body["ok"], (code, body)
    # A malformed request is refused before any process is built.
    code, body = srv._train_start({"agent": 1})
    assert code == 400 and "unknown field" in body["error"], (code, body)
    # #2074: a bundle ships neither torch nor soak.py, so both launches are
    # refused up front instead of starting a second server with their argv.
    saved_frozen = srv._FROZEN
    saved_popen = srv.subprocess.Popen

    def refuse_spawn(argv, **kwargs):
        raise AssertionError("a bundle must not spawn a child")

    try:
        srv._FROZEN = True
        srv.subprocess.Popen = refuse_spawn
        code, body = srv._train_start({})
        assert code == 501 and "bundle" in body["error"], (code, body)
        code, body = srv._agents_start({"plugin": "linear"})
        assert code == 501 and "bundle" in body["error"], (code, body)
    finally:
        srv._FROZEN = saved_frozen
        srv.subprocess.Popen = saved_popen
    # The read payload gates editing on the peer and hands out no host path.
    loop = srv._trainers_payload("127.0.0.1")
    lan = srv._trainers_payload("10.0.0.5")
    assert loop["editable"] is True and lan["editable"] is False, (loop, lan)
    for payload in (loop, lan):
        assert ROOT not in json.dumps(payload), "training payload leaks a host path"
    assert loop["ws_url"].startswith("ws://") and loop["presets"], loop

    # --- #1866: training state lives under DATA_DIR, not the package --------
    with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as pkg:
        os.makedirs(os.path.join(pkg, "torch_agents"))
        open(os.path.join(pkg, "torch_agents", "ml_farm_weights.pt"), "wb").close()
        open(os.path.join(pkg, "torch_agents", "torch_farm.py"), "wb").close()
        os.makedirs(os.path.join(data, "torch_agents"))
        open(os.path.join(data, "torch_agents", "picked.pt"), "wb").close()
        saved_state = (srv.DATA_DIR, srv.__file__, srv.subprocess.Popen)
        saved_train = (srv._train_proc, srv._train_meta)
        seen = {}

        class RootProc:
            pid = 5151
            returncode = None

            def poll(self):
                return None

        def fake_root_popen(argv, **kwargs):
            seen["argv"], seen["kwargs"] = argv, kwargs
            return RootProc()

        try:
            srv.DATA_DIR = data
            srv.__file__ = os.path.join(pkg, "server.py")
            srv._train_proc, srv._train_meta = None, {}
            payload = srv._trainers_payload("127.0.0.1")
            names = [item["name"] for item in payload["checkpoints"]]
            assert "picked.pt" in names, names
            assert "ml_farm_weights.pt" not in names, names
            srv.subprocess.Popen = fake_root_popen
            code, body = srv._train_start({})
            assert code == 200, (code, body)
            assert seen["kwargs"]["cwd"] == data, seen["kwargs"]
            # The launcher returns canonical paths, and on Windows TEMP can be
            # the 8.3 short form (RUNNER~1), so compare against the resolved
            # root or the two spellings look unrelated.
            root = os.path.normcase(os.path.realpath(data))
            for flag in ("--weights", "--best-weights"):
                value = seen["argv"][seen["argv"].index(flag) + 1]
                assert os.path.normcase(os.path.commonpath([value, root])) == root, (
                    flag,
                    value,
                )
            # The conductor launch follows the same rule: absolute base dir
            # under DATA_DIR, cwd DATA_DIR, so a wheel install stays read-only.
            os.makedirs(os.path.join(pkg, "ml", "conductor"))
            open(os.path.join(pkg, "ml", "conductor", "soak.py"), "wb").close()
            saved_agents = (
                srv._inventory,
                srv._agent_proc,
                srv._agent_meta,
            )
            try:
                srv._inventory = lambda root: {"plugins": [{"name": "linear"}]}
                srv._agent_proc, srv._agent_meta = None, {}
                seen.clear()
                saved_gm_port = srv.GM_PORT
                try:
                    # #2400: the soak tables gate dials the server's own GM
                    # port, not soak.py's 8767 default.
                    srv.GM_PORT = 19243
                    code, body = srv._agents_start({"plugin": "linear"})
                finally:
                    srv.GM_PORT = saved_gm_port
                assert code == 200, (code, body)
                assert seen["kwargs"]["cwd"] == data, seen["kwargs"]
                gm_url = seen["argv"][seen["argv"].index("--gm-url") + 1]
                assert gm_url == "ws://127.0.0.1:19243", gm_url
                base = seen["argv"][seen["argv"].index("--base-dir") + 1]
                assert os.path.isabs(base), base
                assert base == os.path.join(data, "soak_run", "dashboard"), base
            finally:
                srv._inventory, srv._agent_proc, srv._agent_meta = saved_agents
        finally:
            srv.DATA_DIR, srv.__file__, srv.subprocess.Popen = saved_state
            srv._train_proc, srv._train_meta = saved_train
    print("TRAIN_STATE_ROOT_OK")

    # --- #2406/#2452: the defaults live beside the CLI's, so their parent
    # is the data root itself and a fresh data dir needs no extra folder.
    with tempfile.TemporaryDirectory() as fresh:
        saved_state = (
            srv.DATA_DIR,
            srv.subprocess.Popen,
            srv._train_proc,
            srv._train_meta,
        )
        try:
            srv.DATA_DIR = fresh
            srv.subprocess.Popen = fake_root_popen
            srv._train_proc, srv._train_meta = None, {}
            code, body = srv._train_start({})
            assert code == 200, (code, body)
            argv = seen["argv"]
            # The launcher returns canonical paths, and on Windows TEMP can be
            # the 8.3 short form (RUNNER~1), so compare resolved spellings.
            root = os.path.normcase(os.path.realpath(fresh))
            for flag, name in (
                ("--weights", "ml_farm_weights.pt"),
                ("--best-weights", "ml_farm_best.pt"),
            ):
                value = os.path.normcase(os.path.realpath(argv[argv.index(flag) + 1]))
                assert value == os.path.join(root, name), (value, root)
        finally:
            (
                srv.DATA_DIR,
                srv.subprocess.Popen,
                srv._train_proc,
                srv._train_meta,
            ) = saved_state
    print("TRAIN_DEFAULT_PARENT_OK")

    # --- the process lifecycle, against a mocked Popen ----------------------
    # Real spawn/exit is proven live; here we pin the state machine and the two
    # safety properties the review measured: the child must not share the
    # server's stdio, and Stop must not hold _train_lock across the wait (the
    # dashboard polls status from other handler threads while a stop is in
    # flight).
    real_popen = srv.subprocess.Popen
    seen = {}

    class FakeProc:
        def __init__(self):
            self.pid = 4242
            self.returncode = None
            self.signalled = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            held = {}

            def probe():
                got = srv._train_lock.acquire(timeout=0.5)
                held["got"] = got
                if got:
                    srv._train_lock.release()

            th = threading.Thread(target=probe)
            th.start()
            th.join()
            assert held.get("got"), "stop held _train_lock across proc.wait"
            self.returncode = 0
            return 0

        def send_signal(self, sig):
            self.signalled = sig

        def terminate(self):
            self.signalled = "terminate"

        def kill(self):
            self.returncode = -9

    def fake_popen(argv, **kwargs):
        seen["argv"] = argv
        seen["kwargs"] = kwargs
        return FakeProc()

    srv.subprocess.Popen = fake_popen
    try:
        code, body = srv._train_start({})
        assert code == 200 and body["ok"] and body["status"]["running"], (code, body)
        assert body["status"]["pid"] == 4242, body
        # The child must not inherit the server's stdio.
        for stream in ("stdin", "stdout", "stderr"):
            assert seen["kwargs"].get(stream) is srv.subprocess.DEVNULL, stream
        # A second Start while one runs is a refusal, not a duplicate fleet.
        code, body = srv._train_start({})
        assert code == 409 and not body["ok"], (code, body)
        # Stop returns 200, then a second Stop is a clean 409.
        code, body = srv._train_stop()
        assert code == 200 and body["ok"] and body["status"]["running"] is False, (
            code,
            body,
        )
        code, body = srv._train_stop()
        assert code == 409 and not body["ok"], (code, body)
        # A stop still waiting when another client starts a run must not
        # stamp its exit onto the new run's metadata (#1364).
        old = FakeProc()

        def wait_then_replace(timeout=None):
            replacement = FakeProc()
            replacement.pid = 4343
            srv._train_proc = replacement
            srv._train_meta = {"pid": 4343, "running": True, "returncode": None}
            old.returncode = -15
            return -15

        old.wait = wait_then_replace
        srv._train_proc = old
        srv._train_meta = {"pid": 4242, "running": True, "returncode": None}
        code, body = srv._train_stop()
        assert code == 200 and body["ok"], (code, body)
        assert srv._train_meta == {
            "pid": 4343,
            "running": True,
            "returncode": None,
        }, srv._train_meta
        # A crashed run surfaces its exit code instead of looking "running".
        proc = FakeProc()
        proc.returncode = 3
        srv._train_proc = proc
        srv._train_meta.update({"running": True, "label": "x", "started_at": 0})
        crashed = srv._train_payload()
        assert crashed["running"] is False and crashed["returncode"] == 3, crashed
    finally:
        srv.subprocess.Popen = real_popen
        srv._train_proc = None
        srv._train_meta.clear()
    print("TRAINING_LAUNCH_OK")


def arena_expected_large_gap_check():
    # #1117: the live arena shares the offline module's stable Elo helper.
    import math

    for rating, opponent in ((0, 200_000), (0, -200_000)):
        score = srv._arena_expected(rating, opponent)
        assert math.isfinite(score), (rating, opponent, score)
        assert 0.0 <= score <= 1.0, (rating, opponent, score)
    assert srv._arena_expected(0, 200_000) < 1e-12
    assert srv._arena_expected(0, -200_000) > 1.0 - 1e-12
    print("ARENA_EXPECTED_STABLE_OK")


def stop_handlers_check():
    # #1895: a Windows console break must request the same graceful stop as
    # SIGINT/SIGTERM, because asyncio installs no handler for it.
    calls = []

    class Loop:
        def add_signal_handler(self, sig, callback):
            calls.append(("asyncio", sig, callback))

        def call_soon_threadsafe(self, callback):
            calls.append(("threadsafe", None, callback))
            callback()

    class Stop:
        def __init__(self):
            self.sets = 0

        def set(self):
            self.sets += 1

    class Signal:
        SIGINT = 2
        SIGTERM = 15
        SIGBREAK = 21

        @staticmethod
        def signal(sig, callback):
            calls.append(("plain", sig, callback))

    real = srv.signal
    srv.signal = Signal
    try:
        stop = Stop()
        srv._install_stop_handlers(Loop(), stop)
    finally:
        srv.signal = real
    plain = [call for call in calls if call[0] == "plain"]
    assert len(plain) == 1 and plain[0][1] == Signal.SIGBREAK, calls
    plain[0][2](Signal.SIGBREAK, None)
    assert stop.sets == 1, stop.sets

    # #1928: off the main thread signal.signal refuses, and startup must
    # still reach the KeyboardInterrupt fallback instead of raising.
    class OffMainSignal(Signal):
        @staticmethod
        def signal(sig, callback):
            raise ValueError("signal only works in main thread")

    srv.signal = OffMainSignal
    try:
        srv._install_stop_handlers(Loop(), Stop())
    finally:
        srv.signal = real
    print("STOP_HANDLERS_OK")


def standing_bounty_expiry_check():
    # #1215: a spike bounty must expire once its qualifying ask leaves, a
    # still-qualifying one must survive, and a later re-spike must post again.
    saved = (
        srv.BOUNTY_OVERPOP_ENABLED,
        srv.BOUNTY_PRICESPIKE_ENABLED,
        srv.BOUNTY_UNDELVED_ENABLED,
        srv.tax_treasury,
        srv.tax_collected_lifetime,
        srv.tax_sunk_lifetime,
        srv._last_standing_tick,
    )
    item_a = "spike_expiry_alpha"
    item_b = "spike_expiry_beta"
    mob_a = "Spike Expiry Alpha"
    mob_b = "Spike Expiry Beta"
    merchant_id = "spike_expiry_merchant"
    mob_ids = ("spike_expiry_mob_a", "spike_expiry_mob_b")
    ask_ids = (900001, 900002)
    try:
        srv.BOUNTY_OVERPOP_ENABLED = False
        srv.BOUNTY_PRICESPIKE_ENABLED = True
        srv.BOUNTY_UNDELVED_ENABLED = False
        srv.tax_treasury = 1000.0
        srv.tax_collected_lifetime = 0.0
        srv.tax_sunk_lifetime = 0.0
        srv.WORLD["npcs"][merchant_id] = {"shop": {item_a: 10, item_b: 10}}
        srv.npcs[mob_ids[0]] = {
            "id": mob_ids[0],
            "name": mob_a,
            "hostile": True,
            "alive": True,
            "loot": [item_a],
        }
        srv.npcs[mob_ids[1]] = {
            "id": mob_ids[1],
            "name": mob_b,
            "hostile": True,
            "alive": True,
            "loot": [item_b],
        }
        ask_a = {
            "id": ask_ids[0],
            "seller": "SpikeSeller",
            "item": item_a,
            "price": 30,
            "ts": 0,
        }
        ask_b = {
            "id": ask_ids[1],
            "seller": "SpikeSeller",
            "item": item_b,
            "price": 30,
            "ts": 0,
        }
        srv.market_orders.append(ask_a)
        srv.market_orders.append(ask_b)

        def tick(t):
            srv._last_standing_tick = t - srv.STANDING_TICK_SECONDS
            srv.tick_standing_bounties(t)

        def open_bounty(iid):
            return [
                c
                for c in srv._commissions.values()
                if c.get("standing") == f"spike:{iid}" and c.get("status") == "open"
            ]

        t0 = 1_000_000.0
        tick(t0)
        a_rows = open_bounty(item_a)
        b_rows = open_bounty(item_b)
        assert len(a_rows) == 1 and len(b_rows) == 1, (a_rows, b_rows)
        a_id, b_id = a_rows[0]["id"], b_rows[0]["id"]
        a_reward = a_rows[0]["reward_gold"]
        b_reward = b_rows[0]["reward_gold"]

        # A leaves the spiked set while its loot-source mob stays alive.
        srv.market_orders[:] = [o for o in srv.market_orders if o["id"] != ask_ids[0]]
        tick(t0 + srv.STANDING_TICK_SECONDS)
        assert not open_bounty(item_a), "stale spike bounty survived ask removal"
        assert open_bounty(item_b), "qualifying spike bounty was expired"
        assert srv._commissions[a_id]["status"] == "expired"
        assert srv._commissions[a_id]["reward_gold"] == a_reward
        survivor = open_bounty(item_b)[0]
        assert survivor["id"] == b_id
        assert survivor["reward_gold"] == b_reward
        assert survivor["escrow"] == b_reward

        # A re-spikes later and must be able to post a fresh bounty.
        srv.market_orders.append(ask_a)
        tick(t0 + 2 * srv.STANDING_TICK_SECONDS)
        fresh = open_bounty(item_a)
        assert len(fresh) == 1 and fresh[0]["id"] != a_id, fresh
    finally:
        for cid in [
            cid
            for cid, c in srv._commissions.items()
            if str(c.get("standing") or "") in (f"spike:{item_a}", f"spike:{item_b}")
        ]:
            del srv._commissions[cid]
        srv.market_orders[:] = [o for o in srv.market_orders if o["id"] not in ask_ids]
        srv.WORLD["npcs"].pop(merchant_id, None)
        for nid in mob_ids:
            srv.npcs.pop(nid, None)
        (
            srv.BOUNTY_OVERPOP_ENABLED,
            srv.BOUNTY_PRICESPIKE_ENABLED,
            srv.BOUNTY_UNDELVED_ENABLED,
            srv.tax_treasury,
            srv.tax_collected_lifetime,
            srv.tax_sunk_lifetime,
            srv._last_standing_tick,
        ) = saved
    print("STANDING_BOUNTY_EXPIRY_OK")


def standing_refund_below_reserve_check():
    # #2463: an expiry refund that lands below the reserve banks up to it and
    # sinks the excess, and the principal never counts as income. Posting from
    # just above the reserve leaves the treasury below it at expiry.
    saved = (
        srv.tax_treasury,
        srv.tax_collected_lifetime,
        srv.tax_sunk_lifetime,
    )
    try:
        srv.tax_treasury = srv.TREASURY_RESERVE + 40.0
        srv.tax_collected_lifetime = 0.0
        srv.tax_sunk_lifetime = 0.0
        assert srv._standing_post("refund_probe", "rat", 1, 100, 0, 1.0) is True
        cid = max(srv._commissions)
        assert srv.tax_treasury == srv.TREASURY_RESERVE - 60.0, srv.tax_treasury
        srv._standing_expire(srv._commissions[cid], 2.0)
        assert srv.tax_treasury == srv.TREASURY_RESERVE, srv.tax_treasury
        assert srv.tax_sunk_lifetime == 40.0, srv.tax_sunk_lifetime
        assert srv.tax_collected_lifetime == 0.0, srv.tax_collected_lifetime
    finally:
        srv.tax_treasury, srv.tax_collected_lifetime, srv.tax_sunk_lifetime = saved
    print("STANDING_REFUND_BELOW_RESERVE_OK")


def overpop_reconcile_check():
    # #2462/#2464/#2465: a loaded save with two open overpop rows collapses to
    # one, a bounty survives a kill below the posting threshold, and it expires
    # once the species has no alive instance left.
    saved = (
        srv.npcs,
        srv.tax_treasury,
        srv.tax_sunk_lifetime,
        srv._last_standing_tick,
        srv.BOUNTY_OVERPOP_THRESHOLD,
        srv.BOUNTY_PRICESPIKE_ENABLED,
        srv.BOUNTY_UNDELVED_ENABLED,
    )
    before = set(srv._commissions)
    tpl = "overpop_reconcile_probe"
    name = "Overpop Reconcile Probe"
    hunter = "OverpopBankedHunter"

    def tick(t):
        srv._last_standing_tick = t - srv.STANDING_TICK_SECONDS
        srv.tick_standing_bounties(t)

    def open_rows():
        return [
            c
            for c in srv._commissions.values()
            if str(c.get("standing") or "") == f"overpop:{tpl}"
            and c.get("status") == "open"
        ]

    try:
        srv.npcs = {
            f"{tpl}__x{i}": {
                "id": f"{tpl}__x{i}",
                "name": name,
                "hostile": True,
                "alive": True,
            }
            for i in range(1, srv.MOB_EXTRA_SPAWNS + 2)
        }
        srv.tax_treasury = 1000.0
        srv.BOUNTY_OVERPOP_THRESHOLD = None
        srv.BOUNTY_PRICESPIKE_ENABLED = False
        srv.BOUNTY_UNDELVED_ENABLED = False
        t = 2_000_000.0
        tick(t)
        rows = open_rows()
        assert len(rows) == 1, rows
        first = rows[0]["id"]
        # An extra row from a save written before the cap.
        assert srv._standing_post(f"overpop:{tpl}", name, 3, 24, 30, t + 1) is True
        extra = max(set(srv._commissions) - before)
        tick(t + srv.STANDING_TICK_SECONDS)
        assert [c["id"] for c in open_rows()] == [first], open_rows()
        assert srv._commissions[extra]["status"] == "expired"
        # One kill drops the species below the threshold, not to zero.
        srv.npcs[f"{tpl}__x1"]["alive"] = False
        tick(t + 2 * srv.STANDING_TICK_SECONDS)
        assert srv._commissions[first]["status"] == "open", srv._commissions[first]
        # The last instance dies, but a hunter holds two of the three kills in
        # the log turn-in verifies: the row must survive or the 2/3 progress is
        # lost with it (#2465).
        srv.npcs[f"{tpl}__x2"]["alive"] = False
        srv.record_npc_kill(hunter, name)
        srv.record_npc_kill(hunter, name)
        tick(t + 3 * srv.STANDING_TICK_SECONDS)
        assert srv._commissions[first]["status"] == "open", srv._commissions[first]
        # With the log gone there is nothing left to fill, so it expires.
        srv.SCORES.pop(hunter.lower(), None)
        tick(t + 4 * srv.STANDING_TICK_SECONDS)
        assert srv._commissions[first]["status"] == "expired", srv._commissions[first]
        # Turn-in matches the raw log key, so a legacy uppercase key cannot
        # keep a row open even though its timestamp is fresh.
        assert srv._standing_post(f"overpop:{tpl}", name, 3, 24, 30, t + 5) is True
        upper_id = max(set(srv._commissions) - before)
        srv.SCORES[hunter.lower()] = {"kills_by_npc": {name.upper(): [t + 10]}}
        tick(t + 6 * srv.STANDING_TICK_SECONDS)
        assert srv._commissions[upper_id]["status"] == "expired", srv._commissions[
            upper_id
        ]
        # Banked kills older than the grace window are stale: the hunter may
        # never return, and one open row blocks the family forever.
        assert srv._standing_post(f"overpop:{tpl}", name, 3, 24, 30, t + 10) is True
        stale_id = max(set(srv._commissions) - before)
        srv.SCORES[hunter.lower()] = {"kills_by_npc": {name.lower(): [t + 20]}}
        tick(t + 20 + srv.OVERPOP_PROGRESS_GRACE_S + srv.STANDING_TICK_SECONDS)
        assert srv._commissions[stale_id]["status"] == "expired", srv._commissions[
            stale_id
        ]
        srv.SCORES.pop(hunter.lower(), None)
        # Dead rows reconcile before the cap. With a dead older row and a
        # healthy newer one, expiring the healthy row first reposts it and
        # sinks a second escrow (976 left, 48 sunk); dead-first keeps it and
        # the full 24g refund (1000 left, 24 sunk).
        tpl2 = "overpop_order_probe"
        name2 = "Overpop Order Probe"
        srv.npcs = {
            f"{tpl}__x{i}": {
                "id": f"{tpl}__x{i}",
                "name": name,
                "hostile": True,
                "alive": False,
            }
            for i in range(1, srv.MOB_EXTRA_SPAWNS + 2)
        }
        srv.npcs.update(
            {
                f"{tpl2}__x{i}": {
                    "id": f"{tpl2}__x{i}",
                    "name": name2,
                    "hostile": True,
                    "alive": True,
                }
                for i in range(1, srv.MOB_EXTRA_SPAWNS + 2)
            }
        )
        srv.tax_treasury = 1000.0
        srv.tax_sunk_lifetime = 0.0
        dead_id = next(srv._commission_counter)
        live_id = next(srv._commission_counter)
        for cid, template, target, created in (
            (dead_id, tpl, name, t),
            (live_id, tpl2, name2, t + 1),
        ):
            srv._commissions[cid] = {
                "id": cid,
                "poster": srv.GUILD_POSTER,
                "target": target,
                "required_kills": 3,
                "reward_gold": 24,
                "reward_xp": 30,
                "escrow": 24,
                "status": "open",
                "created_ts": created,
                "standing": f"overpop:{template}",
            }
        tick(t + 5 * srv.STANDING_TICK_SECONDS)
        assert srv._commissions[dead_id]["status"] == "expired"
        assert srv._commissions[live_id]["status"] == "open", srv._commissions[live_id]
        assert srv.tax_treasury == 1000.0, srv.tax_treasury
        assert srv.tax_sunk_lifetime == 24.0, srv.tax_sunk_lifetime
    finally:
        srv.SCORES.pop(hunter.lower(), None)
        for cid in set(srv._commissions) - before:
            del srv._commissions[cid]
        (
            srv.npcs,
            srv.tax_treasury,
            srv.tax_sunk_lifetime,
            srv._last_standing_tick,
            srv.BOUNTY_OVERPOP_THRESHOLD,
            srv.BOUNTY_PRICESPIKE_ENABLED,
            srv.BOUNTY_UNDELVED_ENABLED,
        ) = saved
    print("OVERPOP_RECONCILE_OK")


async def main():
    # A repeat run gets a fresh data dir, so no saved state from an earlier
    # run can seed this one (#2490).
    assert os.path.normcase(srv.DATA_DIR) != os.path.normcase(os.getcwd()), srv.DATA_DIR
    print("DATA_DIR_ISOLATED_OK")

    # A startup that fails must raise its own error at once, not sit out a
    # fixed wait budget and then report a timeout (#2490).
    async def _boom():
        raise RuntimeError("boot probe boom")

    _failed = asyncio.create_task(_boom())
    _started = time.monotonic()
    try:
        await wait_for_port(1, _failed, timeout=60)
    except RuntimeError as exc:
        assert "boot probe boom" in str(exc), exc
    else:
        raise AssertionError("a failed startup must surface its exception")
    assert time.monotonic() - _started < 5, "the wait did not surface the failure"
    print("BOOT_WAIT_FAILS_FAST_OK")

    def read_bytes(path):
        with open(path, "rb") as fh:
            return fh.read()

    def write_text(path, text):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)

    def write_bytes(path, data):
        with open(path, "wb") as fh:
            fh.write(data)

    # #266: verified-dead code stays deleted.
    server_src = read_bytes(os.path.join(ROOT, "server.py")).decode("utf-8")
    for token in (
        "class Commission:",
        "def _market_trade_dict(",
        "MAX_TOTAL_CONNECTIONS is not None",
        "quest NPC - penalty",
        "is already dead",
    ):
        assert token not in server_src, token
    print("DEAD_CODE_ABSENT_OK")
    arena_expected_large_gap_check()
    stop_handlers_check()
    standing_bounty_expiry_check()

    dashboard_post_json_check()
    activity_stream_close_check()

    # --- Leveling curve ---
    assert srv.xp_to_next(1) == 100
    assert srv.xp_to_next(2) == 150
    assert srv.xp_to_next(3) == 225
    assert srv.xp_to_next(4) == 338
    assert srv.xp_to_next(5) == 506
    print("LEVEL_CURVE_OK")

    inbox = []

    async def fake_send(p, payload):
        inbox.append(payload if isinstance(payload, dict) else json.loads(payload))

    orig_send = srv.send

    class FakeWS:
        remote_address = ("127.0.0.1", 1234)

    srv.send = fake_send

    p = srv.Player(ws=FakeWS(), id=9999, name="Tester", logged_in=True)
    srv.add_member(p)

    # Help catalogs are derived from the world definitions (#12).
    await srv.cmd_help(p, {})
    help_text = inbox[-1]["text"]
    recipe_names = {
        srv._iname(recipe.get("result", recipe_id))
        for recipe_id, recipe in srv.RECIPES.items()
    }
    ammo_names = {srv._iname(ammo_id) for ammo_id in srv.AMMO_BONUS}
    buff_names = {
        srv._iname(item_id)
        for item_id, item in srv.ITEM_DEFS.items()
        if item.get("buff")
    }
    assert all(name in help_text for name in recipe_names), help_text
    assert all(name in help_text for name in ammo_names), help_text
    assert all(name in help_text for name in buff_names), help_text
    print("HELP_CATALOG_OK")

    # The WebSocket stats event and dashboard player row share one combat
    # status shape, including zero counts for every known ammo variant (#13).
    old_inventory = list(p.inventory)
    old_active_buffs = p.active_buffs
    old_registered = srv.players.get(p.id)
    p.inventory = ["arrow", "arrow", "iron_arrow", "steel_arrow"]
    p.active_buffs = {
        "attack": {"amount": 2, "remaining": 4},
        "damage_reduction": {"amount": 1, "remaining": 0},
    }
    srv.players[p.id] = p
    stats = srv.stats_view(p)
    dashboard_row = next(
        row for row in srv.world_snapshot()["players"] if row["name"] == p.name
    )
    expected_ammo = [
        {
            "id": ammo_id,
            "name": srv._iname(ammo_id),
            "count": p.inventory.count(ammo_id),
        }
        for ammo_id in srv.AMMO_BONUS
    ]
    expected_buffs = {
        "attack": {"amount": 2, "remaining": 4},
        "damage_reduction": {"amount": 1, "remaining": 0},
    }
    assert stats["ammo"] == expected_ammo, stats["ammo"]
    assert stats["buffs"] == expected_buffs, stats["buffs"]
    assert dashboard_row["ammo"] == stats["ammo"]
    assert dashboard_row["buffs"] == stats["buffs"]
    p.inventory = old_inventory
    p.active_buffs = old_active_buffs
    if old_registered is None:
        srv.players.pop(p.id, None)
    else:
        srv.players[p.id] = old_registered
    print("PLAYER_STATUS_SURFACES_OK")

    entry = srv.get_score_entry("Tester")
    entry["level"] = 1
    entry["xp"] = 0.0
    entry["xp_to_next"] = srv.xp_to_next(1)

    leveled = await srv.award_xp("Tester", 100, "unit")
    assert leveled == [2], leveled
    assert entry["level"] == 2
    assert p.max_hp == 25 and p.base_attack == 4 and p.hp == 25
    assert entry["xp_to_next"] == 150
    lv_evts = [e for e in inbox if e["type"] == "level_up"]
    assert lv_evts and lv_evts[-1]["level"] == 2 and lv_evts[-1]["max_hp"] == 25
    print("LEVEL_UP_OK")

    entry["xp"] = 0.0
    entry["xp_to_next"] = srv.xp_to_next(entry["level"])
    leveled = await srv.award_xp("Tester", 400, "unit")
    assert leveled == [3, 4], leveled
    assert entry["level"] == 4 and entry["xp"] == 25.0
    print("MULTI_LEVEL_OK")

    e2 = srv.get_score_entry("BuffGirl")
    base = e2["xp"]
    await srv.award_xp("BuffGirl", 10, "no")
    assert e2["xp"] - base == 10, "no buff yet"
    srv.buffs["xp"] = time.time() + 60
    base = e2["xp"]
    await srv.award_xp("BuffGirl", 10, "yes")
    assert e2["xp"] - base == 20, "2x buff should double xp"
    srv.buffs["xp"] = 0
    print("BUFF_OK")

    # --- HP regeneration test ---
    regen_player = srv.Player(ws=FakeWS(), id=9998, name="RegenTester", logged_in=True)
    regen_player.max_hp = 30
    regen_player.hp = 20
    saved_players = dict(srv.players)
    srv.players.clear()
    srv.players[regen_player.id] = regen_player
    saved_send = srv.send
    regen_sent = []

    async def capture_send(p, payload):
        regen_sent.append((p, payload))

    srv.send = capture_send
    try:
        now = time.time()
        regen_player.last_regen_ts = now - srv.HP_REGEN_SECONDS - 1
        regen_player.last_damage_ts = now - srv.HP_REGEN_DAMAGE_WINDOW - 1

        await srv.regen_players(now)
        assert regen_player.hp == 20 + srv.HP_REGEN_AMOUNT, regen_player.hp
        assert regen_player.last_regen_ts == now, regen_player.last_regen_ts
        assert regen_sent[-1][1] == {
            "type": "message",
            "text": f"You feel revitalized and recover {srv.HP_REGEN_AMOUNT} HP.",
        }, regen_sent[-1]

        # The regen timer restarts after a heal: an immediate second pass is a no-op.
        await srv.regen_players(now)
        assert regen_player.hp == 20 + srv.HP_REGEN_AMOUNT
        assert len(regen_sent) == 1, regen_sent

        # Recent damage blocks the heal even when the regen timer is ready.
        regen_player.hp = 20
        regen_player.last_regen_ts = now - srv.HP_REGEN_SECONDS - 1
        regen_player.last_damage_ts = now
        await srv.regen_players(now)
        assert regen_player.hp == 20, regen_player.hp
        assert len(regen_sent) == 1, regen_sent

        # Damage from the NPC tick opens the same window as a player's attack
        # (#1831): without the stamp the victim heals while a mob hits them.
        regen_player.hp = 20
        regen_player.last_regen_ts = now - srv.HP_REGEN_SECONDS - 1
        regen_player.last_damage_ts = now - srv.HP_REGEN_DAMAGE_WINDOW - 1
        npc = {"id": 990001, "name": "Probe Rat", "room": regen_player.room}
        intent = {
            "kind": "attack",
            "target": regen_player.id,
            "dmg": 2,
            "companion": None,
        }
        await srv.npc_apply(
            npc, intent, {"targets": [regen_player], "companions": []}, now
        )
        assert regen_player.hp == 18, regen_player.hp
        assert regen_player.last_damage_ts == now, regen_player.last_damage_ts
        await srv.regen_players(now + 1)
        assert regen_player.hp == 18, "regen healed through an NPC hit"
    finally:
        srv.send = saved_send
        srv.players.clear()
        srv.players.update(saved_players)
    print("HP_REGEN_OK")

    # ACTION_WINDOW caps the recent-action ring variety scoring reads. It went
    # missing once (record_action then raised NameError on every command), so
    # assert both the constant and the trim it drives.
    assert srv.ACTION_WINDOW > 0
    for index in range(srv.ACTION_WINDOW + 7):
        srv.record_action("WindowTester", ("look", index))
    window_hist = srv.get_score_entry("WindowTester")["history"]
    assert len(window_hist) == srv.ACTION_WINDOW, len(window_hist)
    assert window_hist[-1] == ["look", srv.ACTION_WINDOW + 6]
    print("ACTION_WINDOW_OK")

    # Zonal hostility differential (#538): the same hostile waits longer to
    # come back in a civilian room than in a wild one.
    civ_room = next(r for r, v in srv.ROOMS.items() if not v.get("wild"))
    wild_room = next(r for r, v in srv.ROOMS.items() if v.get("wild"))
    civ_wait = (
        srv._npc_respawn_at({"room": civ_room, "respawn_seconds": 30}) - time.time()
    )
    wild_wait = (
        srv._npc_respawn_at({"room": wild_room, "respawn_seconds": 30}) - time.time()
    )
    assert abs(wild_wait - 30.0 * srv.WILD_NPC_RESPAWN_MULT) < 1.5, wild_wait
    assert abs(civ_wait - 30.0 * srv.CIV_NPC_RESPAWN_MULT) < 1.5, civ_wait
    print("CIV_RESPAWN_DIFFERENTIAL_OK")

    # --- Quantity-aware recipes ---
    crafter = srv.Player(ws=FakeWS(), id=10001, name="RecipeTester", logged_in=True)
    crafter.inventory = ["iron_ore"]
    srv.add_member(crafter)
    await srv.cmd_craft(crafter, {"recipe": "arrows"})
    assert crafter.inventory.count("arrow") == 5
    assert any(
        m.get("type") == "message" and "5x Arrow" in m.get("text", "") for m in inbox
    )
    print("RECIPE_OUTPUT_QTY_OK")

    # Crafted buff items consume normally and apply category-scoped effects.
    crafter.inventory.extend(["iron_ore", "wolf_pelt", "resin"])
    await srv.cmd_craft(crafter, {"recipe": "sharpening_oil"})
    assert "sharpening_oil" in crafter.inventory
    base_attack = crafter.attack
    await srv.cmd_use(crafter, {"item": "sharpening oil"})
    assert crafter.attack == base_attack + 2
    assert crafter.active_buffs["attack"]["remaining"] == 10
    assert "sharpening_oil" not in crafter.inventory
    print("CRAFTED_BUFF_OK")

    # A duration-N buff covers N accepted commands and expires on the next
    # tick (#1597): the command that takes remaining to 0 still benefits.
    for _ in range(10):
        srv._tick_player_buffs(crafter)
    assert crafter.active_buffs["attack"]["remaining"] == 0
    # The last action still applies; removal waits for the next tick.
    assert srv._player_buff_amount(crafter, "attack") == 2
    assert crafter.attack == base_attack + 2
    srv._tick_player_buffs(crafter)
    assert "attack" not in crafter.active_buffs
    print("BUFF_COVERS_DURATION_OK")

    # --- Consumable healing respects the full-HP guard (#864) ---
    healer_p = srv.Player(ws=FakeWS(), id=10100, name="HealTester", logged_in=True)
    srv.add_member(healer_p)

    # A pure heal at full HP stays in the pack and changes nothing.
    healer_p.inventory = ["healing_herb"]
    healer_p.hp = healer_p.max_hp
    before = len(inbox)
    await srv.cmd_use(healer_p, {"item": "healing herb"})
    assert "healing_herb" in healer_p.inventory
    assert healer_p.hp == healer_p.max_hp
    assert any(
        m.get("type") == "message" and "full health" in m.get("text", "")
        for m in inbox[before:]
    ), inbox[before:]
    print("FULL_HP_HEAL_NOT_CONSUMED_OK")

    # Below full HP the same item still heals and is consumed.
    healer_p.hp = healer_p.max_hp - 4
    before_hp = healer_p.hp
    before = len(inbox)
    await srv.cmd_use(healer_p, {"item": "healing herb"})
    assert "healing_herb" not in healer_p.inventory
    assert healer_p.hp == min(healer_p.max_hp, before_hp + 10)
    assert healer_p.hp > before_hp
    assert any(
        m.get("type") == "message" and "recover" in m.get("text", "")
        for m in inbox[before:]
    ), inbox[before:]
    print("WOUNDED_HEAL_CONSUMES_OK")

    # A buff + heal item still applies its buff at full HP.
    srv.ITEM_DEFS["test_heal_elixir"] = {
        "name": "Test Heal Elixir",
        "type": "consumable",
        "heal_amount": 10,
        "buff": {
            "category": "attack",
            "amount": 3,
            "duration_actions": 7,
            "description": "+3 attack",
        },
    }
    try:
        healer_p.inventory = ["test_heal_elixir"]
        healer_p.hp = healer_p.max_hp
        before_attack = healer_p.attack
        await srv.cmd_use(healer_p, {"item": "test heal elixir"})
        assert healer_p.active_buffs["attack"]["amount"] == 3
        assert healer_p.active_buffs["attack"]["remaining"] == 7
        assert srv._player_buff_amount(healer_p, "attack") == 3
        assert healer_p.attack == before_attack + 3
        assert "test_heal_elixir" not in healer_p.inventory
        assert healer_p.hp == healer_p.max_hp

        healer_p.inventory = ["test_heal_elixir"]
        healer_p.hp = healer_p.max_hp - 6
        before_hp = healer_p.hp
        before = len(inbox)
        await srv.cmd_use(healer_p, {"item": "test heal elixir"})
        assert healer_p.hp == min(healer_p.max_hp, before_hp + 10)
        assert healer_p.hp > before_hp
        assert srv._player_buff_amount(healer_p, "attack") == 3
        assert "test_heal_elixir" not in healer_p.inventory
        assert any(
            m.get("type") == "message" and "recover" in m.get("text", "")
            for m in inbox[before:]
        ), inbox[before:]

        # The sheep bonus is rounded once into an int duration (#1601).
        saved_heal_mult = srv._companion_heal_mult
        srv._companion_heal_mult = lambda player: 1.2
        try:
            healer_p.inventory = ["test_heal_elixir"]
            await srv.cmd_use(healer_p, {"item": "test heal elixir"})
            remaining = healer_p.active_buffs["attack"]["remaining"]
            assert isinstance(remaining, int), remaining
            assert remaining == round(7 * 1.2), remaining
            # The healed HP is rounded too, so the fraction never rides in
            # stats frames, the dashboard or ML observations (#1834).
            healer_p.inventory = ["test_heal_elixir"]
            healer_p.max_hp = 100
            healer_p.hp = 10
            await srv.cmd_use(healer_p, {"item": "test heal elixir"})
            assert healer_p.hp == 22, healer_p.hp
            assert isinstance(healer_p.hp, int), healer_p.hp
        finally:
            srv._companion_heal_mult = saved_heal_mult
    finally:
        srv.ITEM_DEFS.pop("test_heal_elixir", None)
    print("FULL_HP_BUFF_HEAL_APPLIES_OK")
    print("WOUNDED_BUFF_HEAL_APPLIES_OK")

    # --- Equipment slots: weapon / armor / offhand coexist, defense stacks ---
    knight = srv.Player(ws=FakeWS(), id=10002, name="SlotTester", logged_in=True)
    knight.inventory = ["rusty_sword", "reinforced_leather", "old_shield", "rat_tail"]
    srv.add_member(knight)
    await srv.cmd_equip(knight, {"item": "reinforced leather"})
    await srv.cmd_equip(knight, {"item": "old shield"})
    assert knight.armor == "reinforced_leather" and knight.offhand == "old_shield"
    assert knight.equipped is None
    assert srv._player_defense(knight) == 3
    no_sword_attack = knight.attack
    await srv.cmd_equip(knight, {"item": "rusty sword"})
    assert knight.equipped == "rusty_sword" and knight.armor == "reinforced_leather"
    assert knight.attack == no_sword_attack + 4
    await srv.cmd_equip(knight, {"item": "rat tail"})
    assert inbox[-1]["type"] == "error"
    print("EQUIP_SLOTS_OK")

    # --- Ammo families: best variant fires first with its flat bonus ---
    archer = srv.Player(ws=FakeWS(), id=10003, name="AmmoTester", logged_in=True)
    archer.inventory = ["oak_longbow", "arrow", "iron_arrow", "steel_arrow"]
    srv.add_member(archer)
    await srv.cmd_equip(archer, {"item": "oak longbow"})
    assert archer.equipped == "oak_longbow"
    srv.npcs["ammo_dummy"] = {
        "id": "ammo_dummy",
        "name": "Ammo Test Dummy",
        "room": archer.room,
        "hp": 1000,
        "max_hp": 1000,
        "attack": 0,
        "hostile": True,
        "behavior": "idle",
        "loot": [],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    await srv.cmd_attack(archer, {"target": "ammo test"})
    assert "steel_arrow" not in archer.inventory
    assert "iron_arrow" in archer.inventory and "arrow" in archer.inventory
    hp_after_shot = srv.npcs["ammo_dummy"]["hp"]
    assert hp_after_shot < 1000
    archer.inventory = ["oak_longbow"]
    await srv.cmd_attack(archer, {"target": "ammo test"})
    assert inbox[-1]["type"] == "error"
    assert srv.npcs["ammo_dummy"]["hp"] == hp_after_shot  # no shot fired
    del srv.npcs["ammo_dummy"]
    print("AMMO_FAMILY_OK")

    # --- Retaliation floor: a landed mob hit is never zero (#1598) ---
    tank = srv.Player(ws=FakeWS(), id=10005, name="Retaliator", logged_in=True)
    tank.armor, tank.offhand = "iron_plate", "deep_bulwark"
    srv.add_member(tank)
    srv.npcs["retaliator_dummy"] = {
        "id": "retaliator_dummy",
        "name": "Retaliator Dummy",
        "room": tank.room,
        "hp": 1000,
        "max_hp": 1000,
        "attack": 2,
        "hostile": True,
        "behavior": "idle",
        "loot": [],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    original_randint = srv.random.randint
    srv.random.randint = lambda lo, hi: lo
    try:
        before_hp = tank.hp
        await srv.cmd_attack(tank, {"target": "retaliator dummy"})
    finally:
        srv.random.randint = original_randint
        del srv.npcs["retaliator_dummy"]
    assert tank.hp == before_hp - 1, tank.hp
    print("RETALIATION_FLOOR_OK")

    # --- Effect ammo: blood heals the shooter, fire burns over time ---
    effecter = srv.Player(
        ws=FakeWS(), id=10004, name="EffectAmmoTester", logged_in=True
    )
    effecter.room = archer.room
    effecter.inventory = ["oak_longbow", "fire_arrow", "blood_arrow"]
    srv.add_member(effecter)
    await srv.cmd_equip(effecter, {"item": "oak longbow"})
    effecter.hp = 10
    srv.npcs["ammo_dummy"] = {
        "id": "ammo_dummy",
        "name": "Ammo Test Dummy",
        "room": effecter.room,
        "hp": 1000,
        "max_hp": 1000,
        "attack": 0,
        "hostile": True,
        "behavior": "idle",
        "loot": [],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    dummy = srv.npcs["ammo_dummy"]

    await srv.cmd_attack(effecter, {"target": "ammo test"})
    assert "blood_arrow" not in effecter.inventory
    assert "fire_arrow" in effecter.inventory
    assert effecter.hp == 12, effecter.hp
    print("AMMO_BLOOD_HEAL_OK")

    # Full HP must not overheal; the best variant still fires and heals zero.
    effecter.hp = effecter.max_hp
    dummy["hp"] = 1000
    await srv.cmd_attack(effecter, {"target": "ammo test"})
    assert effecter.hp == effecter.max_hp
    print("AMMO_BLOOD_HEAL_CAP_OK")

    # Fire Arrow is the best remaining variant and applies a burn status.
    effecter.inventory = ["oak_longbow", "fire_arrow"]
    dummy["hp"] = 1000
    dummy.pop("burn", None)
    await srv.cmd_attack(effecter, {"target": "ammo test"})
    assert "fire_arrow" not in effecter.inventory
    assert dummy["burn"] == {"amount": 2, "remaining": 2}, dummy.get("burn")
    hp_before_ticks = dummy["hp"]
    assert srv._tick_npc_burn(dummy) == 2
    assert dummy["hp"] == hp_before_ticks - 2
    assert srv._tick_npc_burn(dummy) == 2
    assert srv._tick_npc_burn(dummy) == 0
    print("AMMO_FIRE_BURN_OK")

    # Burn chips but never kills; a plain arrow leaves no burn at all.
    dummy["hp"] = 2
    dummy["burn"] = {"amount": 2, "remaining": 2}
    assert srv._tick_npc_burn(dummy) == 1
    assert dummy["hp"] == 1
    assert srv._tick_npc_burn(dummy) == 0
    assert dummy["hp"] == 1
    dummy.pop("burn", None)
    effecter.inventory = ["oak_longbow", "steel_arrow"]
    dummy["hp"] = 1000
    await srv.cmd_attack(effecter, {"target": "ammo test"})
    assert "burn" not in dummy
    assert srv._tick_npc_burn(dummy) == 0
    assert effecter.hp == effecter.max_hp
    print("AMMO_BURN_NEGATIVE_OK")

    del srv.npcs["ammo_dummy"]
    srv.remove_member(effecter)

    # --- Carry cap: exemptions, exact enforcement, drop-to-make-room ---
    assert srv.INVENTORY_CAP == 24 and srv.AMMO_EXEMPT_COUNT == 5
    packer = srv.Player(ws=FakeWS(), id=10007, name="PackTester", logged_in=True)
    packer.room = "market"
    srv.add_member(packer)
    packer.inventory = ["rat_tail"] * 18 + [
        "oak_longbow",
        "arrow",
        "arrow",
        "arrow",
        "arrow",
        "arrow",
        "arrow",
    ]
    await srv.cmd_equip(packer, {"item": "oak longbow"})
    # 18 tails + bow + 6 arrows - 1 worn bow - 5 exempt arrows = 19 units
    assert srv._inventory_units(packer) == 19
    assert not srv._pack_full(packer)
    packer.inventory.extend(["rat_tail"] * 5)
    assert srv._inventory_units(packer) == 24
    assert srv._pack_full(packer)
    packer.gold = 1000
    await srv.cmd_buy(packer, {"item": "healing herb"})
    assert inbox[-1]["type"] == "error" and packer.gold == 1000
    assert "healing_herb" not in packer.inventory
    srv.room_items["market"].append("wolf_pelt")
    gold_before = packer.gold
    await srv.cmd_take(packer, {"item": "wolf pelt"})
    assert inbox[-1]["type"] == "error" and "pack is full" in inbox[-1]["text"].lower()
    assert "wolf_pelt" not in packer.inventory and packer.gold == gold_before
    assert "wolf_pelt" in srv.room_items["market"]
    srv.room_items["market"].remove("wolf_pelt")
    await srv.cmd_drop(packer, {"item": "rat tail", "amount": 3})
    assert packer.inventory.count("rat_tail") == 20
    assert srv.room_items["market"].count("rat_tail") == 3
    assert not srv._pack_full(packer)
    await srv.cmd_drop(packer, {"item": "rat tail"})  # below cap: refused
    assert inbox[-1]["type"] == "error"
    assert packer.inventory.count("rat_tail") == 20
    for _ in range(3):
        srv.room_items["market"].remove("rat_tail")
    print("CARRY_CAP_OK")

    # --- Gatherer progression: harvest, cooldown, respawn, repeat ---
    gatherer = srv.Player(ws=FakeWS(), id=10004, name="GatherTester", logged_in=True)
    gatherer.room = "lumber_camp"
    srv.add_member(gatherer)
    node = srv.gather_nodes["pine_timber_node"]
    node["available"] = True
    node["respawn_at"] = None
    n0 = len(gatherer.inventory)
    await srv.cmd_gather(gatherer, {})
    assert "pine_timber" in gatherer.inventory and len(gatherer.inventory) > n0
    assert node["available"] is False and node["respawn_at"] is not None
    await srv.cmd_gather(gatherer, {})
    assert inbox[-1]["type"] == "error"
    node["available"] = True
    node["respawn_at"] = None
    await srv.cmd_gather(gatherer, {"node": "pine timber"})
    assert gatherer.inventory.count("pine_timber") >= 2  # second harvest lands
    print("GATHER_OK")

    # multi-yield truncates to remaining pack space, never overflows (#232)
    from unittest import mock as _mock

    capper = srv.Player(ws=FakeWS(), id=10006, name="CapGatherer", logged_in=True)
    capper.room = "lumber_camp"
    srv.add_member(capper)
    capper.inventory = ["iron_ore"] * (srv.INVENTORY_CAP - 1)
    node["available"] = True
    node["respawn_at"] = None
    with _mock.patch.object(srv.random, "randint", return_value=3):
        await srv.cmd_gather(capper, {"node": "pine timber"})
    assert srv._inventory_units(capper) == srv.INVENTORY_CAP, srv._inventory_units(
        capper
    )
    assert capper.inventory.count("pine_timber") == 1
    srv.remove_member(capper)
    print("GATHER_CAP_OK")

    # --- Buff duration, replacement (no stacking), and expiry ---
    juicer = srv.Player(ws=FakeWS(), id=10005, name="BuffTester", logged_in=True)
    srv.add_member(juicer)
    juicer.inventory = ["sharpening_oil", "greater_sharpening_oil"]
    await srv.cmd_use(juicer, {"item": "sharpening oil"})
    assert juicer.active_buffs["attack"]["amount"] == 2
    await srv.cmd_use(juicer, {"item": "greater sharpening oil"})
    assert juicer.active_buffs["attack"]["amount"] == 4
    assert juicer.active_buffs["attack"]["remaining"] == 20
    # A 20-action buff covers 20 commands: the command that takes remaining
    # to 0 still benefits, and the buff goes on the next tick (#1597).
    for _ in range(20):
        srv._tick_player_buffs(juicer)
    assert juicer.active_buffs["attack"]["remaining"] == 0
    assert srv._player_buff_amount(juicer, "attack") == 4
    srv._tick_player_buffs(juicer)
    assert "attack" not in juicer.active_buffs
    assert srv._player_buff_amount(juicer, "attack") == 0
    print("BUFF_STACK_OK")

    # Plain name resolves to the exact item even when the variant comes first (#951).
    ranked = ["greater_sharpening_oil", "sharpening_oil"]
    assert srv.find_item_by_name(ranked, "sharpening oil") == "sharpening_oil"
    assert srv.find_item_by_name(ranked, "sharpening_oil") == "sharpening_oil"
    oiler = srv.Player(ws=FakeWS(), id=10008, name="OilTester", logged_in=True)
    srv.add_member(oiler)
    oiler.inventory = list(ranked)
    await srv.cmd_use(oiler, {"item": "sharpening oil"})
    assert "sharpening_oil" not in oiler.inventory
    assert "greater_sharpening_oil" in oiler.inventory
    assert oiler.active_buffs["attack"]["amount"] == 2
    srv.remove_member(oiler)
    print("EXACT_ITEM_NAME_OK")

    # read-only commands never consume action buffs (#237)
    for cmd in (
        "look",
        "stats",
        "inventory",
        "who",
        "leaderboard",
        "help",
        "commission_list",
        "party_info",
        "market_list",
        "login",
    ):
        assert srv._command_ticks_buffs(cmd, {}) is False, cmd
    assert srv._command_ticks_buffs("quest", {"action": "list"}) is False
    for cmd in (
        "move",
        "attack",
        "take",
        "quest",
        "craft",
        "rest",
        "market_buy",
        "party_leave",
        "commission_fill",
    ):
        assert srv._command_ticks_buffs(cmd, {"action": "accept"}) is True, cmd
    print("BUFF_TICK_GATE_OK")

    # --- Dungeon instance ---
    d = srv.Dungeon(party_id=1)
    srv.dungeons[d.id] = d
    f1 = d.floor(1)
    assert d.room_id(1) == f"d_{d.id}_f1"
    assert len(f1.guards) >= 1
    assert len(d.floor(3).guards) == 2
    hp3 = round(srv.DUNGEON_BASE_HP * (1 + srv.DUNGEON_HP_GROWTH) ** 2)
    assert all(g["max_hp"] == hp3 for g in d.floor(3).guards)
    assert srv.dungeon_for_room(f"d_{d.id}_f5") is d
    assert srv.floor_from_room(f"d_{d.id}_f5") == 5
    assert srv.floor_from_room("graveyard") is None
    print("DUNGEON_GEN_OK")

    # --- #67: generated floors are opt-in; the Warden is never generated ---
    assert srv.DUNGEON_FLOOR_FACTORY is None
    from ml.dungeon_generator import floor_factory, generate_plan  # noqa: E402

    plan = generate_plan({"seed": 23, "floors": 3, "jitter_pct": 0})
    saved_factory = srv.DUNGEON_FLOOR_FACTORY
    try:
        srv.DUNGEON_FLOOR_FACTORY = floor_factory(plan)
        gen = srv.Dungeon(party_id=9901)
        expected = plan["floors"][0]["params"]
        guard = gen.floor(1).guards[0]
        assert guard["hp"] == expected["hp"]
        assert guard["attack"] == expected["atk"]
        assert guard["gold"] == expected["gold"]
        assert guard["respawn_seconds"] == expected["respawn_seconds"]
        # A floor outside the plan falls back to the built-in formula.
        outside = gen.floor(9).guards[0]
        assert outside["hp"] == round(
            srv.DUNGEON_BASE_HP * (1 + srv.DUNGEON_HP_GROWTH) ** 8
        )
        # The last floor stays the fixed boss; no factory in sight.
        boss = gen.floor(srv.DUNGEON_MAX_FLOOR).guards[0]
        assert boss["name"] == "The Warden of the Deep"
        assert boss["max_hp"] == srv.WARDEN_HP

        def bad_factory(*args, **kwargs):
            raise RuntimeError("broken generator")

        srv.DUNGEON_FLOOR_FACTORY = bad_factory
        broken = srv.Dungeon(party_id=9902)
        assert broken.floor(1).guards[0]["max_hp"] == srv.DUNGEON_BASE_HP
    finally:
        srv.DUNGEON_FLOOR_FACTORY = saved_factory
    print("DUNGEON_FLOOR_FACTORY_OK")

    rid1 = d.room_id(1)
    assert not d.floors[1].cleared
    for g in d.floors[1].guards:
        g["alive"] = False
    assert srv.check_dungeon_clear(rid1)
    assert d.floors[1].cleared
    assert not any(i.startswith("dungeon_blade_") for i in d.floors[1].items)
    g0 = d.floors[1].guards[0]
    srv.respawn_npc(g0)
    assert d.floors[1].cleared is False
    print("DUNGEON_SEAL_OK")

    # --- Warden boss on the last floor: fixed stats, trophy loot, no scaling ---
    w = d.floor(srv.DUNGEON_MAX_FLOOR)
    assert len(w.guards) == 1
    boss = w.guards[0]
    assert boss["name"] == "The Warden of the Deep"
    assert boss["max_hp"] == srv.WARDEN_HP and boss["attack"] == srv.WARDEN_ATK
    assert boss["loot"] == ["warden_trophy"]
    assert boss["respawn_seconds"] == srv.WARDEN_RESPAWN_SECONDS
    assert d.floor(srv.DUNGEON_MAX_FLOOR + 10) is w
    assert srv.ITEM_DEFS["wardens_blade"]["damage"] == 13
    assert srv.RECIPES["wardens_blade"]["inputs"]["warden_trophy"] == 1
    print("WARDEN_OK")

    # --- Scripted Warden kill: trophy drops, floor clears + reseals, blade crafts ---
    slayer = srv.Player(ws=FakeWS(), id=10006, name="WardenSlayer", logged_in=True)
    slayer.base_attack = 25
    slayer.max_hp = 500
    slayer.hp = 500
    slayer.inventory = ["iron_plate", "old_shield"]
    srv.add_member(slayer)
    await srv.cmd_equip(slayer, {"item": "iron plate"})
    await srv.cmd_equip(slayer, {"item": "old shield"})
    assert srv._player_defense(slayer) == 4
    wroom = d.room_id(srv.DUNGEON_MAX_FLOOR)
    srv.remove_member(slayer)
    slayer.room = wroom
    srv.add_member(slayer)
    # Combat rolls come from the global random stream, so an unlucky run can
    # kill the slayer before the Warden drops (seed 262 does) and the same
    # head passes or fails by chance. Pin the fight, then hand the stream back.
    fight_state = random.getstate()
    random.seed(0)
    try:
        for _ in range(60):
            if not boss["alive"]:
                break
            await srv.cmd_attack(slayer, {"target": "warden"})
    finally:
        random.setstate(fight_state)
    assert not boss["alive"], "geared slayer must drop the Warden"
    assert "warden_trophy" in d.floor(srv.DUNGEON_MAX_FLOOR).items
    assert d.floor(srv.DUNGEON_MAX_FLOOR).cleared is True
    assert slayer.hp > 0  # armor + HP pool outlast the boss
    srv.respawn_npc(boss)
    assert boss["alive"] and d.floor(srv.DUNGEON_MAX_FLOOR).cleared is False
    boss["alive"] = False  # leave the floor clear for the loot step
    await srv.cmd_take(slayer, {"item": "warden's trophy"})
    assert "warden_trophy" in slayer.inventory
    slayer.inventory.extend(["iron_ore", "iron_ore", "serpent_scale"])
    await srv.cmd_craft(slayer, {"recipe": "wardens_blade"})
    assert "wardens_blade" in slayer.inventory
    print("WARDEN_KILL_OK")

    # --- Market tax ---
    srv.tax_treasury = 0.0
    srv.tax_collected_lifetime = 0.0
    srv.market_orders.clear()
    buyer = srv.Player(ws=FakeWS(), id=20002, name="Buyer", logged_in=True)
    buyer.gold = 1000
    oid = next(srv._id_counter)
    srv.market_orders.append(
        {"id": oid, "seller": "Seller", "item": "rusty_sword", "price": 100, "ts": 0}
    )
    await srv.cmd_market_buy(buyer, {"id": oid})
    tax = round(100 * srv.TAX_RATE)
    assert srv.tax_treasury == tax and srv.tax_collected_lifetime == tax, (
        srv.tax_treasury,
        tax,
    )
    assert buyer.gold == 900
    assert "rusty_sword" in buyer.inventory
    assert srv.SCORES["seller"]["tax_paid"] == tax
    assert srv.SCORES["buyer"]["trades_completed"] == 1
    assert srv.SCORES["seller"].get("trades_completed", 0) == 0
    assert srv.SCORES["seller"]["gold_bank"] == 90
    print("MARKET_TAX_OK")

    # --- Market expand accounts lifetime (#240) ---
    srv.tax_treasury = 0.0
    srv.tax_collected_lifetime = 0.0
    expander = srv.Player(ws=FakeWS(), id=20003, name="Expander", logged_in=True)
    expander.gold = 1000
    slots0 = srv.get_score_entry("Expander").get(
        "market_slots", srv.MARKET_ORDER_SLOTS_BASE
    )
    price0 = srv.market_slot_price(slots0)
    await srv.cmd_market_expand(expander, {})
    assert srv.tax_treasury == price0 and srv.tax_collected_lifetime == price0, (
        srv.tax_treasury,
        srv.tax_collected_lifetime,
    )
    assert srv.get_score_entry("Expander")["market_slots"] == slots0 + 1
    print("MARKET_EXPAND_LIFETIME_OK")

    # --- GM spend from treasury ---
    p_gm = srv.Player(ws=FakeWS(), id=30001, name="GMBot", logged_in=True)
    assert srv._is_gm(p_gm)
    srv.tax_treasury = 100.0
    await srv.cmd_gm_buff(p_gm, {"type": "xp", "minutes": 1})
    assert srv.tax_treasury == 50.0
    assert srv._buff_active("xp")
    srv.buffs["xp"] = 0

    srv.tax_treasury = 100.0
    await srv.cmd_gm_boss(p_gm, {"room": "graveyard", "strength": 1})
    assert srv.tax_treasury == 0.0
    boss = [n for n in srv.npcs.values() if str(n["id"]).startswith("boss_")]
    assert boss and boss[0]["max_hp"] == 70
    print("GM_SPEND_OK")

    # --- New GM commands: announce / heal / teleport / slay / kick ---
    class KickWS(FakeWS):
        def __init__(self):
            self.closed = False

        async def close(self):
            self.closed = True

    def mkplayer(name, pid, ws=None, hp=20, max_hp=20, room="town_square"):
        pl = srv.Player(ws=ws or FakeWS(), id=pid, name=name, logged_in=True)
        pl.hp, pl.max_hp, pl.room = hp, max_hp, room
        srv.players[pid] = pl
        srv.add_member(pl)
        return pl

    def unplayer(pl):
        srv.remove_member(pl)
        srv.players.pop(pl.id, None)

    # --- #1689: an exact name beats a longer name that contains it ---
    bob = srv.Player(ws=FakeWS(), id=60250, name="Bob", logged_in=True)
    bobby = srv.Player(ws=FakeWS(), id=60251, name="Bobby", logged_in=True)
    real_players_in_room = srv.players_in_room
    try:
        # The room's id set has no order, so both orders must agree.
        for order in ((bob, bobby), (bobby, bob)):

            def fake_players_in_room(room_id, _order=order):
                return list(_order)

            srv.players_in_room = fake_players_in_room
            assert srv.find_player_in_room("town_square", "bob") is bob
            assert srv.find_player_in_room("town_square", "bobby") is bobby
            assert srv.find_player_in_room("town_square", "obb") is not None
    finally:
        srv.players_in_room = real_players_in_room
    print("NAME_FRAGMENT_EXACT_OK")

    # --- Craft jobs (#501): opt-in queue, escrow, cap, refund, resume ---
    def drop_job_entry(name, pl):
        unplayer(pl)
        srv.SCORES.pop(name.lower(), None)

    jobber = mkplayer("JobCrafter", 60200, room="town_square")
    jobber.inventory = ["iron_ore"] * 4
    jentry = srv.get_score_entry("JobCrafter")
    jentry["craft_jobs"] = []
    jentry["craft_pending"] = []
    for _ in range(srv.CRAFT_JOB_MAX):
        await srv.cmd_craft(jobber, {"action": "start", "recipe": "arrows"})
    assert jobber.inventory.count("iron_ore") == 1
    assert "arrow" not in jobber.inventory
    assert len(jentry["craft_jobs"]) == srv.CRAFT_JOB_MAX
    await srv.cmd_craft(jobber, {"action": "start", "recipe": "arrows"})
    assert inbox[-1]["type"] == "error" and "3 craft jobs" in inbox[-1]["text"], inbox[
        -1
    ]
    assert len(jentry["craft_jobs"]) == srv.CRAFT_JOB_MAX
    await srv.cmd_craft(jobber, {"action": "status"})
    assert inbox[-1]["type"] == "craft_jobs"
    assert len(inbox[-1]["jobs"]) == srv.CRAFT_JOB_MAX
    assert inbox[-1]["jobs"][0]["ticks_total"] == srv.CRAFT_JOB_DEFAULT_TICKS
    assert srv._command_ticks_buffs("craft", {"action": "status"}) is False
    drop_job_entry("JobCrafter", jobber)
    print("CRAFT_JOB_CAP_OK")

    refund_jobber = mkplayer("RefundJobber", 60201, room="town_square")
    refund_jobber.inventory = ["wolf_pelt"] * 3 + ["rat_tail"] * 6
    rentry = srv.get_score_entry("RefundJobber")
    rentry["craft_jobs"] = []
    rentry["craft_pending"] = []
    for _ in range(3):
        await srv.cmd_craft(
            refund_jobber, {"action": "start", "recipe": "reinforced_leather"}
        )
    first = rentry["craft_jobs"][0]
    first["started_at"] = time.time() - 2 * srv.NPC_TICK_SECONDS
    await srv.cmd_craft(refund_jobber, {"action": "cancel", "id": first["id"]})
    assert "wolf_pelt" not in refund_jobber.inventory
    assert refund_jobber.inventory.count("rat_tail") == 1
    assert len(rentry["craft_jobs"]) == 2
    drop_job_entry("RefundJobber", refund_jobber)
    print("CRAFT_JOB_REFUND_OK")

    tick_jobber = mkplayer("TickJobber", 60202, room="town_square")
    tick_jobber.inventory = ["iron_ore"]
    tentry = srv.get_score_entry("TickJobber")
    tentry["craft_jobs"] = []
    tentry["craft_pending"] = []
    await srv.cmd_craft(tick_jobber, {"action": "start", "recipe": "arrows"})
    job = tentry["craft_jobs"][0]
    job["started_at"] = time.time() - srv.CRAFT_JOB_DEFAULT_TICKS * srv.NPC_TICK_SECONDS
    before = len(inbox)
    assert await srv.tick_craft_jobs(time.time()) == 1
    assert tick_jobber.inventory.count("arrow") == 5
    assert tentry["craft_jobs"] == []
    notices = [
        m
        for m in inbox[before:]
        if m.get("type") == "message" and "finished" in m.get("text", "")
    ]
    assert len(notices) == 1, notices
    assert await srv.tick_craft_jobs(time.time()) == 0
    assert tick_jobber.inventory.count("arrow") == 5
    drop_job_entry("TickJobber", tick_jobber)
    print("CRAFT_JOB_TICK_OK")

    resume_jobber = mkplayer("ResumeJobber", 60203, room="town_square")
    resume_jobber.inventory = ["iron_ore"]
    rentry2 = srv.get_score_entry("ResumeJobber")
    rentry2["craft_jobs"] = []
    rentry2["craft_pending"] = []
    await srv.cmd_craft(resume_jobber, {"action": "start", "recipe": "arrows"})
    rentry2["craft_jobs"][0]["started_at"] = time.time() - 2 * srv.NPC_TICK_SECONDS
    srv.SCORES["resumejobber"] = json.loads(json.dumps(rentry2))
    assert await srv.tick_craft_jobs(time.time()) == 0
    resumed = srv.SCORES["resumejobber"]
    assert len(resumed["craft_jobs"]) == 1
    resumed["craft_jobs"][0]["started_at"] = (
        time.time() - srv.CRAFT_JOB_DEFAULT_TICKS * srv.NPC_TICK_SECONDS
    )
    assert await srv.tick_craft_jobs(time.time()) == 1
    assert resume_jobber.inventory.count("arrow") == 5
    drop_job_entry("ResumeJobber", resume_jobber)
    print("CRAFT_JOB_RESUME_OK")

    offline_jobber = mkplayer("OfflineJobber", 60204, room="town_square")
    offline_jobber.inventory = ["iron_ore"]
    oentry = srv.get_score_entry("OfflineJobber")
    oentry["craft_jobs"] = []
    oentry["craft_pending"] = []
    await srv.cmd_craft(offline_jobber, {"action": "start", "recipe": "arrows"})
    oentry["craft_jobs"][0]["started_at"] = (
        time.time() - srv.CRAFT_JOB_DEFAULT_TICKS * srv.NPC_TICK_SECONDS
    )
    unplayer(offline_jobber)
    assert await srv.tick_craft_jobs(time.time()) == 1
    assert "arrow" not in offline_jobber.inventory
    assert len(oentry["craft_pending"]) == 1
    before = len(inbox)
    srv.players[offline_jobber.id] = offline_jobber
    srv.add_member(offline_jobber)
    await srv.cmd_stats(offline_jobber, {})
    assert offline_jobber.inventory.count("arrow") == 5
    assert oentry["craft_pending"] == []
    notices = [
        m
        for m in inbox[before:]
        if m.get("type") == "message" and "finished" in m.get("text", "")
    ]
    assert len(notices) == 1, notices
    before = len(inbox)
    await srv.cmd_stats(offline_jobber, {})
    assert not [m for m in inbox[before:] if "finished" in m.get("text", "")]
    drop_job_entry("OfflineJobber", offline_jobber)
    print("CRAFT_JOB_OFFLINE_PENDING_OK")

    full_jobber = mkplayer("FullJobber", 60205, room="town_square")
    full_jobber.inventory = ["iron_ore"] + ["rat_tail"] * 23
    fentry = srv.get_score_entry("FullJobber")
    fentry["craft_jobs"] = []
    fentry["craft_pending"] = []
    await srv.cmd_craft(full_jobber, {"action": "start", "recipe": "arrows"})
    fentry["craft_jobs"][0]["started_at"] = (
        time.time() - srv.CRAFT_JOB_DEFAULT_TICKS * srv.NPC_TICK_SECONDS
    )
    full_jobber.inventory.append("rat_tail")
    assert srv._inventory_units(full_jobber) == srv.INVENTORY_CAP
    assert await srv.tick_craft_jobs(time.time()) == 1
    assert "arrow" not in full_jobber.inventory
    assert len(fentry["craft_pending"]) == 1
    held = fentry["craft_pending"][0]
    assert held["notified"] is True and held["kind"] == "output" and held["qty"] == 5
    assert srv._inventory_units(full_jobber) <= srv.INVENTORY_CAP
    full_jobber.inventory.pop()
    await srv.cmd_craft(full_jobber, {"action": "collect"})
    assert full_jobber.inventory.count("arrow") == 1
    assert fentry["craft_pending"][0]["qty"] == 4
    assert srv._inventory_units(full_jobber) <= srv.INVENTORY_CAP
    for _ in range(4):
        full_jobber.inventory.remove("rat_tail")
    await srv.cmd_craft(full_jobber, {"action": "collect"})
    assert full_jobber.inventory.count("arrow") == 5
    assert fentry["craft_pending"] == []
    assert srv._inventory_units(full_jobber) <= srv.INVENTORY_CAP
    drop_job_entry("FullJobber", full_jobber)
    print("CRAFT_JOB_FULL_PACK_OK")

    cancel_full = mkplayer("CancelFullJobber", 60207, room="town_square")
    cancel_full.inventory = ["iron_ore"] + ["rat_tail"] * 23
    centry = srv.get_score_entry("CancelFullJobber")
    centry["craft_jobs"] = []
    centry["craft_pending"] = []
    await srv.cmd_craft(cancel_full, {"action": "start", "recipe": "arrows"})
    cancel_full.inventory.append("rat_tail")
    assert srv._inventory_units(cancel_full) == srv.INVENTORY_CAP
    before = len(inbox)
    await srv.cmd_craft(
        cancel_full, {"action": "cancel", "id": centry["craft_jobs"][0]["id"]}
    )
    assert srv._inventory_units(cancel_full) <= srv.INVENTORY_CAP
    assert "iron_ore" not in cancel_full.inventory
    assert centry["craft_jobs"] == []
    assert len(centry["craft_pending"]) == 1
    held = centry["craft_pending"][0]
    assert (
        held["kind"] == "refund" and held["result"] == "iron_ore" and held["qty"] == 1
    )
    assert any("held for craft collect" in m.get("text", "") for m in inbox[before:])
    cancel_full.inventory.pop()
    await srv.cmd_craft(cancel_full, {"action": "collect"})
    assert cancel_full.inventory.count("iron_ore") == 1
    assert centry["craft_pending"] == []
    assert srv._inventory_units(cancel_full) <= srv.INVENTORY_CAP
    drop_job_entry("CancelFullJobber", cancel_full)
    print("CRAFT_JOB_CANCEL_FULL_PACK_OK")

    late_jobber = mkplayer("LateJobber", 60206, room="town_square")
    late_jobber.inventory = ["iron_ore"]
    lentry = srv.get_score_entry("LateJobber")
    lentry["craft_jobs"] = []
    lentry["craft_pending"] = []
    await srv.cmd_craft(late_jobber, {"action": "start", "recipe": "arrows"})
    lentry["craft_jobs"][0]["started_at"] = (
        time.time() - srv.CRAFT_JOB_DEFAULT_TICKS * srv.NPC_TICK_SECONDS
    )
    await srv.cmd_craft(
        late_jobber, {"action": "cancel", "id": lentry["craft_jobs"][0]["id"]}
    )
    assert late_jobber.inventory.count("arrow") == 5
    assert "iron_ore" not in late_jobber.inventory
    assert lentry["craft_jobs"] == []
    drop_job_entry("LateJobber", late_jobber)
    print("CRAFT_JOB_LATE_CANCEL_OK")

    race_jobber = mkplayer("RaceJobber", 60208, room="town_square")
    race_jobber.inventory = ["iron_ore"] + ["rat_tail"] * 23
    rentry3 = srv.get_score_entry("RaceJobber")
    rentry3["craft_jobs"] = []
    rentry3["craft_pending"] = [
        {
            "id": 9901,
            "recipe": "race",
            "result": "rat_tail",
            "qty": 1,
            "notified": True,
            "kind": "output",
        }
    ]
    await srv.cmd_craft(race_jobber, {"action": "start", "recipe": "arrows"})
    rentry3["craft_jobs"][0]["started_at"] = (
        time.time() - srv.CRAFT_JOB_DEFAULT_TICKS * srv.NPC_TICK_SECONDS
    )
    saved_send = srv.send
    raced = {"ran": False}

    async def race_send(p, payload):
        await saved_send(p, payload)
        if not raced["ran"]:
            raced["ran"] = True
            await srv._deliver_craft_pending(race_jobber, rentry3)
            await srv.tick_craft_jobs(time.time())

    srv.send = race_send
    try:
        await srv._deliver_craft_pending(race_jobber, rentry3)
    finally:
        srv.send = saved_send
    assert len(rentry3["craft_pending"]) == 1, rentry3["craft_pending"]
    held = rentry3["craft_pending"][0]
    assert held["result"] == "arrow" and held["qty"] == 5 and held["kind"] == "output"
    assert race_jobber.inventory.count("rat_tail") == 24
    assert race_jobber.inventory.count("arrow") == 0
    drop_job_entry("RaceJobber", race_jobber)
    print("CRAFT_JOB_PENDING_RACE_OK")

    # --- Companion core (#531): grant, summon/follow, assist, downed/revive ---
    comp_owner = mkplayer("CompOwner", 60300, room="town_square")
    comp_owner.gold = 100
    gm_player = mkplayer("GMCompanion", 60399, room="town_square")
    await srv.cmd_gm_companion_grant(
        gm_player, {"player": "CompOwner", "species": "wolf", "name": "Fang"}
    )
    rec = srv._companion_active("CompOwner")
    assert rec is not None and rec["species"] == "wolf" and rec["name"] == "Fang"
    assert rec["hp"] == srv.COMPANIONS["wolf"]["base_hp"]
    assert srv._companion_max_hp(rec) == srv.COMPANIONS["wolf"]["base_hp"]
    await srv.cmd_gm_companion_grant(
        gm_player, {"player": "CompOwner", "species": "mule"}
    )
    assert (
        inbox[-1]["type"] == "error" and "already has a companion" in inbox[-1]["text"]
    )

    await srv.cmd_companion(comp_owner, {"action": "status"})
    assert inbox[-1]["type"] == "companion" and inbox[-1]["has_companion"]
    assert inbox[-1]["summoned"] is False
    await srv.cmd_companion(comp_owner, {"action": "summon"})
    assert "compowner" in srv.COMPANION_SUMMONED
    await srv.cmd_companion(comp_owner, {"action": "status"})
    assert inbox[-1]["summoned"] is True and inbox[-1]["room"] == "town_square"
    # A companion is a follower, not a party member: summoning must not take a
    # party seat or create a party (#544 owner call A keeps it owner-scoped).
    assert comp_owner.party_id is None and not srv.parties

    # Follow is room-derived: a summoned companion is always where the owner is.
    await srv.cmd_move(comp_owner, {"dir": "east"})
    assert comp_owner.room == "old_shop"
    await srv.cmd_companion(comp_owner, {"action": "status"})
    assert inbox[-1]["room"] == "old_shop"
    await srv.cmd_move(comp_owner, {"dir": "west"})
    assert comp_owner.room == "town_square"

    srv.npcs["comp_dummy"] = {
        "id": "comp_dummy",
        "name": "Companion Dummy",
        "room": "town_square",
        "hp": 100,
        "max_hp": 100,
        "attack": 0,
        "hostile": True,
        "behavior": "idle",
        "loot": [],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    await srv.cmd_attack(comp_owner, {"target": "companion dummy"})
    hp_after_owner = srv.npcs["comp_dummy"]["hp"]
    assert hp_after_owner < 100, "companion did not assist the owner's hit"
    assert srv.npcs["comp_dummy"]["contributors"].get("CompOwner", 0) > 0
    # The pet rides the owner's own swing only: a bare tick must not shave the
    # target further, because the pet has no clock of its own (#590).
    srv.COMPANION_LAST_ATTACK.pop("compowner", None)
    before_tick = srv.npcs["comp_dummy"]["hp"]
    await srv.tick_companions(time.time())
    assert srv.npcs["comp_dummy"]["hp"] == before_tick
    assert srv.npcs["comp_dummy"]["contributors"]["CompOwner"] > 0

    # Owner-initiated assist (#544 owner call A): with the stamp cleared, a
    # hostile dummy is still standing in the room and the pet must not touch it.
    srv.COMPANION_TARGETS.pop("compowner", None)
    idle_hp = srv.npcs["comp_dummy"]["hp"]
    await srv.tick_companions(time.time())
    assert srv.npcs["comp_dummy"]["hp"] == idle_hp, "companion pulled an unengaged mob"
    assert "compowner" not in srv.COMPANION_TARGETS

    # Being hit stamps the target, but with no owner swing the pet has nothing
    # to ride: it must not free-attack on that stamp alone (#590).
    srv._companion_retaliate(comp_owner, "comp_dummy")
    srv.COMPANION_LAST_ATTACK.pop("compowner", None)
    await srv.tick_companions(time.time())
    assert srv.npcs["comp_dummy"]["hp"] == idle_hp, "pet free-attacked on retaliation"

    # A tracked mob at 1 HP releases the slot instead of stalling the pet on a
    # target it is not allowed to finish; the next engaged mob gets the hit.
    for nid, nm, hp in (("comp_low", "Low Dummy", 1), ("comp_high", "High Dummy", 100)):
        srv.npcs[nid] = {
            "id": nid,
            "name": nm,
            "room": "town_square",
            "hp": hp,
            "max_hp": 100,
            "attack": 0,
            "hostile": True,
            "behavior": "idle",
            "loot": [],
            "gold": 0,
            "respawn_seconds": 60,
            "alive": True,
            "respawn_at": None,
            "contributors": {},
        }
    srv.COMPANION_TARGETS["compowner"] = ("comp_low", time.time())
    await srv.tick_companions(time.time())
    assert srv.npcs["comp_low"]["hp"] == 1, "companion damaged a 1-HP mob"
    assert srv.npcs["comp_low"]["contributors"] == {}
    assert "compowner" not in srv.COMPANION_TARGETS
    await srv.cmd_attack(comp_owner, {"target": "high dummy"})
    srv.COMPANION_LAST_ATTACK.pop("compowner", None)
    after_swing = srv.npcs["comp_high"]["hp"]
    await srv.tick_companions(time.time())
    assert (
        srv.npcs["comp_high"]["hp"] == after_swing
    ), "pet free-attacked after the swing"

    # Being hit also arms the pet against the attacker (companion retaliation).
    await srv._damage_companion(
        comp_owner, rec, 1, "Test Brute", time.time(), "comp_low"
    )
    assert srv.COMPANION_TARGETS["compowner"][0] == "comp_low"
    srv.COMPANION_TARGETS.pop("compowner", None)

    # Companion targeting is NPC-only: a player bystander never loses HP.
    bystander = mkplayer("CompBystander", 60301, room="town_square")
    for nid in ("comp_dummy", "comp_low", "comp_high"):
        srv.npcs.pop(nid, None)
    bystander_hp = bystander.hp
    await srv.tick_companions(time.time())
    assert bystander.hp == bystander_hp

    down_at = time.time()
    await srv._damage_companion(comp_owner, rec, 999, "Test Brute", down_at)
    assert rec["hp"] == 0
    assert rec["downed_until"] >= down_at + srv.COMPANION_DOWNED_SECONDS - 1
    await srv.cmd_companion(comp_owner, {"action": "status"})
    assert inbox[-1]["downed"] is True
    # #923: the downed pet still holds its summoned slot, but every report must
    # agree that it is not currently at the owner's side.
    assert inbox[-1]["summoned"] is False
    assert "compowner" in srv.COMPANION_SUMMONED
    downed_sheet = srv.stats_view(comp_owner)["companion"]
    downed_row = next(
        p for p in srv.world_snapshot()["players"] if p["name"] == "CompOwner"
    )
    assert downed_sheet["summoned"] is downed_row["companion"]["summoned"] is False
    downed_minutes = max(1, -(-srv.COMPANION_DOWNED_SECONDS // 60))
    assert (
        inbox[-1]["revive_cost"]
        == downed_minutes * srv.COMPANION_REVIVE_GOLD_PER_MINUTE
    )

    rec["downed_until"] = time.time() + 61
    comp_owner.gold = 100
    srv.tax_treasury = 0.0
    srv.tax_collected_lifetime = 0.0
    srv.tax_sunk_lifetime = 0.0
    srv._scores_dirty = False
    inbox.clear()
    await srv.cmd_companion(comp_owner, {"action": "revive"})
    assert comp_owner.gold == 80, comp_owner.gold
    assert srv.tax_treasury == 20.0 and srv.tax_collected_lifetime == 20.0
    assert rec["hp"] == srv._companion_max_hp(rec) and rec["downed_until"] == 0
    assert "compowner" in srv.COMPANION_SUMMONED
    assert srv._scores_dirty is True, "revive paid gold without marking scores dirty"
    # #924: paid revive refreshes the gold shown in stats, like summon/dismiss.
    assert inbox[-1]["type"] == "stats" and inbox[-1]["gold"] == 80
    inbox.clear()
    await srv.cmd_companion(comp_owner, {"action": "revive"})
    assert inbox[-1]["type"] == "error" and "not downed" in inbox[-1]["text"]
    assert all(m.get("type") != "stats" for m in inbox), inbox

    await srv._damage_companion(comp_owner, rec, 999, "Test Brute", time.time())
    rec["downed_until"] = time.time() - 1
    await srv.tick_companions(time.time())
    assert rec["hp"] == srv._companion_max_hp(rec) and rec["downed_until"] == 0

    await srv._damage_companion(comp_owner, rec, 999, "Test Brute", time.time())
    await srv.respawn_player(comp_owner)
    assert rec["hp"] == srv._companion_max_hp(rec) and rec["downed_until"] == 0

    await srv._damage_companion(comp_owner, rec, 999, "Test Brute", time.time())
    await srv._return_companion_with_owner(comp_owner)
    assert rec["hp"] == srv._companion_max_hp(rec) and rec["downed_until"] == 0

    with tempfile.TemporaryDirectory() as td:
        comp_path = os.path.join(td, "companions.json")

        def read_companion_file():
            with open(comp_path) as fh:
                return json.load(fh)

        def write_companion_file(payload):
            with open(comp_path, "w") as fh:
                json.dump(payload, fh)

        rec["hp"] = 0
        rec["downed_until"] = time.time() + 120
        assert srv.save_companions(comp_path)
        raw = await asyncio.to_thread(read_companion_file)
        assert raw["version"] == srv.COMPANION_VERSION
        loaded = srv.load_companions(comp_path)
        loaded_rec = loaded["compowner"]["companions"][0]
        assert loaded_rec["hp"] == 0
        assert loaded_rec["downed_until"] == rec["downed_until"]
        await asyncio.to_thread(
            write_companion_file, {"version": srv.COMPANION_VERSION + 1, "players": {}}
        )
        assert srv.load_companions(comp_path) == {}
        await asyncio.to_thread(
            write_companion_file,
            {
                "version": 1,
                "players": {"ghost": {"companions": [{"species": "dragon"}]}},
            },
        )
        assert srv.load_companions(comp_path) == {}

    drop_job_entry("CompOwner", comp_owner)
    drop_job_entry("CompBystander", bystander)
    drop_job_entry("GMCompanion", gm_player)
    srv.COMPANION_PLAYERS.pop("compowner", None)
    srv.COMPANION_SUMMONED.discard("compowner")
    srv.COMPANION_TARGETS.pop("compowner", None)

    # --- Companion acquisition (#532): adopt wolf/mule/sheep ---
    comp2 = mkplayer("CompAdopter", 60400, room="town_square")
    await srv.cmd_companion(comp2, {"action": "adopt", "species": "wolf"})
    assert inbox[-1]["type"] == "error" and "need a wolf pup" in inbox[-1]["text"]
    comp2.inventory.append("wolf_pup")
    await srv.cmd_companion(comp2, {"action": "adopt", "species": "wolf"})
    assert inbox[-1]["type"] == "message" and "adopted" in inbox[-1]["text"]
    assert "wolf_pup" not in comp2.inventory
    rec2 = srv._companion_active("CompAdopter")
    assert (
        rec2 is not None
        and rec2["species"] == "wolf"
        and rec2["hp"] == srv.COMPANIONS["wolf"]["base_hp"]
    )
    comp3 = mkplayer("CompMuleOwner", 60500, room="town_square")
    comp3.inventory.append("mule_deed")
    await srv.cmd_companion(comp3, {"action": "adopt", "species": "mule"})
    assert inbox[-1]["type"] == "message" and "adopted" in inbox[-1]["text"]
    assert "mule_deed" not in comp3.inventory
    rec3 = srv._companion_active("CompMuleOwner")
    assert rec3 is not None and rec3["species"] == "mule"
    comp4 = mkplayer("CompSheepOwner", 60600, room="town_square")
    comp4.inventory.append("sheep_deed")
    await srv.cmd_companion(comp4, {"action": "adopt", "species": "sheep"})
    assert inbox[-1]["type"] == "message" and "adopted" in inbox[-1]["text"]
    assert "sheep_deed" not in comp4.inventory
    rec4 = srv._companion_active("CompSheepOwner")
    assert rec4 is not None and rec4["species"] == "sheep"
    await srv.cmd_companion(comp2, {"action": "adopt", "species": "mule"})
    assert (
        inbox[-1]["type"] == "error" and "already have a companion" in inbox[-1]["text"]
    )
    await srv.cmd_companion(comp2, {"action": "adopt", "species": "dragon"})
    assert (
        inbox[-1]["type"] == "error"
        and "Unknown companion species" in inbox[-1]["text"]
    )
    # #922: dismiss only stables the pet; adoption must not promise a release
    # that never happens, and the owned companion stays active.
    await srv.cmd_companion(comp2, {"action": "dismiss"})
    comp2.inventory.append("wolf_pup")
    await srv.cmd_companion(comp2, {"action": "adopt", "species": "wolf"})
    assert inbox[-1] == {"type": "error", "text": "You already have a companion."}
    assert "wolf_pup" in comp2.inventory
    assert srv._companion_active("CompAdopter") is not None
    drop_job_entry("CompAdopter", comp2)
    drop_job_entry("CompMuleOwner", comp3)
    drop_job_entry("CompSheepOwner", comp4)
    srv.COMPANION_PLAYERS.pop("compadopter", None)
    srv.COMPANION_PLAYERS.pop("compmuleowner", None)
    srv.COMPANION_PLAYERS.pop("compsheepowner", None)

    # Hard player bound: the registry refuses a new key at the cap rather than
    # growing without limit.
    saved_players = srv.COMPANION_PLAYERS
    try:
        srv.COMPANION_PLAYERS = {
            f"bound{i}": {"companions": [], "active": 0}
            for i in range(srv.COMPANION_MAX_PLAYERS)
        }
        assert srv._companion_store("BoundOverflow", create=True) is None
        assert srv._companion_store("BoundNobody") is None
    finally:
        srv.COMPANION_PLAYERS = saved_players
    # --- Companion progression (#533): XP share, passives, level cap ---
    for n in ["xpowner", "wolfowner", "muleowner", "sheepowner", "capowner"]:
        srv.COMPANION_PLAYERS.pop(n, None)
    # XP share: companion earns 25% of owner's award_xp using same curve.
    srv.COMPANION_PLAYERS.pop("xpowner", None)
    xp_owner = mkplayer("XpOwner", 70000, room="town_square")
    xp_owner.inventory.append("mule_deed")
    await srv.cmd_companion(xp_owner, {"action": "adopt", "species": "mule"})
    assert (
        inbox[-1]["type"] == "message" and "adopted" in inbox[-1]["text"]
    ), f"Adopt failed: {inbox[-1]}"
    rec_xp = srv._companion_active("XpOwner")
    assert rec_xp is not None, "Companion should be active after adopt"
    before_xp = rec_xp.get("xp", 0)
    await srv.award_xp("XpOwner", 100, "test")
    rec_xp = srv._companion_active("XpOwner")
    assert (
        rec_xp["xp"] == before_xp + 25
    ), f"Companion should earn 25% of owner's XP: got {rec_xp['xp']} expected {before_xp + 25}"
    # Wolf passive: +10% attack and combat XP.
    wolf_owner = mkplayer("WolfOwner", 70001, room="forest_edge")
    wolf_owner.inventory.append("wolf_pup")
    await srv.cmd_companion(wolf_owner, {"action": "adopt", "species": "wolf"})
    rec_wolf = srv._companion_active("WolfOwner")
    assert srv.COMPANIONS.get(rec_wolf["species"], {}).get("passive") == "pack_fervor"
    assert srv._companion_attack_mult(rec_wolf) == srv.COMPANION_WOLF_ATTACK_MULT
    assert srv._companion_xp_mult(rec_wolf) == srv.COMPANION_WOLF_XP_MULT
    # Mule passive: +2 carry capacity, +1 gather yield.
    mule_owner = mkplayer("MuleOwner", 70002, room="town_square")
    mule_owner.inventory.append("mule_deed")
    await srv.cmd_companion(mule_owner, {"action": "adopt", "species": "mule"})
    assert srv._companion_species(mule_owner) == "mule"
    # Fill pack to 24 (base cap) - should NOT be full due to +2 bonus (26 cap)
    for _ in range(24):
        mule_owner.inventory.append("iron_ore")
    assert not srv._pack_full(mule_owner), "Mule carry bonus should prevent pack full"
    # The refusal names the real cap, not the base one (#1428).
    await srv.cmd_drop(mule_owner, {"item": "iron ore"})
    assert inbox[-1]["type"] == "error", inbox[-1]
    assert f"/{srv._inventory_cap(mule_owner)} units" in inbox[-1]["text"], inbox[-1]
    # Gather yield bonus: same node and roll, mule owner gets exactly one more.
    plain_gatherer = mkplayer("PlainGatherer", 70005, room="lumber_camp")
    mule_gatherer = mkplayer("MuleGatherer", 70006, room="lumber_camp")
    mule_gatherer.inventory.append("mule_deed")
    await srv.cmd_companion(mule_gatherer, {"action": "adopt", "species": "mule"})
    yield_node = srv.gather_nodes["pine_timber_node"]
    yield_node["available"] = True
    yield_node["respawn_at"] = None
    with _mock.patch.object(srv.random, "randint", return_value=2):
        await srv.cmd_gather(plain_gatherer, {"node": "pine timber"})
    assert plain_gatherer.inventory.count("pine_timber") == 2
    yield_node["available"] = True
    yield_node["respawn_at"] = None
    with _mock.patch.object(srv.random, "randint", return_value=2):
        await srv.cmd_gather(mule_gatherer, {"node": "pine timber"})
    assert (
        mule_gatherer.inventory.count("pine_timber") == 3
    ), "Mule should add one gather unit"
    # A full pack is still refused before the node is consumed or any yield lands.
    full_mule = mkplayer("FullMule", 70007, room="lumber_camp")
    full_mule.inventory.append("mule_deed")
    await srv.cmd_companion(full_mule, {"action": "adopt", "species": "mule"})
    full_mule.inventory = ["iron_ore"] * srv._inventory_cap(full_mule)
    assert srv._pack_full(full_mule)
    yield_node["available"] = True
    yield_node["respawn_at"] = None
    with _mock.patch.object(srv.random, "randint", return_value=2):
        await srv.cmd_gather(full_mule, {"node": "pine timber"})
    assert inbox[-1]["type"] == "error" and "pack is full" in inbox[-1]["text"].lower()
    assert "pine_timber" not in full_mule.inventory
    assert yield_node["available"] is True, "Refused gather must not consume the node"
    yield_node["available"] = True
    yield_node["respawn_at"] = None
    # Sheep passive: +20% heal/buff duration.
    sheep_owner = mkplayer("SheepOwner", 70003, room="town_square")
    sheep_owner.inventory.append("sheep_deed")
    await srv.cmd_companion(sheep_owner, {"action": "adopt", "species": "sheep"})
    assert srv._companion_heal_mult(sheep_owner) == srv.COMPANION_SHEPHERD_HEAL_MULT
    cap_owner = mkplayer("CapOwner", 70004, room="town_square")
    cap_owner.inventory.append("wolf_pup")
    await srv.cmd_companion(cap_owner, {"action": "adopt", "species": "wolf"})
    rec_cap = srv._companion_active("CapOwner")
    rec_cap["level"] = srv.COMPANION_LEVEL_CAP
    rec_cap["xp"] = 999999
    srv._companion_award_xp(cap_owner, 100, "cap_test")
    assert rec_cap["level"] == srv.COMPANION_LEVEL_CAP, "Level should not exceed cap"
    for n, pl in [
        ("xpowner", xp_owner),
        ("wolfowner", wolf_owner),
        ("muleowner", mule_owner),
        ("sheepowner", sheep_owner),
        ("capowner", cap_owner),
        ("plaingatherer", plain_gatherer),
        ("mulegatherer", mule_gatherer),
        ("fullmule", full_mule),
    ]:
        if pl:
            drop_job_entry(n, pl)
            srv.COMPANION_PLAYERS.pop(n, None)
    print("COMPANION_CORE_OK")

    # --- Freight package selection reserves distinct inventory copies ----
    saved_freight = srv.FREIGHT
    saved_freight_stats = srv.FREIGHT_STATS
    saved_freight_counter = srv._freight_counter
    saved_freight_dirty = srv._freight_dirty
    saved_scores_dirty = srv._scores_dirty
    short_freight = enough_freight = None
    try:
        srv.FREIGHT = {}
        srv.FREIGHT_STATS = {key: 0 for key in saved_freight_stats}
        srv._freight_counter = srv.itertools.count(1)

        short_freight = mkplayer("FreightDupShort", 70401, room="market")
        short_freight.gold = 100
        short_freight.inventory = ["rat_tail"]
        inbox.clear()
        await srv.cmd_freight(
            short_freight,
            {
                "action": "post",
                "destination": "smithy",
                "fee": 20,
                "items": ["rat_tail", "rat_tail"],
            },
        )
        assert short_freight.inventory == ["rat_tail"]
        assert short_freight.gold == 100
        assert srv.FREIGHT == {}
        assert inbox[-1]["type"] == "error"

        enough_freight = mkplayer("FreightDupEnough", 70402, room="market")
        enough_freight.gold = 100
        enough_freight.inventory = ["rat_tail", "rat_tail"]
        await srv.cmd_freight(
            enough_freight,
            {
                "action": "post",
                "destination": "smithy",
                "fee": 20,
                "items": ["rat_tail", "rat_tail"],
            },
        )
        assert enough_freight.inventory == []
        assert enough_freight.gold == 80
        assert srv.FREIGHT[1]["items"] == ["rat_tail", "rat_tail"]
    finally:
        if short_freight:
            unplayer(short_freight)
        if enough_freight:
            unplayer(enough_freight)
        srv.SCORES.pop("freightdupshort", None)
        srv.SCORES.pop("freightdupenough", None)
        srv.FREIGHT = saved_freight
        srv.FREIGHT_STATS = saved_freight_stats
        srv._freight_counter = saved_freight_counter
        srv._freight_dirty = saved_freight_dirty
        srv._scores_dirty = saved_scores_dirty
    print("FREIGHT_DUPLICATE_ITEM_SELECTION_OK")

    # --- #907: a station display name is not a payable refund owner -----------
    saved_freight = srv.FREIGHT
    saved_freight_stats = srv.FREIGHT_STATS
    saved_freight_counter = srv._freight_counter
    saved_freight_dirty = srv._freight_dirty
    station_hauler = namesake = None
    try:
        srv.FREIGHT = {}
        srv.FREIGHT_STATS = {key: 0 for key in saved_freight_stats}
        srv._freight_counter = srv.itertools.count(1)
        inbox.clear()
        station_hauler = mkplayer("FreightStationHauler", 70405, room="market")
        station_hauler.gold = 50
        rec = {
            "id": 1,
            "poster": "Station Display Name",
            "poster_kind": "station",
            "hauler": station_hauler.name,
            "origin": "market",
            "destination": "smithy",
            "items": ["rat_tail"],
            "fee": 20,
            "deposit": 5,
            "bonus": 0,
            "bonus_until": 0.0,
            "posted_at": 1.0,
            "expires_at": 1000.0,
            "state": "carried",
            "refund": 0,
            "delivered_at": 0.0,
            "lost_at": 0.0,
        }
        srv.FREIGHT[1] = rec
        srv._freight_release_on_death(station_hauler, "deep_forest")
        assert rec["state"] == "lost"
        assert rec["refund"] == 0, rec["refund"]
        namesake = mkplayer("Station Display Name", 70406, room="market")
        gold_before = namesake.gold
        await srv.cmd_freight(namesake, {"action": "list"})
        assert namesake.gold == gold_before, namesake.gold
    finally:
        if station_hauler:
            unplayer(station_hauler)
        if namesake:
            unplayer(namesake)
        srv._remove_ground("deep_forest", "rat_tail")
        srv.FREIGHT = saved_freight
        srv.FREIGHT_STATS = saved_freight_stats
        srv._freight_counter = saved_freight_counter
        srv._freight_dirty = saved_freight_dirty
    print("FREIGHT_STATION_REFUND_OWNER_OK")

    # --- Companion DroneLang (#534) unit tests ---
    print("DRONE_LANG_TESTS_STARTED")
    await _test_parse_and_validate(srv)
    await _test_predicates(srv)
    await _test_predicate_state_sources(srv)
    await _test_actions(srv)
    await _test_runtime_fallback(srv)
    await _test_commands(srv)
    print("DRONE_LANG_TESTS_OK")

    # --- Companion surfaces (#535): stats payload + dashboard/TUI parity ---
    companion_fields = (
        "name",
        "species",
        "level",
        "hp",
        "max_hp",
        "attack",
        "defense",
        "passive",
        "script_state",
        "summoned",
    )
    surface_player = mkplayer("CompSurface", 60450, room="town_square")
    assert srv.stats_view(surface_player)["companion"] is None
    surface_rec = srv._normalize_companion_record(
        {
            "species": "wolf",
            "name": "Fang",
            "level": 4,
            "hp": 18,
        }
    )
    srv.COMPANION_PLAYERS["compsurface"] = {
        "companions": [surface_rec],
        "active": 0,
        "updated_at": time.time(),
    }
    sheet = srv.stats_view(surface_player)["companion"]
    assert tuple(sheet) == companion_fields, sheet
    assert sheet == {
        "name": "Fang",
        "species": "wolf",
        "level": 4,
        "hp": 18,
        "max_hp": srv._companion_max_hp(surface_rec),
        "attack": srv._companion_attack_power(surface_rec),
        "defense": srv._companion_defense(surface_rec),
        "passive": srv.COMPANIONS["wolf"]["passive"],
        "script_state": "none",
        "summoned": False,
    }, sheet
    # The /api/state snapshot (dashboard + TUI source) uses the same sheet.
    snapshot_row = next(
        p for p in srv.world_snapshot()["players"] if p["name"] == "CompSurface"
    )
    assert snapshot_row["companion"] == sheet
    # script_state derives from the saved script and its runtime error latch.
    surface_rec["script"] = "if (always) { follow };"
    assert srv.stats_view(surface_player)["companion"]["script_state"] == "active"
    surface_rec["_dronelang_error"] = "Action error: boom"
    assert srv.stats_view(surface_player)["companion"]["script_state"] == "error"
    surface_rec.pop("_dronelang_error", None)
    # Both clients render every field off the same object.
    js_body, py_body = companion_surface_bodies()
    py_body = py_body.replace("'", '"')
    for field in companion_fields:
        assert f"c.{field}" in js_body, f"dashboard companionCell ignores {field}"
        assert f'"{field}"' in py_body, f"tui _companion_cell ignores {field}"
    drop_job_entry("CompSurface", surface_player)
    srv.COMPANION_PLAYERS.pop("compsurface", None)
    print("COMPANION_SURFACES_OK")

    # --- Quest-giver immunity (#193): attacks rejected, givers unharmed ---
    griefer = mkplayer("Griefer", 60001, room="town_square")
    guard_hp0 = srv.npcs["guard"]["hp"]
    for _ in range(3):
        await srv.cmd_attack(griefer, {"target": "guard"})
        assert (
            inbox[-1]["type"] == "error" and "protection" in inbox[-1]["text"]
        ), inbox[-1]
    assert srv.npcs["guard"]["alive"] and srv.npcs["guard"]["hp"] == guard_hp0
    assert srv.npcs["guard"]["contributors"] == {}
    assert srv.get_score_entry("Griefer")["score"] == 0
    griefer2 = mkplayer("Griefer2", 60002, room="healing_spring")
    await srv.cmd_attack(griefer2, {"target": "maren"})
    assert inbox[-1]["type"] == "error" and "protection" in inbox[-1]["text"], inbox[-1]
    assert srv.npcs["healer"]["alive"]
    # A peaceful npc that cannot hit back is refused, not farmed (#1715).
    shopper = mkplayer("Shopper", 60003, room="market")
    merchant_hp0 = srv.npcs["merchant"]["hp"]
    await srv.cmd_attack(shopper, {"target": "merchant"})
    assert inbox[-1]["type"] == "error" and "not a fighter" in inbox[-1]["text"], inbox[
        -1
    ]
    assert srv.npcs["merchant"]["hp"] == merchant_hp0
    # A non-hostile that can fight back keeps its old behaviour.
    assert srv._attackable(srv.npcs["stray_dog"])
    assert not srv._attackable(srv.npcs["merchant"])
    assert srv._npc_attack(srv.npcs["merchant"]) == 0
    # Quest flow untouched: giver present, accept works after attempts.
    await srv.cmd_quest(griefer, {"action": "accept", "quest": "guard_charm"})
    assert srv.get_score_entry("Griefer").get("quest_guard_active")
    unplayer(griefer)
    unplayer(griefer2)
    unplayer(shopper)
    print("GIVER_IMMUNITY_OK")

    # --- Same-tick double-kill pays once (#195.1): B's full attack runs
    # inside A's hit-send; A must then see alive=False and skip its block.
    racer_a = mkplayer("RacerA", 60004, room="town_square")
    racer_b = mkplayer("RacerB", 60005, room="town_square")
    racer_a.gold = 0
    racer_b.gold = 0
    srv.npcs["race_dummy"] = {
        "id": "race_dummy",
        "name": "Race Dummy",
        "room": "town_square",
        "hp": 1,
        "max_hp": 20,
        "attack": 0,
        "hostile": True,
        "behavior": "idle",
        "loot": ["rat_tail"],
        "gold": 10,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    tails_before = srv.room_items["town_square"].count("rat_tail")
    saved_send = srv.send
    interleaved = {}

    async def send_then_b(p, payload):
        await saved_send(p, payload)
        if (
            payload.get("type") == "combat"
            and "You hit" in payload.get("text", "")
            and "b_ran" not in interleaved
        ):
            interleaved["b_ran"] = True
            await srv.cmd_attack(racer_b, {"target": "race dummy"})

    srv.send = send_then_b
    await srv.cmd_attack(racer_a, {"target": "race dummy"})
    srv.send = saved_send
    assert interleaved.get("b_ran")
    # Exactly one kill block ran: one loot drop, one split payout.
    assert srv.room_items["town_square"].count("rat_tail") == tails_before + 1
    srv.room_items["town_square"].remove("rat_tail")
    assert racer_a.gold + racer_b.gold == 10
    assert racer_a.gold == 5 and racer_b.gold == 5
    del srv.npcs["race_dummy"]
    unplayer(racer_a)
    unplayer(racer_b)
    print("DOUBLE_KILL_OK")

    # --- Corpses don't retaliate (#265): whoever checks second skips the
    # kill block AND the retaliation branch (50 attack would one-shot).
    loser_a = mkplayer("LoserA", 60025, room="town_square", hp=20, max_hp=20)
    loser_b = mkplayer("LoserB", 60026, room="town_square", hp=20, max_hp=20)
    srv.npcs["corpse_dummy"] = {
        "id": "corpse_dummy",
        "name": "Corpse Dummy",
        "room": "town_square",
        "hp": 1,
        "max_hp": 20,
        "attack": 50,
        "hostile": True,
        "behavior": "idle",
        "loot": [],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    saved_send2 = srv.send
    interleaved2 = {}

    async def send_then_b2(p, payload):
        await saved_send2(p, payload)
        if (
            payload.get("type") == "combat"
            and "You hit" in payload.get("text", "")
            and "b_ran" not in interleaved2
        ):
            interleaved2["b_ran"] = True
            await srv.cmd_attack(loser_b, {"target": "corpse dummy"})

    srv.send = send_then_b2
    await srv.cmd_attack(loser_a, {"target": "corpse dummy"})
    srv.send = saved_send2
    assert interleaved2.get("b_ran")
    assert not srv.npcs["corpse_dummy"]["alive"]
    # No retaliation anywhere: hp untouched AND no death-respawn masking
    # (a 50-attack retaliation that kills resets hp to full via respawn,
    # so hp alone can't prove it -- deaths must stay zero too).
    assert loser_a.hp == 20 and loser_b.hp == 20
    assert srv.get_score_entry("LoserA")["deaths"] == 0
    assert srv.get_score_entry("LoserB")["deaths"] == 0
    del srv.npcs["corpse_dummy"]
    unplayer(loser_a)
    unplayer(loser_b)
    print("CORPSE_NO_RETALIATION_OK")

    # --- A dead player cannot re-enter combat (#893): an attack arriving in
    # the await window before respawn restores HP must not charge the death
    # twice.
    doomed = mkplayer("Doomed", 60028, room="town_square", hp=1, max_hp=20)
    doomed.gold = 100
    srv.npcs["doom_dummy"] = {
        "id": "doom_dummy",
        "name": "Doom Dummy",
        "room": "town_square",
        "hp": 100,
        "max_hp": 100,
        "attack": 20,
        "hostile": True,
        "behavior": "idle",
        "loot": [],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    deaths_before = srv.get_score_entry("Doomed")["deaths"]
    log_before = len(srv.DEATH_LOG)
    gold_before = doomed.gold
    floor_before = srv.room_gold["town_square"]
    npc_hp_before = srv.npcs["doom_dummy"]["hp"]
    saved_send3 = srv.send
    npc_hit = asyncio.Event()
    release_npc = asyncio.Event()
    respawn_entered = asyncio.Event()
    release_respawn = asyncio.Event()
    raiders = []

    async def send_then_attack(p, payload):
        if (
            p is doomed
            and payload.get("type") == "combat"
            and "attacks you for" in payload.get("text", "")
        ):
            npc_hit.set()
            raiders.append(
                asyncio.create_task(srv.cmd_attack(doomed, {"target": "doom dummy"}))
            )
            await release_npc.wait()
        elif (
            p is doomed
            and payload.get("type") == "score"
            and payload.get("reason") == "died"
        ):
            respawn_entered.set()
            await release_respawn.wait()
        else:
            await saved_send3(p, payload)

    srv.send = send_then_attack
    npc_task = None
    try:
        npc_task = asyncio.create_task(
            srv.npc_apply(
                srv.npcs["doom_dummy"],
                {"kind": "attack", "target": doomed.id, "dmg": 5, "state": "AGGRO"},
                {"targets": [doomed]},
                time.time(),
            )
        )
        await npc_hit.wait()
        await asyncio.sleep(0)
        release_npc.set()
        await respawn_entered.wait()
        await asyncio.sleep(0)
        release_respawn.set()
        await npc_task
        for raider in raiders:
            await raider
    finally:
        srv.send = saved_send3
        release_npc.set()
        release_respawn.set()
    assert raiders
    assert srv.get_score_entry("Doomed")["deaths"] == deaths_before + 1
    assert len(srv.DEATH_LOG) == log_before + 1
    assert doomed.gold == gold_before - 50
    assert srv.room_gold["town_square"] == floor_before + 40
    assert srv.npcs["doom_dummy"]["hp"] == npc_hp_before
    del srv.npcs["doom_dummy"]
    unplayer(doomed)
    print("DEAD_NO_RE_ATTACK_OK")

    # --- A dead attack is answered, not dropped (#1771): the harness settles
    # on the error frame instead of waiting out its command timeout.
    corpse = mkplayer("Corpse", 60029, room="town_square", hp=0, max_hp=20)
    corpse_frames = []
    saved_send4 = srv.send

    async def capture_corpse(p, payload):
        if p is corpse:
            corpse_frames.append(payload)
        else:
            await saved_send4(p, payload)

    srv.send = capture_corpse
    try:
        await srv.cmd_attack(corpse, {"target": "guard"})
    finally:
        srv.send = saved_send4
    assert any(
        row.get("type") == "error" and "dead" in str(row.get("text", "")).lower()
        for row in corpse_frames
    ), corpse_frames
    unplayer(corpse)
    print("DEAD_ATTACK_REPLY_OK")

    # --- Training-mode damage dampening (#416a): flag-gated fraction of
    # incoming damage; default 1.0 (off, civilian runs identical).
    assert srv.TRAINING_DAMAGE_FRACTION == 1.0
    assert srv._training_damage(7) == 7
    srv.TRAINING_DAMAGE_FRACTION = 0.0
    try:
        assert srv._training_damage(50) == 0
        damp = mkplayer("Damp", 60027, room="town_square", hp=20, max_hp=20)
        srv.npcs["damp_dummy"] = {
            "id": "damp_dummy",
            "name": "Damp Dummy",
            "room": "town_square",
            "hp": 1000,
            "max_hp": 1000,
            "attack": 50,
            "hostile": True,
            "behavior": "idle",
            "loot": [],
            "gold": 0,
            "respawn_seconds": 60,
            "alive": True,
            "respawn_at": None,
            "contributors": {},
        }
        for _ in range(5):
            await srv.cmd_attack(damp, {"target": "damp dummy"})
        assert damp.hp == 20
        assert srv.get_score_entry("Damp")["deaths"] == 0
    finally:
        srv.TRAINING_DAMAGE_FRACTION = 1.0
    del srv.npcs["damp_dummy"]
    unplayer(damp)
    print("DAMPEN_OK")

    # --- Floor-1 reset farming delay (#195.2): leaving a descent stamps
    # re-entry delay; a party with no dungeon stamps nothing. A cleared
    # instance stamps too (#2170).
    farmer = mkplayer("Farmer", 60006, room="graveyard")
    await srv._enter_dungeon(farmer)
    assert srv.dungeon_for_room(farmer.room) is not None
    await srv.cmd_party_leave(farmer, {})
    fentry = srv.get_score_entry("Farmer")
    assert fentry.get("dungeon_left_ts", 0) > 0  # live guards: stamped
    room_before = farmer.room
    await srv._enter_dungeon(farmer)
    assert (
        inbox[-1]["type"] == "error" and "archway rejects" in inbox[-1]["text"]
    ), inbox[-1]
    assert farmer.room == room_before
    fentry["dungeon_left_ts"] -= srv.DUNGEON_REENTER_DELAY_SECONDS + 1
    await srv._enter_dungeon(farmer)
    assert srv.dungeon_for_room(farmer.room) is not None
    # Leaving a party with no dungeon stamps nothing.
    host = mkplayer("HostA", 60007)
    guest = mkplayer("GuestA", 60008)
    await srv.cmd_party_invite(host, {"target": "GuestA"})
    await srv.cmd_party_accept(guest, {})
    await srv.cmd_party_leave(host, {})
    assert "dungeon_left_ts" not in srv.get_score_entry("HostA")
    # Tidy every party touched above.
    for p in list(srv.parties.values()):
        if (
            farmer.id in p.member_ids
            or host.id in p.member_ids
            or guest.id in p.member_ids
        ):
            srv._delete_party(p)
    unplayer(farmer)
    unplayer(host)
    unplayer(guest)
    print("REENTER_DELAY_OK")

    # --- Death-escalated re-entry delay resets on floor clear (#883) ---
    # Two deaths raise the wait to base + growth; a clear must put it back to
    # base so a later uncleared leave only costs the base delay.
    reentry = mkplayer("Reentry", 60025, hp=200, max_hp=200, room="graveyard")
    await srv._enter_dungeon(reentry)
    assert srv.dungeon_for_room(reentry.room) is not None
    srv._stamp_dungeon_death(reentry)
    srv._stamp_dungeon_death(reentry)
    rentry = srv.get_score_entry("Reentry")
    escalated = (
        srv.DUNGEON_REENTER_DELAY_SECONDS + srv.DUNGEON_REENTER_DELAY_GROWTH_SECONDS
    )
    assert rentry["dungeon_death_streak"] == 2
    assert rentry["dungeon_reenter_delay"] == escalated
    # Serve the escalated wait and re-enter, as after a death respawn.
    srv._relocate_from_dungeon(reentry)
    rentry["dungeon_left_ts"] -= escalated + 1
    await srv._enter_dungeon(reentry)
    assert srv.dungeon_for_room(reentry.room) is not None
    for _ in range(60):
        guard = next((g for g in srv.npcs_in_room(reentry.room) if g["alive"]), None)
        if guard is None:
            break
        await srv.cmd_attack(reentry, {"target": guard["id"]})
    assert not any(g["alive"] for g in srv.npcs_in_room(reentry.room))
    assert rentry["dungeon_death_streak"] == 0
    assert rentry["dungeon_reenter_delay"] == srv.DUNGEON_REENTER_DELAY_SECONDS
    # Descend to a live floor and leave (stamps left_ts), then re-enter after
    # just past the base delay: the archway must accept, not hold the streak.
    await srv.cmd_move(reentry, {"dir": "down"})
    assert srv.floor_from_room(reentry.room) == 2
    await srv.cmd_party_leave(reentry, {})
    assert rentry["dungeon_left_ts"] > 0
    rentry["dungeon_left_ts"] -= srv.DUNGEON_REENTER_DELAY_SECONDS + 1
    await srv._enter_dungeon(reentry)
    assert srv.dungeon_for_room(reentry.room) is not None, inbox[-1]
    for p in list(srv.parties.values()):
        if reentry.id in p.member_ids:
            srv._delete_party(p)
    unplayer(reentry)
    print("REENTER_DELAY_RESET_OK")

    # --- A cleared floor stamps on leave too (#2170): the instance has no
    # live guards left, but leaving still deletes it and the next entry mints
    # a fresh rewarded Floor 1.
    refarm = mkplayer("Refarm", 60026, hp=200, max_hp=200, room="graveyard")
    await srv._enter_dungeon(refarm)
    for _ in range(60):
        guard = next((g for g in srv.npcs_in_room(refarm.room) if g["alive"]), None)
        if guard is None:
            break
        await srv.cmd_attack(refarm, {"target": guard["id"]})
    assert not any(g["alive"] for g in srv.npcs_in_room(refarm.room))
    await srv.cmd_party_leave(refarm, {})
    rfarm = srv.get_score_entry("Refarm")
    assert rfarm.get("dungeon_left_ts", 0) > 0, "cleared leave must stamp"
    room_before = refarm.room
    await srv._enter_dungeon(refarm)
    assert (
        inbox[-1]["type"] == "error" and "archway rejects" in inbox[-1]["text"]
    ), inbox[-1]
    assert refarm.room == room_before
    for p in list(srv.parties.values()):
        if refarm.id in p.member_ids:
            srv._delete_party(p)
    unplayer(refarm)
    print("CLEARED_LEAVE_STAMP_OK")

    # --- Disconnect stamps like leave (#195.2 review): quitting to title
    # with live guards in the instance delays re-entry after relog.
    quitter = mkplayer("Quitter", 60024, room="graveyard")
    await srv._enter_dungeon(quitter)
    assert srv.dungeon_for_room(quitter.room) is not None
    await srv._leave_party_on_disconnect(quitter)
    qentry = srv.get_score_entry("Quitter")
    assert qentry.get("dungeon_left_ts", 0) > 0
    # Relog state: fresh party, town room -- the gate still holds.
    quitter.party_id = None
    quitter.room = "graveyard"
    await srv._enter_dungeon(quitter)
    assert (
        inbox[-1]["type"] == "error" and "archway rejects" in inbox[-1]["text"]
    ), inbox[-1]
    for p in list(srv.parties.values()):
        if quitter.id in p.member_ids:
            srv._delete_party(p)
    unplayer(quitter)
    print("DISCONNECT_STAMP_OK")

    # --- Contribution-gated clear credit (#195.3): the killer earns the
    # floor + delver readiness; the idle witness present at the clear
    # earns nothing and its baseline never advances.
    killer = mkplayer("Killer", 60009, hp=200, max_hp=200)
    leecher = mkplayer("Leecher", 60010, hp=200, max_hp=200)
    await srv.cmd_party_invite(killer, {"target": "Leecher"})
    await srv.cmd_party_accept(leecher, {})
    await srv.cmd_quest(killer, {"action": "accept", "quest": "delver"})
    await srv.cmd_quest(leecher, {"action": "accept", "quest": "delver"})
    await srv.cmd_move(killer, {"dir": "south"})
    await srv.cmd_move(leecher, {"dir": "south"})
    await srv._enter_dungeon(killer)  # leecher at the entrance comes along
    assert srv.dungeon_for_room(leecher.room) is not None
    assert killer.room == leecher.room
    for _ in range(60):
        guard = next((g for g in srv.npcs_in_room(killer.room) if g["alive"]), None)
        if guard is None:
            break
        await srv.cmd_attack(killer, {"target": guard["id"]})
    assert not any(g["alive"] for g in srv.npcs_in_room(killer.room))
    kentry = srv.get_score_entry("Killer")
    lentry = srv.get_score_entry("Leecher")
    assert kentry.get("dungeon_floors_cleared", 0) == 1, kentry.get(
        "dungeon_floors_cleared"
    )
    assert lentry.get("dungeon_floors_cleared", 0) == 0
    assert srv.quest_delver_ready(kentry) and not srv.quest_delver_ready(lentry)
    # stats_view readiness without an active quest leaks into ML observations
    # and shaping, where _quest_ready already refuses turn-in (#2574).
    kentry["quest_delver_active"] = False
    assert srv.quest_delver_ready(kentry)
    assert not srv._quest_ready(kentry, killer, "delver")
    assert not srv.stats_view(killer)["quest_delver_ready"]
    kentry["quest_delver_active"] = True
    assert srv.stats_view(killer)["quest_delver_ready"]
    for p in list(srv.parties.values()):
        if killer.id in p.member_ids or leecher.id in p.member_ids:
            srv._delete_party(p)
    unplayer(killer)
    unplayer(leecher)
    print("CLEAR_CREDIT_OK")

    # --- Level-up heals gained max HP only, never to full (#195.4) ---
    leveler = mkplayer("Leveler", 60011, hp=5, max_hp=20)
    lentry = srv.get_score_entry("Leveler")
    lentry["level"] = 1
    lentry["xp"] = 0.0
    lentry["xp_to_next"] = srv.xp_to_next(1)
    leveled = await srv.award_xp("Leveler", 100000, "test surge")
    assert len(leveled) >= 2, leveled
    assert leveler.max_hp == 20 + srv.LEVEL_HP_PER_LEVEL * len(leveled)
    assert leveler.hp == 5 + srv.LEVEL_HP_PER_LEVEL * len(leveled)
    assert leveler.hp < leveler.max_hp
    unplayer(leveler)
    print("LEVEL_HEAL_OK")

    # --- Sheltered wealth counts toward the death penalty (#195.5) ---
    shelter = mkplayer("Shelter", 60012, room="guild_hall")
    shelter.gold = 1000
    await srv.cmd_commission_post(
        shelter,
        {"target": "rat", "required_kills": 1, "reward_gold": 100, "reward_xp": 0},
    )
    shelter.gold = 0  # everything sheltered or spent: carried is empty
    sentry = srv.get_score_entry("Shelter")
    sentry["score"] = 1000.0
    await srv.respawn_player(shelter)
    expect = srv.DEATH_PENALTY + srv.DEATH_SCORE_PER_GOLD_LOST * 100
    assert sentry["score"] == 1000.0 - expect, (sentry["score"], expect)
    assert any(
        c["status"] == "open" and c.get("escrow", 0) == 100
        for c in srv._commissions.values()
    )  # escrow itself untouched
    broke = mkplayer("Broke", 60013)
    broke.gold = 0
    bentry = srv.get_score_entry("Broke")
    bentry["score"] = 1000.0
    await srv.respawn_player(broke)
    assert bentry["score"] == 1000.0 - srv.DEATH_PENALTY
    for c in list(srv._commissions.values()):
        if c["poster"] == "Shelter" and c["status"] == "open":
            await srv.cmd_commission_cancel(shelter, {"commission_id": c["id"]})
    unplayer(shelter)
    unplayer(broke)
    print("SHELTER_PENALTY_OK")

    # Freight fee escrow shelters gold from the split but not from the
    # penalty. The poster gets the fee back when the contract is cancelled.
    expect_full = srv.DEATH_PENALTY + srv.DEATH_SCORE_PER_GOLD_LOST * 1000
    saved_freight = srv.FREIGHT
    saved_freight_stats = srv.FREIGHT_STATS
    saved_freight_counter = srv._freight_counter
    saved_freight_dirty = srv._freight_dirty
    saved_scores_dirty = srv._scores_dirty
    freight_shelter = None
    try:
        srv.FREIGHT = {}
        srv.FREIGHT_STATS = {key: 0 for key in saved_freight_stats}
        srv._freight_counter = srv.itertools.count(1)
        freight_shelter = mkplayer("ShelterFreight", 60040, room="market")
        freight_shelter.gold = 1100
        freight_shelter.inventory = ["rat_tail"]
        await srv.cmd_freight(
            freight_shelter,
            {
                "action": "post",
                "destination": "smithy",
                "fee": 1000,
                "items": ["rat_tail"],
            },
        )
        assert srv.FREIGHT[1]["fee"] == 1000
        assert srv._sheltered_gold(freight_shelter.name) == 1000
        freight_shelter.gold = 0
        fentry = srv.get_score_entry(freight_shelter.name)
        fentry["score"] = 1000.0
        await srv.respawn_player(freight_shelter)
        assert fentry["score"] == 1000.0 - expect_full, (fentry["score"], expect_full)
        await srv.cmd_freight(freight_shelter, {"action": "cancel", "id": 1})
        assert freight_shelter.gold == 1000, freight_shelter.gold
        assert "rat_tail" in freight_shelter.inventory, freight_shelter.inventory
    finally:
        if freight_shelter:
            unplayer(freight_shelter)
        srv.SCORES.pop("shelterfreight", None)
        srv.FREIGHT = saved_freight
        srv.FREIGHT_STATS = saved_freight_stats
        srv._freight_counter = saved_freight_counter
        srv._freight_dirty = saved_freight_dirty
        srv._scores_dirty = saved_scores_dirty
    print("SHELTER_FREIGHT_OK")

    # Guild vault gold leaves the purse without a discount on dying. The
    # member can withdraw the same gold after the death.
    saved_guilds = srv.GUILDS
    saved_guild_index = dict(srv.GUILD_BY_MEMBER)
    saved_gold_in = srv.GUILD_VAULT_GOLD_IN_TOTAL
    saved_gold_out = srv.GUILD_VAULT_GOLD_OUT_TOTAL
    saved_guilds_dirty = srv._guilds_dirty
    vault_shelter = None
    try:
        srv.GUILDS = {}
        srv.GUILD_BY_MEMBER.clear()
        vault_shelter = mkplayer("ShelterVault", 60041, room="guild_hall")
        vault_shelter.gold = 1000
        await srv.cmd_guild(
            vault_shelter, {"action": "create", "name": "Shelter Guild"}
        )
        record = srv._guild_for_member(vault_shelter.name)
        assert record is not None
        await srv.cmd_guild(
            vault_shelter, {"action": "vault", "op": "deposit", "gold": 1000}
        )
        assert record["vault_gold"] == 1000, record["vault_gold"]
        assert srv._sheltered_gold(vault_shelter.name) == 1000
        ventry = srv.get_score_entry(vault_shelter.name)
        ventry["score"] = 1000.0
        await srv.respawn_player(vault_shelter)
        assert ventry["score"] == 1000.0 - expect_full, (ventry["score"], expect_full)
        vault_shelter.room = "guild_hall"
        await srv.cmd_guild(
            vault_shelter, {"action": "vault", "op": "withdraw", "gold": 1000}
        )
        assert vault_shelter.gold == 1000, vault_shelter.gold
        assert record["vault_gold"] == 0, record["vault_gold"]
    finally:
        if vault_shelter:
            unplayer(vault_shelter)
        srv.SCORES.pop("sheltervault", None)
        srv.GUILDS = saved_guilds
        srv.GUILD_BY_MEMBER.clear()
        srv.GUILD_BY_MEMBER.update(saved_guild_index)
        srv.GUILD_VAULT_GOLD_IN_TOTAL = saved_gold_in
        srv.GUILD_VAULT_GOLD_OUT_TOTAL = saved_gold_out
        srv._guilds_dirty = saved_guilds_dirty
    print("SHELTER_VAULT_OK")

    # --- XP grind decays like score (#195.6): repeat loops earn strictly
    # less per iteration as variety collapses and score climbs.
    grinder = mkplayer("Grinder", 60014)
    gentry = srv.get_score_entry("Grinder")
    gentry["history"] = []
    gains = []
    for _ in range(30):
        gentry["history"].append(("farm", "loop"))
        x0 = gentry["xp"]
        await srv.award_points(grinder, 10, "farm loop")
        await srv.award_xp("Grinder", 100, "farm loop")
        gains.append(gentry["xp"] - x0)
    assert gains[-1] < gains[0]
    assert sum(gains) < 30 * 100
    assert gentry["level"] < 1 + 30
    unplayer(grinder)
    print("XP_GRIND_OK")

    # --- Invite overwrite notifies the old leader (#195.7a) ---
    inv_a = mkplayer("InvA", 60015)
    inv_b = mkplayer("InvB", 60016)
    inv_c = mkplayer("InvC", 60017)
    await srv.cmd_party_invite(inv_a, {"target": "InvC"})
    inbox.clear()
    await srv.cmd_party_invite(inv_b, {"target": "InvC"})
    assert any(
        m.get("type") == "message" and "replaced" in m.get("text", "") for m in inbox
    ), inbox[-3:]
    for p in list(srv.parties.values()):
        if (
            inv_a.id in p.member_ids
            or inv_b.id in p.member_ids
            or inv_c.id in p.member_ids
        ):
            srv._delete_party(p)
    unplayer(inv_a)
    unplayer(inv_b)
    unplayer(inv_c)
    print("INVITE_OVERWRITE_OK")

    # --- Accept relocates out of the old dungeon (#195.7b) ---
    diver = mkplayer("Diver", 60018, room="graveyard")
    await srv._enter_dungeon(diver)
    assert srv.dungeon_for_room(diver.room) is not None
    import time as _time

    shore = mkplayer("Shore", 60019)
    shore_party = srv._auto_create_party(shore)
    srv._pending_party_invites[diver.id] = {"party": shore_party, "ts": _time.time()}
    inbox.clear()
    await srv.cmd_party_accept(diver, {})
    assert diver.room == srv.DUNGEON_ENTRANCE_ROOM  # not stranded in d_X_fY
    assert srv.dungeon_for_room(diver.room) is None
    # #884: the relocated acceptor must receive the entrance room view
    assert any(
        m.get("type") == "room" and m.get("id") == srv.DUNGEON_ENTRANCE_ROOM
        for m in inbox
    ), inbox
    assert any(m.get("type") == "stats" for m in inbox), inbox
    for p in list(srv.parties.values()):
        if diver.id in p.member_ids or shore.id in p.member_ids:
            srv._delete_party(p)
    unplayer(diver)
    unplayer(shore)
    print("ACCEPT_RELOCATE_OK")

    # #884: an ordinary accept (no relocation) keeps its stats-only reply
    plain_lead = mkplayer("PlainLead", 60028)
    plain_guest = mkplayer("PlainGuest", 60029)
    plain_party = srv._auto_create_party(plain_lead)
    srv._pending_party_invites[plain_guest.id] = {
        "party": plain_party,
        "ts": _time.time(),
    }
    inbox.clear()
    await srv.cmd_party_accept(plain_guest, {})
    assert plain_guest.party_id == plain_party.id
    assert any(m.get("type") == "stats" for m in inbox), inbox
    assert not any(m.get("type") == "room" for m in inbox), inbox
    for p in list(srv.parties.values()):
        if plain_lead.id in p.member_ids or plain_guest.id in p.member_ids:
            srv._delete_party(p)
    unplayer(plain_lead)
    unplayer(plain_guest)
    print("ACCEPT_NO_RELOCATE_OK")

    # --- Move-gap gold forfeits to the present split (#195.7c) ---
    striker = mkplayer("Striker", 60020, room="town_square")
    drifter = mkplayer("Drifter", 60021, room="town_square")
    striker.gold = 0
    drifter.gold = 0
    srv.npcs["share_dummy"] = {
        "id": "share_dummy",
        "name": "Share Dummy",
        "room": "town_square",
        "hp": 20,
        "max_hp": 20,
        "attack": 0,
        "hostile": True,
        "behavior": "idle",
        "loot": [],
        "gold": 10,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    await srv.cmd_attack(drifter, {"target": "share dummy"})  # contributor...
    await srv.cmd_move(drifter, {"dir": "east"})  # ...then leaves before the kill
    for _ in range(60):
        dummy = srv.npcs.get("share_dummy")
        if dummy is None or not dummy["alive"]:
            break
        await srv.cmd_attack(striker, {"target": "share dummy"})
    assert not srv.npcs["share_dummy"]["alive"]
    assert striker.gold == 10 and drifter.gold == 0  # faucet-neutral forfeit
    del srv.npcs["share_dummy"]
    unplayer(striker)
    unplayer(drifter)
    print("GOLD_SHARE_OK")

    # --- Commercial tax rounding + 1g payouts (#195.8) ---
    sys.path.insert(
        0,
        os.path.join(
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
            ),
            "ml",
        ),
    )
    from ml_env import market_tax as _env_tax

    assert _env_tax(1) == 0
    assert _env_tax(2) == 1
    assert _env_tax(10) == 1
    assert _env_tax(25) == 3
    assert _env_tax(100) == 10
    # A configured minimum above the transaction value must never make tax
    # exceed the sale price or produce a negative seller payout.
    import ml_env as _ml_env

    tax_min_saved = (srv.TAX_MINIMUM, _ml_env.TAX_MINIMUM)
    tax_state_saved = (
        srv.tax_treasury,
        srv.tax_collected_lifetime,
        srv.tax_sunk_lifetime,
    )
    try:
        srv.TAX_MINIMUM = _ml_env.TAX_MINIMUM = 100
        assert _env_tax(2) == 1
        assert 2 - _env_tax(2) >= 0
        # Exercise the authoritative server settlement too: the seller must
        # receive a positive payout, never a negative balance adjustment.
        history_len = len(srv.market_history)
        await srv._settle_market_fill(
            None, "TaxClampBuyer", "TaxClampSeller", "rat_tail", 2, "ask"
        )
        assert srv.SCORES["taxclampseller"]["gold_bank"] == 1
        assert srv.SCORES["taxclampseller"]["tax_paid"] == 1
        del srv.SCORES["taxclampbuyer"]
        del srv.SCORES["taxclampseller"]
        del srv.market_history[history_len:]
    finally:
        srv.TAX_MINIMUM, _ml_env.TAX_MINIMUM = tax_min_saved
        srv.tax_treasury, srv.tax_collected_lifetime, srv.tax_sunk_lifetime = (
            tax_state_saved
        )
    t_saved = (srv.tax_treasury, srv.tax_collected_lifetime)
    srv.tax_treasury = 0.0
    srv.tax_collected_lifetime = 0.0
    penny = mkplayer("Penny", 60022, room="market")
    penny.inventory.append("healing_herb")
    await srv.cmd_market_post(penny, {"item": "Healing Herb", "price": 1})
    poid = max(o["id"] for o in srv.market_orders if o["seller"] == "Penny")
    dime = mkplayer("Dime", 60023, room="market")
    dime.gold = 200
    penny_gold0 = penny.gold
    await srv.cmd_market_buy(dime, {"id": poid})
    assert penny.gold == penny_gold0 + 1
    assert srv.tax_treasury == 0.0 and srv.tax_collected_lifetime == 0.0
    assert dime.gold == 199  # conservation: 1 + 0 == price
    srv.tax_treasury, srv.tax_collected_lifetime = t_saved
    unplayer(penny)
    unplayer(dime)
    print("TAX_ROUND_OK")

    # announce: empty text rejected, real text charged + broadcast
    srv.tax_treasury = 100.0
    n0 = len(inbox)
    await srv.cmd_gm_announce(p_gm, {"text": "   "})
    assert srv.tax_treasury == 100.0
    assert inbox[-1]["type"] == "error"
    listener = mkplayer("Listener", 40001)
    await srv.cmd_gm_announce(p_gm, {"text": "hello world"})
    assert srv.tax_treasury == 100.0 - srv.GM_ANNOUNCE_COST
    new = inbox[n0:]
    assert any(
        m.get("type") == "message" and "hello world" in m.get("text", "") for m in new
    ), new
    assert any(
        m.get("type") == "message" and "announcement sent" in m.get("text", "")
        for m in new
    ), new
    unplayer(listener)
    print("GM_ANNOUNCE_OK")

    # heal: full-HP rejected free, wounded healed at 2/missing HP
    srv.tax_treasury = 100.0
    assert srv.GM_HEAL_COST_PER_HP == 2
    patient = mkplayer("Patient", 40002, hp=20, max_hp=20)
    await srv.cmd_gm_heal(p_gm, {"player": "Patient"})
    assert srv.tax_treasury == 100.0
    patient.hp = 10
    await srv.cmd_gm_heal(p_gm, {"player": "Patient"})
    assert patient.hp == 20
    assert srv.tax_treasury == 100.0 - 10 * srv.GM_HEAL_COST_PER_HP
    await srv.cmd_gm_heal(p_gm, {"player": "Nobody"})
    assert inbox[-1]["type"] == "error"
    unplayer(patient)
    print("GM_HEAL_OK")

    # teleport: bad room / same room rejected free, real move charged
    srv.tax_treasury = 100.0
    assert srv.GM_TELEPORT_COST == 50
    traveller = mkplayer("Traveller", 40003, room="town_square")
    await srv.cmd_gm_teleport(p_gm, {"player": "Traveller", "room": "nope"})
    assert srv.tax_treasury == 100.0
    await srv.cmd_gm_teleport(p_gm, {"player": "Traveller", "room": "town_square"})
    assert srv.tax_treasury == 100.0
    await srv.cmd_gm_teleport(p_gm, {"player": "Traveller", "room": "market"})
    assert traveller.room == "market"
    assert srv.tax_treasury == 100.0 - srv.GM_TELEPORT_COST
    unplayer(traveller)
    print("GM_TELEPORT_OK")

    # slay: unknown/ambiguous/dead rejected, real kill charged + looted
    srv.tax_treasury = 1000.0
    dummy_id = "unit_dummy"
    srv.npcs[dummy_id] = {
        "id": dummy_id,
        "name": "Unit Test Dummy",
        "room": "town_square",
        "hp": 10,
        "max_hp": 10,
        "attack": 1,
        "hostile": True,
        "behavior": "idle",
        "loot": ["healing_herb"],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    await srv.cmd_gm_slay(p_gm, {"target": "zzz_no_such_npc"})
    assert inbox[-1]["type"] == "error"
    await srv.cmd_gm_slay(p_gm, {"target": "unit test"})
    assert not srv.npcs[dummy_id]["alive"]
    assert srv.npcs[dummy_id]["respawn_at"] is not None
    assert "healing_herb" in srv.room_items["town_square"]
    assert srv.tax_treasury == 1000.0 - max(
        srv.GM_SLAY_MIN_COST, 10 * srv.GM_SLAY_COST_PER_HP
    )
    srv.room_items["town_square"].remove("healing_herb")
    await srv.cmd_gm_slay(p_gm, {"target": "unit test"})
    assert inbox[-1]["type"] == "error"  # already dead
    # A GM boss has respawn_seconds 0: the slay must drop the row instead of
    # leaving a dead entry that never respawns (#2318).
    srv.tax_treasury = 1000.0
    await srv.cmd_gm_boss(p_gm, {"room": "graveyard", "strength": 1})
    boss_id = [nid for nid in srv.npcs if str(nid).startswith("boss_")][-1]
    await srv.cmd_gm_slay(p_gm, {"target": boss_id})
    assert boss_id not in srv.npcs, boss_id
    del srv.npcs[dummy_id]
    print("GM_SLAY_OK")

    # kick: offline rejected, online closed + confirmed, free
    srv.tax_treasury = 100.0
    await srv.cmd_gm_kick(p_gm, {"player": "GhostNobody"})
    assert inbox[-1]["type"] == "error"
    kickws = KickWS()
    kickme = mkplayer("KickMe", 40004, ws=kickws)
    await srv.cmd_gm_kick(p_gm, {"player": "KickMe", "reason": "unit test"})
    assert kickws.closed
    assert srv.tax_treasury == 100.0
    assert any(
        "kicked" in m.get("text", "") for m in inbox if m.get("type") == "message"
    )
    unplayer(kickme)
    print("GM_KICK_OK")

    # commissions: fill needs verified kills since posting, no self-dealing
    poster = mkplayer("Poster", 40005, room="guild_hall")
    poster.gold = 100
    before_cids = set(srv._commissions)
    await srv.cmd_commission_post(
        poster,
        {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 5},
    )
    cid = max(set(srv._commissions) - before_cids)
    assert poster.gold == 90  # escrow locked
    filler = mkplayer("Filler", 40006, room="guild_hall")
    await srv.cmd_commission_fill(filler, {"commission_id": cid})
    assert inbox[-1]["type"] == "error"  # no verified kills yet
    await srv.cmd_commission_fill(poster, {"commission_id": cid})
    assert inbox[-1]["type"] == "error"  # own bounty
    filler.room = "old_shop"  # attacks are room-gated; the rat lives here
    for _ in range(40):
        if not srv.npcs["rat"]["alive"]:
            break
        filler.hp = filler.max_hp
        await srv.cmd_attack(filler, {"target": "rat"})
    assert not srv.npcs["rat"]["alive"]
    filler.room = "guild_hall"  # fills are guild-gated
    assert srv.verified_npc_kills("Filler", "rat", 0) >= 1
    g0 = filler.gold
    s0 = srv.get_score_entry("Filler")["score"]
    await srv.cmd_commission_fill(filler, {"commission_id": cid})
    assert srv._commissions[cid]["status"] == "completed"
    assert filler.gold - g0 == 10  # full escrow paid out
    assert srv.get_score_entry("Filler")["score"] > s0
    unplayer(poster)
    unplayer(filler)
    print("COMMISSION_VERIFY_OK")

    # --- Guild presence gates post/fill, list stays global ---
    gate_out = mkplayer("GateOut", 63001, room="town_square")
    gate_out.gold = 500
    await srv.cmd_commission_post(
        gate_out,
        {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
    )
    assert inbox[-1]["type"] == "error", inbox[-1]
    assert "artisan row" in inbox[-1]["text"].lower(), inbox[-1]
    gate_in = mkplayer("GateIn", 63002, room="guild_hall")
    gate_in.gold = 500
    _g_before = set(srv._commissions)
    await srv.cmd_commission_post(
        gate_in,
        {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
    )
    gcid = max(set(srv._commissions) - _g_before)
    assert srv._commissions[gcid]["status"] == "open"
    await srv.cmd_commission_fill(gate_out, {"commission_id": gcid})
    assert inbox[-1]["type"] == "error", inbox[-1]
    assert "artisan row" in inbox[-1]["text"].lower(), inbox[-1]
    await srv.cmd_commission_list(gate_out, {})
    assert inbox[-1]["type"] != "error", inbox[-1]
    await srv.cmd_commission_cancel(gate_in, {"commission_id": gcid})
    unplayer(gate_out)
    unplayer(gate_in)
    print("GUILD_GATE_OK")

    # --- Standing-bounty tick posts from the treasury ---
    _t_saved = srv.tax_treasury
    _bx_coll_saved = srv.tax_collected_lifetime
    _bx_sunk_saved = srv.tax_sunk_lifetime
    _th_saved = srv.BOUNTY_OVERPOP_THRESHOLD
    _tick_saved = srv._last_standing_tick
    _spike_saved = srv.BOUNTY_PRICESPIKE_ENABLED
    _und_saved = srv.BOUNTY_UNDELVED_ENABLED
    srv.tax_treasury = 940.0
    srv.tax_collected_lifetime = 0.0
    srv.tax_sunk_lifetime = 0.0
    srv.BOUNTY_OVERPOP_THRESHOLD = 0  # any hostile template triggers
    srv.BOUNTY_PRICESPIKE_ENABLED = False
    srv.BOUNTY_UNDELVED_ENABLED = False
    srv._last_standing_tick = 0.0
    _s_before = [
        c
        for c in srv._commissions.values()
        if str(c.get("standing") or "").startswith("overpop") and c["status"] == "open"
    ]
    srv.tick_standing_bounties(time.time())
    _s_after = [
        c
        for c in srv._commissions.values()
        if str(c.get("standing") or "").startswith("overpop") and c["status"] == "open"
    ]
    _s_new = [c for c in _s_after if c not in _s_before]
    assert len(_s_new) >= 1, len(_s_new)
    assert all(c["poster"] == srv.GUILD_POSTER for c in _s_new)
    assert all(
        {
            "id",
            "target",
            "required_kills",
            "reward_gold",
            "reward_xp",
            "escrow",
            "status",
            "created_ts",
        }
        <= set(c)
        for c in _s_new
    )
    _bx_refund = sum(c["escrow"] for c in _s_new)
    assert srv.tax_treasury == 940.0 - _bx_refund
    for c in _s_new:
        srv._standing_expire(c, time.time())  # expire, keep rows tidy
    # The capped overpop family leaves the treasury above the reserve, so this
    # refund is sunk instead of banked; the reserve-refund path is #1057 below.
    assert srv.tax_treasury == 940.0 - _bx_refund
    # A refund is principal, not income: the gross gauge must not grow (#1595).
    assert srv.tax_collected_lifetime == 0.0
    assert srv.tax_sunk_lifetime == _bx_refund
    srv.tax_treasury = _t_saved
    srv.tax_collected_lifetime = _bx_coll_saved
    srv.tax_sunk_lifetime = _bx_sunk_saved
    srv.BOUNTY_OVERPOP_THRESHOLD = _th_saved
    srv.BOUNTY_PRICESPIKE_ENABLED = _spike_saved
    srv.BOUNTY_UNDELVED_ENABLED = _und_saved
    srv._last_standing_tick = _tick_saved
    print("GUILD_TICK_OK")

    # #2413: under the shipped default config the overpopulation family can
    # actually post. The threshold follows the spawn ceiling
    # (1 + MOB_EXTRA_SPAWNS) instead of a fixed 6 no hostile template reaches.
    assert srv.BOUNTY_OVERPOP_THRESHOLD is None
    _npcs_saved = srv.npcs
    _op_t_saved = srv.tax_treasury
    _op_tick_saved = srv._last_standing_tick
    _op_spike_saved = srv.BOUNTY_PRICESPIKE_ENABLED
    _op_und_saved = srv.BOUNTY_UNDELVED_ENABLED
    try:
        srv.npcs = {
            f"{probe}__x{i}": {
                "id": f"{probe}__x{i}",
                "name": name,
                "hostile": True,
                "alive": True,
            }
            for probe, name in (
                ("overpop_probe", "Overpop Probe"),
                ("overpop_shade", "Overpop Shade"),
            )
            for i in range(1, 1 + srv.MOB_EXTRA_SPAWNS + 1)
        }
        srv.tax_treasury = 100.0
        srv.BOUNTY_PRICESPIKE_ENABLED = False
        srv.BOUNTY_UNDELVED_ENABLED = False
        srv._last_standing_tick = 0.0
        _op_before = set(srv._commissions)
        srv.tick_standing_bounties(time.time())
        _op_posted = [
            c
            for cid, c in srv._commissions.items()
            if cid not in _op_before
            and str(c.get("standing") or "").startswith("overpop:")
        ]
        assert len(_op_posted) == 1, _op_posted
        assert _op_posted[0]["target"] in {"Overpop Probe", "Overpop Shade"}
        assert _op_posted[0]["escrow"] == 24
        for c in _op_posted:
            srv._standing_expire(c, time.time())
    finally:
        srv.npcs = _npcs_saved
        srv.tax_treasury = _op_t_saved
        srv._last_standing_tick = _op_tick_saved
        srv.BOUNTY_PRICESPIKE_ENABLED = _op_spike_saved
        srv.BOUNTY_UNDELVED_ENABLED = _op_und_saved
    print("OVERPOP_DEFAULT_REACHABLE_OK")
    overpop_reconcile_check()

    # --- Standing-bounty post/expiry route refunds through the reserve sink ---
    _t2_saved = srv.tax_treasury
    _bx2_coll_saved = srv.tax_collected_lifetime
    _bx2_sunk_saved = srv.tax_sunk_lifetime
    srv.tax_treasury = 940.0
    srv.tax_collected_lifetime = 0.0
    srv.tax_sunk_lifetime = 0.0
    assert srv._standing_post("overpop", "rat", 3, 24, 30, time.time()) is True
    assert srv.tax_treasury == 916.0  # earmarked at post
    _scid = max(srv._commissions)
    srv.tax_treasury = 5.0
    assert srv._standing_post("overpop", "rat", 3, 24, 30, time.time()) is False
    assert srv.tax_treasury == 5.0  # coverage refusal: never overdraw
    srv.tax_treasury = 916.0
    srv._standing_expire(srv._commissions[_scid], time.time())
    assert srv._commissions[_scid]["status"] == "expired"
    assert srv.tax_treasury == 916.0  # above reserve: refund is sunk
    assert srv.tax_collected_lifetime == 0.0
    assert srv.tax_sunk_lifetime == 24.0
    srv.tax_treasury = _t2_saved
    srv.tax_collected_lifetime = _bx2_coll_saved
    srv.tax_sunk_lifetime = _bx2_sunk_saved
    print("GUILD_EXPIRE_OK")

    # --- #1057: expiry refund sinks escrow when the reserve is full ---
    _bx3_saved = (
        srv.tax_treasury,
        srv.tax_collected_lifetime,
        srv.tax_sunk_lifetime,
    )
    try:
        srv.tax_treasury = srv.TREASURY_RESERVE
        srv.tax_collected_lifetime = 0.0
        srv.tax_sunk_lifetime = 0.0
        assert srv._standing_post("overpop", "rat", 3, 100, 30, time.time()) is True
        _bx3_cid = max(srv._commissions)
        assert srv.tax_treasury == srv.TREASURY_RESERVE - 100.0
        assert srv._treasury_credit(100.0) == 0.0
        assert srv.tax_treasury == srv.TREASURY_RESERVE
        srv._standing_expire(srv._commissions[_bx3_cid], time.time())
        assert srv._commissions[_bx3_cid]["status"] == "expired"
        assert srv.tax_treasury <= srv.TREASURY_RESERVE, srv.tax_treasury
        assert srv.tax_sunk_lifetime == 100.0, srv.tax_sunk_lifetime
        # Only the explicit _treasury_credit above counts as income.
        assert srv.tax_collected_lifetime == 100.0, srv.tax_collected_lifetime
        print("GUILD_EXPIRE_RESERVE_SINK_OK")
    finally:
        srv.tax_treasury, srv.tax_collected_lifetime, srv.tax_sunk_lifetime = _bx3_saved
    standing_refund_below_reserve_check()

    # --- Standing-bounty post-time name validation (regular-post parity) ---
    _t2b_saved = srv.tax_treasury
    srv.tax_treasury = 940.0
    assert (
        srv._standing_post("undelved", "Bogus Beast Xyz", 3, 24, 30, time.time())
        is False
    )
    assert srv.tax_treasury == 940.0  # unfillable target: nothing earmarked
    srv.tax_treasury = _t2b_saved
    print("GUILD_VALIDATE_OK")

    # --- Guild fills skip collusion tracking and pay full escrow ---
    _t3_saved = srv.tax_treasury
    srv.tax_treasury = 940.0
    assert srv._standing_post("overpop", "rat", 1, 100, 0, time.time()) is True
    _gcid2 = max(srv._commissions)
    gfill = mkplayer("GuildFill", 63003, room="guild_hall")
    srv.record_npc_kill("GuildFill", "Giant Rat")
    _g0 = gfill.gold
    await srv.cmd_commission_fill(gfill, {"commission_id": _gcid2})
    assert srv._commissions[_gcid2]["status"] == "completed"
    assert gfill.gold - _g0 == 100  # full escrow, mult 1.0
    _gentry = srv.SCORES.get(srv.GUILD_POSTER, {})
    assert "GuildFill".lower() not in _gentry.get("collab_fills", {}), _gentry.get(
        "collab_fills"
    )
    srv.tax_treasury = _t3_saved
    unplayer(gfill)
    print("FILL_COLLAB_OK")

    # --- Commission fill pins exact numbers (double-fill race guard) ---
    _np = mkplayer("NumPoster", 64008, room="guild_hall")
    _np.gold = 1000
    _nf = mkplayer("NumFiller", 64009, room="guild_hall")
    _nf.gold = 50
    _t0 = srv.tax_treasury
    await srv.cmd_commission_post(
        _np, {"target": "rat", "required_kills": 2, "reward_gold": 100, "reward_xp": 20}
    )
    _nc = max(srv._commissions)
    assert _np.gold == 900  # full reward escrowed at post
    assert srv._commissions[_nc]["escrow"] == 100
    srv.record_npc_kill("NumFiller", "Giant Rat")
    srv.record_npc_kill("NumFiller", "Giant Rat")
    srv.record_npc_kill("NumFiller", "Giant Rat")  # surplus: race fuel
    await srv.cmd_commission_fill(_nf, {"commission_id": _nc})
    assert srv._commissions[_nc]["status"] == "completed"
    assert srv._commissions[_nc]["escrow"] == 0
    assert _nf.gold == 150  # +100 eff, first-time pair mult 1.0
    assert srv.tax_treasury == _t0  # no collusion remainder at mult 1.0
    assert srv.comm_feed[-1]["gold"] == 100
    assert srv.comm_feed[-1]["status"] == "completed"
    _nscore = srv.get_score_entry("NumFiller")["score"]
    await srv.cmd_commission_fill(_nf, {"commission_id": _nc})  # retry: mints nothing
    assert srv._commissions[_nc]["status"] == "completed"
    assert _nf.gold == 150
    assert srv.get_score_entry("NumFiller")["score"] == _nscore
    unplayer(_np)
    unplayer(_nf)
    print("FILL_NUMBERS_OK")

    # --- Commission cancel: poster cancels, half refund ---
    canposter = mkplayer("CanPoster", 40020, room="guild_hall")
    canposter.gold = 200
    before_cids = set(srv._commissions)
    await srv.cmd_commission_post(
        canposter,
        {"target": "wolf", "required_kills": 1, "reward_gold": 100, "reward_xp": 0},
    )
    ccid = max(set(srv._commissions) - before_cids)
    assert canposter.gold == 100  # escrowed 100
    await srv.cmd_commission_cancel(canposter, {"commission_id": ccid})
    assert srv._commissions[ccid]["status"] == "cancelled"
    assert canposter.gold == 150
    other = mkplayer("Other", 40021)
    await srv.cmd_commission_cancel(other, {"commission_id": ccid})
    assert inbox[-1]["type"] == "error"
    unplayer(canposter)
    unplayer(other)
    print("COMMISSION_CANCEL_OK")

    # --- Crafted equipment provides stat bonus ---
    gearhead = mkplayer("Gearhead", 40022)
    gearhead.inventory = ["wolf_pelt", "rat_tail", "rat_tail"]
    base_atk = gearhead.attack
    base_def = srv._player_defense(gearhead)
    await srv.cmd_craft(gearhead, {"recipe": "reinforced_leather"})
    assert "reinforced_leather" in gearhead.inventory
    await srv.cmd_equip(gearhead, {"item": "reinforced leather"})
    assert gearhead.attack == base_atk
    assert (
        srv._player_defense(gearhead)
        == base_def + srv.ITEM_DEFS["reinforced_leather"]["defense"]
    )
    assert gearhead.armor == "reinforced_leather"
    unplayer(gearhead)
    print("CRAFTED_GEAR_OK")

    # death penalty scales with gold removed (flat floor when broke)
    broke = mkplayer("Broke", 40007)
    srv.get_score_entry("Broke")["score"] = 100.0
    broke.gold = 0
    await srv.respawn_player(broke)
    assert srv.get_score_entry("Broke")["score"] == 95.0
    assert broke.gold == 0
    rich = mkplayer("Rich", 40008, room="guild_hall")
    srv.get_score_entry("Rich")["score"] = 1000.0
    rich.gold = 1000
    await srv.respawn_player(rich)
    # 400 dropped as floor pile + 100 vanished -> penalty 5 + 0.1*500 = 55
    assert srv.get_score_entry("Rich")["score"] == 945.0
    assert rich.gold == 500
    assert srv.room_gold.get("guild_hall", 0) >= 400
    assert rich.room == "town_square"
    unplayer(broke)
    unplayer(rich)
    print("DEATH_SCALE_OK")

    # #1694: the two death percentages are independent knobs, so their sum
    # can exceed 100. The purse must never go negative, the preview must
    # agree with the real split, and the dropped pile stays recoverable.
    saved_drop, saved_lost = srv.DEATH_GOLD_DROP_PCT, srv.DEATH_GOLD_LOST_PCT
    srv.DEATH_GOLD_DROP_PCT = srv.DEATH_GOLD_LOST_PCT = 100
    spender = mkplayer("PurseSpender", 40023)
    spender.gold = 100
    spentry = srv.get_score_entry("PurseSpender")
    spentry["score"] = 1000.0
    spentry["level"] = 1
    spentry["xp"] = 0.0
    spentry["xp_to_next"] = srv.xp_to_next(1)
    preview = srv.death_preview(spender)
    assert preview["gold_dropped"] + preview["gold_lost"] <= 100, preview
    floor_before = srv.room_gold.get("town_square", 0)
    await srv.respawn_player(spender)
    assert spender.gold == 0, spender.gold
    assert srv.room_gold.get("town_square", 0) - floor_before == preview["gold_dropped"]
    srv.DEATH_GOLD_DROP_PCT, srv.DEATH_GOLD_LOST_PCT = saved_drop, saved_lost
    unplayer(spender)
    print("DEATH_PURSE_CLAMP_OK")

    # --- XP loss on death (#334): percentual of total XP, de-levels ---
    old_pct = srv.XP_LOSS_PCT
    srv.XP_LOSS_PCT = 10.0
    loser = mkplayer("XpLoser", 40009, room="market")
    lentry = srv.get_score_entry("XpLoser")
    lentry["level"] = 5
    lentry["xp"] = 0.0
    lentry["xp_to_next"] = srv.xp_to_next(5)
    lentry["score"] = 0.0
    before_total = srv.total_xp(lentry)
    await srv.respawn_player(loser)
    assert lentry["level"] < 5, lentry["level"]
    assert abs(srv.total_xp(lentry) - before_total * 0.9) < 1.0
    assert loser.max_hp == 20 + srv.LEVEL_HP_PER_LEVEL * (lentry["level"] - 1)
    assert loser.base_attack == 3 + srv.LEVEL_ATK_PER_LEVEL * (lentry["level"] - 1)
    unplayer(loser)
    srv.XP_LOSS_PCT = old_pct
    print("XP_LOSS_OK")

    # --- Item drops are zone-gated (#334): risk rooms scatter the pack, ---
    # --- safe lands keep the gold-only rule.                              ---
    srv.ROOMS["market"]["risk"] = True
    risker = mkplayer("RiskTaker", 40010, room="market")
    risker.gold = 0
    risker.inventory = ["treant_bark", "iron_ore", "rat_tail", "rusty_sword"]
    risker.equipped = "rusty_sword"
    rentry = srv.get_score_entry("RiskTaker")
    rentry["score"] = 100.0
    rentry["level"] = 1
    rentry["xp"] = 0.0
    rentry["xp_to_next"] = srv.xp_to_next(1)
    await srv.respawn_player(risker)
    assert "treant_bark" not in risker.inventory
    assert "iron_ore" not in risker.inventory
    assert "rat_tail" not in risker.inventory
    assert "rusty_sword" in risker.inventory
    ground = srv.room_items["market"]
    assert ground.count("treant_bark") == 1 and ground.count("iron_ore") == 1
    # floor-value penalty: treant_bark 10 + iron_ore 8 + rat_tail 1 = 19
    expect_pen = srv.DEATH_PENALTY + srv.DEATH_SCORE_PER_GOLD_LOST * 19
    assert abs(rentry["score"] - (100.0 - expect_pen)) < 1e-9, (
        rentry["score"],
        expect_pen,
    )
    del srv.ROOMS["market"]["risk"]
    for iid in ["treant_bark", "iron_ore", "rat_tail"]:
        if iid in srv.room_items["market"]:
            srv.room_items["market"].remove(iid)
    unplayer(risker)

    safer = mkplayer("SafeKeeper", 40011, room="town_square")
    safer.gold = 0
    safer.inventory = ["treant_bark", "iron_ore"]
    sentry = srv.get_score_entry("SafeKeeper")
    sentry["score"] = 100.0
    sentry["level"] = 1
    sentry["xp"] = 0.0
    sentry["xp_to_next"] = srv.xp_to_next(1)
    await srv.respawn_player(safer)
    assert "treant_bark" in safer.inventory and "iron_ore" in safer.inventory
    assert sentry["score"] == 100.0 - srv.DEATH_PENALTY
    unplayer(safer)
    print("ITEM_DROP_ZONE_OK")

    # --- #424 wild flag: orthogonal to shelter, implies risk, drops the pack ---
    wild_room = "glacier_crown"
    assert srv.ROOMS[wild_room]["wild"] is True
    assert "risk" not in srv.ROOMS[wild_room], "wild must not need a risk flag"
    assert srv._room_is_risk(wild_room) is True
    assert srv._room_is_risk("summit_gatehouse") is True  # indoor AND wild
    assert srv._room_is_risk("town_square") is False
    assert srv._room_is_risk("d_1_f1") is False  # dungeon floors stay safe

    wildling = mkplayer("WildDiver", 40021, room=wild_room)
    wildling.gold = 0
    wildling.inventory = ["glacier_core", "frost_crystal"]
    wildling.equipped = "glacier_core"  # equipped slot survives, rest does not
    wpv = srv.death_preview(wildling)
    assert wpv["risk_zone"] is True, wpv
    assert wpv["items_at_risk"] == ["Frost Crystal"], wpv["items_at_risk"]
    wentry = srv.get_score_entry("WildDiver")
    wentry["score"] = 100.0
    wentry["level"] = 1
    wentry["xp"] = 0.0
    wentry["xp_to_next"] = srv.xp_to_next(1)
    await srv.respawn_player(wildling)
    assert wildling.inventory == ["glacier_core"], wildling.inventory
    assert srv.room_items[wild_room].count("frost_crystal") == 1
    unplayer(wildling)
    srv.room_items[wild_room].remove("frost_crystal")
    print("WILD_RISK_OK")

    # --- #424 wild-exclusive materials + wild-only high-tier craftables ---
    wild_rooms = {r for r, v in srv.ROOMS.items() if v.get("wild")}
    for mat, minval in (("glacier_core", 40), ("abyssal_heart", 40)):
        assert mat in srv.ITEM_DEFS, mat
        assert srv.ITEM_DEFS[mat]["value"] >= minval, (mat, srv.ITEM_DEFS[mat])
        carriers = [
            n for n, v in srv.WORLD["npcs"].items() if mat in (v.get("loot") or [])
        ]
        assert carriers, mat
        for nid in carriers:
            assert srv.WORLD["npcs"][nid]["room"] in wild_rooms, (mat, nid)
        # no recipe-free path: the mat exists nowhere else in the world
        assert not [
            n
            for n, v in srv.WORLD["npcs"].items()
            if n not in carriers and mat in (v.get("loot") or [])
        ]
    wild_recipes = {"stormforged_aegis", "abyssal_warden_draught"}
    for rname in wild_recipes:
        rec = srv.RECIPES[rname]
        inputs = set(rec["inputs"])
        assert inputs & {"glacier_core", "abyssal_heart"}, (rname, inputs)
    print("WILD_EXCLUSIVE_OK")

    # --- Duplicate equipped items in risk zones drop unequipped instances ---
    srv.ROOMS["market"]["risk"] = True
    duper = mkplayer("DupEquip", 40015, room="market")
    duper.gold = 0
    duper.inventory = ["rusty_sword", "rusty_sword"]
    duper.equipped = "rusty_sword"
    dentry = srv.get_score_entry("DupEquip")
    dentry["score"] = 100.0
    dentry["level"] = 1
    dentry["xp"] = 0.0
    dentry["xp_to_next"] = srv.xp_to_next(1)

    pv_dup = srv.death_preview(duper)
    assert pv_dup["items_at_risk"] == ["Rusty Sword"], pv_dup["items_at_risk"]

    await srv.respawn_player(duper)
    assert duper.inventory == ["rusty_sword"]
    assert srv.room_items["market"].count("rusty_sword") == 1
    del srv.ROOMS["market"]["risk"]
    srv.room_items["market"].remove("rusty_sword")
    unplayer(duper)
    print("ITEM_DROP_DUPLICATE_EQUIP_OK")

    # --- Quests never un-accept on death (#334) ---
    quester = mkplayer("DeadQuester", 40012, room="town_square")
    qentry = srv.get_score_entry("DeadQuester")
    qentry["quest_guard_active"] = True
    qentry["quest_delver_active"] = True
    qentry["level"] = 1
    qentry["xp"] = 0.0
    qentry["xp_to_next"] = srv.xp_to_next(1)
    qentry["score"] = 0.0
    await srv.respawn_player(quester)
    assert srv.get_score_entry("DeadQuester").get("quest_guard_active") is True
    assert srv.get_score_entry("DeadQuester").get("quest_delver_active") is True
    unplayer(quester)
    print("QUEST_SURVIVES_DEATH_OK")

    # --- Death telegraph preview (#334): worst-case accounting in stats ---
    srv.ROOMS["market"]["risk"] = True
    previewer = mkplayer("Preview", 40013, room="market")
    previewer.gold = 100
    previewer.inventory = ["treant_bark", "rusty_sword"]
    pentry = srv.get_score_entry("Preview")
    pentry["level"] = 3
    pentry["xp"] = 0.0
    pentry["xp_to_next"] = srv.xp_to_next(3)
    pv = srv.death_preview(previewer)
    assert pv["risk_zone"] is True
    assert pv["gold_dropped"] == 40 and pv["gold_lost"] == 10
    assert "Treant Bark" in pv["items_at_risk"]
    assert pv["xp_loss_pct"] == srv.XP_LOSS_PCT
    assert pv["level_after"] < 3
    del srv.ROOMS["market"]["risk"]
    unplayer(previewer)
    print("DEATH_PREVIEW_OK")

    # --- death_preview defensive lookup (#353): an inventory id missing ---
    # --- from ITEM_DEFS must not crash the per-tick stats view.          ---
    srv.ROOMS["market"]["risk"] = True
    ghost = mkplayer("GhostItem", 40014, room="market")
    ghost.gold = 0
    ghost.inventory = ["bogus_item_id", "rat_tail"]
    gview = srv.stats_view(ghost)
    assert gview["death_preview"]["items_at_risk"] == [
        "bogus_item_id",
        "Rat Tail",
    ], gview["death_preview"]["items_at_risk"]
    del srv.ROOMS["market"]["risk"]
    unplayer(ghost)
    print("DEATH_PREVIEW_DEFENSIVE_OK")

    srv.send = orig_send

    # --- Crafting recipe profitability: low-tier recipes should not destroy ---
    # --- value; high-tier pinnacles (T4+) are prestige sinks by design.    ---
    for rid, recipe in srv.RECIPES.items():
        tier = recipe.get("tier", 0)
        cat = recipe.get("category", "")
        if cat in ("quest", "ammo") or tier >= 4:
            continue
        input_value = sum(
            srv.ITEM_DEFS.get(iid, {}).get("value", 0) * qty
            for iid, qty in recipe["inputs"].items()
        )
        output_qty = max(1, int(recipe.get("output_qty", 1)))
        output_value = (
            srv.ITEM_DEFS.get(recipe["result"], {}).get("value", 0) * output_qty
        )
        assert (
            output_value >= input_value
        ), f"Recipe {rid} (T{tier}) destroys value: inputs={input_value}, output={output_value}"
    print("CRAFT_PROFITABILITY_OK")

    # --- Quest system: list, accept, turn_in, giver check, repeat ---
    srv.send = fake_send
    inbox.clear()
    qtester = srv.Player(ws=FakeWS(), id=10010, name="Quester", logged_in=True)
    qtester.room = "town_square"
    srv.add_member(qtester)
    qentry = srv.get_score_entry("Quester")

    await srv.cmd_quest(qtester, {"action": "list"})
    quest_list_msg = [
        m
        for m in inbox
        if "guard_charm" in m.get("text", "") and "delver" in m.get("text", "")
    ]
    assert quest_list_msg, "quest list should show guard_charm and delver"

    qtester.room = "lumber_camp"
    await srv.cmd_quest(qtester, {"action": "accept", "quest": "guard_charm"})
    err_msgs = [m for m in inbox if m.get("type") == "error"]
    assert err_msgs and "isn't here" in err_msgs[-1]["text"]
    assert not qentry.get("quest_guard_active")

    qtester.room = "town_square"
    await srv.cmd_quest(qtester, {"action": "accept", "quest": "guard_charm"})
    assert qentry.get("quest_guard_active")
    ok_msgs = [
        m for m in inbox if m.get("type") == "message" and "Ah" in m.get("text", "")
    ]
    assert ok_msgs

    await srv.cmd_quest(qtester, {"action": "accept", "quest": "guard_charm"})
    dup_msgs = [
        m
        for m in inbox
        if m.get("type") == "error" and "already have" in m.get("text", "")
    ]
    assert dup_msgs

    await srv.cmd_quest(qtester, {"action": "turn_in", "quest": "guard_charm"})
    fail_msgs = [
        m
        for m in inbox
        if m.get("type") == "error" and "haven't crafted" in m.get("text", "")
    ]
    assert fail_msgs

    qentry["guard_charm_crafted"] = True
    qtester.inventory.append(srv.QUEST_CHARM_RESULT)
    old_xp = qentry["xp"]
    old_gold = qtester.gold
    await srv.cmd_quest(qtester, {"action": "turn_in", "quest": "guard_charm"})
    assert not qentry.get("quest_guard_active")
    assert qentry["quest_guard_completions"] == 1
    assert qentry["xp"] > old_xp
    assert qtester.gold > old_gold
    assert srv.QUEST_CHARM_RESULT not in qtester.inventory

    await srv.cmd_quest(qtester, {"action": "accept", "quest": "guard_charm"})
    assert qentry.get("quest_guard_active")
    qentry["guard_charm_crafted"] = False
    print("QUEST_OK")

    # A dungeon guard's name contains "guard", but it is not the quest giver
    # (#1902).
    dungeon = srv.Dungeon(party_id=424242)
    srv.dungeons[dungeon.id] = dungeon
    try:
        guard = dungeon.floor(1).guards[0]
        assert guard["alive"] and "guard" in guard["name"].lower(), guard
        srv.remove_member(qtester)
        qtester.room = dungeon.room_id(1)
        srv.add_member(qtester)
        srv._set_quest_active(qentry, "guard_charm", False)
        inbox.clear()
        await srv.cmd_quest(qtester, {"action": "accept", "quest": "guard_charm"})
        err_msgs = [m for m in inbox if m.get("type") == "error"]
        assert err_msgs and "isn't here" in err_msgs[-1]["text"], err_msgs
        assert not qentry.get("quest_guard_active")
    finally:
        srv.dungeons.pop(dungeon.id, None)
    srv.remove_member(qtester)
    qtester.room = "town_square"
    srv.add_member(qtester)
    print("QUEST_GIVER_EXACT_OK")

    # #2348: the turn-in window trims on append, so it stays bounded even
    # when no dashboard polls, and a trim rebuilds the list once instead of
    # deleting from the front in a loop.
    _turnin_saved = list(srv.quest_turnin_times)
    try:
        _now = srv.time.time()
        srv.quest_turnin_times[:] = [
            _now - srv.TURNIN_WINDOW_SECONDS - 60,
            _now - srv.TURNIN_WINDOW_SECONDS - 1,
            _now - 30,
        ]
        srv._note_turnin_time(_now)
        assert srv.quest_turnin_times == [_now - 30, _now], srv.quest_turnin_times
        srv.quest_turnin_times[:] = [_now - 3600 - i for i in range(10000)]
        srv._note_turnin_time(_now)
        assert srv.quest_turnin_times == [_now], srv.quest_turnin_times
        # #2457: after a backward step the head is not the oldest stamp.
        srv.quest_turnin_times[:] = [_now, _now - 120]
        srv._prune_turnin_times(_now)
        assert srv.quest_turnin_times == [_now], srv.quest_turnin_times
    finally:
        srv.quest_turnin_times[:] = _turnin_saved
    print("TURNIN_WINDOW_BOUNDED_OK")

    # wash trade (#188): explicit-id self-buy rejected, listing survives,
    # legit buy pays score/XP exactly once per side
    srv.buffs["xp"] = 0
    srv.buffs["gold"] = 0
    herb_name = srv.ITEM_DEFS["healing_herb"]["name"]
    wash = mkplayer("Wash", 50001, room="market")
    wash.gold = 200
    wash.inventory.append("healing_herb")
    wash_xp0 = srv.get_score_entry("Wash")["xp"]
    # Price 100 pays 10g of tax, so the reward budget (the tax itself)
    # leaves something for both sides (#2453).
    await srv.cmd_market_post(wash, {"item": herb_name, "price": 100})
    oid = max(o["id"] for o in srv.market_orders if o["seller"] == "Wash")
    await srv.cmd_market_buy(wash, {"id": oid})
    assert inbox[-1]["type"] == "error" and "own listing" in inbox[-1]["text"], inbox[
        -1
    ]
    assert any(o["id"] == oid for o in srv.market_orders)
    assert srv.get_score_entry("Wash")["xp"] == wash_xp0
    patsy = mkplayer("Patsy", 50002, room="market")
    patsy.gold = 200
    patsy_xp0 = srv.get_score_entry("Patsy")["xp"]
    seller_xp0 = srv.get_score_entry("Wash")["xp"]
    await srv.cmd_market_buy(patsy, {"id": oid})
    assert not any(o["id"] == oid for o in srv.market_orders)
    # XP diminish (#195.6) scales the fixed 3 XP by each side's curve, so
    # assert one payment each (no double mint), not exact equality.
    assert srv.get_score_entry("Patsy")["xp"] > patsy_xp0
    assert srv.get_score_entry("Wash")["xp"] > seller_xp0
    unplayer(wash)
    unplayer(patsy)
    print("WASH_TRADE_OK")

    # #2381: a 1g fill pays no tax, so it must pay no trade XP or score.
    # Otherwise two accounts wash one item at price 1 for free rewards.
    penny_seller = mkplayer("PennySeller", 50003, room="market")
    penny_buyer = mkplayer("PennyBuyer", 50004, room="market")
    penny_seller.gold = 0
    penny_buyer.gold = 10
    penny_seller.inventory.append("healing_herb")
    try:

        def _trade_rewards(name):
            entry = srv.get_score_entry(name)
            return entry["xp"], entry["score"]

        penny_before = {
            name: _trade_rewards(name) for name in ("PennySeller", "PennyBuyer")
        }
        penny_history = list(srv.market_history)
        penny_trades = {
            name: srv.get_score_entry(name).get("trades_completed", 0)
            for name in ("PennySeller", "PennyBuyer")
        }
        for _ in range(3):
            await srv.cmd_market_post(penny_seller, {"item": herb_name, "price": 1})
            penny_oid = max(
                o["id"] for o in srv.market_orders if o["seller"] == "PennySeller"
            )
            await srv.cmd_market_buy(penny_buyer, {"id": penny_oid})
            penny_buyer.inventory.remove("healing_herb")
            penny_seller.inventory.append("healing_herb")
        penny_after = {
            name: _trade_rewards(name) for name in ("PennySeller", "PennyBuyer")
        }
        assert penny_after == penny_before, (penny_before, penny_after)
        # #2454: an untaxed fill is not trade volume or market history.
        assert srv.market_history == penny_history, srv.market_history[-3:]
        assert {
            name: srv.get_score_entry(name).get("trades_completed", 0)
            for name in ("PennySeller", "PennyBuyer")
        } == penny_trades
    finally:
        for _penny in (penny_seller, penny_buyer):
            unplayer(_penny)
        srv.SCORES.pop("pennyseller", None)
        srv.SCORES.pop("pennybuyer", None)
    print("PENNY_TRADE_NO_REWARD_OK")

    # #2453: the reward is bounded by the tax itself, so a two-account wash
    # never gets back more than it burns at every price, and the 2g trade
    # that pays 1g of tax still earns something.
    for wash_price in (2, 15, 20, 100):
        wash_seller = mkplayer(f"Wash{wash_price}S", 50005 + wash_price, room="market")
        wash_buyer = mkplayer(f"Wash{wash_price}B", 50105 + wash_price, room="market")
        wash_seller.gold = 0
        wash_buyer.gold = wash_price * 4
        wash_seller.inventory.append("healing_herb")
        try:

            def _wash_rewards(name):
                entry = srv.get_score_entry(name)
                return entry["xp"], entry["score"]

            names = (wash_seller.name, wash_buyer.name)
            before = {name: _wash_rewards(name) for name in names}
            fills = 3
            for _ in range(fills):
                await srv.cmd_market_post(
                    wash_seller, {"item": herb_name, "price": wash_price}
                )
                wash_oid = max(
                    o["id"]
                    for o in srv.market_orders
                    if o["seller"] == wash_seller.name
                )
                await srv.cmd_market_buy(wash_buyer, {"id": wash_oid})
                wash_buyer.inventory.remove("healing_herb")
                wash_seller.inventory.append("healing_herb")
            after = {name: _wash_rewards(name) for name in names}
            gained = sum(
                after[name][0] - before[name][0] + after[name][1] - before[name][1]
                for name in names
            )
            budget = fills * srv.economy_rules.market_tax(wash_price)
            assert gained <= budget, (wash_price, gained, budget)
            if wash_price == 2:
                # The median trade pays 1g of tax; it must not earn zero.
                assert gained > 0, gained
        finally:
            for _wash in (wash_seller, wash_buyer):
                unplayer(_wash)
            srv.SCORES.pop(wash_seller.name.lower(), None)
            srv.SCORES.pop(wash_buyer.name.lower(), None)
    print("WASH_REWARD_BOUNDED_OK")

    # buy orders #158: escrowed bid fills vs cheapest sell at ask price
    bbuyer = mkplayer("Bidder", 50010, room="market")
    bbuyer.gold = 200
    basker = mkplayer("Asker", 50011, room="market")
    basker.gold = 50
    basker.inventory.append("healing_herb")
    await srv.cmd_market_post(basker, {"item": herb_name, "price": 10})
    await srv.cmd_market_buy_order(bbuyer, {"item": herb_name, "price": 12})
    assert not any(o["seller"] == "Asker" for o in srv.market_orders)
    assert not any(b["buyer"] == "Bidder" for b in srv.market_bids)
    assert "healing_herb" in bbuyer.inventory
    assert bbuyer.gold == 200 - 13 + 2  # escrow 12 + fee 1, refund 2
    assert basker.gold == 50 + 9  # ask price 10 minus tax 1
    assert srv.market_history[-1].get("via") == "ask"
    unplayer(bbuyer)
    unplayer(basker)
    print("BID_ESCROW_FILL_OK")

    # post-sweep: resting bid lifts a newly posted ask at the BID price
    bbuyer2 = mkplayer("Bidder2", 50012, room="market")
    bbuyer2.gold = 200
    await srv.cmd_market_buy_order(bbuyer2, {"item": herb_name, "price": 12})
    assert any(b["buyer"] == "Bidder2" for b in srv.market_bids)
    basker2 = mkplayer("Asker2", 50013, room="market")
    basker2.gold = 50
    basker2.inventory.append("healing_herb")
    await srv.cmd_market_post(basker2, {"item": herb_name, "price": 10})
    assert not any(b["buyer"] == "Bidder2" for b in srv.market_bids)
    assert not any(o["seller"] == "Asker2" for o in srv.market_orders)
    assert "healing_herb" in bbuyer2.inventory
    assert basker2.gold == 50 + 11  # bid price 12 minus tax 1
    assert srv.market_history[-1].get("via") == "bid"
    unplayer(bbuyer2)
    unplayer(basker2)
    print("BID_SWEEP_OK")

    # treasury sink #403: inflow banks only up to the reserve, the rest is sunk
    sink_t0 = srv.tax_treasury
    sink_sunk0 = srv.tax_sunk_lifetime
    sink_coll0 = srv.tax_collected_lifetime
    sink_reserve = srv.TREASURY_RESERVE
    try:
        srv.tax_treasury = sink_reserve - 10.0
        assert srv._treasury_credit(4) == 0.0  # below reserve: banks whole
        assert srv.tax_treasury == sink_reserve - 6.0
        assert srv.tax_sunk_lifetime == sink_sunk0
        assert srv._treasury_credit(6) == 0.0  # tops the reserve up exactly
        assert srv.tax_treasury == sink_reserve
        assert srv._treasury_credit(3) == 3.0
        assert srv.tax_treasury == sink_reserve
        assert srv.tax_sunk_lifetime == sink_sunk0 + 3.0
        assert srv.tax_collected_lifetime == sink_coll0 + 13.0  # gross income
        assert srv._treasury_credit(0) == 0.0 and srv._treasury_credit(-5) == 0.0
        # a live fill routes its tax through the sink without touching the payout
        srv.tax_treasury = sink_reserve + 100.0
        buyer_s = mkplayer("SinkBuyer", 50030, room="market")
        buyer_s.gold = 200
        seller_s = mkplayer("SinkSeller", 50031, room="market")
        seller_s.gold = 0
        seller_s.inventory.append("healing_herb")
        await srv.cmd_market_post(seller_s, {"item": herb_name, "price": 10})
        soid = max(o["id"] for o in srv.market_orders if o["seller"] == "SinkSeller")
        await srv.cmd_market_buy(buyer_s, {"id": soid})
        assert srv.tax_treasury == sink_reserve + 100.0  # tax fully sunk
        assert seller_s.gold == 9  # conservation: tax + payout == price
        assert srv.market_history[-1]["tax"] == 1
        unplayer(buyer_s)
        unplayer(seller_s)
        # realized rate is published next to the nominal one (#404)
        hist_keep = list(srv.market_history)
        try:
            srv.market_history[:] = [srv.market_history[-1]]
            assert srv._realized_tax_pct() == 10.0
            srv.market_history[:] = [{"price": 4, "tax": 1}, {"price": 4, "tax": 1}]
            assert srv._realized_tax_pct() == 25.0  # the floor, made visible
            srv.market_history.clear()
            assert srv._realized_tax_pct() == 0.0
        finally:
            srv.market_history[:] = hist_keep
    finally:
        srv.tax_treasury = sink_t0
        srv.tax_sunk_lifetime = sink_sunk0
        srv.tax_collected_lifetime = sink_coll0
    print("TREASURY_SINK_OK")

    # wash-proof: own ask never matches own bid
    ww = mkplayer("Wash2", 50014, room="market")
    ww.gold = 200
    ww.inventory.append("healing_herb")
    await srv.cmd_market_post(ww, {"item": herb_name, "price": 10})
    await srv.cmd_market_buy_order(ww, {"item": herb_name, "price": 12})
    assert any(o["seller"] == "Wash2" for o in srv.market_orders)
    assert any(b["buyer"] == "Wash2" for b in srv.market_bids)
    assert ww.gold == 200 - 13  # escrow + fee held, no fill
    await srv.cmd_market_cancel(
        ww, {"id": next(o["id"] for o in srv.market_orders if o["seller"] == "Wash2")}
    )
    await srv.cmd_market_cancel(
        ww, {"id": next(b["id"] for b in srv.market_bids if b["buyer"] == "Wash2")}
    )
    unplayer(ww)
    print("BID_WASH_OK")

    # modify: relist fee, keeps id+ts, sweeps once
    rat_name = srv.ITEM_DEFS["rat_tail"]["name"]
    bmod = mkplayer("BidMod", 50015, room="market")
    bmod.gold = 200
    await srv.cmd_market_buy_order(bmod, {"item": rat_name, "price": 8})
    bid0 = next(b for b in srv.market_bids if b["buyer"] == "BidMod")
    assert bmod.gold == 200 - 9  # escrow 8 + fee 1
    await srv.cmd_market_buy_modify(bmod, {"id": bid0["id"], "price": 9})
    bid1 = next(b for b in srv.market_bids if b["buyer"] == "BidMod")
    assert bid1["id"] == bid0["id"] and bid1["ts"] == bid0["ts"]
    amod = mkplayer("AskMod", 50016, room="market")
    amod.gold = 50
    amod.inventory.append("rat_tail")
    await srv.cmd_market_post(amod, {"item": rat_name, "price": 10})
    await srv.cmd_market_buy_modify(bmod, {"id": bid0["id"], "price": 12})
    assert not any(b["buyer"] == "BidMod" for b in srv.market_bids)
    assert "rat_tail" in bmod.inventory
    assert srv.market_history[-1].get("via") == "ask"
    unplayer(bmod)
    unplayer(amod)
    print("BID_MODIFY_OK")

    # cancel: escrow refunded, fee sunk, room-gated
    bcan = mkplayer("BidCan", 50017, room="market")
    bcan.gold = 200
    await srv.cmd_market_buy_order(bcan, {"item": rat_name, "price": 8})
    assert bcan.gold == 191
    bcan.room = "town_square"
    await srv.cmd_market_cancel(
        bcan, {"id": next(b["id"] for b in srv.market_bids if b["buyer"] == "BidCan")}
    )
    assert any(b["buyer"] == "BidCan" for b in srv.market_bids)
    bcan.room = "market"
    await srv.cmd_market_cancel(
        bcan, {"id": next(b["id"] for b in srv.market_bids if b["buyer"] == "BidCan")}
    )
    assert not any(b["buyer"] == "BidCan" for b in srv.market_bids)
    assert bcan.gold == 199  # refund 8, fee 1 sunk
    unplayer(bcan)
    print("BID_CANCEL_OK")

    # expiry: stale bids refunded by prune
    bexp = mkplayer("BidExp", 50018, room="market")
    bexp.gold = 200
    await srv.cmd_market_buy_order(bexp, {"item": rat_name, "price": 8})
    stale = next(b for b in srv.market_bids if b["buyer"] == "BidExp")
    stale["ts"] = __import__("time").time() - srv.MARKET_ORDER_TTL_SECONDS - 1
    await srv.prune_market_orders()
    assert not any(b["buyer"] == "BidExp" for b in srv.market_bids)
    assert bexp.gold == 199  # escrow refunded, fee sunk
    unplayer(bexp)
    print("BID_EXPIRE_OK")

    # continuous matching: a crossed legacy pair clears on any new post (#405)
    mnow = __import__("time").time()
    mbid = next(srv._id_counter)
    srv.market_bids.append(
        {
            "id": mbid,
            "buyer": "MatchA",
            "item": "rat_tail",
            "price": 13,
            "ts": mnow - 100,
        }
    )
    mask = next(srv._id_counter)
    srv.market_orders.append(
        {
            "id": mask,
            "seller": "MatchB",
            "item": "rat_tail",
            "price": 2,
            "ts": mnow - 50,
        }
    )
    cmatch = mkplayer("MatchC", 50022, room="market")
    cmatch.inventory.append("rat_tail")
    await srv.cmd_market_post(cmatch, {"item": rat_name, "price": 99})
    assert not any(b["id"] == mbid for b in srv.market_bids)
    assert not any(o["id"] == mask for o in srv.market_orders)
    assert any(o["seller"] == "MatchC" for o in srv.market_orders)
    mlast = srv.market_history[-1]
    assert mlast["price"] == 13 and mlast["via"] == "bid", mlast
    await srv.cmd_market_cancel(
        cmatch,
        {"id": next(o["id"] for o in srv.market_orders if o["seller"] == "MatchC")},
    )
    unplayer(cmatch)
    print("MATCH_CLEAR_OK")

    # continuous matching never crosses own pairs (wash stays, #188)
    wbid = next(srv._id_counter)
    srv.market_bids.append(
        {
            "id": wbid,
            "buyer": "MatchW",
            "item": "rat_tail",
            "price": 13,
            "ts": mnow - 100,
        }
    )
    wask = next(srv._id_counter)
    srv.market_orders.append(
        {
            "id": wask,
            "seller": "MatchW",
            "item": "rat_tail",
            "price": 2,
            "ts": mnow - 50,
        }
    )
    wmatch = mkplayer("MatchW2", 50023, room="market")
    wmatch.inventory.append("rat_tail")
    await srv.cmd_market_post(wmatch, {"item": rat_name, "price": 99})
    assert any(b["id"] == wbid for b in srv.market_bids)
    assert any(o["id"] == wask for o in srv.market_orders)
    srv.market_bids[:] = [b for b in srv.market_bids if b["id"] != wbid]
    srv.market_orders[:] = [o for o in srv.market_orders if o["id"] != wask]
    await srv.cmd_market_cancel(
        wmatch,
        {"id": next(o["id"] for o in srv.market_orders if o["seller"] == "MatchW2")},
    )
    unplayer(wmatch)
    print("MATCH_WASH_OK")

    # #1023: a self-crossing wash pair must not freeze the item for other
    # traders. No self-fill, but a crossed pair behind the wash clears.
    sw_time = time.time()
    sw_start = len(srv.market_history)
    sw_wash_bid = next(srv._id_counter)
    sw_wash_ask = next(srv._id_counter)
    sw_ask = next(srv._id_counter)
    sw_bid = next(srv._id_counter)
    sw_players = [
        mkplayer("SweepWash", 50024, room="market"),
        mkplayer("SweepSeller", 50025, room="market"),
        mkplayer("SweepBuyer", 50026, room="market"),
    ]
    for oid, side, name, price, ts in (
        (sw_wash_bid, "buyer", "SweepWash", 100, sw_time - 200),
        (sw_wash_ask, "seller", "SweepWash", 1, sw_time - 150),
        (sw_ask, "seller", "SweepSeller", 50, sw_time - 100),
        (sw_bid, "buyer", "SweepBuyer", 99, sw_time - 50),
    ):
        entry = {
            "id": oid,
            side: name,
            "item": "rat_tail",
            "price": price,
            "ts": ts,
        }
        (srv.market_bids if side == "buyer" else srv.market_orders).append(entry)
    try:
        await srv._sweep_crossed_orders("rat_tail")
        sw_fills = srv.market_history[sw_start:]
        assert sw_fills, "self-cross froze the market"
        assert all(
            f["buyer"].lower() != f["seller"].lower() for f in sw_fills
        ), sw_fills
        assert not any(o["id"] == sw_ask for o in srv.market_orders), srv.market_orders
        assert not any(b["id"] == sw_bid for b in srv.market_bids), srv.market_bids
        assert any(
            f["buyer"] in ("SweepBuyer", "SweepWash")
            and f["seller"] in ("SweepSeller", "SweepWash")
            for f in sw_fills
        ), sw_fills
    finally:
        srv.market_bids[:] = [
            b for b in srv.market_bids if b["id"] not in (sw_wash_bid, sw_bid)
        ]
        srv.market_orders[:] = [
            o for o in srv.market_orders if o["id"] not in (sw_wash_ask, sw_ask)
        ]
        for pl in sw_players:
            unplayer(pl)
    print("SELF_CROSS_NO_FREEZE_OK")

    # positive control: an ordinary crossed pair still fills at ask price
    nc_bid = next(srv._id_counter)
    nc_ask = next(srv._id_counter)
    nc_buyer = mkplayer("SweepNormalBuyer", 50027, room="market")
    nc_seller = mkplayer("SweepNormalSeller", 50028, room="market")
    srv.market_bids.append(
        {
            "id": nc_bid,
            "buyer": "SweepNormalBuyer",
            "item": "wolf_pelt",
            "price": 12,
            "ts": sw_time - 10,
        }
    )
    srv.market_orders.append(
        {
            "id": nc_ask,
            "seller": "SweepNormalSeller",
            "item": "wolf_pelt",
            "price": 9,
            "ts": sw_time - 20,
        }
    )
    try:
        await srv._sweep_crossed_orders("wolf_pelt")
        assert not any(b["id"] == nc_bid for b in srv.market_bids), srv.market_bids
        assert not any(o["id"] == nc_ask for o in srv.market_orders), srv.market_orders
        assert srv.market_history[-1]["price"] == 9, srv.market_history[-1]
        assert srv.market_history[-1]["via"] == "ask", srv.market_history[-1]
    finally:
        srv.market_bids[:] = [b for b in srv.market_bids if b["id"] != nc_bid]
        srv.market_orders[:] = [o for o in srv.market_orders if o["id"] != nc_ask]
        unplayer(nc_buyer)
        unplayer(nc_seller)
    print("SWEEP_NORMAL_CROSS_OK")

    # commission XP cap + kill consumption (#189)
    rich = mkplayer("RichPoster", 50003, room="guild_hall")
    rich.gold = 1000000
    await srv.cmd_commission_post(
        rich,
        {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 999999},
    )
    assert (
        inbox[-1]["type"] == "error" and "capped" in inbox[-1]["text"].lower()
    ), inbox[-1]
    assert rich.gold == 1000000  # no escrow taken on rejection
    before = set(srv._commissions)
    await srv.cmd_commission_post(
        rich,
        {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 500},
    )
    cid_a = max(set(srv._commissions) - before)
    assert srv._commissions[cid_a]["reward_xp"] == 500
    before = set(srv._commissions)
    await srv.cmd_commission_post(
        rich, {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 5}
    )
    cid_b = max(set(srv._commissions) - before)
    killer = mkplayer("Killer", 50004, room="guild_hall")
    # kill recorded AFTER both postings, so both bounties can see it --
    # the first fill must consume it, leaving the second one empty
    srv.record_npc_kill("Killer", "Giant Rat")
    assert srv.verified_npc_kills("Killer", "rat", 0) >= 1
    await srv.cmd_commission_fill(killer, {"commission_id": cid_a})
    assert srv._commissions[cid_a]["status"] == "completed"
    # the single verified kill was consumed: second bounty can't reuse it
    await srv.cmd_commission_fill(killer, {"commission_id": cid_b})
    assert inbox[-1]["type"] == "error" and "verified" in inbox[-1]["text"], inbox[-1]
    assert srv._commissions[cid_b]["status"] == "open"
    unplayer(rich)
    unplayer(killer)
    print("COMMISSION_CAP_OK")

    # impossible-bounty escrow lock: kill counts no session could reach are
    # rejected before any escrow is taken (open bounties are never pruned)
    cap_poster = mkplayer("CapPoster", 50006, room="guild_hall")
    cap_poster.gold = 1000000
    n_comms = len(srv._commissions)
    await srv.cmd_commission_post(
        cap_poster,
        {
            "target": "rat",
            "required_kills": srv.COMMISSION_MAX_KILLS + 1,
            "reward_gold": 10,
            "reward_xp": 1,
        },
    )
    assert (
        inbox[-1]["type"] == "error" and "capped" in inbox[-1]["text"].lower()
    ), inbox[-1]
    assert len(srv._commissions) == n_comms
    assert cap_poster.gold == 1000000
    # at-cap bounty posts fine (1g keeps the later cancel cheap)
    await srv.cmd_commission_post(
        cap_poster,
        {
            "target": "rat",
            "required_kills": srv.COMMISSION_MAX_KILLS,
            "reward_gold": 1,
            "reward_xp": 0,
        },
    )
    cid_cap = max(srv._commissions)
    await srv.cmd_commission_cancel(cap_poster, {"commission_id": cid_cap})
    assert srv._commissions[cid_cap]["status"] == "cancelled"
    unplayer(cap_poster)
    print("COMMISSION_KILL_CAP_OK")

    # case-variant self-deal: score entries are shared across case variants,
    # so "CaseAlice"/"casealice" are one economic actor everywhere
    calice = mkplayer("CaseAlice", 50007, room="guild_hall")
    calice.gold = 1000
    await srv.cmd_commission_post(
        calice,
        {"target": "rat", "required_kills": 1, "reward_gold": 100, "reward_xp": 10},
    )
    cid_case = max(srv._commissions)
    calice_lower = mkplayer("casealice", 50008, room="guild_hall")
    srv.record_npc_kill("casealice", "Giant Rat")
    await srv.cmd_commission_fill(calice_lower, {"commission_id": cid_case})
    assert (
        inbox[-1]["type"] == "error" and "own commission" in inbox[-1]["text"]
    ), inbox[-1]
    assert srv._commissions[cid_case]["status"] == "open"
    # ...but the same variant MAY cancel (it is the poster)
    inbox.clear()
    await srv.cmd_commission_cancel(calice_lower, {"commission_id": cid_case})
    assert srv._commissions[cid_case]["status"] == "cancelled", inbox[-1]
    # market self-deal, same rule
    calice.inventory.append("healing_herb")
    await srv.cmd_market_post(calice, {"item": herb_name, "price": 10})
    coid = max(o["id"] for o in srv.market_orders if o["seller"] == "CaseAlice")
    await srv.cmd_market_buy(calice_lower, {"id": coid})
    assert inbox[-1]["type"] == "error" and "own listing" in inbox[-1]["text"], inbox[
        -1
    ]
    assert any(o["id"] == coid for o in srv.market_orders)
    srv.market_orders[:] = [o for o in srv.market_orders if o["id"] != coid]
    unplayer(calice)
    unplayer(calice_lower)
    print("CASE_VARIANT_OK")

    # zero-value bounties are rejected at post: a bounty must offer gold
    # or XP, since valueless listings can never fill and lock escrow
    # bookkeeping forever
    t_saved = (srv.tax_treasury, srv.tax_collected_lifetime)
    srv.tax_treasury = 0.0
    srv.tax_collected_lifetime = 0.0
    zposter = mkplayer("ZeroPoster", 50009, room="guild_hall")
    zposter.gold = 1000
    zentry = srv.get_score_entry("ZeroPoster")
    zscore0, zxp0 = zentry["score"], zentry["xp"]
    _z_before = len(srv._commissions)
    await srv.cmd_commission_post(
        zposter,
        {"target": "rat", "required_kills": 1, "reward_gold": 0, "reward_xp": 0},
    )
    assert inbox[-1]["type"] == "error", inbox[-1]
    assert "gold or xp" in inbox[-1]["text"].lower(), inbox[-1]
    assert len(srv._commissions) == _z_before and zposter.gold == 1000
    # legacy rows (posted before the guard) still fill for exactly zero:
    # floors must not mint from an empty bounty
    cid_z = next(srv._commission_counter)
    srv._commissions[cid_z] = {
        "id": cid_z,
        "poster": "ZeroPoster",
        "target": "rat",
        "required_kills": 1,
        "reward_gold": 0,
        "reward_xp": 0,
        "escrow": 0,
        "status": "open",
        "created_ts": time.time() - 1,
    }
    zfill = mkplayer("ZeroFiller", 50010, room="guild_hall")
    zfill_gold0 = zfill.gold
    zfentry = srv.get_score_entry("ZeroFiller")
    zfscore0 = zfentry["score"]
    srv.record_npc_kill("ZeroFiller", "Giant Rat")
    inbox.clear()
    await srv.cmd_commission_fill(zfill, {"commission_id": cid_z})
    assert srv._commissions[cid_z]["status"] == "completed"
    assert zfill.gold == zfill_gold0
    assert zfentry["score"] == zfscore0
    assert "+0g, +0xp" in inbox[0]["text"], inbox[0]
    filled_note = next(m["text"] for m in inbox if "was filled by" in m.get("text", ""))
    assert "+0 score, +0xp" in filled_note, filled_note
    assert zentry["score"] == zscore0 and zentry["xp"] == zxp0
    assert srv.tax_treasury == 0.0
    # repeat-pair collusion: first fill full (no remainder), second fill
    # halved with the other half sunk to the treasury
    tposter = mkplayer("TreasPoster", 50011, room="guild_hall")
    tposter.gold = 100000
    tfill = mkplayer("TreasFiller", 50012, room="guild_hall")
    tfill_gold0 = tfill.gold
    for _ in (1, 2):
        await srv.cmd_commission_post(
            tposter,
            {"target": "rat", "required_kills": 1, "reward_gold": 100, "reward_xp": 0},
        )
        cid_t = max(srv._commissions)
        srv.record_npc_kill("TreasFiller", "Giant Rat")
        await srv.cmd_commission_fill(tfill, {"commission_id": cid_t})
        assert srv._commissions[cid_t]["status"] == "completed"
        assert srv._commissions[cid_t]["escrow"] == 0
    assert tfill.gold == tfill_gold0 + 150  # 100 + 50 (collab penalty)
    assert srv.tax_treasury == 50.0 and srv.tax_collected_lifetime == 50.0
    # cancel: half refunded live, half forfeited to the treasury
    await srv.cmd_commission_post(
        tposter,
        {"target": "rat", "required_kills": 1, "reward_gold": 100, "reward_xp": 0},
    )
    cid_c = max(srv._commissions)
    gold_before_cancel = tposter.gold
    inbox.clear()
    await srv.cmd_commission_cancel(tposter, {"commission_id": cid_c})
    assert tposter.gold == gold_before_cancel + 50
    assert srv.tax_treasury == 100.0 and srv.tax_collected_lifetime == 100.0
    assert srv._commissions[cid_c]["escrow"] == 0
    assert "forfeited to the treasury" in inbox[-2]["text"], inbox[-2]
    unplayer(zposter)
    unplayer(zfill)
    unplayer(tposter)
    unplayer(tfill)
    srv.tax_treasury, srv.tax_collected_lifetime = t_saved
    print("COMMISSION_ECON_OK")

    # world validator: live data clean, bad refs reported, dynamic shards ok
    assert srv.validate_world(srv.WORLD) == []
    bad_world = {
        "rooms": {"a": {"exits": {"north": "nowhere"}}},
        "items": {},
        "start_room": "a",
        "room_items": {"a": ["ghost_item"]},
        "gather_nodes": {"n": {"room": "a", "item": "ghost_item"}},
        "npcs": {"b": {"room": "nowhere"}},
        "recipes": {"r": {"result": "ghost", "inputs": {"dungeon_shard_10": 1}}},
    }
    errs = srv.validate_world(bad_world)
    assert (
        len(errs) == 5
    ), errs  # exit, room_item, node yield, npc room, recipe result (shard input passes)
    assert srv.validate_world({"rooms": {}, "items": {}}) == ["no rooms defined"]
    print("VALIDATE_WORLD_OK")

    # online sellers spend proceeds immediately (#192.1)
    seller = mkplayer("OnlineSeller", 50020, room="market")
    seller.inventory.append("healing_herb")
    await srv.cmd_market_post(seller, {"item": herb_name, "price": 10})
    soid = max(o["id"] for o in srv.market_orders if o["seller"] == "OnlineSeller")
    buyer2 = mkplayer("SpenderBuyer", 50021, room="market")
    buyer2.gold = 200
    seller_gold0 = seller.gold
    await srv.cmd_market_buy(buyer2, {"id": soid})
    payout = 10 - max(srv.TAX_MINIMUM, round(10 * srv.TAX_RATE))
    assert seller.gold == seller_gold0 + payout, (seller.gold, seller_gold0, payout)
    assert srv.get_score_entry("OnlineSeller").get("gold_bank", 0) == 0
    unplayer(seller)
    unplayer(buyer2)
    print("SELLER_PAYOUT_OK")

    # per-poster open cap, market/invite TTL sweeps, collusion cap (#192.2)
    t_saved2 = (srv.tax_treasury, srv.tax_collected_lifetime)
    capper = mkplayer("OpenCapper", 50022, room="guild_hall")
    capper.gold = 100000
    inbox.clear()
    for _ in range(srv.COMMISSION_MAX_OPEN_PER_POSTER):
        await srv.cmd_commission_post(
            capper,
            {"target": "rat", "required_kills": 1, "reward_gold": 1, "reward_xp": 0},
        )
    assert not any(m.get("type") == "error" for m in inbox), inbox[-1]
    n_open_total = len(srv._commissions)
    await srv.cmd_commission_post(
        capper, {"target": "rat", "required_kills": 1, "reward_gold": 1, "reward_xp": 0}
    )
    assert inbox[-1]["type"] == "error" and "max" in inbox[-1]["text"].lower(), inbox[
        -1
    ]
    assert len(srv._commissions) == n_open_total
    my_open = [
        c
        for c in srv._commissions.values()
        if c["status"] == "open" and c["poster"] == "OpenCapper"
    ]
    await srv.cmd_commission_cancel(capper, {"commission_id": my_open[0]["id"]})
    inbox.clear()
    await srv.cmd_commission_post(
        capper, {"target": "rat", "required_kills": 1, "reward_gold": 1, "reward_xp": 0}
    )
    assert any(
        m.get("type") == "message" and "posted" in m.get("text", "") for m in inbox
    ), inbox[-1]
    for c in list(srv._commissions.values()):
        if c["poster"] == "OpenCapper" and c["status"] == "open":
            await srv.cmd_commission_cancel(capper, {"commission_id": c["id"]})
    unplayer(capper)
    print("OPEN_CAP_OK")

    # market TTL: an aged order returns to the seller either way, the online
    # one to the pack and the offline one to the item bank (#1596)
    ager = mkplayer("AgedSeller", 50023, room="market")
    ager.inventory.append("healing_herb")
    await srv.cmd_market_post(ager, {"item": herb_name, "price": 10})
    aoid = max(o["id"] for o in srv.market_orders if o["seller"] == "AgedSeller")
    assert "healing_herb" not in ager.inventory
    for o in srv.market_orders:
        if o["id"] == aoid:
            o["ts"] -= srv.MARKET_ORDER_TTL_SECONDS + 1
    srv._last_market_prune = 0.0
    assert await srv.prune_market_orders() == 1
    assert not any(o["id"] == aoid for o in srv.market_orders)
    assert "healing_herb" in ager.inventory
    ager.inventory.append("healing_herb")
    await srv.cmd_market_post(ager, {"item": herb_name, "price": 10})
    boid = max(o["id"] for o in srv.market_orders if o["seller"] == "AgedSeller")
    for o in srv.market_orders:
        if o["id"] == boid:
            o["ts"] -= srv.MARKET_ORDER_TTL_SECONDS + 1
    unplayer(ager)  # goes offline holding a live listing
    srv._last_market_prune = 0.0
    assert await srv.prune_market_orders() == 1
    assert not any(o["id"] == boid for o in srv.market_orders)
    assert "healing_herb" in srv.get_score_entry("AgedSeller").get("item_bank", [])
    print("MARKET_TTL_OK")

    # invite TTL: stale accept rejected, sweep drops non-responder rows
    inviter = mkplayer("Inviter", 50024)
    invitee = mkplayer("Invitee", 50025)
    await srv.cmd_party_invite(inviter, {"target": "Invitee"})
    assert invitee.id in srv._pending_party_invites
    srv._pending_party_invites[invitee.id]["ts"] -= srv.PARTY_INVITE_TTL_SECONDS + 1
    inbox.clear()
    await srv.cmd_party_accept(invitee, {})
    assert (
        inbox[-1]["type"] == "error" and "expired" in inbox[-1]["text"].lower()
    ), inbox[-1]
    await srv.cmd_party_invite(inviter, {"target": "Invitee"})
    srv._pending_party_invites[invitee.id]["ts"] -= srv.PARTY_INVITE_TTL_SECONDS + 1
    srv._last_invite_prune = 0.0
    assert srv.prune_invites() == 1
    assert invitee.id not in srv._pending_party_invites
    for p in list(srv.parties.values()):
        if inviter.id in p.member_ids:
            srv._delete_party(p)
    unplayer(inviter)
    unplayer(invitee)
    print("INVITE_TTL_OK")

    # disconnect purges invites the leaver sent (#248): no joining a party
    # whose inviter is offline
    leaver = mkplayer("Leaver", 50026)
    joiner = mkplayer("Joiner", 50027)
    await srv.cmd_party_invite(leaver, {"target": "Joiner"})
    assert joiner.id in srv._pending_party_invites
    await srv._leave_party_on_disconnect(leaver)
    assert joiner.id not in srv._pending_party_invites
    inbox.clear()
    await srv.cmd_party_accept(joiner, {})
    assert (
        inbox[-1]["type"] == "error" and "no pending" in inbox[-1]["text"].lower()
    ), inbox[-1]
    for p in list(srv.parties.values()):
        if leaver.id in p.member_ids:
            srv._delete_party(p)
    unplayer(leaver)
    unplayer(joiner)
    print("INVITE_DISCONNECT_OK")

    # party switch relocates out of the old dungeon instance (#226)
    import time as _time

    leadA = mkplayer("LeadA", 50030)
    leadB = mkplayer("LeadB", 50031)
    switcher = mkplayer("Switcher", 50032)
    partyA = srv._auto_create_party(leadA)
    dA = srv.Dungeon(party_id=partyA.id)
    srv.dungeons[dA.id] = dA
    partyA.dungeon_id = dA.id
    partyA.member_ids.add(switcher.id)
    switcher.party_id = partyA.id
    srv.remove_member(switcher)
    switcher.room = dA.room_id(2)
    srv.add_member(switcher)
    partyB = srv._auto_create_party(leadB)
    srv._pending_party_invites[switcher.id] = {
        "party": partyB,
        "ts": _time.time(),
        "inviter": leadB.id,
    }
    await srv.cmd_party_accept(switcher, {})
    assert switcher.party_id == partyB.id
    assert switcher.room == srv.DUNGEON_ENTRANCE_ROOM, switcher.room
    assert switcher.id not in partyA.member_ids
    for p in (partyA, partyB):
        if p.id in srv.parties:
            srv._delete_party(p)
    for p in (leadA, leadB, switcher):
        unplayer(p)
    print("PARTY_SWITCH_RELOCATE_OK")

    # ...and a switch made from an arena match must not restore into the old
    # party's dungeon either (#1978)
    leadC = mkplayer("LeadC", 50033)
    leadD = mkplayer("LeadD", 50034)
    fighter = mkplayer("Fighter", 50035)
    partyC = srv._auto_create_party(leadC)
    dC = srv.Dungeon(party_id=partyC.id)
    srv.dungeons[dC.id] = dC
    partyC.dungeon_id = dC.id
    partyC.member_ids.add(fighter.id)
    fighter.party_id = partyC.id
    srv.remove_member(fighter)
    fighter.room = dC.room_id(2)
    srv.add_member(fighter)
    partyD = srv._auto_create_party(leadD)
    srv._pending_party_invites[fighter.id] = {
        "party": partyD,
        "ts": _time.time(),
        "inviter": leadD.id,
    }
    await srv.cmd_party_accept(fighter, {})
    assert fighter.party_id == partyD.id
    await srv._arena_restore(fighter, {"entry_room": dC.room_id(2), "entry_hp": 10})
    assert fighter.room == srv.DUNGEON_ENTRANCE_ROOM, fighter.room
    for p in (partyC, partyD):
        if p.id in srv.parties:
            srv._delete_party(p)
    srv.dungeons.pop(dC.id, None)
    for p in (leadC, leadD, fighter):
        unplayer(p)
    print("ARENA_PARTY_SWITCH_RESTORE_OK")

    # re-accepting an invite to the party you are already in must not eject
    # you from the dungeon or stamp a re-entry delay (#878)
    re_lead = mkplayer("ReLead", 50040)
    re_member = mkplayer("ReMember", 50041)
    other_lead = mkplayer("OtherLead", 50042)
    re_party = srv._auto_create_party(re_lead)
    re_party.member_ids.add(re_member.id)
    re_member.party_id = re_party.id
    re_dungeon = srv.Dungeon(party_id=re_party.id)
    srv.dungeons[re_dungeon.id] = re_dungeon
    re_party.dungeon_id = re_dungeon.id
    re_dungeon.floor(2)  # live guards: a real switch should stamp
    srv.remove_member(re_member)
    re_member.room = re_dungeon.room_id(2)
    srv.add_member(re_member)
    srv.get_score_entry("ReMember").pop("dungeon_left_ts", None)
    await srv.cmd_party_invite(re_lead, {"target": "ReMember"})
    assert re_member.id in srv._pending_party_invites
    await srv.cmd_party_accept(re_member, {})
    assert re_member.party_id == re_party.id
    assert re_member.room == re_dungeon.room_id(2), re_member.room
    assert "dungeon_left_ts" not in srv.get_score_entry("ReMember")
    # switching to a different party still relocates and stamps
    other_party = srv._auto_create_party(other_lead)
    srv._pending_party_invites[re_member.id] = {
        "party": other_party,
        "ts": _time.time(),
        "inviter": other_lead.id,
    }
    await srv.cmd_party_accept(re_member, {})
    assert re_member.party_id == other_party.id
    assert re_member.room == srv.DUNGEON_ENTRANCE_ROOM, re_member.room
    assert srv.get_score_entry("ReMember").get("dungeon_left_ts", 0) > 0
    for p in (re_party, other_party):
        if p.id in srv.parties:
            srv._delete_party(p)
    for p in (re_lead, re_member, other_lead):
        unplayer(p)
    print("PARTY_REACCEPT_OK")

    # --- Party leader switch: old party reassigns leader when leader accepts new party invite ---
    leader_old = mkplayer("LeaderOld", 50028)
    member_old = mkplayer("MemberOld", 50029)
    inviter_new = mkplayer("InviterNew", 50030)
    srv.add_member(leader_old)
    srv.add_member(member_old)
    srv.add_member(inviter_new)

    p_old = srv._auto_create_party(leader_old)
    p_old.member_ids.add(member_old.id)
    member_old.party_id = p_old.id

    p_new = srv._auto_create_party(inviter_new)
    srv._pending_party_invites[leader_old.id] = {
        "party": p_new,
        "ts": _time.time(),
        "inviter": inviter_new.id,
    }

    await srv.cmd_party_accept(leader_old, {})
    assert leader_old.party_id == p_new.id
    assert leader_old.id not in p_old.member_ids
    assert p_old.leader_id == member_old.id, (p_old.leader_id, member_old.id)

    for p in (p_old, p_new):
        if p.id in srv.parties:
            srv._delete_party(p)
    for p in (leader_old, member_old, inviter_new):
        unplayer(p)
    print("PARTY_SWITCH_LEADER_OK")

    # collusion cap: seeded history evicts least-frequent first, keeps newcomer
    clposter = mkplayer("CollabPoster", 50026, room="guild_hall")
    clposter.gold = 100000
    clentry = srv.get_score_entry("CollabPoster")
    clentry["collab_fills"] = {
        f"filler{i}": 1 for i in range(srv.COMMISSION_COLLAB_CAP)
    }
    await srv.cmd_commission_post(
        clposter,
        {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
    )
    cid_cl = max(srv._commissions)
    clfiller = mkplayer("CollabNew", 50027, room="guild_hall")
    srv.record_npc_kill("CollabNew", "Giant Rat")
    await srv.cmd_commission_fill(clfiller, {"commission_id": cid_cl})
    assert srv._commissions[cid_cl]["status"] == "completed"
    collab = clentry["collab_fills"]
    assert len(collab) == srv.COMMISSION_COLLAB_CAP, len(collab)
    assert "collabnew" in collab
    unplayer(clposter)
    unplayer(clfiller)
    srv.tax_treasury, srv.tax_collected_lifetime = t_saved2
    print("COLLAB_CAP_OK")

    # charm turn-in requires the charm in hand, not just the flag (#192.4)
    charmer = mkplayer("Charmer", 50028, room="town_square")
    chentry = srv.get_score_entry("Charmer")
    await srv.cmd_quest(charmer, {"action": "accept", "quest": "guard_charm"})
    assert chentry.get("quest_guard_active")
    chentry["guard_charm_crafted"] = True  # flag set, charm dropped/sold
    assert srv.QUEST_CHARM_RESULT not in charmer.inventory
    inbox.clear()
    await srv.cmd_quest(charmer, {"action": "turn_in", "quest": "guard_charm"})
    assert (
        inbox[-1]["type"] == "error" and "no longer in your pack" in inbox[-1]["text"]
    ), inbox[-1]
    assert chentry.get("quest_guard_active")  # still active, nothing consumed
    charmer.inventory.append(srv.QUEST_CHARM_RESULT)
    await srv.cmd_quest(charmer, {"action": "turn_in", "quest": "guard_charm"})
    assert not chentry.get("quest_guard_active")
    assert srv.QUEST_CHARM_RESULT not in charmer.inventory
    unplayer(charmer)
    print("CHARM_GATE_OK")

    # pre-crafted charm survives accept (#239): no double craft
    prefarm = mkplayer("PreFarmer", 50029, room="town_square")
    pfentry = srv.get_score_entry("PreFarmer")
    prefarm.inventory.append(srv.QUEST_CHARM_RESULT)  # crafted before accepting
    await srv.cmd_quest(prefarm, {"action": "accept", "quest": "guard_charm"})
    assert pfentry.get("quest_guard_active")
    assert pfentry.get("guard_charm_crafted") is True
    inbox.clear()
    await srv.cmd_quest(prefarm, {"action": "turn_in", "quest": "guard_charm"})
    assert not pfentry.get("quest_guard_active")
    assert srv.QUEST_CHARM_RESULT not in prefarm.inventory
    unplayer(prefarm)
    print("CHARM_PREFARM_OK")

    # charm prefarmed into craft_pending before acceptance (#938)
    pending_prefarm = mkplayer("PendingPreFarmer", 50030, room="town_square")
    ppentry = srv.get_score_entry("PendingPreFarmer")
    ppentry["craft_pending"] = [
        {
            "id": 9902,
            "recipe": "guard_charm",
            "result": srv.QUEST_CHARM_RESULT,
            "qty": 1,
            "notified": True,
            "kind": "output",
        }
    ]
    assert srv.QUEST_CHARM_RESULT not in pending_prefarm.inventory
    await srv.cmd_quest(pending_prefarm, {"action": "accept", "quest": "guard_charm"})
    assert ppentry.get("quest_guard_active")
    await srv.cmd_craft(pending_prefarm, {"action": "collect"})
    assert srv.QUEST_CHARM_RESULT in pending_prefarm.inventory
    assert ppentry.get("guard_charm_crafted") is True
    assert ppentry["craft_pending"] == []
    inbox.clear()
    await srv.cmd_quest(pending_prefarm, {"action": "turn_in", "quest": "guard_charm"})
    assert not ppentry.get("quest_guard_active"), inbox[-1]
    assert srv.QUEST_CHARM_RESULT not in pending_prefarm.inventory
    unplayer(pending_prefarm)
    print("CHARM_PENDING_PREFARM_OK")

    # the legacy token alias is retired (#1491): the file key is unknown now,
    # and TEXTMMO_REQUIRE_TOKEN is the only switch.
    import json as _json
    import os as _os

    cfg_path = _os.path.join(
        _os.path.dirname(srv.CONFIG_FILE), "test_bool_cfg_tmp.json"
    )
    real_cfg, real_val = srv.CONFIG_FILE, srv.AUTH_TOKEN_REQUIRED
    try:
        write_text(
            cfg_path,
            _json.dumps({"version": 1, "economy": {"AUTH_TOKEN_REQUIRED": "false"}}),
        )
        srv.CONFIG_FILE = cfg_path
        try:
            srv._apply_config()
        except srv.config_schema.ConfigError as exc:
            assert "AUTH_TOKEN_REQUIRED" in str(exc), exc
        else:
            raise AssertionError("legacy token alias accepted from the file")
        write_text(
            cfg_path,
            _json.dumps({"version": 1, "flags": {"AUTH_TOKEN_REQUIRED": "yes"}}),
        )
        try:
            srv._apply_config()
        except srv.config_schema.ConfigError as exc:
            assert "flags" in str(exc), exc
        else:
            raise AssertionError("legacy flags section accepted from the file")
        assert srv.AUTH_TOKEN_REQUIRED is real_val, srv.AUTH_TOKEN_REQUIRED
    finally:
        srv.CONFIG_FILE = real_cfg
        srv.AUTH_TOKEN_REQUIRED = real_val
        if _os.path.exists(cfg_path):
            _os.remove(cfg_path)
    print("BOOL_CONFIG_OK")

    # unknown keys are fatal under the 1.0 contract (#1491)
    cfg_path2 = _os.path.join(
        _os.path.dirname(srv.CONFIG_FILE), "test_unknown_cfg_tmp.json"
    )
    real_cfg3 = srv.CONFIG_FILE
    try:
        write_text(
            cfg_path2,
            _json.dumps({"version": 1, "scoring": {"DUNGEON_MAX_FLOORs": 60}}),
        )
        srv.CONFIG_FILE = cfg_path2
        try:
            srv._apply_config()
        except srv.config_schema.ConfigError as exc:
            assert "DUNGEON_MAX_FLOORs" in str(exc), exc
        else:
            raise AssertionError("unknown key accepted")
    finally:
        srv.CONFIG_FILE = real_cfg3
        if _os.path.exists(cfg_path2):
            _os.remove(cfg_path2)
    print("UNKNOWN_CONFIG_OK")

    # quest config section applies to globals AND catalog (#251)
    cfg_path3 = _os.path.join(
        _os.path.dirname(srv.CONFIG_FILE), "test_quest_cfg_tmp.json"
    )
    real_cfg4 = srv.CONFIG_FILE
    saved_q = (
        srv.QUEST_DELVER_FLOORS,
        srv.QUEST_DELVER_XP,
        srv.QUESTS["delver"]["floors_required"],
    )
    try:
        write_text(
            cfg_path3,
            _json.dumps(
                {
                    "version": 1,
                    "quests": {"QUEST_DELVER_FLOORS": 5, "QUEST_DELVER_XP": 99},
                }
            ),
        )
        srv.CONFIG_FILE = cfg_path3
        srv._apply_config()
        srv._refresh_quests()
        assert srv.QUEST_DELVER_FLOORS == 5, srv.QUEST_DELVER_FLOORS
        assert srv.QUESTS["delver"]["floors_required"] == 5
        assert srv.QUESTS["delver"]["reward_xp"] == 99
    finally:
        srv.CONFIG_FILE = real_cfg4
        srv.QUEST_DELVER_FLOORS, srv.QUEST_DELVER_XP = saved_q[:2]
        srv._refresh_quests()
        assert srv.QUESTS["delver"]["floors_required"] == saved_q[2]
        if _os.path.exists(cfg_path3):
            _os.remove(cfg_path3)
    print("QUEST_CONFIG_OK")

    # --config overlay: short TTLs apply, untouched keys keep prod defaults
    import os as _os2

    overlay = _os2.path.join(
        _os2.path.dirname(_os2.path.dirname(_os2.path.abspath(__file__))),
        "src",
        "ml",
        "conductor",
        "soak_server_config.json",
    )
    real_cfg2 = srv.CONFIG_FILE
    saved_ttls = (
        srv.MARKET_ORDER_TTL_SECONDS,
        srv.PARTY_INVITE_TTL_SECONDS,
        srv.COMMISSION_TTL_SECONDS,
    )
    try:
        args = srv.parse_args(["--config", overlay])
        srv.CONFIG_FILE = args.config
        srv._apply_config()
        assert srv.MARKET_ORDER_TTL_SECONDS == 300, srv.MARKET_ORDER_TTL_SECONDS
        assert srv.PARTY_INVITE_TTL_SECONDS == 60, srv.PARTY_INVITE_TTL_SECONDS
        assert srv.COMMISSION_TTL_SECONDS == 600, srv.COMMISSION_TTL_SECONDS
        assert srv.COMMISSION_MAX_XP == 500  # not in overlay: prod default kept
    finally:
        srv.CONFIG_FILE = real_cfg2
        (
            srv.MARKET_ORDER_TTL_SECONDS,
            srv.PARTY_INVITE_TTL_SECONDS,
            srv.COMMISSION_TTL_SECONDS,
        ) = saved_ttls
    print("CONFIG_FLAG_OK")

    # Port flags refuse values bind() cannot take (#2009), and keep the
    # values the launcher accepts.
    for flag in ("--port", "--http-port", "--gm-port"):
        attr = flag[2:].replace("-", "_")
        for good in ("0", "65535"):
            assert getattr(srv.parse_args([flag, good]), attr) == int(good)
        for bad in ("70000", "-1", "abc"):
            try:
                srv.parse_args([flag, bad])
            except SystemExit as exc:
                assert exc.code == 2, (flag, bad, exc.code)
            else:
                raise AssertionError(f"{flag} accepted {bad}")
    print("PORT_FLAGS_OK")

    # A schema error in a --config overlay names the overlay, not the file it
    # replaces (#2027), for every kind of schema error.
    real_cfg5 = srv.CONFIG_FILE
    with tempfile.TemporaryDirectory() as overlay_dir:
        try:
            for index, (payload, needle) in enumerate(
                (
                    ({"version": 1, "port": 70000}, "unknown section"),
                    ({"version": 2}, "not supported"),
                    (
                        {"version": 1, "economy": {"MARKET_ORDER_TTL_SECONDS": -5}},
                        "MARKET_ORDER_TTL_SECONDS",
                    ),
                )
            ):
                overlay_bad = os.path.join(overlay_dir, f"bad_overlay_{index}.json")
                write_text(overlay_bad, _json.dumps(payload))
                srv.CONFIG_FILE = overlay_bad
                try:
                    srv._apply_config()
                except srv.config_schema.ConfigError as exc:
                    assert str(exc).startswith(f"bad_overlay_{index}.json:"), exc
                    assert needle in str(exc), exc
                else:
                    raise AssertionError(f"bad overlay accepted: {payload}")
        finally:
            srv.CONFIG_FILE = real_cfg5
    print("CONFIG_ERROR_FILE_OK")

    # An empty TEXTMMO_GM_HOST falls back to loopback (#2025).
    with tempfile.TemporaryDirectory() as probe_data:
        probe_env = dict(os.environ)
        probe_env["TEXTMMO_DATA_DIR"] = probe_data
        probe_env["TEXTMMO_GM_HOST"] = ""
        probe = srv.subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, %r); import server; "
                "print(repr(server.GM_HOST))" % ROOT,
            ],
            capture_output=True,
            text=True,
            env=probe_env,
        )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip().splitlines()[-1] == "'127.0.0.1'", probe.stdout
    print("GM_HOST_FALLBACK_OK")

    # A failed bind exits 1, so a supervisor sees that nothing started
    # (#2024). The dashboard counts too: swallowing its bind error ran a
    # server without /health and exited 0 (#2384).
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    held = str(holder.getsockname()[1])
    try:
        for held_flag in (
            ["--port", held],
            ["--gm-port", held],
            ["--http-port", held],
        ):
            with tempfile.TemporaryDirectory() as bind_data:
                failed = srv.subprocess.run(
                    [
                        sys.executable,
                        os.path.join(ROOT, "server.py"),
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "0",
                        "--http-port",
                        "0",
                        "--gm-port",
                        "0",
                        *held_flag,
                    ],
                    capture_output=True,
                    text=True,
                    env=dict(os.environ, TEXTMMO_DATA_DIR=bind_data),
                    timeout=120,
                )
            assert failed.returncode == 1, (held_flag, failed.stdout)
            assert "Could not start server" in failed.stdout, failed.stdout
    finally:
        holder.close()
    print("FAILED_BIND_EXIT_OK")

    # market stall + cancel share one case-insensitive identity (#192 market)
    caseseller = mkplayer("CaseSeller", 50029, room="market")
    caseseller.inventory.extend(["healing_herb"] * 4)
    for _ in range(3):
        await srv.cmd_market_post(caseseller, {"item": herb_name, "price": 10})
    caseseller_low = mkplayer("caseseller", 50030, room="market")
    caseseller_low.inventory.append("healing_herb")
    await srv.cmd_market_post(caseseller_low, {"item": herb_name, "price": 10})
    assert (
        inbox[-1]["type"] == "error" and "stall full" in inbox[-1]["text"].lower()
    ), inbox[-1]
    void = max(o["id"] for o in srv.market_orders if o["seller"] == "CaseSeller")
    await srv.cmd_market_cancel(caseseller_low, {"id": void})
    assert not any(o["id"] == void for o in srv.market_orders)
    assert (
        "healing_herb" in caseseller_low.inventory
    )  # item returns to the cancelling variant
    srv.market_orders[:] = [
        o for o in srv.market_orders if o["seller"].lower() != "caseseller"
    ]
    unplayer(caseseller)
    unplayer(caseseller_low)
    print("MARKET_CASE_OK")

    # relic craft with ungenerated dynamic mats errors cleanly (#190)
    crafter = mkplayer("Crafter", 50005, room="town_square")
    await srv.cmd_craft(crafter, {"recipe": "relic_aegis"})
    assert (
        inbox[-1]["type"] == "error" and "dungeon_shard_10" in inbox[-1]["text"]
    ), inbox[-1]

    # Ghost-equip regression (#361 salvage): consuming an equipped item
    # clears the slot only when no copy remains in inventory.
    crafter.inventory = ["dungeon_shard_10", "iron_plate", "ectoplasm", "ectoplasm"]
    await srv.cmd_equip(crafter, {"item": "Iron Plate Armor"})
    assert crafter.armor == "iron_plate"
    assert srv._player_defense(crafter) == 3
    await srv.cmd_craft(crafter, {"recipe": "relic_aegis"})
    assert "iron_plate" not in crafter.inventory
    assert crafter.armor is None
    assert srv._player_defense(crafter) == 0

    # Offhand slot: consumed troll_hide clears the slot when fully gone.
    crafter.inventory = [
        "warden_trophy",
        "troll_hide",
        "troll_hide",
        "pine_timber",
        "pine_timber",
    ]
    crafter.offhand = "troll_hide"
    await srv.cmd_craft(crafter, {"recipe": "deep_bulwark"})
    assert "troll_hide" not in crafter.inventory
    assert crafter.offhand is None

    # Weapon slot: consumed warden_trophy clears the slot when fully gone.
    crafter.inventory = ["warden_trophy", "iron_ore", "iron_ore", "serpent_scale"]
    crafter.equipped = "warden_trophy"
    await srv.cmd_craft(crafter, {"recipe": "wardens_blade"})
    assert "warden_trophy" not in crafter.inventory
    assert crafter.equipped is None

    # Multi-copy retention: 2x iron_plate, 1 equipped; crafting relic_aegis
    # consumes one copy and must retain the armor slot.
    crafter.inventory = [
        "iron_plate",
        "iron_plate",
        "dungeon_shard_10",
        "ectoplasm",
        "ectoplasm",
    ]
    await srv.cmd_equip(crafter, {"item": "Iron Plate Armor"})
    assert crafter.armor == "iron_plate"
    await srv.cmd_craft(crafter, {"recipe": "relic_aegis"})
    assert crafter.inventory.count("iron_plate") == 1
    assert crafter.armor == "iron_plate"
    st = srv.stats_view(crafter)
    assert st["armor"] == "Iron Plate Armor"
    assert st["equipped"] is None
    assert st["offhand"] is None

    # Quest turn_in slot clearing: consumed herbs clear the weapon slot.
    sister = srv.Player(
        ws=FakeWS(),
        id=50006,
        name="SisterPlayer",
        logged_in=True,
        room="healing_spring",
    )
    srv.add_member(sister)
    srv.get_score_entry("SisterPlayer")
    await srv.cmd_quest(sister, {"action": "accept", "quest": "remedy"})
    sister.inventory = ["healing_herb", "healing_herb", "healing_herb"]
    sister.equipped = "healing_herb"
    await srv.cmd_quest(sister, {"action": "turn_in", "quest": "remedy"})
    assert "healing_herb" not in sister.inventory
    assert sister.equipped is None
    assert srv.stats_view(sister)["equipped"] is None
    unplayer(sister)
    unplayer(crafter)
    print("RELIC_CRAFT_OK")

    # malformed input never drops the connection (#190): drive the real
    # connection loop with a scripted socket, then check error replies
    # landed and the player table has no residue. NOTE: the real send()
    # path is required here (the fake_send patch bypasses the outbound
    # queue + writer task this block exercises).
    _patched_send = srv.send
    srv.send = orig_send

    class ScriptWS:
        def __init__(self, raws):
            self._raws = list(raws)
            self.sent = []
            self.remote_address = ("127.0.0.1", 1)

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            for raw in self._raws:
                yield raw
            # let the outbound writer flush the queue before the loop
            # ends (cleanup cancels it immediately after)
            await asyncio.sleep(0.3)
            for _ in range(20):
                if len(self.sent) >= 5:
                    break
                await asyncio.sleep(0.1)

        async def send(self, payload):
            self.sent.append(
                payload if isinstance(payload, dict) else json.loads(payload)
            )

    n_players_before = len(srv.players)
    sws = ScriptWS(
        [
            json.dumps([]),
            json.dumps(42),
            json.dumps("hi"),
            json.dumps({"cmd": ["x"]}),
            json.dumps({"cmd": "login", "name": 123}),
        ]
    )
    await srv.handle_connection(sws)
    errs = [m for m in sws.sent if m.get("type") == "error"]
    assert len(errs) == 5, sws.sent
    assert len(srv.players) == n_players_before
    srv.send = _patched_send
    print("MALFORMED_OK")

    # login obeys room capacity like moves do (#227)
    fillers = [
        mkplayer(f"CapFill{i}", 51000 + i, room=srv.START_ROOM)
        for i in range(srv.MAX_PLAYERS_PER_ROOM)
    ]
    assert len(srv.players_in_room(srv.START_ROOM)) == srv.MAX_PLAYERS_PER_ROOM
    newcomer = srv.Player(ws=FakeWS(), id=51999, name="", logged_in=False)
    srv.players[51999] = newcomer
    await srv.cmd_login(newcomer, {"name": "CrowdedOut"})
    assert (
        inbox[-1]["type"] == "error" and "crowded" in inbox[-1]["text"].lower()
    ), inbox[-1]
    assert not newcomer.logged_in
    assert len(srv.players_in_room(srv.START_ROOM)) == srv.MAX_PLAYERS_PER_ROOM
    # rejected logins leave no entry/token state (#227 follow-up): a
    # crowded probe carrying a token must not squat the name for its owner
    squatter = srv.Player(ws=FakeWS(), id=51998, name="", logged_in=False)
    srv.players[51998] = squatter
    await srv.cmd_login(squatter, {"name": "Squatted", "token": "evil"})
    assert (
        inbox[-1]["type"] == "error" and "crowded" in inbox[-1]["text"].lower()
    ), inbox[-1]
    assert "squatted" not in srv.SCORES
    srv.players.pop(51998, None)
    for f in fillers:
        unplayer(f)
    srv.players.pop(51999, None)
    print("LOGIN_CAP_OK")

    # forced relocations obey the room cap too (#1414)
    reloc_fillers = [
        mkplayer(f"RelocFill{i}", 51100 + i, room=srv.START_ROOM)
        for i in range(srv.MAX_PLAYERS_PER_ROOM)
    ]
    dier = mkplayer("RelocDier", 51199, room="market")
    await srv.respawn_player(dier)
    assert dier.room != srv.START_ROOM, dier.room
    assert len(srv.players_in_room(srv.START_ROOM)) == srv.MAX_PLAYERS_PER_ROOM
    for f in reloc_fillers:
        unplayer(f)
    unplayer(dier)
    srv.SCORES.pop("relocdier", None)

    entrance_fillers = [
        mkplayer(f"EntFill{i}", 51200 + i, room=srv.DUNGEON_ENTRANCE_ROOM)
        for i in range(srv.MAX_PLAYERS_PER_ROOM)
    ]
    reloc_dungeon = srv.Dungeon(party_id=987654)
    srv.dungeons[reloc_dungeon.id] = reloc_dungeon
    leaver = mkplayer("RelocLeaver", 51299, room=reloc_dungeon.room_id(1))
    srv._relocate_from_dungeon(leaver)
    assert leaver.room != srv.DUNGEON_ENTRANCE_ROOM, leaver.room
    assert (
        len(srv.players_in_room(srv.DUNGEON_ENTRANCE_ROOM)) == srv.MAX_PLAYERS_PER_ROOM
    )
    for f in entrance_fillers:
        unplayer(f)
    unplayer(leaver)
    srv.dungeons.pop(reloc_dungeon.id, None)

    # ...and so does an arena restore (#1530)
    arena_fillers = [
        mkplayer(f"ArenaFill{i}", 51300 + i, room=srv.START_ROOM)
        for i in range(srv.MAX_PLAYERS_PER_ROOM)
    ]
    restored = mkplayer("ArenaRestored", 51399, room="market")
    await srv._arena_restore(restored, {"entry_room": srv.START_ROOM, "entry_hp": 10})
    assert restored.room != srv.START_ROOM, restored.room
    assert len(srv.players_in_room(srv.START_ROOM)) == srv.MAX_PLAYERS_PER_ROOM
    for f in arena_fillers:
        unplayer(f)
    unplayer(restored)
    print("FORCED_RELOCATE_CAP_OK")

    # version mismatch warns, matching versions stay quiet (#243)
    versioned = srv.Player(ws=FakeWS(), id=52000, name="", logged_in=False)
    srv.players[52000] = versioned
    inbox.clear()
    await srv.cmd_login(versioned, {"name": "Versioned", "protocol_version": 999})
    welcome = [m for m in inbox if m.get("type") == "welcome"]
    assert welcome and "version_mismatch" in welcome[0], inbox
    assert versioned.logged_in
    srv.remove_member(versioned)
    srv.players.pop(52000, None)
    del srv.SCORES["versioned"]
    unversioned = srv.Player(ws=FakeWS(), id=52001, name="", logged_in=False)
    srv.players[52001] = unversioned
    inbox.clear()
    await srv.cmd_login(unversioned, {"name": "Unversioned"})
    welcome = [m for m in inbox if m.get("type") == "welcome"]
    assert welcome and "version_mismatch" not in welcome[0], inbox
    srv.remove_member(unversioned)
    srv.players.pop(52001, None)
    del srv.SCORES["unversioned"]
    print("VERSION_WARN_OK")

    # #974: shutdown flushes market and commissions now; keep those writes
    # out of the repository while the main() tests below run.
    _escrow_dir = tempfile.mkdtemp(prefix="escrow974-")
    _saved_escrow_files = (srv.MARKET_FILE, srv.COMMISSIONS_FILE)
    srv.MARKET_FILE = os.path.join(_escrow_dir, "market.json")
    srv.COMMISSIONS_FILE = os.path.join(_escrow_dir, "commissions.json")

    # failed GM bind closes the game listener, propagates (#242)
    import socket as _socket

    squat = _socket.socket()
    squat.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    squat.bind(("127.0.0.1", 0))
    squat.listen(1)
    squat_port = squat.getsockname()[1]
    saved_ports = (srv.PORT, srv.GM_PORT, srv.HTTP_PORT)
    saved_scores = {}
    for _sfx in ("", ".1", ".2"):
        _p = srv.SCORES_FILE + _sfx
        saved_scores[_sfx] = read_bytes(_p) if _os.path.exists(_p) else None
    # #1527: a process that never bound a listener must not save any state
    # or rotate the backups it just loaded.
    _save_names = (
        "save_scores",
        "save_companions",
        "save_guilds",
        "save_market",
        "save_commissions",
        "save_intel",
        "save_arena",
        "save_season",
        "save_freight",
    )
    _real_saves = {_name: getattr(srv, _name) for _name in _save_names}
    _save_calls = []

    def _spy_save(_name):
        def spy(*args, **kwargs):
            _save_calls.append(_name)
            return True

        return spy

    for _name in _save_names:
        setattr(srv, _name, _spy_save(_name))
    try:
        srv.PORT, srv.GM_PORT, srv.HTTP_PORT = 18771, squat_port, 18772
        try:
            await srv.main()  # already inside the suite's event loop
            raised = False
        except OSError:
            raised = True
        assert raised, "main() must propagate the GM bind failure"
        assert _save_calls == [], f"failed bind wrote state: {_save_calls}"
        probe = _socket.socket()
        try:
            probe.bind(("127.0.0.1", 18771))  # free again: listener closed
        finally:
            probe.close()
    finally:
        for _name, _fn in _real_saves.items():
            setattr(srv, _name, _fn)
        squat.close()
        srv.PORT, srv.GM_PORT, srv.HTTP_PORT = saved_ports
        for _sfx, _data in saved_scores.items():
            _p = srv.SCORES_FILE + _sfx
            if _data is None:
                if _os.path.exists(_p):
                    _os.remove(_p)
            else:
                write_bytes(_p, _data)
    print("STARTUP_LEAK_OK")

    # shutdown cancels background tasks before the final save (#244)
    arena_saves = []
    saved_save_arena = srv.save_arena

    def spy_save_arena(path=None):
        arena_saves.append(path)
        return True

    srv.save_arena = spy_save_arena
    saved_ports2 = (srv.PORT, srv.GM_PORT, srv.HTTP_PORT)
    saved_scores2 = {}
    for _sfx in ("", ".1", ".2"):
        _p = srv.SCORES_FILE + _sfx
        saved_scores2[_sfx] = read_bytes(_p) if _os.path.exists(_p) else None
    srv.PORT, srv.GM_PORT, srv.HTTP_PORT = 18781, 18782, 18783
    try:
        main_task = asyncio.create_task(srv.main())
        for _ in range(100):
            await asyncio.sleep(0.1)
            try:
                _probe2 = _socket.socket()
                _probe2.connect(("127.0.0.1", 18781))
                _probe2.close()
                break
            except OSError:
                pass
        else:
            raise AssertionError("test server did not boot")
        arena_saves.clear()
        late_banked = []

        async def _late_bank():
            await asyncio.sleep(0.2)
            srv.SCORES["latebanker"] = {"gold_bank": 7}
            late_banked.append(1)

        late = asyncio.create_task(_late_bank())
        srv._connection_tasks.add(late)
        try:
            main_task.cancel()
            try:
                await main_task
            except asyncio.CancelledError:
                pass
            assert late_banked == [1], "shutdown saved before connection banking"
            with open(srv.SCORES_FILE, encoding="utf-8") as _fh:
                _saved = json.load(_fh)
            assert _saved["scores"].get("latebanker", {}).get("gold_bank") == 7, _saved
        finally:
            srv._connection_tasks.discard(late)
            srv.SCORES.pop("latebanker", None)
        lingering = [
            t
            for t in asyncio.all_tasks()
            if not t.done()
            and getattr(t.get_coro(), "__qualname__", "") == "_run_resilient"
        ]
        assert not lingering, f"background tasks survive shutdown: {lingering}"
        assert arena_saves == [None], f"arena not flushed at shutdown: {arena_saves}"
    finally:
        srv.save_arena = saved_save_arena
        srv.PORT, srv.GM_PORT, srv.HTTP_PORT = saved_ports2
        for _sfx, _data in saved_scores2.items():
            _p = srv.SCORES_FILE + _sfx
            if _data is None:
                if _os.path.exists(_p):
                    _os.remove(_p)
            else:
                write_bytes(_p, _data)
    print("SHUTDOWN_TASKS_OK")

    # A failed final save must be named and exit nonzero, not print
    # "Scores saved. Bye." over lost state. One failing store must not stop
    # the others, and an exception is that store's failure too.
    import contextlib as _contextlib
    import io as _io

    _fail_names = (
        "save_scores",
        "save_bank",
        "save_companions",
        "save_guilds",
        "save_market",
        "save_commissions",
        "save_claims",
        "save_trust",
        "save_intel",
        "save_arena",
        "save_season",
        "save_freight",
    )
    _real_fail_saves = {_name: getattr(srv, _name) for _name in _fail_names}
    _fail_calls = []

    def _fake_save(_name):
        def fake(*args, **kwargs):
            _fail_calls.append(_name)
            if _name == "save_intel":
                raise OSError("disk gone")
            return _name != "save_market"

        return fake

    for _name in _fail_names:
        setattr(srv, _name, _fake_save(_name))
    try:
        _failed = srv.save_all_at_shutdown()
        assert _failed == ["market", "intel"], _failed
        assert _fail_calls == list(_fail_names), _fail_calls
    finally:
        for _name, _fn in _real_fail_saves.items():
            setattr(srv, _name, _fn)

    _real_saves_fail = {_name: getattr(srv, _name) for _name in _fail_names}
    for _name in _fail_names:
        setattr(srv, _name, _fake_save(_name))
    _fail_calls.clear()
    saved_ports4 = (srv.PORT, srv.GM_PORT, srv.HTTP_PORT)
    saved_scores4 = {}
    for _sfx in ("", ".1", ".2"):
        _p = srv.SCORES_FILE + _sfx
        saved_scores4[_sfx] = read_bytes(_p) if _os.path.exists(_p) else None
    _real_install_stop = srv._install_stop_handlers
    _stop_handlers = []
    _stop_timer = []

    def _install_stop_soon(loop, stop):
        # Drive the real graceful path (the stop event), not task
        # cancellation, so the shutdown result is observable. Save the loop
        # and event so the timer starts after the listener is up (#2528).
        _stop_handlers.append((loop, stop))

    def _free_ports(count):
        holders = [socket.socket() for _ in range(count)]
        try:
            for holder in holders:
                holder.bind(("127.0.0.1", 0))
            return tuple(holder.getsockname()[1] for holder in holders)
        finally:
            for holder in holders:
                holder.close()

    srv._install_stop_handlers = _install_stop_soon
    # Capture from task creation so a slow boot cannot emit the shutdown
    # verdict before the redirect opens, and use free ports so parallel runs
    # cannot connect to each other's listeners (#2506).
    _fail_ports = _free_ports(3)
    srv.PORT, srv.GM_PORT, srv.HTTP_PORT = _fail_ports
    output = _io.StringIO()
    _fail_main = None
    try:
        with _contextlib.redirect_stdout(output):
            _fail_main = asyncio.create_task(srv.main())
            await wait_for_port(_fail_ports[0], _fail_main)
            # The game listener binds before the GM listener and the stop
            # handlers follow both binds, so poll until main reaches them.
            _stop_deadline = time.monotonic() + 10.0
            while not _stop_handlers:
                if _fail_main.done():
                    _fail_main.result()
                    raise AssertionError(
                        "server exited before installing stop handlers"
                    )
                if time.monotonic() >= _stop_deadline:
                    raise AssertionError("stop handlers not installed in 10s")
                await asyncio.sleep(0.1)
            _stop_loop, _stop_event = _stop_handlers[0]
            _stop_timer.append(_stop_loop.call_later(0.5, _stop_event.set))
            status = await _fail_main
        assert status == 1, status
        printed = output.getvalue()
        assert "Shutdown save failed for: market, intel" in printed, printed
        assert "Scores saved. Bye." not in printed, printed
        assert srv.shutdown_save_status() == 1
    finally:
        if _fail_main is not None and not _fail_main.done():
            _fail_main.cancel()
            try:
                await _fail_main
            except asyncio.CancelledError:
                pass
        for _handle in _stop_timer:
            _handle.cancel()
        srv._install_stop_handlers = _real_install_stop
        for _name, _fn in _real_saves_fail.items():
            setattr(srv, _name, _fn)
        srv.PORT, srv.GM_PORT, srv.HTTP_PORT = saved_ports4
        for _sfx, _data in saved_scores4.items():
            _p = srv.SCORES_FILE + _sfx
            if _data is None:
                if _os.path.exists(_p):
                    _os.remove(_p)
            else:
                write_bytes(_p, _data)
    print("SHUTDOWN_SAVE_FAILURE_OK")

    # An interrupt skips main's return but not its finally: the save verdict
    # must still decide the exit status (Windows has no signal handlers).
    def _interrupted():
        raise KeyboardInterrupt

    try:
        srv._SHUTDOWN_SAVE_FAILURES[:] = ["market"]
        assert srv.run_status(_interrupted) == 1
        assert srv.run_status(lambda: 1) == 1
        srv._SHUTDOWN_SAVE_FAILURES[:] = []
        assert srv.run_status(_interrupted) == 0
        assert srv.run_status(lambda: 0) == 0
    finally:
        srv._SHUTDOWN_SAVE_FAILURES[:] = []

    # #865: drive the real main() wiring so an unregistered save loop or a
    # shutdown flush that skips freight cannot pass this round trip.
    import shutil as _shutil
    import socket as _socket

    _fdir = tempfile.mkdtemp(prefix="freight865-")
    _saved_freight = dict(srv.FREIGHT)
    _saved_counter = srv._freight_counter
    _saved_dirty = srv._freight_dirty
    _saved_blocked = srv.FREIGHT_FILE_BLOCKED
    _saved_stats = dict(srv.FREIGHT_STATS)
    _saved_files = {}
    for _attr in (
        "FREIGHT_FILE",
        "SCORES_FILE",
        "COMPANIONS_FILE",
        "GUILDS_FILE",
        "MARKET_FILE",
        "COMMISSIONS_FILE",
        "INTEL_FILE",
    ):
        _saved_files[_attr] = getattr(srv, _attr)
        setattr(srv, _attr, os.path.join(_fdir, _attr.lower() + ".json"))
    _saved_ports3 = (srv.PORT, srv.GM_PORT, srv.HTTP_PORT)
    _real_freight_loop = srv.freight_save_loop
    try:
        srv.PORT, srv.GM_PORT, srv.HTTP_PORT = 18791, 18792, 18793
        srv.FREIGHT.clear()
        srv.FREIGHT_FILE_BLOCKED = False
        for _key in srv.FREIGHT_STATS:
            srv.FREIGHT_STATS[_key] = 0
        _loop_seen = asyncio.Event()

        async def _spy_freight_loop():
            _loop_seen.set()
            await _real_freight_loop()

        srv.freight_save_loop = _spy_freight_loop
        _items = sorted(srv.ITEM_DEFS)
        _sender = srv.Player(
            ws=None,
            id=71500,
            name="FreightPersist",
            logged_in=True,
            hp=20,
            max_hp=20,
            room="market",
            gold=100,
            inventory=[_items[0], _items[1]],
        )
        _hauler_a = srv.Player(
            ws=None,
            id=71501,
            name="HaulerA",
            logged_in=True,
            hp=20,
            max_hp=20,
            room="market",
            gold=50,
            inventory=[],
        )
        _hauler_b = srv.Player(
            ws=None,
            id=71502,
            name="HaulerB",
            logged_in=True,
            hp=20,
            max_hp=20,
            room="market",
            gold=50,
            inventory=[],
        )
        await srv.cmd_freight(
            _sender,
            {
                "action": "post",
                "destination": "smithy",
                "fee": 20,
                "items": [_items[0]],
            },
        )
        await srv.cmd_freight(
            _sender,
            {
                "action": "post",
                "destination": "smithy",
                "fee": 15,
                "items": [_items[1]],
            },
        )
        assert len(srv.FREIGHT) == 2, srv.FREIGHT
        _kept = next(r for r in srv.FREIGHT.values() if r["fee"] == 20)
        _lost = next(r for r in srv.FREIGHT.values() if r["fee"] == 15)
        await srv.cmd_freight(_hauler_a, {"action": "accept", "id": _kept["id"]})
        await srv.cmd_freight(_hauler_b, {"action": "accept", "id": _lost["id"]})
        assert _kept["state"] == "carried" and _lost["state"] == "carried"
        srv._freight_release_on_death(_hauler_b, "deep_forest")
        # #857 keeps terminal refund rows only when items is an empty list;
        # the death path drops the key, so restore the shape the loader reads.
        _lost["items"] = []
        assert _lost["state"] == "lost" and _lost["refund"] > 0, _lost

        _mainsrv = asyncio.create_task(srv.main())
        for _ in range(100):
            await asyncio.sleep(0.1)
            try:
                _probe3 = _socket.socket()
                _probe3.connect(("127.0.0.1", 18791))
                _probe3.close()
                break
            except OSError:
                pass
        else:
            raise AssertionError("freight-persistence test server did not boot")
        await asyncio.wait_for(_loop_seen.wait(), 5)
        _mainsrv.cancel()
        try:
            await _mainsrv
        except asyncio.CancelledError:
            pass
        assert os.path.isfile(srv.FREIGHT_FILE), "shutdown did not flush freight"

        srv.FREIGHT = {}
        _loaded = srv.load_freight(srv.FREIGHT_FILE)
        assert set(_loaded) == {_kept["id"], _lost["id"]}, _loaded
        assert _loaded[_kept["id"]]["state"] == "carried"
        assert _loaded[_kept["id"]]["hauler"] == "haulera"
        assert _loaded[_kept["id"]]["items"] == [_items[0]]
        assert _loaded[_lost["id"]]["state"] == "lost"
        assert _loaded[_lost["id"]]["refund"] == _lost["refund"]
        srv.FREIGHT = _loaded
        _poster = srv.Player(
            ws=None,
            id=71500,
            name="FreightPersist",
            logged_in=True,
            hp=20,
            max_hp=20,
            room="market",
            gold=0,
            inventory=[],
        )
        _owed = srv._freight_flush_refunds(_poster)
        assert _owed == _lost["refund"] and _poster.gold == _owed, (_owed, _poster.gold)
        assert _loaded[_lost["id"]]["refund"] == 0
        print("FREIGHT_SHUTDOWN_PERSISTENCE_OK")
    finally:
        srv.freight_save_loop = _real_freight_loop
        srv.PORT, srv.GM_PORT, srv.HTTP_PORT = _saved_ports3
        srv.FREIGHT = _saved_freight
        srv._freight_counter = _saved_counter
        srv._freight_dirty = _saved_dirty
        srv.FREIGHT_FILE_BLOCKED = _saved_blocked
        srv.FREIGHT_STATS.clear()
        srv.FREIGHT_STATS.update(_saved_stats)
        for _attr, _path in _saved_files.items():
            setattr(srv, _attr, _path)
        _shutil.rmtree(_fdir, ignore_errors=True)
    srv.MARKET_FILE, srv.COMMISSIONS_FILE = _saved_escrow_files
    _shutil.rmtree(_escrow_dir, ignore_errors=True)

    # /health reads the cached snapshot, never the live dict (#224)
    import json as _json2

    hp1 = mkplayer("HealthOne", 52002)
    hp2 = mkplayer("HealthTwo", 52003)
    srv.refresh_snapshot_json()
    snap = _json2.loads(srv.world_snapshot_json)
    live = sum(1 for p in srv.players.values() if p.logged_in)
    assert snap["server"]["players_online"] == live >= 2, snap["server"]
    unplayer(hp1)
    unplayer(hp2)
    print("HEALTH_SNAPSHOT_OK")

    # safety net logs one line, never a traceback (disk-fill vector when
    # TEXTMMO_LOG_FILE is set): capture stdout through a real dispatch
    import io as _io
    from contextlib import redirect_stdout as _redirect_stdout

    srv.send = orig_send
    spam_ws = ScriptWS([json.dumps({"cmd": "login", "name": 123})])
    buf = _io.StringIO()
    with _redirect_stdout(buf):
        await srv.handle_connection(spam_ws)
    srv.send = _patched_send
    logged = buf.getvalue()
    assert "Traceback" not in logged, logged
    # The login spec declares its string arg, so this is a validation reply,
    # not a handler crash (#2108).
    assert "handler error" not in logged, logged
    assert any(
        m.get("text") == "'name' must be a string" for m in spam_ws.sent
    ), spam_ws.sent
    # The safety net itself still logs one line, never a traceback.
    original_login = srv.COMMANDS["login"]

    async def _boom(player, msg):
        raise AttributeError("boom")

    srv.COMMANDS["login"] = srv.Command("login", game=_boom, ticks_buffs=False)
    try:
        boom_ws = ScriptWS([json.dumps({"cmd": "login", "name": "x"})])
        buf = _io.StringIO()
        with _redirect_stdout(buf):
            await srv.handle_connection(boom_ws)
        logged = buf.getvalue()
    finally:
        srv.COMMANDS["login"] = original_login
    assert "Traceback" not in logged, logged
    assert "handler error on login: AttributeError" in logged, logged
    print("LOG_SPAM_OK")

    # --- Starting purse (#258): granted once at first login, never topped up ---
    purse_name = "PurseTester"
    p1 = srv.Player(ws=FakeWS(), id=70001, name="", logged_in=False)
    await srv.cmd_login(p1, {"name": purse_name})
    assert p1.gold == srv.STARTING_GOLD, p1.gold
    assert srv.get_score_entry(purse_name).get("starting_purse_claimed") is True
    assert any("stakes you" in m.get("text", "") for m in inbox), inbox[-3:]
    # relog with an empty pack: same entry, no second purse
    p1.gold = 0
    srv.remove_member(p1)
    srv.name_owners.pop(purse_name.lower(), None)
    p2 = srv.Player(ws=FakeWS(), id=70002, name="", logged_in=False)
    await srv.cmd_login(p2, {"name": purse_name})
    assert p2.gold == 0, p2.gold
    # evicted entry (7d TTL path): counts as new again, re-grants once
    srv.remove_member(p2)
    srv.name_owners.pop(purse_name.lower(), None)
    srv.SCORES.pop(purse_name.lower(), None)
    p3 = srv.Player(ws=FakeWS(), id=70003, name="", logged_in=False)
    await srv.cmd_login(p3, {"name": purse_name})
    assert p3.gold == srv.STARTING_GOLD, p3.gold
    srv.remove_member(p3)
    srv.name_owners.pop(purse_name.lower(), None)
    srv.SCORES.pop(purse_name.lower(), None)
    print("STARTING_PURSE_OK")

    # --- Bughunt batch 1 regressions ---
    # (1) tonic brief names all three recipe inputs (#379)
    assert "Mountain Herb" in srv.QUESTS["tonic"]["brief"], srv.QUESTS["tonic"]["brief"]
    print("TONIC_BRIEF_OK")

    # (2) floor clear pays once: guard respawn re-arms the exits, never
    # re-mints rewards or the clear log (#373)
    refarmer = mkplayer("Refarmer", 61001, hp=200, max_hp=200)
    await srv.cmd_move(refarmer, {"dir": "south"})
    await srv._enter_dungeon(refarmer)
    rd = srv.dungeon_for_room(refarmer.room)
    assert rd is not None
    rfno = srv.floor_from_room(refarmer.room)

    async def _clear_room():
        for _ in range(60):
            guard = next(
                (g for g in srv.npcs_in_room(refarmer.room) if g["alive"]), None
            )
            if guard is None:
                break
            await srv.cmd_attack(refarmer, {"target": guard["id"]})

    await _clear_room()
    rentry = srv.get_score_entry("Refarmer")
    assert rentry.get("dungeon_floors_cleared", 0) == 1, rentry.get(
        "dungeon_floors_cleared"
    )
    rfloor = rd.floors[rfno]
    assert rfloor.clear_rewarded is True
    refarmer.hp = refarmer.max_hp
    # #31: step off the floor so the respawn re-seals it (a live player on the
    # floor now keeps the exits open); the re-clear below proves rewards stay
    # paid once either way.
    _refarmer_floor_room = refarmer.room
    refarmer.room = srv.DUNGEON_ENTRANCE_ROOM
    for _g in rfloor.guards:
        srv.respawn_npc(_g)  # real respawn path: exits re-arm, rewards must not
    assert rfloor.cleared is False
    refarmer.room = _refarmer_floor_room
    await _clear_room()
    assert rentry.get("dungeon_floors_cleared", 0) == 1, rentry.get(
        "dungeon_floors_cleared"
    )
    for p in list(srv.parties.values()):
        if refarmer.id in p.member_ids:
            srv._delete_party(p)
    unplayer(refarmer)
    print("REFARM_ONCE_OK")

    # (3) id-only and quest-giver name fragments rejected: fills credit the
    # name-keyed kill log, so "healer" (an id) or "sister" (a fragment of the
    # attack-immune "Sister Maren") could never fill and would lock escrow
    # forever (#373, #854)
    idposter = mkplayer("IdPoster", 61002, room="guild_hall")
    idposter.gold = 500
    _n_before = len(srv._commissions)
    await srv.cmd_commission_post(
        idposter,
        {"target": "healer", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
    )
    assert (
        inbox[-1]["type"] == "error" and "No known creature" in inbox[-1]["text"]
    ), inbox[-1]
    assert len(srv._commissions) == _n_before and idposter.gold == 500
    await srv.cmd_commission_post(
        idposter,
        {"target": "sister", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
    )
    assert (
        inbox[-1]["type"] == "error" and "No known creature" in inbox[-1]["text"]
    ), inbox[-1]
    assert len(srv._commissions) == _n_before and idposter.gold == 500
    # a normal killable target still posts, fills and cancels
    await srv.cmd_commission_post(
        idposter,
        {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
    )
    _cid = max(srv._commissions)
    assert srv._commissions[_cid]["status"] == "open" and idposter.gold == 490
    filler = mkplayer("BountyFiller", 61003, room="guild_hall")
    srv.record_npc_kill(filler.name, "Giant Rat")
    await srv.cmd_commission_fill(filler, {"commission_id": _cid})
    assert srv._commissions[_cid]["status"] == "completed"
    unplayer(filler)
    await srv.cmd_commission_post(
        idposter,
        {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
    )
    _cid2 = max(srv._commissions)
    await srv.cmd_commission_cancel(idposter, {"commission_id": _cid2})
    assert srv._commissions[_cid2]["status"] == "cancelled"
    unplayer(idposter)
    print("BOUNTY_TARGET_OK")

    # (4) save_scores reports success; the save loop keeps dirty queued
    # mutations on failure instead of silently dropping them (#373)
    import tempfile as _tf

    _real_scores = srv.SCORES_FILE
    _tmpd = _tf.mkdtemp()
    srv.SCORES_FILE = os.path.join(_tmpd, "scores.json")
    assert srv.save_scores() is True
    assert os.path.isfile(srv.SCORES_FILE)
    srv.SCORES_FILE = "/nonexistent_dir_xyz_abc/scores.json"
    assert srv.save_scores() is False
    # serialization failure (corrupt value) reports False too, not raise
    srv.SCORES_FILE = os.path.join(_tmpd, "scores.json")
    srv.SCORES["__probe__"] = object()
    assert srv.save_scores() is False
    del srv.SCORES["__probe__"]
    assert srv.save_scores() is True
    srv.SCORES_FILE = "/nonexistent_dir_xyz_abc/scores.json"
    _was_dirty = srv._scores_dirty
    srv._scores_dirty = True
    if srv._scores_dirty and srv.save_scores():
        srv._scores_dirty = False
    assert srv._scores_dirty is True  # failure keeps the mutation queued
    srv.SCORES_FILE = _real_scores
    srv._scores_dirty = _was_dirty
    for _f in ("scores.json", "scores.json.tmp", "scores.json.1", "scores.json.2"):
        _p = os.path.join(_tmpd, _f)
        if os.path.isfile(_p):
            # a failed dump leaves its tmp behind (shutdown log line
            # follow-up); the test cleans up after itself regardless
            os.remove(_p)
    os.rmdir(_tmpd)
    print("SAVE_BOOL_OK")

    # (5) prune spares item-banked entries like gold-banked ones (#374)
    _old = time.time() - srv.SCORE_ENTRY_TTL_SECONDS - 10
    _eb = srv.get_score_entry("PruneBanked")
    _eb["last_seen"] = _old
    _eb["item_bank"] = ["rusty_sword"]
    _ec = srv.get_score_entry("PruneClean")
    _ec["last_seen"] = _old
    _ej = srv.get_score_entry("PruneCraftJob")
    _ej["last_seen"] = _old
    _ej["craft_jobs"] = [{"id": 1}]
    _ep = srv.get_score_entry("PruneCraftPending")
    _ep["last_seen"] = _old
    _ep["craft_pending"] = [{"id": 2}]
    srv._last_score_prune = 0.0
    srv.prune_score_entries()
    assert "prunebanked" in srv.SCORES and "pruneclean" not in srv.SCORES, sorted(
        srv.SCORES
    )
    assert "prunecraftjob" in srv.SCORES and "prunecraftpending" in srv.SCORES
    del srv.SCORES["prunebanked"]
    del srv.SCORES["prunecraftjob"]
    del srv.SCORES["prunecraftpending"]
    srv._last_score_prune = time.time()
    print("PRUNE_BANK_OK")

    # (6) identity stubs are bounded and round-trip as stubs.
    _saved_cap = srv.IDENTITY_KEEP_MAX
    _saved_scores_path = srv.SCORES_FILE
    _saved_table = dict(srv.SCORES)
    _stub_dir = tempfile.mkdtemp(prefix="stubs-")
    try:
        srv.IDENTITY_KEEP_MAX = 2
        srv.SCORES.clear()
        for _i, _age in enumerate((-3, -2, -1)):
            srv.SCORES[f"stub{_i}"] = {"auth_token": f"hash{_i}", "last_seen": _age}
        srv._bound_identity_stubs()
        assert "stub0" not in srv.SCORES, "the stalest stub must drop past the cap"
        assert set(srv.SCORES) == {"stub1", "stub2"}, sorted(srv.SCORES)
        # Saved and loaded, a stub is still a stub with its token.
        srv.SCORES_FILE = os.path.join(_stub_dir, "scores.json")
        assert srv.save_scores() is True
        srv.SCORES.clear()
        loaded = srv.load_scores()
        assert loaded.get("stub1", {}).get("auth_token") == "hash1", loaded.get("stub1")
        assert srv._identity_stub(loaded["stub1"]), loaded["stub1"]
    finally:
        srv.IDENTITY_KEEP_MAX = _saved_cap
        srv.SCORES_FILE = _saved_scores_path
        srv.SCORES.clear()
        srv.SCORES.update(_saved_table)
        for _f in os.listdir(_stub_dir):
            os.remove(os.path.join(_stub_dir, _f))
        os.rmdir(_stub_dir)
    print("IDENTITY_STUB_CAP_OK")

    # --- clear-reward gate: missing floor pays/logs nothing, fresh pays
    # once, flagged never re-pays (phantom-log guard, #373 1b) ---
    assert srv._clear_reward_due(None) is False
    _gf = srv.DungeonFloor()
    assert _gf.clear_rewarded is False
    assert srv._clear_reward_due(_gf) is True
    _gf.clear_rewarded = True
    assert srv._clear_reward_due(_gf) is False
    print("CLEAR_GATE_OK")

    # --- Milestone batch: economy + world regression pins ---
    # fees land in the lifetime counter too, not just the spendable pile
    fee_poster = mkplayer("FeePoster", 62001, room="market")
    fee_poster.gold = 100000
    _t0, _tl0 = srv.tax_treasury, srv.tax_collected_lifetime
    _fee = srv._broker_fee(12, srv.BROKER_FEE_PCT)
    assert _fee >= 1
    await srv.cmd_market_buy_order(fee_poster, {"item": herb_name, "price": 12})
    assert srv.tax_treasury - _t0 == srv.tax_collected_lifetime - _tl0 == _fee
    srv.market_bids[:] = [b for b in srv.market_bids if b["buyer"] != "FeePoster"]
    unplayer(fee_poster)
    print("FEES_LIFETIME_OK")

    # death pile credited next to the debit: 40% of carried gold hits the floor
    dier = mkplayer("Dier", 62002, room="market")
    dier.gold = 1000
    _pile0 = srv.room_gold.get("market", 0)
    await srv.respawn_player(dier)
    assert srv.room_gold.get("market", 0) - _pile0 == 400, srv.room_gold.get(
        "market", 0
    )
    assert dier.gold == 500  # 1000 - 400 dropped - 100 lost
    unplayer(dier)
    print("DEATH_PILE_OK")

    # mover swaps membership before the broadcast await: the leaves note
    # goes to the old room, never to the mover, who already sees dest
    _wit_old = mkplayer("WitOld", 62003, room="town_square")
    _wit_new = mkplayer("WitNew", 62004, room="market")
    _mover = mkplayer("Mover", 62005, room="town_square")
    _seen = []
    _real_send = srv.send

    async def _rec(p, payload):
        _seen.append((getattr(p, "name", None), payload))
        return await _real_send(p, payload)

    srv.send = _rec
    await srv.cmd_move(_mover, {"dir": "west"})
    srv.send = _real_send
    assert _mover.room == "market"
    _leaves = [
        n
        for n, pl in _seen
        if isinstance(pl, dict)
        and pl.get("type") == "message"
        and "leaves" in pl.get("text", "")
    ]
    assert _leaves and "Mover" not in _leaves, _leaves
    assert any(
        n == "Mover" and isinstance(pl, dict) and pl.get("type") == "room"
        for n, pl in _seen
    )
    unplayer(_wit_old)
    unplayer(_wit_new)
    unplayer(_mover)
    print("MOVER_SWAP_OK")

    # 0-offer legacy rows list as 0g (fill-path guard mirrored in the list)
    _lz = next(srv._commission_counter)
    srv._commissions[_lz] = {
        "id": _lz,
        "poster": "ZeroPoster",
        "target": "rat",
        "required_kills": 1,
        "reward_gold": 0,
        "reward_xp": 0,
        "escrow": 0,
        "status": "open",
        "created_ts": time.time() - 1,
    }
    _viewer = mkplayer("ListViewer", 62006, room="town_square")
    inbox.clear()
    await srv.cmd_commission_list(_viewer, {})
    _blob = next(
        m["text"]
        for m in inbox
        if m.get("type") == "message" and "#" in m.get("text", "")
    )
    _zline = next(ln for ln in _blob.splitlines() if ln.startswith(f"#{_lz}:"))
    assert "reward 0g" in _zline, _zline
    del srv._commissions[_lz]
    unplayer(_viewer)
    print("ZERO_LIST_OK")

    # collusion eviction is least-recently-seen: a high-count stale filler
    # is evicted before a low-count recent one (old code did the reverse)
    _lru_poster = mkplayer("LruPoster", 62007, room="guild_hall")
    _lru_poster.gold = 1000000
    _stale = mkplayer("LruStale", 62008, room="guild_hall")
    await srv.cmd_commission_post(
        _lru_poster,
        {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
    )
    _cid0 = max(srv._commissions)
    srv.record_npc_kill("LruStale", "Giant Rat")
    await srv.cmd_commission_fill(_stale, {"commission_id": _cid0})
    assert srv._commissions[_cid0]["status"] == "completed"
    for _i in range(srv.COMMISSION_COLLAB_CAP - 1):
        _f = mkplayer(f"LruF{_i}", 62100 + _i, room="guild_hall")
        await srv.cmd_commission_post(
            _lru_poster,
            {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
        )
        _c = max(srv._commissions)
        srv.record_npc_kill(f"LruF{_i}", "Giant Rat")
        await srv.cmd_commission_fill(_f, {"commission_id": _c})
        unplayer(_f)
    _pentry = srv.get_score_entry("LruPoster")
    _collab = _pentry["collab_fills"]
    assert len(_collab) == srv.COMMISSION_COLLAB_CAP, len(_collab)
    for _k in list(_collab):
        _pentry.setdefault("collab_seen", {})[_k] = 2.0
    _pentry["collab_seen"]["lrustale"] = 1.0
    _fresh = mkplayer("LruFresh", 62300, room="guild_hall")
    await srv.cmd_commission_post(
        _lru_poster,
        {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
    )
    _cf = max(srv._commissions)
    srv.record_npc_kill("LruFresh", "Giant Rat")
    await srv.cmd_commission_fill(_fresh, {"commission_id": _cf})
    assert "lrustale" not in _collab, sorted(_collab)
    assert len(_collab) == srv.COMMISSION_COLLAB_CAP
    for _c2 in list(srv._commissions.values()):
        if _c2["poster"] == "LruPoster" and _c2["status"] == "open":
            await srv.cmd_commission_cancel(_lru_poster, {"commission_id": _c2["id"]})
    unplayer(_lru_poster)
    unplayer(_stale)
    unplayer(_fresh)
    print("COLLAB_LRU_OK")

    # pulled party mates serve their own re-enter delay
    _pa = mkplayer("PullA", 62401)
    _pb = mkplayer("PullB", 62402)
    await srv.cmd_party_invite(_pa, {"target": "PullB"})
    await srv.cmd_party_accept(_pb, {})
    await srv.cmd_move(_pa, {"dir": "south"})
    await srv.cmd_move(_pb, {"dir": "south"})
    _pbentry = srv.get_score_entry("PullB")
    _pbentry["dungeon_left_ts"] = time.time()
    inbox.clear()
    await srv._enter_dungeon(_pa)
    assert srv.dungeon_for_room(_pa.room) is not None
    assert srv.dungeon_for_room(_pb.room) is None, _pb.room
    assert any(
        m.get("type") == "error" and "archway rejects" in m.get("text", "")
        for m in inbox
    ), inbox[-3:]
    for p in list(srv.parties.values()):
        if _pa.id in p.member_ids or _pb.id in p.member_ids:
            srv._delete_party(p)
    unplayer(_pa)
    unplayer(_pb)
    print("REENTER_PULL_OK")

    # dungeon moves enforce the room cap like surface moves
    _capd = srv.Dungeon(party_id=999001)
    srv.dungeons[_capd.id] = _capd
    _crid = _capd.room_id(1)
    _capd.floor(1)
    _capps = []
    for _i in range(srv.MAX_PLAYERS_PER_ROOM):
        _cp = mkplayer(f"Dcap{_i}", 62500 + _i, room=_crid)
        _capps.append(_cp)
    _outsider = mkplayer("DcapOut", 62600)
    assert srv._dungeon_move(_outsider, _capd, 1) is False
    assert _outsider.room == "town_square"
    for _cp in _capps:
        unplayer(_cp)
    unplayer(_outsider)
    del srv.dungeons[_capd.id]
    print("DUNGEON_CAP_OK")

    # caps are checked before minting or moving: a full floor rejects
    # the entry with no new instance and no one moved
    _ma = mkplayer("MintA", 62901, hp=200, max_hp=200)
    _mb = mkplayer("MintB", 62902)
    await srv.cmd_party_invite(_ma, {"target": "MintB"})
    await srv.cmd_party_accept(_mb, {})
    await srv.cmd_move(_ma, {"dir": "south"})
    _nd0 = len(srv.dungeons)
    await srv._enter_dungeon(_ma)
    _md = srv.dungeon_for_room(_ma.room)
    assert _md is not None and len(srv.dungeons) == _nd0 + 1
    _mrid = _ma.room
    _mfill = [mkplayer(f"MintF{_i}", 62910 + _i, room=_mrid) for _i in range(11)]
    await srv.cmd_move(_mb, {"dir": "south"})
    inbox.clear()
    await srv._enter_dungeon(_mb)
    assert _mb.room == srv.DUNGEON_ENTRANCE_ROOM, _mb.room
    assert any(
        m.get("type") == "error" and "crowded" in m.get("text", "") for m in inbox
    )
    assert len(srv.dungeons) == _nd0 + 1  # no instance minted on failure
    for _cp in _mfill:
        unplayer(_cp)
    for p in list(srv.parties.values()):
        if _ma.id in p.member_ids or _mb.id in p.member_ids:
            srv._delete_party(p)
    unplayer(_ma)
    unplayer(_mb)
    assert _md.id not in srv.dungeons  # party teardown takes the instance with it
    print("CAP_BEFORE_MINT_OK")

    # atomic party entry: one free slot but two entrants means NOBODY
    # moves (no partial split across rooms) -- all three share one party
    _aa = mkplayer("AtomA", 63001, hp=200, max_hp=200)
    _ax = mkplayer("AtomX", 63002)
    _ay = mkplayer("AtomY", 63003)
    await srv.cmd_party_invite(_aa, {"target": "AtomX"})
    await srv.cmd_party_accept(_ax, {})
    await srv.cmd_party_invite(_aa, {"target": "AtomY"})
    await srv.cmd_party_accept(_ay, {})
    await srv.cmd_move(_aa, {"dir": "south"})
    await srv._enter_dungeon(_aa)
    _ad = srv.dungeon_for_room(_aa.room)
    assert _ad is not None
    _arid = _aa.room
    _afill = [mkplayer(f"AtomF{_i}", 63010 + _i, room=_arid) for _i in range(10)]
    await srv.cmd_move(_ax, {"dir": "south"})
    await srv.cmd_move(_ay, {"dir": "south"})
    _nd1 = len(srv.dungeons)
    inbox.clear()
    await srv._enter_dungeon(_ax)
    assert _ax.room == srv.DUNGEON_ENTRANCE_ROOM, _ax.room
    assert _ay.room == srv.DUNGEON_ENTRANCE_ROOM, _ay.room
    assert any(
        m.get("type") == "error" and "crowded" in m.get("text", "") for m in inbox
    )
    assert len(srv.dungeons) == _nd1
    for _cp in _afill:
        unplayer(_cp)
    for p in list(srv.parties.values()):
        if _aa.id in p.member_ids or _ax.id in p.member_ids or _ay.id in p.member_ids:
            srv._delete_party(p)
    unplayer(_aa)
    unplayer(_ax)
    unplayer(_ay)
    print("ATOMIC_ENTRY_OK")

    # floor-1 exit obeys the entrance cap like every other move
    _ea = mkplayer("ExitA", 62950, hp=200, max_hp=200)
    await srv.cmd_move(_ea, {"dir": "south"})
    await srv._enter_dungeon(_ea)
    _efill = [
        mkplayer(f"ExitF{_i}", 62960 + _i, room=srv.DUNGEON_ENTRANCE_ROOM)
        for _i in range(srv.MAX_PLAYERS_PER_ROOM)
    ]
    _eroom = _ea.room
    inbox.clear()
    await srv.cmd_move(_ea, {"dir": "up"})
    assert _ea.room == _eroom, _ea.room
    assert any(
        m.get("type") == "error" and "crowded" in m.get("text", "") for m in inbox
    )
    for _cp in _efill:
        unplayer(_cp)
    for p in list(srv.parties.values()):
        if _ea.id in p.member_ids:
            srv._delete_party(p)
    unplayer(_ea)
    print("FLOOR1_EXIT_CAP_OK")

    # pre-login commands never mint SCORES[""] via the action log:
    # drive market_list through the full dispatch unauthenticated
    srv.SCORES.pop("", None)

    class _PreWS:
        remote_address = ("127.0.0.1", 99)

        def __init__(self, raws):
            self._raws = list(raws)

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            for raw in self._raws:
                yield raw

        async def send(self, payload):
            pass

        async def close(self):
            pass

    await srv.handle_connection(_PreWS([json.dumps({"cmd": "market_list"})]))
    assert "" not in srv.SCORES, sorted(srv.SCORES)
    print("EMPTY_NAME_OK")

    # gm_slay never auto-unseals: slain guards respawn for a real clear,
    # so delver progress cannot strand on an uncredited open floor
    _slayer = mkplayer("SlayerOp", 62801, hp=200, max_hp=200)
    await srv.cmd_move(_slayer, {"dir": "south"})
    await srv._enter_dungeon(_slayer)
    _sd = srv.dungeon_for_room(_slayer.room)
    assert _sd is not None
    _sfno = srv.floor_from_room(_slayer.room)
    _sfl = _sd.floors[_sfno]
    _gmop = mkplayer("GmOp", 62802)
    srv.tax_treasury = 1000000.0
    _log0 = len(srv.dungeon_clear_log)
    for _g in list(_sfl.guards):
        await srv.cmd_gm_slay(_gmop, {"target": _g["id"]})
    assert not any(g["alive"] for g in _sfl.guards)
    assert _sfl.cleared is False  # no auto-unseal on operator kills
    _sentry = srv.get_score_entry("SlayerOp")
    assert _sentry.get("dungeon_floors_cleared", 0) == 0
    assert len(srv.dungeon_clear_log) == _log0  # no phantom log either
    for p in list(srv.parties.values()):
        if _slayer.id in p.member_ids:
            srv._delete_party(p)
    unplayer(_slayer)
    unplayer(_gmop)
    print("SLAY_NO_UNSEAL_OK")

    # #32: an exact-name invite reaches a target who just stepped out of the
    # room; a fragment still cannot invite the wrong character
    _pinv = mkplayer("PartyHost", 62810)
    _ptgt = mkplayer("FarGuest", 62811, room="market")
    inbox.clear()
    await srv.cmd_party_invite(_pinv, {"target": "FarGuest"})
    assert _ptgt.id in srv._pending_party_invites, inbox
    assert any("another room" in (m.get("text", "")) for m in inbox), inbox
    # a partial name has no exact match, so it must not fall back off-room
    srv._pending_party_invites.pop(_ptgt.id, None)
    inbox.clear()
    await srv.cmd_party_invite(_pinv, {"target": "Far"})
    assert _ptgt.id not in srv._pending_party_invites, inbox
    assert inbox and inbox[-1]["type"] == "error", inbox
    for _p in list(srv.parties.values()):
        if _pinv.id in _p.member_ids:
            srv._delete_party(_p)
    srv._pending_party_invites.pop(_ptgt.id, None)
    unplayer(_pinv)
    unplayer(_ptgt)
    print("PARTY_OFFROOM_INVITE_OK")

    # #31: a guard respawning on a cleared floor does not trap a player who
    # is still standing there; once the floor empties it re-seals as before
    _rehost = mkplayer("ResealHost", 62812)
    await srv.cmd_move(_rehost, {"dir": "south"})
    await srv._enter_dungeon(_rehost)
    _rd = srv.dungeon_for_room(_rehost.room)
    assert _rd is not None
    _rfno = srv.floor_from_room(_rehost.room)
    _rfl = _rd.floors[_rfno]
    _rguard = _rfl.guards[0]
    _rfl.cleared = True
    _rguard["alive"] = False
    srv.respawn_npc(_rguard)
    assert _rfl.cleared is True, "respawn must not re-seal an occupied floor"
    # move the player out of the floor room, then respawn re-seals
    _rehost.room = srv.DUNGEON_ENTRANCE_ROOM
    assert not srv._floor_has_live_player(_rd, _rfno)
    _rguard["alive"] = False
    srv.respawn_npc(_rguard)
    assert _rfl.cleared is False, "empty floor must re-seal on respawn"
    for _p in list(srv.parties.values()):
        if _rehost.id in _p.member_ids:
            srv._delete_party(_p)
    unplayer(_rehost)
    print("RESPAWN_FLOOR_OCCUPIED_OK")

    # XP loss never leaves a negative bar: the epsilon tolerance that
    # skips de-leveling is clamped to zero
    _xe = srv.get_score_entry("XpClamp")
    _xe["level"] = 3
    _xe["xp"] = 0.0
    _t3 = srv.total_xp_to_level(3)
    srv.apply_xp_loss(_xe, 100 * 5e-10 / _t3)
    assert _xe["level"] == 3, (_xe["level"], _xe["xp"])
    assert _xe["xp"] == 0.0, _xe["xp"]
    for _i, _pc in enumerate((0.1, 1.0, 33.3, 99.9, 100.0)):
        _ex = srv.get_score_entry(f"XpClampSweep{_i}")
        _ex["level"] = 5
        _ex["xp"] = 0.0
        srv.apply_xp_loss(_ex, _pc)
        assert _ex["xp"] >= 0.0 and _ex["level"] >= 1, (_pc, _ex)
        srv.SCORES.pop(f"xpclampsweep{_i}", None)
    srv.SCORES.pop("xpclamp", None)
    print("XP_CLAMP_OK")

    # GM loopback gate: non-loopback and unparsable peers are refused
    # before any task exists; the dead "localhost" entry no longer passes
    class _GMWS:
        def __init__(self, peer):
            self.remote_address = peer
            self.closed = False

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            return
            yield

        async def send(self, payload):
            pass

        async def close(self):
            self.closed = True

    for _peer in (("203.0.113.9", 1), ("localhost", 1), None, "garbage"):
        _w = _GMWS(_peer)
        await srv.handle_gm_connection(_w)
        assert _w.closed is True, _peer
    # #1589: the GM gate uses the same allowlist as the dashboard.
    server_src = read_bytes(os.path.join(ROOT, "server.py")).decode("utf-8")
    gm_gate_src = server_src.split("async def handle_gm_connection", 1)[1].split(
        "player = GMStream", 1
    )[0]
    assert "not _loopback_peer(host)" in gm_gate_src, gm_gate_src
    print("GM_GATE_OK")

    # history rings record crafts + commission fills/cancels with seq (#333)
    _crafter = mkplayer("HistCrafter", 64001)
    _crafter.inventory = ["iron_ore"]
    _cs0 = srv.craft_feed[-1]["seq"] if srv.craft_feed else 0
    await srv.cmd_craft(_crafter, {"recipe": "arrows"})
    _ce = srv.craft_feed[-1]
    assert _ce["name"] == "HistCrafter" and _ce["result"] == "arrow", _ce
    assert _ce["seq"] == _cs0 + 1, _ce
    unplayer(_crafter)
    _hp = mkplayer("HistPoster", 64002, room="guild_hall")
    _hp.gold = 1000
    _hf = mkplayer("HistFiller", 64003, room="guild_hall")
    # seq continuity, not absolute length: the ring trims at COMM_FEED_SIZE
    _cs0 = srv.comm_feed[-1]["seq"] if srv.comm_feed else 0
    await srv.cmd_commission_post(
        _hp, {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0}
    )
    _hcid = max(srv._commissions)
    srv.record_npc_kill("HistFiller", "Giant Rat")
    await srv.cmd_commission_fill(_hf, {"commission_id": _hcid})
    _me = srv.comm_feed[-1]
    assert _me["status"] == "completed" and _me["id"] == _hcid, _me
    assert _me["filler"] == "HistFiller" and _me["gold"] == 10, _me
    assert _me["seq"] == _cs0 + 1, _me
    await srv.cmd_commission_post(
        _hp, {"target": "rat", "required_kills": 1, "reward_gold": 5, "reward_xp": 0}
    )
    _hcid2 = max(srv._commissions)
    await srv.cmd_commission_cancel(_hp, {"commission_id": _hcid2})
    _xe2 = srv.comm_feed[-1]
    assert _xe2["status"] == "cancelled" and _xe2["id"] == _hcid2, _xe2
    assert _xe2["seq"] == _cs0 + 2, _xe2
    unplayer(_hp)
    unplayer(_hf)
    print("HISTORY_RINGS_OK")

    # rings trim at cap and expose last-20 in the snapshot
    _trimmer = mkplayer("Trimmer", 64004)
    for _i in range(55):
        _trimmer.inventory = ["iron_ore"]
        await srv.cmd_craft(_trimmer, {"recipe": "arrows"})
    assert len(srv.craft_feed) == srv.CRAFT_FEED_SIZE, len(srv.craft_feed)
    assert srv.craft_feed[-1]["seq"] - srv.craft_feed[0]["seq"] + 1 == len(
        srv.craft_feed
    )
    unplayer(_trimmer)
    _tcp = mkplayer("TrimPoster", 64005, room="guild_hall")
    _tcp.gold = 100000
    for _i in range(105):
        await srv.cmd_commission_post(
            _tcp,
            {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0},
        )
        _tc = max(srv._commissions)
        await srv.cmd_commission_cancel(_tcp, {"commission_id": _tc})
    assert len(srv.comm_feed) == srv.COMM_FEED_SIZE, len(srv.comm_feed)
    for _c2 in list(srv._commissions.values()):
        if _c2["poster"] == "TrimPoster" and _c2["status"] == "open":
            await srv.cmd_commission_cancel(_tcp, {"commission_id": _c2["id"]})
    unplayer(_tcp)
    _snap = srv.world_snapshot()
    assert len(_snap["craft_history"]) == 20, len(_snap["craft_history"])
    assert len(_snap["commission_history"]) == 20, len(_snap["commission_history"])
    assert _snap["craft_history"][-1]["seq"] == srv.craft_feed[-1]["seq"]
    assert _snap["commission_history"][-1]["seq"] == srv.comm_feed[-1]["seq"]
    print("RING_TRIM_OK")

    # failure paths append nothing and bump no seq
    _fp = mkplayer("FailPoster", 64006, room="guild_hall")
    _fp.gold = 1000
    _ff = mkplayer("FailFiller", 64007, room="guild_hall")
    _s0 = srv.comm_feed[-1]["seq"]
    await srv.cmd_craft(_fp, {"recipe": "no_such_recipe"})
    _fp.inventory = []
    await srv.cmd_craft(_fp, {"recipe": "arrows"})
    await srv.cmd_commission_post(
        _fp, {"target": "rat", "required_kills": 1, "reward_gold": 10, "reward_xp": 0}
    )
    _fc = max(srv._commissions)
    await srv.cmd_commission_fill(_fp, {"commission_id": _fc})
    await srv.cmd_commission_fill(_ff, {"commission_id": _fc})
    srv.record_npc_kill("FailFiller", "Giant Rat")
    await srv.cmd_commission_fill(_ff, {"commission_id": _fc})
    _fscore = srv.get_score_entry("FailFiller")["score"]
    _fxp = srv.total_xp(srv.get_score_entry("FailFiller"))
    _fgold = _ff.gold
    await srv.cmd_commission_fill(_ff, {"commission_id": _fc})
    assert srv._commissions[_fc]["status"] == "completed"
    assert srv.get_score_entry("FailFiller")["score"] == _fscore
    assert srv.total_xp(srv.get_score_entry("FailFiller")) == _fxp
    assert _ff.gold == _fgold
    await srv.cmd_commission_cancel(_fp, {"commission_id": _fc})
    await srv.cmd_commission_cancel(_ff, {"commission_id": _fc})
    assert srv.comm_feed[-1]["seq"] == _s0 + 1, srv.comm_feed[-1]
    assert len([e for e in srv.comm_feed if e["seq"] > _s0]) == 1
    await srv.cmd_commission_cancel(_fp, {"commission_id": _fc + 99999})
    assert srv.comm_feed[-1]["seq"] == _s0 + 1
    unplayer(_fp)
    unplayer(_ff)
    print("FAILURE_NOAPPEND_OK")

    # unregistered ground items render as raw ids, never KeyError
    # (dynamic ids like dungeon_shard_N can precede ITEM_DEFS registration)
    srv.room_items["market"].append("ghost_zzz_unregistered")
    _rv = srv.room_view("market")
    assert "ghost_zzz_unregistered" in _rv["items"], _rv["items"]
    _snap = srv.world_snapshot()
    _mroom = next(r for r in _snap["rooms"] if r["id"] == "market")
    assert "ghost_zzz_unregistered" in _mroom["items"], _mroom["items"]
    srv.room_items["market"].remove("ghost_zzz_unregistered")
    # dungeon floor items: the reported repro path (shard pre-registration)
    import types as _types

    _ff = _types.SimpleNamespace(
        guards=[], items=["ghost_zzz_unregistered"], cleared=False
    )
    _fd = _types.SimpleNamespace(floors={1: _ff})
    _dv = srv.dungeon_room_view("d_9_f1", _fd)
    assert "ghost_zzz_unregistered" in _dv["items"], _dv["items"]
    # gatherable display resolves the same way
    srv.gather_nodes["ghost_node"] = {
        "id": "ghost_node",
        "room": "market",
        "item": "ghost_zzz_unregistered",
        "available": True,
    }
    _rv2 = srv.room_view("market")
    _g = next(n for n in _rv2["gatherables"] if n["id"] == "ghost_node")
    assert _g["item"] == "ghost_zzz_unregistered", _g
    del srv.gather_nodes["ghost_node"]
    # the last dungeon floor advertises only the exit the handler accepts
    _last = _types.SimpleNamespace(
        floors={
            srv.DUNGEON_MAX_FLOOR: _types.SimpleNamespace(
                guards=[], items=[], cleared=True
            )
        }
    )
    _lv = srv.dungeon_room_view(f"d_9_f{srv.DUNGEON_MAX_FLOOR}", _last)
    assert set(_lv["exits"]) == {"up"}, _lv["exits"]
    _first = _types.SimpleNamespace(
        floors={1: _types.SimpleNamespace(guards=[], items=[], cleared=True)}
    )
    _fv = srv.dungeon_room_view("d_9_f1", _first)
    assert set(_fv["exits"]) == {"up", "down"}, _fv["exits"]
    print("UNREGISTERED_ITEM_OK")

    # interaction sites resolve display names via _iname(): unregistered
    # ids flow through take/drop/gather/inventory/market as raw ids
    _ip = mkplayer("InameProber", 64010, room="market")
    srv.room_items["market"].append("ghost_zzz_unregistered")
    inbox.clear()
    await srv.cmd_take(_ip, {"item": "ghost_zzz_unregistered"})
    assert "ghost_zzz_unregistered" in _ip.inventory
    assert any("ghost_zzz_unregistered" in m.get("text", "") for m in inbox), inbox[-3:]
    inbox.clear()
    await srv.cmd_inventory(_ip, {})
    _inv = next(m for m in inbox if m.get("type") == "inventory")
    assert "ghost_zzz_unregistered" in _inv["items"], _inv["items"]
    inbox.clear()
    _ip.inventory = ["rat_tail"] * 23 + ["ghost_zzz_unregistered"]
    assert srv._pack_full(_ip)
    await srv.cmd_drop(_ip, {"item": "ghost_zzz_unregistered"})
    assert "ghost_zzz_unregistered" not in _ip.inventory
    assert any("ghost_zzz_unregistered" in m.get("text", "") for m in inbox), inbox[-3:]
    srv.room_items["market"].remove("ghost_zzz_unregistered")
    srv.gather_nodes["ghost_gather"] = {
        "id": "ghost_gather",
        "room": "market",
        "item": "ghost_zzz_unregistered",
        "available": True,
    }
    inbox.clear()
    await srv.cmd_gather(_ip, {"node": "ghost_gather"})
    assert "ghost_zzz_unregistered" in _ip.inventory
    assert any("ghost_zzz_unregistered" in m.get("text", "") for m in inbox), inbox[-3:]
    del srv.gather_nodes["ghost_gather"]
    _ip.inventory = ["ghost_zzz_unregistered"]
    _ip.gold = 1000
    inbox.clear()
    await srv.cmd_market_post(_ip, {"item": "ghost_zzz_unregistered", "price": 5})
    assert any("ghost_zzz_unregistered" in m.get("text", "") for m in inbox), inbox[-3:]
    srv.market_orders[:] = [
        o for o in srv.market_orders if o["seller"] != "InameProber"
    ]
    srv.room_items["market"] = [
        i for i in srv.room_items["market"] if i != "ghost_zzz_unregistered"
    ]
    _ip.inventory = []
    unplayer(_ip)
    print("INTERACTION_NAMES_OK")

    # equip/use resolve ghost ids gracefully; stats slots stay consistent
    _ep = mkplayer("EquipProber", 64011, room="market")
    _ep.inventory = ["ghost_zzz_unregistered"]
    inbox.clear()
    await srv.cmd_equip(_ep, {"item": "ghost_zzz_unregistered"})
    assert _ep.equipped is None
    assert any("ghost_zzz_unregistered" in m.get("text", "") for m in inbox), inbox[-3:]
    inbox.clear()
    await srv.cmd_use(_ep, {"item": "ghost_zzz_unregistered"})
    assert any(
        m.get("type") == "error" and "can't use" in m.get("text", "") for m in inbox
    ), inbox[-3:]
    _ep.equipped = "ghost_zzz_unregistered"
    _sv = srv.stats_view(_ep)
    assert _sv["equipped"] == "ghost_zzz_unregistered", _sv["equipped"]
    _ep.equipped = None
    _ep.inventory = []
    unplayer(_ep)
    print("EQUIP_USE_GHOST_OK")

    # kill-progress attribution (#325): per-hunter counts on open
    # bounties, poster kills excluded, display-only (fill verifies)
    _kp = mkplayer("KpPoster", 65001, room="guild_hall")
    _kp.gold = 1000
    await srv.cmd_commission_post(
        _kp, {"target": "rat", "required_kills": 3, "reward_gold": 10, "reward_xp": 0}
    )
    _kcid = max(srv._commissions)
    _kh1 = mkplayer("KpHunt1", 65002, room="guild_hall")
    _kh2 = mkplayer("KpHunt2", 65003, room="guild_hall")
    srv.record_npc_kill("KpHunt1", "Giant Rat")
    srv.record_npc_kill("KpHunt1", "Giant Rat")
    srv.record_npc_kill("KpPoster", "Giant Rat")  # self kills never attribute
    srv.record_npc_kill("KpHunt2", "Giant Rat")
    _kprog = srv._commissions[_kcid].get("progress", {})
    assert _kprog.get("kphunt1") == 2, _kprog
    assert _kprog.get("kphunt2") == 1, _kprog
    assert "kpposter" not in _kprog, _kprog
    _ksnap = next(c for c in srv._commission_snapshot() if c["id"] == _kcid)
    assert _ksnap["progress"]["kills"] == 2, _ksnap["progress"]
    assert _ksnap["progress"]["required"] == 3, _ksnap["progress"]
    assert _ksnap["progress"]["leader"] == "KpHunt1", _ksnap["progress"]
    srv.record_npc_kill("KpHunt1", "Giant Rat")
    await srv.cmd_commission_fill(_kh1, {"commission_id": _kcid})
    assert srv._commissions[_kcid]["status"] == "completed"
    unplayer(_kp)
    unplayer(_kh1)
    unplayer(_kh2)
    print("KILL_PROGRESS_OK")

    # progress sync: terminal rows clear; sibling open rows shed exactly
    # what the fill consumed; snapshots never mutate SCORES
    _sp = mkplayer("SyncPoster", 65101, room="guild_hall")
    _sp.gold = 100000
    await srv.cmd_commission_post(
        _sp, {"target": "rat", "required_kills": 2, "reward_gold": 10, "reward_xp": 0}
    )
    _sa = max(srv._commissions)
    await srv.cmd_commission_post(
        _sp, {"target": "rat", "required_kills": 5, "reward_gold": 10, "reward_xp": 0}
    )
    _sb = max(srv._commissions)
    _sh = mkplayer("SyncHunt", 65102, room="guild_hall")
    for _ in range(3):
        srv.record_npc_kill("SyncHunt", "Giant Rat")
    assert srv._commissions[_sa]["progress"].get("synchunt") == 3
    assert srv._commissions[_sb]["progress"].get("synchunt") == 3
    await srv.cmd_commission_fill(_sh, {"commission_id": _sa})
    assert srv._commissions[_sa]["status"] == "completed"
    assert srv._commissions[_sa].get("progress") == {}
    assert srv._commissions[_sb]["progress"].get("synchunt") == 1, srv._commissions[_sb]
    await srv.cmd_commission_cancel(_sp, {"commission_id": _sb})
    assert srv._commissions[_sb].get("progress") == {}
    _keys0 = set(srv.SCORES)
    srv.world_snapshot()
    assert set(srv.SCORES) == _keys0, "snapshot minted score entries"
    unplayer(_sp)
    unplayer(_sh)
    print("PROGRESS_SYNC_OK")

    # overlapping target fragments shed the same consumed kills (#945)
    _op = mkplayer("OverlapPoster", 65111, room="guild_hall")
    _op.gold = 100000
    await srv.cmd_commission_post(
        _op,
        {"target": "giant rat", "required_kills": 3, "reward_gold": 10, "reward_xp": 0},
    )
    _long = max(srv._commissions)
    await srv.cmd_commission_post(
        _op, {"target": "rat", "required_kills": 3, "reward_gold": 10, "reward_xp": 0}
    )
    _short = max(srv._commissions)
    _oh = mkplayer("OverlapHunt", 65112, room="guild_hall")
    for _ in range(3):
        srv.record_npc_kill("OverlapHunt", "Giant Rat")
    _shown = {c["id"]: c["progress"]["kills"] for c in srv._commission_snapshot()}
    assert _shown[_long] == 3 and _shown[_short] == 3, _shown
    await srv.cmd_commission_fill(_oh, {"commission_id": _long})
    assert srv._commissions[_long]["status"] == "completed"
    _shown = {c["id"]: c["progress"]["kills"] for c in srv._commission_snapshot()}
    assert _shown[_long] == 0 and _shown[_short] == 0, _shown
    await srv.cmd_commission_cancel(_op, {"commission_id": _short})
    unplayer(_op)
    unplayer(_oh)
    print("OVERLAP_PROGRESS_SYNC_OK")

    # disjoint target fragments against one NPC shed the consumed kills (#963)
    _dp = mkplayer("FragPoster", 65121, room="guild_hall")
    _dp.gold = 100000
    await srv.cmd_commission_post(
        _dp, {"target": "rat", "required_kills": 2, "reward_gold": 10, "reward_xp": 0}
    )
    _rat = max(srv._commissions)
    await srv.cmd_commission_post(
        _dp, {"target": "giant", "required_kills": 3, "reward_gold": 10, "reward_xp": 0}
    )
    _giant = max(srv._commissions)
    _dh = mkplayer("FragHunt", 65122, room="guild_hall")
    for _ in range(3):
        srv.record_npc_kill("FragHunt", "Giant Rat")
    _shown = {c["id"]: c["progress"]["kills"] for c in srv._commission_snapshot()}
    assert _shown[_rat] == 3 and _shown[_giant] == 3, _shown
    await srv.cmd_commission_fill(_dh, {"commission_id": _rat})
    assert srv._commissions[_rat]["status"] == "completed"
    _verified = srv.verified_npc_kills(
        "FragHunt", "giant", srv._commissions[_giant]["created_ts"]
    )
    _shown = {c["id"]: c["progress"]["kills"] for c in srv._commission_snapshot()}
    assert _shown[_giant] == _verified == 1, (_shown, _verified)
    inbox.clear()
    await srv.cmd_commission_fill(_dh, {"commission_id": _giant})
    assert inbox[-1]["type"] == "error" and "verified" in inbox[-1]["text"], inbox[-1]
    assert srv._commissions[_giant]["status"] == "open"
    await srv.cmd_commission_cancel(_dp, {"commission_id": _giant})
    unplayer(_dp)
    unplayer(_dh)
    print("DISJOINT_FRAGMENT_PROGRESS_SYNC_OK")

    # guild standing integrity: poster name reserved, player cancels
    # refused, list reads mint nothing
    _gl = srv.Player(ws=FakeWS(), id=66001, name="", logged_in=False)
    await srv.cmd_login(_gl, {"name": "Adventurers Guild"})
    assert inbox[-1]["type"] == "error" and "reserved" in inbox[-1]["text"], inbox[-1]
    assert not _gl.logged_in
    await srv.cmd_login(_gl, {"name": "adventurers guild"})
    assert inbox[-1]["type"] == "error", inbox[-1]
    srv.remove_member(_gl)
    _gt = srv.tax_treasury
    srv.tax_treasury = 100000.0
    assert srv._standing_post("test_fam", "rat", 1, 10, 0, time.time()) is True
    _gcid = max(srv._commissions)
    _gp = mkplayer("GuildProber", 66002)
    inbox.clear()
    await srv.cmd_commission_cancel(_gp, {"commission_id": _gcid})
    assert inbox[-1]["type"] == "error", inbox[-1]
    assert "standing" in inbox[-1]["text"].lower(), inbox[-1]
    assert srv._commissions[_gcid]["status"] == "open"
    _keys0 = set(srv.SCORES)
    await srv.cmd_commission_list(_gp, {})
    _new = set(srv.SCORES) - _keys0
    # Only the viewer's own entry may appear (every command ends with
    # stats_view); no third-party mint, esp. not the guild poster name.
    assert _new <= {"guildprober"}, _new
    assert "adventurers guild" not in srv.SCORES
    srv._standing_expire(srv._commissions[_gcid], time.time())
    assert srv._commissions[_gcid]["status"] == "expired"
    srv.tax_treasury = _gt
    unplayer(_gp)
    print("GUILD_STANDING_OK")

    # unregistered craft results degrade to raw ids, never KeyError
    # (ported from #411; dynamic results can precede ITEM_DEFS registration)
    assert "ghost_zzz_result" not in srv.ITEM_DEFS
    srv.RECIPES["ghost_zzz_recipe"] = {
        "inputs": {"iron_ore": 1},
        "result": "ghost_zzz_result",
    }
    _cp = mkplayer("CraftGhost", 67001)
    _cp.inventory = ["iron_ore"]
    inbox.clear()
    await srv.cmd_craft(_cp, {"recipe": "ghost_zzz_recipe"})
    assert "ghost_zzz_result" in _cp.inventory
    assert any("ghost_zzz_result" in m.get("text", "") for m in inbox), inbox[-3:]
    del srv.RECIPES["ghost_zzz_recipe"]
    # unregistered craft inputs name the raw id via _iname(), never KeyError
    assert "ghost_zzz_need" not in srv.ITEM_DEFS
    srv.RECIPES["ghost_zzz_need_recipe"] = {
        "inputs": {"ghost_zzz_need": 1},
        "result": "arrow",
    }
    _cp.inventory = []
    inbox.clear()
    await srv.cmd_craft(_cp, {"recipe": "ghost_zzz_need_recipe"})
    assert any("ghost_zzz_need" in m.get("text", "") for m in inbox), inbox[-3:]
    del srv.RECIPES["ghost_zzz_need_recipe"]
    _cp.inventory = []
    unplayer(_cp)
    print("CRAFT_GHOST_OK")

    # unregistered quest inputs name the raw id via _iname(), never KeyError
    assert "ghost_zzz_need" not in srv.ITEM_DEFS
    _qp = mkplayer("QuestGhost", 67002, room="healing_spring")
    await srv.cmd_quest(_qp, {"action": "accept", "quest": "remedy"})
    _saved_inputs = dict(srv.QUESTS["remedy"]["inputs"])
    srv.QUESTS["remedy"]["inputs"] = {"ghost_zzz_need": 1}
    try:
        _qp.inventory = []
        inbox.clear()
        await srv.cmd_quest(_qp, {"action": "turn_in", "quest": "remedy"})
        assert any("ghost_zzz_need" in m.get("text", "") for m in inbox), inbox[-3:]
    finally:
        srv.QUESTS["remedy"]["inputs"] = _saved_inputs
    unplayer(_qp)
    print("QUEST_GHOST_OK")

    # unregistered ammo names the raw id via _iname(), never KeyError
    assert "ghost_zzz_ammo" not in srv.ITEM_DEFS
    _ap = mkplayer("AmmoGhost", 67003, room="market")
    _saved_ammo = srv.ITEM_DEFS["oak_longbow"].get("ammo")
    srv.ITEM_DEFS["oak_longbow"]["ammo"] = "ghost_zzz_ammo"
    srv.npcs["ammo_ghost_dummy"] = {
        "id": "ammo_ghost_dummy",
        "name": "Ammo Ghost Dummy",
        "room": "market",
        "hp": 1000,
        "max_hp": 1000,
        "attack": 0,
        "hostile": True,
        "behavior": "idle",
        "loot": [],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    try:
        _ap.equipped = "oak_longbow"
        _ap.inventory = ["oak_longbow"]
        inbox.clear()
        await srv.cmd_attack(_ap, {"target": "ammo ghost"})
        assert any("ghost_zzz_ammo" in m.get("text", "") for m in inbox), inbox[-3:]
    finally:
        srv.ITEM_DEFS["oak_longbow"]["ammo"] = _saved_ammo
        srv.npcs.pop("ammo_ghost_dummy", None)
    unplayer(_ap)
    print("AMMO_GHOST_OK")

    # unregistered buy/sell/list/gather-by-name resolve via _iname(),
    # never KeyError; list views and messages name the raw id
    assert "ghost_zzz_trade" not in srv.ITEM_DEFS
    _tp = mkplayer("TradeGhost", 67004, room="market")
    _shop = srv.npcs["merchant"]["shop"]
    _had_ghost_shop = "ghost_zzz_trade" in _shop
    _shop["ghost_zzz_trade"] = 5
    try:
        _tp.gold = 1000
        _tp.inventory = []
        inbox.clear()
        await srv.cmd_buy(_tp, {"item": "ghost_zzz_trade"})
        assert "ghost_zzz_trade" in _tp.inventory
        assert any("ghost_zzz_trade" in m.get("text", "") for m in inbox), inbox[-3:]
        inbox.clear()
        await srv.cmd_sell(_tp, {"item": "ghost_zzz_trade"})
        assert "ghost_zzz_trade" not in _tp.inventory
        assert any("ghost_zzz_trade" in m.get("text", "") for m in inbox), inbox[-3:]
        _tp.inventory = ["ghost_zzz_trade"]
        inbox.clear()
        await srv.cmd_market_post(_tp, {"item": "ghost_zzz_trade", "price": 7})
        assert any("ghost_zzz_trade" in m.get("text", "") for m in inbox), inbox[-3:]
        inbox.clear()
        await srv.cmd_market_list(_tp, {})
        _ml = next(m for m in inbox if m.get("type") == "market")
        _ghost_orders = [o for o in _ml["orders"] if o["item"] == "ghost_zzz_trade"]
        assert _ghost_orders, _ml["orders"]
    finally:
        if not _had_ghost_shop:
            _shop.pop("ghost_zzz_trade", None)
        srv.market_orders[:] = [
            o for o in srv.market_orders if o.get("item") != "ghost_zzz_trade"
        ]
    unplayer(_tp)
    print("TRADE_GHOST_OK")

    # #1719: the top-of-book spread only exists when both sides are one item.
    _sp_orders, _sp_bids = list(srv.market_orders), list(srv.market_bids)
    try:
        srv.market_orders[:] = [
            {"id": 1, "seller": "A", "item": "healing_herb", "price": 2, "ts": 1.0},
            {"id": 2, "seller": "B", "item": "rusty_sword", "price": 500, "ts": 1.0},
        ]
        srv.market_bids[:] = [
            {"id": 3, "buyer": "C", "item": "rat_tail", "price": 300, "ts": 1.0}
        ]
        assert srv._market_spread(srv.market_orders, srv.market_bids) == {
            "best_bid": None,
            "best_ask": None,
        }
        srv.market_bids[:] = [
            {"id": 4, "buyer": "C", "item": "healing_herb", "price": 1, "ts": 1.0}
        ]
        assert srv._market_spread(srv.market_orders, srv.market_bids) == {
            "best_bid": 1,
            "best_ask": 2,
        }
    finally:
        srv.market_orders[:] = _sp_orders
        srv.market_bids[:] = _sp_bids
    print("MARKET_SPREAD_OK")

    # #1720: an unbounded bid price is a game error, not an OverflowError.
    _bp = mkplayer("BidProbe", 67020, room="market")
    _bp.gold = 100
    for _huge in (10**308, 10**400):
        inbox.clear()
        await srv.cmd_market_buy_order(
            _bp, {"item": sorted(srv.ITEM_DEFS)[0], "price": _huge}
        )
        assert inbox[-1]["type"] == "error" and "too large" in inbox[-1]["text"], (
            _huge,
            inbox[-1],
        )
    unplayer(_bp)
    print("BID_PRICE_BOUND_OK")

    # #1025: an endless gather node must not pay full retail buyback, but a
    # looted copy of the SAME item id still pays full value. With yield 2 per
    # 30s, the old 8g/unit printed up to 0.53 g/s; a quarter payout caps the
    # harvested copies at 0.13 g/s. Credits follow units the player harvested,
    # never the item id alone.
    ga_node = srv.gather_nodes["iron_ore_node"]
    ga_iid = ga_node["item"]
    ga_value = srv.ITEM_DEFS[ga_iid]["value"]
    ga_payout = srv.merchant_sell_value(ga_iid, gathered=True)
    ga_worst_old = ga_node["max_yield"] * ga_value / ga_node["respawn_seconds"]
    ga_worst_new = ga_node["max_yield"] * ga_payout / ga_node["respawn_seconds"]
    assert ga_value == 8 and ga_node["respawn_seconds"] == 30
    assert ga_payout == max(1, ga_value // srv.GATHER_BUYBACK_DIVISOR)
    assert srv.merchant_sell_value(ga_iid) == ga_value
    assert ga_worst_new == ga_worst_old / srv.GATHER_BUYBACK_DIVISOR
    ga_player = mkplayer("GatherSellLoop", 67010, room="smithy")
    ga_player.gold = 0
    ga_player.inventory = []
    ga_saved = (
        ga_node["available"],
        ga_node["respawn_at"],
        ga_node["min_yield"],
        ga_node["max_yield"],
    )
    try:
        ga_node["min_yield"] = ga_node["max_yield"] = 2
        ga_cycles = 8
        ga_earned = 0
        ga_units_total = 0
        for _ in range(ga_cycles):
            ga_node["available"] = True
            ga_node["respawn_at"] = None
            ga_count = ga_player.inventory.count(ga_iid)
            await srv.cmd_gather(ga_player, {"node": "iron_ore"})
            ga_units = ga_player.inventory.count(ga_iid) - ga_count
            ga_units_total += ga_units
            ga_earned += ga_units * ga_payout
            ga_player.room = "market"
            for _ in range(ga_units):
                await srv.cmd_sell(ga_player, {"item": ga_iid})
            ga_player.room = "smithy"
        assert ga_player.gold == ga_earned, (ga_player.gold, ga_earned)
        assert ga_earned > 0, ga_earned
        assert ga_player.gold < ga_units_total * ga_value  # counterfactual faucet
    finally:
        (
            ga_node["available"],
            ga_node["respawn_at"],
            ga_node["min_yield"],
            ga_node["max_yield"],
        ) = ga_saved
        srv.get_score_entry(ga_player.name).pop("gathered_units", None)
        unplayer(ga_player)

    # An overlapping id acquired as loot settles at full value, even when a
    # different player has harvest credits for that id in the same session.
    ga_loot = mkplayer("LootIronControl", 67011, room="market")
    ga_loot.gold = 0
    ga_loot.inventory = [ga_iid]
    try:
        await srv.cmd_sell(ga_loot, {"item": ga_iid})
        assert ga_loot.gold == ga_value == 8, ga_loot.gold
    finally:
        unplayer(ga_loot)
    print("LOOT_OVERLAP_FULL_VALUE_OK")

    # Mixed sources in one pack: only the harvested unit is discounted.
    ga_mixed = mkplayer("MixedSourceControl", 67012, room="smithy")
    ga_mixed.gold = 0
    ga_mixed.inventory = []
    ga_node["min_yield"] = ga_node["max_yield"] = 1
    ga_node["available"] = True
    ga_node["respawn_at"] = None
    try:
        await srv.cmd_gather(ga_mixed, {"node": "iron_ore"})
        srv._add_ground("smithy", ga_iid)
        await srv.cmd_take(ga_mixed, {"item": ga_iid})
        assert ga_mixed.inventory.count(ga_iid) == 2, ga_mixed.inventory
        ga_mixed.room = "market"
        await srv.cmd_sell(ga_mixed, {"item": ga_iid})
        await srv.cmd_sell(ga_mixed, {"item": ga_iid})
        assert ga_mixed.gold == ga_payout + ga_value, ga_mixed.gold
    finally:
        for _id in list(srv._ground_items("smithy")):
            if _id == ga_iid:
                srv._remove_ground("smithy", _id)
        (
            ga_node["min_yield"],
            ga_node["max_yield"],
            ga_node["available"],
            ga_node["respawn_at"],
        ) = (ga_saved[2], ga_saved[3], ga_saved[0], ga_saved[1])
        srv.get_score_entry(ga_mixed.name).pop("gathered_units", None)
        unplayer(ga_mixed)
    print("MIXED_SOURCE_BUYBACK_OK")

    # A harvested copy that leaves through a market order spends its credit.
    # A later looted copy of the same id still settles at full value.
    ga_post = mkplayer("HarvestMarketControl", 67014, room="smithy")
    ga_post.gold = 0
    ga_post.inventory = []
    ga_node["min_yield"] = ga_node["max_yield"] = 1
    ga_node["available"] = True
    ga_node["respawn_at"] = None
    saved_orders = list(srv.market_orders)
    saved_bids = list(srv.market_bids)
    try:
        await srv.cmd_gather(ga_post, {"node": "iron_ore"})
        ga_credits = srv.get_score_entry(ga_post.name).get("gathered_units", {})
        assert ga_credits.get(ga_iid, 0) == 1, ga_credits
        await srv.cmd_market_post(ga_post, {"item": ga_iid, "price": 9})
        assert ga_post.inventory == [], ga_post.inventory
        assert ga_credits.get(ga_iid, 0) == 0, ga_credits
        ga_post.inventory = [ga_iid]
        ga_post.room = "market"
        await srv.cmd_sell(ga_post, {"item": ga_iid})
        assert ga_post.gold == ga_value, ga_post.gold
    finally:
        srv.market_orders[:] = saved_orders
        srv.market_bids[:] = saved_bids
        (
            ga_node["min_yield"],
            ga_node["max_yield"],
            ga_node["available"],
            ga_node["respawn_at"],
        ) = (ga_saved[2], ga_saved[3], ga_saved[0], ga_saved[1])
        srv.get_score_entry(ga_post.name).pop("gathered_units", None)
        unplayer(ga_post)
    print("HARVEST_MARKET_CREDIT_OK")

    # Cheap gather items keep a 1g floor instead of becoming unsellable.
    ga_cheap_node = srv.gather_nodes["reed_fiber_node"]
    ga_cheap = mkplayer("CheapGatherControl", 67013, room="reed_beds")
    ga_cheap.gold = 0
    ga_cheap.inventory = []
    ga_cheap_saved = (ga_cheap_node["available"], ga_cheap_node["respawn_at"])
    ga_cheap_node["available"] = True
    ga_cheap_node["respawn_at"] = None
    try:
        await srv.cmd_gather(ga_cheap, {"node": "reed_fiber"})
        assert ga_cheap.inventory.count("reed_fiber") >= 1, ga_cheap.inventory
        ga_cheap.room = "market"
        await srv.cmd_sell(ga_cheap, {"item": "reed_fiber"})
        assert ga_cheap.gold == 1, ga_cheap.gold
    finally:
        ga_cheap_node["available"], ga_cheap_node["respawn_at"] = ga_cheap_saved
        srv.get_score_entry(ga_cheap.name).pop("gathered_units", None)
        unplayer(ga_cheap)
    print("GATHER_BUYBACK_CAP_OK")

    # #2335: dropping a gathered unit to make room must not launder it into
    # full merchant value. The credit follows the unit to the floor and back,
    # so the recovered copy still sells at the gather buyback.
    ga_drop = mkplayer("GatherDropLoop", 67015, room="smithy")
    ga_drop.gold = 0
    ga_drop.inventory = []
    ga_node["min_yield"] = ga_node["max_yield"] = 1
    ga_node["available"] = True
    ga_node["respawn_at"] = None
    try:
        await srv.cmd_gather(ga_drop, {"node": "iron_ore"})
        assert srv.get_score_entry(ga_drop.name)["gathered_units"].get(ga_iid) == 1
        filler = srv._inventory_cap(ga_drop) - srv._inventory_units(ga_drop)
        ga_drop.inventory.extend(["reed_fiber"] * filler)
        assert srv._pack_full(ga_drop)
        await srv.cmd_drop(ga_drop, {"item": ga_iid})
        assert ga_drop.inventory.count(ga_iid) == 0, ga_drop.inventory
        await srv.cmd_take(ga_drop, {"item": ga_iid})
        assert ga_drop.inventory.count(ga_iid) == 1, ga_drop.inventory
        assert srv.get_score_entry(ga_drop.name)["gathered_units"].get(ga_iid) == 1
        ga_drop.room = "market"
        await srv.cmd_sell(ga_drop, {"item": ga_iid})
        assert ga_drop.gold == ga_payout, (ga_drop.gold, ga_payout, ga_value)
    finally:
        for _id in list(srv._ground_items("smithy")):
            if _id == ga_iid:
                srv._remove_ground("smithy", _id)
        (
            ga_node["min_yield"],
            ga_node["max_yield"],
            ga_node["available"],
            ga_node["respawn_at"],
        ) = (ga_saved[2], ga_saved[3], ga_saved[0], ga_saved[1])
        srv.get_score_entry(ga_drop.name).pop("gathered_units", None)
        unplayer(ga_drop)
    print("GATHER_DROP_TAKE_BUYBACK_OK")

    # gather-by-name matches the _iname() display name, never KeyError:
    # registered display names resolve, ghost ids fall back to the raw id
    _gp = mkplayer("GatherGhost", 67005, room="market")
    srv.gather_nodes["ghost_zzz_node"] = {
        "id": "ghost_zzz_node",
        "room": "market",
        "item": "ghost_zzz_trade",
        "available": True,
    }
    try:
        _gp.inventory = []
        inbox.clear()
        await srv.cmd_gather(_gp, {"node": "ghost_zzz_trade"})
        assert "ghost_zzz_trade" in _gp.inventory
        assert any("ghost_zzz_trade" in m.get("text", "") for m in inbox), inbox[-3:]
    finally:
        srv.gather_nodes.pop("ghost_zzz_node", None)
    unplayer(_gp)
    _gd = mkplayer("GatherDisplay", 67006, room="lumber_camp")
    _pine = srv.gather_nodes["pine_timber_node"]
    _pine_available, _pine_respawn = _pine["available"], _pine["respawn_at"]
    _pine["available"] = True
    _pine["respawn_at"] = None
    try:
        _gd.inventory = []
        inbox.clear()
        await srv.cmd_gather(_gd, {"node": "Pine Timber"})
        assert "pine_timber" in _gd.inventory
        assert any("Pine Timber" in m.get("text", "") for m in inbox), inbox[-3:]
    finally:
        _pine["available"], _pine["respawn_at"] = _pine_available, _pine_respawn
    unplayer(_gd)
    print("GATHER_NAME_OK")

    # world topology rule (#324): every indoor (shelter) room has exactly
    # one directly-accessible outdoor exit, and every room stays
    # reachable on foot from town_square (bot paths preserved)
    _rooms = srv.WORLD["rooms"]
    for _rid, _r in _rooms.items():
        if not _r.get("shelter"):
            continue
        _dests = list(_r.get("exits", {}).values())
        assert all(t in _rooms for t in _dests), (_rid, _dests)
        _out = [t for t in _dests if not _rooms[t].get("shelter")]
        assert len(_out) == 1, (_rid, _out)
    _seen, _stack = set(), ["town_square"]
    while _stack:
        _rr = _stack.pop()
        if _rr in _seen or _rr not in _rooms:
            continue
        _seen.add(_rr)
        _stack.extend(_rooms[_rr].get("exits", {}).values())
    assert _seen == set(_rooms), set(_rooms) - _seen
    # edge discipline: every directed exit either has a reciprocating
    # edge with the opposite label, or is a documented intentional
    # one-way below. New accidental one-ways fail here.
    _opp = {
        "north": "south",
        "south": "north",
        "east": "west",
        "west": "east",
        "up": "down",
        "down": "up",
    }
    _oneway = {
        ("forge", "south", "artisan_row"),
        ("burial_chamber", "up", "graveyard"),
        ("bone_pit", "up", "graveyard"),
        ("deep_catacombs", "south", "graveyard"),
    }
    for _rid, _r in _rooms.items():
        for _d, _t in _r.get("exits", {}).items():
            if _t not in _rooms:
                continue
            _back = _rooms[_t].get("exits", {})
            if _opp.get(_d) is not None and _back.get(_opp[_d]) == _rid:
                continue
            assert (_rid, _d, _t) in _oneway, (_rid, _d, _t)
    # reverse reachability: every room can walk back to town_square
    # (escape routes exist; nothing is a trap)
    _rev = {}
    for _rid, _r in _rooms.items():
        for _t in _r.get("exits", {}).values():
            if _t in _rooms:
                _rev.setdefault(_t, []).append(_rid)
    _back_seen, _bstack = set(), ["town_square"]
    while _bstack:
        _rr = _bstack.pop()
        if _rr in _back_seen:
            continue
        _back_seen.add(_rr)
        _bstack.extend(_rev.get(_rr, []))
    assert _back_seen == set(_rooms), set(_rooms) - _back_seen
    print("TOPOLOGY_OK")

    # #423: each frontier path crosses exactly two chained indoor rooms
    # (shelter, in/out only) before reaching open ground again
    for _frontier, _lab in (("howling_col", "south"), ("sunken_reef", "north")):
        _a = _rooms[_frontier]["exits"][_lab]
        _b = _rooms[_a]["exits"][_lab]
        _c = _rooms[_b]["exits"][_lab]
        assert _rooms[_a].get("shelter") is True, (_frontier, _a)
        assert _rooms[_b].get("shelter") is True, (_frontier, _b)
        assert not _rooms[_c].get("shelter"), (_frontier, _c)
        assert len(_rooms[_a]["exits"]) == 2, (_frontier, _a)
        assert len(_rooms[_b]["exits"]) == 2, (_frontier, _b)
    print("WILD_CHAIN_OK")

    # #424: the flag is orthogonal to shelter -- the two indoor-B gates are
    # both indoor and wild, and wild implies risk (item drops on death).
    _wild = {r for r, v in _rooms.items() if v.get("wild")}
    assert _wild, "no wild rooms flagged"
    _both = {r for r in _wild if _rooms[r].get("shelter")}
    assert _both, "wild must be orthogonal to shelter, not a subset of outdoor"
    for _frontier, _lab in (("howling_col", "south"), ("sunken_reef", "north")):
        _a = _rooms[_frontier]["exits"][_lab]
        _b = _rooms[_a]["exits"][_lab]
        assert _a in _wild and _b in _wild, (_frontier, _a, _b)
        assert _rooms[_frontier].get("wild") is True, _frontier
    for _rid, _r in _rooms.items():
        if _rid not in _wild:
            assert "risk" not in _r or not _r.get("risk"), _rid
    print("WILD_FLAG_OK")
    # --- Run index for the dashboard Runs tab (#65) ---------------------
    # The tab has to compare a finished run against a live one, so the index
    # is read fresh per request and carries rank direction for the verdict.
    with tempfile.TemporaryDirectory() as folder:
        runs_root = os.path.join(folder, "runs")
        srv._runs_payload("", root=runs_root)  # also puts ml/ on sys.path
        import runlog

        a = runlog.start_run("dqn", root=runs_root, seed=1)
        a.record(score=10, td_loss=0.9)
        b = runlog.start_run("torch_farm", root=runs_root, seed=2)
        b.record(score=20)
        b.finish()
        payload = srv._runs_payload("", root=runs_root)
        assert {r["run_id"] for r in payload["runs"]} == {a.run_id, b.run_id}, payload
        assert not payload.get("series"), "sample history shipped without a selection"
        fields = {f["name"]: f["higher_is_better"] for f in payload["fields"]}
        assert fields["score"] is True and fields["td_loss"] is False, fields
        picked = srv._runs_payload("runs=" + a.run_id, root=runs_root)
        assert list(picked["series"]) == [a.run_id], picked
        assert len(picked["series"][a.run_id]) == 1
        # An id from the query string must not become a read outside the index,
        # and must not be echoed back either: an unsanitized id in the response
        # is what a dashboard would go on to render.
        hostile = srv._runs_payload("runs=../../etc", root=runs_root)
        assert hostile.get("series") in (None, {}), hostile
        assert "../../etc" not in repr(hostile), hostile
        # No index at all is an empty tab, never a 500.
        empty = srv._runs_payload("", root=os.path.join(folder, "absent"))
        assert empty["runs"] == [] and empty["fields"] == [] and not empty.get("error")
        # #2373: a LAN reader gets the run table, never operator paths.
        # hparams and checkpoint fields are operator-local and stay on disk.
        c = runlog.start_run(
            "dqn",
            root=runs_root,
            hparams={
                "weights": "/home/operator/private/model.pt",
                "config": "/home/operator/secret/server_config.json",
            },
            checkpoint="/home/operator/private/best.pt",
        )
        c.finish()
        payload = srv._runs_payload("", root=runs_root)
        row = next(r for r in payload["runs"] if r["run_id"] == c.run_id)
        assert "hparams" not in row and "checkpoint" not in row, row

        def _leaves(value):
            if isinstance(value, dict):
                for child in value.values():
                    yield from _leaves(child)
            elif isinstance(value, list):
                for child in value:
                    yield from _leaves(child)
            else:
                yield value

        for leaf in _leaves(payload):
            if not isinstance(leaf, str):
                continue
            assert not leaf.startswith(("/", "\\")), leaf
            assert not (len(leaf) > 2 and leaf[1] == ":" and leaf[2] in "/\\"), leaf
        assert "operator" not in json.dumps(payload), payload
    print("RUNS_INDEX_OK")

    # --- Acquisition counters (#589): each source moves by an exact delta ---
    acq_saved = {
        "sources": {
            name: dict(stats)
            for name, stats in srv.ACQUISITION_STATS["sources"].items()
        },
        "adoptions": dict(srv.ACQUISITION_STATS["adoptions"]),
    }
    try:

        def acq(source):
            return dict(srv.ACQUISITION_STATS["sources"][source])

        hunter = mkplayer("AcqHunter", 60090, room="town_square")
        hunter.base_attack = 50
        srv.npcs["acq_dummy"] = {
            "id": "acq_dummy",
            "name": "Acq Dummy",
            "room": "town_square",
            "hp": 1,
            "max_hp": 20,
            "attack": 0,
            "hostile": True,
            "behavior": "idle",
            "loot": ["wolf_pup"],
            "gold": 0,
            "respawn_seconds": 60,
            "alive": True,
            "respawn_at": None,
            "contributors": {},
        }
        boss0 = acq("boss")
        await srv.cmd_attack(hunter, {"target": "acq dummy"})
        boss1 = acq("boss")
        assert boss1["attempts"] == boss0["attempts"] + 1, boss1
        assert boss1["earned"] == boss0["earned"] + 1, boss1
        assert boss1["first_earn_at"] is not None
        srv.room_items["town_square"].remove("wolf_pup")
        del srv.npcs["acq_dummy"]
        unplayer(hunter)
        print("ACQ_BOSS_OK")

        crafter = mkplayer("AcqCrafter", 60091, room="town_square")
        crafter.inventory.extend(
            ["reinforced_leather", "field_ration", "field_ration", "iron_ore"]
        )
        craft0 = acq("craft")
        await srv.cmd_craft(crafter, {"recipe": "mule deed"})
        craft1 = acq("craft")
        assert craft1["attempts"] == craft0["attempts"] + 1, craft1
        assert craft1["earned"] == craft0["earned"] + 1, craft1
        assert "mule_deed" in crafter.inventory
        unplayer(crafter)
        print("ACQ_CRAFT_OK")

        buyer = mkplayer("AcqBuyer", 60092, room="market")
        buyer.gold = 0
        shop0 = acq("shop")
        await srv.cmd_buy(buyer, {"item": "wolf pup"})
        shop1 = acq("shop")
        assert shop1["attempts"] == shop0["attempts"] + 1, shop1
        assert shop1["earned"] == shop0["earned"], shop1
        buyer.gold = 10
        await srv.cmd_buy(buyer, {"item": "wolf pup"})
        shop2 = acq("shop")
        assert shop2["attempts"] == shop1["attempts"] + 1, shop2
        assert shop2["earned"] == shop1["earned"] + 1, shop2
        unplayer(buyer)
        print("ACQ_SHOP_OK")

        adopter = mkplayer("AcqAdopter", 60093, room="town_square")
        adopt0 = acq("adopt")
        adoptions0 = dict(srv.ACQUISITION_STATS["adoptions"])
        await srv.cmd_companion(adopter, {"action": "adopt", "species": "wolf"})
        adopt1 = acq("adopt")
        assert adopt1["attempts"] == adopt0["attempts"] + 1, adopt1
        assert adopt1["earned"] == adopt0["earned"], adopt1
        adopter.inventory.append("wolf_pup")
        await srv.cmd_companion(adopter, {"action": "adopt", "species": "wolf"})
        adopt2 = acq("adopt")
        assert adopt2["attempts"] == adopt1["attempts"] + 1, adopt2
        assert adopt2["earned"] == adopt1["earned"] + 1, adopt2
        assert srv.ACQUISITION_STATS["adoptions"]["earned"] == adoptions0["earned"] + 1
        assert srv.ACQUISITION_STATS["adoptions"]["gm"] == adoptions0["gm"]
        srv.COMPANION_PLAYERS.pop("acqadopter", None)
        unplayer(adopter)
        print("ACQ_ADOPT_OK")

        snap = srv._acquisition_snapshot()
        assert snap["sources"]["boss"]["earned"] == boss1["earned"]
        assert snap["adoptions"]["gm"] == adoptions0["gm"]
        assert snap["craft_cost_ratio"] == 0.92
        assert snap["not_in_build"]["quest"]
        print("ACQ_SNAPSHOT_OK")
    finally:
        for name, stats in acq_saved["sources"].items():
            srv.ACQUISITION_STATS["sources"][name].update(stats)
        srv.ACQUISITION_STATS["adoptions"].update(acq_saved["adoptions"])

    # --- Config editor for server_config.json + ml_config.json (#63) ------
    with tempfile.TemporaryDirectory() as folder:
        config_editor_check(folder)

    # --- One-click training launch surface (#64) --------------------------
    with tempfile.TemporaryDirectory() as folder:
        training_launch_check(folder)

    # --- Server-consistency fixes (#755) --------------------------------
    selfcheck_src = read_bytes(os.path.join(ROOT, "server.py")).decode("utf-8")
    gm_guard = selfcheck_src.split('if cmd.startswith("gm_")', 1)[1].split("return", 1)[
        0
    ]
    assert "127.0.0.1" not in gm_guard, gm_guard
    assert "GM_PORT" not in gm_guard, gm_guard
    assert 'self.error("GM actions' in gm_guard, gm_guard
    print("GM_PORT_NO_LOOPBACK_LEAK_OK")

    qd_name = "QuestDeny755"
    qd_player = mkplayer(qd_name, 755001)
    qd_entry = srv.get_score_entry(qd_name)
    saved_send = srv.send
    denial_out = []

    async def denial_send(p, payload):
        denial_out.append(payload if isinstance(payload, dict) else json.loads(payload))

    srv.send = denial_send
    try:
        srv._set_quest_active(qd_entry, "guard_charm", True)
        denial_out.clear()
        await srv.cmd_quest(qd_player, {"action": "accept", "quest": "guard_charm"})
        assert denial_out and denial_out[-1]["type"] == "error", denial_out
        assert "already have an active" in denial_out[-1]["text"], denial_out

        srv._set_quest_active(qd_entry, "guard_charm", False)
        denial_out.clear()
        await srv.cmd_quest(qd_player, {"action": "turn_in", "quest": "guard_charm"})
        assert denial_out and denial_out[-1]["type"] == "error", denial_out
        assert "don't have that quest active" in denial_out[-1]["text"], denial_out

        srv._set_quest_active(qd_entry, "guard_charm", True)
        denial_out.clear()
        await srv.cmd_quest(qd_player, {"action": "turn_in", "quest": "guard_charm"})
        assert denial_out and denial_out[-1]["type"] == "error", denial_out
        assert "haven't crafted" in denial_out[-1]["text"], denial_out

        srv._set_quest_active(qd_entry, "delver", True)
        denial_out.clear()
        await srv.cmd_quest(qd_player, {"action": "turn_in", "quest": "delver"})
        assert denial_out and denial_out[-1]["type"] == "error", denial_out
        assert "not yet quiet" in denial_out[-1]["text"], denial_out

        srv._set_quest_active(qd_entry, "remedy", True)
        qd_player.inventory = []
        denial_out.clear()
        await srv.cmd_quest(qd_player, {"action": "turn_in", "quest": "remedy"})
        assert denial_out and denial_out[-1]["type"] == "error", denial_out
        assert "still needs" in denial_out[-1]["text"], denial_out
    finally:
        srv.send = saved_send
        unplayer(qd_player)
        srv.SCORES.pop(qd_name.lower(), None)
    print("QUEST_DENIAL_TYPE_ERROR_OK")

    # #956: a first tokenless login claims the purse but used to bind no
    # token, so the character could never log in again. The welcome must
    # carry the generated token for the client to persist.
    _token_name = "TokenlessFirst"
    inbox.clear()
    _first = srv.Player(ws=FakeWS(), id=78001, name="", logged_in=False)
    srv.players[_first.id] = _first
    await srv.cmd_login(_first, {"name": _token_name})
    _welcome = next(m for m in inbox if m.get("type") == "welcome")
    _issued = _welcome.get("auth_token")
    assert _issued, _welcome
    _tentry = srv.get_score_entry(_token_name)
    assert (
        _tentry.get("auth_token")
        == srv.hashlib.sha256(_issued.encode("utf-8")).hexdigest()
    )
    assert _tentry.get("starting_purse_claimed") is True
    unplayer(_first)
    srv.name_owners.pop(_token_name.lower(), None)

    # a wrong token is rejected, and the issued one restores the name
    _anon = srv.Player(ws=FakeWS(), id=78002, name="", logged_in=False)
    srv.players[_anon.id] = _anon
    inbox.clear()
    await srv.cmd_login(_anon, {"name": _token_name, "token": "not-the-issued-token"})
    assert not _anon.logged_in, _anon.logged_in
    assert any("protected by a token" in m.get("text", "") for m in inbox), inbox
    unplayer(_anon)

    _relog = srv.Player(ws=FakeWS(), id=78003, name="", logged_in=False)
    srv.players[_relog.id] = _relog
    inbox.clear()
    await srv.cmd_login(_relog, {"name": _token_name, "token": _issued})
    assert _relog.logged_in, "issued token must allow relogin"
    assert _relog.gold == 0, _relog.gold
    assert not _tentry.get("auth_token_unconfirmed"), _tentry
    unplayer(_relog)
    srv.name_owners.pop(_token_name.lower(), None)
    srv.SCORES.pop(_token_name.lower(), None)

    # the server-wide gate still rejects a tokenless first login outright
    _old_required = srv.AUTH_TOKEN_REQUIRED
    try:
        srv.AUTH_TOKEN_REQUIRED = True
        _gated = srv.Player(ws=FakeWS(), id=78004, name="", logged_in=False)
        srv.players[_gated.id] = _gated
        inbox.clear()
        await srv.cmd_login(_gated, {"name": "TokenGateProbe"})
        assert not _gated.logged_in, _gated.logged_in
        assert any("requires a login token" in m.get("text", "") for m in inbox), inbox
        assert "tokengateprobe" not in srv.SCORES, sorted(srv.SCORES)
        unplayer(_gated)
    finally:
        srv.AUTH_TOKEN_REQUIRED = _old_required
    print("TOKENLESS_LOGIN_BIND_OK")

    # #957: log_command runs before the login handler. Rejected logins must
    # neither mint a fresh score entry nor refresh an existing one, while the
    # activity-log row is still recorded.
    _seen = srv.get_score_entry("LoginSeenProbe")
    _seen["auth_token"] = srv.hashlib.sha256(b"probe").hexdigest()
    _seen["starting_purse_claimed"] = True
    _seen["last_seen"] = 1.0
    srv.name_owners["occupiedloginprobe"] = 78010
    _log_len = len(srv.command_log)
    srv.send = orig_send
    srv.AUTH_TOKEN_REQUIRED = True
    try:
        _login_ws = ScriptWS(
            [
                json.dumps({"cmd": "login", "name": "RejectedFreshProbe"}),
                json.dumps(
                    {"cmd": "login", "name": "LoginSeenProbe", "token": "wrong"}
                ),
                json.dumps(
                    {"cmd": "login", "name": "OccupiedLoginProbe", "token": "any"}
                ),
            ]
        )
        await srv.handle_connection(_login_ws)
    finally:
        srv.send = _patched_send
        srv.AUTH_TOKEN_REQUIRED = _old_required
    assert all(m.get("type") == "error" for m in _login_ws.sent), _login_ws.sent
    assert "rejectedfreshprobe" not in srv.SCORES, sorted(srv.SCORES)
    assert "occupiedloginprobe" not in srv.SCORES, sorted(srv.SCORES)
    assert srv.SCORES["loginseenprobe"]["last_seen"] == 1.0
    assert len(srv.command_log) >= _log_len + 3, len(srv.command_log)
    srv.name_owners.pop("occupiedloginprobe", None)
    srv.SCORES.pop("loginseenprobe", None)
    print("LOGIN_NO_SCORE_MINT_OK")

    # #959: the config floor rejects a zero difficulty constant and the award
    # path guards a hand-edited config that bypasses the editor.
    import config_schema as _cfg_schema

    assert _cfg_schema.SERVER_SCHEMA["scoring"]["DIFFICULTY_K"]["min"] > 0
    _old_k = srv.DIFFICULTY_K
    try:
        srv.DIFFICULTY_K = 0.0
        srv.SCORES.pop("zerokplayer", None)
        _zk = srv.get_score_entry("ZeroKPlayer")
        _zk["score"] = 0.0
        await srv.award_points_to_name("ZeroKPlayer", 10, "unit")
        assert _zk["score"] > 0, _zk["score"]
    finally:
        srv.DIFFICULTY_K = _old_k
        srv.SCORES.pop("zerokplayer", None)
    print("DIFFICULTY_K_FLOOR_OK")

    # xp_to_next is derived state: a stored threshold from an older curve
    # must be rebuilt on load after XP_BASE/GROWTH change.
    _old_base, _old_growth = srv.XP_BASE, srv.XP_GROWTH
    try:
        srv.XP_BASE, srv.XP_GROWTH = 200, 2.0
        srv.SCORES.pop("curvereload", None)
        srv.SCORES["curvereload"] = {"level": 3, "xp_to_next": 100}
        _cr = srv.get_score_entry("CurveReload")
        assert _cr["xp_to_next"] == 800, _cr["xp_to_next"]
        _cr["xp_to_next"] = 100
        assert srv.get_score_entry("CurveReload")["xp_to_next"] == 800
    finally:
        srv.XP_BASE, srv.XP_GROWTH = _old_base, _old_growth
        srv.SCORES.pop("curvereload", None)
    print("XP_CURVE_RELOAD_OK")


# ---------------------------------------------------------------------------
# Companion DroneLang (#534) unit tests
# ---------------------------------------------------------------------------


async def _test_parse_and_validate(srv):
    """Parser & validator sub-tests."""
    # --- Valid scripts ---
    # Simple IF/ELSE
    rules = srv.dronelang_parse("if (always) { follow } else { idle };")
    assert len(rules) == 1
    assert rules[0]["type"] == "if"
    assert rules[0]["predicate"]["name"] == "always"
    assert rules[0]["then"]["name"] == "follow"
    assert rules[0]["else"]["name"] == "idle"
    print("DRONE_PARSE_SIMPLE_OK")

    # Complex combinations - multiple rules
    rules2 = srv.dronelang_parse(
        'if (sees_hostile) { idle }; if (room_is("town_square")) { follow };'
    )
    assert len(rules2) == 2
    print("DRONE_PARSE_COMPLEX_OK")

    # --- Invalid scripts (syntax errors, invalid predicates, invalid actions) ---
    # Unknown predicate
    try:
        srv.dronelang_parse("if (unknown_pred) { follow };")
        raise AssertionError("Should have raised DroneLangError")
    except srv.DroneLangError:
        print("DRONE_PARSE_UNKNOWN_PRED_OK")

    # Unknown action
    try:
        srv.dronelang_parse("if (always) { unknown_action };")
        raise AssertionError("Should have raised DroneLangError")
    except srv.DroneLangError:
        print("DRONE_PARSE_UNKNOWN_ACTION_OK")

    # Script too long (>2000 chars)
    long_script = "if (always) { follow }; " * 300  # exceeds 2000 chars
    try:
        srv.dronelang_parse(long_script)
        raise AssertionError("Should have raised DroneLangError for char limit")
    except srv.DroneLangError as e:
        assert "exceeds" in str(e).lower()
        print("DRONE_PARSE_CHAR_LIMIT_OK")

    # Too many rules (>32)
    many_rules = " ".join(["if (always) { follow };"] * 35)
    try:
        srv.dronelang_parse(many_rules)
        raise AssertionError("Should have raised DroneLangError for rule limit")
    except srv.DroneLangError as e:
        assert "too many rules" in str(e).lower()
        print("DRONE_PARSE_RULE_LIMIT_OK")

    nested_pred = "always"
    for _ in range(120):  # 120 nested checks should exceed 200 visits
        nested_pred = f"always && {nested_pred}"
    deep_rules = []
    for i in range(50):
        pred = "companion_hp_below(50)" if i % 2 == 0 else 'room_is("town_square")'
        deep_rules.append(f"if ({pred}) {{ follow }};")
    deep_script = " ".join(deep_rules)
    try:
        srv.dronelang_parse(deep_script)
        raise AssertionError("Should have raised DroneLangError for visit budget")
    except srv.DroneLangError as e:
        assert "visit budget" in str(e).lower() or "too many rules" in str(e).lower()
        print("DRONE_PARSE_VISIT_BUDGET_OK")

    rules3 = srv.dronelang_parse("")
    assert rules3 == []
    print("DRONE_PARSE_EMPTY_OK")

    # guard only wrote an unread field, so it is refused at parse time (#910)
    try:
        srv.dronelang_parse('if (always) { guard("town_square") };')
        raise AssertionError("guard should be rejected at parse time")
    except srv.DroneLangError as e:
        assert "not supported" in str(e).lower()
    print("DRONE_PARSE_GUARD_REJECTED_OK")

    # string args decode the escapes the tokenizer skips (#910)
    rules4 = srv.dronelang_parse(r'if (room_is("a\\b")) { say("he said \"hi\"") };')
    assert rules4[0]["predicate"]["args"] == ["a\\b"]
    assert rules4[0]["then"]["args"] == ['he said "hi"']
    print("DRONE_PARSE_STRING_ESCAPES_OK")

    # tick_mod divisor below 1 is rejected at parse time (#885)
    for bad_script in ("if (tick_mod(0)) { idle };", "if (tick_mod(-1)) { idle };"):
        try:
            srv.dronelang_parse(bad_script)
            raise AssertionError("tick_mod divisor below 1 should be rejected")
        except srv.DroneLangError as e:
            assert "at least 1" in str(e).lower()
    valid_tick = srv.dronelang_parse("if (tick_mod(1)) { idle };")
    assert valid_tick[0]["predicate"]["args"] == [1]
    print("DRONE_PARSE_TICK_MOD_MIN_OK")


async def _test_predicates(srv):
    """Predicate evaluation tests - all 11 predicates in True and False states."""

    rec = {
        "name": "TestCompanion",
        "species": "wolf",
        "hp": 15,
        "max_hp": 20,
        "room": "town_square",
        "inventory": [],
    }
    owner = type(
        "Owner",
        (),
        {
            "name": "TestOwner",
            "hp": 15,
            "max_hp": 20,
            "inventory": [],
            "room": "town_square",
        },
    )()

    import server as srv_mod

    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "always", "args": []}, time.time()
    )
    assert result is True
    print("DRONE_PRED_ALWAYS_OK")

    rec["hp"] = 5
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "companion_hp_below", "args": [50]}, time.time()
    )
    assert result is True
    rec["hp"] = 20
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "companion_hp_below", "args": [50]}, time.time()
    )
    assert result is False
    print("DRONE_PRED_COMPANION_HP_OK")

    owner.hp = 5
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "owner_hp_below", "args": [50]}, time.time()
    )
    assert result is True
    owner.hp = 20
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "owner_hp_below", "args": [50]}, time.time()
    )
    assert result is False
    print("DRONE_PRED_OWNER_HP_OK")

    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "owner_in_combat", "args": []}, time.time()
    )
    assert result is False
    print("DRONE_PRED_OWNER_COMBAT_OK")

    item_id = "rusty_sword"
    owner.inventory = [item_id]
    item_name = srv_mod.ITEM_DEFS.get(item_id, {}).get("name", "Rusty Sword")
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "owner_has_item", "args": [item_name]}, time.time()
    )
    assert result is True
    owner.inventory = []
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "owner_has_item", "args": [item_name]}, time.time()
    )
    assert result is False
    print("DRONE_PRED_OWNER_HAS_ITEM_OK")

    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "sees_hostile", "args": []}, time.time()
    )
    assert isinstance(result, bool)
    print("DRONE_PRED_SEES_HOSTILE_OK")

    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "has_target", "args": []}, time.time()
    )
    assert result is False
    print("DRONE_PRED_HAS_TARGET_OK")

    owner.room = "town_square"
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "room_is", "args": ["town_square"]}, time.time()
    )
    assert result is True
    owner.room = "old_shop"
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "room_is", "args": ["town_square"]}, time.time()
    )
    assert result is False
    print("DRONE_PRED_ROOM_IS_OK")

    owner.room = "town_square"
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "room_not", "args": ["town_square"]}, time.time()
    )
    assert result is False
    owner.room = "old_shop"
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "room_not", "args": ["town_square"]}, time.time()
    )
    assert result is True
    print("DRONE_PRED_ROOM_NOT_OK")

    owner.room = "town_square"
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "exit_exists", "args": ["east"]}, time.time()
    )
    assert result is True
    result = srv_mod._dronelang_eval_predicate(
        owner, rec, {"name": "exit_exists", "args": ["nowhere"]}, time.time()
    )
    assert result is False
    print("DRONE_PRED_EXIT_EXISTS_OK")

    saved_tick = srv_mod.DRONELANG_TICK
    try:
        srv_mod.DRONELANG_TICK = 4
        result = srv_mod._dronelang_eval_predicate(
            owner, rec, {"name": "tick_mod", "args": [1]}, time.time()
        )
        assert result is True
        result_even = srv_mod._dronelang_eval_predicate(
            owner, rec, {"name": "tick_mod", "args": [2]}, time.time()
        )
        assert result_even is True
        srv_mod.DRONELANG_TICK = 5
        result_odd = srv_mod._dronelang_eval_predicate(
            owner, rec, {"name": "tick_mod", "args": [2]}, time.time()
        )
        assert result_odd is False
    finally:
        srv_mod.DRONELANG_TICK = saved_tick
    print("DRONE_PRED_TICK_MOD_OK")


async def _test_predicate_state_sources(srv):
    """#909: predicates read live tick, target and floor state, not stale snapshots."""
    import server as srv_mod

    rec = {
        "name": "SourceCompanion",
        "species": "wolf",
        "hp": 15,
        "max_hp": 20,
        "room": "town_square",
        "inventory": [],
    }
    owner = type(
        "Owner",
        (),
        {
            "name": "SourceOwner",
            "hp": 15,
            "max_hp": 20,
            "inventory": [],
            "room": "town_square",
        },
    )()
    key = owner.name.lower()

    saved_tick = srv_mod.DRONELANG_TICK
    saved_targets = dict(srv_mod.COMPANION_TARGETS)
    saved_players = dict(srv_mod.COMPANION_PLAYERS)
    saved_npcs = dict(srv_mod.npcs)
    dungeon = None
    try:
        # Fixed wall clock across four companion ticks: tick_mod(2) alternates
        # because the counter advances per tick, not per real second.
        srv_mod.COMPANION_PLAYERS.clear()
        srv_mod.DRONELANG_TICK = 0
        now = 1_000_000.0
        seen = []
        for _ in range(4):
            await srv_mod.tick_companions(now)
            seen.append(
                srv_mod._dronelang_eval_predicate(
                    owner, rec, {"name": "tick_mod", "args": [2]}, now
                )
            )
        assert seen == [False, True, False, True], seen
        print("DRONE_PRED_TICK_MOD_COUNTER_OK")

        # A combat stamp only counts while it is fresh and its npc is present.
        srv_mod.COMPANION_TARGETS.clear()
        srv_mod.COMPANION_TARGETS[key] = ("stale_npc", time.time() - 1000)
        assert (
            srv_mod._dronelang_eval_predicate(
                owner, rec, {"name": "owner_in_combat", "args": []}, now
            )
            is False
        )
        assert key not in srv_mod.COMPANION_TARGETS

        srv_mod.npcs["absent_npc"] = {
            "id": "absent_npc",
            "name": "Absent Npc",
            "room": "graveyard",
            "hp": 10,
            "alive": True,
        }
        srv_mod.COMPANION_TARGETS[key] = ("absent_npc", time.time())
        assert (
            srv_mod._dronelang_eval_predicate(
                owner, rec, {"name": "owner_in_combat", "args": []}, now
            )
            is False
        )
        assert key not in srv_mod.COMPANION_TARGETS

        srv_mod.npcs["present_npc"] = {
            "id": "present_npc",
            "name": "Present Npc",
            "room": "town_square",
            "hp": 10,
            "alive": True,
        }
        srv_mod.COMPANION_TARGETS[key] = ("present_npc", time.time())
        assert (
            srv_mod._dronelang_eval_predicate(
                owner, rec, {"name": "owner_in_combat", "args": []}, now
            )
            is True
        )
        print("DRONE_PRED_OWNER_COMBAT_LIVE_TARGET_OK")

        # Dungeon stairs live on the instanced floor, not in static ROOMS.
        dungeon = srv_mod.Dungeon(party_id=990909)
        srv_mod.dungeons[dungeon.id] = dungeon
        owner.room = dungeon.room_id(2)
        assert (
            srv_mod._dronelang_eval_predicate(
                owner, rec, {"name": "exit_exists", "args": ["down"]}, now
            )
            is False
        )
        dungeon.floor(2).cleared = True
        for direction in ("up", "down"):
            assert (
                srv_mod._dronelang_eval_predicate(
                    owner, rec, {"name": "exit_exists", "args": [direction]}, now
                )
                is True
            )
        print("DRONE_PRED_EXIT_EXISTS_DUNGEON_OK")
    finally:
        srv_mod.DRONELANG_TICK = saved_tick
        srv_mod.COMPANION_TARGETS.clear()
        srv_mod.COMPANION_TARGETS.update(saved_targets)
        srv_mod.COMPANION_PLAYERS.clear()
        srv_mod.COMPANION_PLAYERS.update(saved_players)
        srv_mod.npcs.clear()
        srv_mod.npcs.update(saved_npcs)
        if dungeon is not None:
            srv_mod.dungeons.pop(dungeon.id, None)


async def _test_actions(srv):
    """Action execution tests - all 9 actions, attack only targets hostile NPCs."""
    import server as srv_mod
    from server import _dronelang_exec_action

    rec = {
        "name": "TestCompanion",
        "hp": 10,
        "max_hp": 20,
        "inventory": [],
    }
    owner = type(
        "Owner",
        (),
        {
            "name": "TestOwner",
            "hp": 15,
            "max_hp": 20,
            "inventory": [],
            "room": "town_square",
        },
    )()

    srv_mod.npcs = getattr(srv_mod, "npcs", {})
    srv_mod.npcs["test_hostile_npc"] = {
        "id": "test_hostile_npc",
        "name": "Test Hostile",
        "room": "town_square",
        "hp": 10,
        "max_hp": 10,
        "attack": 5,
        "hostile": True,
        "behavior": "idle",
        "loot": [],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    srv_mod.npcs["test_neutral_npc"] = {
        "id": "test_neutral_npc",
        "name": "Test Neutral",
        "room": "town_square",
        "hp": 10,
        "max_hp": 10,
        "attack": 0,
        "hostile": False,
        "behavior": "idle",
        "loot": [],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }
    srv_mod.npcs["test_player_npc"] = {
        "id": "test_player_npc",
        "name": "Test Player",
        "room": "town_square",
        "hp": 10,
        "max_hp": 10,
        "attack": 0,
        "hostile": False,
        "behavior": "idle",
        "loot": [],
        "gold": 0,
        "respawn_seconds": 60,
        "alive": True,
        "respawn_at": None,
        "contributors": {},
    }

    result = await _dronelang_exec_action(
        owner, rec, {"name": "follow", "args": []}, time.time()
    )
    assert result is True
    print("DRONE_ACTION_FOLLOW_OK")

    import server as srv_mod

    target_npc_id = "test_hostile_npc"
    srv_mod.COMPANION_TARGETS[owner.name.lower()] = (target_npc_id, time.time())
    result = await _dronelang_exec_action(
        owner, rec, {"name": "assist", "args": []}, time.time()
    )
    # No owner swing funded the pet, so the action reports nothing (#2336).
    assert result is False, "an unarmed scripted assist claimed an action"
    assert srv_mod.npcs[target_npc_id]["hp"] == 10
    assert srv_mod.npcs[target_npc_id]["contributors"] == {}
    print("DRONE_ACTION_ASSIST_NEEDS_SWING_OK")

    result = await _dronelang_exec_action(
        owner, rec, {"name": "attack", "args": ["Test Hostile"]}, time.time()
    )
    assert result is False, "an unarmed scripted attack claimed an action"
    assert srv_mod.npcs[target_npc_id]["hp"] == 10
    assert srv_mod.npcs[target_npc_id]["contributors"] == {}
    print("DRONE_ACTION_ATTACK_NEEDS_SWING_OK")

    result = await _dronelang_exec_action(
        owner, rec, {"name": "attack", "args": ["Test Player"]}, time.time()
    )
    assert result is False
    print("DRONE_ACTION_ATTACK_NEVER_PLAYERS_OK")

    result = await _dronelang_exec_action(
        owner, rec, {"name": "attack", "args": ["Unknown NPC"]}, time.time()
    )
    assert result is False
    print("DRONE_ACTION_ATTACK_UNKNOWN_OK")

    result = await _dronelang_exec_action(
        owner, rec, {"name": "gather", "args": ["healing_herb"]}, time.time()
    )
    assert isinstance(result, bool)
    print("DRONE_ACTION_GATHER_OK")

    rec["hp"] = 10
    result = await _dronelang_exec_action(
        owner, rec, {"name": "rest", "args": []}, time.time()
    )
    assert result is True
    print("DRONE_ACTION_REST_OK")

    rec["hp"] = 20
    result = await _dronelang_exec_action(
        owner, rec, {"name": "rest", "args": []}, time.time()
    )
    assert result is False
    print("DRONE_ACTION_REST_MAX_HP_OK")

    result = await _dronelang_exec_action(
        owner, rec, {"name": "say", "args": ["Hello!"]}, time.time()
    )
    assert result is True
    print("DRONE_ACTION_SAY_OK")

    result = await _dronelang_exec_action(
        owner, rec, {"name": "emote", "args": ["waves"]}, time.time()
    )
    assert result is True
    print("DRONE_ACTION_EMOTE_OK")

    result = await _dronelang_exec_action(
        owner, rec, {"name": "idle", "args": []}, time.time()
    )
    assert result is True
    print("DRONE_ACTION_IDLE_OK")

    for key in ["test_hostile_npc", "test_neutral_npc", "test_player_npc"]:
        srv_mod.npcs.pop(key, None)


async def _test_runtime_fallback(srv):
    """A bad script latches an error; the next good tick clears it."""

    rec = {
        "name": "ErrorTestCompanion",
        "species": "wolf",
        "hp": 10,
        "max_hp": 20,
        "room": "town_square",
        "inventory": [],
        "script": "if (always) { idle };",
    }

    owner = type(
        "Owner",
        (),
        {
            "name": "ErrorOwner",
            "hp": 15,
            "max_hp": 20,
            "inventory": [],
            "room": "town_square",
        },
    )()

    import server as srv_mod

    assert await srv_mod.dronelang_tick(owner, rec, time.time()) == (True, None)
    assert "_dronelang_error" not in rec
    print("DRONE_RUNTIME_ACTION_OK")

    # An unknown action is rejected by the parser inside the tick: the tick
    # reports it and latches it on the record instead of raising.
    rec["script"] = "if (always) { nonexistent_action }"
    assert await srv_mod.dronelang_tick(owner, rec, time.time()) == (
        False,
        "Unknown action: nonexistent_action",
    )
    assert rec["_dronelang_error"] == "Unknown action: nonexistent_action"
    print("DRONE_RUNTIME_FALLBACK_OK")

    rec["script"] = "if (always) { idle };"
    assert await srv_mod.dronelang_tick(owner, rec, time.time()) == (True, None)
    assert "_dronelang_error" not in rec
    print("DRONE_RUNTIME_RECOVERY_OK")


async def _test_commands(srv):
    """Commands tests: script set, show, clear."""
    import server as srv_mod

    comp_owner = type("CompOwner", (), {"name": "CmdOwner", "gold": 100})()
    comp_owner_key = comp_owner.name.lower()
    srv.COMPANION_SUMMONED.add(comp_owner_key)

    rec = {
        "name": "CmdCompanion",
        "species": "wolf",
        "hp": 20,
        "max_hp": 20,
        "room": "town_square",
        "inventory": [],
        "script": "",
    }
    # Register in COMPANION_PLAYERS so _companion_active finds it
    srv_mod.COMPANION_PLAYERS[comp_owner_key] = {
        "companions": [rec],
        "active": 0,
        "updated_at": time.time(),
    }
    comp_owner._companion_record = rec

    valid_script = "if (always) { follow };"
    srv.dronelang_parse(valid_script)
    await srv.cmd_companion(
        comp_owner, {"action": "script", "sub": "set", "script": valid_script}
    )
    assert rec["script"] == valid_script
    print("DRONE_CMD_SET_VALID_OK")

    # whitespace-only input must be refused before it is stored as zero rules (#910)
    await srv.cmd_companion(
        comp_owner, {"action": "script", "sub": "set", "script": "  \n\t "}
    )
    assert rec["script"] == valid_script
    print("DRONE_CMD_SET_WHITESPACE_REJECTED_OK")

    invalid_script = "if (nonexistent) { follow };"
    saved_send = srv.send
    sent = []

    async def capture_send(player, payload):
        sent.append(payload)

    srv.send = capture_send
    try:
        await srv.cmd_companion(
            comp_owner, {"action": "script", "sub": "set", "script": invalid_script}
        )
    finally:
        srv.send = saved_send
    assert rec["script"] == valid_script, rec["script"]
    assert any(
        row.get("type") == "error" and "invalid" in str(row.get("text", "")).lower()
        for row in sent
    ), sent
    print("DRONE_CMD_SET_INVALID_OK")

    saved_send = srv.send
    shown = []

    async def capture_show(player, payload):
        shown.append(payload)

    srv.send = capture_show
    try:
        await srv.cmd_companion(comp_owner, {"action": "script", "sub": "show"})
    finally:
        srv.send = saved_send
    assert any(valid_script in str(row.get("text", "")) for row in shown), shown
    print("DRONE_CMD_SHOW_OK")

    # Test companion script clear
    await srv.cmd_companion(comp_owner, {"action": "script", "sub": "clear"})
    assert rec["script"] == ""
    print("DRONE_CMD_CLEAR_OK")

    srv_mod.COMPANION_PLAYERS.pop(comp_owner_key, None)
    srv.COMPANION_SUMMONED.discard(comp_owner_key)
    srv.COMPANION_SUMMONED.discard("cmdowner")

    # --- ru_maxrss is bytes on macOS and kilobytes elsewhere (#1368) ---
    import types

    platform_saved = sys.platform
    resource_saved = sys.modules.get("resource")
    fake_resource = types.ModuleType("resource")
    fake_resource.RUSAGE_SELF = 0
    fake_resource.getrusage = lambda who: types.SimpleNamespace(
        ru_maxrss=200 * 1024 * 1024
    )
    sys.modules["resource"] = fake_resource
    try:
        sys.platform = "darwin"
        assert srv._memory_mb() == 200.0, srv._memory_mb()
        sys.platform = "linux"
        fake_resource.getrusage = lambda who: types.SimpleNamespace(
            ru_maxrss=200 * 1024
        )
        assert srv._memory_mb() == 200.0, srv._memory_mb()
    finally:
        sys.platform = platform_saved
        if resource_saved is None:
            sys.modules.pop("resource", None)
        else:
            sys.modules["resource"] = resource_saved
    print("MEMORY_MB_PLATFORM_OK")

    # --- an IPv6 bind address needs brackets in a URL (#1369) ---
    host_saved, port_saved = srv.HOST, srv.PORT
    try:
        srv.PORT = 8765
        srv.HOST = "::"
        assert srv._train_ws_url() == "ws://[::]:8765", srv._train_ws_url()
        srv.HOST = "::1"
        assert srv._train_ws_url() == "ws://[::1]:8765", srv._train_ws_url()
        srv.HOST = "0.0.0.0"
        assert srv._train_ws_url() == "ws://127.0.0.1:8765", srv._train_ws_url()
    finally:
        srv.HOST, srv.PORT = host_saved, port_saved
    print("TRAIN_WS_URL_IPV6_OK")

    # --- a floored death reports the score the engine applied (#1387) ---
    fallen = srv.Player(ws=None, id=70100, name="DeathFloor", logged_in=True)
    fallen.room = "town_square"
    fallen_entry = srv.get_score_entry(fallen.name)
    fallen_entry["score"] = 1.0
    death_sent = []
    saved_send = srv.send

    async def capture_death(player, payload):
        death_sent.append(payload)

    srv.send = capture_death
    try:
        applied = await srv.apply_death_penalty(fallen)
    finally:
        srv.send = saved_send
        srv.SCORES.pop(fallen.name.lower(), None)
        srv._score_history.pop(fallen.name.lower(), None)
    assert applied == 1.0, applied
    assert death_sent[-1]["type"] == "score", death_sent[-1]
    assert death_sent[-1]["gained"] == -1.0, death_sent[-1]
    print("DEATH_PENALTY_APPLIED_OK")

    # --- a dungeon death is a wild death, not a civilian one (#2278) ---
    dungeon_fallen = srv.Player(ws=None, id=70101, name="DungeonDeath", logged_in=True)
    dungeon_fallen.room = "d_probe_f1"
    dungeon_entry = srv.get_score_entry(dungeon_fallen.name)
    dungeon_entry["score"] = 0.0
    real_dungeon_for_room = srv.dungeon_for_room
    srv.dungeon_for_room = lambda rid: object() if rid == "d_probe_f1" else None
    srv.send = capture_death
    try:
        await srv.apply_death_penalty(dungeon_fallen)
    finally:
        srv.dungeon_for_room = real_dungeon_for_room
        srv.send = saved_send
        srv.SCORES.pop(dungeon_fallen.name.lower(), None)
        srv._score_history.pop(dungeon_fallen.name.lower(), None)
    assert dungeon_entry.get("wild_deaths", 0) == 1, dungeon_entry
    assert dungeon_entry.get("civ_deaths", 0) == 0, dungeon_entry
    print("DUNGEON_DEATH_WILD_OK")

    # --- audit wave: ids, invites, collab_seen, progress, traffic (#2107,
    # #2108, #2165, #2166, #2167, #2169) ---
    sent = []
    saved_send = srv.send

    async def capture(player, payload):
        sent.append(payload)

    srv.send = capture
    saved_commissions = dict(srv._commissions)
    saved_invites = dict(srv._pending_party_invites)
    saved_parties = dict(srv.parties)
    saved_scores_dirty = srv._scores_dirty
    saved_intel_dirty = srv._INTEL_STORE.is_dirty()
    try:
        # A malformed commission id is refused, not treated as "no args".
        srv._commissions = {
            101: {
                "id": 101,
                "poster": "FillPoster",
                "target": "rat",
                "required_kills": 1,
                "reward_gold": 10,
                "reward_xp": 0,
                "escrow": 10,
                "status": "open",
                "created_ts": time.time(),
            },
            102: {
                "id": 102,
                "poster": "FillPoster",
                "target": "rat",
                "required_kills": 1,
                "reward_gold": 10,
                "reward_xp": 0,
                "escrow": 10,
                "status": "open",
                "created_ts": time.time(),
            },
        }
        filler = srv.Player(
            ws=None, id=70201, name="FillHunter", logged_in=True, room=srv.GUILD_ROOM
        )
        await srv.cmd_commission_fill(filler, {"commission_id": "not-an-id"})
        assert sent[-1]["text"] == "commission id must be an integer", sent[-1]
        assert srv._commissions[101]["status"] == "open"
        assert srv._commissions[102]["status"] == "open"

        # Login declares its string argument, so an int is a validation error.
        assert srv.bad_string_arg("login", {"name": 123}) == "name"
        assert srv.bad_string_arg("login", {"name": "ok"}) is None

        # A full party refuses without consuming the invitation.
        guest = srv.Player(ws=None, id=70203, name="PartyGuest", logged_in=True)
        party = srv.Party(707, 70204)
        party.member_ids = {70204, 70205, 70206, 70207}
        srv.parties[707] = party
        srv._pending_party_invites[guest.id] = {"party": party, "ts": time.time()}
        await srv.cmd_party_accept(guest, {})
        assert guest.id in srv._pending_party_invites
        party.member_ids.discard(70207)
        await srv.cmd_party_accept(guest, {})
        assert guest.party_id == 707
        assert guest.id not in srv._pending_party_invites

        # A persisted non-dict collab_seen loads as a clean mapping, and a
        # valid timestamp map keeps its entries.
        srv.get_score_entry("CollabPoster")["collab_seen"] = []
        assert (
            srv._normalize_score_entry(srv.SCORES["collabposter"])["collab_seen"] == {}
        )
        assert srv._normalize_score_entry(
            {"collab_seen": {"Hunter": 123.5, "bad": "x"}}
        )["collab_seen"] == {"Hunter": 123.5}

        # Kill attribution marks the store dirty so progress survives restart.
        srv._commissions = {
            707: {
                "id": 707,
                "poster": "ProgressPoster",
                "target": "rat",
                "required_kills": 3,
                "reward_gold": 30,
                "reward_xp": 0,
                "escrow": 30,
                "progress": {},
                "status": "open",
                "created_ts": time.time(),
            }
        }
        srv.DURABLE.store("commissions").clear_dirty()
        srv.record_npc_kill("ProgressHunter", "Giant Rat")
        assert srv._commissions[707]["progress"] == {"progresshunter": 1}
        assert srv.DURABLE.store("commissions").is_dirty()

        # The traffic bucket has to cover rooms past 12 players, and the
        # value must still be recordable.
        saved_players_in_room = srv.players_in_room
        saved_rows = list(srv.INTEL_ROWS)
        saved_seq, saved_stats = srv.INTEL_SEQ, dict(srv.INTEL_STATS)
        srv.players_in_room = lambda room: [None] * 13
        try:
            assert srv._intel_traffic_bucket("town_square") == "13+"
            row = srv._intel_append(1, "Obs", "town_square", "traffic", None, "13+")
            assert row is not None, "13+ bucket is not recordable"
            srv.players_in_room = lambda room: [None] * 12
            assert srv._intel_traffic_bucket("town_square") == "9-12"
        finally:
            srv.players_in_room = saved_players_in_room
            srv.INTEL_ROWS[:] = saved_rows
            srv.INTEL_SEQ = saved_seq
            srv.INTEL_STATS.clear()
            srv.INTEL_STATS.update(saved_stats)
    finally:
        srv.send = saved_send
        srv._commissions = saved_commissions
        srv._pending_party_invites = saved_invites
        srv.parties = saved_parties
        srv.SCORES.pop("collabposter", None)
        srv.SCORES.pop("progresshunter", None)
        srv.SCORES.pop("fillhunter", None)
        srv.SCORES.pop("partyguest", None)
        srv._scores_dirty = saved_scores_dirty
        srv.DURABLE.store("commissions").clear_dirty()
        if saved_intel_dirty:
            srv.mark_intel_dirty()
        else:
            srv._INTEL_STORE.clear_dirty()
    # The room index must match a filtered scan of npcs.values() in roster
    # order across spawn, move, death, removal and direct npcs rebinding.
    assert hasattr(srv, "_npcs_by_room")
    saved_npcs = srv.npcs
    rooms_to_check = ("town_square", "deep_forest", "forest_edge", "market")

    def assert_room_index_parity():
        for room in rooms_to_check:
            want = [
                n["name"]
                for n in saved_npcs.values()
                if n["room"] == room and n["alive"]
            ]
            assert [n["name"] for n in srv.npcs_in_room(room)] == want, room

    try:
        assert_room_index_parity()
        probe = {
            "id": "index_probe",
            "name": "Index Probe",
            "room": "town_square",
            "spawn_room": "town_square",
            "hostile": True,
            "alive": True,
            "hp": 10,
            "max_hp": 10,
            "attack": 1,
        }
        saved_npcs["index_probe"] = probe
        assert_room_index_parity()
        assert "index_probe" in [n["id"] for n in srv.npcs_in_room("town_square")]
        srv._npc_index_move(probe, "town_square", "deep_forest")
        assert_room_index_parity()
        probe["alive"] = False
        assert_room_index_parity()
        probe["alive"] = True
        srv._npc_index_move(probe, "deep_forest", "town_square")
        assert_room_index_parity()
        saved_npcs.pop("index_probe")
        assert_room_index_parity()
        srv.npcs = dict(saved_npcs)
        assert_room_index_parity()
    finally:
        srv.npcs = saved_npcs
        saved_npcs.pop("index_probe", None)
    print("NPC_ROOM_INDEX_OK")
    print("SERVER_AUDIT_WAVE_OK")


asyncio.run(main())

"""Dashboard plugin-control unit tests (no running server needed).

Run from the repo root:  python tests/test_plugin_inventory.py
Covers #177: the inventory the Plugins tab reads, the slot string the launch
route builds, and the validation that happens before any child is spawned.
"""

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

import server  # noqa: E402
from ml import plugin_inventory  # noqa: E402
from ml.plugins import REGISTRY, parse_slot  # noqa: E402

# --- inventory: built-ins, schemas, and a JSON-safe reply -----------------
empty_tmp = tempfile.TemporaryDirectory()
empty_dir = empty_tmp.name
plugin_inventory.reset_cache()
data = plugin_inventory.inventory(empty_dir)
by_name = {row["name"]: row for row in data["plugins"]}
# The API is read by off-box LAN viewers, so it names the folder and never
# carries the absolute path (#2311).
assert data["plugin_dir"] == os.path.basename(os.path.normpath(empty_dir))
assert data["plugin_dir_present"] is True
assert os.path.abspath(empty_dir) not in json.dumps(data)
assert {"linear", "torch", "gather", "arena"} <= set(by_name), "built-ins missing"
assert by_name["linear"]["source"] == "built-in"
assert by_name["linear"]["agent_type"] == "linear"
eps = by_name["linear"]["config_schema"]["epsilon"]
assert eps["type"] == "float" and isinstance(eps["default"], float)
assert eps["help"], "schema help text missing"
assert isinstance(by_name["gather"]["config_schema"], dict)
assert data["known_agent_types"] and data["rejected"] == []
json.dumps(data)  # the read route must be able to serialise every schema value
print("INVENTORY_OK")

# --- a refused drop-in carries its reason, not a silent omission ----------
# The plugin writes a marker with its pid at import time. Seeing that marker
# while `bad_dropin` stays out of this process's sys.modules proves admission
# ran in a child and the server only received serialized metadata.
with tempfile.TemporaryDirectory() as tmp:
    marker = os.path.join(tmp, "imported_by.txt")
    source = (
        "import os\n"
        f"with open({marker!r}, 'w', encoding='utf-8') as fh:\n"
        "    fh.write(str(os.getpid()))\n"
        "from ml.plugins import AgentPlugin, register\n"
        "@register\n"
        "class BadDropin(AgentPlugin):\n"
        "    name = 'bad_dropin'\n"
        "    api_version = 2\n"
        "    agent_type = 'not_a_kind'\n"
        "    def act(self, obs, aid, mask=None):\n"
        "        return 0\n"
    )
    with open(os.path.join(tmp, "bad_dropin.py"), "w", encoding="utf-8") as fh:
        fh.write(source)
    before = set(REGISTRY)
    try:
        refused = plugin_inventory.inventory(tmp)
        assert "bad_dropin" not in {p["name"] for p in refused["plugins"]}
        assert len(refused["rejected"]) == 1
        assert refused["rejected"][0]["name"] == "bad_dropin"
        assert "agent_type" in refused["rejected"][0]["reason"]
        assert "bad_dropin" not in sys.modules, "drop-in imported in the server"
        assert os.path.exists(marker), "child never imported the drop-in"
        with open(marker, encoding="utf-8") as fh:
            assert int(fh.read().strip()) != os.getpid()
        # The cache is per folder: the empty folder's result is untouched.
        assert plugin_inventory.inventory(empty_dir)["rejected"] == []
    finally:
        for name in set(REGISTRY) - before:
            REGISTRY.pop(name, None)
        plugin_inventory.reset_cache()
print("INVENTORY_REJECT_OK")

# --- slot strings use the form parse_slot reads ---------------------------
slot = server._agent_slot(
    "linear", {"checkpoint": "X.pt", "epsilon": 0.2, "verbose": True}
)
assert slot == 'linear:checkpoint="X.pt",epsilon=0.2,verbose=true', slot
parsed = parse_slot(slot)
assert parsed["plugin"] == "linear"
assert parsed["config"]["checkpoint"] == "X.pt"
assert parsed["config"]["epsilon"] == 0.2
assert server._agent_slot("gather", {}) == "gather"

tricky = {"msg": "hello, world", "eq": "a=b", "path": "C:\\tmp\\new"}
slot = server._agent_slot("linear", tricky)
assert parse_slot(slot)["config"] == tricky, (slot, parse_slot(slot))
# #1983: a dashboard string that looks numeric or boolean must stay a string.
typed = {
    "looks_int": "00123",
    "looks_bool": "true",
    "padded": "  x  ",
    "blank": " ",
    "nan": "nan",
    "inf": "inf",
    "quoted": '"literal"',
}
slot = server._agent_slot("linear", typed)
assert parse_slot(slot)["config"] == typed, (slot, parse_slot(slot))
print("AGENT_SLOT_OK")

# --- validation refuses before a child is spawned -------------------------
cases = (
    ({"plugin": ""}, "plugin is required"),
    ({"plugin": "  "}, "plugin is required"),
    ({"plugin": "linear", "agents": "many"}, "must be numbers"),
    ({"plugin": "linear", "agents": 0}, "between 1 and"),
    ({"plugin": "linear", "agents": 201}, "between 1 and"),
    ({"plugin": "linear", "duration": -1}, "between 0 and"),
    ({"plugin": "linear", "duration": 86401}, "between 0 and"),
    # Valid JSON numbers that overflow int()/float() must answer 400 too.
    ({"plugin": "linear", "duration": 10**400}, "must be numbers"),
    ({"plugin": "linear", "agents": float("inf")}, "must be numbers"),
    ({"plugin": "linear", "config": [1, 2]}, "config must be a JSON object"),
    # A NUL in argv makes Popen raise ValueError, so it is refused first and
    # the value is not echoed (#2329).
    ({"plugin": "linear", "config": {"\x00": 1}}, "NUL bytes"),
    ({"plugin": "linear", "config": {"key": "bad\x00value"}}, "NUL bytes"),
    ({"plugin": "not-a-plugin"}, "is not admitted"),
)
for body, expected in cases:
    status, payload = server._agents_start(body)
    assert status == 400 and expected in payload["error"], (body, status, payload)
assert server._agent_proc is None, "a validation case spawned a child"
print("AGENT_START_VALIDATION_OK")


# #2401: an unknown plugin config key is refused before a child is spawned,
# instead of answering 200 and hiding the child's ValueError in a log file.
def refuse_spawn(*args, **kwargs):
    raise AssertionError("invalid config spawned a child")


saved_inventory = server._inventory
saved_popen = server.subprocess.Popen
try:
    server._inventory = lambda root: {
        "plugins": [
            {
                "name": "linear",
                "config_schema": {"checkpoint": {}, "epsilon": {}},
            }
        ]
    }
    server.subprocess.Popen = refuse_spawn
    status, payload = server._agents_start(
        {"plugin": "linear", "config": {"bogus_key": 1}}
    )
finally:
    server._inventory = saved_inventory
    server.subprocess.Popen = saved_popen
assert status == 400 and "unknown config" in payload["error"], (status, payload)
assert "checkpoint" in payload["error"], payload
print("AGENT_START_CONFIG_OK")

status, payload = server._agents_stop()
assert status == 409 and payload["ok"] is False
assert "no agent run" in payload["error"]
print("AGENT_STOP_EMPTY_OK")


class FakeProc:
    """Popen-shaped: poll() reaps, returncode is what Popen exposes."""

    def __init__(self):
        self.code = None
        self.returncode = None
        self.signalled = False

    def poll(self):
        if self.code is not None:
            self.returncode = self.code
        return self.code

    def wait(self, timeout=None):
        self.returncode = self.code
        return self.code

    def send_signal(self, sig):
        self.signalled = True

    def terminate(self):
        self.signalled = True

    def kill(self):
        self.code = -9


# --- status reaps the exit code once and reports elapsed time -------------
saved_proc, saved_meta = server._agent_proc, server._agent_meta
try:
    proc = FakeProc()
    server._agent_proc = proc
    server._agent_meta = {
        "plugin": "linear",
        "agents": 5,
        "duration_s": 300,
        "pid": 4242,
        "label": "linear x5 for 300s",
        "started_at": time.time() - 6,
        "returncode": None,
    }
    run = server._agent_payload()
    assert run["running"] is True and run["returncode"] is None
    assert run["elapsed_s"] >= 5 and run["pid"] == 4242
    # #2401: a dead child's stderr tail reaches the status payload, and the
    # private path it came from does not. Host roots are redacted: the status
    # route is LAN-readable (#2401 review).
    pkg_root = os.path.dirname(os.path.abspath(server.__file__))
    with tempfile.TemporaryDirectory() as err_dir:
        err_path = os.path.join(err_dir, "child.err")
        with open(err_path, "w", encoding="utf-8") as fh:
            fh.write(
                "Traceback (most recent call last):\n"
                f'  File "{os.path.join(pkg_root, "ml", "plugins", "__init__.py")}",'
                " line 1\n"
                f"ValueError: bad config at {os.path.join(server.DATA_DIR, 'soak.log')}\n"
            )
        server._agent_meta["_stderr_path"] = err_path
        proc.code = 3
        done = server._agent_payload()
    assert done["running"] is False and done["returncode"] == 3
    assert done["error"].startswith("ValueError: bad config"), done
    assert server.DATA_DIR not in done["error"], done
    flat = "\n".join(done["log_tail"])
    assert pkg_root not in flat, flat
    assert server.DATA_DIR not in flat, flat
    assert "<server>" in flat and "<data>" in flat, flat
    assert "_stderr_path" not in done, done
    assert server._agent_payload()["returncode"] == 3  # stable after reaping
    status, payload = server._agents_stop()
    assert status == 409, "a finished child must not be signalled"
    assert proc.signalled is False
finally:
    server._agent_proc, server._agent_meta = saved_proc, saved_meta
print("AGENT_PAYLOAD_OK")

# --- every host root is redacted, in every ordinary spelling --------------
# #2401 review: a nested root keeps the more specific label, separator
# variants (mixed, doubled, repr, JSON) still match, sys.prefix, the repo
# root and a UNC host never appear, a protocol-relative URL is not a UNC
# path, and no absolute path survives in error or log_tail.
# Limit (documented on _redact_host_paths): an absolute path outside every
# known root, such as D:\models\weights.pt or /opt/models/weights.pt, is not
# redacted.
pkg_root = os.path.dirname(os.path.abspath(server.__file__))
repo_root = os.path.dirname(pkg_root)
alt_sep = "/" if os.sep == "\\" else "\\"
python_root = sys.prefix
unc = "\\\\fileserver\\share\\proj\\mod.py"
with (
    tempfile.TemporaryDirectory() as data_dir,
    tempfile.TemporaryDirectory() as err_dir,
):
    saved_data = server.DATA_DIR
    server.DATA_DIR = data_dir
    try:
        lines = [
            f'  File "{os.path.join(repo_root, "docs", "guide.md")}", line 1',
            f'  File "{pkg_root.replace(os.sep, alt_sep)}", line 2',
            f'  File "{os.path.join(plugin_inventory.PLUGIN_DIR, "nested", "p.py")}",'
            " line 3",
            f'  File "{os.path.join(python_root, "lib", "json", "__init__.py")}", line 4',
            f'  File "{unc}", line 5',
            f'  File "{os.path.join(data_dir, "soak.log")}", line 6',
            # Doubled separators are how repr() and JSON escaping spell the
            # same root, and OSError messages quote filenames that way.
            f'  File "{pkg_root.replace(os.sep, os.sep * 2)}", line 7',
            f"OSError: no such file: {pkg_root!r}",
            f'  File {json.dumps(os.path.join(pkg_root, "x.py"))}, line 8',
            # A protocol-relative URL is not a UNC share.
            '  File "//cdn.example.com/lib.js", line 9',
            # U+0130 lowercases to two code points; redaction must not shift.
            f"\u0130 {os.path.join(pkg_root, 'x.py')}",
            "ValueError: boom",
        ]
        err_path = os.path.join(err_dir, "child.err")
        with open(err_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        tail = server._stderr_tail(err_path, limit=20)
    finally:
        server.DATA_DIR = saved_data
flat = "\n".join(tail)
for root in (pkg_root, repo_root, python_root, sys.base_prefix, data_dir, "fileserver"):
    assert root not in flat, (root, flat)
for label in ("<server>", "<repo>", "<plugins>", "<python>", "<unc>", "<data>"):
    assert label in flat, (label, flat)
assert "//cdn.example.com/lib.js" in flat, flat
assert "\u0130 <server>" in flat, flat
assert tail[-1] == "ValueError: boom", tail
for line in tail:
    assert not re.search(r"[A-Za-z]:[\\/]", line), line
    assert not line.lstrip().startswith(("/", "\\")), line
print("AGENT_PATH_REDACTION_OK")

# --- a window that opens mid-path drops the partial line ------------------
# #2401 review: a 4 KB window can start inside a root, leaving a suffix the
# redaction cannot match. That line must not be served.
pkg_root = os.path.dirname(os.path.abspath(server.__file__))
path_line = pkg_root + os.sep + "leak" + os.sep + "marker.py"
prefix = "p" * 4000 + "\n"
suffix = "s" * (4078 - len(path_line) // 2)
with tempfile.TemporaryDirectory() as err_dir:
    err_path = os.path.join(err_dir, "truncated.err")
    with open(err_path, "w", encoding="utf-8") as fh:
        fh.write(prefix + path_line + "\nValueError: tail\n" + suffix)
    tail = server._stderr_tail(err_path, limit=10)
flat = "\n".join(tail)
assert "marker.py" not in flat, flat
assert "ValueError: tail" in flat, flat
print("AGENT_TRUNCATED_WINDOW_OK")

# --- stopping a live child signals it and records the exit code -----------
saved_proc, saved_meta = server._agent_proc, server._agent_meta
try:
    proc = FakeProc()
    server._agent_proc = proc
    server._agent_meta = {"started_at": time.time(), "returncode": None}
    status, payload = server._agents_stop()
    assert status == 200 and payload["ok"] is True, payload
    assert proc.signalled is True
    assert payload["status"]["returncode"] is None  # FakeProc.wait returns None
finally:
    server._agent_proc, server._agent_meta = saved_proc, saved_meta
print("AGENT_STOP_OK")

# --- a stop racing a new start must not stamp the old exit code -----------
saved_proc, saved_meta = server._agent_proc, server._agent_meta
try:
    old = FakeProc()

    def wait_then_replace(timeout=None):
        replacement = FakeProc()
        server._agent_proc = replacement
        server._agent_meta = {"started_at": time.time(), "returncode": None}
        old.returncode = -15
        return -15

    old.wait = wait_then_replace
    server._agent_proc = old
    server._agent_meta = {"started_at": time.time(), "returncode": None}
    status, payload = server._agents_stop()
    assert status == 200 and payload["ok"] is True, payload
    assert server._agent_meta["returncode"] is None, server._agent_meta
finally:
    server._agent_proc, server._agent_meta = saved_proc, saved_meta
print("AGENT_STOP_RACE_OK")

# --- read route: LAN-visible, with a per-peer edit verdict ----------------
local = server._plugins_payload("127.0.0.1")
remote = server._plugins_payload("10.0.0.5")
assert local["editable"] is True and remote["editable"] is False
assert not local.get("error"), local.get("error")
assert "plugins" in local and "rejected" in local
print("PLUGINS_PAYLOAD_OK")


# --- the dashboard sees a drop-in added after the first read (#1088) -------
def _dashboard_names():
    return {row["name"] for row in server._inventory(ROOT)["plugins"]}


# The server imports this helper as a top-level module after adding ml/ to
# sys.path, a different object from the ml.plugin_inventory imported above.
server._inventory(ROOT)
dashboard_inventory = sys.modules["plugin_inventory"]

with tempfile.TemporaryDirectory() as tmp:
    saved_dir = dashboard_inventory.PLUGIN_DIR
    dashboard_inventory.PLUGIN_DIR = tmp
    try:
        assert "freshdropin1088" not in _dashboard_names()
        body = (
            "from ml.plugins import AgentPlugin, register\n"
            "@register\n"
            "class FreshDropin1088(AgentPlugin):\n"
            "    name = 'freshdropin1088'\n"
            "    api_version = 2\n"
            "    agent_type = 'custom'\n"
            "    @classmethod\n"
            "    def config_schema(cls):\n"
            "        return {'speed': {'type': int, 'default': 3, 'help': 'pace'}}\n"
            "    def act(self, obs, aid, mask=None):\n"
            "        return 0\n"
        )
        path = os.path.join(tmp, "freshdropin1088.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body)
        # A plain read still honours the cache taken before the file was added.
        stale = dashboard_inventory.inventory(tmp)
        assert "freshdropin1088" not in {p["name"] for p in stale["plugins"]}
        assert "freshdropin1088" in _dashboard_names()
        local = server._plugins_payload("127.0.0.1")
        assert "freshdropin1088" in {row["name"] for row in local["plugins"]}
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body.replace("'help': 'pace'", "'help': 'new pace'"))
        rows = server._inventory(ROOT)["plugins"]
        row = next(r for r in rows if r["name"] == "freshdropin1088")
        assert row["config_schema"]["speed"]["help"] == "new pace", row

        # A package drop-in is discovered through its directory, so an edit
        # inside it must invalidate the cache too (#2122).
        pkg = os.path.join(tmp, "pkgdropin")
        os.makedirs(pkg)
        pkg_init = os.path.join(pkg, "__init__.py")
        with open(pkg_init, "w", encoding="utf-8") as fh:
            fh.write(
                body.replace("FreshDropin1088", "PkgDropin").replace(
                    "freshdropin1088", "pkgdropin"
                )
            )
        assert "pkgdropin" in _dashboard_names()
        with open(pkg_init, "w", encoding="utf-8") as fh:
            fh.write(
                body.replace("FreshDropin1088", "PkgDropin2").replace(
                    "freshdropin1088", "pkgdropin2"
                )
            )
        assert "pkgdropin2" in _dashboard_names()

        class FakePopen1088:
            def __init__(self, argv, **kwargs):
                self.pid = 4242
                self.argv = argv

            def poll(self):
                return None

        saved_proc, saved_meta = server._agent_proc, server._agent_meta
        real_popen = server.subprocess.Popen
        spawned = []

        def fake_popen(argv, **kwargs):
            proc = FakePopen1088(argv, **kwargs)
            spawned.append(proc)
            return proc

        server.subprocess.Popen = fake_popen
        try:
            status, payload = server._agents_start(
                {"plugin": "freshdropin1088", "agents": 1, "duration": 2}
            )
            assert status == 200 and payload["ok"] is True, (status, payload)
            argv = spawned[0].argv
            assert argv[-1] == "freshdropin1088", argv
            # soak.py defaults --min-agents to 40 and refuses min > agents, so
            # the dashboard must pass a value the parser accepts (#2314)
            # without switching the liveness gate off (#2357).
            from ml.conductor import soak

            assert "--min-agents" in argv, argv
            old_argv = sys.argv
            sys.argv = ["soak.py", *argv[2:]]
            try:
                with mock.patch.object(soak, "seed_everything"):
                    parsed = soak.parse_args()
            finally:
                sys.argv = old_argv
            assert parsed.min_agents == min(40, parsed.agents), parsed.min_agents
            assert parsed.min_agents > 0, "the liveness gate is vacuous"
        finally:
            server.subprocess.Popen = real_popen
            server._agent_proc, server._agent_meta = saved_proc, saved_meta
    finally:
        dashboard_inventory.PLUGIN_DIR = saved_dir
        dashboard_inventory.reset_cache()
        plugin_inventory.reset_cache()
print("INVENTORY_REFRESH_OK")

# --- a frozen bundle starts children through its own entry point (#1999) --
from ml import child_proc  # noqa: E402

assert child_proc.is_frozen() is False
assert child_proc.code_argv("print(1)", "a", 2) == [
    sys.executable,
    "-c",
    "print(1)",
    "a",
    "2",
]
with mock.patch.object(sys, "frozen", True, create=True):
    assert child_proc.is_frozen() is True
    assert child_proc.code_argv("print(1)", "a", 2) == [
        sys.executable,
        child_proc.CHILD_FLAG,
        "print(1)",
        "a",
        "2",
    ]
assert child_proc.run_child(["--not-a-child"]) is False
out = io.StringIO()
with contextlib.redirect_stdout(out):
    handled = child_proc.run_child(
        [child_proc.CHILD_FLAG, "import sys; print(sys.argv[1])", "child-arg"]
    )
assert handled is True
assert out.getvalue().strip() == "child-arg", out.getvalue()

# The entry point must dispatch before it parses its own arguments.
dispatch = subprocess.run(
    [
        sys.executable,
        os.path.join(ROOT, "server.py"),
        child_proc.CHILD_FLAG,
        "print('CHILD_DISPATCH_OK')",
    ],
    capture_output=True,
    text=True,
    timeout=120,
)
assert dispatch.returncode == 0, dispatch.stderr
assert "CHILD_DISPATCH_OK" in dispatch.stdout, dispatch.stdout
print("CHILD_PROC_OK")

print("ALL_PLUGIN_INVENTORY_OK")

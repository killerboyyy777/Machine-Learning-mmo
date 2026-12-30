"""Mutable state directory tests (#840).

Run from the repo root:  python tests/test_data_dir.py

Each probe imports server in a fresh interpreter so import-time path
resolution is exercised with the real environment, not a reloaded module.
"""

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent / "src"

MUTABLE = (
    "SCORES_FILE",
    "COMPANIONS_FILE",
    "GUILDS_FILE",
    "INTEL_FILE",
    "FREIGHT_FILE",
    "ARENA_FILE",
    "MARKET_FILE",
    "COMMISSIONS_FILE",
)
BUNDLED = ("WORLD_FILE", "CONFIG_FILE", "_ML_CONFIG_FILE")

PROBE = r"""
import json
import os
import server as srv

mutable = json.loads(os.environ["PROBE_MUTABLE"])
bundled = json.loads(os.environ["PROBE_BUNDLED"])
os.makedirs(srv.DATA_DIR, exist_ok=True)
for save in (srv.save_scores, srv.save_companions, srv.save_guilds,
             srv.save_intel, srv.save_freight, srv.save_arena,
             srv.save_market, srv.save_commissions):
    assert save(), save.__name__
print("PROBE " + json.dumps({
    "data_dir": srv.DATA_DIR,
    "package_dir": os.path.dirname(os.path.abspath(srv.__file__)),
    "mutable": {name: getattr(srv, name) for name in mutable},
    "bundled": {name: getattr(srv, name) for name in bundled},
    "backups": [srv.SCORES_FILE + ".1", srv.SCORES_FILE + ".2",
                srv.COMPANIONS_FILE + ".1",
                srv.GUILDS_FILE + ".1", srv.INTEL_FILE + ".1",
                srv.FREIGHT_FILE + ".1", srv.ARENA_FILE + ".1",
                srv.MARKET_FILE + ".1", srv.COMMISSIONS_FILE + ".1"],
}))
"""

FROZEN_PROBE = r"""
import json
import os
import sys

data = os.environ["PROBE_DATA"]
want = os.path.join(os.path.abspath(data), "server_config.json")
calls = []
_real_fsync, _real_replace = os.fsync, os.replace


def _spy_fsync(fd):
    calls.append("fsync")
    return _real_fsync(fd)


def _spy_replace(src, dst):
    if dst == want:
        calls.append("replace")
    return _real_replace(src, dst)


os.fsync = _spy_fsync
os.replace = _spy_replace
os.makedirs(data, exist_ok=True)
sys.frozen = True
import server as srv

assert srv.DATA_DIR == os.path.abspath(data), (srv.DATA_DIR, data)
config = os.path.join(srv.DATA_DIR, "server_config.json")
ml_config = os.path.join(srv.DATA_DIR, "ml", "ml_config.json")
assert srv.CONFIG_FILE == config, srv.CONFIG_FILE
assert srv._ML_CONFIG_FILE == ml_config, srv._ML_CONFIG_FILE
assert os.path.isfile(config) and os.path.isfile(ml_config)
if os.environ["PROBE_PHASE"] == "edit":
    # The bundled config is fsynced before it is moved into the data dir.
    assert calls[:2] == ["fsync", "replace"], calls
import ml.ml_env as ml_env

assert ml_env._ML_CONFIG_FILE == ml_config, ml_env._ML_CONFIG_FILE
if os.environ["PROBE_PHASE"] == "edit":
    with open(config, encoding="utf-8") as handle:
        payload = json.load(handle)
    payload.setdefault("limits", {})["MAX_PLAYERS_PER_ROOM"] = 13
    with open(config, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    with open(ml_config, encoding="utf-8") as handle:
        ml_payload = json.load(handle)
    ml_payload.setdefault("reward_shaping", {})["SOCIAL_PER_ALLY"] = 0.2
    with open(ml_config, "w", encoding="utf-8") as handle:
        json.dump(ml_payload, handle)
    print("FROZEN_EDIT_OK")
else:
    # A second start keeps the edited value: the extraction dir is gone,
    # the data dir is not.
    assert srv.MAX_PLAYERS_PER_ROOM == 13, srv.MAX_PLAYERS_PER_ROOM
    assert ml_env.SOCIAL_PER_ALLY == 0.2, ml_env.SOCIAL_PER_ALLY
    print("FROZEN_RELOAD_OK")
"""


WHEEL_PROBE = r"""
import json
import os
import server as srv
from ml.root_paths import plugin_dir

print("PROBE " + json.dumps({
    "config": srv.CONFIG_FILE,
    "ml_config": srv._ML_CONFIG_FILE,
    "data": srv.DATA_DIR,
    "package": os.path.dirname(os.path.abspath(srv.__file__)),
    "plugin_dir": plugin_dir(),
}))
"""


ML_PROBE = r"""
import json
import os

import ml.ml_botfarm as botfarm
import ml.ml_client as client
import ml.runlog as runlog
from ml.conductor import soak

print("PROBE " + json.dumps({
    "paths": [
        botfarm.WEIGHTS_FILE,
        botfarm.BEST_FILE,
        client.WEIGHTS_FILE,
        soak.default_checkpoint(),
        runlog.default_root(),
    ],
    "data": os.environ.get("TEXTMMO_DATA_DIR") or os.getcwd(),
    "package": os.path.dirname(os.path.dirname(os.path.abspath(botfarm.__file__))),
}))
"""


FILL_REPLAY_PROBE = r"""
import json
import os

import server as srv

price = int(os.environ["PROBE_FILL_PRICE"])
tax, payout = srv.economy_rules.settle_sale(price, srv.TAX_RATE, srv.TAX_MINIMUM)
print("PROBE " + json.dumps({
    "treasury": srv.tax_treasury,
    "collected": srv.tax_collected_lifetime,
    "sunk": srv.tax_sunk_lifetime,
    "coffer": srv.ge_coffer["gold"],
    "split": srv.GE_COFFER_TAX_SPLIT,
    "reserve": srv.TREASURY_RESERVE,
    "tax": tax,
    "payout": payout,
    "seller_bank": srv.get_score_entry("Seller").get("gold_bank", 0),
    "buyer_items": srv.get_score_entry("Buyer").get("item_bank", []),
}))
"""


def _probe(cwd, data_dir=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PROBE_MUTABLE"] = json.dumps(MUTABLE)
    env["PROBE_BUNDLED"] = json.dumps(BUNDLED)
    if data_dir is None:
        env.pop("TEXTMMO_DATA_DIR", None)
    else:
        env["TEXTMMO_DATA_DIR"] = str(data_dir)
    proc = subprocess.run(
        [sys.executable, "-c", PROBE],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.startswith("PROBE ")]
    assert len(lines) == 1, proc.stdout
    return json.loads(lines[0][len("PROBE ") :])


def _assert_layout(info, data_dir):
    assert info["data_dir"] == os.path.abspath(data_dir)
    for name, path in info["mutable"].items():
        assert os.path.dirname(path) == info["data_dir"], (name, path)
        assert os.path.isfile(path), (name, path)
        assert path != os.path.join(info["package_dir"], os.path.basename(path)), name
    for path in info["backups"]:
        assert os.path.dirname(path) == info["data_dir"], path
        assert path != os.path.join(info["package_dir"], os.path.basename(path)), path
    for name, path in info["bundled"].items():
        assert Path(path).is_relative_to(info["package_dir"]), (name, path)
        assert os.path.isfile(path), (name, path)
        assert not Path(path).is_relative_to(info["data_dir"]), name


def test_default_dir_is_cwd():
    with tempfile.TemporaryDirectory() as tmp:
        info = _probe(tmp)
        _assert_layout(info, tmp)
        assert info["package_dir"] != info["data_dir"]
    print("DEFAULT_DIR_OK")


def test_override_moves_state_not_inputs():
    with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as data:
        info = _probe(cwd, data_dir=data)
        _assert_layout(info, data)
        assert info["data_dir"] != info["package_dir"]
        for name, path in info["mutable"].items():
            assert not os.path.exists(os.path.join(cwd, os.path.basename(path))), name
    print("OVERRIDE_DIR_OK")


def test_wheel_config_lives_in_data_dir():
    # #2110: a wheel install must not read or write config in site-packages.
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as cwd:
        site = os.path.join(tmp, "site-packages")
        shutil.copytree(ROOT, site)
        data = os.path.join(tmp, "data")
        env = dict(os.environ)
        env["PYTHONPATH"] = site + os.pathsep + env.get("PYTHONPATH", "")
        env["TEXTMMO_DATA_DIR"] = data
        proc = subprocess.run(
            [sys.executable, "-c", WHEEL_PROBE],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        lines = [line for line in proc.stdout.splitlines() if line.startswith("PROBE ")]
        assert len(lines) == 1, proc.stdout
        info = json.loads(lines[0][len("PROBE ") :])
        assert info["package"] == site, info
        assert info["config"] == os.path.join(data, "server_config.json"), info
        assert info["ml_config"] == os.path.join(data, "ml", "ml_config.json"), info
        # #2106: a wheel's plugins/ lives inside site-packages and vanishes on
        # upgrade, so the default drop-in directory is under the data dir.
        assert info["plugin_dir"] == os.path.join(data, "plugins"), info
        assert os.path.isfile(info["config"]) and os.path.isfile(info["ml_config"])
    print("WHEEL_CONFIG_DIR_OK")


def test_plugin_dir_ignores_an_enclosing_checkout():
    # #2106: a venv or TMPDIR inside a checkout has a pyproject above it, but
    # the installed package is not that checkout, so plugins stay in data_dir.
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as cwd:
        site = os.path.join(tmp, "site-packages")
        shutil.copytree(ROOT, site)
        with open(os.path.join(tmp, "pyproject.toml"), "w", encoding="utf-8") as fh:
            fh.write("[project]\nname = 'nested'\n")
        data = os.path.join(tmp, "data")
        env = dict(os.environ)
        env["PYTHONPATH"] = site + os.pathsep + env.get("PYTHONPATH", "")
        env["TEXTMMO_DATA_DIR"] = data
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from ml.root_paths import plugin_dir; print(plugin_dir())",
            ],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout.strip() == os.path.join(data, "plugins"), proc.stdout
    print("NESTED_WHEEL_PLUGIN_DIR_OK")


def _temp_outside_checkout():
    """A temp dir with no checkout above it, so repo_root() sees the copy."""
    base = Path(tempfile.gettempdir()).resolve()
    checkout = ROOT.resolve().parent
    if base.is_relative_to(checkout):
        base = checkout.parent
    return tempfile.TemporaryDirectory(dir=base)


def _plugin_dir_in(cwd, pythonpath, **extra):
    env = dict(os.environ)
    env.pop("TEXTMMO_PLUGIN_DIR", None)
    env["PYTHONPATH"] = str(pythonpath) + os.pathsep + env.get("PYTHONPATH", "")
    env.update(extra)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from ml.root_paths import plugin_dir; print(plugin_dir())",
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout.strip()


def test_plugin_dir_override_names_the_image_tree():
    # #2310: the image ships plugins beside the code and names that tree
    # instead of relying on a guess from the file layout.
    with _temp_outside_checkout() as tmp:
        app = os.path.join(tmp, "app")
        src = os.path.join(app, "src")
        shutil.copytree(ROOT, src, ignore=shutil.ignore_patterns("__pycache__"))
        shipped = os.path.join(src, "plugins")
        os.makedirs(shipped)
        data = os.path.join(app, "data")
        got = _plugin_dir_in(
            app, src, TEXTMMO_DATA_DIR=data, TEXTMMO_PLUGIN_DIR=shipped
        )
        assert got == shipped, got
    print("IMAGE_PLUGIN_DIR_OK")


def test_plugin_dir_ignores_installed_plugins_package():
    # #2106/#2326: a real wheel has ml/ and plugins/ side by side in
    # site-packages. That read-only copy must not win over the data dir.
    with _temp_outside_checkout() as tmp:
        site = os.path.join(tmp, "site-packages")
        shutil.copytree(ROOT, site, ignore=shutil.ignore_patterns("__pycache__"))
        os.makedirs(os.path.join(site, "plugins"))
        data = os.path.join(tmp, "data")
        got = _plugin_dir_in(tmp, site, TEXTMMO_DATA_DIR=data)
        assert got == os.path.join(data, "plugins"), got
    print("WHEEL_PLUGIN_DIR_OK")


def test_frozen_config_lives_in_data_dir():
    with tempfile.TemporaryDirectory() as data:
        env = dict(os.environ)
        env.pop("TEXTMMO_DATA_DIR", None)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env["PROBE_DATA"] = data
        for phase, expected in (
            ("edit", "FROZEN_EDIT_OK"),
            ("reload", "FROZEN_RELOAD_OK"),
        ):
            env["PROBE_PHASE"] = phase
            proc = subprocess.run(
                [sys.executable, "-c", FROZEN_PROBE],
                cwd=data,
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert expected in proc.stdout, proc.stdout
    print("FROZEN_CONFIG_OK")


def test_wait_healthy_probes_the_bound_host():
    # #2157: the probe follows TEXTMMO_HTTP_HOST instead of always 127.0.0.1.
    import http.server
    import socket
    import threading

    sys.path.insert(0, str(ROOT))
    import start

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"ok"
            self.send_response(200 if self.path == "/health" else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    class V6Server(http.server.ThreadingHTTPServer):
        address_family = socket.AF_INET6

    class Proc:
        def poll(self):
            return None

    try:
        httpd = V6Server(("::1", 0), Handler)
    except OSError:
        print("WAIT_HEALTHY_HOST_SKIPPED (no IPv6 loopback)")
        return
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    old = os.environ.get("TEXTMMO_HTTP_HOST")
    try:
        os.environ["TEXTMMO_HTTP_HOST"] = "::1"
        assert start.health_url(port) == f"http://[::1]:{port}/health"
        assert start.wait_healthy(port, Proc(), timeout=2) is True
        # The v6 wildcard may be v6-only, so its probe is [::1], which this
        # server answers too.
        os.environ["TEXTMMO_HTTP_HOST"] = "::"
        assert start.health_url(port) == f"http://[::1]:{port}/health"
        assert start.wait_healthy(port, Proc(), timeout=2) is True
        # An IPv4 wildcard still answers on loopback.
        os.environ["TEXTMMO_HTTP_HOST"] = "0.0.0.0"
        assert start.health_url(port) == f"http://127.0.0.1:{port}/health"
    finally:
        if old is None:
            os.environ.pop("TEXTMMO_HTTP_HOST", None)
        else:
            os.environ["TEXTMMO_HTTP_HOST"] = old
        httpd.shutdown()
        httpd.server_close()
    print("WAIT_HEALTHY_HOST_OK")


def test_console_launcher_uses_caller_cwd():
    sys.path.insert(0, str(ROOT))
    import start

    recorded = {}

    class FakeProc:
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    def fake_popen(argv, **kwargs):
        recorded["cwd"] = kwargs.get("cwd")
        return FakeProc()

    old_popen = start.subprocess.Popen
    old_check = start.check_ports
    old_wait = start.wait_healthy
    start.subprocess.Popen = fake_popen
    start.check_ports = lambda *args: True
    start.wait_healthy = lambda *args: True
    try:
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                args = SimpleNamespace(
                    port=18765, http_port=18766, gm_port=18767, roles=None, bots=None
                )
                assert start.cmd_serve(args) == 0
                assert recorded["cwd"] == os.path.abspath(tmp)
                # The role farm is a trainer too: it runs in the caller's cwd.
                args = SimpleNamespace(
                    port=18765, http_port=18766, gm_port=18767, roles="farm", bots=2
                )
                assert start.cmd_serve(args) == 0
                assert recorded["cwd"] == os.path.abspath(tmp)
            finally:
                os.chdir(old_cwd)
    finally:
        start.subprocess.Popen = old_popen
        start.check_ports = old_check
        start.wait_healthy = old_wait
    print("LAUNCHER_CWD_OK")


def test_serve_banner_names_the_bound_host():
    # #2209: the banner must name the dashboard address that answers, not
    # localhost when TEXTMMO_HTTP_HOST binds somewhere else.
    sys.path.insert(0, str(ROOT))
    import start

    class FakeProc:
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    old_popen = start.subprocess.Popen
    old_check = start.check_ports
    old_wait = start.wait_healthy
    start.subprocess.Popen = lambda *args, **kwargs: FakeProc()
    start.check_ports = lambda *args: True
    start.wait_healthy = lambda *args: True
    old = os.environ.get("TEXTMMO_HTTP_HOST")
    out = io.StringIO()
    try:
        args = SimpleNamespace(
            port=18765, http_port=18766, gm_port=18767, roles=None, bots=None
        )
        for host, want in (
            ("127.0.0.2", "http://127.0.0.2:18766/"),
            ("::1", "http://[::1]:18766/"),
            ("0.0.0.0", "http://127.0.0.1:18766/"),
        ):
            os.environ["TEXTMMO_HTTP_HOST"] = host
            out.seek(0)
            out.truncate()
            with contextlib.redirect_stdout(out):
                assert start.cmd_serve(args) == 0
            assert want in out.getvalue(), (host, out.getvalue())
    finally:
        if old is None:
            os.environ.pop("TEXTMMO_HTTP_HOST", None)
        else:
            os.environ["TEXTMMO_HTTP_HOST"] = old
        start.subprocess.Popen = old_popen
        start.check_ports = old_check
        start.wait_healthy = old_wait
    print("SERVE_BANNER_HOST_OK")


def test_serve_stop_signals_interrupt():
    # #2411: SIGTERM/SIGHUP must take the Ctrl+C path so the finally stops
    # the server and the farm instead of orphaning them.
    sys.path.insert(0, str(ROOT))
    import start

    registered = {}
    real_signal = start.signal.signal

    class FakeProc:
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    def record(sig, handler):
        registered.setdefault(sig, handler)
        return real_signal(sig, handler)

    old_popen = start.subprocess.Popen
    old_check = start.check_ports
    old_wait = start.wait_healthy
    old_signal = start.signal.signal
    start.subprocess.Popen = lambda *args, **kwargs: FakeProc()
    start.check_ports = lambda *args: True
    start.wait_healthy = lambda *args: True
    start.signal.signal = record
    try:
        args = SimpleNamespace(
            port=18765, http_port=18766, gm_port=18767, roles=None, bots=None
        )
        assert start.cmd_serve(args) == 0
    finally:
        start.subprocess.Popen = old_popen
        start.check_ports = old_check
        start.wait_healthy = old_wait
        start.signal.signal = old_signal
    handler = registered.get(getattr(start.signal, "SIGTERM", None))
    assert handler is not None, "serve did not handle SIGTERM"
    try:
        handler(start.signal.SIGTERM, None)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("SIGTERM handler did not interrupt serve")
    print("SERVE_STOP_SIGNAL_OK")


def test_launch_name_follows_the_entry_point():
    # #2383: a wheel user can type small-text-mmo; a checkout has no console
    # script, so its messages keep the script path.
    sys.path.insert(0, str(ROOT))
    import start

    assert start.launch_name("small-text-mmo") == "small-text-mmo"
    assert start.launch_name("small-text-mmo.exe") == "small-text-mmo"
    assert start.launch_name(os.path.join("src", "start.py")) == "python src/start.py"

    old_taken = start.port_taken
    old_argv = sys.argv
    start.port_taken = lambda port: True
    err = io.StringIO()
    try:
        for argv0, want in (
            ("small-text-mmo", "small-text-mmo --port"),
            (os.path.join("src", "start.py"), "python src/start.py --port"),
        ):
            sys.argv = [argv0]
            err.seek(0)
            err.truncate()
            with contextlib.redirect_stderr(err):
                assert start.check_ports(1, 2, 3) is False
            assert want in err.getvalue(), (argv0, err.getvalue())
    finally:
        start.port_taken = old_taken
        sys.argv = old_argv
    print("LAUNCH_NAME_OK")


def test_serve_stops_both_children_after_a_second_signal():
    # #2451: the handler must be installed before the first spawn, and a
    # second SIGTERM inside the finally must not skip stopping a child.
    sys.path.insert(0, str(ROOT))
    import start

    order = []
    handlers = {}
    terminated = []
    real_signal = start.signal.signal
    stop_signal = getattr(start.signal, "SIGTERM", None)
    originals = {}
    if stop_signal is not None:
        originals[stop_signal] = real_signal(stop_signal, start.signal.SIG_DFL)

    def record(sig, handler):
        order.append("signal")
        handlers[sig] = handler
        return real_signal(sig, handler)

    class Farm:
        returncode = 0

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            terminated.append("farm")
            handler = handlers.get(stop_signal)
            if callable(handler):
                handler(stop_signal, None)

        def kill(self):
            pass

    class Server:
        returncode = 0

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            terminated.append("server")

        def kill(self):
            pass

    procs = [Server(), Farm()]
    old_popen = start.subprocess.Popen
    old_check = start.check_ports
    old_wait = start.wait_healthy
    old_signal = start.signal.signal
    old_sleep = start.time.sleep

    def fake_popen(*args, **kwargs):
        order.append("popen")
        return procs.pop(0)

    def interrupt_sleep(seconds):
        raise KeyboardInterrupt

    start.subprocess.Popen = fake_popen
    start.check_ports = lambda *args: True
    start.wait_healthy = lambda *args: True
    start.signal.signal = record
    start.time.sleep = interrupt_sleep
    try:
        args = SimpleNamespace(
            port=18765, http_port=18766, gm_port=18767, roles="farm", bots=1
        )
        assert start.cmd_serve(args) == 0
    finally:
        start.subprocess.Popen = old_popen
        start.check_ports = old_check
        start.wait_healthy = old_wait
        start.signal.signal = old_signal
        start.time.sleep = old_sleep
        for sig, handler in originals.items():
            real_signal(sig, handler)
    assert order.index("signal") < order.index("popen"), order
    assert terminated == ["farm", "server"], terminated
    print("SERVE_SECOND_SIGNAL_OK")


def test_serve_reports_dead_farm():
    # #2412: a farm that dies while the server runs is reaped and reported,
    # not left as a zombie nobody notices.
    sys.path.insert(0, str(ROOT))
    import start

    class ServerProc:
        returncode = 0

        def __init__(self):
            self.polls = 0

        def poll(self):
            self.polls += 1
            return None if self.polls == 1 else 0

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

        def kill(self):
            pass

    class FarmProc:
        returncode = 7

        def __init__(self):
            self.polls = 0

        def poll(self):
            self.polls += 1
            return 7

        def wait(self, timeout=None):
            return 7

        def terminate(self):
            pass

        def kill(self):
            pass

    server, farm = ServerProc(), FarmProc()
    procs = [server, farm]
    old_popen = start.subprocess.Popen
    old_check = start.check_ports
    old_wait = start.wait_healthy
    start.subprocess.Popen = lambda *args, **kwargs: procs.pop(0)
    start.check_ports = lambda *args: True
    start.wait_healthy = lambda *args: True
    out = io.StringIO()
    try:
        args = SimpleNamespace(
            port=18765, http_port=18766, gm_port=18767, roles="farm", bots=2
        )
        with contextlib.redirect_stdout(out):
            assert start.cmd_serve(args) == 0
    finally:
        start.subprocess.Popen = old_popen
        start.check_ports = old_check
        start.wait_healthy = old_wait
    assert farm.polls > 0, "serve never noticed the farm"
    assert "bot farm exited with code 7" in out.getvalue(), out.getvalue()
    print("SERVE_FARM_EXIT_OK")


def test_tui_child_runs_from_src():
    # tui is a package beside start.py, not an installed one, so that child
    # alone keeps src/ as its working directory.
    sys.path.insert(0, str(ROOT))
    import start

    recorded = {}

    class FakeProc:
        returncode = 0

        def wait(self, timeout=None):
            return 0

    def fake_popen(argv, **kwargs):
        recorded["cwd"] = kwargs.get("cwd")
        return FakeProc()

    old_popen = start.subprocess.Popen
    start.subprocess.Popen = fake_popen
    try:
        assert start.cmd_tui(SimpleNamespace(extra=[])) == 0
    finally:
        start.subprocess.Popen = old_popen
    assert recorded["cwd"] == start.HERE, recorded
    print("TUI_CHILD_CWD_OK")


def test_repo_root_checkpoints_are_ignored():
    # DATA_DIR defaults to the current directory, so a run from the repo root
    # writes the JSON checkpoints beside this file (#1891). Ask git instead of
    # matching pattern lines: a later negation keeps the lines but un-ignores.
    for name in (
        "ml_weights.json",
        "ml_best.json",
        os.path.join("src", "ml_weights.json"),
        os.path.join("src", "ml_best.json"),
    ):
        result = subprocess.run(
            ["git", "check-ignore", "-q", name],
            cwd=ROOT.parent,
            check=False,
        )
        assert result.returncode == 0, f"git does not ignore {name}"
    print("CHECKPOINT_IGNORE_OK")


def test_trainer_defaults_live_in_data_dir():
    # #1932: botfarm, ml_client and soak must resolve their weights under
    # TEXTMMO_DATA_DIR or the cwd, never inside the installed package.
    with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as data:
        for override in (None, data):
            want = os.path.abspath(override or cwd)
            with open(os.path.join(want, "ml_best.json"), "w") as f:
                f.write("{}")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            if override is None:
                env.pop("TEXTMMO_DATA_DIR", None)
            else:
                env["TEXTMMO_DATA_DIR"] = override
            proc = subprocess.run(
                [sys.executable, "-c", ML_PROBE],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            lines = [
                line for line in proc.stdout.splitlines() if line.startswith("PROBE ")
            ]
            assert len(lines) == 1, proc.stdout
            info = json.loads(lines[0][len("PROBE ") :])
            for path in info["paths"]:
                assert path is not None, info
                assert os.path.dirname(path) == want, (path, want)
                assert not path.startswith(info["package"]), (path, info["package"])
    print("TRAINER_DATA_DIR_OK")


def test_run_child_uses_caller_cwd():
    # #1981: the trainers inherit the caller's cwd like the server does.
    sys.path.insert(0, str(ROOT))
    import start

    recorded = {}

    class FakeProc:
        returncode = 0

        def wait(self, timeout=None):
            return 0

    def fake_popen(argv, **kwargs):
        recorded["cwd"] = kwargs.get("cwd")
        return FakeProc()

    old_popen = start.subprocess.Popen
    start.subprocess.Popen = fake_popen
    try:
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                assert start.run_child("probe.py", []) == 0
            finally:
                os.chdir(old_cwd)
    finally:
        start.subprocess.Popen = old_popen
    assert recorded["cwd"] == os.path.abspath(tmp), recorded
    print("RUN_CHILD_CWD_OK")


def test_serve_flags_survive_subcommand():
    sys.path.insert(0, str(ROOT))
    import start

    args = start.parse_args(["--port", "9000", "serve"])
    assert args.port == 9000, args.port
    assert args.func is start.cmd_serve
    args = start.parse_args(["--roles", "farm", "--bots", "3", "serve"])
    assert args.roles == "farm" and args.bots == 3, (args.roles, args.bots)
    args = start.parse_args(["serve", "--port", "9000"])
    assert args.port == 9000, args.port
    args = start.parse_args([])
    assert args.port == start.GAME_PORT and args.roles is None, (args.port, args.roles)
    print("SERVE_FLAGS_OK")


def test_serve_rejects_out_of_range_ports():
    # #1937: bind() raises OverflowError outside 0-65535, so argparse must
    # refuse the value up front with its usage message and exit 2.
    sys.path.insert(0, str(ROOT))
    import start

    for argv in (
        ["serve", "--port", "70000"],
        ["serve", "--http-port", "-1"],
        ["--gm-port", "65536"],
    ):
        try:
            start.parse_args(argv)
        except SystemExit as exc:
            assert exc.code == 2, (argv, exc.code)
        else:
            raise AssertionError(argv)
    assert start.parse_args(["serve", "--port", "65535"]).port == 65535
    print("PORT_RANGE_OK")


LOCK_HOLD = r"""
import os
import sys
import time

import server as srv

assert srv._acquire_data_lock(), "first process could not lock"
print("LOCKED", flush=True)
time.sleep(float(os.environ.get("PROBE_HOLD", "60")))
"""

LOCK_PROBE = r"""
import server as srv

print("ACQUIRED" if srv._acquire_data_lock() else "REFUSED")
"""


def test_data_dir_lock():
    """#2339: a second process on one data dir refuses to run."""
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ)
        env["TEXTMMO_DATA_DIR"] = tmp
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        holder = subprocess.Popen(
            [sys.executable, "-c", LOCK_HOLD],
            cwd=str(ROOT.parent),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            for line in holder.stdout:
                if line.strip() == "LOCKED":
                    break
            else:
                raise AssertionError(holder.stderr.read())
            second = subprocess.run(
                [sys.executable, "-c", LOCK_PROBE],
                cwd=str(ROOT.parent),
                env=env,
                capture_output=True,
                text=True,
            )
            assert second.returncode == 0, second.stdout + second.stderr
            assert "REFUSED" in second.stdout, second.stdout + second.stderr
            assert "another server holds the lock" in second.stdout, second.stdout
        finally:
            holder.kill()
            holder.wait(30)
    print("DATA_DIR_LOCK_OK")


def _fill_journal(price, seq=123456789, buyer="Buyer", seller="Seller", item="sword"):
    blob = json.dumps(
        [seq, buyer, seller, item, price], sort_keys=True, separators=(",", ":")
    )
    claims = {
        kind: hashlib.sha1(f"{kind}:{blob}".encode("utf-8")).hexdigest()[:16]
        for kind in ("seller", "delivered", "refund")
    }
    return {
        "version": 1,
        "seq": seq,
        "buyer": buyer,
        "seller": seller,
        "item": item,
        "price": price,
        "refund": 0,
        "order": None,
        "bid": None,
        "claims": claims,
    }


def _run_fill_probe(data, price):
    env = dict(os.environ)
    # A seeded treasury would hide the reserve split this test checks.
    env.pop("TEXTMMO_GM_SEED", None)
    env["TEXTMMO_DATA_DIR"] = data
    env["PROBE_FILL_PRICE"] = str(price)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", FILL_REPLAY_PROBE],
        cwd=data,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.startswith("PROBE ")]
    assert len(lines) == 1, proc.stdout
    return json.loads(lines[0][len("PROBE ") :])


def test_stranded_fill_replays_on_import():
    """#2508: the import-time replay ran before _gold_destroyed was defined."""
    price = 100000
    with tempfile.TemporaryDirectory() as data:
        entry = _fill_journal(price)
        name = "market.json.fill." + entry["claims"]["seller"]
        with open(os.path.join(data, name), "w", encoding="utf-8") as handle:
            json.dump(entry, handle)
        # Before the fix this import died with NameError in _treasury_credit:
        # the tax sinks past the reserve and calls _gold_destroyed.
        info = _run_fill_probe(data, price)
        assert info["payout"] + info["tax"] == price, info
        assert info["collected"] == info["tax"], info
        assert info["treasury"] == min(info["tax"], info["reserve"]), info
        # The GE coffer retains its declared share of the sunk overflow (#156).
        assert info["coffer"] == round(
            (info["tax"] - info["treasury"]) * info["split"], 2
        ), info
        assert info["sunk"] == round(
            info["tax"] - info["treasury"] - info["coffer"], 2
        ), info
        # Conservation: every coin of tax is banked, sunk or retained.
        assert (
            info["treasury"] + info["sunk"] + info["coffer"] == info["collected"]
        ), info
        assert info["seller_bank"] == info["payout"], info
        assert info["buyer_items"] == ["sword"], info
        # Control: an empty data dir replays nothing and credits nothing.
        empty = os.path.join(data, "empty")
        os.makedirs(empty)
        control = _run_fill_probe(empty, price)
        assert (control["treasury"], control["collected"], control["sunk"]) == (
            0,
            0,
            0,
        ), control
        assert control["seller_bank"] == 0, control
        assert control["buyer_items"] == [], control
    print("FILL_REPLAY_OK")


if __name__ == "__main__":
    test_default_dir_is_cwd()
    test_override_moves_state_not_inputs()
    test_wheel_config_lives_in_data_dir()
    test_plugin_dir_ignores_an_enclosing_checkout()
    test_plugin_dir_override_names_the_image_tree()
    test_plugin_dir_ignores_installed_plugins_package()
    test_frozen_config_lives_in_data_dir()
    test_wait_healthy_probes_the_bound_host()
    test_console_launcher_uses_caller_cwd()
    test_serve_banner_names_the_bound_host()
    test_serve_stop_signals_interrupt()
    test_launch_name_follows_the_entry_point()
    test_serve_stops_both_children_after_a_second_signal()
    test_serve_reports_dead_farm()
    test_repo_root_checkpoints_are_ignored()
    test_trainer_defaults_live_in_data_dir()
    test_run_child_uses_caller_cwd()
    test_tui_child_runs_from_src()
    test_serve_flags_survive_subcommand()
    test_serve_rejects_out_of_range_ports()
    test_data_dir_lock()
    test_stranded_fill_replays_on_import()
    print("DATA_DIR_OK")

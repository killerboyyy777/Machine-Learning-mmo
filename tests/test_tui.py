"""Terminal UI contract tests (no running server needed).

Run from the repo root:  python tests/test_tui.py
Covers #319: the TUI tab registry still mirrors the dashboard tab
bar (ids, labels, order, default) including the section list, the
snapshot client turns a real HTTP response into a dict and every failure
mode into SnapshotError, the poller keeps the last good snapshot through
an outage, the Overview/World/Players/Market/Dungeon/Agents/Plugins/
Quests/Crafting/Guilds/Config/Runs/GM panels (TUI-1 through TUI-4, plus
the #588 Guilds and #177 Plugins surfaces) render the dashboard's fields,
every tab has a real
panel, and the app shell routes keys, repaints only when the screen
changed, and loads tabs whose data rides a separate endpoint. The tab
payloads are fetched on the poller worker: runs re-polls while active,
key handling never waits on HTTP, and non-positive intervals are rejected.

The rich-dependent half is skipped (not failed) when rich is absent, so
a websockets-only checkout still gets the contract half. One check is
deliberate about the dependency itself: rich may be imported from tui/
and nowhere else, which is what keeps the engine websockets-only.
"""

import contextlib
import hashlib
import http.client
import http.server
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import ClassVar

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

# The sys.path insert above pushes every tui import off the top of the file,
# which ruff reads as E402; a try block is the one exemption it honors.
try:
    from tui import (
        DEFAULT_TAB,
        TAB_IDS,
        TABS,
        SnapshotClient,
        SnapshotError,
        SnapshotPoller,
    )
    from tui.tabs import index_of, next_tab, prev_tab
except ImportError as exc:
    raise SystemExit(f"cannot import tui from {ROOT}: {exc}") from None

try:
    import rich  # noqa: F401
    from tui.app import KeyReader, TuiApp, build_parser, render_once
    from tui.panels import frame, render_panel, render_tab_bar, sparkline

    HAVE_RICH = True
except ModuleNotFoundError as exc:
    # Only a missing rich may skip: a broken import inside tui/ is a real
    # failure and must not read as "rich is not installed".
    if exc.name != "rich":
        raise
    HAVE_RICH = False


def snapshot_fixture():
    """A snapshot shaped like the real /api/state, trimmed to what the
    overview panel reads (the full contract lives in
    tests/test_snapshot_contract.py)."""
    return {
        "server": {
            "ws_port": 8765,
            "gm_port": 8767,
            "uptime": 4200,
            "start_ts": 0.0,
            "players_online": 3,
            "connections": 4,
        },
        "rooms": [
            {
                "id": "town_square",
                "name": "Town Square",
                "shelter": True,
                "wild": False,
                "exits": [{"dir": "north", "to": "market", "to_name": "Market"}],
                "players": [{"name": "a", "level": 2}],
                "npcs": [{"name": "Guard", "alive": True, "hp": 8, "max_hp": 10}],
                "items": ["Pine Resin"],
                "gold": 0,
            },
            {
                "id": "wilds",
                "name": "Wilds",
                "shelter": False,
                "wild": True,
                "exits": [
                    {"dir": "south", "to": "town_square", "to_name": "Town Square"}
                ],
                "players": [],
                "npcs": [{"name": "Wolf", "alive": False, "hp": 0, "max_hp": 12}],
                "items": [],
                "gold": 5,
            },
        ],
        "players": [
            {
                "name": "a",
                "level": 2,
                "score": 12.5,
                "kills": 3,
                "deaths": 1,
                "gold": 9,
                "hp": 7,
                "max_hp": 10,
                "room": "Town Square",
                "last_action": "gather",
                "recent_actions": [
                    {
                        "seq": 1,
                        "time": "12:00:01",
                        "cmd": "gather",
                        "detail": "Pine Resin",
                    },
                    {"seq": 2, "time": "12:00:02", "cmd": "travel", "detail": "north"},
                ],
            },
            {
                "name": "b",
                "level": 5,
                "score": 30.0,
                "kills": 9,
                "deaths": 2,
                "gold": 40,
                "hp": 10,
                "max_hp": 20,
                "room": "Wilds",
                "recent_actions": [],
            },
        ],
        "scores": [
            {"name": "b", "level": 5, "score": 30.0},
            {"name": "a", "level": 2, "score": 12.5},
        ],
        "market": {
            "treasury": 1234.5,
            "collected_lifetime": 88.0,
            "trade_count": 77,
            "orders": [{"id": 1, "seller": "a", "item": "Pine Resin", "price": 3}],
            "bids": [{"id": 2, "buyer": "b", "item": "Pine Resin", "price": 2}],
            "spread": {"best_bid": 2, "best_ask": 3},
            "history": [
                {
                    "time": "12:00:03",
                    "ts": 300.0,
                    "buyer": "b",
                    "seller": "a",
                    "item": "Pine Resin",
                    "price": 3,
                    "tax": 0.3,
                    "payout": 2.7,
                    "via": None,
                }
            ],
        },
        "dungeons": [
            {
                "id": "d1",
                "party": ["a", "b"],
                "max_floor_reached": 3,
                "floors": [
                    {"floor": 1, "guards_alive": 0, "guards_total": 2, "cleared": True},
                    {
                        "floor": 2,
                        "guards_alive": 1,
                        "guards_total": 3,
                        "cleared": False,
                    },
                ],
            }
        ],
        "buffs": {"xp": 90, "gold": 0},
        "bosses": [
            {
                "name": "Rat King",
                "room": "Deep Catacombs",
                "hp": 40,
                "max_hp": 100,
                "attack": 7,
            }
        ],
        "dungeon_clears": {
            "solo_clears": 4,
            "group_clears": 2,
            "solo_max_floor": 6,
            "group_max_floor": 3,
            "recent": [],
        },
        "quests": {
            "catalog": [
                {
                    "id": "delver",
                    "brief": "clear dungeon floors",
                    "giver_name": "Guard",
                    "room": "Town Square",
                    "reward_xp": 25,
                    "reward_gold": 10,
                },
                {
                    "id": "remedy",
                    "brief": "bring 3 Healing Herbs",
                    "giver_name": "Healer",
                    "room": "Town Square",
                    "reward_xp": 12,
                    "reward_gold": 5,
                },
            ],
            "active": {"delver": 2, "remedy": 1},
            "completions": {"delver": 7, "remedy": 3},
            "turnins_last_min": 2,
            "recent_turnins": [
                {"seq": 1, "t": "12:04:00", "name": "b", "qid": "delver"},
                {"seq": 2, "t": "12:05:00", "name": "a", "qid": "remedy"},
            ],
        },
        "commissions": [
            {
                "id": 7,
                "poster": "a",
                "target": "Rat",
                "required_kills": 5,
                "reward_gold": 20,
                "reward_xp": 15,
                "status": "open",
                "filled_by": None,
                "created_ts": 0,
                "progress": {"leader": "b", "kills": 2, "required": 5},
            }
        ],
        "commission_history": [
            {
                "seq": 5,
                "t": "12:06:00",
                "id": 7,
                "poster": "a",
                "filler": "b",
                "target": "Rat",
                "gold": 20,
                "xp": 15,
                "status": "completed",
                "refund": None,
                "forfeit": None,
            }
        ],
        "recipes": [
            {
                "id": "charm",
                "result": "Ancient Guardian Charm",
                "result_qty": 1,
                "tier": 2,
                "category": "quest",
                "inputs": [
                    {"item": "Treant Bark", "qty": 1},
                    {"item": "Troll Hide", "qty": 1},
                ],
            }
        ],
        "craft_history": [
            {
                "seq": 1,
                "t": "12:00:00",
                "name": "a",
                "recipe": "charm",
                "result": "Ancient Guardian Charm",
            }
        ],
        "guilds": {
            "count": 1,
            "members_total": 3,
            "online_members": 2,
            "largest": 3,
            "vault_gold_total": 120,
            "vault_items_total": 4,
            "invites_pending": 1,
            "audit_entries": 9,
            "audit_entries_written": 9,
            "vault_gold_in_total": 150,
            "vault_gold_out_total": 30,
            "history": [
                "Iron Choir: #1 12:00 Aria founded the guild.",
                "Iron Choir: #2 12:01 Aria deposited 50 gold.",
            ],
        },
        "catalog": {
            "players": ["a", "b"],
            "items": ["Pine Resin", "Healing Herb"],
            "rooms": ["town_square", "wilds"],
        },
        "history": [
            {
                "ts": 100.0 + i,
                "players_online": i % 4,
                "market_orders": i,
                "top_scores": [{"name": "a", "score": float(i * 10)}],
            }
            for i in range(50)
        ],
        "activity": [
            {
                "seq": i,
                "time": "12:00:00",
                "name": f"P{i}",
                "cmd": ("look", "gather", "craft", "take", "buy", "sell")[i % 6],
                "detail": "",
                "level": i,
            }
            for i in range(1, 26)
        ],
    }


def config_fixture():
    """A /api/config payload trimmed to what the config panel reads."""
    return {
        "editable": True,
        "files": [
            {
                "id": "server",
                "label": "Server",
                "path": "server_config.json",
                "restart": "restart required",
                "error": None,
                "sections": [
                    {
                        "name": "combat",
                        "fields": [
                            {
                                "key": "DUNGEON_BASE_HP",
                                "section": "combat",
                                "type": "int",
                                "default": 20,
                                "value": 35,
                                "text": "35",
                                "present": True,
                                "help": "Floor-1 monster HP.",
                            },
                            {
                                "key": "DUNGEON_BASE_ATK",
                                "section": "combat",
                                "type": "int",
                                "default": 4,
                                "value": 4,
                                "text": "4",
                                "present": False,
                                "help": "Floor-1 monster attack.",
                            },
                        ],
                    },
                    {
                        "name": "quests",
                        "fields": [
                            {
                                "key": "QUEST_DELVER_FLOORS",
                                "section": "quests",
                                "type": "int",
                                "default": 1,
                                "value": 1,
                                "text": "1",
                                "present": False,
                                "help": "Floors the delver quest requires.",
                            }
                        ],
                    },
                ],
            }
        ],
        "presets": [{"name": "Easy", "help": "softer fights", "values": {}}],
    }


def runs_fixture():
    """A /api/runs payload trimmed to what the runs panel reads."""
    return {
        "root_name": "runs",
        "generated": 0.0,
        "runs": [
            {
                "run_id": "20261001-091530",
                "kind": "torch-farm",
                "status": "finished",
                "started": 200.0,
                "ended": 300.0,
                "elapsed": 100.0,
                "metrics": {"score": 12.5, "steps": 2000.0, "_ts": 1.0},
            },
            {
                "run_id": "20261002-101500",
                "kind": "torch-bot",
                "status": "running",
                "started": 400.0,
                "elapsed": 65.0,
                "metrics": {"score": 3.0},
            },
        ],
        "fields": [
            {"name": "score", "higher_is_better": True},
            {"name": "steps", "higher_is_better": True},
        ],
        "kind_fields": {"torch-farm": ["score", "steps"]},
    }


def plugins_fixture():
    """A /api/plugins payload trimmed to what the plugins panel reads."""
    return {
        "editable": True,
        "plugin_dir": "repo/plugins",
        "plugin_dir_present": True,
        "known_agent_types": ["linear", "custom"],
        "plugins": [
            {
                "name": "linear",
                "agent_type": "linear",
                "source": "built-in",
                "config_schema": {"epsilon": {"type": "float", "default": 0.1}},
            },
            {
                "name": "mybot",
                "agent_type": "custom",
                "source": "drop-in",
                "config_schema": {},
            },
        ],
        "rejected": [{"name": "bad.py", "reason": "unknown agent_type 'nope'"}],
    }


# --- tab registry mirrors dashboard.html --------------------------------
def test_tabs_mirror_dashboard():
    html = Path(ROOT, "dashboard.html").read_text(encoding="utf-8")
    entries = re.findall(
        r'<div class="tab(?: active)?" data-tab="([\w-]+)"[^>]*>([^<]+)</div>', html
    )
    assert entries, "no dashboard tabs parsed"
    assert (
        tuple(entries) == TABS
    ), f"tui tabs drifted from dashboard.html: {entries} != {TABS}"
    default = re.search(r'<div class="tab active" data-tab="([\w-]+)"', html)
    assert default and default.group(1) == DEFAULT_TAB, "dashboard default tab moved"
    assert len(set(TAB_IDS)) == len(TAB_IDS), "duplicate tab ids"
    print("TAB_MIRROR_OK")


def test_tab_sections_mirror_dashboard():
    """Every tab the TUI offers is a tab the dashboard renders sections for."""
    html = Path(ROOT, "dashboard.html").read_text(encoding="utf-8")
    block = re.search(r"const TAB_SECTIONS = \{(.*?)\n\};", html, re.DOTALL)
    assert block, "TAB_SECTIONS not found in dashboard.html"
    keys = re.findall(r"^\s*([a-z]+):\s*\[", block.group(1), re.MULTILINE)
    assert tuple(keys) == TAB_IDS, f"tab sections drifted: {keys} != {TAB_IDS}"
    print("TAB_SECTIONS_OK")


def test_tab_navigation():
    assert index_of(DEFAULT_TAB) == 0, index_of(DEFAULT_TAB)
    assert index_of("nope") == -1
    assert next_tab("overview") == TAB_IDS[1]
    assert prev_tab("overview") == TAB_IDS[-1], "prev must wrap to the last tab"
    assert next_tab(TAB_IDS[-1]) == TAB_IDS[0], "next must wrap to the first tab"
    assert prev_tab("gm") == TAB_IDS[-2]
    assert next_tab("bogus") == DEFAULT_TAB, "unknown tab falls back to default"
    walk = DEFAULT_TAB
    for _ in range(len(TAB_IDS)):
        walk = next_tab(walk)
    assert walk == DEFAULT_TAB, "cycling must return to the start tab"
    print("TAB_NAV_OK")


# --- snapshot client ----------------------------------------------------
class _StubHandler(http.server.BaseHTTPRequestHandler):
    payload = b"{}"
    status = 200

    def do_GET(self):
        body = type(self).payload
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def stub_server():
    """(server, port, handler) serving the fixture snapshot.

    `handler.payload`/`.status` are class attributes, so a test can make
    the next fetch fail without touching the client under test.
    """
    payload = json.dumps(snapshot_fixture()).encode()
    handler = type("Handler", (_StubHandler,), {"payload": payload, "status": 200})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1], handler


def dead_port():
    """A port with nothing behind it, for connection-refused paths."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def test_client_fetches_and_fails_cleanly():
    server, port, handler = stub_server()
    try:
        client = SnapshotClient("127.0.0.1", port, timeout=2.0)
        assert client.url == f"http://127.0.0.1:{port}/api/state", client.url
        snap = client.fetch()
        assert snap["server"]["players_online"] == 3, snap["server"]

        handler.status = 404
        try:
            client.fetch()
            raise AssertionError("404 must raise")
        except SnapshotError as exc:
            assert "404" in str(exc), exc
        handler.status = 200
        handler.payload = b"not json"
        try:
            client.fetch()
            raise AssertionError("garbage must raise")
        except SnapshotError:
            pass
        handler.payload = b"[1, 2, 3]"
        try:
            client.fetch()
            raise AssertionError("a JSON array is not a snapshot")
        except SnapshotError:
            pass
    finally:
        server.shutdown()
        server.server_close()
    try:
        SnapshotClient("127.0.0.1", dead_port(), timeout=1.0).fetch()
        raise AssertionError("refused connection must raise")
    except SnapshotError:
        pass
    print("SNAPSHOT_CLIENT_OK")


class _PathHandler(http.server.BaseHTTPRequestHandler):
    payloads: ClassVar[dict] = {}

    def do_GET(self):
        body = type(self).payloads.get(self.path)
        if body is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def path_server(payloads):
    """Serve a different JSON payload per request path."""
    encoded = {path: json.dumps(data).encode() for path, data in payloads.items()}
    handler = type("PathHandler", (_PathHandler,), {"payloads": encoded})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def test_client_extra_paths():
    """Config and runs ride their own endpoints, not /api/state."""
    server, port = path_server(
        {
            "/api/state": snapshot_fixture(),
            "/api/config": config_fixture(),
            "/api/runs": runs_fixture(),
            "/api/plugins": plugins_fixture(),
        }
    )
    try:
        client = SnapshotClient("127.0.0.1", port, timeout=2.0)
        assert client.fetch()["server"]["players_online"] == 3
        assert client.fetch_config()["editable"] is True
        assert client.fetch_runs()["root_name"] == "runs"
        assert client.fetch_plugins()["known_agent_types"] == ["linear", "custom"]
        assert client.url == f"http://127.0.0.1:{port}/api/state", client.url
    finally:
        server.shutdown()
        server.server_close()
    try:
        SnapshotClient("127.0.0.1", dead_port(), timeout=1.0).fetch_config()
        raise AssertionError("refused config fetch must raise")
    except SnapshotError:
        pass
    print("CLIENT_EXTRA_OK")


def test_client_brackets_ipv6_hosts():
    """#2393: a bare IPv6 host must be bracketed in the request URL."""
    from tui import snapshot as snapshot_mod

    assert SnapshotClient("::1", 8766).url == "http://[::1]:8766/api/state"
    assert SnapshotClient("[::1]", 8766).url == "http://[::1]:8766/api/state"
    assert SnapshotClient("127.0.0.1", 8766).url == "http://127.0.0.1:8766/api/state"

    seen = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(url, timeout=None):
        seen.append(url)
        return _Resp()

    original = snapshot_mod.urlopen
    snapshot_mod.urlopen = fake_urlopen
    try:
        SnapshotClient("::1", 8766).fetch_config()
    finally:
        snapshot_mod.urlopen = original
    assert seen == ["http://[::1]:8766/api/config"], seen
    print("CLIENT_IPV6_OK")


def test_package_docstring_names_every_endpoint():
    """#2059: the package docstring must not imply /api/state has everything."""
    import tui
    from tui import snapshot

    doc = tui.__doc__ or ""
    for path in (
        snapshot.STATE_PATH,
        snapshot.CONFIG_PATH,
        snapshot.RUNS_PATH,
        snapshot.PLUGINS_PATH,
    ):
        assert path in doc, f"{path} missing from the tui package docstring"
    assert (
        "every panel is rendered from" not in doc
    ), "docstring overstates the snapshot"
    print("DOCSTRING_ENDPOINTS_OK")


def test_poller_keeps_last_good_snapshot():
    server, port, handler = stub_server()
    try:
        poller = SnapshotPoller(SnapshotClient("127.0.0.1", port), interval=0.05)
        assert poller.status() == "connecting", poller.status()
        assert poller.snapshot() is None
        assert poller.refresh() is True
        assert poller.snapshot()["server"]["uptime"] == 4200
        assert poller.status() == "live", poller.status()
        assert poller.version() == 1, poller.version()
        assert poller.age() < 5.0

        handler.status = 500
        seen = poller.version()
        assert poller.refresh() is False
        assert poller.snapshot() is not None, "outage must not drop the last snapshot"
        assert poller.version() > seen, "failures still count as new state"
        assert "stale" in poller.status(), poller.status()

        poller.set_paused(True)
        assert poller.paused() and poller.status() == "paused"
        poller.stop()  # safe before start()
    finally:
        server.shutdown()
        server.server_close()

    poller = SnapshotPoller(None, interval=0.01)
    poller.client = _StubClient()
    poller.start()
    poller.start()  # idempotent
    time.sleep(0.2)
    poller.stop()
    assert poller.client.calls > 1, f"poller thread did not poll: {poller.client.calls}"
    print("SNAPSHOT_POLLER_OK")


class _StubClient:
    """Minimal client stand-in for the poller's threaded path."""

    def __init__(self):
        self.calls = 0

    def fetch(self):
        self.calls += 1
        return snapshot_fixture()


class _TruncatedHandler(http.server.BaseHTTPRequestHandler):
    """Answers with a body shorter than the Content-Length it promised."""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "100")
        self.end_headers()
        self.wfile.write(b'{"server":')
        self.wfile.flush()
        self.close_connection = True

    def log_message(self, *args):
        pass


class _ExplodingClient:
    """Client whose fetch raises outside the SnapshotError family."""

    def __init__(self):
        self.calls = 0

    def fetch(self):
        self.calls += 1
        raise http.client.IncompleteRead(b"{", 10)


def test_client_survives_http_exceptions():
    """#1327: HTTPException subclasses are errors, never a dead poller."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TruncatedHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = SnapshotClient("127.0.0.1", server.server_address[1], timeout=2.0)
        try:
            client.fetch()
            raise AssertionError("a truncated response must raise SnapshotError")
        except SnapshotError as exc:
            assert "cannot reach" in str(exc), exc
    finally:
        server.shutdown()
        server.server_close()

    try:
        SnapshotClient("bad host", 8766, timeout=1.0).fetch()
        raise AssertionError("a whitespace host must raise SnapshotError")
    except SnapshotError:
        pass

    exploding = _ExplodingClient()
    poller = SnapshotPoller(exploding, interval=0.01)
    poller.start()
    try:
        deadline = time.monotonic() + 2.0
        while exploding.calls < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert poller._thread.is_alive(), "worker died on an unexpected exception"
        assert exploding.calls >= 2, exploding.calls
        assert "no snapshot:" in poller.status(), poller.status()
    finally:
        poller.stop()
    print("HTTP_EXCEPTIONS_OK")


def test_poller_wakes_for_requests():
    """#1332: queued extras and refreshes do not wait out the interval."""
    poller = SnapshotPoller(_StubClient(), interval=30.0)
    poller.start()
    try:
        started = time.monotonic()
        poller.request_extra("overview", "fetch")
        while poller.extra_state()[0] == 0 and time.monotonic() - started < 2.0:
            time.sleep(0.01)
        assert poller.extra_state()[0] > 0, "extra waited out a 30s interval"
        seen = poller.version()
        started = time.monotonic()
        poller.request_refresh()
        while poller.version() == seen and time.monotonic() - started < 2.0:
            time.sleep(0.01)
        assert poller.version() > seen, "refresh waited out a 30s interval"
        # Paused still honors a manual refresh: the request decides, not the
        # interval.
        poller.set_paused(True)
        seen = poller.version()
        started = time.monotonic()
        poller.request_refresh()
        while poller.version() == seen and time.monotonic() - started < 2.0:
            time.sleep(0.01)
        assert poller.version() > seen, "paused poller dropped a refresh"
    finally:
        poller.stop()
    print("POLLER_WAKE_OK")


def test_entry_point_only_blames_rich():
    """#1620: a broken tui import is not reported as missing rich."""
    import tui.__main__ as entry

    captured = io.StringIO()
    with contextlib.redirect_stderr(captured):
        assert (
            entry._report_import_error(
                ImportError("No module named 'rich'", name="rich")
            )
            == 2
        )
    assert "tui needs rich" in captured.getvalue(), captured.getvalue()
    # A real breakage keeps its traceback rather than a rich message.
    assert entry._report_import_error(ImportError("bad helper", name="tui.app")) is None
    assert entry._report_import_error(ImportError("circular import")) is None
    print("ENTRY_POINT_IMPORT_OK")


def test_poller_stop_is_bounded():
    """#1333: quit does not wait out a large --interval."""
    entered = threading.Event()
    release = threading.Event()

    class _BlockingClient:
        timeout = 0.2

        def fetch(self):
            entered.set()
            release.wait(10.0)
            return {"server": {}}

    poller = SnapshotPoller(_BlockingClient(), interval=600.0)
    poller.start()
    try:
        assert entered.wait(2.0), "worker never entered fetch"
        stopped = threading.Event()
        stopper = threading.Thread(target=lambda: (poller.stop(), stopped.set()))
        stopper.start()
        assert stopped.wait(3.0), "stop() waited on the 600s interval"
        stopper.join(1.0)
    finally:
        release.set()
        poller.stop()

    restarted = SnapshotPoller(_StubClient(), interval=0.01)
    restarted.start()
    time.sleep(0.05)
    restarted.stop()
    before = restarted.client.calls
    restarted.start()
    try:
        deadline = time.monotonic() + 2.0
        while restarted.client.calls == before and time.monotonic() < deadline:
            time.sleep(0.01)
        assert restarted.client.calls > before, "start() after stop() must poll again"
    finally:
        restarted.stop()
    print("POLLER_STOP_OK")


def test_poller_restart_does_not_revive_blocked_worker():
    """#2552: stop/restart during a blocked fetch must leave only one worker."""
    entered_first = threading.Event()
    release_first = threading.Event()
    allow_new = threading.Event()
    active = 0
    peak = 0
    count_lock = threading.Lock()

    class _RestartClient:
        def __init__(self):
            self.first = True
            self.calls = 0

        def fetch(self):
            nonlocal active, peak
            with count_lock:
                self.calls += 1
            if self.first:
                self.first = False
                entered_first.set()
                release_first.wait(10.0)
                return snapshot_fixture()
            with count_lock:
                active += 1
                peak = max(peak, active)
            try:
                allow_new.wait(10.0)
                return snapshot_fixture()
            finally:
                with count_lock:
                    active -= 1

    client = _RestartClient()
    poller = SnapshotPoller(client, interval=0.01)
    poller.start()
    old_thread = poller._thread
    try:
        assert entered_first.wait(2.0), "worker never entered fetch"
        poller.stop()
        assert old_thread.is_alive(), "old worker should still be blocked in fetch"
        poller.start()
        new_thread = poller._thread
        assert new_thread is not old_thread, "restart did not spawn a new worker"
        deadline = time.monotonic() + 2.0
        while client.calls < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.calls >= 2, "new worker never entered fetch"
        release_first.set()
        deadline = time.monotonic() + 2.0
        while old_thread.is_alive() and peak < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        allow_new.set()
        time.sleep(0.1)
        assert peak == 1, f"overlapping fetches after restart: peak={peak}"
        assert not old_thread.is_alive(), "stopped worker kept polling after restart"
    finally:
        release_first.set()
        allow_new.set()
        poller.stop()
    print("POLLER_RESTART_OK")


def pump_until(app, predicate, timeout=2.0):
    """Drive app ticks until `predicate` holds, draining queued payloads."""
    live = _FakeLive()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app._tick(live)
        if predicate():
            return True
        time.sleep(0.005)
    app._tick(live)
    return bool(predicate())


class _CountingRunsClient:
    """Fake client whose /api/runs payload advances on every fetch."""

    def __init__(self):
        self.runs_calls = 0
        self.fail = False

    def fetch(self):
        return {"server": {"players_online": 1}}

    def fetch_runs(self):
        self.runs_calls += 1
        if self.fail:
            raise SnapshotError("runs index unavailable")
        return {
            "runs": [
                {
                    "run_id": f"run-{self.runs_calls:02d}",
                    "kind": "torch-farm",
                    "status": "running",
                    "started": 1.0,
                    "elapsed": self.runs_calls,
                    "metrics": {"score": self.runs_calls},
                }
            ],
            "fields": [{"name": "score", "higher_is_better": True}],
        }


class _SlowClient:
    """Fake client that can hold a request open past a key-loop tick."""

    def __init__(self):
        self.runs_started = threading.Event()
        self.snapshot_started = threading.Event()
        self.release_runs = threading.Event()
        self.release_snapshot = threading.Event()
        self.block_runs = True
        self.block_snapshot = False
        self.runs_calls = 0
        self.fetch_calls = 0

    def fetch(self):
        self.fetch_calls += 1
        if self.block_snapshot:
            self.snapshot_started.set()
            self.release_snapshot.wait(2.0)
        return {"server": {"players_online": self.fetch_calls}}

    def fetch_config(self):
        return {}

    def fetch_runs(self):
        self.runs_calls += 1
        if self.block_runs:
            self.runs_started.set()
            self.release_runs.wait(2.0)
        return {
            "runs": [
                {
                    "run_id": "late-run",
                    "kind": "torch-farm",
                    "status": "running",
                }
            ]
        }


# --- rich-dependent half ------------------------------------------------
def test_panels():
    snap = snapshot_fixture()

    bar = render_tab_bar("market")
    bar_text = bar.plain
    for _, label in TABS:
        assert label in bar_text, f"tab label {label} missing from strip"
    assert ">Market" in bar_text, bar_text
    assert bar_text.count(">") == 1, "exactly one active tab"

    waiting = render_panel("overview", None)
    assert "waiting" in waiting.plain.lower(), waiting.plain

    unloaded = _plain(render_panel("config", snap))
    assert "config not loaded" in unloaded, unloaded

    panel = _plain(render_panel("overview", snap, rows=10))
    assert "1234.5" in panel, "treasury card missing"
    assert "players" in panel and "connections" in panel and "uptime" in panel
    assert "4200s" in panel, "uptime value missing"
    assert "healthy" in panel, "health card missing with players online"
    # Newest activity first, oldest past the row budget dropped (dashboard
    # shows the last ten, reversed).
    assert _names(panel) == [f"P{n}" for n in range(25, 15, -1)], _names(panel)

    short = _plain(render_panel("overview", snap, rows=3))
    assert _names(short) == ["P25", "P24", "P23"], _names(short)

    idle = _plain(render_panel("overview", snapshot_with(players_online=0), 5))
    assert "idle" in idle, "empty world should read idle"

    partial = _plain(render_panel("overview", {}, rows=5))
    assert "no activity yet" in partial and "no history samples yet" in partial

    assert sparkline([]) == ""
    assert sparkline([5, 5, 5]) == "+++", sparkline([5, 5, 5])
    assert sparkline([1, 2], 0) == "" and sparkline([1, 2], -5) == ""
    ramp = sparkline(list(range(100)))
    assert len(ramp) == 40 and ramp[0] == SPARK_FIRST and ramp[-1] == SPARK_LAST, ramp
    assert len(sparkline([1, 2])) == 2

    frame_text = _plain(frame("gm", snap, "live", 0.5, height=24))
    assert (
        ">GM" in frame_text
        and "live" in frame_text
        and "snapshot 0.5s old" in frame_text
    )
    print("PANELS_OK")


def test_panels_world():
    """World panel (TUI-2): rooms/exits/occupants + history + activity."""
    snap = snapshot_fixture()
    text = _plain(render_panel("world", snap, rows=5))
    assert "not ported" not in text, "world panel should be implemented"
    for heading in ("Rooms", "History", "Live activity"):
        assert heading in text, heading
    assert "Town Square" in text and "Wilds" in text
    assert "Guard (8/10)" in text, "npc hp missing"
    assert "Wolf (dead)" in text, "dead npc marker missing"
    assert "Pine Resin" in text and "north->Market" in text
    assert "wild" in text and "shelter" in text
    assert "players online" in text and "top score" in text
    # Activity is newest-first and capped to the row budget.
    assert _names(text) == [f"P{n}" for n in range(25, 20, -1)], _names(text)
    empty = _plain(render_panel("world", {}, rows=3))
    assert "no rooms in snapshot" in empty and "no activity yet" in empty
    print("WORLD_OK")


def test_panels_players():
    """Players panel (TUI-2): performance, scores, top-player tracker."""
    snap = snapshot_fixture()
    text = _plain(render_panel("players", snap, rows=5))
    assert "not ported" not in text, "players panel should be implemented"
    for heading in ("Performance", "Scores", "Character tracker"):
        assert heading in text, heading
    assert "9" in text and "40" in text, "performance numbers missing"
    assert "30.0" in text and "12.5" in text
    # The tracker follows the top scorer (b, no actions recorded).
    assert "b (lv5)" in text, "tracker did not pick the top scorer"
    assert "no tracked actions yet" in text
    empty = _plain(render_panel("players", {}, rows=3))
    assert "no players online" in empty and "no scores recorded yet" in empty
    print("PLAYERS_OK")


def test_panels_market():
    """Market panel (TUI-2): treasury, two-sided book, trades, by-item."""
    snap = snapshot_fixture()
    text = _plain(render_panel("market", snap, rows=5))
    assert "not ported" not in text, "market panel should be implemented"
    for heading in ("Treasury", "Orders (sell)", "Bids (buy)", "Trade history"):
        assert heading in text, heading
    assert "By item" in text
    assert "1234.5" in text and "88.0" in text and "77" in text
    assert "best bid" in text and "best ask" in text
    assert "Pine Resin" in text
    assert "0.3" in text and "2.7" in text, "tax/payout columns missing"
    # One ask at 3g, one bid at 2g -> low ask 3g, high bid 2g, spread 1g.
    assert "1g" in text, "per-item spread missing"
    empty = _plain(render_panel("market", {}, rows=3))
    assert "no trades yet" in empty and "no market items yet" in empty
    print("MARKET_OK")


def test_panels_dungeon():
    """Dungeon panel (TUI-3): buffs, bosses, clears, open instances."""
    snap = snapshot_fixture()
    text = _plain(render_panel("dungeon", snap, rows=5))
    assert "not ported" not in text, "dungeon panel should be implemented"
    for heading in ("Buffs", "Bosses", "Dungeon clears", "Dungeons"):
        assert heading in text, heading
    assert "XPx2 1:30 left" in text and "GOLDx2 inactive" in text
    assert "Rat King" in text and "40/100" in text and "7" in text
    assert "solo clears" in text and "solo max floor" in text
    assert "d1" in text and "a, b" in text
    assert "F1 0/2 cleared; F2 1/3 sealed" in text, text
    empty = _plain(render_panel("dungeon", {}, rows=3))
    assert "no active buffs" in empty and "no bosses alive" in empty
    assert "no dungeons opened yet" in empty
    print("DUNGEON_OK")


def test_panels_arena():
    """Arena panel: live, ladder and the read-only tournament sections (#1322)."""
    snap = snapshot_fixture()
    snap["arena"] = {
        "tournaments": {
            "season": 3,
            "season_matches": 5,
            "season_limit": 24,
            "standings": [
                {
                    "name": "A",
                    "rating": 1016,
                    "peak": 1020,
                    "wins": 1,
                    "losses": 0,
                    "draws": 0,
                    "matches": 1,
                }
            ],
            "standings_size": 1,
            "past_seasons": [
                {
                    "season": 2,
                    "matches": 24,
                    "standings": [{"name": "B", "rating": 990}],
                    "standings_size": 9,
                }
            ],
            "brackets": [
                {
                    "id": 4,
                    "champion": "A",
                    "rounds": [
                        {
                            "round": 1,
                            "matches": [{"a": "A", "b": "B", "score_a": 1}],
                        }
                    ],
                }
            ],
            "bracket_count": 4,
        }
    }
    text = _plain(render_panel("arena", snap, rows=5))
    assert "not ported" not in text, "arena panel should be implemented"
    for heading in (
        "Live matches",
        "Ladder",
        "Tournament standings",
        "Brackets",
        "Closed seasons",
        "Recent results",
    ):
        assert heading in text, heading
    assert "season 3: 5/24 matches" in text, text
    assert "#4 champion A" in text and "A 1.0 B" in text, text
    assert "season 2 (24 matches): 1. B 990 and 8 more" in text, text
    empty = _plain(render_panel("arena", {}, rows=3))
    assert "no tournament standings yet" in empty
    assert "no tournaments recorded" in empty
    assert "no closed seasons yet" in empty
    print("ARENA_OK")


def test_panels_agents():
    """Agents panel (TUI-3): roster with last action + merged feed."""
    snap = snapshot_fixture()
    text = _plain(render_panel("agents", snap, rows=5))
    assert "not ported" not in text, "agents panel should be implemented"
    for heading in ("Agents", "Agent activity"):
        assert heading in text, heading
    assert "30.0" in text and "12.5" in text
    assert "gather" in text and "travel" in text
    assert "a" in text and "b" in text
    feed = text.split("Agent activity", 1)[1]
    assert feed.index("travel") < feed.index("gather"), feed
    empty = _plain(render_panel("agents", {}, rows=3))
    assert "no agents online" in empty and "no tracked actions yet" in empty
    print("AGENTS_OK")


def test_panels_quests():
    """Quests panel (TUI-3): catalog, turn-ins, commissions, history."""
    snap = snapshot_fixture()
    text = _plain(render_panel("quests", snap, rows=5))
    assert "not ported" not in text, "quests panel should be implemented"
    for heading in ("Quests", "Recent turn-ins", "Commissions", "Commission history"):
        assert heading in text, heading
    assert "delver" in text and "remedy" in text
    assert "Guard" in text and "Healer" in text
    assert "25xp + 10g" in text and "12xp + 5g" in text
    assert "#7" in text and "2/5" in text and "20g + 15xp" in text
    assert "open" in text and "completed" in text
    assert "refund" not in text, "completed row must not show a refund split"
    empty = _plain(render_panel("quests", {}, rows=3))
    assert "no quests in catalog" in empty and "no turn-ins recorded yet" in empty
    assert "no commissions posted" in empty and "no commission history yet" in empty
    print("QUESTS_OK")


def test_panels_crafting():
    """Crafting panel (TUI-3): recipes, history, supply, flow."""
    snap = snapshot_fixture()
    text = _plain(render_panel("crafting", snap, rows=5))
    assert "not ported" not in text, "crafting panel should be implemented"
    for heading in (
        "Recipes",
        "Craft history",
        "Material supply",
        "Listed supply",
        "Command flow",
    ):
        assert heading in text, heading
    assert "Ancient Guardian Charm" in text and "Treant Bark" in text
    assert "Troll Hide" in text and "charm" in text
    assert "Pine Resin" in text and "3g" in text
    for label in ("gather", "craft", "take", "buy", "sell"):
        assert label in text, label
    empty = _plain(render_panel("crafting", {}, rows=3))
    assert "no recipes known" in empty and "no crafts yet" in empty
    assert "no loose materials on the ground" in empty
    assert "no listed supply" in empty
    print("CRAFTING_OK")


def test_panels_guilds():
    """Guilds panel (#588): aggregate totals, vault holdings, audit feed."""
    snap = snapshot_fixture()
    text = _plain(render_panel("guilds", snap, rows=5))
    assert "not ported" not in text, "guilds panel should be implemented"
    for heading in ("Guilds", "Guild activity"):
        assert heading in text, heading
    assert "chartered" in text and "vault gold" in text and "vault items" in text
    assert "120" in text, "vault gold total missing"
    assert "Iron Choir" in text
    # The ring is oldest-first; the panel reads newest-first.
    assert text.index("#2") < text.index("#1"), text
    empty = _plain(render_panel("guilds", {}, rows=3))
    assert "no guilds chartered yet" in empty and "no guild activity yet" in empty
    print("GUILDS_OK")


def test_panels_gm():
    """GM panel (TUI-4): treasury cards + catalog sizes and values."""
    snap = snapshot_fixture()
    text = _plain(render_panel("gm", snap, rows=5))
    assert "not ported" not in text, "gm panel should be implemented"
    for heading in ("Treasury", "Catalog"):
        assert heading in text, heading
    assert "1234.5" in text and "best bid" in text and "best ask" in text
    assert "players" in text and "items" in text and "rooms" in text
    assert "Pine Resin" in text and "town_square" in text
    empty = _plain(render_panel("gm", {}, rows=3))
    assert "Treasury" in empty and "Catalog" in empty
    assert "0.0" in empty and "-" in empty
    print("GM_OK")


def test_panels_config():
    """Config panel (TUI-4): read-only schema, section sizes, overrides."""
    snap = snapshot_fixture()
    text = _plain(
        render_panel("config", snap, rows=5, extras={"config": config_fixture()})
    )
    assert "not ported" not in text, "config panel should be implemented"
    for heading in ("Config", "Sections", "Overrides"):
        assert heading in text, heading
    assert "editable" in text and "read-only" not in text
    assert "Server" in text and "server_config.json" in text
    assert "combat" in text and "quests" in text
    assert "DUNGEON_BASE_HP" in text and "35" in text
    assert "DUNGEON_BASE_ATK" not in text, "defaults must not be listed as overrides"
    unloaded = _plain(render_panel("config", snap))
    assert "config not loaded" in unloaded, unloaded
    empty = _plain(
        render_panel(
            "config", snap, extras={"config": {"editable": False, "files": []}}
        )
    )
    assert "read-only" in empty and "config schema unavailable" in empty
    assert "all values at code defaults" in empty
    print("CONFIG_OK")


def test_panels_runs():
    """Runs panel (TUI-4): index summary + newest-first run table."""
    snap = snapshot_fixture()
    text = _plain(render_panel("runs", snap, rows=5, extras={"runs": runs_fixture()}))
    assert "not ported" not in text, "runs panel should be implemented"
    assert "Runs" in text and "indexed" in text and "running" in text
    assert "20261001-091530" in text and "20261002-101500" in text
    assert "torch-farm" in text and "torch-bot" in text
    assert "finished" in text and "running" in text
    assert "score=12.5" in text and "steps=2000" in text
    assert "_ts" not in text, "private metrics must not be shown"
    assert "1m40s" in text and "1m05s" in text, "elapsed formatting missing"
    assert text.index("20261002-101500") < text.index("20261001-091530"), text
    unloaded = _plain(render_panel("runs", snap))
    assert "runs not loaded yet" in unloaded, unloaded
    empty = _plain(render_panel("runs", snap, extras={"runs": {"runs": []}}))
    assert "no runs indexed yet" in empty, empty
    print("RUNS_OK")


def test_panels_runs_error():
    """A failed /api/runs fetch shows its error, not an empty index."""
    snap = snapshot_fixture()
    failure = _plain(
        render_panel("runs", snap, extras={"runs": {"error": "run log: HTTP 500"}})
    )
    assert "run log: HTTP 500" in failure, failure
    assert "no runs indexed yet" not in failure, failure
    empty = _plain(render_panel("runs", snap, extras={"runs": {"runs": []}}))
    assert "no runs indexed yet" in empty, empty
    print("RUNS_ERROR_OK")


def test_panels_plugins():
    """Plugins panel (#177): admission list and refusals, never a launch."""
    snap = snapshot_fixture()
    text = _plain(
        render_panel("plugins", snap, rows=5, extras={"plugins": plugins_fixture()})
    )
    assert "not ported" not in text, "plugins panel should be implemented"
    assert "Plugins" in text and "admitted" in text
    assert "linear" in text and "mybot" in text
    assert "built-in" in text and "drop-in" in text
    assert "epsilon" in text and "-" in text
    assert "Refused files" in text and "bad.py" in text
    assert "unknown agent_type" in text
    assert "read-only" in text
    unloaded = _plain(render_panel("plugins", snap))
    assert "plugins not loaded yet" in unloaded, unloaded
    empty = _plain(render_panel("plugins", snap, extras={"plugins": {"plugins": []}}))
    assert "no plugins admitted" in empty and "none" in empty, empty
    failure = _plain(
        render_panel("plugins", snap, extras={"plugins": {"error": "unavailable"}})
    )
    assert "unavailable" in failure, failure
    print("PLUGINS_OK")


def test_extras_panels_without_snapshot():
    """#1335: a tab's own payload renders before /api/state has answered."""
    cases = (
        ("config", config_fixture(), "server_config.json"),
        ("runs", runs_fixture(), "20261001-091530"),
        ("plugins", plugins_fixture(), "mybot"),
    )
    for tab, payload, marker in cases:
        text = _plain(render_panel(tab, None, extras={tab: payload}))
        assert marker in text, (tab, text)
        assert "waiting" not in text, (tab, text)
    waiting = _plain(render_panel("overview", None))
    assert "waiting" in waiting.lower(), waiting
    print("EXTRAS_WITHOUT_SNAPSHOT_OK")


def test_all_tabs_have_panels():
    """Every dashboard tab renders real content, not a placeholder."""
    snap = snapshot_fixture()
    extras = {
        "config": config_fixture(),
        "runs": runs_fixture(),
        "plugins": plugins_fixture(),
    }
    for tab in TAB_IDS:
        text = _plain(render_panel(tab, snap, rows=3, extras=extras))
        assert "not ported" not in text, tab
        assert text.strip(), tab
    print("TAB_PARITY_OK")


def test_presentation_vocabulary():
    """#1457: panels compose one table, card grid, player row and action feed."""
    from tui.panels import (
        PLAYER_COLUMNS,
        _action_feed,
        _card_grid,
        _player_cells,
        _table,
    )

    cards = _plain(_card_grid([("one", "1"), ("two", "2"), ("three", "3")], 2))
    lines = [line for line in cards.splitlines() if line.strip()]
    assert lines[0].split() == ["1", "2"], cards
    assert lines[1].split() == ["one", "two"], cards
    assert lines[2].split() == ["3"], cards
    assert lines[3].split() == ["three"], cards

    player = {
        "name": "p",
        "level": 3,
        "score": 4.25,
        "kills": 2,
        "deaths": 1,
        "gold": 7,
        "hp": 5,
        "max_hp": 10,
        "room": "Hall",
    }
    cells = _player_cells(2, player)
    assert len(PLAYER_COLUMNS) == 9, PLAYER_COLUMNS
    assert cells == ("2", "p", "3", "4.2", "2", "1", "7", "5/10", "Hall"), cells

    actions = [
        {"time": "t2", "who": "b", "cmd": "look", "detail": "2"},
        {"time": "t1", "who": "a", "cmd": "go", "detail": "1"},
    ]
    named = _plain(_action_feed(actions, rows=1, who=True))
    assert "t2" in named and "b" in named and "t1" not in named, named
    anonymous = _plain(_action_feed(actions))
    assert "player" not in anonymous and "b look" not in anonymous, anonymous

    body = _table([("h", {})], header_style="bold", expand=False)
    assert body.header_style == "bold" and body.expand is False
    print("PRESENTATION_VOCABULARY_OK")


# One sha256 per tab of the 100-column plain render with the shared fixture.
# Regenerate only when a panel's output is meant to change.
PANEL_DIGESTS = {
    "overview": "46c4810d0d88811fcff7b8e2a10307f87f95bb5ada761ab7c5defe018f1ddc22",
    "world": "1e79db3cc233ac8b3e79f04bdb91ef5dbd5892312f239ff9710399ebac62c08e",
    "players": "344236ec208ee59617a61b4d1e3786ab79030c4cbb0943ab27adbbbe8d71e955",
    "market": "f3c5d59d876bd9218deae9bfa7027e2442c62b247ac0f7e3830c7dee4eeb2f6e",
    "dungeon": "10edec30633dba989c5b35c62a3d63a679ef1e22d9d2d33cce2ee4d7230a4cb1",
    "arena": "61150b249ecaad41559baf2880782301e10c245fa64f62b9361e965d4b9f686d",
    "agents": "dae110ebdfcf91919e5254aa4972c87494bde1e3a56d35558f437aa1fbc177a0",
    "plugins": "3f1daf772fa29accd35e6e9e756ca76602fa25e4c47bc17ad75f19e7c65b3418",
    "quests": "4642e8efbd178f9902e72eda0a36bae2fbb86c9c4cc4eaecaf929ab160249abd",
    "crafting": "84782a6e5c752694d5c0da2035335589cee9a093c877d3a2a59c57e8c50772ea",
    "guilds": "ea7614f70b6a80cc9bc4be3023eb63a70572218a1c8362f6604916453acd40e3",
    "config": "a09489d5279f7b7caf76f92771aef9e5aacd185657f463713d726395bb39e64f",
    "runs": "77307a9d2e8b696b7df98f1604328fc6c28fd0a9d7e7aa9778f2d149054012a6",
    "gm": "3ed3d4a6c4494608aeef0f072911d4e0cb5711bf4c0f38890b60fcdfc7ddbe44",
}


def test_panel_render_snapshots():
    """#1457: every panel renders exactly as it did before the vocabulary."""
    extras = {
        "config": config_fixture(),
        "runs": runs_fixture(),
        "plugins": plugins_fixture(),
    }
    for tab in TAB_IDS:
        text = _plain(render_panel(tab, snapshot_fixture(), rows=5, extras=extras))
        digest = hashlib.sha256(text.encode()).hexdigest()
        assert digest == PANEL_DIGESTS[tab], f"{tab} render changed:\n{text}"
    print("PANEL_SNAPSHOTS_OK")


SPARK_FIRST = "."
SPARK_LAST = "@"


def _names(text):
    """Activity player names in render order."""
    return re.findall(r"(\w+) \(lv\d+\)", text)


def snapshot_with(**server_fields):
    snap = snapshot_fixture()
    snap["server"].update(server_fields)
    return snap


def _plain(renderable, width=100):
    """Flatten any renderable to text the way a terminal would see it."""
    from rich.console import Console

    console = Console(
        file=io.StringIO(),
        width=width,
        height=50,
        no_color=True,
        legacy_windows=False,
    )
    console.print(renderable)
    return console.file.getvalue()


def test_unknown_tab_placeholder():
    """#1329: the documented fallback must not crash on an unknown tab."""
    text = _plain(render_panel("bogus-tab", snapshot_fixture()))
    assert "bogus-tab is not ported" in text, text
    print("UNKNOWN_TAB_PLACEHOLDER_OK")


def test_interactive_needs_stdout_tty():
    """#1328: a redirected stdout must refuse the interactive view."""
    from tui import app as app_mod

    class _Stream:
        def __init__(self, tty):
            self._tty = tty

        def isatty(self):
            return self._tty

        def write(self, text):
            return len(text)

        def flush(self):
            pass

    class _Entered(Exception):
        pass

    def _enter(*args, **kwargs):
        raise _Entered

    saved = (app_mod.TuiApp, sys.stdin, sys.stdout)
    app_mod.TuiApp = _enter
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            for stdin_tty, stdout_tty, expected in (
                (True, True, "entered"),
                (True, False, 2),
                (False, True, 2),
                (False, False, 2),
            ):
                sys.stdin = _Stream(stdin_tty)
                sys.stdout = _Stream(stdout_tty)
                try:
                    code = app_mod.main([])
                except _Entered:
                    code = "entered"
                assert code == expected, (stdin_tty, stdout_tty, code)
    finally:
        app_mod.TuiApp, sys.stdin, sys.stdout = saved
    print("STDOUT_TTY_GUARD_OK")


def test_app_shell():
    server, port, handler = stub_server()
    try:
        poller = SnapshotPoller(SnapshotClient("127.0.0.1", port), interval=5.0)
        app = TuiApp(poller, "overview", _recording_console(), _ScriptedKeys(["r"]))
        assert app.frame() is not None

        assert app.handle("right") is True
        assert app.tab == "world"
        assert app.handle("left") is True and app.tab == "overview"
        assert app.handle("tab") is True and app.tab == "world"
        assert app.handle("shift+tab") is True and app.tab == "overview"
        assert app.handle("\t") is True and app.tab == "world"
        assert app.handle("shift+tab") is True and app.tab == "overview"
        assert app.handle("r") is True
        assert poller._refresh_requested, "r must queue a refresh on the worker"
        assert app.handle("p") is True and poller.paused()
        assert app.handle("p") is True and not poller.paused()
        assert app.handle("z") is True, "unknown keys are ignored"
        assert app.handle("q") is False, "q must quit"

        live = _FakeLive()
        app._tick(live)
        assert live.updates == 1
        app._tick(live)
        assert live.updates == 1, "no change must not repaint"
        app.handle("right")
        app._tick(live)
        assert live.updates == 2, "tab switch must repaint immediately"
        assert ">World" in live.last

        assert render_once(poller, "overview", 90, _recording_console()) == 0
    finally:
        handler.payload = b"{}"
        server.shutdown()
        server.server_close()

    # No server: --once still renders a frame and exits non-zero.
    quiet = SnapshotPoller(
        SnapshotClient("127.0.0.1", dead_port(), timeout=1.0), interval=5.0
    )
    assert render_once(quiet, "overview", 90, _recording_console()) == 1

    parser = build_parser()
    args = parser.parse_args([])
    assert (args.host, args.port, args.interval, args.tab, args.once) == (
        "127.0.0.1",
        8766,
        2.0,
        "overview",
        False,
    ), vars(args)
    assert parser.parse_args(["--once", "--port", "9999", "--tab", "gm"]).port == 9999
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            parser.parse_args(["--tab", "nope"])
            raise AssertionError("unknown tab must be rejected by argparse")
        except SystemExit:
            pass

    # A key name is decoded from a char already consumed off the stream,
    # with the escape sequence read from where that char left it.
    stream = io.StringIO("q\x1b[Cx\x1b")
    reader = KeyReader(stream)
    for expected in ("q", "right", "x", "esc"):
        char = stream.read(1)
        assert reader._key_name(char) == expected, (char, expected)
    reader = KeyReader(io.StringIO("q\x1b[Cx"))
    keys = []
    reader.start()
    deadline = time.time() + 2.0
    while time.time() < deadline:
        key = reader.poll()
        if key is not None:
            keys.append(key)
        elif keys:
            break
    reader.stop()
    assert keys == ["q", "right", "x", "quit"], keys
    print("APP_SHELL_OK")


def test_paused_view_repaints_on_resize():
    """#2394: a resize while paused must repaint at the new size."""
    import shutil

    poller = SnapshotPoller(None, interval=5.0)
    app = TuiApp(poller, "overview", _recording_console(), _ScriptedKeys())
    app.handle("p")
    assert poller.paused()

    sizes = [(90, 40), (90, 40), (120, 40), (120, 40), (120, 50)]
    original = shutil.get_terminal_size
    shutil.get_terminal_size = lambda: os.terminal_size(sizes.pop(0))
    try:
        live = _FakeLive()
        for _ in range(5):
            app._tick(live)
    finally:
        shutil.get_terminal_size = original
    assert live.updates == 3, live.updates  # first frame, wider, taller
    print("RESIZE_REPAINT_OK")


def test_render_once_without_snapshot():
    """#1331: --once must not claim a 0.0s old snapshot that never arrived."""
    from rich.console import Console

    poller = SnapshotPoller(
        SnapshotClient("127.0.0.1", dead_port(), timeout=1.0), interval=5.0
    )
    buf = io.StringIO()
    code = render_once(
        poller, "overview", 200, Console(file=buf, width=200, no_color=True)
    )
    text = buf.getvalue()
    assert code == 1, code
    assert "no data" in text and "0.0s old" not in text, text
    print("RENDER_ONCE_NO_SNAPSHOT_OK")


def test_key_reader_stop_restores_termios():
    """#964: stop() must release the blocked read so _cbreak restores state."""
    from tui import app as app_mod

    # A socketpair fd blocks in select() on every platform, unlike a pipe fd
    # on Windows, so the wakeup can be tested without a real terminal.
    src, sink = socket.socketpair()
    had_termios = app_mod.HAS_TERMIOS
    saved_tty = getattr(app_mod, "tty", None)
    saved_termios = getattr(app_mod, "termios", None)
    events = []

    class _FakeStream:
        def fileno(self):
            return src.fileno()

        def isatty(self):
            return True

    class _FakeTTY:
        @staticmethod
        def setcbreak(fd):
            events.append("cbreak")

    class _FakeTermios:
        TCSADRAIN = 2

        @staticmethod
        def tcsetattr(fd, when, attrs):
            events.append("restore")

    real_select = app_mod.select.select
    waiting = threading.Event()

    def traced_select(readers, writers, errors, timeout=None):
        waiting.set()
        return real_select(readers, writers, errors, timeout)

    app_mod.HAS_TERMIOS = True
    app_mod.tty = _FakeTTY
    app_mod.termios = _FakeTermios
    app_mod.select.select = traced_select
    try:
        reader = KeyReader(_FakeStream())
        reader.start()
        assert waiting.wait(2.0), "reader never reached the blocking read"
        assert reader._thread.is_alive()
        assert events == ["cbreak"], events

        reader.stop()
        assert (
            not reader._thread.is_alive()
        ), "stop() returned before the reader unwound"
        assert events == ["cbreak", "restore"], events
        assert reader.poll() == "quit"
    finally:
        app_mod.select.select = real_select
        app_mod.HAS_TERMIOS = had_termios
        if saved_tty is None:
            del app_mod.tty
        else:
            app_mod.tty = saved_tty
        if saved_termios is None:
            del app_mod.termios
        else:
            app_mod.termios = saved_termios
        sink.close()
        src.close()
    print("KEY_READER_STOP_OK")


def test_windows_console_keys():
    """#1334: a Windows console is read raw with msvcrt, not cooked stdin."""
    from tui import app as app_mod

    class _FakeConsole:
        def __init__(self):
            self.pending = list("q\xe0M\x1b\x03")

        def kbhit(self):
            return bool(self.pending)

        def getwch(self):
            return self.pending.pop(0)

    class _FakeStream:
        def isatty(self):
            return True

        def fileno(self):
            return 0

    saved_msvcrt = app_mod.msvcrt
    saved_termios = app_mod.HAS_TERMIOS
    app_mod.msvcrt = _FakeConsole()
    app_mod.HAS_TERMIOS = False
    try:
        reader = KeyReader(_FakeStream())
        reader.start()
        keys = []
        deadline = time.time() + 2.0
        while time.time() < deadline and len(keys) < 4:
            key = reader.poll()
            if key is not None:
                keys.append(key)
            else:
                time.sleep(0.01)
        reader.stop()
        assert keys == ["q", "right", "esc", "ctrl+c"], keys
    finally:
        app_mod.msvcrt = saved_msvcrt
        app_mod.HAS_TERMIOS = saved_termios
    print("WINDOWS_KEYS_OK")


def test_app_extras():
    """Tabs with their own endpoint load it on entry and on refresh."""
    server, port = path_server(
        {
            "/api/state": snapshot_fixture(),
            "/api/config": config_fixture(),
            "/api/plugins": plugins_fixture(),
        }
    )
    try:
        poller = SnapshotPoller(SnapshotClient("127.0.0.1", port), interval=0.005)
        app = TuiApp(poller, "config", _recording_console(), _ScriptedKeys())
        assert app.extras == {}
        app.start()
        assert pump_until(app, lambda: "config" in app.extras)
        assert app.extras["config"]["editable"] is True
        assert poller.refresh() is True
        text = _plain(app.frame())
        assert "config not loaded" not in text and "server_config.json" in text
        app.handle("r")
        assert pump_until(
            app, lambda: app.extras.get("config", {}).get("editable") is True
        )
        app.handle("right")
        assert app.tab == "runs"
        assert pump_until(app, lambda: "error" in app.extras.get("runs", {}))
        plugin_app = TuiApp(poller, "plugins", _recording_console(), _ScriptedKeys())
        plugin_app.start()
        assert pump_until(plugin_app, lambda: "plugins" in plugin_app.extras)
        text = _plain(plugin_app.frame())
        assert "mybot" in text and "Refused files" in text, text
        app.stop()
    finally:
        server.shutdown()
        server.server_close()
    print("APP_EXTRAS_OK")


def test_parser_positive_ranges():
    """#1006: non-positive intervals and timeouts are rejected by argparse."""
    parser = build_parser()
    args = parser.parse_args(["--interval", "0.01", "--timeout", "0.05"])
    assert (args.interval, args.timeout) == (0.01, 0.05), vars(args)
    for flag in ("--interval", "--timeout"):
        for value in ("0", "-1", "-0.25", "nan", "inf"):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                try:
                    parser.parse_args([flag, value])
                except SystemExit as exc:
                    assert exc.code == 2, (flag, value, exc.code)
                else:
                    raise AssertionError(f"{flag} {value} must be rejected")
            assert "finite number > 0" in err.getvalue(), (flag, value, err.getvalue())
    print("PARSER_RANGES_OK")


def test_parser_width_positive():
    """#2392: a width below 1 is rejected instead of printing nothing."""
    parser = build_parser()
    assert parser.parse_args(["--width", "1"]).width == 1
    for value in ("0", "-5"):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            try:
                parser.parse_args(["--width", value])
            except SystemExit as exc:
                assert exc.code == 2, (value, exc.code)
            else:
                raise AssertionError(f"--width {value} must be rejected")
        assert "integer >= 1" in err.getvalue(), (value, err.getvalue())
    print("PARSER_WIDTH_OK")


def test_runs_extra_repolls_while_active():
    """#1005: the Runs payload advances without leaving and re-entering."""
    client = _CountingRunsClient()
    poller = SnapshotPoller(client, interval=0.005)
    app = TuiApp(
        poller,
        "runs",
        _recording_console(),
        _ScriptedKeys(),
        runs_interval=0.05,
    )
    app.start()
    try:
        assert pump_until(app, lambda: "runs" in app.extras)
        first = app.extras["runs"]["runs"][0]["run_id"]
        assert first == "run-01", first
        assert pump_until(app, lambda: app.extras["runs"]["runs"][0]["run_id"] != first)
        second = app.extras["runs"]["runs"][0]["run_id"]
        assert int(second.split("-")[1]) > int(first.split("-")[1]), second
        assert app.tab == "runs", "no navigation should be needed to refresh"
        assert second in _plain(app.frame()), "rendered extras must advance"
        early = client.runs_calls
        for _ in range(20):
            app._tick(_FakeLive())
        assert client.runs_calls - early <= 1, "must not fetch on every render tick"
        app._next_runs_poll = float("inf")
        assert pump_until(app, lambda: not app.poller._extra_pending)
        app._tick(_FakeLive())
        second = app.extras["runs"]["runs"][0]["run_id"]
        client.fail = True
        app.request_tab_extra()
        assert pump_until(app, lambda: "runs index unavailable" in _plain(app.frame()))
        assert (
            app.extras["runs"]["runs"][0]["run_id"] == second
        ), "a failed poll must not blank the last good payload"
    finally:
        app.stop()
    print("RUNS_REPOLL_OK")


def test_key_loop_never_blocks_on_http():
    """#1007: tab keys and manual refresh never wait on a slow endpoint."""
    client = _SlowClient()
    poller = SnapshotPoller(client, interval=0.005)
    app = TuiApp(poller, "config", _recording_console(), _ScriptedKeys(["right"]))
    app.start()
    try:
        started = time.monotonic()
        key = app.keys.poll()
        assert key == "right" and app.handle(key) is True
        assert app.tab == "runs"
        assert time.monotonic() - started < 0.5, "tab key blocked on /api/runs"
        assert client.runs_started.wait(2.0), "worker never started the runs fetch"
        for _ in range(5):
            started = time.monotonic()
            assert app.handle("left") is True
            assert app.handle("right") is True
            app._tick(_FakeLive())
            assert (
                time.monotonic() - started < 0.5
            ), "key loop blocked with a fetch pending"
        assert "runs" not in app.extras, "payload must land on a later tick"
        client.release_runs.set()
        assert pump_until(app, lambda: "runs" in app.extras)
        assert "late-run" in _plain(app.frame())
    finally:
        client.release_runs.set()
        app.stop()

    refresh_client = _SlowClient()
    refresh_client.block_snapshot = True
    refresh_client.block_runs = False
    refresh_poller = SnapshotPoller(refresh_client, interval=0.005)
    refresh_app = TuiApp(
        refresh_poller, "overview", _recording_console(), _ScriptedKeys()
    )
    refresh_app.start()
    try:
        assert refresh_client.snapshot_started.wait(2.0)
        started = time.monotonic()
        assert refresh_app.handle("r") is True
        assert time.monotonic() - started < 0.5, "r blocked on /api/state"
        refresh_client.release_snapshot.set()
        assert pump_until(
            refresh_app,
            lambda: (refresh_poller.snapshot() or {})
            .get("server", {})
            .get("players_online", 0)
            >= 2,
        )
    finally:
        refresh_client.release_snapshot.set()
        refresh_app.stop()
    print("KEY_LOOP_ASYNC_OK")


class _ScriptedKeys:
    def __init__(self, keys=()):
        self.keys = list(keys)

    def start(self):
        pass

    def stop(self):
        pass

    def poll(self):
        return self.keys.pop(0) if self.keys else None


class _FakeLive:
    def __init__(self):
        self.updates = 0
        self.last = ""

    def update(self, renderable, refresh=False):
        self.updates += 1
        self.last = _plain(renderable)


def _recording_console():
    from rich.console import Console

    return Console(file=io.StringIO(), width=90, height=40, no_color=True)


# --- dependency containment --------------------------------------------
def test_engine_never_imports_rich():
    """rich is ops tooling: importing tui/ must not drag it in, and no
    engine, ML or test module may import it either."""
    out = subprocess.run(
        [sys.executable, "-c", "import sys, tui; print('rich' in sys.modules)"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    assert out.stdout.strip() == "False", out.stdout

    engine_dirs = ("ml", "torch_agents", "tests")
    engine_files = [
        os.path.join(ROOT, name)
        for name in ("server.py", "start.py", "config_write.py", "config_schema.py")
    ]
    for name in engine_dirs:
        parent = os.path.dirname(ROOT) if name == "tests" else ROOT
        base = os.path.join(parent, name)
        for dirpath, _, filenames in os.walk(base):
            engine_files.extend(
                os.path.join(dirpath, f) for f in filenames if f.endswith(".py")
            )
    pattern = re.compile(r"^\s*(import rich|from rich)", re.MULTILINE)
    offenders = [
        os.path.relpath(path, ROOT)
        for path in engine_files
        if os.path.abspath(path) != os.path.abspath(__file__)
        and pattern.search(Path(path).read_text(encoding="utf-8", errors="replace"))
    ]
    assert not offenders, f"rich leaked outside tui/: {offenders}"
    print("ENGINE_DEP_OK")


def main():
    test_tabs_mirror_dashboard()
    test_tab_sections_mirror_dashboard()
    test_tab_navigation()
    test_client_fetches_and_fails_cleanly()
    test_client_extra_paths()
    test_client_brackets_ipv6_hosts()
    test_package_docstring_names_every_endpoint()
    test_client_survives_http_exceptions()
    test_poller_keeps_last_good_snapshot()
    test_poller_wakes_for_requests()
    test_entry_point_only_blames_rich()
    test_poller_stop_is_bounded()
    test_poller_restart_does_not_revive_blocked_worker()
    test_engine_never_imports_rich()
    if HAVE_RICH:
        test_panels()
        test_panels_world()
        test_panels_players()
        test_panels_market()
        test_panels_dungeon()
        test_panels_arena()
        test_panels_agents()
        test_panels_quests()
        test_panels_crafting()
        test_panels_guilds()
        test_panels_gm()
        test_panels_config()
        test_panels_runs()
        test_panels_runs_error()
        test_panels_plugins()
        test_extras_panels_without_snapshot()
        test_all_tabs_have_panels()
        test_presentation_vocabulary()
        test_panel_render_snapshots()
        test_unknown_tab_placeholder()
        test_app_shell()
        test_paused_view_repaints_on_resize()
        test_interactive_needs_stdout_tty()
        test_render_once_without_snapshot()
        test_key_reader_stop_restores_termios()
        test_windows_console_keys()
        test_app_extras()
        test_parser_positive_ranges()
        test_parser_width_positive()
        test_runs_extra_repolls_while_active()
        test_key_loop_never_blocks_on_http()
    else:
        print("PANELS_OK skipped (rich not installed)")
        print("WORLD_OK skipped (rich not installed)")
        print("PLAYERS_OK skipped (rich not installed)")
        print("MARKET_OK skipped (rich not installed)")
        print("DUNGEON_OK skipped (rich not installed)")
        print("ARENA_OK skipped (rich not installed)")
        print("AGENTS_OK skipped (rich not installed)")
        print("QUESTS_OK skipped (rich not installed)")
        print("CRAFTING_OK skipped (rich not installed)")
        print("GUILDS_OK skipped (rich not installed)")
        print("GM_OK skipped (rich not installed)")
        print("CONFIG_OK skipped (rich not installed)")
        print("RUNS_OK skipped (rich not installed)")
        print("RUNS_ERROR_OK skipped (rich not installed)")
        print("PLUGINS_OK skipped (rich not installed)")
        print("EXTRAS_WITHOUT_SNAPSHOT_OK skipped (rich not installed)")
        print("TAB_PARITY_OK skipped (rich not installed)")
        print("PRESENTATION_VOCABULARY_OK skipped (rich not installed)")
        print("PANEL_SNAPSHOTS_OK skipped (rich not installed)")
        print("UNKNOWN_TAB_PLACEHOLDER_OK skipped (rich not installed)")
        print("APP_SHELL_OK skipped (rich not installed)")
        print("STDOUT_TTY_GUARD_OK skipped (rich not installed)")
        print("RENDER_ONCE_NO_SNAPSHOT_OK skipped (rich not installed)")
        print("KEY_READER_STOP_OK skipped (rich not installed)")
        print("WINDOWS_KEYS_OK skipped (rich not installed)")
        print("APP_EXTRAS_OK skipped (rich not installed)")
        print("PARSER_RANGES_OK skipped (rich not installed)")
        print("RUNS_REPOLL_OK skipped (rich not installed)")
        print("KEY_LOOP_ASYNC_OK skipped (rich not installed)")
    print("ALL_TUI_OK")


if __name__ == "__main__":
    main()

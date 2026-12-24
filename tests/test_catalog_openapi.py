"""Read-only exports (#2292, #2297): catalog shape and OpenAPI coverage.

Run from the repo root:  python tests/test_catalog_openapi.py
No server is started: do_GET is compiled out of server.py and driven with a
stub handler, and the OpenAPI paths are checked against the route literals in
do_GET/do_POST so the document cannot drift from the code.
"""

import ast
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(BASE, "src")
sys.path.insert(0, ROOT)
import server as srv  # noqa: E402

SRC = os.path.join(ROOT, "server.py")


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


class Stub:
    def __init__(self, path):
        self.path = path
        self.headers = {"Host": "localhost:8766"}
        self.client_address = ("127.0.0.1", 12345)
        self.calls = []
        self._raw_headers = b""

    def _send(self, body, content_type, status=200):
        self.calls.append(("send", body, content_type, status))

    def _send_json(self, obj, status=200):
        self.calls.append(("json", obj, status))

    def send_error(self, code, *args, **kwargs):
        self.calls.append(("error", code))


def call_get(path, headers=None):
    stub = Stub(path)
    stub.headers = dict(stub.headers, **(headers or {}))
    handler_method("do_GET")(stub)
    assert len(stub.calls) == 1, stub.calls
    return stub.calls[0]


def test_catalog_route():
    kind, catalog, status = call_get("/api/catalog")
    assert kind == "json" and status == 200, (kind, status)
    assert set(catalog) == {"items", "recipes", "quests", "market"}, catalog.keys()
    assert catalog["items"], "item catalog is empty"
    assert list(catalog["items"]) == sorted(catalog["items"]), "items are unsorted"
    for iid, item in catalog["items"].items():
        assert item.get("name"), iid
    assert catalog["recipes"], "recipe catalog is empty"
    for recipe in catalog["recipes"]:
        assert recipe.get("id"), recipe
        assert recipe.get("result"), recipe
        assert "inputs" in recipe and "tier" in recipe, recipe
    assert list(catalog["quests"]) == sorted(catalog["quests"]), "quests are unsorted"
    assert set(catalog["quests"]) == set(srv.QUESTS), catalog["quests"].keys()
    for qid, quest in catalog["quests"].items():
        assert quest.get("giver_name"), qid
        assert "reward_xp" in quest and "objective" in quest, qid
    market = catalog["market"]
    assert market["tax_rate"] == srv.TAX_RATE
    assert market["tax_min"] == srv.TAX_MINIMUM
    assert market["order_ttl_s"] == srv.MARKET_ORDER_TTL_SECONDS
    assert market["slots_max"] == srv.MARKET_SLOTS_MAX
    assert market["price_max"] == srv.MARKET_PRICE_MAX
    # No live player, order or score data rides along.
    assert not {"players", "scores", "orders", "bids"} & set(catalog)
    # JSON-safe and stable across two builds.
    assert json.dumps(catalog) == json.dumps(srv._catalog_payload())
    print("CATALOG_ROUTE_OK")


def test_catalog_is_a_copy():
    payload = srv._catalog_payload()
    assert payload["items"] is not srv.ITEM_DEFS
    iid = next(iter(payload["items"]))
    assert payload["items"][iid] is not srv.ITEM_DEFS[iid]
    assert payload["market"] is not srv._market_metadata()
    print("CATALOG_COPY_OK")


def routed_operations():
    """(verb, path) pairs from the route literals in do_GET/do_POST."""
    pairs = set()
    for name, verb in (("do_GET", "get"), ("do_POST", "post")):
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
        for node in ast.walk(method):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if not value.startswith("/"):
                    continue
                path = value.rstrip("/") or "/"
                if path == "/api/arena":
                    # Prefix match: the id is the last segment.
                    path = "/api/arena/{match_id}"
                pairs.add((verb, path))
    return pairs


def test_whoami_route():
    kind, body, status = call_get("/api/whoami")
    assert kind == "json" and status == 200, (kind, status)
    client = body["client"]
    assert client["peer"] == "127.0.0.1", client
    assert client["loopback"] is True and client["writes_allowed"] is True, client
    assert client["host"] == "localhost:8766" and client["user_agent"] == "", client
    assert body["server"]["protocol_version"] == srv.PROTOCOL_VERSION
    assert body["server"]["ws_port"] == srv.PORT
    assert body["server"]["http_port"] == srv.HTTP_PORT
    assert isinstance(body["server"]["uptime_s"], int)
    session = body["session"]
    assert session["connections"] == len(srv.players), session
    assert session["peer_activity_streams"] == 0, session
    assert body["limits"] == srv._limits_payload()["settings"]
    assert json.dumps(body)
    print("WHOAMI_ROUTE_OK")


def test_whoami_identity_and_bounds():
    kind, body, status = call_get(
        "/api/whoami",
        {"Host": "127.0.0.1:8766", "User-Agent": "probe"},
    )
    assert body["client"]["host"] == "127.0.0.1:8766", body["client"]
    assert body["client"]["user_agent"] == "probe", body["client"]
    # A remote peer is identified as such and may not write.
    remote = srv._whoami_payload("10.0.0.5", "h" * 500, "u" * 500)
    assert remote["client"]["loopback"] is False, remote["client"]
    assert remote["client"]["writes_allowed"] is False, remote["client"]
    assert len(remote["client"]["host"]) == 200, remote["client"]
    assert len(remote["client"]["user_agent"]) == 200, remote["client"]
    print("WHOAMI_IDENTITY_OK")


def test_limits_route():
    kind, body, status = call_get("/api/limits")
    assert kind == "json" and status == 200, (kind, status)
    assert set(body) == {"settings", "usage"}, body.keys()
    settings = body["settings"]
    assert settings["max_connections"] == srv.MAX_TOTAL_CONNECTIONS
    assert settings["max_peer_connections"] == srv.MAX_PEER_CONNECTIONS
    assert settings["max_room_players"] == srv.MAX_PLAYERS_PER_ROOM
    assert settings["http_body_max"] == {
        "config": srv._CONFIG_BODY_MAX,
        "train": srv._TRAIN_BODY_MAX,
        "agents": srv._AGENT_BODY_MAX,
    }
    stream = settings["activity_stream"]
    assert stream["max_subscribers"] == srv.ACTIVITY_STREAM_MAX_SUBSCRIBERS
    assert stream["max_per_client"] == srv.ACTIVITY_STREAM_MAX_PER_CLIENT
    assert stream["max_seconds"] == srv.ACTIVITY_STREAM_MAX_SECONDS
    assert settings["gm_command_cooldown_s"] == srv.GM_CMD_COOLDOWN_SECONDS
    usage = body["usage"]
    assert usage["connections"] == len(srv.players), usage
    assert usage["activity_subscribers"] == len(srv.activity_subscribers), usage
    assert usage["gm_streams"] == len(srv.GM_STREAMS), usage
    assert usage["busiest_peer_connections"] >= 0, usage
    # Counts only: no peer address or player name in the usage block.
    text = json.dumps(usage)
    assert "127.0.0.1" not in text, text
    print("LIMITS_ROUTE_OK")


def returned_statuses(name):
    """Status codes a module-level function can return as (status, payload)."""
    with open(SRC, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    codes = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.Return) or not isinstance(node.value, ast.Tuple):
            continue
        first = node.value.elts[0] if node.value.elts else None
        if isinstance(first, ast.Constant) and isinstance(first.value, int):
            codes.add(first.value)
    return codes


def test_openapi_response_codes():
    # Every refusal a POST helper can return is in the document, so a new
    # 409/500 branch cannot ship undescribed (#2297).
    handlers = {
        "/api/config": "_config_apply",
        "/api/train/start": "_train_start",
        "/api/train/stop": "_train_stop",
        "/api/agents/start": "_agents_start",
        "/api/agents/stop": "_agents_stop",
    }
    doc = srv._openapi_payload()
    for path, helper in handlers.items():
        op = doc["paths"][path]["post"]
        documented = {int(code) for code in op["responses"]}
        source = returned_statuses(helper)
        assert source, (path, helper)
        assert source <= documented, (path, helper, sorted(source - documented))
    print("OPENAPI_RESPONSE_CODES_OK")


def test_openapi_covers_routes():
    kind, doc, status = call_get("/api/openapi.json")
    assert kind == "json" and status == 200, (kind, status)
    assert doc["openapi"].startswith("3.1"), doc["openapi"]
    assert doc["info"]["title"] and doc["info"]["version"], doc["info"]
    described = {
        (method, path) for path, item in doc["paths"].items() for method in item
    }
    routed = routed_operations()
    assert routed - described == set(), f"undescribed routes: {routed - described}"
    assert described - routed == set(), f"stale paths: {described - routed}"
    for path, item in doc["paths"].items():
        for method, op in item.items():
            assert op.get("summary"), (path, method)
            assert op.get("responses"), (path, method)
    assert json.dumps(doc) == json.dumps(srv._openapi_payload())
    print("OPENAPI_ROUTES_OK")


if __name__ == "__main__":
    test_catalog_route()
    test_catalog_is_a_copy()
    test_whoami_route()
    test_whoami_identity_and_bounds()
    test_limits_route()
    test_openapi_covers_routes()
    test_openapi_response_codes()
    print("ALL_CATALOG_OPENAPI_OK")

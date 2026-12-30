"""Shared fixtures for test clusters whose bodies are identical.

Both ``import helpers_fixtures`` (direct suite invocation) and
``from tests import helpers_fixtures`` (root-on-sys.path invocation) work.
"""

import ast
import os
import sys

SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "server.py"
)


def _server():
    root = os.path.dirname(SRC)
    if root not in sys.path:
        sys.path.insert(0, root)
    import server

    return server


def intel_row(seq, ts, **kw):
    rec = {
        "seq": seq,
        "ts": ts,
        "guild": 1,
        "observer": "aria",
        "room": "deep_forest",
        "kind": "hostile",
        "subject": "treant",
        "value": "alive",
        "confidence": 100,
        "source": "sensor",
        "repeats": 1,
        "first_ts": ts,
    }
    rec.update(kw)
    return rec


def handler_method(name):
    srv = _server()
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


def freight_player(name, room, gold, inventory=(), pid=900):
    srv = _server()
    return srv.Player(
        ws=None,
        id=pid,
        name=name,
        logged_in=True,
        hp=20,
        max_hp=20,
        room=room,
        gold=gold,
        inventory=list(inventory),
    )

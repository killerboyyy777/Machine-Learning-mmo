"""Unit tests for the MCP tool table and its generic dispatch (#1458).

Run from the repo root:  python tests/test_mcp_tools.py

Each tool is one TOOLS row: the wire schema plus the bridge command, argument
mapping and expected frames. These tests drive McpServer._tools_call through a
recording bridge, so a row that disagrees with the hand-written expectation
fails without a live game server.
"""

import asyncio
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from harness.mcp_stdio import (  # noqa: E402
    PRESET_NAMES,
    TOOL_SCHEMAS,
    TOOLS,
    McpServer,
    RpcError,
    tools_for_preset,
)

WIRE_KEYS = {"name", "title", "description", "inputSchema", "annotations"}
TAGS = {"presets"}
GOLDEN = Path(__file__).with_name("mcp_tools_expected.json")

CALLS = {
    "game_look": ({}, ("look", None, ("room",))),
    "game_stats": ({}, ("stats", None, ("stats",))),
    "game_move": (
        {"dir": "west"},
        ("move", {"dir": "west"}, ("room", "stats", "death")),
    ),
    "game_attack": (
        {"target": "rat"},
        ("attack", {"target": "rat"}, ("room", "stats", "death", "combat", "message")),
    ),
    "game_take": (
        {"item": "herb"},
        ("take", {"item": "herb"}, ("room", "stats", "death")),
    ),
    "game_rest": ({}, ("rest", None, ("room", "stats", "death", "message"))),
    "game_buy": (
        {"item": "potion"},
        ("buy", {"item": "potion"}, ("room", "stats", "death")),
    ),
    "game_sell": (
        {"item": "potion"},
        ("sell", {"item": "potion"}, ("room", "stats", "death")),
    ),
    "game_equip": (
        {"item": "herb"},
        ("equip", {"item": "herb"}, ("room", "stats", "death")),
    ),
    "game_use": (
        {"item": "potion"},
        ("use", {"item": "potion"}, ("room", "stats", "death", "message")),
    ),
    "game_craft": (
        {"recipe": "oil"},
        ("craft", {"recipe": "oil"}, ("room", "stats", "death")),
    ),
    "game_gather": ({}, ("gather", None, ("room", "stats", "death"))),
    "game_heal": ({}, ("heal", None, ("room", "stats", "death", "message"))),
    "game_drop": (
        {"item": "herb"},
        ("drop", {"item": "herb"}, ("room", "stats", "death")),
    ),
    "companion_script_set": (
        {"script": "harvest_loop"},
        (
            "companion",
            {"action": "script", "sub": "set", "script": "harvest_loop"},
            ("message",),
        ),
    ),
    "companion_script_show": (
        {},
        ("companion", {"action": "script", "sub": "show"}, ("message",)),
    ),
    "companion_script_clear": (
        {},
        ("companion", {"action": "script", "sub": "clear"}, ("message",)),
    ),
    "companion_status": (
        {},
        ("companion", {"action": "status"}, ("companion",)),
    ),
}


class RecordingBridge:
    def __init__(self):
        self.calls = []

    async def command(self, cmd, params=None, *, expect):
        self.calls.append((cmd, params, tuple(expect)))
        return {
            "ok": True,
            "command": cmd,
            "events": [],
            "state": {},
            "truncated": False,
        }

    def summary(self):
        return {"room": None, "stats": None}


def call(name, arguments=None):
    bridge = RecordingBridge()
    server = McpServer(bridge)
    params = {"name": name}
    if arguments is not None:
        params["arguments"] = arguments
    result = asyncio.run(server._tools_call(params))
    return bridge, result


def test_table_shape():
    assert {tool["name"] for tool in TOOLS} == set(CALLS)
    for tool in TOOLS:
        assert set(tool) - {"dispatch"} <= WIRE_KEYS | TAGS, set(tool)
        assert set(tool) >= {"name", "dispatch"}
        dispatch = tool["dispatch"]
        assert dispatch["command"]
        assert dispatch["expect"]
        required = set(tool["inputSchema"].get("required", ()))
        assert set(dispatch.get("args", ())) <= required, tool["name"]
    print("MCP_TOOL_TABLE_OK")


def test_preset_tags():
    for tool in TOOLS:
        assert "presets" in tool, tool["name"]
        tags = tool["presets"]
        assert tags, tool["name"]
        assert set(tags) <= set(PRESET_NAMES), (tool["name"], tags)
        assert len(set(tags)) == len(tags), (tool["name"], tags)
    basic = {tool["name"] for tool in tools_for_preset("basic")}
    assert basic == {
        "game_look",
        "game_move",
        "game_attack",
        "game_gather",
        "game_stats",
    }, basic
    full = {tool["name"] for tool in tools_for_preset("full")}
    assert full == {tool["name"] for tool in TOOLS}, full
    try:
        tools_for_preset("nope")
    except ValueError as exc:
        assert "nope" in str(exc), exc
    else:
        raise AssertionError("unknown preset accepted")
    print("MCP_TOOL_PRESETS_OK")


def test_wire_schemas_unchanged():
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert TOOL_SCHEMAS == expected["tools"]
    assert all("dispatch" not in tool for tool in TOOL_SCHEMAS)
    assert all("presets" not in tool for tool in TOOL_SCHEMAS)
    print("MCP_TOOL_WIRE_OK")


def test_server_preset_filters_tools():
    server = McpServer(RecordingBridge(), tools=tools_for_preset("basic"))
    reply = asyncio.run(
        server._handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    )
    assert {tool["name"] for tool in reply["result"]["tools"]} == {
        "game_look",
        "game_move",
        "game_attack",
        "game_gather",
        "game_stats",
    }, reply
    assert all("presets" not in tool for tool in reply["result"]["tools"])
    try:
        asyncio.run(
            server._tools_call({"name": "game_buy", "arguments": {"item": "potion"}})
        )
    except RpcError as exc:
        assert exc.code == -32602, exc.code
    else:
        raise AssertionError("tool outside the preset was accepted")
    print("MCP_TOOL_PRESET_SERVER_OK")


def test_dispatch_matches_expectations():
    for name, (arguments, expected) in CALLS.items():
        bridge, result = call(name, arguments)
        assert bridge.calls == [expected], (name, bridge.calls)
        assert result["isError"] is False, (name, result)
        payload = json.loads(result["content"][0]["text"])
        assert payload["command"] == expected[0], (name, payload)
    print("MCP_TOOL_DISPATCH_OK")


def test_rejected_calls_never_reach_the_bridge():
    cases = [
        ("game_nope", {}),
        ("game_move", {"dir": "west", "extra": 1}),
        ("game_move", {}),
        ("game_move", {"dir": ""}),
        ("game_move", {"dir": 5}),
        ("companion_script_set", {"script": " "}),
        ("game_look", []),
    ]
    for name, arguments in cases:
        bridge = RecordingBridge()
        server = McpServer(bridge)
        try:
            asyncio.run(server._tools_call({"name": name, "arguments": arguments}))
        except RpcError as exc:
            assert exc.code == -32602, (name, arguments, exc.code)
        else:
            raise AssertionError(f"{name} accepted {arguments!r}")
        assert bridge.calls == [], (name, bridge.calls)
    print("MCP_TOOL_REJECTION_OK")


if __name__ == "__main__":
    test_table_shape()
    test_preset_tags()
    test_wire_schemas_unchanged()
    test_server_preset_filters_tools()
    test_dispatch_matches_expectations()
    test_rejected_calls_never_reach_the_bridge()
    print("MCP_TOOLS_OK")

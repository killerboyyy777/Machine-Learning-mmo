"""Minimal MCP stdio server: JSON-RPC 2.0, newline-delimited."""

import asyncio
import json
import math
import os
import sys
import threading
import traceback

from harness import __version__
from harness.bridge import BridgeError

SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[-1]
# MCP removed JSON-RPC batching in 2025-03-26, so only a client that
# negotiated the older revision may send a batch (#1618).
BATCH_PROTOCOL_VERSION = "2024-11-05"
# A single stdin line is capped so a client that never sends a newline
# cannot grow the reader buffer without bound (#1625).
MAX_LINE_BYTES = 4 * 1024 * 1024
_LINE_TOO_LONG = object()


def _valid_request_id(value):
    """A JSON-RPC id is a string, number or null; never a bool or a non-finite float.

    json.dumps writes Infinity back out, which no strict client can parse, and
    a boolean is not a JSON-RPC id at all (#2305).
    """
    if isinstance(value, bool):
        return False
    if not isinstance(value, (str, int, float, type(None))):
        return False
    return not (isinstance(value, float) and not math.isfinite(value))


MINIMAL = {"type": "object", "properties": {}, "additionalProperties": False}
# A successful no-op (rest, heal or use at full HP) answers with only a
# message frame, so these commands must also settle on one (#1340).
STATE_OR_MESSAGE = ("room", "stats", "death", "message")
ACTION_FRAMES = ("room", "stats", "death")
# An attack can answer with only combat text (an arena hit) or a message,
# so it must settle on those too (#1771).
ATTACK_FRAMES = ACTION_FRAMES + ("combat", "message")
_DISPATCH = "dispatch"
_PRESETS = "presets"
BASIC = "basic"
FULL = "full"
PRESET_NAMES = (BASIC, FULL)

TOOLS = [
    {
        "name": "game_look",
        "presets": (BASIC, FULL),
        "dispatch": {"command": "look", "expect": ("room",)},
        "title": "Look at the current room",
        "description": (
            "Read the character's current room: description, exits, NPCs, "
            "ground items, loose gold, players and gatherables. Also refreshes "
            "the game://room resource. Read-only."
        ),
        "inputSchema": MINIMAL,
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "game_stats",
        "presets": (BASIC, FULL),
        "dispatch": {"command": "stats", "expect": ("stats",)},
        "title": "Character stats",
        "description": (
            "Read HP, max HP, gold, level, pack and party size, and refresh "
            "the cached state. Read-only."
        ),
        "inputSchema": MINIMAL,
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "game_move",
        "presets": (BASIC, FULL),
        "dispatch": {
            "command": "move",
            "args": ("dir",),
            "expect": ACTION_FRAMES,
        },
        "title": "Move through an exit",
        "description": (
            "Move the character through one exit of the current room. Use the "
            "exit names from game://room (for example west, up, down, enter). "
            "Returns the new room and fresh state."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "dir": {
                    "type": "string",
                    "description": "Exit name from game://room.",
                }
            },
            "required": ["dir"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
        },
    },
    {
        "name": "game_attack",
        "presets": (BASIC, FULL),
        "dispatch": {
            "command": "attack",
            "args": ("target",),
            "expect": ATTACK_FRAMES,
        },
        "title": "Attack a target",
        "description": "Attack a target NPC in the current room.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Name of the NPC to attack.",
                }
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    },
    {
        "name": "game_take",
        "presets": (FULL,),
        "dispatch": {
            "command": "take",
            "args": ("item",),
            "expect": ACTION_FRAMES,
        },
        "title": "Take an item",
        "description": "Take an item from the ground.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item": {
                    "type": "string",
                    "description": "Name of the item to take.",
                }
            },
            "required": ["item"],
            "additionalProperties": False,
        },
    },
    {
        "name": "game_rest",
        "presets": (FULL,),
        "dispatch": {"command": "rest", "expect": STATE_OR_MESSAGE},
        "title": "Rest",
        "description": "Rest to recover HP (costs gold).",
        "inputSchema": MINIMAL,
    },
    {
        "name": "game_buy",
        "presets": (FULL,),
        "dispatch": {
            "command": "buy",
            "args": ("item",),
            "expect": ACTION_FRAMES,
        },
        "title": "Buy an item",
        "description": "Buy an item from a merchant.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item": {
                    "type": "string",
                    "description": "Name of the item to buy.",
                }
            },
            "required": ["item"],
            "additionalProperties": False,
        },
    },
    {
        "name": "game_sell",
        "presets": (FULL,),
        "dispatch": {
            "command": "sell",
            "args": ("item",),
            "expect": ACTION_FRAMES,
        },
        "title": "Sell an item",
        "description": "Sell an item to a merchant.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item": {
                    "type": "string",
                    "description": "Name of the item to sell.",
                }
            },
            "required": ["item"],
            "additionalProperties": False,
        },
    },
    {
        "name": "game_equip",
        "presets": (FULL,),
        "dispatch": {
            "command": "equip",
            "args": ("item",),
            "expect": ACTION_FRAMES,
        },
        "title": "Equip an item",
        "description": "Equip an item from inventory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item": {
                    "type": "string",
                    "description": "Name of the item to equip.",
                }
            },
            "required": ["item"],
            "additionalProperties": False,
        },
    },
    {
        "name": "game_use",
        "presets": (FULL,),
        "dispatch": {
            "command": "use",
            "args": ("item",),
            "expect": STATE_OR_MESSAGE,
        },
        "title": "Use an item",
        "description": "Use an item from inventory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item": {
                    "type": "string",
                    "description": "Name of the item to use.",
                }
            },
            "required": ["item"],
            "additionalProperties": False,
        },
    },
    {
        "name": "game_craft",
        "presets": (FULL,),
        "dispatch": {
            "command": "craft",
            "args": ("recipe",),
            "expect": ACTION_FRAMES,
        },
        "title": "Craft an item",
        "description": "Craft an item using a recipe.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "recipe": {
                    "type": "string",
                    "description": "Name of the recipe.",
                }
            },
            "required": ["recipe"],
            "additionalProperties": False,
        },
    },
    {
        "name": "game_gather",
        "presets": (BASIC, FULL),
        "dispatch": {"command": "gather", "expect": ACTION_FRAMES},
        "title": "Gather",
        "description": "Gather resources from the room.",
        "inputSchema": MINIMAL,
    },
    {
        "name": "game_heal",
        "presets": (FULL,),
        "dispatch": {"command": "heal", "expect": STATE_OR_MESSAGE},
        "title": "Heal",
        "description": "Full heal at Sister Maren's tile (costs gold).",
        "inputSchema": MINIMAL,
    },
    {
        "name": "game_drop",
        "presets": (FULL,),
        "dispatch": {
            "command": "drop",
            "args": ("item",),
            "expect": ACTION_FRAMES,
        },
        "title": "Drop an item",
        "description": "Drop an item from inventory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item": {
                    "type": "string",
                    "description": "Name of the item to drop.",
                }
            },
            "required": ["item"],
            "additionalProperties": False,
        },
    },
    {
        "name": "companion_script_set",
        "presets": (FULL,),
        "dispatch": {
            "command": "companion",
            "args": ("script",),
            "fixed": {"action": "script", "sub": "set"},
            "expect": ("message",),
        },
        "title": "Set companion script",
        "description": "Set the companion's DroneLang script.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "script": {
                    "type": "string",
                    "description": "DroneLang script to set.",
                }
            },
            "required": ["script"],
            "additionalProperties": False,
        },
    },
    {
        "name": "companion_script_show",
        "presets": (FULL,),
        "dispatch": {
            "command": "companion",
            "fixed": {"action": "script", "sub": "show"},
            "expect": ("message",),
        },
        "title": "Show companion script",
        "description": "Show the companion's current script.",
        "inputSchema": MINIMAL,
    },
    {
        "name": "companion_script_clear",
        "presets": (FULL,),
        "dispatch": {
            "command": "companion",
            "fixed": {"action": "script", "sub": "clear"},
            "expect": ("message",),
        },
        "title": "Clear companion script",
        "description": "Clear the companion's script.",
        "inputSchema": MINIMAL,
    },
    {
        "name": "companion_status",
        "presets": (FULL,),
        "dispatch": {
            "command": "companion",
            "fixed": {"action": "status"},
            "expect": ("companion",),
        },
        "title": "Companion status",
        "description": "Get the companion's status.",
        "inputSchema": MINIMAL,
    },
]


def _wire_schema(tool):
    return {
        key: value for key, value in tool.items() if key not in (_DISPATCH, _PRESETS)
    }


TOOL_SCHEMAS = [_wire_schema(tool) for tool in TOOLS]


def tools_for_preset(preset):
    """The tool rows one preset exposes; the preset tag lives on each row."""
    if preset not in PRESET_NAMES:
        raise ValueError(f"unknown preset: {preset}")
    return [tool for tool in TOOLS if preset in tool[_PRESETS]]


RESOURCES = [
    {
        "uri": "game://room",
        "name": "Current room",
        "description": "Last room view seen by the bridge, cached and read-only.",
        "mimeType": "application/json",
    }
]


class RpcError(Exception):
    def __init__(self, code, message, data=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def _envelope(code, message, *, tool=None, action=None, retryable=False):
    """One machine-readable error next to the human text (issue #2285)."""
    return {
        "code": code,
        "message": message,
        "tool": tool,
        "action": action,
        "retryable": retryable,
    }


def _arguments(tool, params):
    if "arguments" in params:
        arguments = params["arguments"]
        if not isinstance(arguments, dict):
            raise RpcError(-32602, "arguments must be an object")
    else:
        arguments = {}
    schema = tool["inputSchema"]
    allowed = set(schema.get("properties", {}))
    extra = set(arguments) - allowed
    if extra:
        raise RpcError(
            -32602,
            f"{tool['name']} has unknown arguments: {', '.join(sorted(extra))}",
        )
    for key in schema.get("required", ()):
        value = arguments.get(key)
        if not isinstance(value, str) or not value.strip():
            raise RpcError(-32602, f"{tool['name']} takes a non-empty {key!r}")
    return arguments


def _command_params(dispatch, arguments):
    params = dict(dispatch.get("fixed", {}))
    for key in dispatch.get("args", ()):
        params[key] = arguments[key]
    return params or None


class McpServer:
    def __init__(self, bridge, tools=None):
        self.bridge = bridge
        self.protocol_version = None
        self.tools = list(TOOLS if tools is None else tools)
        self.tool_by_name = {tool["name"]: tool for tool in self.tools}
        self.tool_schemas = [_wire_schema(tool) for tool in self.tools]

    async def serve(self):
        # MCP stdio messages are UTF-8 by spec. Reading the text wrapper
        # would decode with the locale code page (cp1252 on Windows) and
        # corrupt non-ASCII arguments, while a UTF-8 locale would raise on
        # invalid bytes and kill the process.
        stream = sys.stdin.buffer
        loop = asyncio.get_running_loop()
        lines = asyncio.Queue()

        # A to_thread readline blocks executor shutdown, so Ctrl+C could not
        # exit until stdin closed (#1341). The daemon reader thread is never
        # joined; the queue hands its lines to the loop.
        threading.Thread(
            target=_feed_stdin,
            args=(stream, loop, lines),
            name="harness-stdin",
            daemon=True,
        ).start()
        while True:
            raw = await lines.get()
            if raw is None:
                return
            if raw is _LINE_TOO_LONG:
                self._write(_error(None, -32700, "parse error"))
                continue
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                self._write(_error(None, -32700, "parse error"))
                continue
            if not line:
                continue
            try:
                request = json.loads(line)
            except (TypeError, ValueError, RecursionError):
                self._write(_error(None, -32700, "parse error"))
                continue
            response = await self._handle(request)
            if response is not None:
                self._write(response)

    async def _handle(self, request):
        if isinstance(request, list):
            if not request or self.protocol_version != BATCH_PROTOCOL_VERSION:
                return _error(None, -32600, "invalid request")
            responses = []
            for entry in request:
                if not isinstance(entry, dict):
                    responses.append(_error(None, -32600, "invalid request"))
                    continue
                response = await self._handle(entry)
                if response is not None:
                    responses.append(response)
            return responses or None
        if not isinstance(request, dict):
            return _error(None, -32600, "invalid request")
        request_id = request.get("id")
        has_id = "id" in request
        if has_id and not _valid_request_id(request_id):
            return _error(None, -32600, "invalid request")
        # A message that cannot be parsed as a Request object gets the
        # Invalid Request error even without an id, with id null; only a
        # valid notification stays unanswered.
        if request.get("jsonrpc") != "2.0":
            return _error(request_id, -32600, "invalid request")
        method = request.get("method")
        if not isinstance(method, str):
            return _error(request_id, -32600, "invalid request")
        if not has_id:
            return None

        try:
            params = request.get("params", {})
            if not isinstance(params, dict):
                raise RpcError(-32602, "params must be an object")
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tool_schemas}
            elif method == "tools/call":
                result = await self._tools_call(params)
            elif method == "resources/list":
                result = {"resources": RESOURCES}
            elif method == "resources/templates/list":
                result = {"resourceTemplates": []}
            elif method == "resources/read":
                result = self._resources_read(params)
            else:
                raise RpcError(-32601, f"unknown method: {method}")
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except RpcError as exc:
            return _error(request_id, exc.code, exc.message, exc.data)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            return _error(request_id, -32603, f"internal error: {exc}")

    def _initialize(self, params):
        requested = params.get("protocolVersion")
        version = (
            requested
            if requested in SUPPORTED_PROTOCOL_VERSIONS
            else LATEST_PROTOCOL_VERSION
        )
        self.protocol_version = version
        return {
            "protocolVersion": version,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
            },
            "serverInfo": {"name": "textmmo-harness", "version": __version__},
            "instructions": (
                "Text MMO harness for one character. Call game_look before "
                "acting and use game://room for exits. One action per call; "
                "calls are serialized because the game protocol has no request ids."
            ),
        }

    async def _tools_call(self, params):
        name = params.get("name")
        tool = self.tool_by_name.get(name) if isinstance(name, str) else None
        if tool is None:
            message = f"unknown tool: {name}"
            raise RpcError(
                -32602,
                message,
                _envelope(
                    "unknown_tool",
                    message,
                    tool=name if isinstance(name, str) else None,
                ),
            )
        arguments = _arguments(tool, params)
        dispatch = tool[_DISPATCH]
        envelope = await self._call(
            dispatch["command"],
            _command_params(dispatch, arguments),
            expect=dispatch["expect"],
            tool=tool["name"],
        )
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(envelope, ensure_ascii=True),
                }
            ],
            "isError": not envelope["ok"],
        }

    async def _call(self, cmd, params=None, *, expect, tool=None):
        try:
            result = await self.bridge.command(cmd, params, expect=expect)
        except BridgeError as exc:
            message = str(exc) or exc.__class__.__name__
            return {
                "ok": False,
                "command": cmd,
                "events": [],
                "state": self.bridge.summary(),
                "error": message,
                "error_detail": _envelope(
                    "bridge_error",
                    message,
                    tool=tool,
                    action=cmd,
                    retryable=True,
                ),
                "truncated": False,
            }
        detail = result.get("error_detail")
        if detail is not None:
            detail["tool"] = tool
        return result

    def _resources_read(self, params):
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            raise RpcError(-32602, "uri must be a non-empty string")
        if uri != "game://room":
            raise RpcError(-32002, f"resource not found: {uri}")
        payload = self.bridge.resource_room()
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(payload, ensure_ascii=True),
                }
            ]
        }

    def _write(self, response):
        sys.stdout.write(json.dumps(response, ensure_ascii=True) + "\n")
        sys.stdout.flush()


def _feed_stdin(stream, loop, lines):
    """Read stdin lines on a daemon thread and hand them to the loop.

    Reading the raw fd avoids the buffered-reader lock that a blocked daemon
    thread would still hold at interpreter shutdown (#1341).
    """

    def put(raw):
        try:
            loop.call_soon_threadsafe(lines.put_nowait, raw)
        except RuntimeError:  # the loop closed first
            return False
        return True

    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        fd = None
    if fd is None:
        # In-memory test doubles have no descriptor; read through their API.
        while True:
            raw = stream.readline(MAX_LINE_BYTES + 1)
            if not raw:
                put(None)
                return
            # readline counts the newline against its limit while the fd path
            # measures the line without it, so strip it before the cap check
            # and both backends accept the same line (#1773).
            line = raw[:-1] if raw.endswith(b"\n") else raw
            if len(line) > MAX_LINE_BYTES:
                if not put(_LINE_TOO_LONG):
                    return
                while raw and not raw.endswith(b"\n"):
                    raw = stream.readline(MAX_LINE_BYTES + 1)
                continue
            if not put(line):
                return
    pending = b""
    discarding = False
    while True:
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            chunk = b""
        if not chunk:
            if pending:
                put(pending)
            put(None)
            return
        if discarding:
            if b"\n" not in chunk:
                continue
            chunk = chunk.split(b"\n", 1)[1]
            discarding = False
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            if len(line) > MAX_LINE_BYTES:
                if not put(_LINE_TOO_LONG):
                    return
            elif not put(line):
                return
        if len(pending) > MAX_LINE_BYTES:
            if not put(_LINE_TOO_LONG):
                return
            pending = b""
            discarding = True


def _error(request_id, code, message, data=None):
    error = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": error,
    }

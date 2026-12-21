"""Read-only MCP stdio server for the documentation this repository carries."""

import argparse
import asyncio
import json
import sys
import threading
from pathlib import Path

from harness import __version__
from harness.mcp_stdio import (
    BATCH_PROTOCOL_VERSION,
    LATEST_PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    RpcError,
    _LINE_TOO_LONG,
    _error,
    _feed_stdin,
    _valid_request_id,
)

DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def _default_root():
    """The checkout when running from source, else the launch directory."""
    if (DEFAULT_ROOT / "README.md").is_file():
        return DEFAULT_ROOT
    return Path.cwd()


# The GitHub wiki is a separate repository (Machine-Learning-mmo.wiki.git),
# so no wiki page is a resource here unless --wiki points at a local snapshot.
CORE_DOCS = ("README.md", "CONTRIBUTING.md", "plugins/README.md", "AGENTS.md")
DOC_GLOBS = ("*.md", "plugins/*.md")
SEARCH_LIMIT = 50
DEFAULT_SEARCH_LIMIT = 20
TEXT_LIMIT = 2000
SEARCH_DOCS = {
    "name": "search_docs",
    "title": "Search the repository docs",
    "description": (
        "Case-insensitive text search over the docs resources. Returns each "
        "matching document uri, line number and line text. Read-only."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Text to find."},
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": SEARCH_LIMIT,
                "description": "Maximum matches to return (default 20).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "annotations": {"readOnlyHint": True},
}


def _doc_paths(root):
    paths = {root / name for name in CORE_DOCS}
    for pattern in DOC_GLOBS:
        paths.update(root.glob(pattern))
    return sorted(
        (path for path in paths if path.is_file()),
        key=lambda path: path.relative_to(root).as_posix(),
    )


def _mime_type(path):
    return "text/markdown" if path.suffix == ".md" else "text/plain"


class DocsServer:
    """One read-only MCP session over the repository docs."""

    def __init__(self, root=None, wiki=None):
        self.root = Path(root) if root is not None else _default_root()
        self.protocol_version = None
        self.documents = {}
        for path in _doc_paths(self.root):
            rel = path.relative_to(self.root).as_posix()
            self.documents[f"docs://{rel}"] = path
        if wiki is not None:
            for path in sorted(Path(wiki).glob("*.md")):
                self.documents[f"wiki://{path.name}"] = path
        self.resources = [
            {
                "uri": uri,
                "name": path.name,
                "description": (
                    "Local wiki snapshot page."
                    if uri.startswith("wiki://")
                    else f"In-repo document {path.relative_to(self.root).as_posix()}."
                ),
                "mimeType": _mime_type(path),
            }
            for uri, path in self.documents.items()
        ]

    async def serve(self):
        stream = sys.stdin.buffer
        loop = asyncio.get_running_loop()
        lines = asyncio.Queue()
        _feed_stdin_thread(stream, loop, lines)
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
                result = {"tools": [SEARCH_DOCS]}
            elif method == "tools/call":
                result = self._tools_call(params)
            elif method == "resources/list":
                result = {"resources": self.resources}
            elif method == "resources/templates/list":
                result = {"resourceTemplates": []}
            elif method == "resources/read":
                result = self._resources_read(params)
            else:
                raise RpcError(-32601, f"unknown method: {method}")
            return {"jsonrpc": "2.0", "id": request_id, "result": result}
        except RpcError as exc:
            return _error(request_id, exc.code, exc.message)
        except Exception as exc:  # noqa: BLE001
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
            "serverInfo": {"name": "textmmo-docs", "version": __version__},
            "instructions": (
                "Read-only docs for the Machine-Learning-mmo repository. "
                "Resources are docs://<path>; search_docs finds text in them. "
                "The GitHub wiki is a separate repository and appears only "
                "when the server was started with a local snapshot (--wiki)."
            ),
        }

    def _tools_call(self, params):
        name = params.get("name")
        if name != SEARCH_DOCS["name"]:
            raise RpcError(-32602, f"unknown tool: {name}")
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            raise RpcError(-32602, "arguments must be an object")
        extra = set(arguments) - set(SEARCH_DOCS["inputSchema"]["properties"])
        if extra:
            raise RpcError(
                -32602,
                f"search_docs has unknown arguments: {', '.join(sorted(extra))}",
            )
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise RpcError(-32602, "search_docs takes a non-empty 'query'")
        limit = arguments.get("limit", DEFAULT_SEARCH_LIMIT)
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= SEARCH_LIMIT
        ):
            raise RpcError(
                -32602, f"search_docs 'limit' must be an integer 1..{SEARCH_LIMIT}"
            )
        matches = []
        truncated = False
        needle = query.lower()
        for uri, path in self.documents.items():
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for number, line in enumerate(lines, 1):
                if needle not in line.lower():
                    continue
                if len(matches) == limit:
                    truncated = True
                    break
                matches.append(
                    {
                        "uri": uri,
                        "line": number,
                        "text": line.strip()[:TEXT_LIMIT],
                    }
                )
            if truncated:
                break
        payload = {"query": query, "matches": matches, "truncated": truncated}
        return {
            "content": [
                {"type": "text", "text": json.dumps(payload, ensure_ascii=True)}
            ],
            "isError": False,
        }

    def _resources_read(self, params):
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            raise RpcError(-32602, "uri must be a non-empty string")
        path = self.documents.get(uri)
        if path is None:
            raise RpcError(-32002, f"resource not found: {uri}")
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise RpcError(-32603, f"cannot read {uri}: {exc}") from exc
        return {"contents": [{"uri": uri, "mimeType": _mime_type(path), "text": text}]}

    def _write(self, response):
        sys.stdout.write(json.dumps(response, ensure_ascii=True) + "\n")
        sys.stdout.flush()


def _feed_stdin_thread(stream, loop, lines):
    threading.Thread(
        target=_feed_stdin,
        args=(stream, loop, lines),
        name="docs-stdin",
        daemon=True,
    ).start()


def main(argv=None):
    """Run the docs server; --wiki adds a local wiki snapshot directory."""
    parser = argparse.ArgumentParser(
        prog="python -m harness --docs",
        description=(
            "Read-only MCP stdio server for the in-repo docs. The GitHub wiki "
            "is a separate repository, so it is not served unless --wiki "
            "points at a local snapshot."
        ),
    )
    parser.add_argument(
        "--wiki",
        help="Directory of wiki Markdown pages to expose as wiki:// resources.",
    )
    parser.add_argument("--root", help="Repository root (default: this checkout).")
    args = parser.parse_args(argv)
    if args.wiki and not Path(args.wiki).is_dir():
        parser.error(f"--wiki {args.wiki!r} is not a directory")
    if args.root and not Path(args.root).is_dir():
        parser.error(f"--root {args.root!r} is not a directory")
    asyncio.run(DocsServer(root=args.root, wiki=args.wiki).serve())
    return 0


if __name__ == "__main__":
    sys.exit(main())

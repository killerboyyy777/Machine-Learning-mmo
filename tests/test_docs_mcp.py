"""Unit tests for the read-only docs MCP server (#2287).

Run from the repo root:  python tests/test_docs_mcp.py
"""

import asyncio
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from harness.__main__ import _parser  # noqa: E402
from harness.docs_mcp import DocsServer  # noqa: E402


def _request(method, params=None, request_id=1):
    request = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        request["params"] = params
    return request


async def _replies(requests, server=None):
    payload = "".join(json.dumps(request) + "\n" for request in requests).encode()
    saved_in, saved_out = sys.stdin, sys.stdout
    sys.stdin = SimpleNamespace(buffer=io.BytesIO(payload))
    sys.stdout = io.StringIO()
    try:
        await (server or DocsServer()).serve()
        return [json.loads(line) for line in sys.stdout.getvalue().splitlines()]
    finally:
        sys.stdin, sys.stdout = saved_in, saved_out


def test_docs_resources():
    server = DocsServer()
    uris = {resource["uri"] for resource in server.resources}
    for name in ("README.md", "CONTRIBUTING.md", "plugins/README.md", "AGENTS.md"):
        assert f"docs://{name}" in uris, (name, uris)
    assert not any(uri.startswith("wiki://") for uri in uris), uris
    print("DOCS_RESOURCES_OK")


def test_wiki_snapshot_is_optional():
    with tempfile.TemporaryDirectory() as directory:
        page = Path(directory) / "Home.md"
        page.write_text("# Home\n", encoding="utf-8")
        server = DocsServer(wiki=directory)
        assert "wiki://Home.md" in server.documents, server.documents
        assert (
            server._resources_read({"uri": "wiki://Home.md"})["contents"][0]["text"]
            == "# Home\n"
        )
    instructions = DocsServer()._initialize({})["instructions"]
    assert "separate repository" in instructions, instructions
    print("DOCS_WIKI_OPTIONAL_OK")


async def test_docs_stdio():
    requests = [
        _request("initialize", {"protocolVersion": "2025-06-18"}),
        _request("resources/list", request_id=2),
        _request("resources/read", {"uri": "docs://README.md"}, request_id=3),
        _request(
            "tools/call",
            {"name": "search_docs", "arguments": {"query": "Machine-Learning-mmo"}},
            request_id=4,
        ),
        _request(
            "tools/call",
            {"name": "search_docs", "arguments": {"query": "the", "limit": 1}},
            request_id=5,
        ),
        _request("resources/read", {"uri": "docs://missing"}, request_id=6),
        _request("tools/call", {"name": "game_look", "arguments": {}}, request_id=7),
        _request(
            "tools/call",
            {"name": "search_docs", "arguments": {"query": "x", "limit": 0}},
            request_id=8,
        ),
        _request("tools/list", request_id=9),
    ]
    replies = await _replies(requests)
    assert len(replies) == len(requests), replies

    init = replies[0]["result"]
    assert init["serverInfo"]["name"] == "textmmo-docs", init
    assert init["protocolVersion"] == "2025-06-18", init
    assert init["capabilities"]["resources"]["subscribe"] is False, init

    uris = {resource["uri"] for resource in replies[1]["result"]["resources"]}
    assert "docs://README.md" in uris, uris

    contents = replies[2]["result"]["contents"][0]
    assert contents["uri"] == "docs://README.md", contents
    assert contents["text"].startswith("# Small text MMO engine"), contents["text"][:80]

    found = json.loads(replies[3]["result"]["content"][0]["text"])
    assert found["matches"], found
    assert all("uri" in match and "line" in match for match in found["matches"])

    one = json.loads(replies[4]["result"]["content"][0]["text"])
    assert len(one["matches"]) == 1, one
    assert one["truncated"] is True, one

    assert replies[5]["error"]["code"] == -32002, replies[5]
    assert replies[6]["error"]["code"] == -32602, replies[6]
    assert replies[7]["error"]["code"] == -32602, replies[7]

    tools = replies[8]["result"]["tools"]
    assert [tool["name"] for tool in tools] == ["search_docs"], tools
    print("DOCS_STDIO_OK")


async def test_docs_stdio_rejects_bad_ids():
    # A boolean or an infinite id is echoed verbatim into invalid JSON (#2305).
    requests = [
        {"jsonrpc": "2.0", "id": True, "method": "ping"},
        {"jsonrpc": "2.0", "id": float("inf"), "method": "ping"},
    ]
    replies = await _replies(requests)
    assert [reply["error"]["code"] for reply in replies] == [-32600, -32600], replies
    assert all(reply["id"] is None for reply in replies), replies
    print("DOCS_BAD_IDS_OK")


def test_docs_cli():
    parser = _parser()
    args = parser.parse_args(["--docs"])
    assert args.docs is True and args.name is None, args
    args = parser.parse_args(["--name", "X"])
    assert args.docs is False and args.name == "X", args
    from harness import __main__ as main_module

    for argv in (["--wiki", "somewhere"], []):
        try:
            main_module.main(argv)
        except SystemExit as exc:
            assert exc.code == 2, (argv, exc.code)
        else:
            raise AssertionError(f"{argv} accepted")
    print("DOCS_CLI_OK")


if __name__ == "__main__":
    test_docs_resources()
    test_wiki_snapshot_is_optional()
    asyncio.run(test_docs_stdio())
    asyncio.run(test_docs_stdio_rejects_bad_ids())
    test_docs_cli()
    print("DOCS_MCP_OK")

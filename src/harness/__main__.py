"""Run the MCP harness over stdio for one game character."""

import argparse
import asyncio
import ipaddress
import math
import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from harness import docs_mcp
from harness.bridge import BridgeError, GameBridge
from harness.mcp_stdio import FULL, PRESET_NAMES, McpServer, tools_for_preset


def _is_loopback(host):
    host = (host or "").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _positive_float(value):
    """argparse type for a strictly positive seconds value (#1772)."""
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value}") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"{value} must be a finite number > 0")
    return number


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m harness",
        description="MCP stdio bridge for one Text MMO character.",
    )
    parser.add_argument("--url", default="ws://127.0.0.1:8765")
    parser.add_argument(
        "--name", help="Character name to log in as (required without --docs)."
    )
    parser.add_argument(
        "--token-env",
        help="Environment variable holding the login token. Preferred over argv.",
    )
    parser.add_argument(
        "--token-file",
        help=(
            "File that receives a server-issued login token, owner-only on "
            "POSIX. Without it the token is never printed."
        ),
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Permit a non-loopback ws:// host (plaintext transport).",
    )
    parser.add_argument("--connect-timeout", type=_positive_float, default=5.0)
    parser.add_argument(
        "--preset",
        choices=PRESET_NAMES,
        default=FULL,
        help=(
            "Tool set to expose: basic keeps look, move, attack, gather and "
            "stats; full keeps every tool."
        ),
    )
    parser.add_argument(
        "--docs",
        action="store_true",
        help=(
            "Run the read-only docs MCP server instead of the game bridge. "
            "It serves the in-repo docs; the GitHub wiki is a separate "
            "repository, so it is only served with --wiki PATH."
        ),
    )
    parser.add_argument(
        "--wiki",
        help="Local wiki snapshot directory for --docs (optional).",
    )
    return parser


def _validate_url(parser, url, allow_remote):
    try:
        parsed = urlparse(url)
        host = parsed.hostname
        _ = parsed.port  # a malformed port raises here, not at connect time
    except ValueError as exc:
        parser.error(f"--url {url!r}: {exc}")
    if parsed.scheme not in ("ws", "wss") or not host:
        parser.error("--url must be ws:// or wss:// with a host")
    if not allow_remote and not _is_loopback(host):
        parser.error(
            f"{parsed.hostname} is not loopback; the game speaks plaintext ws://. "
            "Pass --allow-remote to accept the risk."
        )


def _write_token_file(path, token):
    """Write the token with owner-only permissions, replacing old bytes.

    mkstemp creates the temp file with O_EXCL and mode 0600, so a planted file
    or symlink at a predictable path cannot receive the secret with a looser
    mode; replace then swaps that inode into place.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".harness-token-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(token + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _report_issued_token(bridge, args):
    """Surface a server-issued token without putting it in a log stream.

    The server stores the hash as soon as it issues the token, so losing it
    on a failed handshake would lock the name out of its next login (#1337).
    It is written to --token-file with owner-only permissions; without the
    flag only a notice is printed, never the credential (#1621). A write
    failure is reported, not raised: the login error and close still run.
    """
    if not bridge.issued_token:
        return
    if args.token_file:
        try:
            _write_token_file(args.token_file, bridge.issued_token)
        except OSError as exc:
            print(
                f"harness: could not save the issued login token to "
                f"{args.token_file}: {exc.strerror or exc}",
                file=sys.stderr,
            )
            return
        print(
            f"harness: server issued a login token; saved it to {args.token_file}",
            file=sys.stderr,
        )
        return
    print(
        "harness: server issued a login token; pass --token-file PATH to save it "
        "for reuse",
        file=sys.stderr,
    )


async def _run(args, token):
    bridge = GameBridge(
        args.url,
        args.name,
        token,
        connect_timeout=args.connect_timeout,
    )
    try:
        await bridge.connect()
    except BridgeError as exc:
        _report_issued_token(bridge, args)
        print(f"harness: login failed: {exc}", file=sys.stderr)
        await bridge.close()
        return 2
    _report_issued_token(bridge, args)
    try:
        await McpServer(bridge, tools_for_preset(args.preset)).serve()
    finally:
        await bridge.close()
    return 0


def main(argv=None):
    """Parse CLI arguments and run the stdio MCP bridge or the docs server."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.docs:
        if args.wiki and not Path(args.wiki).is_dir():
            parser.error(f"--wiki {args.wiki!r} is not a directory")
        try:
            asyncio.run(docs_mcp.DocsServer(wiki=args.wiki).serve())
        except KeyboardInterrupt:
            return 130
        return 0
    if args.wiki:
        parser.error("--wiki needs --docs")
    if not args.name or not args.name.strip():
        parser.error("--name is required without --docs")
    if args.name.strip().lower() == "adventurers guild":
        parser.error("that name is reserved by the server")
    args.name = args.name.strip()
    _validate_url(parser, args.url, args.allow_remote)

    token = None
    if args.token_env:
        token = os.environ.get(args.token_env)
        if not token:
            parser.error(f"environment variable {args.token_env} is not set")
    try:
        return asyncio.run(_run(args, token))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())

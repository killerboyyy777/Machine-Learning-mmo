"""Game bridge for the MCP harness: one character over the WebSocket protocol."""

import asyncio
import json
import sys
import time

import websockets

from protocol import PROTOCOL_VERSION

QUIET_SECONDS = 0.12
RESULT_EVENT_LIMIT = 50
RESULT_EVENT_CHARS = 16000
TEXT_LIMIT = 2000
DRAIN_FRAME_LIMIT = 1000
DRAIN_BUDGET_SECONDS = 1.0
DRAIN_QUIET_POLLS = 2
DRAIN_POLL_SECONDS = 0.005
RECONNECT_ATTEMPTS = 3
RECONNECT_BASE_DELAY = 0.1
RECONNECT_MAX_DELAY = 1.0


class BridgeError(Exception):
    """Base class for bridge failures."""


class LoginError(BridgeError):
    """The login handshake was rejected; retrying will not help."""


class ConnectionLost(BridgeError):
    """The socket closed while a command was in flight."""


class BacklogError(BridgeError):
    """The receive queue never reached a quiet boundary."""


class GameBridge:
    """A single logged-in character with serialized commands and a cache.

    The game protocol has no request ids, so commands must not overlap: every
    call takes the lock, drains stale broadcasts, sends one command, and
    settles on the last matching frame after a quiet window.
    """

    def __init__(
        self,
        url,
        name,
        token=None,
        *,
        connect_timeout=5.0,
        command_timeout=8.0,
        move_timeout=15.0,
    ):
        self.url = url
        self.name = name
        self._token = token
        self.connect_timeout = connect_timeout
        self.command_timeout = command_timeout
        self.move_timeout = move_timeout
        self._ws = None
        self._lock = asyncio.Lock()
        self._seq = 0
        self.cache = {"room": None, "stats": None}
        self._cache_at = {}
        self.issued_token = None

    async def connect(self):
        """Open the socket and complete login (welcome + room + stats)."""
        if self._ws is not None:
            return
        try:
            self._ws = await websockets.connect(
                self.url,
                open_timeout=self.connect_timeout,
                ping_interval=20,
                ping_timeout=20,
                close_timeout=2,
                max_size=2**20,
            )
        except (OSError, websockets.WebSocketException) as exc:
            raise BridgeError(f"connect failed: {exc}") from exc

        # A reconnect reuses this bridge, so the previous login's room and
        # stats must not satisfy the login-complete check below before the
        # new frames arrive (#1338).
        self.cache = {"room": None, "stats": None}
        self._cache_at = {}

        login = {
            "cmd": "login",
            "name": self.name,
            "protocol_version": PROTOCOL_VERSION,
        }
        if self._token:
            login["token"] = self._token
        try:
            await self._send_frame(login)

            deadline = time.monotonic() + self.connect_timeout
            while time.monotonic() < deadline:
                frame = await self._recv_frame(max(0.01, deadline - time.monotonic()))
                if frame is None:
                    continue
                self._observe(frame)
                ftype = frame.get("type")
                if ftype == "error":
                    raise LoginError(
                        f"login rejected: {frame.get('text', 'unknown reason')}"
                    )
                if ftype == "welcome":
                    if frame.get("auth_token"):
                        # The server issues a token on a first tokenless
                        # login and never shows it again; keep it for
                        # reconnects and for the operator to persist (#1337).
                        self._token = frame["auth_token"]
                        self.issued_token = self._token
                    version = frame.get("protocol_version")
                    mismatch = frame.get("version_mismatch")
                    if mismatch:
                        # A mismatch warns, it never refuses (#1495); the
                        # server keeps the session open for every client.
                        print(f"harness: {mismatch}", file=sys.stderr)
                    elif version is not None and version != PROTOCOL_VERSION:
                        print(
                            f"harness: server speaks protocol {version}, "
                            f"this client speaks {PROTOCOL_VERSION}",
                            file=sys.stderr,
                        )
                if self.cache["room"] is not None and self.cache["stats"] is not None:
                    return
            raise BridgeError("login did not return room and stats before the timeout")
        except BaseException:
            await self.close()
            raise

    async def close(self):
        ws, self._ws = self._ws, None
        if ws is not None:
            await ws.close()

    async def command(self, cmd, params=None, *, expect, timeout=None):
        """Run one command and settle on the last expected frame."""
        if timeout is None:
            timeout = self.move_timeout if cmd == "move" else self.command_timeout

        seen = []
        sent = False
        async with self._lock:
            try:
                if self._ws is None:
                    await self._reconnect()
                await self._drain()
                payload = {"cmd": cmd}
                payload.update(params or {})
                await self._send_frame(payload)
                sent = True

                deadline = time.monotonic() + timeout
                quiet_until = None
                terminal = None
                while time.monotonic() < deadline:
                    wait = min(0.5, max(0.01, deadline - time.monotonic()))
                    if quiet_until is not None:
                        wait = min(wait, max(0.01, quiet_until - time.monotonic()))
                    frame = await self._recv_frame(wait)
                    if frame is not None:
                        entry = self._observe(frame)
                        seen.append(entry)
                        ftype = frame.get("type")
                        if ftype == "error":
                            terminal = frame
                            break
                        if ftype in expect:
                            terminal = frame
                            quiet_until = time.monotonic() + QUIET_SECONDS
                    if quiet_until is not None and time.monotonic() >= quiet_until:
                        break

                if terminal is None:
                    code = "unexpected_frame" if seen else "no_response"
                    return self._result(
                        cmd,
                        seen,
                        f"timed out after {timeout:g}s waiting for {expect}",
                        code=code,
                        retryable=True,
                    )
                if terminal.get("type") == "error":
                    text = str(terminal.get("text") or "").strip()
                    return self._result(
                        cmd,
                        seen,
                        text or "the game rejected the command",
                        code=_error_code(text),
                    )
                return self._result(cmd, seen)
            except ConnectionLost as exc:
                detail = "result indeterminate" if sent else "command not sent"
                return self._result(
                    cmd,
                    seen,
                    f"connection lost; {detail}: {exc}",
                    code="connection_lost",
                    retryable=True,
                )
            except BacklogError as exc:
                return self._result(cmd, seen, str(exc), code="backlog", retryable=True)

    def summary(self):
        stats = self.cache["stats"] or {}
        room = self.cache["room"] or {}
        return {
            "name": self.name,
            "room": room.get("id"),
            "room_name": room.get("name"),
            "hp": stats.get("hp"),
            "max_hp": stats.get("max_hp"),
            "gold": stats.get("gold"),
            "level": stats.get("level"),
            "pack": stats.get("pack"),
            "pack_max": stats.get("pack_max"),
            "party_size": stats.get("party_size"),
        }

    def resource_room(self):
        room = self.cache["room"]
        at = self._cache_at.get("room")
        return {
            "available": room is not None,
            "age_ms": int((time.monotonic() - at) * 1000) if at else None,
            "room": room,
        }

    def _result(self, cmd, seen, error=None, code=None, retryable=False):
        events, truncated = _clip_events(seen)
        result = {
            "ok": error is None,
            "command": cmd,
            "events": events,
            "state": self.summary(),
            "error": error,
            "truncated": truncated,
        }
        if error is not None:
            message = error or "the game did not explain the failure"
            result["error"] = message
            result["error_detail"] = {
                "code": code or "command_rejected",
                "message": message,
                "tool": None,
                "action": cmd,
                "retryable": retryable,
            }
        return result

    async def _drain(self):
        """Consume queued broadcasts up to a quiet boundary or fail as busy."""
        deadline = time.monotonic() + DRAIN_BUDGET_SECONDS
        quiet = 0
        frames = 0
        while quiet < DRAIN_QUIET_POLLS:
            if frames >= DRAIN_FRAME_LIMIT or time.monotonic() >= deadline:
                raise BacklogError(
                    f"receive backlog not settled after {frames} frames; command not sent"
                )
            remaining = max(0.001, deadline - time.monotonic())
            frame = await self._recv_frame(min(DRAIN_POLL_SECONDS, remaining))
            if frame is None:
                quiet += 1
            else:
                quiet = 0
                frames += 1
                self._observe(frame)

    async def _reconnect(self):
        """Reopen and re-login with bounded retries; never replays a command."""
        last_error = None
        for attempt in range(RECONNECT_ATTEMPTS):
            try:
                await self.connect()
                return
            except LoginError:
                raise
            except BridgeError as exc:
                last_error = exc
            if attempt + 1 < RECONNECT_ATTEMPTS:
                delay = min(RECONNECT_MAX_DELAY, RECONNECT_BASE_DELAY * 2**attempt)
                await asyncio.sleep(delay)
        raise BridgeError(
            f"reconnect failed after {RECONNECT_ATTEMPTS} attempts: {last_error}"
        )

    async def _send_frame(self, payload):
        try:
            await self._ws.send(json.dumps(payload))
        except (OSError, websockets.WebSocketException) as exc:
            self._ws = None
            raise ConnectionLost(f"connection closed: {exc}") from exc

    async def _recv_frame(self, timeout):
        try:
            raw = await asyncio.wait_for(self._ws.recv(), timeout)
        except TimeoutError:
            return None
        except websockets.ConnectionClosed as exc:
            self._ws = None
            raise ConnectionLost(f"connection closed: {exc}") from exc
        try:
            frame = json.loads(raw)
        except (TypeError, ValueError, RecursionError):
            return None
        return frame if isinstance(frame, dict) else None

    def _observe(self, frame):
        self._seq += 1
        entry = {"seq": self._seq, "type": frame.get("type")}
        for key, value in frame.items():
            if key == "type":
                continue
            entry[key] = _clip_text(value)

        ftype = frame.get("type")
        if ftype in ("room", "stats"):
            self.cache[ftype] = frame
            self._cache_at[ftype] = time.monotonic()
        return entry


def _clip_text(value):
    if isinstance(value, str) and len(value) > TEXT_LIMIT:
        return value[:TEXT_LIMIT] + "..."
    return value


# Server refusals are plain text, so a missing target is recognized by the
# wording the game uses for it; anything else stays a generic rejection.
_TARGET_MISSING = (
    "no '",
    "not here",
    "can't go",
    "cannot go",
    "don't see",
    "do not see",
    "no such",
    "unknown room",
    "not found",
    "doesn't exist",
    "does not exist",
)


def _error_code(text):
    lowered = text.lower()
    if any(marker in lowered for marker in _TARGET_MISSING):
        return "unknown_target"
    return "command_rejected"


def _clip_events(events):
    """Keep the newest events under the result budget."""
    kept = events[-RESULT_EVENT_LIMIT:]
    truncated = len(events) > RESULT_EVENT_LIMIT
    while kept:
        size = len(json.dumps(kept, ensure_ascii=True))
        if size <= RESULT_EVENT_CHARS:
            break
        kept = kept[1:]
        truncated = True
    return kept, truncated

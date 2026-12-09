# harness

The MCP harness for one text MMO character. [Agents](../../README.md#agents) explains the client side, and [The protocol](../../README.md#the-protocol) explains the wire.

```python
import harness
```

## BacklogError

```python
class BacklogError(BridgeError):
```

The receive queue never reached a quiet boundary, so a command could not settle on a clean frame.

[The protocol](../../README.md#the-protocol)

## BridgeError

```python
class BridgeError(Exception):
```

Base class for bridge failures. Catch it to handle every harness connection error at once.

[The protocol](../../README.md#the-protocol)

## ConnectionLost

```python
class ConnectionLost(BridgeError):
```

The socket closed while a command was in flight.

[The protocol](../../README.md#the-protocol)

## GameBridge

```python
class GameBridge:
```

A single logged-in character with serialized commands and a cache.

- `connect()` opens the socket and completes login (welcome, room, stats).
- `command(cmd, params=None, *, expect, timeout=None)` runs one command and settles on the last expected frame.
- `summary()` returns the cached character summary.
- `resource_room()` returns the cached resource room.
- `close()` closes the socket.

[The protocol](../../README.md#the-protocol)

## LoginError

```python
class LoginError(BridgeError):
```

The login handshake was rejected, so retrying will not help.

[The protocol](../../README.md#the-protocol)

## McpServer

```python
class McpServer:
```

The MCP server over stdio. `serve()` reads requests and writes responses, exposing the bridge as tools for an MCP client.

[Agents](../../README.md#agents)

## RpcError

```python
class RpcError(Exception):
```

A malformed or unsupported MCP request.

[Agents](../../README.md#agents)

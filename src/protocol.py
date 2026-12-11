"""Wire-protocol version shared by the server, the ML env and the harness.

Leaf module: no imports and no side effects, so reading the version never
pulls in server startup work (config pass, state loaders, durable recovery).
Bump on any breaking protocol change (#1495).
"""

PROTOCOL_VERSION = 2

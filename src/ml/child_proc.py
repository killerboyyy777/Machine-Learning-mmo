"""Start a Python child from a checkout or from a frozen bundle (#1999).

A frozen bundle's `sys.executable` is the bundled program, not an
interpreter: `[sys.executable, "-c", source]` would start the server
again. Frozen callers pass `CHILD_FLAG` instead, and `server.py` hands
the request to `run_child` before it parses its own arguments.

The source and its arguments still travel on the command line, exactly
as they do for `-c`, so every child keeps its own process and its own
timeout.
"""

import sys

CHILD_FLAG = "--python-child"


def is_frozen():
    """True when this process runs from a frozen bundle."""
    return bool(getattr(sys, "frozen", False))


def code_argv(source, *args):
    """argv that runs `source` in a child with `args` as sys.argv[1:]."""
    tail = [str(arg) for arg in args]
    if is_frozen():
        return [sys.executable, CHILD_FLAG, source, *tail]
    return [sys.executable, "-c", source, *tail]


def run_child(argv):
    """Run a `CHILD_FLAG` request in this process; True when argv was one.

    The entry point calls this before reading its own arguments, because
    the frozen executable has no interpreter mode to fall back on.
    """
    if not argv or argv[0] != CHILD_FLAG:
        return False
    saved = sys.argv
    sys.argv = [saved[0], *argv[2:]]
    try:
        exec(compile(argv[1], "<python-child>", "exec"), {"__name__": "__main__"})
    finally:
        sys.argv = saved
    return True

"""`python -m tui` entry point."""

import sys


def _report_import_error(exc):
    """Exit code for a failed tui import: 2 only when rich is missing.

    rich is ops-only tooling, so a bare websockets install can import tui but
    cannot render it. Any other ImportError is a real breakage and must keep
    its traceback instead of reading as "rich is not installed".
    """
    if (exc.name or "").split(".")[0] != "rich":
        return None
    print(f"tui needs rich: pip install -r requirements.txt ({exc})", file=sys.stderr)
    return 2


def run():
    try:
        from .app import main
    except ImportError as exc:
        code = _report_import_error(exc)
        if code is not None:
            return code
        raise
    return main()


if __name__ == "__main__":
    sys.exit(run())

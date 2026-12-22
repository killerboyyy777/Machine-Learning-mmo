"""rich application shell for the terminal UI (#319).

rich 15 dropped its widget/`App` classes, so the shell is a plain loop
over `rich.live.Live` with a small blocking key reader: Live owns the
repaint and the alt screen, the poller thread owns HTTP, and the main
loop only drains keystrokes and repaints when a snapshot or queued tab
payload changed. That keeps a keystroke never waiting on the dashboard.

Frame composition itself lives in `tui.panels` as a pure function, and
the console/key source are injectable, so the whole shell is testable
without a terminal.

Launch with `python -m tui`; `--once` renders a single frame and exits
(the headless/ssh-proof path).
"""

import argparse
import contextlib
import math
import os
import queue
import shutil
import socket
import sys
import threading
import time

from rich.console import Console
from rich.live import Live

from .panels import frame
from .snapshot import (
    DEFAULT_HOST,
    DEFAULT_INTERVAL,
    DEFAULT_PORT,
    DEFAULT_TIMEOUT,
    SnapshotClient,
    SnapshotError,
    SnapshotPoller,
)
from .tabs import DEFAULT_TAB, TAB_IDS, next_tab, prev_tab

REFRESH_FPS = 20.0
ESC = "\x1b"
# Escape sequences the terminal sends for the keys we bind. Anything else
# (mouse reports, unhandled arrows) is ignored rather than guessed at.
CSI_KEYS = {"[C": "right", "[D": "left", "[Z": "shift+tab"}
SEQ_TIMEOUT = 0.05  # seconds to wait for the rest of an escape sequence

# Tabs whose payload is not in /api/state. The dashboard loads these on tab
# entry (config and plugins once, runs on a 5s poll while active). Requests go
# through the poller's worker so a slow endpoint never holds the key loop.
EXTRA_LOADERS = {
    "config": "fetch_config",
    "runs": "fetch_runs",
    "plugins": "fetch_plugins",
}
RUNS_POLL_INTERVAL = 5.0  # matches the dashboard's runs poll


def _positive_float(value):
    """argparse type for a strictly positive seconds value."""
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value}") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"{value} must be a finite number > 0")
    return number


def _positive_int(value):
    """argparse type for a width in columns (#2392)."""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value} must be an integer >= 1")
    return number


def _terminal_size():
    """Current terminal (columns, lines), part of the repaint key (#2394)."""
    size = shutil.get_terminal_size()
    return (size.columns, size.lines)


def load_extra(client, tab):
    """Fetch a tab's own payload, or None when the tab needs none."""
    method = EXTRA_LOADERS.get(tab)
    if method is None or client is None:
        return None
    try:
        return getattr(client, method)()
    except SnapshotError as exc:
        return {"error": str(exc)}


try:
    import select
    import termios
    import tty
except ImportError:  # pragma: no cover - non-POSIX
    HAS_TERMIOS = False
else:
    HAS_TERMIOS = True

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None

# msvcrt reports arrows and other special keys as a NUL/E0 prefix plus a
# scan code, never as the escape sequences a POSIX terminal sends.
CONSOLE_KEYS = {"K": "left", "M": "right", "H": "up", "P": "down"}


class KeyReader:
    """Blocking single-char stdin reader handing key names to a queue.

    Reads the fd unbuffered: a TextIOWrapper can swallow the rest of an
    escape sequence into its own buffer, which leaves `select()` claiming
    the terminal has nothing more to give and the arrow key lost.

    Puts cbreak mode on for the duration so arrows arrive as escape
    sequences instead of waiting on Enter, and reports EOF as "quit" so a
    redirected stdin exits instead of spinning.
    """

    def __init__(self, stream=None):
        self.stream = stream if stream is not None else sys.stdin
        self.fd = self._fileno(self.stream)
        self.queue = queue.Queue()
        self._stop = False
        self._thread = None
        self._wake_r = None
        self._wake_w = None
        if self.fd is not None:
            try:
                self._wake_r, self._wake_w = socket.socketpair()
            except OSError:  # pragma: no cover - platform without socketpair
                pass

    @staticmethod
    def _fileno(stream):
        try:
            return stream.fileno()
        except (AttributeError, OSError, ValueError):
            return None

    def start(self):
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="tui-keys", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        if self._wake_w is not None:
            try:
                self._wake_w.send(b"\0")
            except OSError:
                pass
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            # Bounded in case select cannot wait on this platform's stdin;
            # where it can, the wake byte releases the read right away.
            thread.join(timeout=2.0)

    def poll(self):
        """Next key name, or None when nothing is pending."""
        try:
            return self.queue.get_nowait()
        except queue.Empty:
            return None

    def _console_keys(self):
        """True when stdin is a Windows console, where cbreak is unavailable."""
        if msvcrt is None or HAS_TERMIOS:
            return False
        isatty = getattr(self.stream, "isatty", None)
        try:
            return bool(isatty and isatty())
        except (OSError, ValueError):
            return False

    def _run(self):
        if self._console_keys():
            self._run_console()
            return
        with _cbreak(self.stream):
            while not self._stop:
                char = self._read(1)
                if not char:
                    self.queue.put("quit")
                    return
                self.queue.put(self._key_name(char))

    def _run_console(self):
        """Read a Windows console raw: getwch needs no cbreak, no Enter."""
        while not self._stop:
            if not msvcrt.kbhit():
                time.sleep(0.02)
                continue
            char = msvcrt.getwch()
            if char in ("\x00", "\xe0"):
                if msvcrt.kbhit():
                    name = CONSOLE_KEYS.get(msvcrt.getwch())
                    if name:
                        self.queue.put(name)
                continue
            if char == ESC:
                # Escape arrives alone here; arrows use the NUL/E0 prefix
                # above, so never wait for an escape sequence.
                self.queue.put("esc")
            elif char == "\x03":
                self.queue.put("ctrl+c")
            else:
                self.queue.put(self._key_name(char))

    def _key_name(self, char):
        if char == "\t":
            return "tab"
        if char != ESC:
            return char
        return CSI_KEYS.get(self._read_sequence(), "esc")

    def _read(self, size):
        if self.fd is None:
            return self.stream.read(size)
        if self._wake_r is not None:
            try:
                ready, _, _ = select.select([self.fd, self._wake_r], [], [])
            except (OSError, ValueError):
                pass
            else:
                if self._wake_r in ready:
                    try:
                        self._wake_r.recv(4096)
                    except OSError:
                        pass
                    return ""
        try:
            return os.read(self.fd, size).decode("utf-8", "replace")
        except OSError:
            return ""

    def _read_sequence(self):
        if self.fd is None or not HAS_TERMIOS:
            return self._read(2)
        try:
            ready, _, _ = select.select([self.fd], [], [], SEQ_TIMEOUT)
        except (OSError, ValueError):
            return ""
        return self._read(2) if ready else ""


@contextlib.contextmanager
def _cbreak(stream):
    """No echo, no line buffering, signals still live (so ^C still quits)."""
    usable = HAS_TERMIOS and hasattr(stream, "isatty") and stream.isatty()
    if not usable:
        yield
        return
    fd = stream.fileno()
    saved = tty.setcbreak(fd)
    try:
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


class TuiApp:
    """Tabbed live view of the dashboard snapshot."""

    def __init__(
        self,
        poller,
        tab=DEFAULT_TAB,
        console=None,
        keys=None,
        runs_interval=RUNS_POLL_INTERVAL,
    ):
        self.poller = poller
        self.tab = tab
        self.console = console if console is not None else Console()
        self.keys = keys if keys is not None else KeyReader()
        self.runs_interval = runs_interval
        self._state = None
        self.extras = {}
        self._extra_errors = {}
        self._extra_version = 0
        self._next_runs_poll = 0.0

    def start(self):
        self.keys.start()
        self.poller.start()
        self._open_tab(self.tab)

    def stop(self):
        self.keys.stop()
        self.poller.stop()

    def request_tab_extra(self):
        """Queue the active tab's own endpoint on the poller's worker."""
        loader = EXTRA_LOADERS.get(self.tab)
        if loader is not None:
            self.poller.request_extra(self.tab, loader)

    def _open_tab(self, tab):
        self.tab = tab
        self._state = None
        self.request_tab_extra()
        self._next_runs_poll = time.monotonic() + self.runs_interval

    def run(self):
        """Own the terminal until the user quits."""
        self.start()
        try:
            with Live(
                self.frame(),
                console=self.console,
                screen=True,
                auto_refresh=False,
                refresh_per_second=REFRESH_FPS,
            ) as live:
                self._tick(live)
                while True:
                    key = self.keys.poll()
                    if key is not None and not self.handle(key):
                        break
                    self._tick(live)
                    time.sleep(1.0 / REFRESH_FPS)
        finally:
            self.stop()

    def load_tab_extras(self):
        """Fetch the active tab's own payload when it has one."""
        extra = load_extra(self.poller.client, self.tab)
        if extra is not None:
            self.extras[self.tab] = extra

    def frame(self):
        snapshot = self.poller.snapshot()
        age = None if snapshot is None else self.poller.age()
        status = self.poller.status()
        error = self._extra_errors.get(self.tab)
        if error:
            status = f"{status} | {error}"
        return frame(
            self.tab,
            snapshot,
            status,
            age,
            self.console.height,
            self.extras,
        )

    def handle(self, key):
        """Apply a key. Returns False when the app should quit."""
        if key in ("q", "quit", "ctrl+c"):
            return False
        if key in ("right", "tab", "\t"):
            self._open_tab(next_tab(self.tab))
        elif key in ("left", "shift+tab"):
            self._open_tab(prev_tab(self.tab))
        elif key == "r":
            self.poller.request_refresh()
            self.request_tab_extra()
            self._next_runs_poll = time.monotonic() + self.runs_interval
            self._state = None
        elif key == "p":
            self.poller.set_paused(not self.poller.paused())
        return True

    def _poll_active_extra(self):
        if self.tab != "runs":
            return
        now = time.monotonic()
        if now < self._next_runs_poll:
            return
        self._next_runs_poll = now + self.runs_interval
        self.request_tab_extra()

    def _tick(self, live):
        """Repaint only when something on screen actually changed."""
        self._poll_active_extra()
        extra_version, payloads, errors = self.poller.extra_state()
        if extra_version != self._extra_version:
            self._extra_version = extra_version
            self.extras.update(payloads)
            self._extra_errors = errors
        state = (
            self.poller.version(),
            self.tab,
            extra_version,
            _terminal_size(),
        )
        if state != self._state:
            self._state = state
            live.update(self.frame(), refresh=True)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m tui",
        description="Terminal UI for server and GM ops (reads /api/state).",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="dashboard HTTP host")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help="dashboard HTTP port"
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_TIMEOUT,
        help="fetch timeout (s, must be > 0)",
    )
    parser.add_argument(
        "--interval",
        type=_positive_float,
        default=DEFAULT_INTERVAL,
        help="seconds between /api/state polls (must be > 0)",
    )
    parser.add_argument(
        "--tab", default=DEFAULT_TAB, choices=TAB_IDS, help="tab to open on"
    )
    parser.add_argument(
        "--once", action="store_true", help="render one frame to stdout and exit"
    )
    parser.add_argument(
        "--width",
        type=_positive_int,
        help="force output width in columns (default: terminal, must be >= 1)",
    )
    return parser


def render_once(poller, tab=DEFAULT_TAB, width=None, console=None):
    """Print a single frame without taking over the terminal.

    Returns the process exit code: 0 when a snapshot arrived, 1 when the
    dashboard could not be reached.
    """
    out = console if console is not None else Console(width=width, no_color=True)
    ok = poller.refresh()
    extras = {}
    payload = load_extra(poller.client, tab)
    if payload is not None:
        extras[tab] = payload
    snapshot = poller.snapshot()
    age = None if snapshot is None else poller.age()
    out.print(frame(tab, snapshot, poller.status(), age, extras=extras))
    if not ok:
        print(f"tui: {poller.status()}", file=sys.stderr)
    return 0 if ok else 1


def main(argv=None):
    args = build_parser().parse_args(argv)
    poller = SnapshotPoller(
        SnapshotClient(args.host, args.port, args.timeout), interval=args.interval
    )
    if args.once:
        return render_once(poller, args.tab, args.width)
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        # Live paints nothing when stdout is not a terminal, and the key
        # reader would still take stdin out of cooked mode, so a piped or
        # redirected run would sit there blank; say what to do instead.
        print(
            "tui: the interactive view needs a terminal; "
            "use --once for a single frame on stdout",
            file=sys.stderr,
        )
        return 2
    try:
        TuiApp(poller, args.tab, Console(width=args.width)).run()
    except KeyboardInterrupt:
        return 130
    return 0

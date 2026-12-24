"""Smoke test for a standalone server bundle (#841).

Extracts the zip, starts the executable on spare ports, checks the game
port and dashboard, then stops the process. Run from the repo root:

    python scripts/smoke_bundle.py --bundle-dir dist/bundle
"""

import argparse
import base64
import hashlib
import json
import ntpath
import os
import signal
import socket
import stat
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

GAME_PORT = 18765
HTTP_PORT = 18766
GM_PORT = 18767
START_TIMEOUT_SECONDS = 60
EXIT_TIMEOUT_SECONDS = 15
POLL_SECONDS = 0.25
START_ATTEMPTS = 3
START_RETRY_SECONDS = 2.0
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def find_exe(root):
    matches = [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.name.startswith("small-text-mmo")
        and (path.suffix == ".exe" or path.suffix == "")
    ]
    if len(matches) != 1:
        raise RuntimeError(f"expected one bundled executable, got {matches}")
    exe = matches[0]
    if os.name != "nt":
        exe.chmod(exe.stat().st_mode | 0o111)
    return exe


def start_bundle(exe, work, stream, env):
    argv = [
        str(exe),
        "--host",
        "127.0.0.1",
        "--port",
        str(GAME_PORT),
        "--http-port",
        str(HTTP_PORT),
        "--gm-port",
        str(GM_PORT),
    ]
    extra = {}
    if os.name == "nt":
        # Its own group is what lets stop() send a console break instead of
        # a forced kill (#1895).
        extra["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    for attempt in range(START_ATTEMPTS):
        try:
            return subprocess.Popen(
                argv,
                cwd=str(work),
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                **extra,
            )
        except OSError:
            # A Windows runner can briefly deny a launch of a freshly
            # extracted executable, so retry OSError without masking a
            # bundle that never starts.
            if os.name != "nt" or attempt == START_ATTEMPTS - 1:
                raise
            time.sleep(START_RETRY_SECONDS)
    raise AssertionError("unreachable")


def check_ports_free():
    for port in (GAME_PORT, HTTP_PORT, GM_PORT):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"port {port} is already in use") from exc


def http_get(port, path):
    url = f"http://127.0.0.1:{port}{path}"
    with urllib.request.urlopen(url, timeout=2) as response:
        return response.status, response.read()


def config_edit(port, file_id, edits):
    body = json.dumps({"file": file_id, "edits": edits}).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/config",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
        },
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return response.status, json.loads(response.read())


def game_handshake(port):
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    request = (
        f"GET / HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "\r\n"
    )
    with socket.create_connection(("127.0.0.1", port), timeout=2) as sock:
        sock.settimeout(2)
        sock.sendall(request.encode("ascii"))
        response = b""
        while b"\r\n\r\n" not in response and len(response) < 4096:
            chunk = sock.recv(4096)
            if not chunk:
                break
            response += chunk
    head = response.split(b"\r\n\r\n", 1)[0].decode("latin-1")
    if not head.startswith("HTTP/1.1 101"):
        raise RuntimeError(f"game port did not upgrade: {head!r}")
    expected = base64.b64encode(
        hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
    ).decode("ascii")
    headers = {}
    for line in head.split("\r\n")[1:]:
        name, sep, value = line.partition(":")
        if sep:
            headers[name.strip().lower()] = value.strip()
    if headers.get("sec-websocket-accept") != expected:
        raise RuntimeError(f"bad WebSocket accept header: {headers}")


def check_dashboard():
    status, body = http_get(HTTP_PORT, "/health")
    if status != 200 or json.loads(body).get("status") != "ok":
        raise RuntimeError("dashboard health route did not report ok")
    status, body = http_get(HTTP_PORT, "/")
    if status != 200 or b"<!DOCTYPE html>" not in body:
        raise RuntimeError("dashboard HTML is missing")
    if b"/uplot.min.js" not in body:
        raise RuntimeError("dashboard HTML does not reference uplot")
    status, _ = http_get(HTTP_PORT, "/uplot.min.js")
    if status != 200:
        raise RuntimeError("bundled uplot asset did not load")
    # The ml modules behind these routes are imported lazily, so only a route
    # probe proves PyInstaller froze them (#1936).
    for path in ("/api/runs", "/api/trainers"):
        status, body = http_get(HTTP_PORT, path)
        payload = json.loads(body)
        if status != 200 or "error" in payload:
            raise RuntimeError(f"{path} is broken in the bundle: {payload}")
    status, body = http_get(HTTP_PORT, "/api/plugins")
    # The inventory child runs inside the bundle too (#1999), so this needs
    # the whole reply, not only the key plugin_inventory itself adds.
    payload = json.loads(body)
    if status != 200 or "error" in payload or not payload.get("plugins"):
        raise RuntimeError(f"/api/plugins is broken in the bundle: {payload}")


def wait_until_ready(proc):
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    last = "no probe ran"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"bundle exited early with {proc.returncode}")
        try:
            game_handshake(GAME_PORT)
            check_dashboard()
            return
        except (OSError, ValueError, RuntimeError) as exc:
            last = str(exc)
        time.sleep(POLL_SECONDS)
    raise RuntimeError(f"bundle did not become ready: {last}")


def stop(proc):
    if proc.poll() is not None:
        return proc.returncode
    if os.name == "nt":
        # A onefile bundle runs as a parent plus a child. A console break
        # reaches the whole group, so the server runs its own shutdown and
        # saves state; taskkill below is only the fallback for a hung bundle.
        try:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        except OSError:
            pass
    else:
        proc.terminate()
    try:
        return proc.wait(timeout=EXIT_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True
            )
        else:
            proc.kill()
        return proc.wait()


def check_shutdown(code, data_dir):
    """The stop must be clean and must have saved state, on every platform."""
    if code != 0:
        raise RuntimeError(f"bundle did not stop cleanly: exit {code}")
    if not (data_dir / "scores.json").is_file():
        raise RuntimeError("graceful shutdown did not save scores.json")


def extract_checked(archive, root):
    """Extract a release archive only after every member is proven contained."""
    base = root.resolve()
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        is_link = stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK
        if (
            not name
            or name.startswith("/")
            or ntpath.splitdrive(name)[0]
            or ".." in name.split("/")
            or is_link
        ):
            raise ValueError(f"unsafe archive member: {info.filename!r}")
        try:
            target = (root / name).resolve()
            contained = os.path.commonpath((str(base), str(target))) == str(base)
        except (OSError, ValueError):
            contained = False
        if not contained:
            raise ValueError(f"unsafe archive member: {info.filename!r}")
    archive.extractall(root)


def run(bundle):
    check_ports_free()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        work = root / "work"
        work.mkdir()
        with zipfile.ZipFile(bundle) as archive:
            extract_checked(archive, root)
        exe = find_exe(root)
        log = root / "server.log"
        env = dict(os.environ)
        env.pop("TEXTMMO_DATA_DIR", None)
        env["TEXTMMO_GM_SEED"] = "700"
        with open(log, "wb") as stream:
            proc = start_bundle(exe, work, stream, env)
            try:
                wait_until_ready(proc)
                data_dir = root / "data"
                if not data_dir.is_dir():
                    raise RuntimeError(f"no data dir beside executable: {data_dir}")
                if (work / "scores.json").exists():
                    raise RuntimeError("state leaked into the launch directory")
                status, result = config_edit(
                    HTTP_PORT, "server", {"limits.MAX_PLAYERS_PER_ROOM": 13}
                )
                if status != 200 or not result.get("ok"):
                    raise RuntimeError(f"config save refused: {status} {result}")
                config = data_dir / "server_config.json"
                saved = json.loads(config.read_text(encoding="utf-8"))
                if saved.get("limits", {}).get("MAX_PLAYERS_PER_ROOM") != 13:
                    raise RuntimeError(f"config save did not persist: {config}")
            except BaseException:
                print(log.read_text(encoding="utf-8", errors="replace"))
                raise
            finally:
                code = stop(proc)
        check_shutdown(code, root / "data")
    print("BUNDLE_SMOKE_OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", required=True, type=Path)
    args = parser.parse_args()
    if not args.bundle_dir.is_dir():
        raise SystemExit(f"bundle directory not found: {args.bundle_dir}")
    bundles = sorted(args.bundle_dir.glob("small-text-mmo-*.zip"))
    if len(bundles) != 1:
        raise SystemExit(f"expected one bundle, got {bundles}")
    try:
        run(bundles[0])
    except Exception as exc:
        raise SystemExit(f"BUNDLE_SMOKE_FAIL {exc}") from exc


if __name__ == "__main__":
    main()

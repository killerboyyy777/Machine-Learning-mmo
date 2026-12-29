"""Build and package one standalone server bundle (#841).

PyInstaller freezes src/server.py with the dashboard, world and config files.
The runtime hook keeps mutable state outside the frozen program. Run from
the repo root:

    python scripts/build_bundle.py --target linux-x86_64
"""

import argparse
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
ENTRY = SRC / "server.py"
HOOK = ROOT / "scripts" / "bundle_runtime_hook.py"
WORK = ROOT / "build" / "bundle"
DIST = ROOT / "dist" / "bundle"

# Source path relative to the repo root, destination inside the bundle.
ASSETS = (
    ("dashboard.html", "."),
    ("uplot.min.js", "."),
    ("world.json", "."),
    ("server_config.json", "."),
    ("ml/ml_config.json", "ml"),
)

# Apache-2.0 section 4 requires these with any binary distribution (#1629).
NOTICE_FILES = ("LICENSE", "THIRD_PARTY_NOTICES.md")

# server.py flat-imports these from ml inside request handlers, after adding
# ml to sys.path, so PyInstaller's static analysis cannot see them (#1936).
# ml.plugins imports its built-in modules by computed name, so the
# torch-free ones are frozen too (#1999).
HIDDEN_IMPORTS = (
    "http.server",
    "ml.modes.arena",
    "ml.plugins.det_baseline",
    "ml.plugins.linear",
    "ml.plugins.scripted",
    "runlog",
    "launcher",
    "plugin_inventory",
)

# The flat ml imports resolve only when ml is on the module search path.
SEARCH_PATHS = (SRC / "ml",)

# runlog imports torch lazily to seed its RNG; the server bundle has no torch,
# and following it would add the whole training stack to the executable.
EXCLUDED_MODULES = ("torch",)

EXPECTED_SYSTEM = {
    "linux-x86_64": "Linux",
    "windows-x86_64": "Windows",
    "macos-arm64": "Darwin",
}

EXPECTED_MACHINE = {
    "linux-x86_64": "x86_64",
    "windows-x86_64": "x86_64",
    "macos-arm64": "arm64",
}

MACHINE_ALIASES = {
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "arm64": "arm64",
    "aarch64": "arm64",
}


def normalize_machine(machine):
    machine = (machine or "").lower()
    return MACHINE_ALIASES.get(machine, machine)


def resolve_version():
    tag = os.environ.get("GITHUB_REF_NAME", "")
    # GITHUB_REF_NAME is set for branch pushes too, so only a tag shape counts,
    # and GITHUB_REF_TYPE rules out a branch that looks like one (#1934).
    if (
        tag.startswith("v")
        and re.fullmatch(r"v\d+\.\d+\.\d+.*", tag)
        and os.environ.get("GITHUB_REF_TYPE", "tag") == "tag"
    ):
        return tag[1:]
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]["version"]


def check_target(target):
    expected = EXPECTED_SYSTEM[target]
    if platform.system() != expected:
        raise SystemExit(f"target {target} needs {expected}, got {platform.system()}")
    expected_machine = EXPECTED_MACHINE[target]
    machine = normalize_machine(platform.machine())
    if machine != expected_machine:
        raise SystemExit(
            f"target {target} needs {expected_machine}, got {platform.machine()}"
        )


def build_exe():
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name",
        "small-text-mmo",
        "--distpath",
        str(DIST),
        "--workpath",
        str(WORK),
        "--specpath",
        str(WORK),
        "--runtime-hook",
        str(HOOK),
    ]
    for path in SEARCH_PATHS:
        cmd.extend(["--paths", str(path)])
    for name in HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", name])
    for name in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", name])
    for rel, dest in ASSETS:
        cmd.extend(["--add-data", f"{SRC / rel}{os.pathsep}{dest}"])
    cmd.append(str(ENTRY))
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise SystemExit(f"PyInstaller failed with code {proc.returncode}")
    suffix = ".exe" if os.name == "nt" else ""
    exe = DIST / f"small-text-mmo{suffix}"
    if not exe.is_file():
        raise SystemExit(f"missing bundled executable: {exe}")
    return exe


def package(exe, target, version):
    folder = DIST / f"package-{target}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy2(exe, folder / exe.name)
    for name in NOTICE_FILES:
        shutil.copy2(ROOT / name, folder / name)
    (folder / "README.txt").write_text(
        "Small text MMO standalone server\n\n"
        "Run the executable in this folder, then open http://localhost:8766/.\n"
        "Game clients connect to ws://localhost:8765.\n"
        "Mutable state and dashboard config edits go in the data folder "
        "beside the executable.\n"
        "Set TEXTMMO_DATA_DIR before starting to choose another folder.\n",
        encoding="ascii",
    )
    zip_path = DIST / f"small-text-mmo-{version}-{target}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(folder))
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    checksum = DIST / f"{zip_path.name}.sha256"
    checksum.write_text(f"{digest}  {zip_path.name}\n", encoding="ascii")
    print(f"BUNDLE_ZIP {zip_path}")
    print(f"BUNDLE_SHA256 {checksum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=sorted(EXPECTED_SYSTEM))
    args = parser.parse_args()
    check_target(args.target)
    for rel, _ in ASSETS:
        if not (SRC / rel).is_file():
            raise SystemExit(f"missing bundle asset: {rel}")
    for name in NOTICE_FILES:
        if not (ROOT / name).is_file():
            raise SystemExit(f"missing bundle notice: {name}")
    exe = build_exe()
    package(exe, args.target, resolve_version())


if __name__ == "__main__":
    main()

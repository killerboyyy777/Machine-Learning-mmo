"""Wheel runtime-asset checks (#773).

Run from the repo root:  python tests/test_wheel_assets.py

The static checks need only the standard library. When the optional `build`
package is importable, a wheel is built in a temporary copy of the checkout and
its archive is inspected. The offline CI job installs `build` so the archive
assertion runs on every pull request (with `setuptools` as the build backend);
local runs without it skip that part.
"""

import fnmatch
import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
PYPROJECT = ROOT / "pyproject.toml"
MANIFEST = ROOT / "MANIFEST.in"

# Drop-in plugins stay at the checkout root; shipped code and inputs live in src/.
ROOT_ASSETS = frozenset({"plugins/README.md", "plugins/redteam.py"})


def asset_path(rel):
    return (ROOT if rel in ROOT_ASSETS else SRC) / rel


ASSETS = (
    "dashboard.html",
    "uplot.min.js",
    "world.json",
    "server_config.json",
    "plugins/README.md",
    "plugins/redteam.py",
    "ml/ml_config.json",
    "ml/conductor/soak_server_config.json",
)


def test_assets_exist():
    for rel in ASSETS:
        assert asset_path(rel).is_file(), rel
    print("ASSETS_EXIST_OK")


def test_package_data_covers_assets():
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    tools = data["tool"]["setuptools"]
    for rel in ASSETS:
        package = "plugins" if rel.startswith("plugins/") else "ml"
        target = str(asset_path(rel).resolve()).replace("\\", "/")
        if rel.endswith(".py") and package in tools["packages"]:
            continue
        patterns = tools["package-data"][package]
        if package in tools["package-dir"]:
            package_dir = (ROOT / tools["package-dir"][package]).resolve()
        else:
            package_dir = (ROOT / tools["package-dir"][""] / package).resolve()
        matched = any(
            fnmatch.fnmatch(
                target, str((package_dir / pat).resolve()).replace("\\", "/")
            )
            for pat in patterns
        )
        assert matched, f"{rel} is not covered by a package-data pattern"
    print("PACKAGE_DATA_OK")


def test_wheel_dependency_matches_audited_pin():
    # #2534: the wheel must not allow a websockets release pip-audit never saw.
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    pinned = next(
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith("websockets==")
    )
    assert data["project"]["dependencies"] == [pinned], data["project"]["dependencies"]
    print("WHEEL_DEPENDENCY_PIN_OK")


def test_py_modules_cover_src():
    # A top-level module outside py-modules is not shipped, and server imports
    # several of them at module level (#1480).
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    declared = set(data["tool"]["setuptools"]["py-modules"])
    present = {path.stem for path in SRC.glob("*.py")}
    missing = sorted(present - declared)
    assert not missing, f"top-level modules are not packaged: {missing}"
    print("PY_MODULES_OK")


def test_manifest_includes_assets():
    text = MANIFEST.read_text(encoding="utf-8")
    for name in ("dashboard.html", "uplot.min.js", "world.json", "server_config.json"):
        assert f"include src/{name}" in text, name
    assert "recursive-include plugins *.py" in text
    assert "recursive-include src/ml *.json" in text
    print("MANIFEST_OK")


def _ignore_parts(directory, names):
    # test-tmp is the CI job's TMPDIR inside the workspace (tests.yml), so the
    # offline suites leave transient files there before this copy runs.
    return {
        n
        for n in names
        if n in {".git", "balance", "build", "test-tmp"} or n.endswith(".egg-info")
    }


def test_wheel_archive():
    if importlib.util.find_spec("build") is None:
        if os.environ.get("CI"):
            raise AssertionError("build is missing in CI; WHEEL_ARCHIVE_OK cannot run")
        print("WHEEL_BUILD_SKIPPED")
        return
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "source"
        outdir = Path(tmp) / "dist"
        shutil.copytree(ROOT, source, ignore=_ignore_parts)
        # Decoys: a developer's local training checkpoints must never reach
        # an artifact (#1890).
        for name in ("ml_weights.json", "ml_best.json"):
            (source / "src" / "ml" / name).write_text("{}", encoding="utf-8")
        outdir.mkdir()
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--sdist",
                "--wheel",
                "--no-isolation",
                "--outdir",
                str(outdir),
                str(source),
            ],
            cwd=tmp,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        wheels = list(outdir.glob("*.whl"))
        assert len(wheels) == 1, wheels
        with zipfile.ZipFile(wheels[0]) as archive:
            names = set(archive.namelist())
            metadata = archive.read(
                next(name for name in names if name.endswith(".dist-info/METADATA"))
            ).decode("utf-8")
        requires = [
            line for line in metadata.splitlines() if line.startswith("Requires-Dist:")
        ]
        assert any(
            line.startswith("Requires-Dist: websockets==17.4") for line in requires
        ), requires
        assert any(
            line.startswith("Requires-Dist: rich") and 'extra == "tui"' in line
            for line in requires
        ), requires
        assert not any(
            line.startswith("Requires-Dist: rich") and 'extra == "tui"' not in line
            for line in requires
        ), requires
        missing = [rel for rel in ASSETS if rel not in names]
        assert not missing, f"wheel is missing runtime assets: {missing}"
        modules = {path.name for path in SRC.glob("*.py")}
        missing_modules = sorted(modules - names)
        assert not missing_modules, f"wheel is missing modules: {missing_modules}"
        leaked = sorted(
            name for name in names if name.endswith(("ml_weights.json", "ml_best.json"))
        )
        assert not leaked, f"wheel ships local checkpoints: {leaked}"
        sdists = list(outdir.glob("*.tar.gz"))
        assert len(sdists) == 1, sdists
        with tarfile.open(sdists[0]) as archive:
            sdist_names = set(archive.getnames())
        # Setuptools ships tests/test*.py by default, but not the fixtures and
        # helper scripts they import, so a tests-bearing sdist fails on use
        # (#1889).
        test_entries = sorted(name for name in sdist_names if "/tests/" in name)
        assert not test_entries, f"sdist ships unusable tests: {test_entries[:5]}"
        leaked = sorted(
            name
            for name in sdist_names
            if name.endswith(("ml_weights.json", "ml_best.json"))
        )
        assert not leaked, f"sdist ships local checkpoints: {leaked}"
    print("WHEEL_ARCHIVE_OK")
    print("SDIST_ARCHIVE_OK")


if __name__ == "__main__":
    test_assets_exist()
    test_package_data_covers_assets()
    test_wheel_dependency_matches_audited_pin()
    test_py_modules_cover_src()
    test_manifest_includes_assets()
    test_wheel_archive()
    print("WHEEL_ASSETS_OK")

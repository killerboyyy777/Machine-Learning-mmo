"""Offline checks for the standalone bundle build (#1934, #1936).

Run from the repo root:  python tests/test_bundle_build.py
"""

import os
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent


def _build_bundle():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import build_bundle
    finally:
        sys.path.pop(0)
    return build_bundle


def test_lazy_ml_imports_are_frozen():
    """#1936: a flat ml import inside a handler must be a hidden import."""
    build_bundle = _build_bundle()
    text = (ROOT / "src" / "server.py").read_text(encoding="utf-8")
    lazy = set(re.findall(r"^\s+import ([a-z_]+)$", text, re.MULTILINE))
    flat = lazy & {path.stem for path in (ROOT / "src" / "ml").glob("*.py")}
    assert flat, "no lazy ml imports found; the probe is stale"
    missing = flat - set(build_bundle.HIDDEN_IMPORTS)
    assert not missing, f"not frozen into the bundle: {sorted(missing)}"
    for path in build_bundle.SEARCH_PATHS:
        assert path.is_dir(), path
    print("BUNDLE_HIDDEN_IMPORTS_OK")


def test_builtin_plugins_are_frozen():
    """#2566: builtin plugins are imported by computed name, so PyInstaller
    cannot discover a newly added one from static analysis."""
    build_bundle = _build_bundle()
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from ml.plugins import _BUILTINS
    finally:
        sys.path.pop(0)
    expected = {f"ml.plugins.{mod}" for mod in _BUILTINS if mod != "torch_plugin"}
    missing = expected - set(build_bundle.HIDDEN_IMPORTS)
    assert not missing, f"builtin plugins not frozen into the bundle: {sorted(missing)}"
    print("BUNDLE_BUILTIN_PLUGINS_OK")


def test_build_exe_passes_pyinstaller_flags():
    """#2056: the tuple only matters if build_exe puts it on the argv."""
    build_bundle = _build_bundle()
    captured = {}

    class _Done:
        returncode = 0

    def fake_run(cmd, cwd=None, **kwargs):
        captured["cmd"] = cmd
        return _Done()

    with tempfile.TemporaryDirectory() as tmp:
        dist = Path(tmp)
        suffix = ".exe" if os.name == "nt" else ""
        exe = dist / f"small-text-mmo{suffix}"
        exe.write_bytes(b"exe")
        with (
            patch.object(build_bundle, "DIST", dist),
            patch.object(build_bundle.subprocess, "run", fake_run),
        ):
            built = build_bundle.build_exe()

    assert built == exe, built
    cmd = captured["cmd"]
    pairs = list(zip(cmd, cmd[1:], strict=False))
    hidden = [value for flag, value in pairs if flag == "--hidden-import"]
    expected_hidden = list(build_bundle.HIDDEN_IMPORTS)
    assert hidden == expected_hidden, (hidden, expected_hidden)
    paths = [value for flag, value in pairs if flag == "--paths"]
    expected_paths = [str(path) for path in build_bundle.SEARCH_PATHS]
    assert paths == expected_paths, (paths, expected_paths)
    assert cmd[-1] == str(build_bundle.ENTRY), cmd[-1]
    print("BUNDLE_PYINSTALLER_ARGV_OK")


def test_version_ignores_branch_names():
    """#1934: GITHUB_REF_NAME is set for branches too, so only a tag counts."""
    build_bundle = _build_bundle()
    expected = build_bundle.tomllib.loads(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]["version"]
    tag = "v" + expected
    with patch.dict(os.environ, {"GITHUB_REF_NAME": "verify-packaging"}):
        os.environ.pop("GITHUB_REF_TYPE", None)
        assert build_bundle.resolve_version() == expected, "a branch was a tag"
        os.environ["GITHUB_REF_NAME"] = tag
        assert build_bundle.resolve_version() == expected, "a real tag was lost"
        os.environ["GITHUB_REF_TYPE"] = "branch"
        assert build_bundle.resolve_version() == expected, "a branch was a tag"
        os.environ["GITHUB_REF_TYPE"] = "tag"
        assert build_bundle.resolve_version() == expected
    print("BUNDLE_VERSION_OK")


if __name__ == "__main__":
    test_lazy_ml_imports_are_frozen()
    test_builtin_plugins_are_frozen()
    test_build_exe_passes_pyinstaller_flags()
    test_version_ignores_branch_names()

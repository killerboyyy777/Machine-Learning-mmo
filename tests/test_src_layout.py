"""src/ layout: root discovery survives source, installed and bundled trees.

Run from the repo root:  python tests/test_src_layout.py

The helper in ml/root_paths.py replaced depth counting in modules that moved a
level deeper. Each probe runs in a fresh interpreter so import-time path
resolution is the real thing, not a reloaded module.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from ml import root_paths, versioning  # noqa: E402

PROBE = r"""
import json
import sys

sys.path.insert(0, sys.argv[1])
if len(sys.argv) > 2 and sys.argv[2] == "flat":
    sys.path.insert(0, sys.argv[1] + "/ml")
    import root_paths
    import versioning
else:
    from ml import root_paths, versioning

version = versioning.checkpoint_version(4, 2)
print("PROBE " + json.dumps({
    "repo": root_paths.repo_root(),
    "asset": root_paths.asset_root(),
    "config_hash": version["config_hash"],
    "world_hash": version["world_hash"],
}))
"""


def _probe(pythonpath, flat=False):
    args = [sys.executable, "-c", PROBE, str(pythonpath)]
    if flat:
        args.append("flat")
    proc = subprocess.run(args, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.startswith("PROBE ")]
    assert len(lines) == 1, proc.stdout
    return json.loads(lines[0][len("PROBE ") :])


def test_checkout_roots():
    assert os.path.realpath(root_paths.repo_root()) == os.path.realpath(ROOT)
    assert os.path.realpath(root_paths.asset_root()) == os.path.realpath(SRC)
    version = versioning.checkpoint_version(4, 2)
    assert len(version["config_hash"]) == 16, version
    assert len(version["world_hash"]) == 16, version
    print("CHECKOUT_ROOTS_OK")


def _temp_outside_checkout():
    """Temporary directory with no checkout above it.

    CI points TMPDIR into the workspace so a failed run can upload its temp
    files (#1817). A tree copied under the checkout would resolve its root to
    the checkout instead of itself, which is not the installed or bundled
    layout this test is about, so fall back to the checkout's parent there.
    """
    base = Path(tempfile.gettempdir()).resolve()
    if base.is_relative_to(ROOT.resolve()):
        base = ROOT.resolve().parent
    return tempfile.TemporaryDirectory(dir=base)


def test_copied_tree_has_no_checkout_above_it():
    with _temp_outside_checkout() as tmp:
        for name in ("site-packages", "bundle"):
            tree = Path(tmp) / name
            shutil.copytree(SRC, tree, ignore=shutil.ignore_patterns("__pycache__"))
            for flat in (False, True):
                info = _probe(tree, flat=flat)
                assert os.path.realpath(info["repo"]) == os.path.realpath(tree), info
                assert os.path.realpath(info["asset"]) == os.path.realpath(tree), info
                assert len(info["config_hash"]) == 16, info
                assert len(info["world_hash"]) == 16, info
            # The copied tree hashes the same inputs as the checkout.
            assert (
                info["config_hash"]
                == versioning.checkpoint_version(4, 2)["config_hash"]
            )
            assert (
                info["world_hash"] == versioning.checkpoint_version(4, 2)["world_hash"]
            )
    print("COPIED_TREE_ROOTS_OK")


if __name__ == "__main__":
    test_checkout_roots()
    test_copied_tree_has_no_checkout_above_it()
    print("SRC_LAYOUT_OK")

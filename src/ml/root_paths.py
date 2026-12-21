"""Locate the checkout and shipped tree without counting directory levels.

Source, installed and frozen layouts put ml/ at different depths. Callers ask
for the checkout root (drop-in plugins, run logs) or the tree that holds the
shipped modules and inputs (world.json, configs); both are found by walking up
from this file rather than by counting parents.
"""

import os


def repo_root():
    """Directory that owns the project: pyproject.toml in a checkout.

    An installed wheel or a frozen bundle has no pyproject.toml above ml/,
    so fall back to the directory that holds the package itself.
    """
    here = os.path.abspath(__file__)
    directory = os.path.dirname(here)
    while True:
        if os.path.isfile(os.path.join(directory, "pyproject.toml")):
            return directory
        parent = os.path.dirname(directory)
        if parent == directory:
            break
        directory = parent
    return os.path.dirname(os.path.dirname(here))


def asset_root():
    """Directory holding server.py, world.json, server_config.json and ml/."""
    root = repo_root()
    src = os.path.join(root, "src")
    return src if os.path.isfile(os.path.join(src, "server.py")) else root


def data_dir():
    """Where mutable runtime files live: TEXTMMO_DATA_DIR or the cwd.

    Never the installed package: a wheel in site-packages is read-only and a
    pip upgrade deletes what a trainer wrote there (#1614, #1866, #1932).
    """
    return os.path.abspath(os.environ.get("TEXTMMO_DATA_DIR") or os.getcwd())


def plugin_dir():
    """Where drop-in plugins live.

    A source checkout keeps plugins/ beside the code. An installed or frozen
    tree has none (the wheel's copy lives inside site-packages and vanishes on
    upgrade), so it uses a writable directory under data_dir() (#2106).
    """
    root = repo_root()
    here = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
    # A pyproject above the package is not enough: a venv or a temp dir inside
    # a checkout would resolve to that checkout's plugins. Only this very
    # package being the checkout's src/ml means the checkout owns the code.
    if here == os.path.realpath(os.path.join(root, "src", "ml")):
        return os.path.join(root, "plugins")
    # An image can ship plugins beside the asset tree without a pyproject
    # (the Dockerfile copies plugins/ to src/plugins), so the checkout test
    # above misses it and the shipped tree would go unused (#2310).
    shipped = os.path.join(asset_root(), "plugins")
    if os.path.isdir(shipped):
        return shipped
    return os.path.join(data_dir(), "plugins")

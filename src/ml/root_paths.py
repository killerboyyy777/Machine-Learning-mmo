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

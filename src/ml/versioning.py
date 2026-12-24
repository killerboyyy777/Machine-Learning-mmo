"""Checkpoint provenance helper, shared by all agents (#53).

Reproducibility metadata embedded on every save: git SHA, config hash
(live server_config.json + ml_config.json when the server exported them,
else the shipped templates), canonical world.json hash,
obs/action dims, timestamp. The world hash is a separate field so old
checkpoints keep their config hash and are treated as world-compatible.
Stdlib only and torch-free on purpose -- both ml_client (linear) and
torch_agents.dqn_agent import this, so it must load anywhere.
Best effort throughout: "unknown"/"missing" markers, never crashes.
"""

import hashlib
import json
import math
import os
import subprocess
import time

# The checkpoint schema version, separate from the provenance dict. Payloads
# without it are format 1. The 1.x line reads 1 and refuses anything newer;
# a schema change is a 2.0 change (#1493).
CHECKPOINT_FORMAT_VERSION = 1

try:
    from .root_paths import asset_root
except ImportError:  # flat import from trainers
    from root_paths import asset_root


def _data_paths(root=None):
    """The config files this process actually loaded, base first.

    The running server exports its own paths (a --config overlay and a
    wheel's data-dir copies are invisible from the package tree), and its
    children inherit them. Under an overlay the base file is exported too,
    because the process runs with its values as well (#2282). Without them,
    fall back to the shipped files.
    """
    root = root or asset_root()
    server_path = os.environ.get("TEXTMMO_SERVER_CONFIG") or os.path.join(
        root, "server_config.json"
    )
    ml_path = os.environ.get("TEXTMMO_ML_CONFIG") or os.path.join(
        root, "ml", "ml_config.json"
    )
    world_path = os.path.join(root, "world.json")
    base_path = os.environ.get("TEXTMMO_SERVER_CONFIG_BASE")
    if base_path:
        return (base_path, server_path, ml_path, world_path)
    return (server_path, ml_path, world_path)


def _world_hash(path):
    """Hash canonical world content, ignoring key order and whitespace."""
    h = hashlib.sha256()
    try:
        with open(path, encoding="utf-8") as f:
            world = json.load(f)
    except (OSError, ValueError):
        h.update(b"missing:world.json")
    else:
        h.update(
            json.dumps(
                world, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode("utf-8")
        )
    return h.hexdigest()[:16]


_GIT_SHA = {}


def _git_sha(root):
    """HEAD of the checkout at root, memoized per root.

    A training process runs the revision it started on, and the subprocess
    costs tens of milliseconds on Windows, paid on every checkpoint save and
    load. A failed lookup is not cached, so a later call can still succeed.
    """
    key = os.path.normcase(root)
    cached = _GIT_SHA.get(key)
    if cached is not None:
        return cached
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        print(f"checkpoint_version: git lookup failed ({e}); using 'unknown'")
        return "unknown"
    # An unborn HEAD exits nonzero but still prints "HEAD", so a non-empty
    # stdout alone is not a revision.
    sha = out.stdout.strip()
    if out.returncode != 0 or not sha:
        return "unknown"
    _GIT_SHA[key] = sha
    return sha


def checkpoint_version(obs_size, n_actions, root=None):
    root = os.path.abspath(root or asset_root())
    sha = _git_sha(root)
    paths = _data_paths(root)
    world_path = paths[-1]
    h = hashlib.sha256()
    for p in paths[:-1]:
        try:
            with open(p, "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(f"missing:{os.path.basename(p)}".encode())
    return {
        "git_sha": sha,
        "config_hash": h.hexdigest()[:16],
        "world_hash": _world_hash(world_path),
        "obs_size": obs_size,
        "n_actions": n_actions,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def version_notes(saved, obs_size, n_actions, root=None):
    """Human-readable drift notes between a saved version dict and the
    live build (git, config, world). Dims are deliberately absent: both
    loaders enforce them structurally before this is ever called, so a
    dims note could never print. Checkpoints saved before world_hash
    existed carry no field and are assumed compatible; config_hash is
    unchanged so their older provenance stays comparable. A non-dict
    version (foreign or hand-edited checkpoint) has no comparable
    fields, so it produces no notes instead of crashing."""
    if not isinstance(saved, dict) or not saved:
        return []
    cur = checkpoint_version(obs_size, n_actions, root=root)
    notes = []
    saved_git = saved.get("git_sha")
    if not isinstance(saved_git, str) or saved_git != cur["git_sha"]:
        notes.append(f"git {str(saved_git)[:8]} vs current {cur['git_sha'][:8]}")
    saved_config = saved.get("config_hash")
    if not isinstance(saved_config, str) or saved_config != cur["config_hash"]:
        notes.append("config differs")
    saved_world = saved.get("world_hash")
    if saved_world is not None:
        # Field values are as untrusted as the version itself.
        if not isinstance(saved_world, str):
            saved_world = str(saved_world)
        if saved_world and saved_world != cur["world_hash"]:
            notes.append("world differs")
    return notes


_SCHEDULE_FIELDS = (
    ("epsilon_start", "epsilon start"),
    ("epsilon_end", "epsilon end"),
    ("epsilon_decay_steps", "epsilon decay steps"),
)


def _schedule_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def epsilon_schedule_notes(saved, current):
    """Drift notes between a checkpoint's epsilon schedule and the live run.

    Checkpoints saved before schedule provenance carried only the scalar
    epsilon, so they resume at that fixed rate; the note names it. A missing
    or unusable field is reported rather than treated as a match.
    """
    if not isinstance(current, dict) or not current:
        return []
    saved = saved if isinstance(saved, dict) else {}
    values = {key: _schedule_number(saved.get(key)) for key, _ in _SCHEDULE_FIELDS}
    if all(value is None for value in values.values()):
        scalar = _schedule_number(saved.get("epsilon"))
        if scalar is not None:
            return [f"epsilon schedule absent; using stored epsilon={scalar:.3f}"]
        return ["epsilon schedule absent"]
    notes = []
    for key, label in _SCHEDULE_FIELDS:
        old = values[key]
        new = _schedule_number(current.get(key))
        if old is not None and new is not None and old == new:
            continue
        notes.append(f"{label} {old!r} vs {new!r}")
    return notes

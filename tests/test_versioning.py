"""Checkpoint provenance includes canonical world data (#994).

Run from the repo root: python tests/test_versioning.py
A fixture tree keeps the test away from the checkout's own config files.
"""

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

from ml import versioning  # noqa: E402


def _fixture(tmp):
    root = os.path.join(tmp, "repo")
    os.makedirs(os.path.join(root, "ml"))
    world_path = os.path.join(root, "world.json")
    with open(os.path.join(root, "server_config.json"), "w") as fh:
        json.dump({"XP_BASE": 1}, fh)
    with open(os.path.join(root, "ml", "ml_config.json"), "w") as fh:
        json.dump({"gamma": 0.99}, fh)
    with open(world_path, "w") as fh:
        json.dump(
            {
                "rooms": {"town_square": {"npcs": [{"id": "guard", "hp": 10}]}},
                "recipes": {"bread": {"inputs": {"wheat": 2}}},
            },
            fh,
        )
    return root, world_path


def _edit_world(path):
    with open(path) as fh:
        world = json.load(fh)
    world["rooms"]["town_square"]["npcs"][0]["hp"] = 11
    with open(path, "w") as fh:
        json.dump(world, fh)


def test_world_change_is_reported():
    with tempfile.TemporaryDirectory() as tmp:
        root, world_path = _fixture(tmp)
        first = versioning.checkpoint_version(4, 2, root=root)
        assert len(first["config_hash"]) == 16 and len(first["world_hash"]) == 16
        _edit_world(world_path)
        second = versioning.checkpoint_version(4, 2, root=root)
        assert second["world_hash"] != first["world_hash"]
        assert second["config_hash"] == first["config_hash"]
        assert versioning.version_notes(first, 4, 2, root=root) == ["world differs"]
        # Control: the same world produces no drift note and a stable hash.
        assert versioning.version_notes(second, 4, 2, root=root) == []
        assert versioning.checkpoint_version(4, 2, root=root)["world_hash"] == (
            second["world_hash"]
        )
    print("WORLD_DRIFT_OK")


def test_world_hash_is_canonical():
    with tempfile.TemporaryDirectory() as tmp:
        root, world_path = _fixture(tmp)
        first = versioning.checkpoint_version(4, 2, root=root)
        with open(world_path) as fh:
            world = json.load(fh)
        with open(world_path, "w") as fh:
            fh.write(
                json.dumps(
                    {"recipes": world["recipes"], "rooms": world["rooms"]}, indent=4
                )
            )
        assert versioning.checkpoint_version(4, 2, root=root)["world_hash"] == (
            first["world_hash"]
        )
        assert versioning.version_notes(first, 4, 2, root=root) == []
    print("WORLD_CANONICAL_OK")


def test_missing_world_and_legacy_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        root, world_path = _fixture(tmp)
        present = versioning.checkpoint_version(4, 2, root=root)
        os.remove(world_path)
        missing = versioning.checkpoint_version(4, 2, root=root)
        assert missing["world_hash"] != present["world_hash"]
        assert missing["config_hash"] == present["config_hash"]
        # Pre-world_hash checkpoints have no field; they must not be flagged
        # as drift merely because the field was added.
        legacy = {
            "git_sha": missing["git_sha"],
            "config_hash": missing["config_hash"],
        }
        notes = versioning.version_notes(legacy, 4, 2, root=root)
        assert notes == [], notes
        # Current checkpoints do report the missing-world drift.
        assert "world differs" in versioning.version_notes(present, 4, 2, root=root)
    print("WORLD_LEGACY_OK")


def test_git_sha_uses_root_not_cwd():
    with tempfile.TemporaryDirectory() as tmp:
        root, _ = _fixture(tmp)
        env = dict(
            os.environ,
            GIT_AUTHOR_NAME="Probe",
            GIT_AUTHOR_EMAIL="probe@example.com",
            GIT_COMMITTER_NAME="Probe",
            GIT_COMMITTER_EMAIL="probe@example.com",
        )
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(
            ["git", "commit", "--allow-empty", "-qm", "fixture"],
            cwd=root,
            check=True,
            env=env,
        )
        expected = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        elsewhere = os.path.join(tmp, "elsewhere")
        os.makedirs(elsewhere)
        old_cwd = os.getcwd()
        try:
            os.chdir(elsewhere)
            got = versioning.checkpoint_version(4, 2, root=root)["git_sha"]
        finally:
            os.chdir(old_cwd)
        assert got == expected, (got, expected)
    print("GIT_ROOT_OK")


def test_linear_agent_passes_root():
    from ml import ml_client

    root = os.path.dirname(os.path.dirname(os.path.abspath(ml_client.__file__)))
    seen = {}

    def spy(obs_size, n_actions, root=None):
        seen["root"] = root
        return {"git_sha": "probe", "config_hash": "0" * 16, "saved_at": "now"}

    real = ml_client.checkpoint_version
    ml_client.checkpoint_version = spy
    try:
        with tempfile.TemporaryDirectory() as tmp:
            ml_client.LinearQAgent(3, 2).save(os.path.join(tmp, "linear.json"))
    finally:
        ml_client.checkpoint_version = real
    assert seen.get("root") == root, (seen, root)
    print("LINEAR_ROOT_OK")


def test_live_config_paths_are_hashed():
    # The server exports the config files it loaded (a --config overlay or a
    # wheel's data-dir copies); checkpoint provenance must hash those, not the
    # shipped template.
    with tempfile.TemporaryDirectory() as tmp:
        root, _ = _fixture(tmp)
        template = versioning.checkpoint_version(4, 2, root=root)["config_hash"]
        live_server = os.path.join(tmp, "live_server_config.json")
        with open(live_server, "w") as fh:
            json.dump({"XP_BASE": 2}, fh)
        live_ml = os.path.join(tmp, "live_ml_config.json")
        with open(live_ml, "w") as fh:
            json.dump({"gamma": 0.5}, fh)
        saved = {
            name: os.environ.get(name)
            for name in ("TEXTMMO_SERVER_CONFIG", "TEXTMMO_ML_CONFIG")
        }
        try:
            os.environ["TEXTMMO_SERVER_CONFIG"] = live_server
            server_only = versioning.checkpoint_version(4, 2, root=root)["config_hash"]
            assert server_only != template
            os.environ["TEXTMMO_ML_CONFIG"] = live_ml
            both = versioning.checkpoint_version(4, 2, root=root)["config_hash"]
            assert both != server_only, "the ml config path was ignored"
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
    print("LIVE_CONFIG_HASH_OK")


def test_config_base_is_hashed_under_overlay():
    # A --config overlay runs with the base file's values too, so editing the
    # base must move config_hash (#2282).
    with tempfile.TemporaryDirectory() as tmp:
        root, _ = _fixture(tmp)
        base = os.path.join(tmp, "base_server_config.json")
        overlay = os.path.join(tmp, "overlay_server_config.json")
        with open(base, "w") as fh:
            json.dump({"XP_BASE": 1}, fh)
        with open(overlay, "w") as fh:
            json.dump({"XP_BASE": 2}, fh)
        names = (
            "TEXTMMO_SERVER_CONFIG",
            "TEXTMMO_SERVER_CONFIG_BASE",
            "TEXTMMO_ML_CONFIG",
        )
        saved = {name: os.environ.get(name) for name in names}
        try:
            os.environ["TEXTMMO_SERVER_CONFIG"] = overlay
            os.environ.pop("TEXTMMO_SERVER_CONFIG_BASE", None)
            overlay_only = versioning.checkpoint_version(4, 2, root=root)["config_hash"]
            os.environ["TEXTMMO_SERVER_CONFIG_BASE"] = base
            layered = versioning.checkpoint_version(4, 2, root=root)["config_hash"]
            assert layered != overlay_only, "the base file was not hashed"
            with open(base, "w") as fh:
                json.dump({"XP_BASE": 3}, fh)
            edited = versioning.checkpoint_version(4, 2, root=root)["config_hash"]
            assert edited != layered, "editing the base file did not move config_hash"
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
    print("CONFIG_BASE_HASH_OK")


def test_epsilon_schedule_notes():
    current = {
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay_steps": 2000,
    }
    assert versioning.epsilon_schedule_notes(current, current) == []
    drift = versioning.epsilon_schedule_notes(
        dict(current, epsilon_decay_steps=50000), current
    )
    assert any("50000" in note and "2000" in note for note in drift), drift
    legacy = versioning.epsilon_schedule_notes({"epsilon": 0.962}, current)
    assert len(legacy) == 1 and "schedule" in legacy[0], legacy
    assert "0.962" in legacy[0], legacy
    print("EPSILON_SCHEDULE_NOTES_OK")


def test_non_dict_version_has_no_notes():
    # #1397: a foreign or hand-edited version field must not crash the notes.
    for saved in ({}, "v1", ["v1"], 7):
        assert versioning.version_notes(saved, 4, 2) == [], saved
    print("NON_DICT_VERSION_OK")


if __name__ == "__main__":
    test_world_change_is_reported()
    test_world_hash_is_canonical()
    test_missing_world_and_legacy_checkpoint()
    test_git_sha_uses_root_not_cwd()
    test_linear_agent_passes_root()
    test_live_config_paths_are_hashed()
    test_config_base_is_hashed_under_overlay()
    test_epsilon_schedule_notes()
    test_non_dict_version_has_no_notes()
    print("ALL_VERSIONING_OK")

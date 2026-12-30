"""Single named-knob config standard (#315).

Run from the repo root:  python tests/test_config_standard.py

One Knob record is the contract for both config files. The loaders, the file
writer and the editor read it, so a knob cannot be spelled one way in the
schema and another in the file. The hash check lives here because
config_hash hashes the raw config bytes into every checkpoint.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import config_schema  # noqa: E402
import config_write  # noqa: E402
from ml import versioning  # noqa: E402


def test_registry():
    declared = {}
    for file_id, meta in config_schema.FILES.items():
        for section, keys in meta["schema"].items():
            for key, spec in keys.items():
                declared[(file_id, section, key)] = spec
    assert len(config_schema.KNOBS) == len(declared), "duplicate knob name"
    for (file_id, section, key), spec in declared.items():
        entry = config_schema.KNOBS[key]
        assert (entry.file_id, entry.section, entry.spec) == (
            file_id,
            section,
            spec,
        ), key
        assert config_schema.field_spec(file_id, section, key) is spec
        assert config_schema.knob(file_id, section, key) is entry
        assert config_schema.knob_by_name(file_id, key) is entry
    assert config_schema.knob("ml", "reward_shaping", "TAX_RATE") is None
    assert config_schema.knob_by_name("ml", "TAX_RATE") is None
    for file_id, meta in config_schema.FILES.items():
        assert config_schema.sections(file_id) == [
            (section, list(keys)) for section, keys in meta["schema"].items()
        ]
    print("KNOB_REGISTRY_OK")


def test_server_does_not_import_ml():
    probe = (
        "import sys; sys.path.insert(0, " + repr(str(SRC)) + "); import server; "
        "print(int('ml.ml_env' in sys.modules or 'ml_env' in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, cwd=ROOT
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "0", out.stdout
    print("SERVER_ML_SEPARATION_OK")


def test_knob_coerce_keeps_type():
    pct = config_schema.knob("server", "scoring", "DEATH_ITEM_DROP_PCT")
    value, error = pct.validate("25")
    assert error is None, error
    assert pct.coerce(value, 100) == 25 and isinstance(pct.coerce(value, 100), int)
    # The global is an int and the loader truncates, so a fraction must be
    # refused here instead of being written and silently read back as 25 (#1389).
    for name in ("DEATH_GOLD_DROP_PCT", "DEATH_GOLD_LOST_PCT", "DEATH_ITEM_DROP_PCT"):
        entry = config_schema.knob("server", "scoring", name)
        assert entry.spec["type"] == "int", name
        value, error = entry.validate("25.5")
        assert value is None and "whole number" in error, (name, value, error)
    thresholds = config_schema.knob("ml", "curriculum", "CURRICULUM_THRESHOLDS")
    value, error = thresholds.validate("[0, 5, 15, 30]")
    assert error is None, error
    assert thresholds.coerce(value, (0, 10, 30, 60)) == (0, 5, 15, 30)
    print("KNOB_COERCE_OK")


def test_noop_save_keeps_bytes_and_hash():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "ml").mkdir()
        server_path = root / "server_config.json"
        ml_path = root / "ml" / "ml_config.json"
        shutil.copyfile(SRC / "server_config.json", server_path)
        shutil.copyfile(SRC / "ml" / "ml_config.json", ml_path)
        (root / "world.json").write_text("{}\n", encoding="utf-8")

        before = (server_path.read_bytes(), ml_path.read_bytes())
        before_hash = versioning.checkpoint_version(4, 2, root=str(root))["config_hash"]

        ok, note, changed = config_write.write_edits(
            str(server_path),
            "server",
            {"economy": {"TAX_RATE": 0.1, "INVENTORY_CAP": 24}},
        )
        assert ok and note == "no changes" and changed == [], (ok, note, changed)
        ok, note, changed = config_write.write_edits(
            str(ml_path),
            "ml",
            {
                "reward_shaping": {
                    "SOCIAL_PER_ALLY": 0.05,
                    "FORMATION_BONUS": 0.5,
                },
                "curriculum": {"CURRICULUM_THRESHOLDS": [0, 10, 30, 60]},
            },
        )
        assert ok and note == "no changes" and changed == [], (ok, note, changed)
        assert (server_path.read_bytes(), ml_path.read_bytes()) == before
        assert (
            versioning.checkpoint_version(4, 2, root=str(root))["config_hash"]
            == before_hash
        ), "a no-op save moved the config hash"
        print("NOOP_SAVE_HASH_STABLE_OK")

        ok, note, changed = config_write.write_edits(
            str(server_path), "server", {"economy": {"TAX_RATE": None}}
        )
        assert ok and changed == ["economy.TAX_RATE"], (ok, note, changed)
        assert "TAX_RATE" not in json.loads(server_path.read_text())["economy"]
        assert (
            versioning.checkpoint_version(4, 2, root=str(root))["config_hash"]
            != before_hash
        ), "deleting an override did not change the file"
        ok, note, changed = config_write.write_edits(
            str(server_path), "server", {"economy": {"TAX_RATE": None}}
        )
        assert ok and note == "no changes" and changed == [], (ok, note, changed)
        ok, note, changed = config_write.write_edits(
            str(server_path), "server", {"economy": {"TAX_RATE": 0.1}}
        )
        assert ok and changed == ["economy.TAX_RATE"], (ok, note, changed)
        assert json.loads(server_path.read_text())["economy"]["TAX_RATE"] == 0.1
        print("OVERRIDE_DELETE_AND_RESTORE_OK")


def test_writer_refuses_non_object_root():
    """#1695: a valid JSON root that is not an object is an error, not a crash."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "server_config.json"
        for root in ("[]", "5", '"text"'):
            path.write_text(root, encoding="utf-8")
            ok, note, changed = config_write.write_edits(
                str(path), "server", {"economy": {"TAX_RATE": 0.1}}
            )
            assert not ok and changed == [], (root, ok, note, changed)
            assert note == "server_config.json: top-level value must be an object", (
                root,
                note,
            )
            assert path.read_text(encoding="utf-8") == root, "file was rewritten"
    print("WRITER_ROOT_OBJECT_OK")


def test_migration_is_byte_stable_and_once():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "ml").mkdir()
        server_path = root / "server_config.json"
        ml_path = root / "ml" / "ml_config.json"
        server_path.write_text(
            '{\n  "_comment": "v0",\n\n  "economy": {\n    "TAX_RATE": 0.10\n  }\n}\n',
            encoding="utf-8",
        )
        ml_path.write_text(
            '{\n  "reward_shaping": {"SOCIAL_PER_ALLY": 0.05}\n}\n', encoding="utf-8"
        )
        original_server = server_path.read_bytes()
        original_ml = ml_path.read_bytes()

        state, message = config_write.migrate_file(str(server_path), "server")
        assert state == "migrated", (state, message)
        assert (root / "server_config.json.v0").read_bytes() == original_server
        assert b'"TAX_RATE": 0.10' in server_path.read_bytes(), "bytes respelled"
        migrated = server_path.read_bytes()
        state, message = config_write.migrate_file(str(server_path), "server")
        assert state == "current" and server_path.read_bytes() == migrated

        state, message = config_write.migrate_file(str(ml_path), "ml")
        assert state == "migrated", (state, message)
        assert (root / "ml" / "ml_config.json.v0").read_bytes() == original_ml
        migrated_ml = ml_path.read_bytes()
        state, message = config_write.migrate_file(str(ml_path), "ml")
        assert state == "current" and ml_path.read_bytes() == migrated_ml
        assert json.loads(migrated_ml)["version"] == 1

        # The editor round-trips the envelope: a no-op save keeps every byte,
        # and a real edit leaves the version line alone.
        ok, note, changed = config_write.write_edits(
            str(server_path), "server", {"economy": {"TAX_RATE": 0.1}}
        )
        assert ok and note == "no changes" and changed == [], (ok, note, changed)
        assert server_path.read_bytes() == migrated
        ok, note, changed = config_write.write_edits(
            str(server_path), "server", {"economy": {"TAX_RATE": 0.2}}
        )
        assert ok and changed == ["economy.TAX_RATE"], (ok, note, changed)
        assert json.loads(server_path.read_text())["version"] == 1
        assert b'"version": 1' in server_path.read_bytes()

        # An explicit "version": 0 is the same v0 shape, rewritten in place:
        # exactly one version line and a second run that writes nothing.
        zero_path = root / "zero.json"
        zero_path.write_text(
            '{\n  "version": 0,\n  "economy": {"TAX_RATE": 0.1}\n}\n',
            encoding="utf-8",
        )
        state, message = config_write.migrate_file(str(zero_path), "server")
        assert state == "migrated", (state, message)
        assert zero_path.read_text().count('"version"') == 1, zero_path.read_text()
        assert json.loads(zero_path.read_text())["version"] == 1
        migrated_zero = zero_path.read_bytes()
        state, message = config_write.migrate_file(str(zero_path), "server")
        assert state == "current" and zero_path.read_bytes() == migrated_zero

        # A sibling root entry sharing the version line is not dropped (#1529).
        shared_path = root / "shared.json"
        shared_path.write_text(
            '{\n  "version": 0, "metrics_note": true\n}\n', encoding="utf-8"
        )
        state, message = config_write.migrate_file(str(shared_path), "server")
        assert state == "migrated", (state, message)
        migrated_shared = json.loads(shared_path.read_text())
        assert migrated_shared == {"version": 1, "metrics_note": True}, migrated_shared

        # Version types the loader refuses are not reported as current.
        for bad in ("true", "1.0"):
            bad_path = root / "bad.json"
            bad_path.write_text('{"version": %s}' % bad, encoding="utf-8")
            state, message = config_write.migrate_file(str(bad_path), "server")
            assert state == "error", (bad, state, message)
    print("MIGRATION_BYTE_STABLE_OK")


def test_writer_handles_multiline_values():
    """#2113: a multi-line value is one span, edited or deleted whole."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "server_config.json"
        path.write_text(
            '{\n  "version": 1,\n  "economy": {\n    "TAX_RATE": 0.1,\n'
            '    "BANK_INTEREST_RATES": [\n      2.0,\n      1.0\n    ],\n'
            '    "INVENTORY_CAP": 24\n  }\n}\n',
            encoding="utf-8",
        )
        ok, note, changed = config_write.write_edits(
            str(path), "server", {"economy": {"BANK_INTEREST_RATES": [1.0, 0.5]}}
        )
        assert ok and changed == ["economy.BANK_INTEREST_RATES"], (ok, note, changed)
        data = json.loads(path.read_text())
        assert data["economy"]["BANK_INTEREST_RATES"] == [1.0, 0.5]
        assert data["economy"]["INVENTORY_CAP"] == 24
        ok, note, changed = config_write.write_edits(
            str(path), "server", {"economy": {"BANK_INTEREST_RATES": None}}
        )
        assert ok and changed == ["economy.BANK_INTEREST_RATES"], (ok, note, changed)
        assert "BANK_INTEREST_RATES" not in json.loads(path.read_text())["economy"]
        # A compact section is refused with a clear contract, not a parse error.
        path.write_text(
            '{"version": 1, "economy": {"TAX_RATE": 0.1}}', encoding="utf-8"
        )
        ok, note, changed = config_write.write_edits(
            str(path), "server", {"economy": {"TAX_RATE": 0.2}}
        )
        assert not ok and changed == [], (ok, note)
        assert "multi-line object" in note, note
        # A parse that overflows the stack is a refused file, not a
        # RecursionError out of the dashboard POST (#2105).
        real_loads = config_write.json.loads
        config_write.json.loads = lambda *a, **k: (_ for _ in ()).throw(
            RecursionError("deep")
        )
        try:
            ok, note, changed = config_write.write_edits(
                str(path), "server", {"economy": {"TAX_RATE": 0.2}}
            )
            assert not ok and changed == [], (ok, note)
            assert "not valid JSON" in note, note
            state, message = config_write.migrate_file(str(path), "server")
            assert state == "error" and "not valid JSON" in message, (state, message)
        finally:
            config_write.json.loads = real_loads
    print("WRITER_MULTILINE_VALUE_OK")


def test_writer_reports_temp_failure():
    """#2159: a failed temp file is an error tuple, not an escaping OSError."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "server_config.json"
        path.write_text(
            '{\n  "version": 1,\n  "economy": {\n    "TAX_RATE": 0.1\n  }\n}\n',
            encoding="utf-8",
        )
        real = config_write.tempfile.mkstemp

        def boom(*args, **kwargs):
            raise PermissionError(13, "Permission denied")

        config_write.tempfile.mkstemp = boom
        try:
            ok, note, changed = config_write.write_edits(
                str(path), "server", {"economy": {"TAX_RATE": 0.2}}
            )
            assert not ok and changed == [], (ok, note, changed)
            assert "could not write server_config.json" in note, note
            v0_path = Path(tmp) / "v0.json"
            v0_path.write_text('{"economy": {}}\n', encoding="utf-8")
            state, message = config_write.migrate_file(str(v0_path), "server")
            assert state == "error" and "could not write" in message, (state, message)
        finally:
            config_write.tempfile.mkstemp = real
    print("WRITER_TEMP_FAILURE_OK")


def test_migrate_config_cli():
    # The CLI always migrates the checkout's ML config too (it is not
    # redirectable), so pin that it is already versioned before running.
    assert json.loads((SRC / "ml" / "ml_config.json").read_text())["version"] == 1
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        server_path = root / "overlay.json"
        mode_path = root / "modes.json"
        server_path.write_text(
            '{\n  "economy": {"TAX_RATE": 0.1}\n}\n', encoding="utf-8"
        )
        mode_path.write_text('{"arena": {"kill_points": 7}}', encoding="utf-8")
        command = [
            sys.executable,
            str(SRC / "server.py"),
            "--migrate-config",
            "--config",
            str(server_path),
            "--mode-config",
            str(mode_path),
        ]
        out = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
        assert out.returncode == 0, (out.returncode, out.stdout, out.stderr)
        # The overlay's own name, not the schema's default label (#2085).
        assert "overlay.json: added version 1" in out.stdout, out.stdout
        assert "server_config.json: added" not in out.stdout, out.stdout
        assert json.loads(server_path.read_text())["version"] == 1
        assert json.loads(mode_path.read_text())["version"] == 1
        again = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
        assert again.returncode == 0, (again.returncode, again.stdout, again.stderr)
        assert "already version 1" in again.stdout, again.stdout
    print("MIGRATE_CLI_OK")


def test_shipped_files_declare_version():
    for path in (SRC / "server_config.json", SRC / "ml" / "ml_config.json"):
        assert json.loads(path.read_text())["version"] == 1, path
    print("SHIPPED_VERSION_OK")


def test_loaders_apply_named_knobs():
    import server as srv
    import ml.ml_env as ml_env

    server_keys = ("TAX_RATE", "DEATH_ITEM_DROP_PCT", "BANK_INTEREST_RATES")
    saved_server = {key: getattr(srv, key) for key in server_keys}
    ml_keys = ("SOCIAL_PER_ALLY", "CURRICULUM_THRESHOLDS")
    saved_ml = {key: getattr(ml_env, key) for key in ml_keys}
    old_server_path, old_ml_path = srv.CONFIG_FILE, ml_env._ML_CONFIG_FILE
    try:
        with tempfile.TemporaryDirectory() as tmp:
            server_path = Path(tmp) / "server_config.json"
            server_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "economy": {
                            "TAX_RATE": 0.3,
                            "BANK_INTEREST_RATES": [2.0, 1.0],
                        },
                        "scoring": {"DEATH_ITEM_DROP_PCT": 25},
                    }
                ),
                encoding="utf-8",
            )
            srv.CONFIG_FILE = str(server_path)
            srv._apply_config()
            assert srv.TAX_RATE == 0.3
            assert srv.DEATH_ITEM_DROP_PCT == 25 and isinstance(
                srv.DEATH_ITEM_DROP_PCT, int
            )
            assert srv.BANK_INTEREST_RATES == [2.0, 1.0]

            ml_path = Path(tmp) / "ml_config.json"
            ml_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "reward_shaping": {"SOCIAL_PER_ALLY": 0.2},
                        "curriculum": {"CURRICULUM_THRESHOLDS": [0, 5, 15, 30]},
                    }
                ),
                encoding="utf-8",
            )
            ml_env._ML_CONFIG_FILE = str(ml_path)
            ml_env._apply_ml_config()
            assert ml_env.SOCIAL_PER_ALLY == 0.2
            assert ml_env.CURRICULUM_THRESHOLDS == (0, 5, 15, 30)
    finally:
        srv.CONFIG_FILE, ml_env._ML_CONFIG_FILE = old_server_path, old_ml_path
        for key, value in saved_server.items():
            setattr(srv, key, value)
        for key, value in saved_ml.items():
            setattr(ml_env, key, value)
    print("LOADERS_ONE_STANDARD_OK")


def test_config_writes_fsync_before_replace():
    calls = []
    real_fsync = config_write.os.fsync
    real_replace = config_write.os.replace

    def spy_fsync(fd):
        calls.append("fsync")
        return real_fsync(fd)

    def spy_replace(src, dst):
        calls.append("replace")
        return real_replace(src, dst)

    config_write.os.fsync = spy_fsync
    config_write.os.replace = spy_replace
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "server_config.json"
            path.write_text(
                '{\n  "version": 1,\n  "economy": {\n    "TAX_RATE": 0.1\n  }\n}\n',
                encoding="utf-8",
            )
            ok, note, changed = config_write.write_edits(
                str(path), "server", {"economy": {"TAX_RATE": 0.2}}
            )
            assert ok and changed == ["economy.TAX_RATE"], (ok, note, changed)
            assert calls == ["fsync", "replace"], calls
            calls.clear()
            v0_path = Path(tmp) / "v0.json"
            v0_path.write_text(
                '{\n  "economy": {\n    "TAX_RATE": 0.1\n  }\n}\n',
                encoding="utf-8",
            )
            state, message = config_write.migrate_file(str(v0_path), "server")
            assert state == "migrated", (state, message)
            assert "fsync" in calls and calls.index("fsync") < calls.index(
                "replace"
            ), calls
    finally:
        config_write.os.fsync = real_fsync
        config_write.os.replace = real_replace
    print("CONFIG_WRITE_FSYNC_OK")


def test_writer_refuses_future_version():
    """#2388: an older build never rewrites a file from a newer one."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "server_config.json"
        data = json.loads((SRC / "server_config.json").read_text(encoding="utf-8"))
        data["version"] = config_schema.CONFIG_VERSION + 1
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        before = path.read_bytes()
        ok, note, changed = config_write.write_edits(
            str(path), "server", {"limits": {"MAX_PLAYERS_PER_ROOM": 13}}
        )
        assert not ok and changed == [], (ok, note, changed)
        assert "not supported" in note and "version" in note, note
        assert path.read_bytes() == before, "future config was rewritten"
        # A non-integer marker is refused the same way.
        path.write_text('{\n  "version": true,\n  "economy": {}\n}\n', encoding="utf-8")
        before = path.read_bytes()
        ok, note, changed = config_write.write_edits(
            str(path), "server", {"economy": {"TAX_RATE": 0.2}}
        )
        assert not ok and changed == [] and "version" in note, (ok, note, changed)
        assert path.read_bytes() == before, "bool-version config was rewritten"
    print("WRITER_FUTURE_VERSION_OK")


def test_config_rewrites_preserve_mode():
    if os.name == "nt":
        print("CONFIG_MODE_PRESERVE_SKIPPED_WINDOWS")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "server_config.json"
        path.write_text(
            '{\n  "version": 1,\n  "economy": {\n    "TAX_RATE": 0.1\n  }\n}\n',
            encoding="utf-8",
        )
        os.chmod(path, 0o664)
        ok, note, changed = config_write.write_edits(
            str(path), "server", {"economy": {"TAX_RATE": 0.2}}
        )
        assert ok and changed == ["economy.TAX_RATE"], (ok, note, changed)
        assert stat.S_IMODE(path.stat().st_mode) == 0o664
        v0_path = Path(tmp) / "v0.json"
        v0_path.write_text(
            '{\n  "economy": {\n    "TAX_RATE": 0.1\n  }\n}\n',
            encoding="utf-8",
        )
        os.chmod(v0_path, 0o664)
        state, message = config_write.migrate_file(str(v0_path), "server")
        assert state == "migrated", (state, message)
        assert stat.S_IMODE(v0_path.stat().st_mode) == 0o664
    print("CONFIG_MODE_PRESERVE_OK")


def test_config_temp_sweep_keeps_fresh_files():
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp) / ".config-old.tmp"
        fresh = Path(tmp) / ".config-fresh.tmp"
        other = Path(tmp) / "keep.txt"
        for path in (old, fresh, other):
            path.write_text("x", encoding="utf-8")
        os.utime(old, (1000.0, 1000.0))
        config_write._sweep_config_temps(tmp)
        assert not old.exists(), "an hour-old temp should be swept"
        assert fresh.exists(), "a fresh temp may belong to a live writer"
        assert other.exists(), "unrelated files stay"
    print("CONFIG_TEMP_SWEEP_OK")


if __name__ == "__main__":
    test_registry()
    test_server_does_not_import_ml()
    test_knob_coerce_keeps_type()
    test_noop_save_keeps_bytes_and_hash()
    test_writer_refuses_non_object_root()
    test_writer_handles_multiline_values()
    test_writer_reports_temp_failure()
    test_migration_is_byte_stable_and_once()
    test_writer_refuses_future_version()
    test_config_writes_fsync_before_replace()
    test_config_rewrites_preserve_mode()
    test_config_temp_sweep_keeps_fresh_files()
    test_migrate_config_cli()
    test_shipped_files_declare_version()
    test_loaders_apply_named_knobs()
    print("ALL_CONFIG_STANDARD_OK")

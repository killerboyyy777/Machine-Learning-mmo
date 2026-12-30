"""Named mode selector and run isolation (issue #66).

Run from the repo root:  python tests/test_mode_selector.py

The seam already had passthrough hooks, a per-player mode and a session
ledger. This pins the shipped selector that turns a config value or a CLI
flag into a mode instance, and checks that choosing none stays inert and
that mode config cannot cross between modes or runs.
"""

import json
import os
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

import server as srv
import ml.modes as modes
from ml import ml_env
from ml.modes import (
    BaseMode,
    available,
    config_for,
    get,
    instantiate,
    load_config,
    select,
)


def rejects(exc, call, label):
    try:
        call()
    except exc:
        return
    raise SystemExit(f"FAIL: {label}: no raise, want {exc.__name__}")


# --- The default is the passthrough mode -----------------------------------
for chosen in (None, "", "base", " BASE "):
    mode = select(chosen)
    assert isinstance(mode, BaseMode) and mode.name == "base", mode
    assert mode.initial_state() == {}, mode.initial_state()
assert isinstance(srv.DEFAULT_MODE, BaseMode) and srv.DEFAULT_MODE.name == "base"
assert srv.parse_args([]).mode is None
assert srv.parse_args(["--mode", "arena"]).mode == "arena"
assert srv.parse_args(["--mode-config", "modes.json"]).mode_config == "modes.json"
print("SELECTOR_DEFAULT_OK")

# --- The selector goes through the seam, not a private copy of it ----------
calls = []
real_available, real_get, real_instantiate = (
    modes.available,
    modes.get,
    modes.instantiate,
)


def spy_available():
    calls.append("available")
    return real_available()


def spy_get(name):
    calls.append("get")
    return real_get(name)


def spy_instantiate(name, **config):
    calls.append("instantiate")
    return real_instantiate(name, **config)


modes.available, modes.get, modes.instantiate = (
    spy_available,
    spy_get,
    spy_instantiate,
)
try:
    built = modes.select("arena")
finally:
    modes.available, modes.get, modes.instantiate = (
        real_available,
        real_get,
        real_instantiate,
    )
assert calls[:3] == ["available", "get", "instantiate"], calls
assert set(calls) == {"available", "get", "instantiate"}, calls
assert built.name == "arena" and built.kill_points == 5.0, built
assert "arena" in available() and get("arena") is built.__class__
assert instantiate("arena", kill_points=3).kill_points == 3.0
print("SELECTOR_SEAM_OK")

# --- Config is keyed by mode, so one mode cannot poison another ------------
first = select("arena", {"arena": {"kill_points": 9}})
sibling = select("arena", {"base": {"kill_points": 99}, "arena": {"kill_points": 5}})
plain = select("arena")
assert first.kill_points == 9.0, first.kill_points
assert sibling.kill_points == 5.0 and plain.kill_points == 5.0
assert config_for("arena")["kill_points"]["default"] == 5.0
assert config_for(None) == {} and config_for("base") == {}
rejects(
    ValueError,
    lambda: select("arena", {"arena": {"no_such_knob": 1}}),
    "unknown mode knob accepted by the selector",
)
rejects(ValueError, lambda: select("no_such_mode"), "unknown mode accepted")
try:
    select("no_such_mode")
except ValueError as e:
    assert "available" in str(e) and "arena" in str(e), str(e)


class FutureSelectorMode1487(BaseMode):
    name = "future_selector_mode_1487"
    version = 3


modes.register(FutureSelectorMode1487)
try:
    rejects(
        ValueError,
        lambda: select("future_selector_mode_1487"),
        "v3 mode accepted by the selector",
    )
finally:
    modes.REGISTRY.pop("future_selector_mode_1487", None)
print("SELECTOR_CONFIG_OK")

with tempfile.TemporaryDirectory(prefix="mode-selector-") as tmp:
    path = os.path.join(tmp, "modes.json")
    # v0 bare object: refused in 2.0, while migration still rewrites it.
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"ARENA": {"kill_points": 12}, "not_a_dict": 4}, handle)
    rejects(ValueError, lambda: load_config(path), "v0 mode config read")

    # The version 1 envelope.
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"version": 1, "modes": {"arena": {"kill_points": 3}}}, handle)
    assert load_config(path) == {"arena": {"kill_points": 3}}
    assert select("arena", load_config(path)).kill_points == 3.0

    # A future version or a missing modes object is refused, not half-read.
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"version": 2, "modes": {}}, handle)
    rejects(ValueError, lambda: load_config(path), "future mode config read")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"version": 1, "arena": {"kill_points": 3}}, handle)
    rejects(ValueError, lambda: load_config(path), "unwrapped mode config read")

    # Migration writes the envelope once, byte-stably, and is a no-op after.
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"arena": {"kill_points": 12}}, handle)
    state, message = modes.migrate_config(path)
    assert state == "migrated", (state, message)
    first = Path(path).read_bytes()
    assert load_config(path) == {"arena": {"kill_points": 12}}
    state, message = modes.migrate_config(path)
    assert state == "current", (state, message)
    assert Path(path).read_bytes() == first
    assert Path(path + ".v0").exists()

    # An explicit version 0 on the bare shape is refused, and migration
    # wraps the modes and drops the stray key.
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"version": 0, "arena": {"kill_points": 4}}, handle)
    rejects(ValueError, lambda: load_config(path), "v0 mode config read")
    state, message = modes.migrate_config(path)
    assert state == "migrated", (state, message)
    migrated = json.loads(Path(path).read_text())
    assert migrated == {"version": 1, "modes": {"arena": {"kill_points": 4}}}, migrated

    # A version without the envelope is refused on read (#1739), while
    # migration must still write the real envelope.
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"version": 1, "arena": {"kill_points": 3}}, handle)
    rejects(ValueError, lambda: load_config(path), "unwrapped mode config read")
    state, message = modes.migrate_config(path)
    assert state == "migrated", (state, message)
    assert json.loads(Path(path).read_text()) == {
        "version": 1,
        "modes": {"arena": {"kill_points": 3}},
    }

    # A "modes" object without a version is refused on read, while migration
    # writes the version line around it.
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"modes": {"arena": {"kill_points": 2}}}, handle)
    rejects(ValueError, lambda: load_config(path), "unversioned mode config read")
    state, message = modes.migrate_config(path)
    assert state == "migrated", (state, message)
    assert json.loads(Path(path).read_text()) == {
        "version": 1,
        "modes": {"arena": {"kill_points": 2}},
    }

    # Version types the loader refuses are not "current".
    for bad in ("true", "1.0"):
        with open(path, "w", encoding="utf-8") as handle:
            handle.write('{"version": %s}' % bad)
        state, message = modes.migrate_config(path)
        assert state == "error", (bad, state, message)

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{bad json")
    assert load_config(path) == {}
    # A read that overflows the stack is an error, not a crash (#2119).
    # Forced, because the real depth limit differs per build.
    real_load = modes.json.load
    modes.json.load = lambda *a, **k: (_ for _ in ()).throw(RecursionError("deep"))
    try:
        assert load_config(path) == {}
    finally:
        modes.json.load = real_load
    real_loads = modes.json.loads
    modes.json.loads = lambda *a, **k: (_ for _ in ()).throw(RecursionError("deep"))
    try:
        state, message = modes.migrate_config(path)
    finally:
        modes.json.loads = real_loads
    assert state == "error" and "not valid JSON" in message, (state, message)
    # A config that parses but overflows the encoder is an error tuple too.
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"arena": {"kill_points": 5}}, handle)
    real_dumps = modes.json.dumps
    modes.json.dumps = lambda *a, **k: (_ for _ in ()).throw(RecursionError("deep"))
    try:
        state, message = modes.migrate_config(path)
    finally:
        modes.json.dumps = real_dumps
    assert state == "error" and "could not write" in message, (state, message)
    assert load_config(os.path.join(tmp, "missing.json")) == {}
    assert load_config(None) == {}
print("MODE_CONFIG_FILE_OK")

# --- Choosing a mode never consumes the world RNG stream -------------------
random.seed(4242)
before = random.getstate()
mode = select("arena", {"arena": {"kill_points": 7}})
mode.initial_state()
assert random.getstate() == before, "mode selection moved the global RNG"
print("RNG_STREAM_OK")

# --- Contract constants are unchanged by the mode work --------------------
assert ml_env.OBS_SIZE == 228, ml_env.OBS_SIZE
assert len(ml_env.ACTIONS) == 69, len(ml_env.ACTIONS)
assert srv.PROTOCOL_VERSION == 2, srv.PROTOCOL_VERSION
print("CONTRACT_CONSTANTS_OK")

print("ALL_MODE_SELECTOR_OK")

"""ML config loader validation under the strict 1.0 contract (#988, #1491).

Run from the repo root:  python tests/test_ml_config_load.py

The runtime loader applies the same config_schema rules as the dashboard
writer before it mutates ml_env globals. Under 1.0 an invalid entry is a
startup error with the full location, never a mid-training surprise and
never a silent fallback to the default. A file without a version is the v0
shape and stays readable.
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

import config_schema  # noqa: E402
import ml.ml_env as ml_env  # noqa: E402

KEYS = ("SOCIAL_PER_ALLY", "FORMATION_COOLDOWN_STEPS", "CURRICULUM_THRESHOLDS")
DEFAULTS = {key: getattr(ml_env, key) for key in KEYS}


def _advance():
    """Run the curriculum promotion path against the currently loaded config."""

    class _Probe:
        curriculum_auto = True
        curriculum_stage = 0
        _state = {"score": 5.0}

    probe = _Probe()
    ml_env.TextMMOEnv._maybe_advance_curriculum(probe)
    return probe.curriculum_stage


def _with_file(cfg, call):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ml_config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        try:
            with mock.patch.object(ml_env, "_ML_CONFIG_FILE", str(path)):
                return call()
        finally:
            for key, value in DEFAULTS.items():
                setattr(ml_env, key, value)


def _load(cfg, probe=None):
    def call():
        ml_env._apply_ml_config()
        return (
            {key: getattr(ml_env, key) for key in KEYS},
            probe() if probe is not None else None,
        )

    return _with_file(cfg, call)


def _rejects(cfg, *fragments):
    def call():
        try:
            ml_env._apply_ml_config()
        except config_schema.ConfigError as exc:
            text = str(exc)
            for fragment in fragments:
                assert fragment in text, (fragment, text)
            return text
        raise AssertionError(f"accepted {cfg!r}")

    return _with_file(cfg, call)


def test_valid_entries_are_applied():
    cfg = {
        "_comment": "ignored",
        "version": 1,
        "reward_shaping": {
            "SOCIAL_PER_ALLY": 0.2,
            "FORMATION_COOLDOWN_STEPS": 200,
        },
        "curriculum": {"CURRICULUM_THRESHOLDS": [0, 5, 15, 30]},
    }
    values, stage = _load(cfg, probe=_advance)
    assert values["SOCIAL_PER_ALLY"] == 0.2
    assert values["FORMATION_COOLDOWN_STEPS"] == 200
    assert values["CURRICULUM_THRESHOLDS"] == (0, 5, 15, 30)
    assert stage == 1  # a valid early threshold actually promotes the probe
    # The v0 shape (no version) is migrated in memory and loads the same.
    legacy = {key: value for key, value in cfg.items() if key != "version"}
    values, stage = _load(legacy, probe=_advance)
    assert values["SOCIAL_PER_ALLY"] == 0.2 and stage == 1
    print("ML_CONFIG_VALID_OK")


def test_invalid_entries_fail_with_location():
    cases = (
        (
            {"curriculum": {"CURRICULUM_THRESHOLDS": [0, "bad", 30, 60]}},
            "not a number",
        ),
        (
            {"curriculum": {"CURRICULUM_THRESHOLDS": "[0, 10, 30, 60]"}},
            "must be a JSON list",
        ),
        (
            {"curriculum": {"CURRICULUM_THRESHOLDS": [0, 10, 30]}},
            "needs exactly 4 numbers",
        ),
        (
            {"curriculum": {"CURRICULUM_THRESHOLDS": [0, -1, 30, 60]}},
            "outside 0-100000",
        ),
        ({"reward_shaping": {"SOCIAL_PER_ALLY": 200.0}}, "outside 0.0-100.0"),
        ({"reward_shaping": {"FORMATION_COOLDOWN_STEPS": 0}}, "outside 1-1000000"),
        ({"reward_shaping": {"NO_SUCH_KNOB": 1}}, "NO_SUCH_KNOB"),
    )
    for cfg, fragment in cases:
        _rejects(cfg, "ml/ml_config.json", fragment)
    print("ML_CONFIG_INVALID_OK")


def test_wrong_section_and_version_are_refused():
    _rejects(
        {"reward_shaping": {"CURRICULUM_THRESHOLDS": [0, 5, 15, 30]}},
        "CURRICULUM_THRESHOLDS",
        "reward_shaping",
        "curriculum",
    )
    _rejects({"version": 2}, "version 2", "not supported")
    _rejects({"version": True}, "version must be an integer")
    print("ML_CONFIG_SECTION_VERSION_OK")


def test_unparseable_text_fails_as_config_error():
    # A huge integer literal and deep nesting are ValueError and
    # RecursionError out of json.load on older parsers, not JSONDecodeError,
    # so they used to escape as a traceback instead of the documented
    # refusal (#2370). A parser that accepts the nesting hands a list to the
    # schema, which still refuses cleanly, so the contract is "loads or
    # refuses with ConfigError", never a crash.
    cases = (
        (
            '{"version": 1, "reward_shaping": {"SOCIAL_PER_ALLY": ' + "9" * 5000 + "}}",
            True,
        ),
        # 3.14 reads the deep nesting, so there the refusal comes from the
        # schema shape instead of the load.
        ("[" * 100000 + "]" * 100000, sys.version_info < (3, 14)),
    )
    for text, exact_message in cases:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ml_config.json"
            path.write_text(text, encoding="utf-8")
            with mock.patch.object(ml_env, "_ML_CONFIG_FILE", str(path)):
                try:
                    ml_env._apply_ml_config()
                except config_schema.ConfigError as exc:
                    if exact_message:
                        assert "could not load" in str(exc), exc
                except Exception as exc:
                    raise AssertionError(
                        f"unclean failure: {type(exc).__name__}: {exc}"
                    ) from exc
    print("ML_CONFIG_UNPARSEABLE_OK")


if __name__ == "__main__":
    test_valid_entries_are_applied()
    test_invalid_entries_fail_with_location()
    test_wrong_section_and_version_are_refused()
    test_unparseable_text_fails_as_config_error()
    print("ALL_ML_CONFIG_LOAD_OK")

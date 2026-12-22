"""Deprecation ledger (#2302): every legacy adapter is named and decided.

Run from the repo root: python tests/test_deprecation_ledger.py

The prose ledger lives in the wiki, on Upgrade-to-1.0. This test pins the same
ids mechanically: each row's code markers must exist, every legacy marker the
code still carries must belong to a row, and every row must carry a decision
and, when it is a removal, the earliest release that may drop it.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# id -> decision, earliest removal release, removal issue, code markers.
# A marker is (path relative to the repo root, exact text in that file).
LEDGER = {
    "mode-config-v0": {
        "decision": "remove",
        "removal": "2.0.0",
        "issue": 2360,
        "markers": [
            ("src/ml/modes/__init__.py", "def _split_mode_config(path, data):"),
            ("src/ml/modes/__init__.py", "uses the v0 shape; "),
        ],
    },
    "config-v0": {
        "decision": "remove",
        "removal": "2.0.0",
        "issue": 2361,
        "markers": [
            ("src/config_schema.py", 'version = data.get("version", 0)'),
        ],
    },
    "mode-version-inherited": {
        "decision": "remove",
        "removal": "2.0.0",
        "issue": 2362,
        "markers": [
            (
                "src/ml/modes/__init__.py",
                "warning for this cycle. A version this build does not know raises",
            ),
            (
                "src/ml/modes/__init__.py",
                "admitting as v{MODE_API_VERSION} for this cycle",
            ),
        ],
    },
    "plugin-version-inherited": {
        "decision": "remove",
        "removal": "2.0.0",
        "issue": 2363,
        "markers": [
            (
                "src/ml/plugins/__init__.py",
                "and it is admitted as the current version with a warning "
                "for this cycle",
            ),
            (
                "src/ml/plugins/__init__.py",
                "admitting as v{PLUGIN_API_VERSION} for this cycle",
            ),
        ],
    },
    "checkpoint-legacy-names": {
        "decision": "remove",
        "removal": "2.0.0",
        "issue": 2364,
        "markers": [
            (
                "src/torch_agents/checkpoint.py",
                'LEGACY_WEIGHTS_NAME = "ml_weights.json"',
            ),
            ("src/torch_agents/checkpoint.py", 'LEGACY_BEST_NAME = "ml_best.json"'),
        ],
    },
    "checkpoint-format-version-absent": {
        "decision": "keep",
        "removal": None,
        "issue": None,
        "markers": [
            ("src/torch_agents/checkpoint.py", 'ckpt.get("format_version", 1)'),
            ("src/ml/ml_client.py", 'data.get("format_version", 1)'),
        ],
    },
    "runner-raw-slot": {
        "decision": "remove",
        "removal": "2.0.0",
        "issue": 2365,
        "markers": [
            ("src/ml/conductor/conductor.py", "if runner is not None:"),
        ],
    },
    "save-arena-tournaments-v1": {
        "decision": "remove",
        "removal": "2.0.0",
        "issue": 2366,
        "markers": [
            ("src/ml/modes/tournament.py", "STATE_VERSION = 2"),
            ("src/ml/modes/tournament.py", "def _migrate(data):"),
        ],
    },
    "save-companions-v1": {
        "decision": "remove",
        "removal": "2.0.0",
        "issue": 2367,
        "markers": [
            ("src/server.py", "COMPANION_LOADABLE_VERSIONS = (1, 2)"),
        ],
    },
    "save-scores-unversioned": {
        "decision": "remove",
        "removal": "2.0.0",
        "issue": 2368,
        "markers": [
            ("src/server.py", "unversioned_version=SCORES_VERSION"),
            (
                "src/server.py",
                'data.get("version", SCORES_VERSION), (SCORES_VERSION,)',
            ),
            (
                "src/server.py",
                'if entries is None and "version" not in data:\n'
                "            entries = {k: v for k, v in data.items() if k != "
                '"version"}',
            ),
            (
                "src/server.py",
                'if entries is None and "version" not in data:\n'
                "        # Only a pre-version file is a flat table.",
            ),
        ],
    },
    "protocol-version-less-client": {
        "decision": "keep",
        "removal": None,
        "issue": None,
        "markers": [
            ("src/server.py", 'client_version = msg.get("protocol_version")'),
        ],
    },
    "protocol-legacy-token-claim": {
        "decision": "keep",
        "removal": None,
        "issue": None,
        "markers": [
            ("src/server.py", "ALLOW_LEGACY_TOKEN_CLAIM = str("),
        ],
    },
}

ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
RELEASE_RE = re.compile(r"^(\d+)\.\d+\.\d+$")

# Every legacy marker the code can still carry, and how to find it. A new one
# fails this test until it is added to LEDGER.
DISCOVERY = (
    ("legacy constant", re.compile(r"^LEGACY_[A-Z0-9_]+\s*=", re.MULTILINE)),
    ("grace warning", re.compile(r"for this cycle")),
    ("unversioned save reader", re.compile(r"\bunversioned_version\s*=")),
    (
        "unversioned scores default",
        re.compile(r'data\.get\("version", SCORES_VERSION\)'),
    ),
    ("loadable save versions", re.compile(r"\b[A-Z_]*LOADABLE_VERSIONS\s*=")),
    ("tournament save version", re.compile(r"\bSTATE_VERSION\s*=\s*2")),
)


def source_files():
    for base, _dirs, names in os.walk(os.path.join(ROOT, "src")):
        for name in sorted(names):
            if name.endswith(".py"):
                yield os.path.join(base, name)


def read_text(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def check_rows(failures):
    for key, row in LEDGER.items():
        if not ID_RE.match(key):
            failures.append(f"id is not lowercase kebab: {key}")
        decision = row["decision"]
        if decision not in ("keep", "remove"):
            failures.append(f"{key}: unknown decision {decision!r}")
        if decision == "remove":
            match = RELEASE_RE.match(row["removal"] or "")
            if not match:
                failures.append(
                    f"{key}: a removal needs a release, got {row['removal']!r}"
                )
            elif int(match.group(1)) < 2:
                failures.append(f"{key}: a removal cannot be in a 1.x release")
            if not isinstance(row["issue"], int):
                failures.append(f"{key}: a removal needs an issue number")
        elif row["removal"] is not None or row["issue"] is not None:
            failures.append(f"{key}: a keep row carries a removal")
        if not row["markers"]:
            failures.append(f"{key}: no code markers")


def check_markers(failures):
    for key, row in LEDGER.items():
        for rel, text in row["markers"]:
            path = os.path.join(ROOT, rel)
            if not os.path.exists(path):
                failures.append(f"{key}: missing file {rel}")
                continue
            content = read_text(path)
            if text not in content:
                failures.append(f"{key}: {rel} no longer contains {text!r}")
            elif content.count(text) > 1:
                # A marker shared by two sites still passes when one site is
                # deleted, so a marker must identify exactly one place (#2375).
                failures.append(f"{key}: {rel} contains {text!r} more than once")


def check_discovery(failures):
    for path in source_files():
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
        text = read_text(path)
        for label, pattern in DISCOVERY:
            found = sorted(match.group(0).strip() for match in pattern.finditer(text))
            pinned = []
            for row in LEDGER.values():
                for marker_path, marker_text in row["markers"]:
                    if marker_path != rel:
                        continue
                    pinned.extend(
                        match.group(0).strip()
                        for match in pattern.finditer(marker_text)
                    )
            if found != sorted(pinned):
                failures.append(
                    f"{label} in {rel}: code has {found}, "
                    f"ledger pins {sorted(pinned)}"
                )


def main():
    failures = []
    check_rows(failures)
    check_markers(failures)
    check_discovery(failures)
    if failures:
        for failure in failures:
            print("FAIL " + failure)
        sys.exit(1)
    print("DEPRECATION_LEDGER_OK")


if __name__ == "__main__":
    main()

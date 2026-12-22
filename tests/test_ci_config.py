"""CI configuration checks (#748): structural assertions on workflow files.

Run from the repo root:  python tests/test_ci_config.py

Uses only the standard library for the text checks; PyYAML is not a declared
dependency, so the docs.yml checks parse YAML only when it is installed. The
offline CI job installs it, and those checks fail rather than skip in CI when
it is missing. The checks cover the
remainder of #748: job timeouts, test/** push triggers, Dependabot ecosystems,
the area:ci label rule, and the absence of mutable default-branch action refs.
#982 adds a check that the offline job runs the policy budget suite and builds
a wheel, so neither can silently drop out of CI.
#1038 adds a check that every tests/test_*.py script has a step in tests.yml.
#141 adds docs.yml and guards its three check names and pinned tool versions.
#1079 checks that the docs jobs run their checks and that lychee fails on
broken links. It normalizes YAML lines, treats quotes inside a plain value as
text, then probes a mutated docs.yml copy as a subprocess.
#841 adds a check that the release gate builds and smoke tests a bundle before
its checksums reach the release. The tag/pyproject version guard from #1021 is
exercised as a subprocess. #1137 pins the release dependency graph so a shared
tag/version preflight gates every job that publishes.
"""

import fnmatch
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
WF = ROOT / ".github" / "workflows"
LABELER = ROOT / ".github" / "labeler.yml"
DEPENDABOT = ROOT / ".github" / "dependabot.yml"
GUARD = ROOT / "scripts" / "check_release_version.py"

WORKFLOWS = (
    "tests.yml",
    "security.yml",
    "security-weekly.yml",
    "release.yml",
    "docker.yml",
    "docker-publish.yml",
    "soak.yml",
    "label.yml",
    "automerge.yml",
    "docs.yml",
    "windows.yml",
)

LYCHEE_PIN = "lycheeverse/lychee-action@e7477775783ea5526144ba13e8db5eec57747ce8"
LYCHEE_OLD_PIN = "lycheeverse/lychee-action@8646ba30535128ac92d33dfc9133794bfdd9b411"
PYPI_PIN = "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086"


def _workflow(name):
    return (WF / name).read_text(encoding="utf-8")


def _active_lines(text):
    """Workflow text without comment lines (#1693).

    A commented-out step still contains its script name, so matching the raw
    text let the wiring guard pass while the suite no longer ran.
    """
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


def _missing_test_scripts(text):
    """Test scripts with no active CI run step in the given workflow text.

    Only a plain run step counts: matching the script name anywhere let a
    step with an env prefix or a suffix pass the guard while the offline
    runner silently dropped it (#1788).
    """
    scripts = {p.name for p in (ROOT / "tests").glob("test_*.py")}
    wired = set(
        re.findall(
            r"^      - run: python tests/(test_[\w]+\.py)(?: [^\s&|;<>()$#`{}]+)*$",
            _active_lines(text),
            re.MULTILINE,
        )
    )
    return sorted(scripts - wired)


def _normalize(line):
    cleaned = line.strip()
    if ":" not in cleaned:
        return cleaned
    key, _, value = cleaned.partition(":")
    key = key.strip()
    if len(key) >= 2 and key[0] == key[-1] and key[0] in ("'", '"'):
        key = key[1:-1]
    value = value.strip()
    quote = value[0] if value[:1] in ("'", '"') else None
    kept = []
    index = 0
    while index < len(value):
        char = value[index]
        if quote:
            if char == "\\" and quote == '"' and index + 1 < len(value):
                kept.append(value[index : index + 2])
                index += 2
                continue
            if char == quote:
                if index + 1 < len(value) and value[index + 1] == quote:
                    kept.append(char)
                    index += 2
                    continue
                quote = None
        elif char == "#" and (index == 0 or value[index - 1].isspace()):
            break
        kept.append(char)
        index += 1
    value = " ".join("".join(kept).split())
    return key + ":" + (" " + value if value else "")


def _docs_jobs(text):
    jobs = {}
    job = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        header = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if header:
            job = header.group(1)
            jobs[job] = {"body": [], "steps": []}
            continue
        if job is None or not line.startswith("    "):
            continue
        stripped = line.strip()
        if line.startswith("      "):
            if line.startswith("      -"):
                jobs[job]["steps"].append([_normalize(stripped[2:])])
            elif jobs[job]["steps"]:
                jobs[job]["steps"][-1].append(_normalize(stripped))
        else:
            jobs[job]["body"].append(_normalize(stripped))
    return jobs


def _lines(block, prefix):
    return [line for line in block if line.startswith(prefix)]


def _release_graph(text):
    graph = {}
    job = None
    started = False
    for line in text.splitlines():
        if line == "jobs:":
            started = True
            continue
        if not started:
            continue
        header = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if header:
            job = header.group(1)
            graph[job] = set()
            continue
        if job is None or not line.startswith("    ") or line.startswith("      "):
            continue
        needs = re.match(r"^needs:\s*(.+)$", _normalize(line))
        if needs:
            value = needs.group(1).strip()
            if value.startswith("[") and value.endswith("]"):
                graph[job].update(
                    item.strip() for item in value[1:-1].split(",") if item.strip()
                )
            else:
                graph[job].add(value)
    return graph


def _assert_no_suppression(jobs, name):
    entry = jobs[name]
    lines = entry["body"] + [line for step in entry["steps"] for line in step]
    for line in lines:
        assert not line.startswith("continue-on-error:"), (name, line)
        assert not line.startswith("if:"), (name, line)


def test_every_job_has_timeout():
    for name in WORKFLOWS:
        text = _workflow(name)
        runs = len(re.findall(r"^\s+runs-on:", text, re.MULTILINE))
        timeouts = len(re.findall(r"^\s+timeout-minutes:", text, re.MULTILINE))
        assert runs == timeouts, (name, runs, timeouts)
        assert runs > 0, name
    print("TIMEOUTS_OK")


def test_test_branch_triggers():
    for name in ("tests.yml", "docker.yml", "security.yml"):
        text = _workflow(name)
        assert '"test/**"' in text, name
        assert re.search(r"branches:.*test/\*\*", text), name
    assert '"test/**"' not in _workflow("docker-publish.yml")
    print("BRANCH_TRIGGERS_OK")


def test_setup_python_restores_the_pip_cache():
    """Every setup-python step caches pip, keyed on everything it installs."""
    jobs = _docs_jobs(_workflow("tests.yml"))
    checked = 0
    for job, entry in jobs.items():
        lines = [line for step in entry["steps"] for line in step]
        if not any(line.startswith("uses: actions/setup-python@") for line in lines):
            continue
        checked += 1
        assert "cache: pip" in lines, job
        paths = []
        for index, line in enumerate(lines):
            if not line.startswith("cache-dependency-path:"):
                continue
            value = line.split(":", 1)[1].strip()
            if value and value != "|":
                paths.append(value)
            for extra in lines[index + 1 :]:
                if ":" in extra or " " in extra:
                    break
                paths.append(extra)
        assert paths, job
        for install in (line for line in lines if line.startswith("run: pip install ")):
            for name in re.findall(r"-r (\S+)", install):
                assert name in paths, (job, name, paths)
            # A pin written inline lives in the workflow, so the key must too.
            if re.search(r"(?<!-r )\S+==\S+", install):
                assert ".github/workflows/tests.yml" in paths, (job, install, paths)
    assert checked == 7, checked
    print("PIP_CACHE_OK")


def test_concurrency_dedupes_push_and_pr_runs():
    """An internal PR must not run the suite twice for one commit.

    Push and pull_request runs of a branch share a concurrency group, so the
    PR run cancels the earlier push run. Only a PR run may cancel: a push that
    cancelled the PR run would leave required checks cancelled on the PR head.
    """
    ref = (
        "${{ startsWith(github.ref, 'refs/tags/') && github.ref"
        " || github.head_ref || github.ref_name }}"
    )
    expected = (
        "${{ github.workflow }}-"
        "${{ github.event.pull_request.head.repo.full_name || github.repository }}-"
        + ref
    )
    for name in ("tests.yml", "docker.yml", "security.yml", "docs.yml"):
        text = _active_lines(_workflow(name))
        group = re.search(r"^  group: (.+)$", text, re.MULTILINE)
        assert group, name
        assert group.group(1) == expected, (name, group.group(1))
        cancel = re.search(r"^  cancel-in-progress: (.+)$", text, re.MULTILINE)
        assert cancel, name
        assert cancel.group(1) == "${{ github.event_name == 'pull_request' }}", (
            name,
            "a push run must not cancel the PR run the merge gate waits on",
        )
    print("CONCURRENCY_DEDUPE_OK")


def test_contributing_branch_prefixes_are_watched():
    """#2135: every branch prefix the guide recommends has push CI."""
    guide = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    prefixes = set(re.findall(r"`([a-z][a-z-]*/)\.\.\.`", guide))
    assert prefixes, "CONTRIBUTING names no branch prefixes; the probe is stale"
    for name in ("tests.yml", "docker.yml", "security.yml", "docs.yml"):
        text = _workflow(name)
        for prefix in prefixes:
            assert re.search(rf"branches:.*{re.escape(prefix)}\*\*", text), (
                name,
                prefix,
            )
    print("CONTRIBUTING_BRANCHES_OK")


def test_dependabot_ecosystems():
    text = DEPENDABOT.read_text(encoding="utf-8")
    for eco in ("pip", "github-actions", "docker"):
        assert "package-ecosystem:" in text and eco in text, eco
    assert ">=" in text and "< 3.16" in text
    print("DEPENDABOT_OK")


def test_dependabot_groups_codeql():
    """#1692: init and analyze must be bumped in one PR."""
    text = DEPENDABOT.read_text(encoding="utf-8")
    assert "github/codeql-action*" in text, "no group pattern for codeql-action"
    yaml = _yaml_for("DEPENDABOT_GROUPS")
    if yaml is None:
        return
    data = yaml.safe_load(text)
    actions = [
        update
        for update in data["updates"]
        if update["package-ecosystem"] == "github-actions"
    ]
    assert len(actions) == 1, actions
    patterns = [
        pattern
        for group in (actions[0].get("groups") or {}).values()
        for pattern in group.get("patterns", [])
    ]
    for step in ("github/codeql-action/init", "github/codeql-action/analyze"):
        assert any(fnmatch.fnmatch(step, pattern) for pattern in patterns), (
            step,
            patterns,
        )
    print("DEPENDABOT_GROUPS_OK")


def test_labeler_area_ci():
    text = LABELER.read_text(encoding="utf-8")
    assert "area:ci:" in text
    assert ".github/workflows/**" in text
    assert ".github/dependabot.yml" in text
    assert text.count("README.md") == 1, text.count("README.md")
    print("LABELER_OK")


def test_no_mutable_branch_refs():
    for name in WORKFLOWS:
        text = _workflow(name)
        assert "@main" not in text, name
        assert "@master" not in text, name
    print("NO_MUTABLE_REFS_OK")


def test_actions_are_pinned_to_shas():
    sha = re.compile(r"^[0-9a-f]{40}$")
    seen = 0
    for name in WORKFLOWS:
        for line in _workflow(name).splitlines():
            match = re.search(r"\buses:\s+(\S+)(?:\s+#\s*(\S+))?\s*$", line)
            if not match:
                continue
            ref = match.group(1)
            if ref.startswith("./"):
                continue
            owner, sep, version = ref.partition("@")
            assert sep and "/" in owner, (name, line)
            assert sha.fullmatch(version), (name, line)
            assert match.group(2), (name, line)
            seen += 1
    assert seen >= 56, seen
    print("ACTIONS_PINNED_OK")


def test_training_lock_is_hashed_and_verified():
    """#2376: the training deps resolve by hash, never from a bare index."""
    lock = (ROOT / "requirements-train.txt").read_text(encoding="utf-8")
    assert (
        "--index-url https://download.pytorch.org/whl/cpu" in lock
    ), "the torch index is not named"
    blocks = re.findall(
        r"^[A-Za-z0-9_.-]+==[^\s\\]+ \\\n((?:    --hash=sha256:[0-9a-f]{64} ?\\?\n)+)",
        lock,
        re.MULTILINE,
    )
    pins = len(re.findall(r"^[A-Za-z0-9_.-]+==", lock, re.MULTILINE))
    assert pins, "the training lock has no pins"
    assert len(blocks) == pins, (pins, len(blocks))
    for name, body in (
        ("Dockerfile", (ROOT / "Dockerfile").read_text(encoding="utf-8")),
        ("tests.yml", _workflow("tests.yml")),
    ):
        for line in body.splitlines():
            if "pip install" in line and "requirements-train.txt" in line:
                assert "--require-hashes" in line, (name, line)
    print("TRAINING_LOCK_OK")


def test_offline_covers_policy_budget_and_wheel():
    offline = _workflow("tests.yml").split("  live:", 1)[0]
    assert "python tests/test_policy_budget.py" in offline
    assert "python tests/test_wheel_assets.py" in offline
    assert re.search(r"pip install[^\n]*build==", offline), "build not installed"
    assert re.search(
        r"pip install[^\n]*build==[^\n]*setuptools==", offline
    ), "wheel backend not installed"
    # #1632: the wheel is installed and run, not only inspected as an archive.
    # #2407: --no-isolation keeps the setuptools pin above in charge of the
    # build instead of resolving a fresh backend from the network.
    assert (
        'python -m build --wheel --no-isolation --outdir "$RUNNER_TEMP/dist"' in offline
    ), "wheel built without the pinned backend"
    assert (
        '"$RUNNER_TEMP/wheel-venv/bin/pip" install --no-deps "$RUNNER_TEMP"/dist/*.whl'
        in offline
    ), "wheel not installed"
    assert (
        '"$RUNNER_TEMP/wheel-venv/bin/small-text-mmo" --help' in offline
    ), "entry point not run"
    assert (
        '"$RUNNER_TEMP/wheel-venv/bin/python" -c '
        '"import server, ml, tui.app, harness, torch_agents"'
    ) in offline, "top-level imports not smoke tested"
    print("OFFLINE_COVERAGE_OK")


def test_persistence_runs_torch_halves():
    workflow = _workflow("tests.yml")
    persistence = workflow.split("  persistence:", 1)[1].split("\n  audit:", 1)[0]
    assert "pip install --require-hashes -r requirements-train.txt" in persistence
    for script in (
        "test_training_health.py",
        "test_ml_cli_guards.py",
        "test_farm_resume.py",
        "test_training_loops.py",
        "test_audit_fixes.py",
        "test_agent_compare.py",
        "test_pbt.py",
    ):
        assert f"python tests/{script}" in persistence, script
    print("PERSISTENCE_TORCH_COVERAGE_OK")


def test_pip_audit_covers_every_requirements_file():
    """An unaudited requirements file is a dependency nobody checks."""
    # requirements-docker.txt is the hashed lock of requirements.txt for the
    # Linux image. The audit runs on py3.12 and cannot verify its wheel
    # hashes, so those dependencies are audited through requirements.txt.
    skip = {"requirements-docker.txt"}
    names = sorted(p.name for p in ROOT.glob("requirements*.txt") if p.name not in skip)
    assert names, "no requirements files to audit"
    for workflow in ("tests.yml", "security-weekly.yml"):
        text = _active_lines(_workflow(workflow))
        for name in names:
            assert f"pip-audit -r {name}" in text, (workflow, name)
    print("PIP_AUDIT_COVERAGE_OK")


def test_every_test_script_is_wired():
    raw = _workflow("tests.yml")
    workflow = _active_lines(raw)
    missing = _missing_test_scripts(raw)
    assert not missing, "test scripts without a CI step: " + ", ".join(missing)

    # #1693: commenting a step out must fail the guard, not keep it green.
    # The probe goes through the same helper as the guard, so dropping the
    # comment strip there fails here too.
    commented = raw.replace(
        "      - run: python tests/test_equal_cost.py",
        "      # - run: python tests/test_equal_cost.py",
    )
    assert commented != raw, "probe setup: test_equal_cost step not found"
    assert "test_equal_cost.py" in _missing_test_scripts(
        commented
    ), "a commented-out step still counts as wired"

    # #1788: an env prefix is not a plain run step, so the offline runner
    # would drop it; the guard must report the suite as unwired.
    prefixed = raw.replace(
        "      - run: python tests/test_equal_cost.py",
        "      - run: FOO=1 python tests/test_equal_cost.py",
    )
    assert prefixed != raw, "probe setup: test_equal_cost step not found"
    assert "test_equal_cost.py" in _missing_test_scripts(
        prefixed
    ), "an env-prefixed step still counts as wired"

    node_scripts = {p.name for p in (ROOT / "tests").glob("*.cjs")}
    node_wired = set(re.findall(r"node tests/([\w.-]+\.cjs)", workflow))
    missing_node = sorted(node_scripts - node_wired)
    assert not missing_node, "node tests without a CI step: " + ", ".join(missing_node)

    # Helper modules are wired under another command (torchrun) or imported
    # by a test suite. Match whole tokens, and imports only, so a name that
    # merely appears inside another filename or a comment does not count.
    helpers = {
        p.name for p in (ROOT / "tests").glob("*.py") if not p.name.startswith("test_")
    }
    sources = "\n".join(
        p.read_text(encoding="utf-8") for p in (ROOT / "tests").glob("test_*.py")
    )
    unwired = sorted(
        name
        for name in helpers
        if not re.search(r"(?<![\w.-])" + re.escape(name) + r"(?![\w.-])", workflow)
        and not re.search(r"(?:from|import)\s+" + re.escape(name[:-3]) + r"\b", sources)
    )
    assert not unwired, "helper scripts never run or imported: " + ", ".join(unwired)
    print("TEST_SCRIPT_COVERAGE_OK")


def test_offline_runner_matches_workflow():
    """#1636: the local offline runner reads the same list as CI."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import run_offline_tests
    finally:
        sys.path.pop(0)
    workflow = _workflow("tests.yml")
    parts = workflow.split("  offline:", 1)
    assert len(parts) == 2, "tests.yml has no offline job"
    offline = parts[1].split("\n  live:", 1)[0]
    expected = re.findall(
        r"^      - run: (python tests/[^\s&|;<>()$#`{}]+(?: [^\s&|;<>()$#`{}]+)*)$",
        offline,
        re.MULTILINE,
    )
    assert expected, "the offline job runs no test commands"
    assert run_offline_tests.offline_commands(workflow) == expected
    # #1788: a suffixed step still runs in CI, so the runner must keep it.
    suffixed = workflow.replace(
        "      - run: python tests/test_equal_cost.py",
        "      - run: python tests/test_equal_cost.py --probe",
    )
    assert suffixed != workflow, "probe setup: test_equal_cost step not found"
    assert (
        "python tests/test_equal_cost.py --probe"
        in run_offline_tests.offline_commands(suffixed)
    ), ("a suffixed step is dropped from the offline runner")
    # Every other run step is setup (dependency install or a prepared temp
    # dir); anything else would silently not run locally.
    setup = [
        line
        for line in re.findall(r"^      - run: (.+)$", offline, re.MULTILINE)
        if line not in expected
    ]
    assert all(
        line.startswith("pip install") or line.startswith("mkdir ") for line in setup
    ), setup
    print("OFFLINE_RUNNER_OK")


def test_offline_runner_replays_with_our_interpreter():
    """#2396: CI writes `python`; a host with only python3 must still run."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import run_offline_tests
    finally:
        sys.path.pop(0)

    calls = []
    old_call = run_offline_tests.subprocess.call
    run_offline_tests.subprocess.call = lambda argv, **kw: calls.append(argv) or 0
    try:
        assert run_offline_tests.main([]) == 0
    finally:
        run_offline_tests.subprocess.call = old_call
    assert calls, "the runner ran nothing"
    assert all(argv[0] == sys.executable for argv in calls), calls
    print("OFFLINE_RUNNER_INTERPRETER_OK")


def test_offline_runner_docs_name_what_it_skips():
    """#2403: the runner replays the test steps, not the wheel smoke."""
    script = (ROOT / "scripts" / "run_offline_tests.py").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    for word in ("wheel build", "console-script smoke"):
        assert word in script, ("runner docstring", word)
        assert word in contributing, ("CONTRIBUTING", word)
    print("OFFLINE_RUNNER_DOCS_OK")


def test_docs_check_names_and_pins():
    text = _workflow("docs.yml")
    assert "name: Docs Check" in text
    for name in ("Link check (offline)", "Spelling (codespell)", "README render"):
        assert "name: " + name in text, name
    for job in ("links", "spell", "render"):
        assert re.search(r"^  " + job + r":$", text, re.MULTILINE), job
    assert '"**/*.md"' in text

    jobs = _docs_jobs(text)
    for name in ("links", "spell", "render"):
        _assert_no_suppression(jobs, name)

    links = [
        step
        for step in jobs["links"]["steps"]
        if any(line == "uses: " + LYCHEE_PIN for line in step)
    ]
    assert len(links) == 1, "lychee step missing or duplicated"
    block = links[0]
    assert _lines(block, "uses: lycheeverse/lychee-action@") == [
        "uses: " + LYCHEE_PIN
    ], "lychee action pin"
    assert (
        text.count("uses: " + LYCHEE_PIN + " # v2.9.0") == 1
    ), "lychee version comment"
    assert "lycheeverse/lychee-action@v2.9.0" not in text, "lychee tag not pinned"
    assert _lines(block, "lycheeVersion:") == [
        "lycheeVersion: v0.24.2"
    ], "lychee version pin"
    args = _lines(block, "args:")
    assert len(args) == 1, "lychee args missing"
    assert "--offline" in args[0], "offline flag missing"
    assert "--include-fragments=anchor-only" in args[0], "anchor flag missing"
    assert _lines(block, "fail:") == ["fail: true"], "lychee fail must be true"

    spell = [
        step
        for step in jobs["spell"]["steps"]
        if any(line == "run: codespell $(git ls-files '*.md')" for line in step)
    ]
    assert len(spell) == 1, "codespell run step missing or duplicated"
    codespell_pins = [
        line
        for step in jobs["spell"]["steps"]
        for line in step
        if line.startswith("run: pip install codespell==")
    ]
    assert codespell_pins == ["run: pip install codespell==2.4.1"], "codespell pin"

    markdown_pins = [
        line
        for step in jobs["render"]["steps"]
        for line in step
        if line.startswith("run: pip install markdown==")
    ]
    assert markdown_pins == ["run: pip install markdown==3.8"], "markdown pin"
    print("DOCS_CHECK_NAMES_OK")


def _yaml_for(label):
    """PyYAML for the docs workflow checks, but never a silent skip in CI."""
    try:
        import yaml
    except ImportError:
        if os.environ.get("CI"):
            raise AssertionError(
                f"PyYAML is required in CI for {label}; the offline job installs it"
            ) from None
        print(f"{label}_SKIPPED")
        return None
    return yaml


def test_docs_workflow_yaml():
    yaml = _yaml_for("DOCS_YAML_PARSE")
    if yaml is None:
        return
    data = yaml.safe_load(_workflow("docs.yml"))
    assert isinstance(data, dict)
    triggers = data.get("on", data.get(True))
    assert "push" in triggers and "pull_request" in triggers
    assert "**/*.md" in triggers["pull_request"]["paths"]
    jobs = data["jobs"]
    assert set(jobs) == {"links", "spell", "render"}, set(jobs)
    for job in jobs.values():
        assert job["runs-on"] == "ubuntu-latest"
        assert job["timeout-minutes"] > 0
    print("DOCS_YAML_OK")


def test_docs_normalization_matches_yaml():
    yaml = _yaml_for("DOCS_NORMALIZATION")
    if yaml is None:
        return
    text = _workflow("docs.yml")
    jobs = _docs_jobs(text)
    normalized = [
        line
        for entry in jobs.values()
        for line in entry["body"] + [x for step in entry["steps"] for x in step]
    ]
    raw = [
        line.strip()
        for line in text.splitlines()
        if line.startswith("    ")
        and line.strip()
        and not line.lstrip().startswith("#")
    ]
    assert len(normalized) == len(raw), (len(normalized), len(raw))
    for original, line in zip(raw, normalized, strict=False):
        if original.startswith("- "):
            original = original[2:]
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        parsed = yaml.safe_load(original)
        if not isinstance(parsed, dict) or key not in parsed:
            continue
        expected = parsed[key]
        if not isinstance(expected, (str, bool, int, float)) or expected == "":
            continue
        actual = value.strip()
        if (
            isinstance(expected, str)
            and len(actual) >= 2
            and actual[0] == actual[-1]
            and actual[0] in ("'", '"')
        ):
            actual = actual[1:-1]
        if isinstance(expected, bool):
            expected = str(expected).lower()
        assert actual == str(expected), (original, line, expected)
    print("DOCS_NORMALIZATION_YAML_OK")


def test_docs_guard_rejects_disabled_checks(root=None):
    base = Path(root) if root is not None else ROOT
    run_step = "      - run: codespell $(git ls-files '*.md')\n"
    lychee_step = "      - uses: " + LYCHEE_PIN + " # v2.9.0\n"
    install_step = "      - run: pip install codespell==2.4.1\n"
    render_step = "      - name: Render README to HTML\n"
    fail_line = "          fail: true\n"
    args_line = (
        "          args: --offline --no-progress --include-fragments=anchor-only"
        " '**/*.md'\n"
    )
    plain_offline = (
        "          args: --no-progress --include-fragments=anchor-only"
        " '**/*.md # --offline'\n"
    )
    plain_anchor = (
        "          args: --offline --no-progress"
        " '**/*.md # --include-fragments=anchor-only'\n"
    )
    mutations = (
        ("codespell run removed", run_step, ""),
        ("codespell run commented", run_step, "      #" + run_step.strip() + "\n"),
        ("lychee fail false", fail_line, "          fail: false\n"),
        ("lychee fail missing", fail_line, ""),
        ("offline flag removed", "--offline ", ""),
        ("anchor flag removed", "--include-fragments=anchor-only ", ""),
        ("lychee action pin changed", LYCHEE_PIN, LYCHEE_OLD_PIN),
        (
            "lychee version comment changed",
            LYCHEE_PIN + " # v2.9.0",
            LYCHEE_PIN + " # v2.8.0",
        ),
        ("lychee version comment removed", " # v2.9.0", ""),
        ("lychee version changed", "lycheeVersion: v0.24.2", "lycheeVersion: v0.23.0"),
        ("codespell pin changed", "codespell==2.4.1", "codespell==2.5.0"),
        ("markdown pin changed", "markdown==3.8", "markdown==3.7"),
        ("trigger path reverted", '      - "**/*.md"', '      - "*.md"'),
        (
            "codespell step continue on error",
            run_step,
            run_step + "        continue-on-error: true\n",
        ),
        (
            "lychee step continue on error",
            lychee_step,
            lychee_step + "        continue-on-error: true\n",
        ),
        ("codespell step if false", run_step, run_step + "        if: false\n"),
        ("lychee step if false", lychee_step, lychee_step + "        if: false\n"),
        (
            "links job continue on error",
            "  links:\n",
            "  links:\n    continue-on-error: true\n",
        ),
        (
            "spell job continue on error",
            "  spell:\n",
            "  spell:\n    continue-on-error: true\n",
        ),
        ("render job if false", "  render:\n", "  render:\n    if: false\n"),
        (
            "codespell pin hidden in comment",
            install_step,
            "      # - run: pip install codespell==2.4.1\n"
            "      - run: pip install codespell==2.5.0\n",
        ),
        ("duplicate fail false", fail_line, fail_line + "          fail: false\n"),
        (
            "lychee step quoted continue on error",
            lychee_step,
            lychee_step + '        "continue-on-error": true\n',
        ),
        (
            "lychee step quoted if false",
            lychee_step,
            lychee_step + "        'if': false\n",
        ),
        (
            "codespell step quoted if false",
            run_step,
            run_step + '        "if": false\n',
        ),
        (
            "codespell step quoted continue on error",
            run_step,
            run_step + "        'continue-on-error': true\n",
        ),
        (
            "links job quoted continue on error",
            "  links:\n",
            '  links:\n    "continue-on-error": true\n',
        ),
        (
            "spell job quoted if false",
            "  spell:\n",
            "  spell:\n    'if': false\n",
        ),
        (
            "render job quoted if false",
            "  render:\n",
            '  render:\n    "if": false\n',
        ),
        (
            "render step quoted continue on error",
            render_step,
            render_step + '        "continue-on-error": true\n',
        ),
        (
            "offline flag only in comment",
            args_line,
            "          args: --no-progress --include-fragments=anchor-only"
            " '**/*.md' # --offline\n",
        ),
        (
            "anchor flag only in comment",
            args_line,
            "          args: --offline --no-progress '**/*.md'"
            " # --include-fragments=anchor-only\n",
        ),
        (
            "quoted duplicate fail false",
            fail_line,
            fail_line + '          "fail": false\n',
        ),
        ("offline flag inside plain scalar", args_line, plain_offline),
        ("anchor flag inside plain scalar", args_line, plain_anchor),
    )
    env = dict(os.environ, DOCS_GUARD_PROBE="1")
    with tempfile.TemporaryDirectory() as tmp:
        for sub in (".github", "tests", "scripts"):
            shutil.copytree(base / sub, Path(tmp) / sub)
        for name in (
            "LICENSE",
            "THIRD_PARTY_NOTICES.md",
            "CONTRIBUTING.md",
            ".pre-commit-config.yaml",
            "Dockerfile",
            *(p.name for p in base.glob("requirements*.txt")),
        ):
            shutil.copy2(base / name, Path(tmp) / name)
        # The CI config checks read the ports declared by the server.
        (Path(tmp) / "src").mkdir()
        shutil.copy2(base / "src" / "server.py", Path(tmp) / "src" / "server.py")
        proc = subprocess.run(
            [sys.executable, "tests/test_ci_config.py"],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, "pristine guard failed: " + proc.stdout
    for label, old, new in mutations:
        with tempfile.TemporaryDirectory() as tmp:
            for sub in (".github", "tests", "scripts"):
                shutil.copytree(base / sub, Path(tmp) / sub)
            for name in (
                "LICENSE",
                "THIRD_PARTY_NOTICES.md",
                "CONTRIBUTING.md",
                ".pre-commit-config.yaml",
                *(p.name for p in base.glob("requirements*.txt")),
            ):
                shutil.copy2(base / name, Path(tmp) / name)
            # The CI config checks read the ports declared by the server.
            (Path(tmp) / "src").mkdir()
            shutil.copy2(base / "src" / "server.py", Path(tmp) / "src" / "server.py")
            workflow = Path(tmp) / ".github" / "workflows" / "docs.yml"
            text = workflow.read_text(encoding="utf-8")
            changed = text.replace(old, new)
            assert changed != text, "probe setup: " + label
            workflow.write_text(changed, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "tests/test_ci_config.py"],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode != 0, label + ": " + proc.stdout
    print("DOCS_GUARD_REJECTION_OK")


def test_release_version_guard():
    text = _workflow("release.yml")
    guard = 'python scripts/check_release_version.py --tag "$GITHUB_REF_NAME"'
    assert text.count(guard) == 2, text.count(guard)
    build_dist = text.split("  build-dist:", 1)[1].split("  publish-pypi:", 1)[0]
    assert build_dist.index(guard) < build_dist.index("python -m build")
    assert "id-token: write" in text
    assert "uses: " + PYPI_PIN + " # release/v1" in text
    assert "pypa/gh-action-pypi-publish@release/v1" not in text

    # A fixed fixture keeps the check independent of the version currently
    # pinned in the repo, which is bumped before a release tag is cut.
    def run(tag):
        return subprocess.run(
            [sys.executable, str(GUARD), "--tag", tag, "--pyproject", str(pyproject)],
            capture_output=True,
            text=True,
        )

    with tempfile.TemporaryDirectory() as tmp:
        pyproject = Path(tmp) / "pyproject.toml"
        pyproject.write_text('[project]\nversion = "0.41.1"\n', encoding="utf-8")

        match = run("v0.41.1")
        assert match.returncode == 0, match.stderr
        assert "RELEASE_VERSION_OK" in match.stdout and "0.41.1" in match.stdout

        mismatch = run("v0.41.2")
        assert mismatch.returncode == 1, mismatch.stdout
        assert "tag does not match pyproject version" in mismatch.stderr
        assert "v0.41.2" in mismatch.stderr and "0.41.1" in mismatch.stderr
        assert not mismatch.stdout

        malformed = run("0.41.1")
        assert malformed.returncode == 1
        assert "v-prefixed version tag" in malformed.stderr
    print("RELEASE_VERSION_GUARD_OK")


def test_release_permissions_are_scoped():
    """#1896: write access and the profile PAT stay where they are used."""
    text = _workflow("release.yml")
    assert re.search(
        r"^permissions:\n  contents: read$", text, re.MULTILINE
    ), "workflow-level permissions are not read-only"
    assert text.count("contents: write") == 1, "contents: write granted more than once"
    assert text.index("contents: write") > text.index(
        "\n  release:\n"
    ), "contents: write is not scoped to the release job"
    assert (
        "    env:\n      PROFILE_DISPATCH_TOKEN:" not in text
    ), "the profile PAT is exposed to the whole release job"
    # #2402: a step's if: cannot read its own env, so the token is checked in
    # an earlier step and the dispatch gates on that step's output.
    token_step = text.split("name: Check profile dispatch token", 1)
    assert len(token_step) == 2, "no step checks the profile PAT"
    check, dispatch = token_step[1].split("name: Refresh agent profile metrics", 1)
    assert (
        "PROFILE_DISPATCH_TOKEN: ${{ secrets.PROFILE_DISPATCH_TOKEN }}" in check
    ), "the token check step does not read the profile PAT"
    assert (
        "env.PROFILE_DISPATCH_TOKEN" not in dispatch
    ), "the dispatch if: reads an env var its own step defines"
    assert (
        "if: steps.profile-token.outputs.present == 'true'" in dispatch
    ), "the dispatch is not gated on the token check"
    assert (
        "GH_TOKEN: ${{ secrets.PROFILE_DISPATCH_TOKEN }}" in dispatch
    ), "the profile PAT is not on the dispatch step"
    print("RELEASE_PERMISSIONS_OK")


def test_release_bundle_assets():
    text = _workflow("release.yml")
    assert re.search(r"^  bundle:\n", text, re.MULTILINE)
    assert "needs: [preflight, tests]" in text
    assert "scripts/build_bundle.py --target" in text
    assert "scripts/smoke_bundle.py --bundle-dir" in text
    assert "needs: [preflight, tests, bundle]" in text
    assert "files: bundles/*" in text
    assert "*.sha256" in text
    for script in (
        "scripts/build_bundle.py",
        "scripts/smoke_bundle.py",
        "scripts/bundle_runtime_hook.py",
    ):
        assert (ROOT / script).is_file(), script
    print("RELEASE_BUNDLE_OK")


def test_release_preflight_gates_publications(root=None):
    base = Path(root) if root is not None else ROOT
    text = (base / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    graph = _release_graph(text)
    expected = {
        "preflight",
        "tests",
        "bundle",
        "release",
        "build-dist",
        "publish-versioned",
        "publish-pypi",
    }
    assert set(graph) == expected, (sorted(graph), sorted(expected))

    publications = (
        "bundle",
        "release",
        "build-dist",
        "publish-versioned",
        "publish-pypi",
    )
    for job in publications:
        assert "preflight" in graph[job], (job, sorted(graph[job]))

    for job in publications:
        seen = set()
        pending = [job]
        reached = False
        while pending:
            current = pending.pop()
            if current == "preflight":
                reached = True
                break
            if current in seen:
                continue
            seen.add(current)
            pending.extend(graph.get(current, ()))
        assert reached, "no path from " + job + " to preflight"

    jobs = _docs_jobs(text)
    preflight = jobs["preflight"]
    lines = preflight["body"] + [line for step in preflight["steps"] for line in step]
    guard = 'run: python scripts/check_release_version.py --tag "$GITHUB_REF_NAME"'
    assert lines.count(guard) == 1, lines
    assert not any("secrets." in line for line in lines), lines
    assert not any(line.startswith("if:") for line in lines), lines
    assert not any(line.startswith("continue-on-error:") for line in lines), lines
    assert "timeout-minutes: 5" in preflight["body"], preflight["body"]
    assert 'tags: ["v*"]' in text and "branches:" not in text

    build_steps = [line for step in jobs["build-dist"]["steps"] for line in step]
    assert guard in build_steps, "build-dist lost its defensive check"
    build_at = next(
        index
        for index, line in enumerate(build_steps)
        if line.startswith("python -m build")
    )
    assert build_steps.index(guard) < build_at

    pypi_steps = [line for step in jobs["publish-pypi"]["steps"] for line in step]
    assert guard not in pypi_steps, "the publishing job still runs repository code"
    assert not any(line.startswith("uses: actions/checkout@") for line in pypi_steps)
    assert not any(line.startswith("python -m build") for line in pypi_steps)
    assert any(
        line.startswith("uses: actions/download-artifact@") for line in pypi_steps
    ), "publish-pypi does not consume the built artifact"

    # #1697: PyPI files are immutable, so a failed bundle must not consume
    # the version. Publishing waits for the release job, which waits for the
    # bundle matrix.
    assert "release" in graph["publish-pypi"], graph["publish-pypi"]
    assert "build-dist" in graph["publish-pypi"], graph["publish-pypi"]
    assert "bundle" in graph["release"], graph["release"]

    # #1698: the build uses the same pinned toolchain the offline wheel smoke
    # uses, not a fresh resolution.
    build_dist = text.split("  build-dist:", 1)[1].split("  publish-pypi:", 1)[0]
    install = re.search(r"pip install ([^\n]*)", build_dist).group(1)
    for pin in ("build==1.6.1", "setuptools==78.1.0", "twine=="):
        assert pin in install, (pin, install)
    assert "python -m build --no-isolation" in build_dist, "backend resolved fresh"
    print("RELEASE_PREFLIGHT_GRAPH_OK")


def test_bundle_target_architecture():
    """#1344: a target must match the host architecture, not just its OS."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import build_bundle
    finally:
        sys.path.pop(0)
    cases = (
        ("Darwin", "x86_64", "macos-arm64", False),
        ("Darwin", "arm64", "macos-arm64", True),
        ("Windows", "AMD64", "windows-x86_64", True),
        ("Linux", "aarch64", "linux-x86_64", False),
        ("Linux", "x86_64", "linux-x86_64", True),
    )
    for system, machine, target, allowed in cases:
        with (
            patch.object(build_bundle.platform, "system", return_value=system),
            patch.object(build_bundle.platform, "machine", return_value=machine),
        ):
            if allowed:
                build_bundle.check_target(target)
            else:
                try:
                    build_bundle.check_target(target)
                except SystemExit as exc:
                    assert "needs" in str(exc), exc
                else:
                    raise AssertionError(f"{system} {machine} accepted {target}")
    print("BUNDLE_TARGET_ARCH_OK")


def test_bundle_ships_license():
    """#1629: the binary bundle carries the license and third-party notices."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import build_bundle
    finally:
        sys.path.pop(0)
    with tempfile.TemporaryDirectory() as tmp:
        dist = Path(tmp)
        exe = dist / "small-text-mmo"
        exe.write_bytes(b"exe")
        with patch.object(build_bundle, "DIST", dist):
            build_bundle.package(exe, "test-target", "0.0.0")
        zip_path = dist / "small-text-mmo-0.0.0-test-target.zip"
        with zipfile.ZipFile(zip_path) as archive:
            names = set(archive.namelist())
            for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
                assert name in names, (name, names)
                assert archive.read(name) == (ROOT / name).read_bytes(), name
    print("BUNDLE_NOTICES_OK")


def _job_display_names(text):
    """Expand every job's display name, matrix versions included."""
    jobs = {}
    job = None
    started = False
    in_matrix = False
    for line in text.splitlines():
        if line == "jobs:":
            started = True
            continue
        if not started:
            continue
        header = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if header:
            job = header.group(1)
            jobs[job] = {"name": None, "matrix": {}}
            in_matrix = False
            continue
        if job is None:
            continue
        if re.match(r"^      matrix:\s*$", line):
            in_matrix = True
            continue
        if in_matrix:
            entry = re.match(r"^        ([A-Za-z0-9_-]+):\s*(.*)$", line)
            if entry:
                key, value = entry.group(1), entry.group(2).strip()
                if value.startswith("[") and value.endswith("]"):
                    jobs[job]["matrix"][key] = [
                        item.strip().strip("'\"")
                        for item in value[1:-1].split(",")
                        if item.strip()
                    ]
                else:
                    jobs[job]["matrix"][key] = [value]
                continue
            if line.strip() and not line.startswith("      "):
                in_matrix = False
        name = re.match(r"^    name:\s*(.+)$", line)
        if name:
            jobs[job]["name"] = name.group(1).strip()
    expanded = set()
    for job, entry in jobs.items():
        name = entry["name"] or job
        for key in entry["matrix"]:
            assert "${{ matrix." + key + " }}" in name, (
                job + ": matrix key " + key + " missing from the job name, so "
                "GitHub appends its values to the check name"
            )
        if "python-version" in entry["matrix"]:
            for version in entry["matrix"]["python-version"]:
                expanded.add(name.replace("${{ matrix.python-version }}", version))
        else:
            expanded.add(name)
    return expanded


def test_required_checks_match_job_names():
    """#1631: the ruleset contexts are exactly the job names that report."""
    protection = (ROOT / "scripts" / "enable-protection.sh").read_text(encoding="utf-8")
    block = protection.split('"required_status_checks": [', 1)[1].split("]", 1)[0]
    contexts = set(re.findall(r'"context":\s*"([^"]+)"', block))
    assert contexts, "no required contexts parsed from enable-protection.sh"
    expected = set()
    for workflow in ("tests.yml", "docker.yml"):
        expected |= _job_display_names(_workflow(workflow))
    assert contexts == expected, (
        "required checks drifted: missing",
        sorted(expected - contexts),
        "stale",
        sorted(contexts - expected),
    )
    print("REQUIRED_CHECKS_OK")


def test_protection_script_resolves_ruleset():
    """#1345: the ruleset is found by name, then updated or created."""
    text = (ROOT / "scripts" / "enable-protection.sh").read_text(encoding="utf-8")
    assert "23552101" not in text
    assert 'gh api "repos/$REPO/rulesets?per_page=100"' in text
    assert '--method PUT "repos/$REPO/rulesets/$RULESET_ID"' in text
    assert '--method POST "repos/$REPO/rulesets"' in text
    print("PROTECTION_SCRIPT_OK")


def test_soak_gate_follows_agents():
    """#1427: a dispatch with fewer agents keeps a reachable gate."""
    text = _workflow("soak.yml")
    assert re.search(r"^      min_agents:$", text, re.MULTILINE), "input missing"
    assert "--min-agents 40" not in text, "gate still hardcoded"
    assert "AGENTS: ${{ inputs.agents || '50' }}" in text, "agents not in env"
    assert "MIN_AGENTS: ${{ inputs.min_agents }}" in text, "min_agents not in env"
    assert "DURATION: ${{ inputs.duration || '3600' }}" in text, "duration not in env"
    # Inputs are shell data: interpolating them into the script text would run
    # whatever a crafted dispatch value contains.
    assert len(re.findall(r"\$\{\{ inputs\.", text)) == 3, "inputs outside env"
    assert "github.event.inputs" not in text, "inputs reachable outside env"
    assert "inputs[" not in text, "inputs reachable outside env"
    outside_env = "\n".join(
        line
        for line in text.splitlines()
        if not line.strip().startswith(("AGENTS:", "MIN_AGENTS:", "DURATION:"))
    )
    assert "${{ inputs." not in outside_env, "an input is interpolated outside env"
    for check in (
        'case "$AGENTS" in',
        'case "$DURATION" in',
        'case "$MIN_AGENTS" in',
        "10#",
    ):
        assert check in text, check
    assert "agents * 4 / 5" in text, "proportional default missing"
    # #1894: the argument must be the computed value, not just some number.
    assert '--min-agents "$min"' in text, "gate is not the computed minimum"
    assert 'if [ "$min" -lt 1 ]; then min=1; fi' in text, "no positive floor"
    print("SOAK_GATE_OK")


def test_playwright_cache_saves_only_on_master():
    """A browser cache copy per branch is what filled the 10 GB Actions cap."""
    jobs = _docs_jobs(_active_lines(_workflow("tests.yml")))
    steps = jobs["node-harness"]["steps"]

    def matching(action):
        return [
            step
            for step in steps
            if any(line.startswith("uses: actions/" + action + "@") for line in step)
        ]

    assert not matching("cache"), "combined cache action saves on every branch"
    restore = matching("cache/restore")
    save = matching("cache/save")
    assert len(restore) == 1, len(restore)
    assert len(save) == 1, len(save)
    guard = " ".join(save[0])
    assert "refs/heads/master" in guard, guard
    assert "cache-hit" in guard, guard
    print("PLAYWRIGHT_CACHE_OK")


def test_workflows_declare_minimal_permissions():
    """An unset permissions block grants the repository's default token."""
    for name in WORKFLOWS:
        assert re.search(r"^permissions:", _workflow(name), re.MULTILINE), (
            name + " declares no permissions"
        )
    for name in ("tests.yml", "soak.yml"):
        assert re.search(
            r"^permissions:\n  contents: read$", _workflow(name), re.MULTILINE
        ), (name + " does not narrow to contents: read")
    print("PERMISSIONS_OK")


def _automerge_gate(text):
    """The automerge job's if: block, or None when the job cannot run."""
    match = re.search(r"^    if: >-\n((?:      .+\n)+)", text, re.MULTILINE)
    return match.group(1) if match else None


def test_pre_commit_pins_match_ci():
    """A hook on a different black/ruff version than CI hides its failures."""
    pre = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    revs = dict(re.findall(r"- repo: (\S+)\n    rev: (\S+)", pre))
    tests = _workflow("tests.yml")
    black = revs["https://github.com/psf/black"]
    ruff = revs["https://github.com/astral-sh/ruff-pre-commit"].lstrip("v")
    assert f"black=={black}" in tests, black
    assert f"ruff=={ruff}" in tests, ruff
    hooks = revs["https://github.com/pre-commit/pre-commit-hooks"]
    assert re.fullmatch(r"v\d+\.\d+\.\d+", hooks), hooks
    print("PRE_COMMIT_PINS_OK")


def test_automerge_uses_a_public_repo_trigger():
    """#1820: pull_request_target is blocked, and PR code must not run."""
    text = _active_lines(_workflow("automerge.yml"))
    assert "pull_request_target" not in text, "blocked trigger is back"
    assert re.search(r"^  workflow_run:$", text, re.MULTILINE), "trigger missing"
    # workflow_run holds a write token: never check out or execute the PR.
    assert "actions/checkout" not in text, "automerge checks out PR code"
    # #1893: the job gate must actually run, and only for a successful PR run.
    gate = _automerge_gate(text)
    assert gate, "automerge job has no if: gate"
    for token in (
        "github.event.workflow_run.event == 'pull_request'",
        "github.event.workflow_run.conclusion == 'success'",
        "github.event.workflow_run.pull_requests[0].number",
    ):
        assert token in gate, token
    # The gate holds a write token, so every condition must be AND-joined:
    # an OR would let a failed Tests run through.
    lines = [line.strip() for line in gate.splitlines() if line.strip()]
    assert all(line.endswith("&&") for line in lines[:-1]), gate
    assert not lines[-1].endswith("&&"), gate
    assert not any("||" in line for line in lines), gate
    disabled = re.sub(
        r"^    if: >-\n(?:      .+\n)+",
        "    if: false\n",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    assert _automerge_gate(disabled) is None, "a disabled job still passes"
    # The run holds a write token, so it may only act on the tested head of a
    # Dependabot patch/minor PR, and anything else must be left alone.
    assert 'if [ "$author" != "dependabot[bot]" ]' in text, "author check missing"
    assert 'if [ "$head" != "$SHA" ]' in text, "tested-head check missing"
    assert "version-update:semver-(patch|minor)" in text, "update type not parsed"
    assert "grep -vE" in text, "update type is not fail-closed"
    assert "gh pr merge --auto" in text, "auto-merge step missing"
    print("AUTOMERGE_TRIGGER_OK")


def test_automerge_commit_guard_fails_closed():
    """#2408: a failed commits API call must not look like a clean PR."""
    text = _active_lines(_workflow("automerge.yml"))
    assert "if ! authors=$(gh api" in text, "commits API failure is not checked"
    assert (
        "others=$(printf '%s\\n' \"$authors\" | grep -v '^dependabot\\[bot\\]$' || true)"
        in text
    ), "the author filter no longer runs on the captured list"
    assert (
        "--jq '.[].author.login' | grep" not in text
    ), "the commits API call is piped into grep, so its failure is swallowed"
    print("AUTOMERGE_COMMIT_GUARD_OK")


def test_windows_subset_runs_the_platform_suites():
    """Windows bundles ship, so the platform gets at least an advisory run."""
    text = _workflow("windows.yml")
    assert "runs-on: windows-latest" in text
    for script in (
        "test_server_unit.py",
        "test_data_dir.py",
        "test_durable_state.py",
        "test_durable_matrix.py",
        "test_escrow_persistence.py",
    ):
        assert f"python tests/{script}" in text, script
    print("WINDOWS_SUBSET_OK")


def test_ml_env_targets_the_server_ports():
    """#2493: test_env must connect to the ports the live job starts."""
    server = (ROOT / "src" / "server.py").read_text(encoding="utf-8")
    ports = dict(
        re.findall(r"^(PORT|GM_PORT|HTTP_PORT) = (\d+)$", server, re.MULTILINE)
    )
    assert ports == {"PORT": "8765", "GM_PORT": "8767", "HTTP_PORT": "8766"}, ports
    env = (ROOT / "tests" / "test_env.py").read_text(encoding="utf-8")
    assert f'ws://127.0.0.1:{ports["PORT"]}' in env, "game port drifted"
    assert f'ws://127.0.0.1:{ports["GM_PORT"]}' in env, "GM port drifted"
    live = _active_lines(_workflow("tests.yml"))
    assert f'http://127.0.0.1:{ports["HTTP_PORT"]}/health' in live, "health drifted"
    print("ML_ENV_PORTS_OK")


def _live_env_isolation_problems(text):
    """Reasons the live job shares test_live's server with test_env (#2493)."""
    jobs = _docs_jobs(_active_lines(text))
    steps = ["\n".join(step) for step in jobs["live"]["steps"]]

    def positions(command):
        return [index for index, step in enumerate(steps) if command in step]

    live, env = positions("python tests/test_live.py"), positions(
        "python tests/test_env.py"
    )
    if len(live) != 1 or len(env) != 1:
        return [f"test_live steps {live}, test_env steps {env}"]
    if live[0] > env[0]:
        return ["test_env runs before test_live"]
    problems = []
    restarts = [
        step for step in steps[live[0] + 1 : env[0]] if "TEXTMMO_DATA_DIR=" in step
    ]
    if len(restarts) != 1:
        return [f"server restarts between the suites: {len(restarts)}"]
    restart = restarts[0]
    directory = re.search(r'TEXTMMO_DATA_DIR="\$PWD/([^"]+)"', restart)
    if not directory:
        problems.append("the fresh data dir is not under the workspace")
    else:
        name = directory.group(1)
        if f"rm -rf {name}" not in restart:
            problems.append("the env data dir is not reset")
        if f"mkdir -p {name}" not in restart:
            problems.append("the env data dir is not recreated")
    if "pid=$(cat server.pid)" not in restart:
        problems.append("the old server pid is not read")
    if 'kill "$pid"' not in restart:
        problems.append("the old server is not stopped")
    elif restart.index('kill "$pid"') > restart.index("src/server.py"):
        problems.append("the new server starts before the old one stops")
    if "8766/health" not in steps[env[0] - 1]:
        problems.append("test_env connects without waiting for the new server")
    return problems


def test_live_env_gets_a_fresh_server():
    """#2493: test_live drains the treasury that test_env heals from."""
    text = _workflow("tests.yml")
    steps = _docs_jobs(_active_lines(text))["live"]["steps"]
    start = [
        step
        for step in steps
        if any("nohup python src/server.py > server.ci.log" in line for line in step)
    ]
    assert len(start) == 1, start
    assert "echo $! > server.pid" in start[0], start[0]
    assert not _live_env_isolation_problems(text), _live_env_isolation_problems(text)
    # Dropping the restart must fail the pin, not silently share the server.
    regressed = re.sub(
        r"      - name: Restart the server on a fresh data dir.*?(?=      - name: Wait)",
        "",
        text,
        count=1,
        flags=re.DOTALL,
    )
    assert regressed != text, "probe setup: restart step not found"
    assert _live_env_isolation_problems(regressed), "a missing restart still passes"
    print("LIVE_ENV_ISOLATION_OK")


if __name__ == "__main__":
    test_every_job_has_timeout()
    test_test_branch_triggers()
    test_concurrency_dedupes_push_and_pr_runs()
    test_setup_python_restores_the_pip_cache()
    test_contributing_branch_prefixes_are_watched()
    test_dependabot_ecosystems()
    test_dependabot_groups_codeql()
    test_labeler_area_ci()
    test_no_mutable_branch_refs()
    test_actions_are_pinned_to_shas()
    test_offline_covers_policy_budget_and_wheel()
    test_training_lock_is_hashed_and_verified()
    test_persistence_runs_torch_halves()
    test_pip_audit_covers_every_requirements_file()
    test_every_test_script_is_wired()
    test_offline_runner_matches_workflow()
    test_offline_runner_replays_with_our_interpreter()
    test_offline_runner_docs_name_what_it_skips()
    test_soak_gate_follows_agents()
    test_playwright_cache_saves_only_on_master()
    test_workflows_declare_minimal_permissions()
    test_pre_commit_pins_match_ci()
    test_automerge_uses_a_public_repo_trigger()
    test_automerge_commit_guard_fails_closed()
    test_docs_check_names_and_pins()
    test_docs_workflow_yaml()
    test_docs_normalization_matches_yaml()
    if not os.environ.get("DOCS_GUARD_PROBE"):
        test_docs_guard_rejects_disabled_checks()
    test_release_version_guard()
    test_release_permissions_are_scoped()
    test_release_bundle_assets()
    test_release_preflight_gates_publications()
    test_bundle_target_architecture()
    test_bundle_ships_license()
    test_required_checks_match_job_names()
    test_protection_script_resolves_ruleset()
    test_windows_subset_runs_the_platform_suites()
    test_ml_env_targets_the_server_ports()
    test_live_env_gets_a_fresh_server()
    print("CI_CONFIG_OK")

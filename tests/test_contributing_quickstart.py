"""CONTRIBUTING quickstart commands run in the documented setup (#2378, #2379).

Run from the repo root:  python tests/test_contributing_quickstart.py

The guide is the first command a contributor copies, so every `--scripted`
example is checked against the real argparse choices, and the Lane 2 eval
command must name the training requirements it needs for the torch import.
"""

import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUIDE = ROOT / "CONTRIBUTING.md"


def lane2_section(text):
    start = text.index("## Lane 2")
    end = text.find("\n## ", start + 1)
    return text[start:] if end < 0 else text[start:end]


def scripted_commands(text):
    commands = []
    for line in text.splitlines():
        for match in re.finditer(r"`([^`]*ml_botfarm\.py[^`]*)`", line):
            command = match.group(1)
            if "--scripted" in command:
                commands.append(command)
    return commands


def test_scripted_examples_carry_a_role():
    commands = scripted_commands(GUIDE.read_text(encoding="utf-8"))
    assert commands, "CONTRIBUTING shows no --scripted example; the probe is stale"
    for command in commands:
        argv = shlex.split(command)
        script = next(i for i, arg in enumerate(argv) if arg.endswith("ml_botfarm.py"))
        index = argv.index("--scripted")
        assert index + 1 < len(argv), f"bare --scripted in {command!r}"
        role = argv[index + 1]
        assert not role.startswith("-"), f"bare --scripted in {command!r}"
        probe = subprocess.run(
            [sys.executable, *argv[script : index + 2], "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert (
            probe.returncode == 0
        ), f"{command!r} is rejected by the CLI: {probe.stderr.strip()}"
    print(f"CONTRIBUTING_SCRIPTED_OK ({len(commands)} command(s))")


def test_lane2_eval_names_its_dependencies():
    section = lane2_section(GUIDE.read_text(encoding="utf-8"))
    assert "torch_agents/eval.py" in section
    assert "requirements-train.txt" in section, (
        "Lane 2 runs eval.py, which imports torch, but never names "
        "requirements-train.txt"
    )
    print("CONTRIBUTING_EVAL_DEPS_OK")


def main():
    test_scripted_examples_carry_a_role()
    test_lane2_eval_names_its_dependencies()
    return 0


if __name__ == "__main__":
    sys.exit(main())

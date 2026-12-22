"""Run the offline CI test suites locally.

The test list is read from the offline job in .github/workflows/tests.yml,
so a local run executes the same `python tests/...` steps as CI and cannot
drift. It does not replay the rest of that job: the wheel build, the wheel
install, the console-script smoke and the top-level import check run only in
CI. Install the job's dependencies first:

    pip install -r requirements.txt
    pip install build==1.6.1 setuptools==78.1.0 pyyaml==6.0.3

Usage:
    python scripts/run_offline_tests.py              # every offline suite
    python scripts/run_offline_tests.py --list       # print the commands
    python scripts/run_offline_tests.py market       # only matching suites
    python scripts/run_offline_tests.py --keep-going # do not stop on failure
"""

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"
# One run step as YAML executes it: a single-line python tests command
# without shell syntax. An env prefix, a pipeline or an expression cannot
# be replayed locally, so it stays unmatched and the wiring guard fails
# loudly (#1788).
RUN_STEP = re.compile(
    r"^      - run: (python tests/[^\s&|;<>()$#`{}]+(?: [^\s&|;<>()$#`{}]+)*)$",
    re.MULTILINE,
)


def offline_commands(text):
    start = text.find("  offline:")
    end = text.find("\n  live:", start + 1)
    if start < 0 or end < 0:
        return []
    return RUN_STEP.findall(text[start:end])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="print commands and exit")
    parser.add_argument(
        "--keep-going", action="store_true", help="run the rest after a failure"
    )
    parser.add_argument("filters", nargs="*", help="only commands containing a filter")
    args = parser.parse_args(argv)
    commands = offline_commands(WORKFLOW.read_text(encoding="utf-8"))
    if not commands:
        print("no offline commands found in " + str(WORKFLOW))
        return 1
    if args.filters:
        commands = [c for c in commands if any(f in c for f in args.filters)]
        if not commands:
            print("no offline command matches: " + " ".join(args.filters))
            return 1
    if args.list:
        print("\n".join(commands))
        return 0
    failed = []
    for command in commands:
        print("+ " + command, flush=True)
        argv = shlex.split(command)
        # CI's python token is the job's interpreter; here it is ours, so a
        # host with only python3 still runs (#2396). --list stays unchanged.
        if argv and argv[0] == "python":
            argv[0] = sys.executable
        code = subprocess.call(argv, cwd=ROOT)
        if code:
            failed.append(command)
            if not args.keep_going:
                break
    if failed:
        print("\nFAILED:")
        for command in failed:
            print("  " + command)
        return 1
    print("\nOFFLINE_SUITE_OK (%d commands)" % len(commands))
    return 0


if __name__ == "__main__":
    sys.exit(main())

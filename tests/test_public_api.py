"""The 1.0 public API contract (#2301).

Pins every export the wiki's Reference-Public-API page documents: the
module, the name, and either the ``inspect.signature`` of a callable or the
value type of a constant. The golden lives in
``tests/public_api_expected.json``.

An addition passes. A removed name, a changed parameter list or a changed
default fails with the name and both signatures.

Update rule: the snapshot changes only in a major release. From the repo
root run ``python tests/test_public_api.py --update`` and commit the golden
with the release. A 1.x fix that must change a signature is a bug in the
1.0 plan, not a snapshot edit.
"""

import importlib
import inspect
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

GOLDEN = os.path.join(ROOT, "tests", "public_api_expected.json")
NO_SIGNATURE = "<no signature>"


def describe(obj):
    if callable(obj):
        try:
            signature = str(inspect.signature(obj))
        except (TypeError, ValueError):
            signature = NO_SIGNATURE
        return {
            "kind": "class" if inspect.isclass(obj) else "callable",
            "signature": signature,
        }
    return {"kind": "constant", "type": type(obj).__name__}


def split(key):
    module, _, name = key.rpartition(".")
    return module, name


def current_surface(keys):
    """Describe each key; a module that cannot import is reported, not raised."""
    surface = {}
    skipped = {}
    modules = {}
    for key in keys:
        module, name = split(key)
        if module not in modules:
            try:
                modules[module] = importlib.import_module(module)
            except ModuleNotFoundError as exc:
                if not module.startswith("torch_agents") or exc.name != "torch":
                    raise
                modules[module] = None
                skipped[module] = exc.name
        mod = modules[module]
        if mod is None:
            continue
        if not hasattr(mod, name):
            surface[key] = None
            continue
        surface[key] = describe(getattr(mod, name))
    return surface, skipped


def additions(golden):
    names = []
    for module in sorted({split(key)[0] for key in golden}):
        try:
            mod = importlib.import_module(module)
        except ModuleNotFoundError:
            continue
        for name in getattr(mod, "__all__", ()):
            key = f"{module}.{name}"
            if key not in golden:
                names.append(key)
    return names


def render(entry):
    if entry["kind"] == "constant":
        return f"constant {entry['type']}"
    return f"{entry['kind']} {entry['signature']}"


def load_golden():
    with open(GOLDEN, encoding="utf-8") as f:
        return json.load(f)["entries"]


def write_golden(entries):
    payload = {
        "_comment": (
            "The documented public surface. Regenerate with "
            "python tests/test_public_api.py --update, and only in a major "
            "release: see tests/test_public_api.py."
        ),
        "entries": dict(sorted(entries.items())),
    }
    with open(GOLDEN, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
        f.write("\n")


def update():
    golden = load_golden()
    keys = set(golden)
    for module in sorted({split(key)[0] for key in golden}):
        try:
            mod = importlib.import_module(module)
        except ModuleNotFoundError:
            continue
        keys.update(f"{module}.{name}" for name in getattr(mod, "__all__", ()))
    surface, skipped = current_surface(sorted(keys))
    entries = {key: value for key, value in surface.items() if value is not None}
    for key, value in golden.items():
        if split(key)[0] in skipped:
            entries[key] = value
    for module, missing in sorted(skipped.items()):
        print(f"SKIP {module} (missing {missing})")
    write_golden(entries)
    print(f"PUBLIC_API_UPDATED {GOLDEN} ({len(entries)} entries)")


def check():
    golden = load_golden()
    surface, skipped = current_surface(sorted(golden))
    for module, missing in sorted(skipped.items()):
        print(f"SKIP {module} (missing {missing})")
    problems = []
    for key, old in sorted(golden.items()):
        if key not in surface:
            continue
        new = surface[key]
        if new is None:
            problems.append(f"{key}: removed (was {render(old)})")
        elif new != old:
            problems.append(
                f"{key}: changed\n  old: {render(old)}\n  new: {render(new)}"
            )
    for key in additions(golden):
        print(f"ADDITION {key} (allowed)")
    if problems:
        print("\n".join(problems))
        print(f"PUBLIC_API_FAILED ({len(problems)} problem(s))")
        return 1
    print(f"PUBLIC_API_OK ({len(golden)} entries pinned)")
    return 0


if __name__ == "__main__":
    if "--update" in sys.argv[1:]:
        update()
    else:
        raise SystemExit(check())

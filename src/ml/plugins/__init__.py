"""Agent plugins: every agent ships as a plugin; built-ins live here.

A plugin is a policy plus metadata. Learned policies implement
``act(obs, agent_id, mask)``; scripted policies implement
``select(env)`` instead. :meth:`AgentPlugin.make_policy` builds the
supervisor closure for either style (3-arg vs 4-arg -- the supervisor
probes arity and passes what the policy accepts).

Built-ins (all usable from ``--slot`` today, no extra installs):

- ``linear`` -- linear-Q checkpoint, epsilon-greedy
- ``torch`` -- DQN checkpoint, epsilon-greedy (needs torch)
- ``gather`` / ``dungeon`` / ``market`` / ``commissioner``
  -- scripted behavior-tree baselines (no learning)
- ``det_baseline`` -- deterministic heuristic arm for comparison and reward checks

External plugins live in ``--plugin-dir``: any ``*.py`` file defining
``AgentPlugin`` subclasses decorated with :func:`register` is picked up
by :func:`discover`::

    from ml.plugins import AgentPlugin, register

    @register
    class MyBot(AgentPlugin):
        name = "mybot"
        agent_type = "custom"

        @classmethod
        def config_schema(cls):
            return {"epsilon": {"type": float, "default": 0.1,
                                "help": "exploration rate"}}

        def act(self, obs, agent_id, mask=None):
            ...
"""

import hashlib
import importlib
import importlib.util
import math
import os
import pkgutil
import string
import subprocess
import sys
import threading

try:
    from ..root_paths import asset_root
except ImportError:  # flat import as the plugins package
    from root_paths import asset_root

try:
    from ..child_proc import code_argv
except ImportError:  # flat import as the plugins package
    from child_proc import code_argv

REGISTRY = {}  # plugin name -> AgentPlugin subclass

# Drop-in module names whose admission was abandoned on a timeout. The worker
# thread cannot be stopped, so a late import may still reach register(); this
# set keeps it from re-entering the registry after its plugin was rejected.
_ABANDONED_MODULES = set()

_BUILTINS = ("linear", "torch_plugin", "scripted", "det_baseline")

# The plugin API version this build implements. A plugin declares its own
# ``api_version``; 1.0 pins both at 1, and admission refuses another major.
PLUGIN_API_VERSION = 1

__all__ = [
    "KNOWN_AGENT_TYPES",
    "PLUGIN_API_VERSION",
    "REGISTRY",
    "AgentPlugin",
    "discover",
    "get",
    "instantiate",
    "load_plugins",
    "manifest_problems",
    "parse_slot",
    "register",
]


def _apply_type(value, kind):
    """Apply a schema type or converter to one config value.

    A schema may declare any callable, and isinstance() only accepts a type.
    A converter function is therefore called rather than tested for a match.
    Converter functions run on every non-None value, including already-coerced ones.
    """
    try:
        matched = isinstance(value, kind)
    except TypeError:
        matched = False
    if matched:
        return value
    if kind is bool and isinstance(value, str):
        # A quoted dashboard string keeps its text, but a bool knob still
        # reads it the way parse_slot's bare true/false did.
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    return kind(value)


class AgentPlugin:
    """One agent kind. Subclass + :func:`register` to add a new one.

    ``api_version`` is the plugin API version, not a plugin release number.
    ``PLUGIN_API_VERSION`` is the version this build implements; 1.0 pins it
    at 1 and admission refuses a plugin that declares another major. The v1
    surface is the members below plus the manifest fields admission checks.
    """

    name = "base"
    agent_type = "base"  # registry family (drives per-type status/PBT)
    api_version = PLUGIN_API_VERSION

    @classmethod
    def config_schema(cls):
        """{param: {"type": callable, "default": value, "help": str}}."""
        return {}

    def __init__(self, **config):
        schema = self.config_schema()
        hint = f" (schema: {sorted(schema)})"
        unknown = set(config) - set(schema)
        if unknown:
            raise ValueError(
                f"unknown config for plugin {self.name!r}: {sorted(unknown)}{hint}"
            )
        for key, spec in schema.items():
            value = config.get(key, spec.get("default"))
            coerce = spec.get("type")
            if value is not None and coerce is not None:
                if isinstance(value, float) and not math.isfinite(value):
                    # inf and nan must never reach a numeric knob, and the
                    # int() conversion would raise OverflowError first.
                    raise ValueError(
                        f"bad config {key}={value!r} for plugin "
                        f"{self.name!r}: must be finite{hint}"
                    )
                try:
                    value = _apply_type(value, coerce)
                except (TypeError, ValueError, OverflowError) as e:
                    raise ValueError(
                        f"bad config {key}={value!r} for plugin "
                        f"{self.name!r}: {e}{hint}"
                    ) from e
                if isinstance(value, float) and not math.isfinite(value):
                    # A converter can still produce nan or inf from a
                    # finite input; refuse that too (#1983).
                    raise ValueError(
                        f"bad config {key}={value!r} for plugin "
                        f"{self.name!r}: must be finite{hint}"
                    )
            setattr(self, key, value)

    def on_episode_end(self, info):
        """Optional hook after each episode (logging, schedules)."""

    def reward(self, signals):
        """Optional per-step reward hook (#68). Called from inside
        ``env.step()`` as ``hook(signals)`` with the per-step signal dict
        (the same names a ``reward_formula`` may use -- see
        ``ml.reward_dsl.reference()``); returns a float reward, or None
        to abstain.

        This is the researcher-injected-Python half of #68: anything the
        expression language cannot express belongs here. Exceptions never
        propagate and a non-finite result is refused -- the step keeps the
        reward it would otherwise have given and the env counts the
        failure (see ``info["custom_reward_errors"]``), so a bad hook
        degrades a reward curve instead of ending an overnight run.

        Base default: abstain, leaving the formula/mode reward in place.
        """
        return

    goal_dim = None  # reserved goal-vector width (None = ignores goals);
    # no code reads it yet, slice 6/6 wires goal-conditioned policies in.

    def learn(self, prev_obs, action, reward, next_obs, done, next_mask=None):
        """Per-step learning hook (#292, slice 5/6). Called by the
        supervisor after every env step as
        ``hook(prev_obs, action, reward, next_obs, done, next_mask)``;
        returns a loss-ish float or None. Base default: no learning
        (scripted policies). Exceptions never propagate (supervisor guards)."""
        return None  # noqa: RET501 - documented as "returns None or a float"

    def save(self, path):
        """Persist learned weights. Base default: nothing to save."""
        return False

    def load(self, path):
        """Reload learned weights. Base default: nothing to load."""
        return False

    def act(self, obs, agent_id, mask=None):
        """Learned-style policy: return an action index."""
        raise NotImplementedError

    def select(self, env):
        """Scripted-style policy: return an action index from the env."""
        raise NotImplementedError

    def make_policy(self):
        """Build the supervisor closure for whichever style is defined."""
        if type(self).select is not AgentPlugin.select:
            return lambda obs, aid, mask, env: self.select(env)
        return lambda obs, aid, mask=None: self.act(obs, aid, mask)


class DuplicatePluginError(ValueError):
    """A drop-in registered a name the registry already holds."""


def register(plugin_cls):
    """Class decorator enrolling a plugin under its ``name``."""
    if plugin_cls.__module__ in _ABANDONED_MODULES:
        # A timed-out admission left this import running on a daemon thread;
        # it must not publish itself after load_plugins reported it rejected.
        raise ValueError(
            f"plugin {plugin_cls.name!r} was abandoned after an admission timeout"
        )
    if not plugin_cls.name or plugin_cls.name == "base":
        raise ValueError(f"plugin {plugin_cls} needs a unique name")
    if plugin_cls.name in REGISTRY:
        raise DuplicatePluginError(f"duplicate plugin name: {plugin_cls.name!r}")
    REGISTRY[plugin_cls.name] = plugin_cls
    return plugin_cls


def _import_builtins():
    for mod in _BUILTINS:
        try:
            importlib.import_module(f"{__name__}.{mod}")
        except ImportError:
            if mod != "torch_plugin":
                raise
            # optional dependency (e.g. torch) missing


_DROPIN_PREFIX = "_ml_dropin_"


def _dropin_module_name(plugin_dir, mod_name):
    """Private module name for one drop-in file.

    A bare name resolves to whatever the process already imported, so a
    drop-in called ``json.py`` used to load the stdlib module and register
    nothing (#1703). The directory digest keeps same-named files from
    different plugin directories apart.
    """
    digest = hashlib.sha1(os.path.abspath(plugin_dir).encode("utf-8")).hexdigest()[:8]
    return f"{_DROPIN_PREFIX}{digest}_{mod_name}"


def _dropin_target(plugin_dir, mod):
    """File the loader executes for one pkgutil entry (a package's __init__)."""
    if mod.ispkg:
        return os.path.join(plugin_dir, mod.name, "__init__.py")
    return os.path.join(plugin_dir, f"{mod.name}.py")


def _same_file(left, right):
    if not left or not right:
        return False
    try:
        return os.path.samefile(left, right)
    except OSError:
        return os.path.abspath(left) == os.path.abspath(right)


def _import_dropin(plugin_dir, mod):
    """Import one drop-in under a private name, exactly once.

    The file may already have run as a sibling import from another drop-in,
    under its bare name; executing it again would duplicate module state and
    trip the duplicate-name refusal (#1703 review). The private name is cached
    too, so a second discover() is a no-op instead of a second registration
    (#1705 review).
    """
    path = _dropin_target(plugin_dir, mod)
    name = _dropin_module_name(plugin_dir, mod.name)
    existing = sys.modules.get(mod.name)
    if existing is not None and _same_file(getattr(existing, "__file__", None), path):
        sys.modules.setdefault(name, existing)
        return
    if name in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        name,
        path,
        # A package's __init__ needs its directory as the search location for
        # its submodules, exactly as a normal package import would set it.
        submodule_search_locations=[os.path.dirname(path)] if mod.ispkg else None,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    # A later sibling import of this file reuses it instead of running it a
    # second time; a real module of the same name (stdlib json) keeps its slot.
    sys.modules.setdefault(mod.name, module)


def discover(plugin_dir=None):
    """Import built-ins plus every ``*.py`` in ``plugin_dir``.

    Returns the registry dict. Import errors in external files propagate
    (a broken plugin should fail loudly, not vanish silently)."""
    _import_builtins()
    if plugin_dir:
        plugin_dir = os.path.abspath(plugin_dir)
        sys.path.insert(0, plugin_dir)
        for mod in pkgutil.iter_modules([plugin_dir]):
            _import_dropin(plugin_dir, mod)
    return REGISTRY


_ROOT = asset_root()

# Long enough for a heavy import (a plugin may pull numpy or torch), short
# enough that a wedged one is named instead of hanging the run before its
# first agent starts.
IMPORT_PROBE_TIMEOUT_S = 10.0

# The real import and the manifest run in this process, bounded by a daemon
# thread. A plugin that passes the probe and then blocks must not hang
# admission (#2416). Same budget as the probe by default.
ADMISSION_TIMEOUT_S = 10.0

# Runs in a child interpreter: import one file and exit. Nothing from the
# plugin's module survives into the conductor, which is the point -- a module
# that loops at import time never gets the chance to loop here.
#
# It mirrors the real loader on both points the review caught: the plugin
# directory goes on sys.path (a drop-in may import a sibling helper), and the
# module is registered under its own name before it executes (dataclasses and
# anything else that looks itself up in sys.modules needs it there).
_PROBE_SOURCE = """
import importlib.util
import os
import sys

root, plugin_dir, path, name, is_pkg, token = sys.argv[1:7]
sys.path.insert(0, root)
sys.path.insert(0, plugin_dir)
spec = importlib.util.spec_from_file_location(
    name,
    path,
    submodule_search_locations=[os.path.dirname(path)] if is_pkg == "1" else None,
)
module = importlib.util.module_from_spec(spec)
sys.modules[name] = module
spec.loader.exec_module(module)
# The token makes the marker unforgeable by a plugin that prints on import,
# and the parent matches it at the end of stdout, so a print without a
# trailing newline before it does not hide it.
print("PROBE_OK " + token)
"""


def probe_import(path, timeout=None, plugin_dir=None, is_pkg=False):
    """Import one plugin file in a child process; None when it imports.

    Returns the reason string when it does not: a crash (an exception on
    import) or a hang (the timeout). The file is imported here only, so a
    plugin that is going to take the run down does it to the probe instead."""
    budget = IMPORT_PROBE_TIMEOUT_S if timeout is None else timeout
    path = os.path.abspath(path)
    if plugin_dir is None:
        plugin_dir = os.path.dirname(path)
    # Same module name the real loader uses, so a file that introspects itself
    # is probed under the name it will actually have.
    name = _dropin_module_name(plugin_dir, os.path.splitext(os.path.basename(path))[0])
    token = os.urandom(8).hex()
    try:
        proc = subprocess.run(
            code_argv(
                _PROBE_SOURCE,
                _ROOT,
                plugin_dir,
                path,
                name,
                "1" if is_pkg else "0",
                token,
            ),
            capture_output=True,
            text=True,
            timeout=budget,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"did not import within {budget:g}s"
    if proc.returncode == 0:
        # A drop-in that exits at import (SystemExit(0), os._exit(0)) also
        # returns 0, but it never printed the completion marker. Only a
        # completed import is admitted (#2415). Matching the end of stdout
        # keeps a plugin's own print without a trailing newline from hiding
        # the marker.
        if (proc.stdout or "").rstrip().endswith(f"PROBE_OK {token}"):
            return None
        return "failed to import: exited with status 0 before PROBE_OK"
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    return f"failed to import: {tail[-1] if tail else 'exit ' + str(proc.returncode)}"


# Families a drop-in may declare. Per-type status and PBT read this label, so
# a plugin that invents one lands in a bucket nothing else shares; the manifest
# names the accepted set instead of accepting any string (#176).
KNOWN_AGENT_TYPES = ("linear", "scripted", "torch", "custom")

# Explicit ASCII: str.islower()/str.isdigit() accept 'e-acute' and Arabic-Indic
# digits, which would put a name in the registry that no shell or log can spell
# back (#176 review).
_NAME_CHARS = frozenset(string.ascii_lowercase + string.digits + "-_")


def _name_problem(plugin_cls):
    name = getattr(plugin_cls, "name", "")
    if not isinstance(name, str) or not name:
        return "has no name"
    if name == "base":
        return "uses the reserved name 'base'"
    if not all(c in _NAME_CHARS for c in name):
        return f"name {name!r} must be ASCII lowercase letters, digits, '-' or '_'"
    return None


def check_api_version(plugin_cls, warn=True):
    """Validate one plugin class against PLUGIN_API_VERSION.

    Only a version declared on the class itself counts, and so does one
    inherited from a parent other than the base class: a subclass that
    inherits the base default is a plugin written before the field existed,
    and it is admitted as the current version with a warning for this cycle
    instead of silently becoming a future major with the next bump. A
    different declared major is refused, including one inherited from a
    non-base parent (#2355).
    """
    name = getattr(plugin_cls, "name", "?")
    undeclared = object()
    if "api_version" in plugin_cls.__dict__:
        declared = plugin_cls.__dict__["api_version"]
    else:
        declared = undeclared
        # A subclass may inherit from a parent other than the base class.
        # Treating a v2 parent as the pre-versioning default would launder it
        # into v1 and run it under v1 hooks (#2355). A non-int inherited value
        # is declared too, so it is refused below like a direct declaration.
        for parent in plugin_cls.__mro__[1:]:
            inherited = parent.__dict__.get("api_version")
            if inherited is not None:
                if (
                    isinstance(inherited, bool)
                    or not isinstance(inherited, int)
                    or inherited != PLUGIN_API_VERSION
                ):
                    declared = inherited
                break
    if declared is undeclared:
        if warn:
            print(
                f"Warning: plugin {name!r} declares no api_version of its own; "
                f"admitting as v{PLUGIN_API_VERSION} for this cycle"
            )
        return PLUGIN_API_VERSION
    if isinstance(declared, bool) or not isinstance(declared, int):
        raise ValueError(f"api_version {declared!r} must be an integer")
    if declared != PLUGIN_API_VERSION:
        raise ValueError(
            f"api_version {declared} is not supported; this build supports "
            f"v{PLUGIN_API_VERSION}"
        )
    return declared


def manifest_problems(plugin_cls):
    """Reasons a plugin cannot be admitted; an empty list means it can."""
    problems = []
    bad = _name_problem(plugin_cls)
    if bad:
        problems.append(bad)
    kind = getattr(plugin_cls, "agent_type", "")
    if kind not in KNOWN_AGENT_TYPES:
        problems.append(
            f"agent_type {kind!r} is not one of {', '.join(KNOWN_AGENT_TYPES)}"
        )
    try:
        check_api_version(plugin_cls)
    except ValueError as exc:
        problems.append(str(exc))
    schema = None
    try:
        schema = plugin_cls.config_schema()
    except Exception as exc:  # a raising schema is a manifest error, not a crash
        problems.append(f"config_schema() raised {type(exc).__name__}: {exc}")
    if schema is not None:
        if not isinstance(schema, dict):
            problems.append("config_schema() must return a dict")
        else:
            for key, spec in schema.items():
                if not isinstance(spec, dict) or "type" not in spec:
                    problems.append(f"config_schema() entry {key!r} needs a 'type'")
                elif not callable(spec["type"]):
                    # A string type only fails when a config sets the value, so
                    # a None default hides it until an agent starts.
                    problems.append(
                        f"config_schema() entry {key!r} needs a callable 'type' "
                        f"(got {spec['type']!r})"
                    )
    if not problems:
        try:
            plugin_cls()
        except Exception as exc:  # a plugin whose own defaults fail cannot run
            problems.append(f"refuses its own default config: {exc}")
    return problems


class _AdmissionTimeout(Exception):
    """An admission step did not finish within its budget."""


def _bounded_call(fn, timeout, what):
    """Run ``fn`` on a daemon thread and wait at most ``timeout`` seconds.

    A drop-in that blocks in its real import, ``config_schema()`` or
    ``__init__`` would otherwise hang admission forever (#2416). The thread
    cannot be interrupted, so it is a daemon and the caller rejects the
    drop-in instead of waiting for it.
    """
    outcome = {}

    def run():
        try:
            outcome["value"] = fn()
        except BaseException as exc:  # handed back to the waiting caller
            outcome["error"] = exc

    worker = threading.Thread(target=run, name=f"plugin-admission-{what}", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise _AdmissionTimeout(f"{what} did not finish within {timeout:g}s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def _forget_dropin(probe_dir, mod, seen):
    """Drop a rejected drop-in's half-made registry and module entries."""
    for added in list(REGISTRY):
        if added not in seen:
            REGISTRY.pop(added, None)
    sys.modules.pop(_dropin_module_name(probe_dir, mod.name), None)


def load_plugins(plugin_dir=None):
    """Discover ``plugin_dir`` and admit only plugins with a sound manifest.

    Every file is imported once in a child process first (:func:`probe_import`),
    so a plugin that crashes or hangs at import is rejected with its reason
    instead of taking the run down before the first agent starts. Survivors are
    imported here; an import error that survived the probe still propagates,
    because that is a different file state, not a reason to run blind.

    A file that imports but fails its manifest is dropped from the registry and
    returned in ``rejected`` as ``(name, reason)``, so one bad drop-in does not
    take the others with it.

    A missing directory is not an error: container images copy ``ml/`` and not
    the top-level ``plugins/``, so the default path must stay harmless there.
    """
    # Built-ins first, so ``admitted`` names the drop-ins and a missing folder
    # still leaves the standard slots selectable.
    discover()
    before = set(REGISTRY)
    if plugin_dir and not os.path.isdir(plugin_dir):
        return [], []
    rejected = []
    # Probe in a child process first: importing here would be the very hang
    # the probe exists to catch. Survivors are imported for real below, so a
    # file that imports once but registers nothing is harmless.
    probe_dir = os.path.abspath(plugin_dir) if plugin_dir else None
    if probe_dir:
        sys.path.insert(0, probe_dir)
        budget = ADMISSION_TIMEOUT_S
        for mod in sorted(pkgutil.iter_modules([probe_dir]), key=lambda m: m.name):
            path = _dropin_target(probe_dir, mod)
            why = probe_import(path, plugin_dir=probe_dir, is_pkg=mod.ispkg)
            if why:
                rejected.append((mod.name, why))
                continue
            seen = set(REGISTRY)
            try:
                _bounded_call(
                    lambda entry=mod: _import_dropin(probe_dir, entry),
                    budget,
                    "import",
                )
            except DuplicatePluginError as exc:
                _forget_dropin(probe_dir, mod, seen)
                rejected.append((mod.name, str(exc)))
            except _AdmissionTimeout as exc:
                # The worker cannot be stopped, so keep it from registering
                # later, then drop what it has made so far (#2416).
                _ABANDONED_MODULES.add(_dropin_module_name(probe_dir, mod.name))
                _forget_dropin(probe_dir, mod, seen)
                rejected.append((mod.name, f"failed to import: {exc}"))
            except SystemExit as exc:
                # An import that exits after the probe passed is a broken
                # drop-in, not a reason to end the conductor (#2415).
                _forget_dropin(probe_dir, mod, seen)
                rejected.append((mod.name, f"failed to import: {exc!r}"))
    admitted = []
    for name in [n for n in REGISTRY if n not in before]:
        entry = REGISTRY[name]
        try:
            problems = _bounded_call(
                lambda entry=entry: manifest_problems(entry),
                ADMISSION_TIMEOUT_S,
                "manifest",
            )
        except _AdmissionTimeout as exc:
            _ABANDONED_MODULES.add(getattr(entry, "__module__", ""))
            rejected.append((name, str(exc)))
            REGISTRY.pop(name, None)
            continue
        except BaseException as exc:
            # config_schema() or __init__() can exit the interpreter too; the
            # conductor must survive that like any other manifest refusal.
            if isinstance(exc, KeyboardInterrupt):
                raise
            rejected.append((name, f"manifest exited: {exc!r}"))
            REGISTRY.pop(name, None)
            continue
        if problems:
            rejected.append((name, "; ".join(problems)))
            REGISTRY.pop(name, None)
        else:
            admitted.append(name)
    return admitted, rejected


def get(name):
    """Fetch a registered plugin class by name (discovers built-ins)."""
    if name not in REGISTRY:
        discover()
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown agent plugin {name!r} " f"(available: {sorted(REGISTRY)})"
        ) from None


def instantiate(name, **config):
    """Build a plugin instance from name + config kwargs.

    The API gate runs here too, silently, so a direct caller cannot build a
    plugin whose manifest this build would refuse.
    """
    plugin_cls = get(name)
    check_api_version(plugin_cls, warn=False)
    return plugin_cls(**config)


# Slot keys (before the env_ prefix is stripped) whose value is text no
# matter how numeric it looks. Every other key is coerced, so plugin config
# like ``learning_rate=0.001`` still arrives as a float.
_TEXT_VALUES = frozenset(
    (
        "env_url",
        "env_spawn_room",
        "env_reward_mode",
        "env_reward_formula",
    )
)


def _coerce_value(text, key=None):
    text = text.strip()
    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        # The dashboard sends a typed string as a JSON literal, so a value
        # such as "true" or "00123" stays that string (#1983). Imported
        # here: a drop-in named json.py must not shadow it at package import.
        import json

        try:
            quoted = json.loads(text)
        except ValueError:
            pass
        else:
            if isinstance(quoted, str):
                return quoted
    if key in _TEXT_VALUES:
        # Env keys whose value is text whatever it looks like. Coercing
        # ``env_reward_formula=42`` to int 42 handed compile_formula a
        # non-string, which raised inside the env factory and killed the
        # agent at startup (#68 review). Degenerate formulas are still the
        # user's own typo to see, not a reason to lose the slot.
        return text
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    return text


def _unescape(text):
    """Undo the slot encoding used for keys and values (#177 review).

    Only the delimiters and the escape itself are special; an unknown
    backslash pair is left alone so a Windows path or a regex is not
    silently rewritten.
    """
    out, i = [], 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] in ("\\", ",", "="):
            out.append(text[i + 1])
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _partition_unescaped(text, sep):
    """Split on the first delimiter that is not backslash-escaped."""
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == sep:
            return text[:i], sep, text[i + 1 :]
        i += 1
    return text, "", ""


def _split_params(text):
    """Split ``a=1,b=2`` on top-level commas only.

    Reward formulas (#68) legitimately contain commas -- ``min(a, b)`` --
    and a blind split would shred them into junk slots, so track
    parenthesis depth. Escaped commas (= a literal comma in a config
    value from the dashboard) are copied through without splitting, and a
    JSON string literal is opaque: its parens and commas are text, not
    slot syntax (#2043). Unbalanced parens are passed through un-split
    rather than rejected here: the formula parser reports that far better
    than this splitter can (#68).
    """
    out, buf, depth, i = [], [], 0, 0
    quoted = False
    json_escape = False
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            buf.append(ch)
            buf.append(text[i + 1])
            if quoted:
                # Slot escapes hide the JSON-level text of a quoted value:
                # \\ is one backslash, \X is X or \X. Decode the pair and
                # feed it to the quote scanner, so a JSON \" (the dashboard
                # writes it as \\") never closes the literal.
                pair = text[i + 1]
                for decoded in pair if pair in "\\,=" else "\\" + pair:
                    if json_escape:
                        json_escape = False
                    elif decoded == "\\":
                        json_escape = True
                    elif decoded == '"':
                        quoted = False
            i += 2
            continue
        if ch == '"':
            if not quoted:
                quoted = True
            elif json_escape:
                json_escape = False
            else:
                quoted = False
        elif quoted:
            # A JSON escape covers exactly one character, whatever it is:
            # \uXXXX and \n must consume it too, or the closing quote looks
            # escaped and the literal never ends.
            json_escape = False
        else:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
        if ch == "," and depth == 0 and not quoted:
            out.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    out.append("".join(buf))
    return out


def parse_slot(spec):
    r"""Parse a ``--slot`` spec into a slot dict.

    ``"gather"`` -> ``{"plugin": "gather", "config": {}, "env": {},
    "weight": 1}``; ``"torch:checkpoint=X,epsilon=0.1"`` fills config;
    ``env_*`` keys (``env_reward_mode``, ``env_max_steps``,
    ``env_curriculum_stage``, ``env_step_delay``, ``env_reward_formula``)
    route to the env factory instead of the policy. Commas inside
    parentheses do not split params, so an ``env_reward_formula`` may use
    ``clamp(0, 1)``. A backslash escapes ``\\``, ``\,`` and ``\=``, so a
    dashboard config value containing a delimiter survives the round trip.
    A value that is a JSON string literal keeps its text instead of being
    re-inferred as a number or boolean, which is how the dashboard sends a
    typed string (#1983). Raises ValueError on bad syntax.
    """
    if ":" in spec:
        name, _, rest = spec.partition(":")
    else:
        name, rest = spec, ""
    name = name.strip()
    if not name:
        raise ValueError(f"empty plugin name in slot {spec!r}")
    config, env = {}, {}
    weight = 1
    for chunk in _split_params(rest):
        chunk = chunk.strip()
        if not chunk:
            continue
        key, sep, value = _partition_unescaped(chunk, "=")
        if not sep:
            raise ValueError(
                f"bad slot param {chunk!r} in {spec!r} " "(want key=value)"
            )
        key, value = _unescape(key).strip(), _coerce_value(_unescape(value), key)
        if not key:
            raise ValueError(f"empty key in slot {spec!r}")
        if key == "weight":
            try:
                weight = int(value)
            except (TypeError, ValueError, OverflowError):
                weight = 0
            if weight < 1 or weight != value:
                raise ValueError(
                    f"bad slot weight {value!r} in {spec!r} (want a positive int)"
                )
        elif key.startswith("env_"):
            env[key[len("env_") :]] = value
        else:
            config[key] = value
    return {"plugin": name, "config": config, "env": env, "weight": weight}

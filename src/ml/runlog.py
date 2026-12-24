"""Run records: a durable index of training invocations (dashboard #65).

Before this, nothing in the repo identified "this training run".  Checkpoints
are overwritten in place (ml_weights.json / ml_farm_weights.pt), the
per-step progress series only ever reached stdout, hyper-parameters were never
persisted, and no seed was ever recorded.  Comparing two runs therefore
meant keeping notes by hand.

A run record is one small directory per invocation:

    runs/<run_id>/run.json      identity, provenance, latest metric values
    runs/<run_id>/metrics.jsonl one appended line per sample

`run_id` is a local-time stamp (20261001-091530, disambiguated with -2, -3)
so it sorts chronologically as a string and reads well in a table.  Writers
append samples while training; the dashboard reads the index fresh, which is
what makes a finished run comparable to the one that is still going.

Stdlib only, and a flat module in src/ml/ like versioning.py, so server.py and
both trainers can import it without torch.
"""

import json
import math
import os
import random
import re
import shutil
import threading
import time
import uuid
from urllib.parse import parse_qsl

try:
    from .logrotate import rotate
    from .root_paths import data_dir as _data_dir
    from .root_paths import repo_root as _find_repo_root
except ImportError:  # flat import from server and trainers
    from logrotate import rotate
    from root_paths import data_dir as _data_dir
    from root_paths import repo_root as _find_repo_root

RUNS_DIRNAME = "runs"
MANIFEST_NAME = "run.json"
SAMPLES_NAME = "metrics.jsonl"

# Rank direction for the dashboard's "which run is best" verdict.  Score-like
# totals want to be high; errors want to be low.  Anything unlisted counts as
# higher-is-better, so a new metric shows a number instead of vanishing.
LOWER_IS_BETTER = ("loss", "error", "mae", "rmse", "perplexity", "divergence")

METRIC_ORDER = (
    "score",
    "fitness",
    "best_score",
    "reward",
    "score_hr",
    "episodes",
    "steps",
    "training_steps",
    "duration",
)

# Per-trainer columns for the Runs table (#65 send-back).  Each trainer writes
# a different headline metric, so one hardcoded score/steps list printed "-"
# for every botfarm and soak run -- the trainer that produced a run should be
# readable without switching to the comparison tab.  Kept to three per kind so
# the table stays narrow; the comparison tab keeps the full field list.
KIND_FIELDS = {
    "torch_farm": ("steps", "total_steps", "total_reward"),
    "dqn": ("steps", "total_steps", "total_reward"),
    "ml_client": ("steps", "total_steps", "total_reward"),
    "ml_botfarm": ("steps", "fitness", "top_score"),
    "soak": ("episodes", "mean_reward", "alive"),
}
DEFAULT_KIND_FIELDS = ("score", "steps", "total_steps")

# A dashboard comparison past this many runs is unreadable anyway, and the cap
# is what stops "?runs=a,a,...x100k" from turning one 5s poll into 100k file
# reads.  The dashboard applies the same number before it builds a query.
MAX_RUN_IDS = 24
MAX_QUERY_CHARS = 4096

# The Runs tab reads every manifest on each poll, and nothing used to delete
# an old run: the ignore comment's "200-run archive" was history, not a cap.
MAX_RUN_RECORDS = 200
# A run dir untouched this long is not live work, whatever its manifest says:
# a killed trainer leaves status "running" forever.
STALE_RUN_SECONDS = 24 * 3600


def repo_root():
    return _find_repo_root()


def default_root():
    """Where run records live: the mutable data dir, never the package.

    On a wheel install repo_root() falls back to site-packages, so a pip
    upgrade would delete the history and a read-only install would make
    start_run fail at trainer startup (#1932, #2041).
    """
    return os.path.join(_data_dir(), RUNS_DIRNAME)


def field_tokens(field):
    """Lowercase word tokens of a metric name.

    Direction used to be a substring test, which called "gloss" and "terror"
    lower-is-better (terror contains error) and would have ranked a run by the
    wrong end.  Tokenizing means only a real word flips the direction.
    """
    return set(re.split(r"[^a-z0-9]+", str(field).lower()))


def higher_is_better(field):
    return not (field_tokens(field) & set(LOWER_IS_BETTER))


def _utc(epoch):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch)) if epoch else ""


def _finite(value):
    """Replace non-finite floats with None, recursively.

    NaN and Infinity are Python json extensions: the writer emits them and
    the browser's JSON.parse rejects the whole document, so one bad metric
    hid every run from the Runs tab (#1702). The sample log keeps the raw
    value for the loss gate; only the manifest is sanitized.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


# A dashboard read can hold run.json open on Windows, which makes os.replace
# fail with a sharing violation for as long as the read lasts (#1816).
_REPLACE_ATTEMPTS = 20
_REPLACE_DELAY = 0.01


def _atomic_write_json(path, obj):
    # Same tmp+os.replace dance as scores.json and the DQN checkpoint: a
    # dashboard read must never catch a half-written manifest. The temp name
    # is unique per write: a shared path + ".tmp" let two writers truncate and
    # replace each other, losing samples and regressing the manifest (#1816).
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(_finite(obj), fh, indent=2, sort_keys=True, allow_nan=False)
        for attempt in range(_REPLACE_ATTEMPTS):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == _REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(_REPLACE_DELAY)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True) + "\n")


# A run's sample log is appended for the whole run and used to grow without a
# bound, unlike the conductor's other logs. Rotate it like metrics.jsonl
# (#2374); the manifest keeps the latest folded values either way.
SAMPLES_ROTATE_BYTES = 64 * 1024 * 1024
SAMPLES_KEEP = 2


def _claim_run_dir(path):
    """Create a run directory, reporting whether this process won the name.

    mkdir is the claim: it either creates the directory or fails, so two
    trainers cannot both believe they own one run_id.
    """
    try:
        os.mkdir(path)
        return True
    except OSError:
        return False


def new_session_id():
    """Mint a session id: local-time stamp plus a short uuid (#318).

    The stamp groups one operator session chronologically; the uuid suffix
    disambiguates same-second sessions.  uuid4 reads OS entropy so two
    sessions with equal --seed values still differ (random.getrandbits
    would not, after seed_everything).
    """
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def new_run_id(root):
    """Mint an id whose directory this process has already claimed.

    The old exists-check-then-makedirs was a race: two same-second invocations
    (a soak and a botfarm, say) took the same id, the second overwrote
    run.json and both appended to one metrics.jsonl.  Claiming the directory
    makes the loser walk to the next suffix instead of corrupting a live run.
    """
    base = time.strftime("%Y%m%d-%H%M%S")
    for n in range(1, 1000):
        rid = base if n == 1 else f"{base}-{n}"
        if _claim_run_dir(os.path.join(root, rid)):
            return rid
    rid = f"{base}-{int(time.time() * 1000)}"
    _claim_run_dir(os.path.join(root, rid))
    return rid


def valid_run_id(run_id):
    """Accept only the shape new_run_id() mints: YYYYMMDD-HHMMSS with an
    optional -N suffix.

    Run ids reach the reader from a dashboard query string and are then joined
    onto the runs root, so this is the only thing standing between
    "?runs=../../.." and a file read outside the index.  Enforced inside
    read_run/read_samples rather than at the call site so a new caller cannot
    forget it.
    """
    s = str(run_id or "")
    if len(s) < 15 or not s.isascii():
        return False
    if not (s[:8].isdigit() and s[8] == "-" and s[9:15].isdigit()):
        return False
    return len(s) == 15 or (s[15] == "-" and s[16:].isdigit())


def prune_runs(root=None, keep=MAX_RUN_RECORDS, now=None):
    """Drop the oldest run records past the keep cap.

    Newest first by run id, which sorts chronologically. Inside the cap every
    dir is kept. Past it, a finished run goes at once; a "running" manifest or
    an unreadable one waits for the stale window, so a live trainer and a
    crashed one are told apart by the last write, not by a flag a kill skips.
    Returns how many dirs were removed.
    """
    root = root or default_root()
    now = time.time() if now is None else now
    try:
        names = sorted(
            (
                name
                for name in os.listdir(root)
                if valid_run_id(name) and os.path.isdir(os.path.join(root, name))
            ),
            reverse=True,
        )
    except OSError:
        return 0
    pruned = 0
    for name in names[keep:]:
        path = os.path.join(root, name)
        try:
            age = now - os.path.getmtime(path)
        except OSError:
            continue
        manifest = read_run(root, name)
        status = manifest.get("status") if isinstance(manifest, dict) else None
        if status in (None, "running") and age < STALE_RUN_SECONDS:
            continue
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            pruned += 1
    return pruned


def seed_everything(seed):
    """Seed python RNG and, when torch is already importable, its RNG too.

    Torch is imported lazily and never required: the linear trainers and
    server.py call this too, and a hard torch dependency would drag the
    whole install into the dashboard process.
    """
    if seed is None:
        return False
    random.seed(seed)
    try:
        import torch
    except ImportError:
        return True
    try:
        torch.manual_seed(int(seed))
    except (RuntimeError, TypeError, ValueError):
        return True
    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        cudnn = getattr(getattr(torch, "backends", None), "cudnn", None)
        if cudnn is not None:
            # Seeding alone still allows nondeterministic autotuned cuDNN kernels.
            cudnn.deterministic = True
            cudnn.benchmark = False
    return True


def rate_per_hour(total, elapsed):
    """Score-per-hour.  Returns None (not 0) while elapsed is unusable."""
    if total is None or not elapsed or elapsed <= 0:
        return None
    return round(float(total) * 3600.0 / float(elapsed), 3)


class Run:
    """One training invocation.  Use as a context manager so a crash is
    recorded as status=failed instead of leaving a permanent 'running'."""

    def __init__(self, root, manifest):
        self.root = root
        self.manifest = manifest
        self.path = os.path.join(root, manifest["run_id"])
        # record() runs from worker threads (the farm samples through
        # asyncio.to_thread), so the sample append and the manifest fold have
        # to be one critical section: otherwise the manifest can end up
        # describing an older sample than the last line on disk (#1816).
        self._lock = threading.RLock()
        os.makedirs(self.path, exist_ok=True)
        self._write()

    @property
    def run_id(self):
        return self.manifest["run_id"]

    @property
    def samples_path(self):
        return os.path.join(self.path, SAMPLES_NAME)

    def _write(self):
        with self._lock:
            m = self.manifest
            ended = m.get("ended") or 0.0
            m["elapsed"] = round((ended or time.time()) - m["started"], 3)
            _atomic_write_json(os.path.join(self.path, MANIFEST_NAME), m)

    def note(self, **fields):
        """Set manifest fields (checkpoint paths, hparams, free-form notes)
        without touching the metric log."""
        with self._lock:
            self.manifest.update(fields)
            self._write()
        return self

    def record(self, **metrics):
        """Append one sample and fold it into the manifest's latest values."""
        sample = {"_ts": round(time.time(), 3)}
        sample.update(metrics)
        with self._lock:
            rotate(self.samples_path, SAMPLES_ROTATE_BYTES, SAMPLES_KEEP)
            _append_jsonl(self.samples_path, sample)
            self.manifest["metrics"].update(metrics)
            self.manifest["elapsed"] = round(time.time() - self.manifest["started"], 3)
            if "score" in metrics:
                hr = rate_per_hour(metrics["score"], self.manifest["elapsed"])
                if hr is not None:
                    self.manifest["metrics"]["score_hr"] = hr
            self._write()
        return sample

    def finish(self, status="finished", **extra):
        """Close the run.  Scalars are metrics and land in the same bag
        record() writes, so a final summary cannot end up outside the field
        list the dashboard ranks on; everything else (paths, labels) stays a
        manifest field.  Bools are metrics too -- record() has always taken
        them -- and an int-flag must not be filed as an invisible top-level
        key just because Python distinguishes bool from int."""
        with self._lock:
            for key, val in extra.items():
                if val is None or isinstance(val, (int, float, bool)):
                    self.manifest["metrics"][key] = val
                else:
                    self.manifest[key] = val
            self.manifest["status"] = status
            self.manifest["ended"] = round(time.time(), 3)
            self.manifest["ended_at"] = _utc(self.manifest["ended"])
            self._write()
        return self.manifest

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, _tb):
        # An explicit finish() wins: a caller that closed the run with a
        # verdict (a soak that failed its liveness gate, say) must not have
        # that verdict rewritten to "finished" on the way out of the with.
        if exc_type is None:
            if self.manifest.get("status") == "running":
                self.finish("finished")
        else:
            self.finish("failed", error=f"{exc_type.__name__}: {exc}")
        return False


def _provenance():
    """git SHA + config hash, borrowed from versioning.checkpoint_version.

    Only those two fields are kept: the obs/action sizes that helper also
    returns describe a checkpoint, and a run record is not one.  Best-effort
    so a run still records when git is absent or the helper cannot be found:
    a missing git, an unreadable config and an unimportable helper are all
    reasons to lose provenance, never reasons to lose the run.
    """
    try:
        try:
            from versioning import checkpoint_version
        except ImportError:
            # soak.py imports this module as ml.runlog, which leaves ml/ off
            # sys.path; without the fallback its runs record no provenance.
            from ml.versioning import checkpoint_version

        prov = checkpoint_version(0, 0)
        return {
            "git_sha": prov.get("git_sha", ""),
            "config_hash": prov.get("config_hash", ""),
        }
    except Exception:  # noqa: BLE001 - see the docstring
        return {"git_sha": "", "config_hash": ""}


def start_run(
    kind, root=None, label="", seed=None, hparams=None, session_id=None, **fields
):
    """Open a run record.  `kind` names the trainer (torch_farm, dqn,
    ml_botfarm, ml_client, soak).  `hparams` is the argparse namespace, which
    is the only record of the CLI knobs that shape a run.  `session_id` tags
    the operator session (#318); callers that span one logical session (a
    soak) pass a shared id, otherwise one is minted per run."""
    root = root or default_root()
    os.makedirs(root, exist_ok=True)
    now = time.time()
    manifest = {
        "run_id": new_run_id(root),
        "session_id": session_id or new_session_id(),
        "kind": str(kind),
        "label": str(label or ""),
        "status": "running",
        "seed": seed,
        "started": round(now, 3),
        "started_at": _utc(now),
        "ended": 0.0,
        "ended_at": "",
        "elapsed": 0.0,
        "checkpoint": "",
        "best_checkpoint": "",
        "error": "",
        "hparams": _jsonable(hparams or {}),
        "metrics": {},
    }
    manifest.update(_provenance())
    manifest.update(fields)
    run = Run(root, manifest)
    # The index is the one artifact nothing else bounds: keep the newest
    # records and let a killed "running" leftover age out.
    prune_runs(root)
    return run


def _jsonable(value):
    """argparse namespaces hold paths and None; the manifest must be plain
    JSON because the dashboard reads it with no knowledge of argparse."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def read_run(root, run_id):
    if not valid_run_id(run_id):
        return None
    try:
        with open(os.path.join(root, run_id, MANIFEST_NAME), encoding="utf-8") as fh:
            # A manifest written before #1702 may still hold NaN/Infinity;
            # sanitize on read so one old file cannot break the Runs tab.
            return _finite(json.load(fh))
    except (OSError, ValueError, RecursionError):
        # Deeply nested JSON is one bad file, skipped like a torn line (#2042).
        return None


def read_samples(root, run_id):
    out = []
    if not valid_run_id(run_id):
        return out
    try:
        with open(
            os.path.join(root, run_id, SAMPLES_NAME),
            encoding="utf-8",
            errors="replace",
        ) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except (ValueError, RecursionError):
                    continue  # a torn final line or a deeply nested one
    except OSError:
        return []
    return out


def _finite_samples(samples):
    """Sanitize samples, dropping only the ones the walk cannot handle.

    json.loads accepts deeper nesting than _finite can walk, so a line that
    survives the reader can still raise here (#2042).
    """
    out = []
    for sample in samples:
        try:
            out.append(_finite(sample))
        except RecursionError:
            continue
    return out


def _num(value):
    """Float for a real number, None for bool and everything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def list_runs(root=None):
    """Every run in the index, newest first.  A directory without a readable
    manifest, or a run.json from an older shape, is skipped rather than
    allowed to break the whole tab."""
    root = root or default_root()
    runs = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return []
    for name in names:
        if not os.path.isdir(os.path.join(root, name)):
            continue
        m = read_run(root, name)
        if not isinstance(m, dict):
            continue
        started = _num(m.get("started"))
        if started is None:
            continue  # a bad start cannot age or sort; skip the whole run
        if not isinstance(m.get("run_id"), str):
            m["run_id"] = name
        if not isinstance(m.get("metrics"), dict):
            m["metrics"] = {}
        # A run that was never closed (killed trainer) still has to age.
        if not m.get("ended"):
            m["elapsed"] = round(time.time() - (started or time.time()), 3)
        runs.append(m)
    runs.sort(
        key=lambda r: (r.get("started") or 0, r.get("run_id") or ""), reverse=True
    )
    return runs


def sample_fields(runs):
    """Metric names seen across the index, ordered so the score-like ones lead.

    Manifests only: record() folds every sample into the manifest's latest
    values, so the manifests already know every field a run ever logged.
    """
    seen = set()
    for r in runs:
        seen.update((r.get("metrics") or {}).keys())
    names = [f for f in METRIC_ORDER if f in seen]
    names += sorted(f for f in seen if f not in names and not f.startswith("_"))
    return names


def field_meta(runs):
    return [
        {"name": f, "higher_is_better": higher_is_better(f)}
        for f in sample_fields(runs)
    ]


def kind_fields(runs):
    """Per-trainer column list, so a run table can show each kind's own
    metrics instead of a hardcoded score column that is "-" everywhere else.

    Unioned across every run of that kind, so a trainer whose first run died
    before its first sample does not decide the columns for its later runs.
    """
    by_kind = {}
    for r in runs:
        kind = str(r.get("kind") or "")
        if not kind:
            continue
        have = by_kind.setdefault(kind, set())
        have.update((r.get("metrics") or {}).keys())
    out = {}
    for kind, have in by_kind.items():
        wanted = [f for f in KIND_FIELDS.get(kind, DEFAULT_KIND_FIELDS) if f in have]
        out[kind] = wanted or [f for f in DEFAULT_KIND_FIELDS if f in have]
    return out


def parse_run_ids(query, cap=MAX_RUN_IDS):
    """Every run id a client asked for, validated and capped.

    A query string is attacker-shaped input, so this is the one place that
    decides how much work a request can cost: parse_qsl keeps every repeated
    parameter (a hand-rolled split kept only the last runs= and silently
    dropped the rest), unquoting means an id arrives as the id its writer
    minted, and the cap means a thousand-id query cannot become a thousand
    file reads on one 5s poll.  Malformed ids are dropped here instead of
    reaching the readers.
    """
    q = (query or "")[:MAX_QUERY_CHARS]
    # The server hands over everything after "?", but a caller may pass the raw
    # path -- and parse_qsl reads a leading "?" as part of the first key, which
    # would silently drop the first runs= and keep the rest.
    out = []
    for key, val in parse_qsl(q.lstrip("?"), keep_blank_values=True):
        if key != "runs":
            continue
        for part in val.split(","):
            rid = part.strip()
            if valid_run_id(rid) and rid not in out:
                out.append(rid)
                if len(out) >= cap:
                    return out
    return out


def root_name(root):
    """Directory name only.  The dashboard is served to a browser on the
    operator's network, and an absolute path in the payload tells a reader
    where the operator's checkout lives for no dashboard benefit."""
    return os.path.basename(str(root or "").rstrip("/\\"))


# An absolute path in a run's error text names the operator's checkout, data
# dir or checkpoint, and /api/runs is reachable from the LAN (#2434). The
# reader keeps the file name and loses the location.
_ABSOLUTE_PATH = re.compile(
    r"(?<![\w:/])(?:"
    # A file URL keeps its own scheme so the lookbehind sees no slash.
    r"file://(?:[A-Za-z]:[\\/])?[^\s'\"]*"
    # A quoted path may contain spaces, so take the whole quoted span.
    r"|(['\"])(?:[A-Za-z]:[\\/]|/|\\\\)[^'\"]*\1"
    # A bare path ends at whitespace, unless the next token still looks
    # like a path segment (a slash and a letter, not a ratio like 3/4).
    r"|(?:[A-Za-z]:[\\/]|/|\\\\)(?:[^\s'\"]+|\s+(?=[^\s'\"]*[\\/])(?=[^\s'\"]*[A-Za-z]))*"
    r")"
)


def _file_name(match):
    text = match.group(0)
    if text.startswith("file://"):
        text = text[len("file://") :]
    quote = text[0] if text[:1] in ("'", '"') else ""
    if quote:
        text = text[1:-1]
    parts = [part for part in re.split(r"[\\/]", text) if part]
    name = parts[-1] if parts else text
    return quote + name + quote


def redact_paths(text):
    """Replace each absolute path in text with its final component."""
    return _ABSOLUTE_PATH.sub(_file_name, str(text))


# What the Runs tab reads. Everything else a manifest holds -- hparams,
# checkpoint paths -- is operator-local and stays on disk: /api/runs is
# reachable from the LAN (#2373).
PUBLIC_RUN_FIELDS = (
    "run_id",
    "session_id",
    "kind",
    "label",
    "status",
    "seed",
    "started",
    "started_at",
    "ended",
    "ended_at",
    "elapsed",
    "error",
    "git_sha",
    "config_hash",
)


def public_run(run):
    """One manifest reduced to the fields a dashboard reader may see."""
    out = {key: run[key] for key in PUBLIC_RUN_FIELDS if key in run}
    # A hand-edited or old manifest can hold a non-string error, and it
    # must not bypass the redaction (#2472).
    if out.get("error") is not None:
        out["error"] = redact_paths(out["error"])
    metrics = run.get("metrics")
    out["metrics"] = dict(metrics) if isinstance(metrics, dict) else {}
    return out


def runs_payload(root=None, ids=None):
    """Everything the Runs tab needs in one read.  `series` (the per-sample
    history behind the comparison chart) is only included for the runs the
    client asked about, so a long history of cheap runs stays cheap."""
    root = root or default_root()
    runs = [public_run(run) for run in list_runs(root)]
    payload = {
        "root_name": root_name(root),
        "generated": round(time.time(), 3),
        "runs": runs,
        "fields": field_meta(runs),
        "kind_fields": kind_fields(runs),
    }
    if ids:
        # Re-validated and re-capped here as well: a direct caller must not be
        # able to skip the checks parse_run_ids does for a query string.
        wanted = [i for i in ids if valid_run_id(i)][:MAX_RUN_IDS]
        # The samples stay raw on disk for the loss gate; the copy that goes
        # to the browser is sanitized like the manifest (#1702).
        payload["series"] = {i: _finite_samples(read_samples(root, i)) for i in wanted}
    return payload

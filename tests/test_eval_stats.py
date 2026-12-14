"""Eval-stats + protocol-version unit tests (no live server needed).

Run from the repo root:  python tests/test_eval_stats.py
Covers #69 (exact paired t-test, Cohen's d, CI, guards, JSON output)
and #72 (version constants match, handshake status helper).
"""

import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "torch_agents"))
sys.path.insert(0, ROOT)

from dqn_agent import TorchDQNAgent  # noqa: E402, F401  (import shape check only)
from eval import (  # noqa: E402
    _beta_reg,
    _eval_character_name,
    _run_tag,
    _t_crit,
    compare,
    report,
)
from ml_env import PROTOCOL_VERSION as ENV_PROTO  # noqa: E402
from ml_env import TextMMOEnv  # noqa: E402

import server as srv  # noqa: E402

# --- #72: client and server speak the same version ---
assert ENV_PROTO == srv.PROTOCOL_VERSION == 2
print("PROTO_CONSTANTS_OK")

env = TextMMOEnv("VerTest")
vi = env._version_info()
assert vi == {"protocol_version": 2, "server_version": None, "version_match": True}, vi
env._state["server_version"] = 2
assert env._version_info()["version_match"] is True
env._state["server_version"] = 1
assert env._version_info()["version_match"] is False
print("VERSION_INFO_OK")

# --- #69: math pinned to textbook/reference values ---
assert abs(_beta_reg(2, 3, 0.5) - 0.6875) < 1e-9
assert abs(_t_crit(0.05, 9) - 2.262) < 1e-3
assert abs(_t_crit(0.05, 29) - 2.045) < 1e-3
assert abs(_t_crit(0.01, 9) - 3.250) < 1e-3
print("T_TABLE_OK")

# --- #69: clear gap is significant with a sane CI ---
c = compare(
    [27, 25, 29, 26, 28, 30, 24, 27, 26, 29], [22, 21, 23, 20, 22, 24, 19, 21, 20, 23]
)
assert c["verdict"] == "SIGNIFICANT" and c["p_value"] < 1e-6, c
assert abs(c["mean_diff"] - 5.6) < 1e-9
lo, hi = c["ci95"]
assert lo < 5.6 < hi and lo > 0, c["ci95"]
assert c["cohen_d"] > 2.0
json.dumps(c)  # serializable for --out run records
print("GAP_SIGNIFICANT_OK")

# --- #69: identical scores are inconclusive, not significant ---
c = compare([3, 1, 4, 1, 5, 9], [3, 1, 4, 1, 5, 9])
assert c["verdict"] == "INCONCLUSIVE" and c["p_value"] == 1.0, c
print("IDENTICAL_OK")

# --- #69: guards (small-n, length mismatch) ---
c = compare([1, 2, 3], [1, 1, 1])
assert c["verdict"] == "INCONCLUSIVE" and "small" in c["reason"], c
c = compare([1, 2, 3, 4, 5, 6], [1, 2, 3])
assert c["verdict"] == "INCONCLUSIVE" and "mismatch" in c["reason"], c
print("GUARDS_OK")

# --- comparative-only schema: significance fields present but null ---
c = compare(
    [27, 25, 29, 26, 28, 30, 24, 27, 26, 29],
    [22, 21, 23, 20, 22, 24, 19, 21, 20, 23],
    isolated=False,
)
assert c["verdict"] == "COMPARATIVE", c
assert c["t"] is None and c["p_value"] is None and c["ci95"] is None, c
assert c["mean_diff"] > 0 and c["cohen_d"] > 0
json.dumps(c)  # still serializable for --out run records
print("COMPARATIVE_SCHEMA_OK")

# --- #247: report uses sample std, matching compare() ---
import statistics as _statistics  # noqa: E402

_mean, _std = report("probe", [3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
assert _std == _statistics.stdev([3, 1, 4, 1, 5, 9, 2, 6, 5, 3]), _std
assert _std > _statistics.pstdev([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
print("REPORT_STDEV_OK")

# --- #233/#737: checkpoint paths and evaluation runs get distinct names ---
tag = _run_tag("ml_best.json")
assert tag.startswith("mlbest") and len(tag) == 12 and tag.isalnum(), tag
assert _run_tag("champ.pt") != _run_tag("base.pt")
assert len(_run_tag("a" * 50 + ".pt")) <= 12
assert _run_tag("...").startswith("run")
assert _run_tag("a/model.pt") != _run_tag("b/model.pt")
first = _eval_character_name(tag, "run-one", 7)
second = _eval_character_name(tag, "run-two", 7)
assert first != second and len(first) == len(second) == 24
print("EVAL_TAG_OK")

# --- #944/#1425: zero paired variance keeps the direction in mean_diff ---
# t and d are undefined there, and JSON has no Infinity, so they are null.
# A nonzero identical shift is consistent, not significant: no p-value
# exists without t (#1610).
c = compare([1] * 5, [2] * 5)
assert c["mean_diff"] == -1.0, c
assert c["t"] is None and c["cohen_d"] is None, c
assert c["p_value"] is None and c["verdict"] == "INCONCLUSIVE", c
assert c["consistent"] is True and "zero paired variance" in c["reason"], c
json.dumps(c, allow_nan=False)  # strict JSON: no Infinity/NaN
# Identical scores: the shift is zero, so no consistent label either.
c0 = compare([3] * 5, [3] * 5)
assert c0["t"] == 0.0 and c0["p_value"] == 1.0 and c0["verdict"] == "INCONCLUSIVE", c0
assert "consistent" not in c0, c0
# --- #1425: the comparative path is strict-JSON clean too ---
cn = compare([1] * 5, [2] * 5, isolated=False)
assert cn["cohen_d"] is None and cn["mean_diff"] == -1.0, cn
json.dumps(cn, allow_nan=False)
cz = compare([3] * 5, [3] * 5, isolated=False)
assert cz["cohen_d"] == 0.0 and cz["mean_diff"] == 0.0, cz
json.dumps(cz, allow_nan=False)
print("NEGATIVE_T_OK")

# --- #944: a corrupt checkpoint warns and returns False, not a crash ---
agent = TorchDQNAgent()
for payload in (b"", bytes(64), b"this is not a torch checkpoint at all"):
    fd, corrupt_path = tempfile.mkstemp(suffix=".pt")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        buf = io.StringIO()
        with redirect_stdout(buf):
            result = agent.load_weights(corrupt_path)
        assert result is False, payload
        assert "starting fresh" in buf.getvalue(), buf.getvalue()
    finally:
        os.unlink(corrupt_path)
print("CORRUPT_CHECKPOINT_OK")

print("ALL_EVAL_STATS_OK")

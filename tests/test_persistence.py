"""Offline save/load checks for both ML agents.

Run from the repo root: python tests/test_persistence.py
No game server is needed.
"""

import asyncio
import json
import os
import re
import sys
import tempfile
import threading
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "torch_agents"))

import runlog  # noqa: E402
import server as srv  # noqa: E402
import torch  # noqa: E402
from dqn_agent import TorchDQNAgent  # noqa: E402
from ml_client import LinearQAgent  # noqa: E402
from ml_env import N_ACTIONS, OBS_SIZE  # noqa: E402


def linear_check(folder):
    path = os.path.join(folder, "linear.json")
    agent = LinearQAgent(OBS_SIZE, N_ACTIONS)
    features = [0.25] * OBS_SIZE
    agent.training_steps = 123
    agent.update(features, 3, 2.5, features, False)
    expected = agent.q_values(features)
    agent.save(path)

    loaded = LinearQAgent(OBS_SIZE, N_ACTIONS)
    assert loaded.load(path)
    assert loaded.training_steps == 123
    assert loaded.q_values(features) == expected
    assert loaded.bias == agent.bias
    # version metadata round-trips and matches the live build
    v = loaded.ckpt_version
    assert v and v["obs_size"] == OBS_SIZE and v["n_actions"] == N_ACTIONS, v
    assert v["git_sha"] and v["config_hash"] and v["saved_at"], v
    print("LINEAR_PERSISTENCE_OK")


def linear_bad_checkpoint_check(folder):
    path = os.path.join(folder, "bad-linear.json")
    cases = [
        {"weights": [[0, 0, 0], [0]], "bias": [0, 0]},
        {
            "weights": [[0, 0, 0], [0, float("nan"), 0]],
            "bias": [0, 0],
        },
        {"weights": [[0, 0, 0], [0, 0, 0]], "bias": [0, float("inf")]},
        {
            "weights": [[0, 0, 0], [0, 0, 0]],
            "bias": [0, 0],
            "training_steps": "not-an-int",
        },
        {
            "weights": [[0, 0, 0], [0, 0, 0]],
            "bias": [0, 0],
            # Epsilon decay divides this by the decay length, and an int
            # beyond float precision overflows the division (#2046).
            "training_steps": 10**400,
        },
        [],
    ]
    for data in cases:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        agent = LinearQAgent(3, 2)
        original = [row[:] for row in agent.weights]
        assert not agent.load(path), data
        assert agent.weights == original

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("{")
    assert not LinearQAgent(3, 2).load(path)

    # The bound is exclusive and exact: 2**53 loads, one more is refused.
    from ml_client import MAX_TRAINING_STEPS

    for steps, expected in (
        (MAX_TRAINING_STEPS, True),
        (MAX_TRAINING_STEPS + 1, False),
    ):
        bounded = LinearQAgent(3, 2)
        bounded.training_steps = steps
        bounded.save(path)
        reloaded = LinearQAgent(3, 2)
        assert reloaded.load(path) is expected, steps
        assert reloaded.training_steps == (steps if expected else 0), steps
    print("LINEAR_BAD_CHECKPOINT_OK")


def linear_format_version_check(folder):
    path = os.path.join(folder, "format-linear.json")
    agent = LinearQAgent(OBS_SIZE, N_ACTIONS)
    agent.training_steps = 5
    agent.save(path)
    with open(path, encoding="utf-8") as fh:
        saved = json.load(fh)
    assert saved["format_version"] == 1, saved

    # A payload without the key is format 1.
    legacy = dict(saved)
    del legacy["format_version"]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(legacy, fh)
    loaded = LinearQAgent(OBS_SIZE, N_ACTIONS)
    assert loaded.load(path) and loaded.training_steps == 5

    # On the next schema bump the unversioned payload is refused instead of
    # being read as current, while an explicit current-format payload loads.
    from unittest.mock import patch

    with patch("ml_client.CHECKPOINT_FORMAT_VERSION", 2):
        assert not LinearQAgent(OBS_SIZE, N_ACTIONS).load(path)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(dict(saved, format_version=2), fh)
        assert LinearQAgent(OBS_SIZE, N_ACTIONS).load(path)

    # A newer or malformed format is refused and leaves the live weights alone.
    for bad in (2, "x", 0, None, True, 1.5):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(dict(saved, format_version=bad), fh)
        fresh = LinearQAgent(OBS_SIZE, N_ACTIONS)
        before = [row[:] for row in fresh.weights]
        assert not fresh.load(path), bad
        assert fresh.weights == before, bad
    print("LINEAR_FORMAT_VERSION_OK")


def torch_check(folder):
    path = os.path.join(folder, "torch.pt")
    agent = TorchDQNAgent()
    agent.q.q_head.bias.data.fill_(1.25)
    agent.target.load_state_dict(agent.q.state_dict())
    agent.t_step = 456
    agent.learn_step = 17
    agent.best_score = 89.5
    agent.save_weights(path)

    loaded = TorchDQNAgent()
    assert loaded.load_weights(path)
    assert loaded.t_step == 456
    assert loaded.learn_step == 17
    assert loaded.best_score == 89.5
    assert (
        loaded.q.q_head.bias.detach().tolist() == agent.q.q_head.bias.detach().tolist()
    )
    assert (
        loaded.target.q_head.bias.detach().tolist()
        == agent.target.q_head.bias.detach().tolist()
    )
    # #53: version metadata round-trips and matches the live build
    v = loaded.ckpt_version
    assert v and v["obs_size"] == OBS_SIZE and v["n_actions"] == N_ACTIONS, v
    assert v["git_sha"] and v["config_hash"] and v["saved_at"], v
    print("TORCH_PERSISTENCE_OK")


def version_root_check(folder):
    import versioning

    seen = {}

    def spy(obs_size, n_actions, root=None):
        seen["root"] = root
        return {"git_sha": "probe", "config_hash": "0" * 16, "saved_at": "now"}

    real = versioning.checkpoint_version
    versioning.checkpoint_version = spy
    try:
        TorchDQNAgent().save_weights(os.path.join(folder, "torch-root.pt"))
    finally:
        versioning.checkpoint_version = real
    assert seen.get("root") == ROOT, (seen, ROOT)
    print("TORCH_ROOT_OK")


def _same_torch_value(left, right):
    if isinstance(left, dict):
        return set(left) == set(right) and all(
            _same_torch_value(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same_torch_value(a, b) for a, b in zip(left, right, strict=False)
        )
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    return left == right


def _live_state(agent):
    """Every field a load may touch, copied for an exact rollback check."""
    import copy

    return {
        "q": copy.deepcopy(agent.q.state_dict()),
        "target": copy.deepcopy(agent.target.state_dict()),
        "optimizer": copy.deepcopy(agent.optimizer.state_dict()),
        "rnd_pred": copy.deepcopy(agent.rnd_pred.state_dict()),
        "rnd_target": copy.deepcopy(agent.rnd_target.state_dict()),
        "rnd_opt": copy.deepcopy(agent.rnd_opt.state_dict()),
        "rnd_mean": agent._rnd_mean,
        "rnd_var": agent._rnd_var,
        "ckpt_version": agent.ckpt_version,
        "t_step": agent.t_step,
        "learn_step": agent.learn_step,
        "best_score": agent.best_score,
    }


def _put_state(agent, snapshot):
    agent.q.load_state_dict(snapshot["q"])
    agent.target.load_state_dict(snapshot["target"])
    agent.optimizer.load_state_dict(snapshot["optimizer"])
    agent.rnd_pred.load_state_dict(snapshot["rnd_pred"])
    agent.rnd_target.load_state_dict(snapshot["rnd_target"])
    agent.rnd_opt.load_state_dict(snapshot["rnd_opt"])
    agent._rnd_mean = snapshot["rnd_mean"]
    agent._rnd_var = snapshot["rnd_var"]
    agent.ckpt_version = snapshot["ckpt_version"]
    agent.t_step = snapshot["t_step"]
    agent.learn_step = snapshot["learn_step"]
    agent.best_score = snapshot["best_score"]


def _assert_torch_state_equal(agent, before):
    """Every field the loader touches must match its pre-load value."""
    after = _live_state(agent)
    for key in ("q", "target", "optimizer", "rnd_pred", "rnd_target", "rnd_opt"):
        assert _same_torch_value(after[key], before[key]), key
    for key in (
        "rnd_mean",
        "rnd_var",
        "ckpt_version",
        "t_step",
        "learn_step",
        "best_score",
    ):
        assert after[key] == before[key], key


def torch_transactional_load_check(folder):
    """A load that fails after the networks were applied must leave a fresh
    agent byte-for-byte untouched (#990)."""
    path = os.path.join(folder, "transactional.pt")
    source = TorchDQNAgent()
    source.q.q_head.bias.data.fill_(-4.5)
    source.target.load_state_dict(source.q.state_dict())
    source.save_weights(path)

    agent = TorchDQNAgent()
    # Populate optimizer and RND state so their restoration is observable.
    for _ in range(16):
        agent.store(
            {
                "state": [0.1] * OBS_SIZE,
                "action": 0,
                "reward": 0.0,
                "next_state": [0.1] * OBS_SIZE,
                "next_mask": [1] * N_ACTIONS,
                "done": False,
            }
        )
    agent.learn()
    agent.update_rnd(torch.zeros(4, OBS_SIZE))
    agent.q.q_head.bias.data.fill_(1.25)
    agent.target.load_state_dict(agent.q.state_dict())
    agent.t_step = 456
    agent.learn_step = 17
    agent.best_score = 89.5
    agent._rnd_mean = 0.75
    agent._rnd_var = 2.5
    before = _live_state(agent)

    # Positive control: a complete checkpoint still loads in full.
    assert agent.load_weights(path)
    assert torch.equal(agent.q.q_head.bias.detach(), source.q.q_head.bias.detach())
    assert agent.t_step == 0
    print("TORCH_TXN_SUCCESS_OK")

    # Negative controls: restore the distinctive live state, then fail once
    # the valid networks are already applied (bad optimizer, bad metadata).
    _put_state(agent, before)
    good = torch.load(path, weights_only=True)
    bad_opt = os.path.join(folder, "transactional-bad-opt.pt")
    torch.save(dict(good, optimizer_state_dict={}), bad_opt)
    assert not agent.load_weights(bad_opt)
    _assert_torch_state_equal(agent, before)

    bad_meta = os.path.join(folder, "transactional-bad-meta.pt")
    torch.save(dict(good, training_steps="not-an-int"), bad_meta)
    assert not agent.load_weights(bad_meta)
    _assert_torch_state_equal(agent, before)

    # A saved negative variance is refused, not loaded into a later crash.
    for bad_value in (-1.0, float("nan"), float("inf")):
        bad_rnd = os.path.join(folder, f"transactional-bad-rnd-{bad_value}.pt")
        torch.save(dict(good, rnd_var=bad_value), bad_rnd)
        assert agent.load_weights(bad_rnd)
        assert agent._rnd_var == 1.0, (bad_value, agent._rnd_var)
        assert isinstance(agent.rnd_bonus([0.0] * OBS_SIZE), float)
    print("TORCH_BAD_RND_VAR_OK")
    print("TORCH_TRANSACTIONAL_LOAD_OK")


def runlog_check(folder):
    """Run records (#65): the manifest, the sample log and the traversal guard
    are the whole point -- a run that cannot be compared after it exits is the
    bug this file is here to stop."""
    root = os.path.join(folder, "runs")
    assert runlog.higher_is_better("score") is True
    assert runlog.higher_is_better("td_loss") is False
    assert runlog.rate_per_hour(None, 5) is None and runlog.rate_per_hour(10, 0) is None
    assert runlog.seed_everything(None) is False and runlog.seed_everything(7) is True

    run = runlog.start_run(
        "dqn", root=root, seed=7, label="unit", hparams={"lr": 1e-3, "device": None}
    )
    rid = run.run_id
    assert runlog.valid_run_id(rid), rid
    run.record(steps=100, score=5, td_loss=0.8)
    run.record(steps=200, score=12, td_loss=0.4)
    run.note(checkpoint="torch_agents/ml_weights.json")
    run.finish("finished", best_score=12)

    got = runlog.read_run(root, rid)
    assert got["status"] == "finished" and got["seed"] == 7 and got["label"] == "unit"
    assert got["metrics"]["score"] == 12 and got["metrics"]["score_hr"] > 0, got[
        "metrics"
    ]
    assert got["ended"] > got["started"] and got["elapsed"] > 0
    assert got["checkpoint"] == "torch_agents/ml_weights.json"
    # argparse namespaces hold Paths and Nones; the manifest must stay plain JSON.
    assert got["hparams"]["lr"] == 1e-3 and got["hparams"]["device"] is None
    # Session provenance (#318): every run carries a timestamped session id,
    # and a caller spanning one logical session passes a shared one through.
    _sid_pat = r"\d{8}-\d{6}-[0-9a-f]{6}"
    assert re.fullmatch(_sid_pat, got["session_id"]), got["session_id"]
    _kw = {"root": root, "seed": 9, "session_id": "20250101-000000-abc123"}
    with runlog.start_run("soak", **_kw) as sess:
        assert sess.manifest["session_id"] == "20250101-000000-abc123"
    assert runlog.read_run(root, sess.run_id)["session_id"] == _kw["session_id"]
    _s1, _s2 = runlog.new_session_id(), runlog.new_session_id()
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", _s1), _s1
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", _s2), _s2
    assert _s1 != _s2, (_s1, _s2)
    print("SESSION_ID_OK")
    samples = runlog.read_samples(root, rid)
    assert len(samples) == 2 and samples[-1]["score"] == 12
    assert samples[-1]["_ts"] >= samples[0]["_ts"]

    # A crash must land as status=failed, not as a permanent "running".
    try:
        with runlog.start_run("soak", root=root, seed=8) as crashed:
            crashed.record(episodes=3, mean_reward=1.5)
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    failed = [r for r in runlog.list_runs(root) if r["status"] == "failed"]
    assert len(failed) == 1 and "boom" in failed[0]["error"], failed
    assert failed[0]["metrics"]["episodes"] == 3

    # A torn final line (killed writer) costs that sample, not the file.
    with open(os.path.join(root, rid, "metrics.jsonl"), "a", encoding="utf-8") as fh:
        fh.write('{"_ts": 1, "score"')
    assert len(runlog.read_samples(root, rid)) == 2
    # An invalid UTF-8 byte costs its line, not a UnicodeDecodeError (#2221).
    utf8_id = "20260101-000001"
    os.makedirs(os.path.join(root, utf8_id), exist_ok=True)
    with open(os.path.join(root, utf8_id, "metrics.jsonl"), "wb") as fh:
        fh.write(b'{"_ts": 1, "score": 2}\n\xff\n')
    assert runlog.read_samples(root, utf8_id) == [{"_ts": 1, "score": 2}]

    # Ids reach the reader from a dashboard query string, so only the minted
    # shape may be joined onto the runs root.
    for bad in ("../../etc", "..", "", "20260101-120000/../..", "x" * 40, None):
        assert runlog.read_run(root, bad) is None, bad
        assert runlog.read_samples(root, bad) == [], bad

    # A never-finished run (killed trainer) still ages, or the Age column
    # reads "0s" forever.
    runlog.start_run("ml_client", root=root).record(steps=1)
    ages = [r["elapsed"] for r in runlog.list_runs(root) if r["status"] == "running"]
    assert ages and all(a >= 0 for a in ages), ages

    payload = runlog.runs_payload(root=root, ids=[rid])
    ids = [r["run_id"] for r in payload["runs"]]
    assert ids == sorted(ids, reverse=True), ids
    assert "series" not in runlog.runs_payload(root=root)
    assert len(payload["series"][rid]) == 2
    fields = {f["name"]: f["higher_is_better"] for f in payload["fields"]}
    assert fields.get("score") is True and fields.get("td_loss") is False, fields
    assert fields.get("score_hr") is True, fields
    # A directory with no manifest is skipped, not allowed to break the tab.
    os.makedirs(os.path.join(root, "20260101-999999", "junk"), exist_ok=True)
    assert len(runlog.list_runs(root)) == len(ids)

    # One deeply nested file is skipped like a torn line, not allowed to blank
    # the whole Runs tab (#2042).
    deep_id = "20260101-000000"
    deep_root = os.path.join(root, deep_id)
    os.makedirs(deep_root, exist_ok=True)
    nested = "[" * 100000 + "]" * 100000
    with open(os.path.join(deep_root, "run.json"), "w", encoding="utf-8") as fh:
        fh.write(nested)
    assert runlog.read_run(root, deep_id) is None
    with open(os.path.join(deep_root, "metrics.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(nested + "\n")
    assert runlog.read_samples(root, deep_id) == []
    # json accepts deeper nesting than the sanitizer walks: that one line is
    # dropped and the rest of the series survives (#2042).
    with open(os.path.join(root, rid, "metrics.jsonl"), "a", encoding="utf-8") as fh:
        fh.write("[" * 5000 + "]" * 5000 + "\n")
    assert len(runlog.runs_payload(root=root, ids=[rid])["series"][rid]) == 2

    # An error carries the absolute path it failed on, and /api/runs is
    # LAN-visible, so only the file name leaves the process (#2434).
    failed = runlog.start_run("soak", root=root)
    failed.finish(
        "failed",
        error="FileNotFoundError: [Errno 2] No such file or directory: "
        "'/home/operator/secret/ckpt.pt'",
    )

    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)

    for row in runlog.runs_payload(root=root)["runs"]:
        assert row.get("error") is None or "/home/operator" not in row["error"], row
        for text in strings(row):
            assert not text.startswith("/"), text
            assert not re.match(r"[A-Za-z]:[\\/]", text), text
            assert "/home/" not in text and "C:\\Users" not in text, text

    # A redaction that drops or empties the whole error would pass the
    # checks above, so the file name and the message tail must survive
    # (#2473).
    failed_row = next(
        row
        for row in runlog.runs_payload(root=root)["runs"]
        if row["run_id"] == failed.run_id
    )
    assert "ckpt.pt" in failed_row["error"], failed_row
    assert "No such file or directory" in failed_row["error"], failed_row

    assert runlog.redact_paths("open /home/op/secret/ckpt.pt failed") == (
        "open ckpt.pt failed"
    )
    assert (
        runlog.redact_paths(r"open C:\Users\op\model.pt failed")
        == "open model.pt failed"
    )
    assert runlog.redact_paths("see https://example.com/x and 3/4") == (
        "see https://example.com/x and 3/4"
    )
    # A whitespace path keeps no directory tail, a quoted one may contain
    # spaces, and a file URL and a non-string error are redacted too (#2472).
    assert runlog.redact_paths("open /home/op/my models/ckpt.pt failed") == (
        "open ckpt.pt failed"
    )
    assert runlog.redact_paths("open '/home/op/my models/ckpt.pt' failed") == (
        "open 'ckpt.pt' failed"
    )
    assert runlog.redact_paths("see file:///home/op/x.pt") == "see x.pt"
    assert (
        runlog.public_run({"run_id": "r", "error": {"path": "/home/op/x.pt"}})["error"]
        == "{'path': 'x.pt'}"
    )
    assert runlog.public_run({"run_id": "r", "error": 5})["error"] == "5"

    # Retention: past the cap a finished run goes at once, a fresh "running"
    # one stays (it may be live), and a stale one goes (a kill leaves it
    # "running" forever).
    prune_root = os.path.join(folder, "runs_prune")

    def add_run(name, status, age=0.0):
        path = os.path.join(prune_root, name)
        os.makedirs(path)
        with open(
            os.path.join(path, runlog.MANIFEST_NAME), "w", encoding="utf-8"
        ) as fh:
            json.dump(
                {"run_id": name, "started": 1.0, "status": status, "metrics": {}}, fh
            )
        if age:
            stamp = time.time() - age
            os.utime(path, (stamp, stamp))
        return path

    for n in range(1, 6):
        add_run(f"20260101-00000{n}", "finished")
    add_run("20250101-000000", "running", runlog.STALE_RUN_SECONDS + 60)
    add_run("20260101-000009", "running")
    assert runlog.prune_runs(prune_root, keep=2) == 5
    assert sorted(os.listdir(prune_root)) == [
        "20260101-000005",
        "20260101-000009",
    ], sorted(os.listdir(prune_root))

    # start_run keeps the index at the cap by itself.
    cap_root = os.path.join(folder, "runs_cap")
    for n in range(runlog.MAX_RUN_RECORDS + 3):
        path = os.path.join(cap_root, f"20250101-{n:06d}")
        os.makedirs(path)
        with open(
            os.path.join(path, runlog.MANIFEST_NAME), "w", encoding="utf-8"
        ) as fh:
            json.dump(
                {
                    "run_id": os.path.basename(path),
                    "started": 1.0,
                    "status": "finished",
                },
                fh,
            )
    capped = runlog.start_run("soak", root=cap_root)
    assert len(os.listdir(cap_root)) == runlog.MAX_RUN_RECORDS
    assert os.path.isdir(capped.path)
    print("RUNLOG_PRUNE_OK")
    print("RUNLOG_OK")


def runlog_sendback_check(folder):
    """The #65 review findings: a query string is attacker-controlled, a bool
    extra is not a metric, and two trainers can start in the same second."""
    root = os.path.join(folder, "runs2")

    # --- query parsing (#6) ------------------------------------------------
    # Only the LAST runs= used to survive, so a multi-param query silently dropped
    # every earlier one. Ids are minted-shape-checked, so use real shapes here.
    assert runlog.parse_run_ids("?runs=20260101-120000&runs=20260101-130000") == [
        "20260101-120000",
        "20260101-130000",
    ]
    # A percent-encoded id never reached valid_run_id before, and an encoded
    # traversal is the case that matters.
    assert runlog.parse_run_ids("?runs=20260101-1200%30") == []
    assert runlog.parse_run_ids("?runs=..%2f..%2fetc") == []
    # 100k ids is 100k file opens per request unless the caller caps it.
    flood = "?" + "&".join(f"runs=20260101-{i:06d}" for i in range(100000))
    assert len(runlog.parse_run_ids(flood)) == runlog.MAX_RUN_IDS
    # Over-long query strings are truncated before parsing, not parsed slowly.
    assert len(runlog.parse_run_ids("?" + "x" * (runlog.MAX_QUERY_CHARS + 5000))) == 0
    # Duplicates collapse: two boxes for one run must not open it twice.
    assert runlog.parse_run_ids("?runs=20260101-120000,20260101-120000") == [
        "20260101-120000"
    ]
    # runs_payload re-validates, so a caller bypassing parse_run_ids is safe too.
    assert runlog.runs_payload(root=root, ids=["../../etc"])["series"] == {}

    # --- bool extras (#8) --------------------------------------------------
    # stopped=True is a state flag, not a metric; as a manifest key it vanished
    # from the dashboard's field list and could never be compared.
    with runlog.start_run("torch_farm", root=root) as b:
        b.record(steps=5, total_reward=1.0)
        b.finish("finished", steps=5, stopped=True, crash_reason=None)
    m = runlog.read_run(root, b.run_id)
    assert m["metrics"]["stopped"] is True, m["metrics"]
    assert m["metrics"]["crash_reason"] is None
    assert m["metrics"]["steps"] == 5
    assert any(
        f["name"] == "stopped" for f in runlog.runs_payload(root=root)["fields"]
    ), "bool field missing"

    # --- direction (#5) ---------------------------------------------------
    # A substring match called these "higher", so a loss was ranked as a win.
    # A loss, though, must still rank by its own end.
    for tok in ("td_loss", "rnd_loss", "loss", "mae", "rmse", "value_error"):
        assert runlog.higher_is_better(tok) is False, tok
    # Direction is a whole word, not a fragment: "gloss" (g-loss) and "terror"
    # (t-error) are not losses.
    for tok in (
        "gloss",
        "terror",
        "my_lossy_metric",
        "losses",
        "runtimE",
        "myloss",
        "avg_reward",
    ):
        assert runlog.higher_is_better(tok) is True, tok

    # --- same-second collision (#4) ---------------------------------------
    # exists()+makedirs(exist_ok=True) raced: two runs could share one run.json
    # and interleave their jsonl.
    made = {runlog.start_run("ml_client", root=root).run_id for _ in range(4)}
    assert len(made) == 4, made

    # --- per-kind columns (#1) -------------------------------------------
    kinds = runlog.kind_fields(
        [
            {"kind": "dqn", "metrics": {"steps": 1, "total_steps": 1}},
            {"kind": "ml_botfarm", "metrics": {"fitness": 1.0}},
            {"kind": "soak", "metrics": {"episodes": 2}},
        ]
    )
    assert kinds["ml_botfarm"] == ["fitness"], kinds
    assert kinds["soak"] == ["episodes"], kinds
    # A kind the table has never seen still gets its canonical columns rather
    # than nothing, so a first botfarm run is readable.
    assert runlog.kind_fields(
        [{"kind": "ml_botfarm", "metrics": {"top_score": 4}}]
    ) == {"ml_botfarm": ["top_score"]}, runlog.kind_fields(
        [{"kind": "ml_botfarm", "metrics": {"top_score": 4}}]
    )
    # An empty index still needs columns for the picker to have anything.
    assert runlog.kind_fields([]) == {}, runlog.kind_fields([])

    # --- no absolute path to the client (#7) -----------------------------
    assert runlog.runs_payload(root=root)["root_name"] == "runs2"
    assert "root" not in runlog.runs_payload(root=root)
    print("RUNLOG_SENDBACK_OK")


def runlog_pkg_import_check():
    """soak.py imports runlog as ml.runlog, which leaves ml/ off sys.path, so
    the flat `import versioning` cannot resolve.  Provenance must survive that
    or every soak run is an unidentifiable row; the sys.path squash is what
    makes this the same import shape."""
    import subprocess

    probe = (
        "import os, sys; "
        "sys.path = [p for p in sys.path if os.path.basename(p) != 'ml']; "
        "assert not any(os.path.basename(p) == 'ml' for p in sys.path); "
        "import ml.runlog as rl; "
        "p = rl._provenance(); print(p['git_sha'], p['config_hash'])"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    sha, _, cfg = res.stdout.strip().partition(" ")
    assert len(sha) >= 7 and cfg, res.stdout
    print("RUNLOG_PKG_IMPORT_OK")


def runlog_concurrent_writers_check(folder):
    """Two threads recording into one run (#1816): every writer used the same
    path + ".tmp", so one os.replace hit a sharing violation and its thread
    died with its remaining samples, and an older manifest could replace a
    newer one."""
    from unittest.mock import patch

    root = os.path.join(folder, "runs_race")
    run = runlog.start_run("probe", root=root)
    replaced = []
    real_replace = runlog.os.replace

    def recording_replace(src, dst):
        real_replace(src, dst)
        replaced.append(os.path.basename(src))

    errors = []

    def worker(tag):
        try:
            for i in range(100):
                run.record(metric=f"{tag}{i}")
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(f"{tag}: {type(exc).__name__}: {exc}")

    with patch.object(runlog.os, "replace", recording_replace):
        threads = [threading.Thread(target=worker, args=(tag,)) for tag in ("a", "b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert not errors, errors
    samples = runlog.read_samples(root, run.run_id)
    assert len(samples) == 200, len(samples)
    manifest = runlog.read_run(root, run.run_id)
    # The manifest describes the newest sample, never an older one that
    # happened to finish its write last.
    assert manifest["metrics"]["metric"] == samples[-1]["metric"], (
        manifest["metrics"],
        samples[-1],
    )
    # A shared temp name is the root cause: one writer truncates another's
    # file between its dump and its replace.
    assert len(set(replaced)) == len(replaced), "writers shared a manifest temp file"
    print("RUNLOG_CONCURRENT_WRITERS_OK")


def freight_refund_persistence_check(folder):
    """Terminal freight refunds survive a save/load cycle (#857)."""
    path = os.path.join(folder, "freight.json")
    saved = (
        srv.FREIGHT,
        srv._freight_counter,
        srv._freight_dirty,
        srv.FREIGHT_FILE_BLOCKED,
    )
    row = {
        "poster": "Poster",
        "poster_kind": "player",
        "hauler": "Hauler",
        "origin": "market",
        "destination": "smithy",
        "items": [],
        "fee": 20,
        "deposit": 10,
        "bonus": 0,
        "bonus_until": 0.0,
        "posted_at": 1.0,
        "expires_at": 100.0,
        "state": "lost",
        "refund": 30,
        "delivered_at": 0.0,
        "lost_at": 50.0,
    }
    try:
        srv.FREIGHT = {}
        srv.FREIGHT_FILE_BLOCKED = False
        srv.FREIGHT[1] = dict(row, id=1)
        srv.FREIGHT[2] = dict(row, id=2, state="open")
        srv.FREIGHT[3] = dict(row, id=3, state="open", refund=0, items=["rat_tail"])
        srv.FREIGHT[4] = dict(row, id=4, refund=0)
        assert srv.save_freight(path) is True
        srv.FREIGHT = {}
        loaded = srv.load_freight(path)
        assert set(loaded) == {1, 3}, loaded
        assert loaded[1]["state"] == "lost" and loaded[1]["refund"] == 30, loaded[1]
        assert loaded[1]["items"] == [], loaded[1]
        assert loaded[3]["items"] == ["rat_tail"], loaded[3]
        srv.FREIGHT = loaded
        poster = srv.Player(
            ws=None,
            id=1,
            name="Poster",
            logged_in=False,
            hp=10,
            max_hp=10,
            room="market",
            gold=0,
            inventory=[],
        )
        owed = srv._freight_flush_refunds(poster)
        assert owed == 30 and poster.gold == 30, (owed, poster.gold)
        assert loaded[1]["refund"] == 0, loaded[1]
    finally:
        (
            srv.FREIGHT,
            srv._freight_counter,
            srv._freight_dirty,
            srv.FREIGHT_FILE_BLOCKED,
        ) = saved
    print("FREIGHT_REFUND_PERSISTENCE_OK")


def freight_death_refund_save_load_check(folder):
    """A real hauler death leaves a refund row that survives save/load (#872).

    The #857 check injects an empty-items row by hand. Here a real package goes
    post -> accept -> death, so a production pop that drops the items key is
    caught before the row reaches disk.
    """
    path = os.path.join(folder, "freight-death-refund.json")
    marker = "ISSUE872_REFUND_MARKER"
    saved = (
        srv.FREIGHT,
        srv._freight_counter,
        srv._freight_dirty,
        srv.FREIGHT_FILE_BLOCKED,
        dict(srv.FREIGHT_STATS),
    )
    try:
        srv.FREIGHT = {}
        srv.FREIGHT_FILE_BLOCKED = False
        poster = srv.Player(
            ws=None,
            id=1,
            name=marker,
            logged_in=False,
            hp=10,
            max_hp=10,
            room="market",
            gold=100,
            inventory=[marker],
        )
        hauler = srv.Player(
            ws=None,
            id=2,
            name="Issue872Hauler",
            logged_in=True,
            hp=10,
            max_hp=10,
            room="market",
            gold=50,
            inventory=[],
        )
        asyncio.run(
            srv.cmd_freight(
                poster,
                {
                    "action": "post",
                    "destination": "smithy",
                    "fee": 20,
                    "items": [marker],
                },
            )
        )
        rec = next(iter(srv.FREIGHT.values()))
        assert rec["items"] == [marker], rec
        deposit = rec["deposit"]
        asyncio.run(srv.cmd_freight(hauler, {"action": "accept", "id": rec["id"]}))
        assert rec["state"] == "carried", rec["state"]
        srv._freight_release_on_death(hauler, "deep_forest")
        assert rec["state"] == "lost", rec["state"]
        assert rec["items"] == [], rec
        assert marker in srv._ground_items("deep_forest")
        expected = 20 + deposit
        assert rec["refund"] == expected, rec["refund"]
        assert srv.save_freight(path) is True
        cid = rec["id"]
        srv.FREIGHT = {}
        loaded = srv.load_freight(path)
        assert cid in loaded, loaded
        assert loaded[cid]["poster"] == marker.lower(), loaded[cid]
        assert (
            loaded[cid]["state"] == "lost" and loaded[cid]["refund"] == expected
        ), loaded[cid]
        assert loaded[cid]["items"] == [], loaded[cid]
        srv.FREIGHT = loaded
        poster.gold = 0
        owed = srv._freight_flush_refunds(poster)
        assert owed == expected and poster.gold == expected, (owed, poster.gold)
        assert loaded[cid]["refund"] == 0, loaded[cid]
    finally:
        srv._remove_ground("deep_forest", marker)
        (
            srv.FREIGHT,
            srv._freight_counter,
            srv._freight_dirty,
            srv.FREIGHT_FILE_BLOCKED,
            stats,
        ) = saved
        srv.FREIGHT_STATS.clear()
        srv.FREIGHT_STATS.update(stats)
    print("FREIGHT_DEATH_REFUND_SAVE_LOAD_OK")


def freight_delivered_refund_persistence_check(folder):
    """A delivered refund survives load and settles on flush or retention (#905)."""
    path = os.path.join(folder, "freight-delivered-refund.json")
    saved = (
        srv.FREIGHT,
        srv._freight_counter,
        srv._freight_dirty,
        srv.FREIGHT_FILE_BLOCKED,
        srv._freight_station_at,
        srv._scores_dirty,
        dict(srv.FREIGHT_STATS),
    )
    row = {
        "poster": "LatePoster",
        "poster_kind": "player",
        "hauler": "LateHauler",
        "origin": "market",
        "destination": "smithy",
        "items": ["rat_tail"],
        "fee": 20,
        "deposit": 0,
        "bonus": 5,
        "bonus_until": 0.0,
        "posted_at": 1.0,
        "expires_at": 100.0,
        "state": "delivered",
        "refund": 5,
        "delivered_at": 50.0,
        "lost_at": 0.0,
    }
    try:
        srv.FREIGHT = {}
        srv.FREIGHT_FILE_BLOCKED = False
        srv.FREIGHT[1] = dict(row, id=1)
        assert srv.save_freight(path) is True
        srv.FREIGHT = {}
        loaded = srv.load_freight(path)
        assert set(loaded) == {1}, loaded
        assert loaded[1]["state"] == "delivered", loaded[1]
        assert loaded[1]["refund"] == 5, loaded[1]
        srv.FREIGHT = loaded
        poster = srv.Player(
            ws=None,
            id=1,
            name="LatePoster",
            logged_in=False,
            hp=10,
            max_hp=10,
            room="market",
            gold=0,
            inventory=[],
        )
        owed = srv._freight_flush_refunds(poster)
        assert owed == 5 and poster.gold == 5, (owed, poster.gold)
        assert loaded[1]["refund"] == 0, loaded[1]

        # A refund nobody flushed is banked before retention deletes the row.
        srv.SCORES.pop("lateposter", None)
        loaded[1]["refund"] = 5
        loaded[1]["delivered_at"] = 1.0
        now = loaded[1]["delivered_at"] + srv.FREIGHT_DELIVERED_RETENTION_SECONDS + 1
        srv._freight_station_at = now
        srv.prune_freight(now)
        assert 1 not in srv.FREIGHT, srv.FREIGHT
        assert srv.get_score_entry("LatePoster")["gold_bank"] == 5
    finally:
        srv.SCORES.pop("lateposter", None)
        (
            srv.FREIGHT,
            srv._freight_counter,
            srv._freight_dirty,
            srv.FREIGHT_FILE_BLOCKED,
            srv._freight_station_at,
            srv._scores_dirty,
            stats,
        ) = saved
        srv.FREIGHT_STATS.clear()
        srv.FREIGHT_STATS.update(stats)
    print("FREIGHT_DELIVERED_REFUND_PERSISTENCE_OK")


def freight_stats_round_trip_check(folder):
    """Freight stats survive a save/load cycle (#908)."""
    path = os.path.join(folder, "freight-stats.json")
    saved = (
        srv.FREIGHT,
        srv._freight_counter,
        srv._freight_dirty,
        srv.FREIGHT_FILE_BLOCKED,
        dict(srv.FREIGHT_STATS),
    )
    try:
        srv.FREIGHT = {}
        srv.FREIGHT_FILE_BLOCKED = False
        expected = dict(srv.FREIGHT_STATS)
        expected["posted"] = 7
        expected["delivered"] = 3
        expected["deposits_forfeited"] = 42
        srv.FREIGHT_STATS.clear()
        srv.FREIGHT_STATS.update(expected)
        assert srv.save_freight(path) is True
        srv.FREIGHT_STATS.clear()
        assert srv.load_freight(path) == {}
        assert srv.FREIGHT_STATS == expected, srv.FREIGHT_STATS

        # Older files (no stats key) or a null stats field still load.
        for payload in (
            {"version": srv.FREIGHT_VERSION, "contracts": []},
            {"version": srv.FREIGHT_VERSION, "contracts": [], "stats": None},
        ):
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            srv.FREIGHT_STATS.clear()
            assert srv.load_freight(path) == {}, payload
            assert srv.FREIGHT_STATS == {}, srv.FREIGHT_STATS
    finally:
        (
            srv.FREIGHT,
            srv._freight_counter,
            srv._freight_dirty,
            srv.FREIGHT_FILE_BLOCKED,
            stats,
        ) = saved
        srv.FREIGHT_STATS.clear()
        srv.FREIGHT_STATS.update(stats)
    print("FREIGHT_STATS_ROUND_TRIP_OK")


def freight_backup_recovery_check(folder):
    """A torn primary falls back to the .1 backup instead of losing freight (#934)."""
    path = os.path.join(folder, "freight-backup.json")
    saved = (
        srv.FREIGHT,
        srv._freight_counter,
        srv._freight_dirty,
        srv.FREIGHT_FILE_BLOCKED,
        dict(srv.FREIGHT_STATS),
    )
    row = {
        "poster": "Poster",
        "poster_kind": "player",
        "hauler": None,
        "origin": "market",
        "destination": "smithy",
        "items": ["rat_tail"],
        "fee": 20,
        "deposit": 2,
        "bonus": 0,
        "bonus_until": 0.0,
        "posted_at": 1.0,
        "expires_at": 100.0,
        "state": "open",
        "refund": 0,
        "delivered_at": 0.0,
        "lost_at": 0.0,
    }
    try:
        srv.FREIGHT = {}
        srv.FREIGHT_FILE_BLOCKED = False
        srv.FREIGHT[1] = dict(row, id=1)
        assert srv.save_freight(path) is True
        srv.FREIGHT[2] = dict(row, id=2)
        assert srv.save_freight(path) is True
        assert os.path.exists(path + ".1"), "backup not written"
        # A torn primary must not strand the contract rotation saved in .1.
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("{")
        srv.FREIGHT = {}
        loaded = srv.load_freight(path)
        assert set(loaded) == {1}, loaded
        assert loaded[1]["state"] == "open", loaded[1]
        assert loaded[1]["items"] == ["rat_tail"], loaded[1]
    finally:
        (
            srv.FREIGHT,
            srv._freight_counter,
            srv._freight_dirty,
            srv.FREIGHT_FILE_BLOCKED,
            stats,
        ) = saved
        srv.FREIGHT_STATS.clear()
        srv.FREIGHT_STATS.update(stats)
    print("FREIGHT_BACKUP_RECOVERY_OK")


def freight_station_delivery_persistence_check(folder):
    """A delivered station row keeps its items key across save/load (#935)."""
    path = os.path.join(folder, "freight-station-delivery.json")
    saved = (
        srv.FREIGHT,
        srv._freight_counter,
        srv._freight_dirty,
        srv.FREIGHT_FILE_BLOCKED,
        srv._freight_station_at,
        dict(srv.FREIGHT_STATS),
    )
    item = sorted(srv.ITEM_DEFS)[0]
    origin = "market"
    hauler_name = "StationDeliveryHauler"
    destination = None
    try:
        srv.FREIGHT = {}
        srv.FREIGHT_FILE_BLOCKED = False
        srv._freight_station_at = 0.0
        srv._add_ground(origin, item)
        srv.tick_station_freight(time.time())
        rec = next(iter(srv.FREIGHT.values()))
        assert rec["poster_kind"] == "station" and rec["state"] == "open", rec
        destination = rec["destination"]
        hauler = srv.Player(
            ws=None,
            id=99,
            name=hauler_name,
            logged_in=True,
            hp=20,
            max_hp=20,
            room=rec["origin"],
            gold=100,
            inventory=[],
        )
        srv.players[hauler_name] = hauler
        asyncio.run(srv.cmd_freight(hauler, {"action": "accept", "id": rec["id"]}))
        assert rec["state"] == "carried", rec["state"]
        hauler.room = destination
        asyncio.run(srv.cmd_freight(hauler, {"action": "deliver", "id": rec["id"]}))
        assert rec["state"] == "delivered", rec["state"]
        assert rec["items"] == [], rec
        cid = rec["id"]
        assert srv.save_freight(path) is True
        srv.FREIGHT = {}
        loaded = srv.load_freight(path)
        assert cid in loaded, loaded
        assert loaded[cid]["state"] == "delivered", loaded[cid]
        assert loaded[cid]["items"] == [], loaded[cid]
    finally:
        srv.players.pop(hauler_name, None)
        for room in (origin, destination):
            if room is not None and item in srv._ground_items(room):
                srv._remove_ground(room, item)
        (
            srv.FREIGHT,
            srv._freight_counter,
            srv._freight_dirty,
            srv.FREIGHT_FILE_BLOCKED,
            srv._freight_station_at,
            stats,
        ) = saved
        srv.FREIGHT_STATS.clear()
        srv.FREIGHT_STATS.update(stats)
    print("FREIGHT_STATION_DELIVERY_PERSISTENCE_OK")


with tempfile.TemporaryDirectory() as folder:
    linear_check(folder)
    linear_bad_checkpoint_check(folder)
    linear_format_version_check(folder)
    torch_check(folder)
    version_root_check(folder)
    torch_transactional_load_check(folder)
    runlog_check(folder)
    runlog_sendback_check(folder)
    runlog_pkg_import_check()
    runlog_concurrent_writers_check(folder)
    freight_refund_persistence_check(folder)
    freight_death_refund_save_load_check(folder)
    freight_delivered_refund_persistence_check(folder)
    freight_stats_round_trip_check(folder)
    freight_backup_recovery_check(folder)
    freight_station_delivery_persistence_check(folder)
print("PERSISTENCE_ALL_OK")

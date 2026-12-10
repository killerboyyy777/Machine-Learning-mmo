"""Cross-release save matrix for every registered durable store (#1494).

Each fixture under tests/fixtures/durable/<store>/v<N>.json opens through the
real adapter in a subprocess with an isolated data directory. A fixture newer
than the store's current version must stay on disk, block saving and report
blocked. Expected decoded states live in matrix.json beside the fixtures.

Run from the repo root:  python tests/test_durable_matrix.py
Re-record after a deliberate contract change:
    RECORD_MATRIX=1 python tests/test_durable_matrix.py
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
FIXTURES = ROOT / "tests" / "fixtures" / "durable"
MATRIX = FIXTURES / "matrix.json"
TOURNAMENT = "tournament"

PROBE = r"""
import json
import os
import sys

import server as srv
from ml.modes import tournament as tour

jobs = json.load(open(sys.argv[1], encoding="utf-8"))
os.makedirs(srv.DATA_DIR, exist_ok=True)

stores = {}
for name, store in srv.DURABLE._stores.items():
    stores[name] = {"versions": list(store.adapter.versions)}
stores["tournament"] = {"versions": list(range(1, tour.STATE_VERSION + 1))}

results = []
for job in jobs:
    name = job["store"]
    payload = open(job["fixture"], "rb").read()
    version = job["version"]
    if name == "tournament":
        path = srv.TOURNAMENT_FILE
        with open(path, "wb") as handle:
            handle.write(payload)
        before = open(path, "rb").read()
        state = tour.load_state(path)
        after_open = open(path, "rb").read()
        saved = None
        if version > tour.STATE_VERSION:
            saved = tour.save_state(state, path)
        after_save = open(path, "rb").read()
        results.append(
            {
                "store": name,
                "version": version,
                "state": state,
                "blocked": None,
                "recovered": None,
                "unchanged_after_open": before == after_open,
                "save_result": saved,
                "unchanged_after_save": after_open == after_save,
            }
        )
        continue
    store = srv.DURABLE.store(name)
    adapter = store.adapter
    if adapter.blocked is not None:
        adapter.blocked.set(False)
    if adapter.recovered is not None:
        adapter.recovered.set(False)
    if adapter.pending is not None:
        adapter.pending.set(None)
    store._own_blocked = False
    path = adapter.path()
    with open(path, "wb") as handle:
        handle.write(payload)
    before = open(path, "rb").read()
    opened = store.open()
    after_open = open(path, "rb").read()
    saved = None
    if version > max(adapter.versions):
        saved = store.save()
    after_save = open(path, "rb").read()
    results.append(
        {
            "store": name,
            "version": version,
            "state": opened.state,
            "blocked": opened.blocked,
            "recovered": opened.recovered,
            "unchanged_after_open": before == after_open,
            "save_result": saved,
            "unchanged_after_save": after_open == after_save,
        }
    )
print("MATRIX " + json.dumps({"stores": stores, "results": results}, sort_keys=True))
"""


def _version(path):
    return int(path.stem[1:])


def _jobs():
    jobs = []
    for directory in sorted(path for path in FIXTURES.iterdir() if path.is_dir()):
        for fixture in sorted(directory.glob("v*.json"), key=_version):
            jobs.append(
                {
                    "store": directory.name,
                    "version": _version(fixture),
                    "fixture": str(fixture),
                }
            )
    return jobs


def _run(jobs):
    with tempfile.TemporaryDirectory() as tmp:
        job_file = os.path.join(tmp, "jobs.json")
        with open(job_file, "w", encoding="utf-8") as handle:
            json.dump(jobs, handle)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
        env["TEXTMMO_DATA_DIR"] = os.path.join(tmp, "data")
        proc = subprocess.run(
            [sys.executable, "-c", PROBE, job_file],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        lines = [
            line for line in proc.stdout.splitlines() if line.startswith("MATRIX ")
        ]
        assert len(lines) == 1, proc.stdout[-4000:]
        return json.loads(lines[0][len("MATRIX ") :])


def _expectations(results):
    expect = {}
    for result in results:
        key = "%s/v%d" % (result["store"], result["version"])
        expect[key] = {"state": result["state"], "blocked": result["blocked"]}
    return expect


def test_matrix():
    jobs = _jobs()
    assert jobs, "no fixtures found"
    data = _run(jobs)
    stores = data["stores"]
    results = {("%s/v%d" % (r["store"], r["version"])): r for r in data["results"]}
    coverage = {path.name for path in FIXTURES.iterdir() if path.is_dir()}
    assert coverage - {TOURNAMENT} == set(stores) - {TOURNAMENT}, (
        coverage,
        sorted(stores),
    )
    assert TOURNAMENT in coverage
    for result in results.values():
        assert result["unchanged_after_open"], (
            result["store"],
            result["version"],
            "open rewrote the fixture",
        )
        current = max(stores[result["store"]]["versions"])
        if result["version"] > current:
            if result["store"] != TOURNAMENT:
                assert result["blocked"] is True, (
                    result["store"],
                    "future not blocked",
                )
            assert result["save_result"] is False, (
                result["store"],
                "future version was overwritten",
            )
            assert result["unchanged_after_save"], (
                result["store"],
                "save rewrote the newer file",
            )
    # Independent checks on the interesting migrations, so a mistaken record
    # cannot make the golden agree with itself.
    scores = results["scores/v0"]["state"]
    assert scores == {"bob": {"gold": 5}}, scores
    for key in ("companions/v1", "companions/v2"):
        state = results[key]["state"]
        assert state["alice"]["companions"][0]["species"] == "mule", state
    tournament = results["tournament/v1"]["state"]
    assert tournament["version"] == 2 and isinstance(tournament["league"], dict)

    if os.environ.get("RECORD_MATRIX"):
        with open(MATRIX, "w", encoding="utf-8") as handle:
            json.dump(
                {"expect": _expectations(data["results"])},
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
        print("RECORDED", MATRIX)
        return
    with open(MATRIX, encoding="utf-8") as handle:
        expect = json.load(handle)["expect"]
    assert set(expect) == set(results), (sorted(expect), sorted(results))
    for key in sorted(results):
        assert results[key]["state"] == expect[key]["state"], key
        assert results[key]["blocked"] == expect[key]["blocked"], key
    print("DURABLE_MATRIX_OK")


if __name__ == "__main__":
    test_matrix()

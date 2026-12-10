"""Cross-release save matrix for every registered durable store (#1494).

Each fixture under tests/fixtures/durable/<store>/v<N>.json opens through the
real adapter in a subprocess with an isolated data directory, one subprocess
per store so no fixture can read another's leftovers. A fixture newer than the
store's current version must stay on disk, block saving and report blocked; a
newer backup behind a corrupt primary must survive too. Expected decoded
states live in matrix.json beside the fixtures.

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
import time

import server as srv
from ml.modes import tournament as tour

with open(sys.argv[1], encoding="utf-8") as handle:
    jobs = json.load(handle)
os.makedirs(srv.DATA_DIR, exist_ok=True)

stores = {}
for name, store in srv.DURABLE._stores.items():
    adapter = store.adapter
    stores[name] = {
        "versions": list(adapter.versions),
        "empty": adapter.empty(),
        "generations": adapter.generations(),
    }
stores["tournament"] = {
    "versions": list(range(1, tour.STATE_VERSION + 1)),
    "empty": None,
    "generations": 0,
}


def read(path):
    with open(path, "rb") as handle:
        return handle.read()


def run_job(job, backup=None):
    name = job["store"]
    version = job["version"]
    payload = read(job["fixture"])
    if name == "tournament":
        path = srv.TOURNAMENT_FILE
        with open(path, "wb") as handle:
            handle.write(payload)
        before = read(path)
        state = tour.load_state(path)
        after_open = read(path)
        saved = None
        if version > tour.STATE_VERSION:
            saved = tour.save_state(state, path)
        after_save = read(path)
        return {
            "store": name,
            "version": version,
            "backup_version": None,
            "kind": "file",
            "state": state,
            "blocked": None,
            "recovered": None,
            "unchanged_after_open": before == after_open,
            "save_result": saved,
            "unchanged_after_save": after_open == after_save,
            "backup_unchanged": None,
            "extra": {},
        }
    store = srv.DURABLE.store(name)
    adapter = store.adapter
    if adapter.blocked is not None:
        adapter.blocked.set(False)
    if adapter.recovered is not None:
        adapter.recovered.set(False)
    if adapter.pending is not None:
        adapter.pending.set(None)
    store._own_blocked = False
    if name == "trust":
        srv._REPORTED_OUTCOMES.clear()
    if name == "freight":
        for key in srv.FREIGHT_STATS:
            srv.FREIGHT_STATS[key] = 0
    path = adapter.path()
    for index in range(6):
        leftover = path if index == 0 else "%s.%d" % (path, index)
        if os.path.exists(leftover):
            os.remove(leftover)
    if name == "intel" and backup is None and version == max(adapter.versions):
        # Intel rows expire, so a static fixture cannot keep one: stamp now.
        parsed = json.loads(payload)
        for row in parsed.get("observations", []):
            row["ts"] = time.time() - 60.0
        payload = json.dumps(parsed).encode()
    with open(path, "wb") as handle:
        handle.write(b"{not json" if backup is not None else payload)
    backup_before = None
    if backup is not None:
        backup_before = read(backup)
        with open(path + ".1", "wb") as handle:
            handle.write(backup_before)
    before = read(path)
    opened = store.open()
    after_open = read(path)
    saved = None
    if version > max(adapter.versions) or backup is not None:
        saved = store.save()
    after_save = read(path)
    backup_unchanged = None
    if backup is not None:
        backup_unchanged = read(path + ".1") == backup_before
    extra = {}
    if name == "trust":
        extra["reported"] = sorted(list(row) for row in srv._REPORTED_OUTCOMES)
    if name == "freight":
        extra["stats"] = {key: value for key, value in srv.FREIGHT_STATS.items() if value}
    return {
        "store": name,
        "version": version,
        "backup_version": None,
        "kind": "backup" if backup is not None else "file",
        "state": opened.state,
        "blocked": opened.blocked,
        "recovered": opened.recovered,
        "unchanged_after_open": before == after_open,
        "save_result": saved,
        "unchanged_after_save": after_open == after_save,
        "backup_unchanged": backup_unchanged,
        "extra": extra,
    }


results = [run_job(job) for job in jobs]
for name in sorted({job["store"] for job in jobs}):
    if name == "tournament" or not stores[name]["generations"]:
        continue
    own = [job for job in jobs if job["store"] == name]
    current = max(stores[name]["versions"])
    primary = next(job for job in own if job["version"] == current)
    future = next((job for job in own if job["version"] > current), None)
    if future is None:
        continue
    result = run_job(primary, backup=future["fixture"])
    result["backup_version"] = future["version"]
    results.append(result)
print("MATRIX " + json.dumps({"stores": stores, "results": results}, sort_keys=True))
"""


def _version(path):
    return int(path.stem[1:])


def _key(result):
    if result["kind"] == "backup":
        return "%s/v%d+backup-v%d" % (
            result["store"],
            result["version"],
            result["backup_version"],
        )
    return "%s/v%d" % (result["store"], result["version"])


def _jobs(directory):
    return [
        {
            "store": directory.name,
            "version": _version(fixture),
            "fixture": str(fixture),
        }
        for fixture in sorted(directory.glob("v*.json"), key=_version)
    ]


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


def _stable(result):
    state = result["state"]
    if result["store"] == "intel":
        # The probe stamps the row relative to now, so the golden cannot
        # hold the clock.
        rows, seq = state
        return [
            [dict(row, ts="<now>", first_ts="<now>") for row in rows],
            seq,
        ]
    return state


def _expectations(results):
    expect = {}
    for key, result in results.items():
        expect[key] = {
            "state": _stable(result),
            "blocked": result["blocked"],
            "extra": result["extra"],
        }
    return expect


def test_matrix():
    stores = {}
    results = {}
    directories = sorted(path for path in FIXTURES.iterdir() if path.is_dir())
    assert directories, "no fixtures found"
    for directory in directories:
        data = _run(_jobs(directory))
        stores.update(data["stores"])
        for result in data["results"]:
            results[_key(result)] = result
    coverage = {path.name for path in directories}
    assert coverage - {TOURNAMENT} == set(stores) - {TOURNAMENT}, (
        coverage,
        sorted(stores),
    )
    assert TOURNAMENT in coverage
    for store, info in stores.items():
        versions = {_version(path) for path in (FIXTURES / store).glob("v*.json")}
        readable = set(info["versions"])
        assert readable <= versions, (store, sorted(readable - versions))
        allowed = {max(readable) + 1}
        if store == "scores":
            # The unversioned file every pre-version release wrote.
            allowed.add(0)
        assert versions - readable == allowed, (store, sorted(versions - readable))
    for key, result in results.items():
        store = result["store"]
        info = stores[store]
        current = max(info["versions"])
        assert result["unchanged_after_open"], (key, "open rewrote the fixture")
        if result["kind"] == "backup":
            assert result["blocked"] is True, (key, "backup not protected")
            assert result["state"] == info["empty"], key
            assert result["save_result"] is False, (key, "backup was overwritten")
            assert result["unchanged_after_save"], key
            assert result["backup_unchanged"] is True, (key, "backup bytes moved")
            continue
        if result["version"] > current:
            if store != TOURNAMENT:
                assert result["blocked"] is True, (key, "future not blocked")
                assert result["state"] == info["empty"], key
            assert result["save_result"] is False, (key, "future was overwritten")
            assert result["unchanged_after_save"], key
        else:
            assert result["blocked"] in (False, None), key
            assert result["recovered"] in (False, None), key
            assert result["save_result"] is None, key
            if store != TOURNAMENT:
                assert result["state"] != info["empty"], (
                    key,
                    "fixture decoded empty",
                )
    # Independent checks on the interesting migrations, so a mistaken record
    # cannot make the golden agree with itself.
    scores = results["scores/v0"]["state"]
    assert scores == {"bob": {"gold": 5}}, scores
    for key in ("companions/v1", "companions/v2"):
        state = results[key]["state"]
        assert state["alice"]["companions"][0]["species"] == "mule", state
    v2 = results["companions/v2"]["state"]["alice"]["companions"][0]
    assert v2["traits"]["carry_beast"] == 0.75, v2
    assert v2["caps"]["max_activation"] == 3.5, v2
    journal = results["breeding_journal/v1"]["state"]
    assert journal["lineage"]["owner_depth"] == {"alice": 1, "bob": 2}, journal
    intel = results["intel/v1"]["state"]
    assert intel[0] and intel[0][0]["kind"] == "hostile", intel
    assert intel[0][0]["guild"] == 7 and intel[0][0]["source"] == "sensor", intel
    assert results["trust/v1"]["extra"]["reported"] == [["alice", 5]]
    assert results["freight/v1"]["extra"]["stats"] == {"delivered": 1, "posted": 2}
    tournament = results["tournament/v1"]["state"]
    assert tournament["version"] == 2 and isinstance(tournament["league"], dict)

    if os.environ.get("RECORD_MATRIX"):
        with open(MATRIX, "w", encoding="utf-8") as handle:
            json.dump(
                {"expect": _expectations(results)},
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
        assert _stable(results[key]) == expect[key]["state"], key
        assert results[key]["blocked"] == expect[key]["blocked"], key
        assert results[key]["extra"] == expect[key]["extra"], key
    print("DURABLE_MATRIX_OK")


if __name__ == "__main__":
    test_matrix()

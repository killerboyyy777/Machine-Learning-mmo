"""Scores backup + server flags unit tests (no live server needed).

Run from the repo root:  python tests/test_scores_backup.py
Covers #166 (rotated backups, corrupt-primary recovery) and #173
(--host/--port/--http-port/--gm-port parsing).
"""

import contextlib
import copy
import io
import json
import os
import sys
import tempfile

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

import server as srv


def _read(path):
    with open(path) as f:
        return json.load(f)


with tempfile.TemporaryDirectory() as tmp:
    db = os.path.join(tmp, "scores.json")
    old_file = srv.SCORES_FILE
    saved_scores = copy.deepcopy(srv.SCORES)
    saved_rotation = getattr(srv, "_last_scores_backup_rotation", 0.0)
    saved_recovered = srv._SCORES_RECOVERED_FROM_BACKUP
    # Fresh dict, not the live one: mutating module state would leak test
    # keys into the real table under any in-process runner.
    srv.SCORES_FILE = db
    srv.SCORES = {}
    try:
        # fresh start: nothing on disk -> {}
        assert srv.load_scores() == {}
        print("LOAD_EMPTY_OK")

        def payload(*names):
            return {
                "version": srv.SCORES_VERSION,
                "scores": {n: srv.SCORES[n] for n in names},
            }

        # The first save rotates once. Saves inside the interval leave backups
        # alone, so a burst of bad writes cannot push out the last good copy
        # within seconds (#1091).
        srv.SCORES["a"] = {"level": 1}
        srv.save_scores()
        assert _read(db) == payload("a")
        assert not os.path.exists(db + ".1")
        srv._last_scores_backup_rotation = 0.0
        srv.SCORES["b"] = {"level": 2}
        srv.save_scores()
        assert _read(db) == payload("a", "b")
        assert _read(db + ".1") == payload("a")
        for n in range(3, 40):
            srv.SCORES[f"p{n}"] = {"level": n}
            assert srv.save_scores() is True
        assert _read(db + ".1") == payload("a"), "backup lost within minutes"
        assert not os.path.exists(db + ".2")
        print("ROTATE_WINDOW_OK")

        # Past the interval the generations advance; the snapshot held for
        # the whole window moves into .2. Further rotations stay bounded.
        srv._last_scores_backup_rotation -= srv.SCORES_BACKUP_ROTATE_SECONDS
        srv.SCORES["z"] = {"level": 99}
        srv.save_scores()
        assert _read(db + ".2") == payload("a")
        for _ in range(10):
            srv._last_scores_backup_rotation -= srv.SCORES_BACKUP_ROTATE_SECONDS
            assert srv.save_scores() is True
        backups = sorted(
            name
            for name in os.listdir(tmp)
            if name.startswith("scores.json.") and not name.endswith(".tmp")
        )
        assert backups == [
            f"scores.json.{i}" for i in range(1, srv.SCORES_BACKUP_GENERATIONS + 1)
        ], backups
        print("ROTATE_BOUNDED_OK")

        # corrupt primary -> recovers from the newest backup
        with open(db + ".1") as f:
            expected = json.load(f)
        with open(db, "w") as f:
            f.write("{not json")
        assert srv.load_scores() == expected["scores"]
        print("RECOVER_OK")

        # A versioned envelope with a null table is torn, not the pre-version
        # flat format: decoding it as empty would let the next save evict the
        # readable backup (#1525).
        with open(db, "w") as f:
            json.dump({"version": srv.SCORES_VERSION, "scores": None}, f)
        assert srv.load_scores() == expected["scores"]
        print("NULL_TABLE_RETRIES_BACKUP_OK")

        # A per-entry collection with the wrong type is torn the same way:
        # coercing it to empty would persist the loss of a recovery claim and
        # let a fill sidecar pay the delivered item again (#2019).
        expected = json.loads(json.dumps(expected))
        expected["scores"]["claimholder"] = {
            "recovery_claims": ["claimX"],
            "item_bank": ["rusty_sword"],
        }
        with open(db + ".1", "w") as f:
            json.dump(expected, f)
        for torn_entry in (
            {"recovery_claims": None, "item_bank": ["rusty_sword"]},
            {"recovery_claims": ["claimX"], "item_bank": 5},
            {"recovery_claims": [7], "item_bank": ["rusty_sword"]},
        ):
            with open(db, "w") as f:
                json.dump(
                    {
                        "version": srv.SCORES_VERSION,
                        "scores": {"claimholder": torn_entry},
                    },
                    f,
                )
            assert srv.load_scores() == expected["scores"], torn_entry
        print("TORN_ENTRY_COLLECTION_RETRIES_BACKUP_OK")

        # Without a readable backup a torn field is dropped, never the whole
        # table (#2019 review).
        for name in os.listdir(os.path.dirname(db)):
            if name.startswith(os.path.basename(db) + "."):
                os.remove(os.path.join(os.path.dirname(db), name))
        with open(db, "w") as f:
            json.dump(
                {
                    "version": srv.SCORES_VERSION,
                    "scores": {
                        "keeper": {
                            "gold_bank": 500,
                            "item_bank": ["sword"],
                            "recovery_claims": None,
                        },
                        "other": {"gold_bank": 7},
                    },
                },
                f,
            )
        salvaged = srv.load_scores()
        assert salvaged["keeper"]["gold_bank"] == 500, salvaged
        assert salvaged["keeper"]["item_bank"] == ["sword"], salvaged
        assert salvaged["keeper"].get("recovery_claims", []) == [], salvaged
        assert salvaged["other"]["gold_bank"] == 7, salvaged
        print("TORN_ENTRY_WITHOUT_BACKUP_SALVAGES_OK")

        # A backup whose version marker is not an exact integer is not a retry
        # target: open() rejects it, so promising it would end with an empty
        # table and the next save overwriting both copies (#2332, #2340).
        for name in os.listdir(os.path.dirname(db)):
            if name.startswith(os.path.basename(db) + "."):
                os.remove(os.path.join(os.path.dirname(db), name))
        with open(db, "w") as f:
            json.dump(
                {
                    "version": srv.SCORES_VERSION,
                    "scores": {"keeper": {"gold_bank": 500, "item_bank": None}},
                },
                f,
            )
        with open(db + ".1", "w") as f:
            json.dump({"version": True, "scores": {"stale": {"gold_bank": 1}}}, f)
        loaded = srv.load_scores()
        assert loaded["keeper"]["gold_bank"] == 500, loaded
        assert "stale" not in loaded, loaded
        assert srv.SCORES_FILE_BLOCKED is False, srv.SCORES_FILE_BLOCKED
        print("BOOL_VERSION_BACKUP_NOT_RETRIED_OK")

        # A torn backup generation keeps retrying while a later one parses:
        # .2 is loaded instead of dropping .1's fields (#2146).
        for name in os.listdir(os.path.dirname(db)):
            if name.startswith(os.path.basename(db) + "."):
                os.remove(os.path.join(os.path.dirname(db), name))
        with open(db, "w") as f:
            json.dump(
                {
                    "version": srv.SCORES_VERSION,
                    "scores": {"alice": {"item_bank": None}},
                },
                f,
            )
        with open(db + ".1", "w") as f:
            json.dump(
                {
                    "version": srv.SCORES_VERSION,
                    "scores": {
                        "alice": {"item_bank": []},
                        "bob": {"recovery_claims": "torn"},
                    },
                },
                f,
            )
        with open(db + ".2", "w") as f:
            json.dump(
                {
                    "version": srv.SCORES_VERSION,
                    "scores": {
                        "alice": {"item_bank": ["rusty_sword"]},
                        "bob": {"recovery_claims": ["claim1"]},
                    },
                },
                f,
            )
        loaded = srv.load_scores()
        assert loaded["alice"]["item_bank"] == ["rusty_sword"], loaded
        assert loaded["bob"]["recovery_claims"] == ["claim1"], loaded
        print("TORN_BACKUP_GENERATION_RETRIES_OK")

        # A torn generation must not retry into one open() aborts on (a
        # non-object or an unreadable version): the whole table would come
        # back empty and blocked (#2146 review).
        for name in os.listdir(os.path.dirname(db)):
            if name.startswith(os.path.basename(db) + "."):
                os.remove(os.path.join(os.path.dirname(db), name))
        with open(db, "w") as f:
            json.dump(
                {
                    "version": srv.SCORES_VERSION,
                    "scores": {"payer": {"gold_bank": 42, "item_bank": None}},
                },
                f,
            )
        with open(db + ".1", "w") as f:
            json.dump(
                {
                    "version": srv.SCORES_VERSION,
                    "scores": {"keeper": {"gold_bank": 500, "recovery_claims": None}},
                },
                f,
            )
        with open(db + ".3", "w") as f:
            json.dump({"version": srv.SCORES_VERSION, "scores": {"later": {}}}, f)
        for unreadable in (
            {"version": srv.SCORES_VERSION + 1, "scores": {}},
            ["not", "an", "object"],
        ):
            with open(db + ".2", "w") as f:
                json.dump(unreadable, f)
            recovered = srv.load_scores()
            assert recovered["payer"]["gold_bank"] == 42, recovered
            assert "later" not in recovered, recovered
            assert srv.SCORES_FILE_BLOCKED is False, unreadable
        print("TORN_GENERATION_STOPS_AT_AN_UNREADABLE_ONE_OK")

        # A failed final replace must not leave the live path absent (#810):
        # backups are copied, never moved, so the old live file survives.
        with open(db, "w") as f:
            json.dump({"z": 9}, f)
        real_replace = os.replace

        def fail_live_replace(src, dst):
            if dst == db:
                raise OSError("simulated replace failure")
            return real_replace(src, dst)

        srv.os.replace = fail_live_replace
        try:
            srv.SCORES["d"] = 4
            assert srv.save_scores() is False
            assert os.path.exists(db), "live file vanished on failed replace"
            assert _read(db) == {"z": 9}, "live file changed on failed replace"
            assert not os.path.exists(db + ".tmp"), "temp file left behind"
        finally:
            srv.os.replace = real_replace
        print("FAILED_REPLACE_KEEPS_LIVE_OK")
    finally:
        srv.SCORES_FILE = old_file
        srv.SCORES.clear()
        srv.SCORES.update(saved_scores)
        srv._last_scores_backup_rotation = saved_rotation
        srv._SCORES_RECOVERED_FROM_BACKUP = saved_recovered

# --- #1777: a failed save must not rotate the backups again, and a
# recovered primary suppresses rotation until a save lands.
with tempfile.TemporaryDirectory() as tmp:
    db = os.path.join(tmp, "scores.json")
    old_file = srv.SCORES_FILE
    saved_scores = copy.deepcopy(srv.SCORES)
    saved_rotation = srv._last_scores_backup_rotation
    saved_rotation_at = srv._scores_rotation_at
    saved_blocked = srv.SCORES_FILE_BLOCKED
    saved_dirty = srv._scores_dirty
    saved_recovered = srv._SCORES_RECOVERED_FROM_BACKUP
    srv.SCORES_FILE = db
    srv.SCORES = {}
    srv.SCORES_FILE_BLOCKED = False
    srv._scores_dirty = False
    srv._SCORES_RECOVERED_FROM_BACKUP = False
    srv._last_scores_backup_rotation = 0.0
    real_replace = os.replace

    def fail_live_replace(src, dst):
        if dst == db:
            raise OSError("simulated replace failure")
        return real_replace(src, dst)

    try:
        # A failed save consumes the window, so retries do not rotate again.
        backup = {"version": srv.SCORES_VERSION, "scores": {"old": {"level": 1}}}
        with open(db + ".1", "w") as f:
            json.dump(backup, f)
        with open(db, "w") as f:
            json.dump({"version": srv.SCORES_VERSION, "scores": {}}, f)
        srv.os.replace = fail_live_replace
        try:
            for index in range(3):
                srv.SCORES[f"new{index}"] = {"level": index}
                assert srv.save_scores() is False
        finally:
            srv.os.replace = real_replace
        assert not os.path.exists(db + ".3"), "failed saves kept rotating"
        assert _read(db + ".2") == backup
        print("FAILED_SAVE_WINDOW_ONCE_OK")

        # A recovered primary suppresses rotation until a save lands.
        srv.SCORES = {}
        srv._last_scores_backup_rotation = 0.0
        good = {"version": srv.SCORES_VERSION, "scores": {"keeper": {"level": 4}}}
        with open(db + ".1", "w") as f:
            json.dump(good, f)
        with open(db, "w") as f:
            f.write("{corrupt primary")
        assert srv.load_scores() == good["scores"]
        srv.os.replace = fail_live_replace
        try:
            for index in range(3):
                srv._last_scores_backup_rotation -= srv.SCORES_BACKUP_ROTATE_SECONDS
                srv.SCORES[f"late{index}"] = {"level": index}
                assert srv.save_scores() is False
        finally:
            srv.os.replace = real_replace
        srv.SCORES = {}
        assert (
            srv.load_scores() == good["scores"]
        ), "failed saves rotated the last good backup out"
        print("RECOVERED_PRIMARY_KEEPS_BACKUP_OK")
    finally:
        srv.SCORES_FILE = old_file
        srv.SCORES.clear()
        srv.SCORES.update(saved_scores)
        srv._last_scores_backup_rotation = saved_rotation
        srv._scores_rotation_at = saved_rotation_at
        srv.SCORES_FILE_BLOCKED = saved_blocked
        srv._scores_dirty = saved_dirty
        srv._SCORES_RECOVERED_FROM_BACKUP = saved_recovered

# --- #1590: the claim list trim keeps anything a recovery sidecar still owes.
# Dropping such a claim lets the sidecar pay it again on the next start.
saved_applied = dict(srv._RECOVERY_APPLIED)
srv._RECOVERY_APPLIED.clear()
try:
    entry = {}
    srv._RECOVERY_APPLIED["batch"] = ("sidecar.recovery.abc", {"pending"})
    for i in range(srv.RECOVERY_CLAIMS_MAX):
        srv._recovery_record(entry, f"old{i}")
    assert len(entry["recovery_claims"]) == srv.RECOVERY_CLAIMS_MAX
    srv._recovery_record(entry, "pending")
    claims = entry["recovery_claims"]
    assert "pending" in claims, claims
    assert "old0" not in claims, claims
    assert len(claims) == srv.RECOVERY_CLAIMS_MAX, claims
    # When every claim is still pending the list grows instead of dropping one.
    srv._RECOVERY_APPLIED["all"] = ("sidecar.recovery.def", set(claims))
    srv._recovery_record(entry, "new")
    assert len(entry["recovery_claims"]) == srv.RECOVERY_CLAIMS_MAX + 1
    assert "new" in entry["recovery_claims"]
    # A claim being settled right now is pending before its batch reaches
    # _RECOVERY_APPLIED, so a second in-flight claim must not trim the first.
    srv._RECOVERY_APPLIED["seed"] = (
        "sidecar.recovery.jkl",
        {f"seed{i}" for i in range(srv.RECOVERY_CLAIMS_MAX)},
    )
    busy = {}
    for i in range(srv.RECOVERY_CLAIMS_MAX):
        srv._recovery_record(busy, f"seed{i}")
    srv._recovery_settle_begin(("new0", "new1"))
    try:
        srv._recovery_record(busy, "new0")
        srv._recovery_record(busy, "new1")
    finally:
        srv._recovery_settle_end(("new0", "new1"))
    assert {"new0", "new1"} <= set(busy["recovery_claims"]), busy
finally:
    srv._RECOVERY_APPLIED.clear()
    srv._RECOVERY_APPLIED.update(saved_applied)
    srv._RECOVERY_SETTLING.clear()
print("RECOVERY_CLAIM_TRIM_OK")

# --- #1868: a sidecar the save could not unlink stays pending. Dropping the
# batch anyway lets the claim cap evict the claim and the sidecar pays again.
saved_applied = dict(srv._RECOVERY_APPLIED)
with tempfile.TemporaryDirectory() as tmp:
    sidecar = os.path.join(tmp, "market.json.recovery.abc")
    with open(sidecar, "w") as f:
        f.write("{}")
    scores_path = os.path.join(tmp, "scores.json")
    with open(scores_path, "w") as f:
        json.dump({"scores": {"CrashBuyer": {"recovery_claims": ["claimX"]}}}, f)
    old_file = srv.SCORES_FILE
    srv.SCORES_FILE = scores_path
    srv._RECOVERY_APPLIED.clear()
    srv._RECOVERY_APPLIED["batch"] = (sidecar, {"claimX"})
    real_remove = os.remove

    def fail_remove(path):
        raise OSError("simulated sharing violation")

    os.remove = fail_remove
    try:
        srv._recovery_after_scores_save()
    finally:
        os.remove = real_remove
    assert "batch" in srv._RECOVERY_APPLIED, "a failed unlink dropped the batch"
    entry = {"recovery_claims": ["claimX"]}
    for i in range(srv.RECOVERY_CLAIMS_MAX):
        srv._recovery_record(entry, f"old{i}")
    assert "claimX" in entry["recovery_claims"], entry
    srv._recovery_after_scores_save()
    assert "batch" not in srv._RECOVERY_APPLIED
    assert not os.path.exists(sidecar)
    srv.SCORES_FILE = old_file
srv._RECOVERY_APPLIED.clear()
srv._RECOVERY_APPLIED.update(saved_applied)
print("RECOVERY_SIDECAR_UNLINK_OK")

# --- #2515: corrupt non-integer version markers continue to the next
# generation, the way Store.open does, so torn recovery claims retry into .2.
with tempfile.TemporaryDirectory() as tmp:
    db = os.path.join(tmp, "scores.json")
    old_file = srv.SCORES_FILE
    saved_scores = copy.deepcopy(srv.SCORES)
    saved_rotation = srv._last_scores_backup_rotation
    saved_recovered = srv._SCORES_RECOVERED_FROM_BACKUP
    saved_blocked = srv.SCORES_FILE_BLOCKED
    srv.SCORES_FILE = db
    srv.SCORES = {}
    srv.SCORES_FILE_BLOCKED = False
    srv._SCORES_RECOVERED_FROM_BACKUP = False
    try:
        good = {
            "version": srv.SCORES_VERSION,
            "scores": {"holder": {"gold_bank": 90000, "recovery_claims": ["claimA"]}},
        }
        with open(db, "w") as f:
            json.dump(
                {
                    "version": srv.SCORES_VERSION,
                    "scores": {
                        "holder": {"gold_bank": 90000, "recovery_claims": "torn"}
                    },
                },
                f,
            )
        with open(db + ".2", "w") as f:
            json.dump(good, f)
        for corrupt_marker in (True, "4", 4.0, [], {}):
            with open(db + ".1", "w") as f:
                json.dump({"version": corrupt_marker, "scores": {}}, f)
            assert srv._score_backup_ready(db, after=0) is True, corrupt_marker
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                loaded = srv.load_scores()
            assert loaded["holder"]["recovery_claims"] == ["claimA"], loaded
            assert "trying backup" in out.getvalue(), out.getvalue()
            assert "dropping it" not in out.getvalue(), out.getvalue()
            assert srv.SCORES_FILE_BLOCKED is False, corrupt_marker
        # A newer integer version still aborts the scan like Store.open.
        with open(db + ".1", "w") as f:
            json.dump({"version": srv.SCORES_VERSION + 1, "scores": {}}, f)
        assert srv._score_backup_ready(db, after=0) is False
        assert srv._backup_table(db, (srv.SCORES_VERSION,), generations=2) is None
        with open(db + ".1", "w") as f:
            json.dump({"version": True, "scores": {}}, f)
        assert srv._backup_table(db, (srv.SCORES_VERSION,), generations=2) == good
        with open(db + ".1", "w") as f:
            json.dump({"scores": {}}, f)
        assert srv._backup_table(db, (srv.SCORES_VERSION,), generations=2) == good
        print("CORRUPT_VERSION_MARKER_RETRIES_OK")
    finally:
        srv.SCORES_FILE = old_file
        srv.SCORES.clear()
        srv.SCORES.update(saved_scores)
        srv._last_scores_backup_rotation = saved_rotation
        srv._SCORES_RECOVERED_FROM_BACKUP = saved_recovered
        srv.SCORES_FILE_BLOCKED = saved_blocked

# --- #173 flag parsing (defaults preserve current behavior) ---
d = srv.parse_args([])
assert (d.host, d.port, d.http_port, d.gm_port) == ("0.0.0.0", 8765, 8766, 8767), d
c = srv.parse_args(
    [
        "--host",
        "127.0.0.1",
        "--port",
        "8775",
        "--http-port",
        "8776",
        "--gm-port",
        "8777",
    ]
)
assert (c.host, c.port, c.http_port, c.gm_port) == ("127.0.0.1", 8775, 8776, 8777), c
print("FLAGS_OK")

print("ALL_SCORES_BACKUP_OK")

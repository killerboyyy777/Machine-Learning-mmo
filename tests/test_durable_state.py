"""The durable-state module interface: round trip, rotation, recovery,
blocked files, dirty batching, explicit load order, the settlement step and
the fsync ordering of atomic writes.

Run from the repo root:  python tests/test_durable_state.py
"""

import asyncio
import contextlib
import io
import json
import os
import stat
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
import durable_state as ds  # noqa: E402


def _ref(obj, name):
    return ds.Ref(lambda: getattr(obj, name), lambda value: setattr(obj, name, value))


def _write(path, payload):
    with open(path, "w") as handle:
        json.dump(payload, handle)


def _read(path):
    with open(path) as handle:
        return json.load(handle)


class Demo:
    """One adapter over a rows list, with every policy knob observable."""

    def __init__(self, directory, name="demo", version=1, generations=None, order=None):
        self.name = name
        self.path = os.path.join(directory, name + ".json")
        self.rows = []
        self.blocked = False
        self.recovered = False
        self.dirty = False
        self.pending = None
        self.settled = []
        self.order = [] if order is None else order
        self.generations = generations
        self.adapter = ds.Adapter(
            name=name,
            path=lambda: self.path,
            decode=self.decode,
            encode=lambda: {"version": version, "rows": self.rows},
            empty=lambda: {"rows": []},
            versions=(version,),
            blocked=_ref(self, "blocked"),
            recovered=_ref(self, "recovered"),
            dirty=_ref(self, "dirty"),
            pending=_ref(self, "pending"),
            generations=self.generation_count,
            clear_dirty_on_save=True,
        )

    def decode(self, data, source, path):
        self.order.append(self.name)
        rows = data.get("rows")
        if not isinstance(rows, list):
            return ds.RETRY
        good = [row for row in rows if isinstance(row, dict)]
        bad = [row for row in rows if not isinstance(row, dict)]
        if not bad:
            return {"rows": good}, None
        recovery = ds.Recovery(
            path=self.path,
            write=lambda: ds.atomic_write(self.path, {"version": 1, "rows": good}),
            settle=lambda: self.settle(bad),
        )
        return {"rows": good}, recovery

    def settle(self, rows):
        # The clean payload must already be on disk when settlement runs.
        assert _read(self.path)["rows"] == [
            row for row in _read(self.path)["rows"] if isinstance(row, dict)
        ]
        self.settled.extend(rows)

    def generation_count(self):
        if self.recovered:
            return 0
        if self.generations is not None:
            return self.generations
        return 1


def test_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        durable = ds.Durable()
        store = durable.register(demo.adapter)
        demo.rows = [{"id": 1}, {"id": 2}]
        store.mark_dirty()
        assert store.is_dirty() is True
        assert store.save() is True
        assert store.is_dirty() is False
        opened = store.open()
        assert opened.state == {"rows": [{"id": 1}, {"id": 2}]}, opened
        assert opened.blocked is False
        assert opened.recovered is False
    print("ROUND_TRIP_OK")


def test_rotation():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        demo.rows = [{"id": 1}]
        assert store.save() is True
        first = _read(demo.path)
        demo.rows = [{"id": 2}]
        assert store.save() is True
        assert _read(demo.path) == {"version": 1, "rows": [{"id": 2}]}
        assert _read(demo.path + ".1") == first
        assert not os.path.exists(demo.path + ".2")
    print("ROTATION_OK")


def test_open_sweeps_crash_leftovers():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        demo.rows = [{"id": 1}]
        assert store.save() is True
        demo.rows = [{"id": 2}]
        assert store.save() is True
        for name in (
            "demo.json.tmp",
            "demo.json.1.tmp",
            "demo.json.2",
            "demo.json.3.tmp",
        ):
            _write(os.path.join(tmp, name), {"version": 1, "rows": []})
        opened = store.open()
        assert opened.state == {"rows": [{"id": 2}]}, opened
        assert sorted(os.listdir(tmp)) == ["demo.json", "demo.json.1"], os.listdir(tmp)
    print("OPEN_SWEEPS_CRASH_LEFTOVERS_OK")


def test_sweep_ignores_non_ascii_generation():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "demo.json")
        # A Unicode digit passes isdigit() but not int(); it must not crash.
        weird = path + ".\u00b2"
        with open(weird, "w") as handle:
            handle.write("x")
        assert ds.sweep_sidecars(path, 1) == 0
        assert os.path.exists(weird)
    print("SWEEP_IGNORES_NON_ASCII_OK")


def test_newer_backup_survives_rotation():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        demo.rows = [{"id": 1}]
        assert store.save() is True
        # A downgraded build must not rotate over a backup it cannot read.
        _write(demo.path + ".1", {"version": 2, "rows": [{"id": 99}]})
        demo.rows = [{"id": 2}]
        assert store.save() is True
        assert _read(demo.path) == {"version": 1, "rows": [{"id": 2}]}
        assert _read(demo.path + ".1") == {"version": 2, "rows": [{"id": 99}]}
    print("NEWER_BACKUP_SURVIVES_OK")


def test_purge_backup_keeps_newer():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        _write(demo.path + ".1", {"version": 2, "rows": [{"id": 99}]})
        demo.rows = [{"id": 1}]
        # Nothing left to retry: the newer backup is protected, not stale.
        assert store.purge_backup() is True
        assert _read(demo.path + ".1") == {"version": 2, "rows": [{"id": 99}]}
    print("PURGE_KEEPS_NEWER_OK")


def test_recovery_from_backup():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        _write(demo.path + ".1", {"version": 1, "rows": [{"id": 9}]})
        with open(demo.path, "w") as handle:
            handle.write("{torn")
        opened = store.open()
        assert opened.state == {"rows": [{"id": 9}]}, opened
        assert opened.recovered is True
        # A recovered read suppresses the next rotation so .1 survives.
        demo.rows = [{"id": 10}]
        assert store.save() is True
        assert _read(demo.path + ".1") == {"version": 1, "rows": [{"id": 9}]}
        assert demo.recovered is False
    print("RECOVERY_FROM_BACKUP_OK")


def test_duplicate_keys_try_backup():
    # json keeps only the last duplicate, so the decoder never sees the first
    # row and the next save would rotate the file over the readable backup.
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        with open(demo.path, "w") as handle:
            handle.write('{"version": 1, "rows": [{"id": 1}], "rows": [{"id": 2}]}')
        _write(demo.path + ".1", {"version": 1, "rows": [{"id": 9}]})
        opened = store.open()
        assert opened.state == {"rows": [{"id": 9}]}, opened
        assert opened.recovered is True
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        with open(demo.path, "w") as handle:
            handle.write('{"version": 1, "rows": [], "rows": []}')
        opened = store.open()
        assert opened.state == {"rows": []}, opened
    print("DUPLICATE_KEYS_OK")


def test_version_marker_must_be_exact_int():
    # True == 1 and 1.0 == 1, so a membership test alone accepts both as v1.
    with tempfile.TemporaryDirectory() as tmp:
        for index, marker in enumerate((True, 1.0)):
            demo = Demo(tmp, name=f"demo{index}")
            store = ds.Durable().register(demo.adapter)
            _write(demo.path, {"version": marker, "rows": [{"id": 1}]})
            _write(demo.path + ".1", {"version": 1, "rows": [{"id": 9}]})
            opened = store.open()
            assert opened.state == {"rows": [{"id": 9}]}, (marker, opened)
            assert opened.recovered is True, (marker, opened)
    print("VERSION_MARKER_EXACT_OK")


def test_bad_version_marker_falls_back_to_backup():
    # A missing or non-integer marker is corruption, not a newer format: the
    # readable .1 beside it must load instead of an empty blocked state.
    payloads = (
        {"version": "bad", "rows": []},
        {"version": None, "rows": []},
        {"rows": []},
        {},
    )
    with tempfile.TemporaryDirectory() as tmp:
        for index, payload in enumerate(payloads):
            demo = Demo(tmp, name=f"demo{index}")
            store = ds.Durable().register(demo.adapter)
            _write(demo.path, payload)
            _write(demo.path + ".1", {"version": 1, "rows": [{"id": 9}]})
            opened = store.open()
            assert opened.state == {"rows": [{"id": 9}]}, (payload, opened)
            assert opened.recovered is True, (payload, opened)
            assert opened.blocked is False, (payload, opened)
    print("BAD_VERSION_MARKER_FALLBACK_OK")


def test_unversioned_payload_still_loads():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        demo.adapter.unversioned_version = 1
        store = ds.Durable().register(demo.adapter)
        _write(demo.path, {"rows": [{"id": 5}]})
        opened = store.open()
        assert opened.state == {"rows": [{"id": 5}]}, opened
    print("UNVERSIONED_PAYLOAD_OK")


def test_newer_version_blocks_before_reading_backup():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp, version=2)
        store = ds.Durable().register(demo.adapter)
        _write(demo.path, {"version": 2, "rows": []})
        _write(demo.path + ".1", {"version": 1, "rows": [{"id": 9}]})
        demo.adapter.versions = (1,)
        opened = store.open()
        assert opened.state == {"rows": []}, opened
        assert opened.blocked is True
        assert store.save() is False
        assert _read(demo.path + ".1") == {"version": 1, "rows": [{"id": 9}]}
    print("NEWER_VERSION_BLOCKS_OK")


def test_unreadable_primary_blocks_saves():
    # Nothing loaded means a save would replace the only copy with an empty
    # state, so the store must refuse until the file is repaired.
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        with open(demo.path, "w") as handle:
            handle.write("{torn")
        opened = store.open()
        assert opened.state == {"rows": []}, opened
        assert opened.blocked is True
        assert store.save() is False
        with open(demo.path) as handle:
            assert handle.read() == "{torn"
    print("UNREADABLE_PRIMARY_BLOCKS_OK")


def test_quiet_store_warns_on_corrupt_primary():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        demo.adapter.quiet_read_errors = True
        store = ds.Durable().register(demo.adapter)
        with open(demo.path, "w") as handle:
            handle.write("{torn")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            store.open()
        assert "could not load" in output.getvalue(), output.getvalue()
    print("QUIET_STORE_WARNS_OK")


def test_retry_primary_blocks_without_backup():
    # A parsed primary whose rows are torn is not a usable load: without a
    # backup the empty fallback must not be saved over it.
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        _write(demo.path, {"version": 1, "rows": 5})
        opened = store.open()
        assert opened.state == {"rows": []}, opened
        assert opened.blocked is True
        assert store.save() is False
        assert _read(demo.path) == {"version": 1, "rows": 5}
    print("RETRY_PRIMARY_BLOCKS_OK")


def test_shape_falls_back_to_backup():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        demo.adapter.shape_falls_back = True
        store = ds.Durable().register(demo.adapter)
        _write(demo.path, [])
        _write(demo.path + ".1", {"version": 1, "rows": [{"id": 3}]})
        opened = store.open()
        assert opened.state == {"rows": [{"id": 3}]}, opened
    print("SHAPE_FALLBACK_OK")


def test_blocked_file():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp, version=2)
        store = ds.Durable().register(demo.adapter)
        _write(demo.path, {"version": 2, "rows": []})
        demo.adapter.versions = (1,)
        opened = store.open()
        assert opened.state == {"rows": []}, opened
        assert opened.blocked is True
        assert store.save() is False
        assert not os.path.exists(demo.path + ".1")
        demo.blocked = False
        assert store.save() is True
    print("BLOCKED_FILE_OK")


def test_dirty_batching():
    with tempfile.TemporaryDirectory() as tmp:
        durable = ds.Durable()
        first = Demo(tmp, "first")
        second = Demo(tmp, "second")
        store_a = durable.register(first.adapter)
        store_b = durable.register(second.adapter)
        store_a.mark_dirty()
        store_b.mark_dirty()
        assert durable.dirty_names() == {"first", "second"}
        assert store_a.save() is True
        assert durable.dirty_names() == {"second"}
        assert store_b.save() is True
        assert durable.dirty_names() == set()
    print("DIRTY_BATCHING_OK")


def test_save_loop_batches():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        ticks = []

        async def run():
            task = asyncio.create_task(store.save_loop(0.01, lambda: ticks.append(1)))
            store.mark_dirty()
            await asyncio.sleep(0.05)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        asyncio.run(run())
        assert ticks, "save loop never ran"
        assert store.is_dirty() is False
        assert _read(demo.path) == {"version": 1, "rows": []}
    print("SAVE_LOOP_OK")


def test_explicit_load_order():
    with tempfile.TemporaryDirectory() as tmp:
        durable = ds.Durable()
        seen = []
        demos = [Demo(tmp, name, order=seen) for name in ("alpha", "beta", "gamma")]
        for demo in demos:
            durable.register(demo.adapter)
            _write(demo.path, {"version": 1, "rows": []})
        durable.open_all(("gamma", "alpha", "beta"))
        assert seen == ["gamma", "alpha", "beta"], seen
    print("LOAD_ORDER_OK")


def test_settlement_at_open():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        _write(demo.path, {"version": 1, "rows": [{"id": 1}, "bad", {"id": 2}]})
        opened = store.open()
        assert opened.state == {"rows": [{"id": 1}, {"id": 2}]}, opened
        assert demo.settled == ["bad"]
        assert _read(demo.path)["rows"] == [{"id": 1}, {"id": 2}]
    print("SETTLEMENT_AT_OPEN_OK")


def test_settlement_defers_when_clean_write_fails():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        _write(demo.path, {"version": 1, "rows": [{"id": 1}, "bad"]})
        real_write = ds.atomic_write
        ds.atomic_write = lambda *args, **kwargs: False
        try:
            opened = store.open()
            demo.rows = opened.state["rows"]
            assert opened.state == {"rows": [{"id": 1}]}, opened
            assert demo.settled == []
            assert demo.pending is not None
            assert demo.blocked is True
            assert _read(demo.path)["rows"] == [{"id": 1}, "bad"]
            assert store.save() is False
        finally:
            ds.atomic_write = real_write
        assert store.save() is True
        assert demo.settled == ["bad"]
        assert demo.pending is None
        assert demo.blocked is False
        assert _read(demo.path)["rows"] == [{"id": 1}]
    print("SETTLEMENT_DEFERRED_OK")


def test_nested_settle_at_open_refreshes_pending():
    # #2531, #2547: open() retires a different pending recovery first, so the
    # outer settlement must read the slot again instead of the stale old one.
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        old = ds.Recovery(
            path=demo.path,
            write=lambda: True,
            settle=lambda: demo.settled.append("old"),
        )
        demo.pending = old
        demo.blocked = True
        clears = []
        real_set_blocked = store._set_blocked

        def track_blocked(value):
            if value is False:
                clears.append(1)
            return real_set_blocked(value)

        store._set_blocked = track_blocked
        _write(demo.path, {"version": 1, "rows": [{"id": 1}, "bad"]})
        opened = store.open()
        assert opened.state == {"rows": [{"id": 1}]}, opened
        assert demo.settled == ["old", "bad"], demo.settled
        assert demo.pending is None, demo.pending
        assert demo.blocked is False
        assert len(clears) == 2, clears
        assert store.save() is True
        assert demo.settled == ["old", "bad"], demo.settled
        assert demo.pending is None
        assert demo.blocked is False

        # A failed clean write must warn for the new recovery even when an
        # older one was retired in the same open().
        demo.adapter.warn_pending_once = True
        earlier = ds.Recovery(
            path=demo.path,
            write=lambda: True,
            settle=lambda: demo.settled.append("earlier"),
        )
        demo.pending = earlier
        demo.blocked = True
        _write(demo.path, {"version": 1, "rows": [{"id": 2}, "again"]})
        real_write = ds.atomic_write
        ds.atomic_write = lambda *args, **kwargs: False
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                deferred = store.open()
        finally:
            ds.atomic_write = real_write
        assert deferred.state == {"rows": [{"id": 2}]}, deferred
        assert demo.settled == ["old", "bad", "earlier"], demo.settled
        assert (
            "could not clean demo.json; saves blocked" in output.getvalue()
        ), output.getvalue()
        assert demo.pending is not None and demo.pending is not earlier
        assert demo.blocked is True
        assert store.save() is True
        assert demo.settled == ["old", "bad", "earlier", "again"], demo.settled
        assert demo.pending is None
        assert demo.blocked is False
    print("NESTED_SETTLE_OPEN_OK")


def test_nested_settle_recovery_refreshes_pending():
    # #2531, #2547: settle_recovery() takes the same nested path as open().
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        _write(demo.path, {"version": 1, "rows": [{"id": 1}, "bad"]})
        old = ds.Recovery(
            path=demo.path,
            write=lambda: True,
            settle=lambda: demo.settled.append("old"),
        )
        demo.pending = old
        demo.blocked = True
        clears = []
        real_set_blocked = store._set_blocked

        def track_blocked(value):
            if value is False:
                clears.append(1)
            return real_set_blocked(value)

        store._set_blocked = track_blocked
        new = ds.Recovery(
            path=demo.path,
            write=lambda: ds.atomic_write(
                demo.path, {"version": 1, "rows": [{"id": 1}]}
            ),
            settle=lambda: demo.settled.append("new"),
        )
        assert store.settle_recovery(new) is True
        assert demo.settled == ["old", "new"], demo.settled
        assert demo.pending is None, demo.pending
        assert demo.blocked is False
        assert len(clears) == 2, clears
        assert _read(demo.path)["rows"] == [{"id": 1}]
        assert store.save() is True
        assert demo.settled == ["old", "new"], demo.settled
        assert demo.pending is None
        assert demo.blocked is False

        demo.adapter.warn_pending_once = True
        earlier = ds.Recovery(
            path=demo.path,
            write=lambda: True,
            settle=lambda: demo.settled.append("earlier"),
        )
        demo.pending = earlier
        demo.blocked = True
        deferred = ds.Recovery(
            path=demo.path,
            write=lambda: False,
            settle=lambda: demo.settled.append("deferred"),
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            assert store.settle_recovery(deferred) is False
        assert (
            "could not clean demo.json; saves blocked" in output.getvalue()
        ), output.getvalue()
        assert demo.pending is deferred, demo.pending
        assert demo.blocked is True
        assert demo.settled == ["old", "new", "earlier"], demo.settled
        deferred.write = lambda: ds.atomic_write(
            demo.path, {"version": 1, "rows": [{"id": 1}]}
        )
        assert store.settle_recovery(deferred) is True
        assert demo.settled == ["old", "new", "earlier", "deferred"], demo.settled
        assert demo.pending is None
        assert demo.blocked is False
    print("NESTED_SETTLE_RECOVERY_OK")


def test_atomic_write_failure():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "missing", "state.json")
        assert ds.atomic_write(path, {"a": 1}) is False
        assert not os.path.exists(path + ".tmp")
    print("ATOMIC_WRITE_FAILURE_OK")


def test_atomic_write_returns_false_on_too_deep_payload():
    # A state file json.load accepts can nest deeper than the encoder
    # handles: that RecursionError is a failed write, not a crash (#2145).
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "state.json")
        value = 0
        for _ in range(2000):
            value = [value]
        assert ds.atomic_write(path, {"version": 1, "rows": value}) is False
        assert not os.path.exists(path + ".tmp")
        assert not os.path.exists(path)
    print("ATOMIC_WRITE_RECURSION_OK")


def test_failed_rotation_copy_keeps_backup():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "state.json")
        keeper = {"version": 1, "rows": [{"id": 1}]}
        _write(path, {"version": 1, "rows": [{"id": 2}]})
        _write(path + ".1", keeper)
        real_copy = ds.shutil.copyfile

        def half_copy(src, dst):
            with open(src, "rb") as fin, open(dst, "wb") as fout:
                fout.write(fin.read(8))
            raise OSError(28, "No space left on device")

        ds.shutil.copyfile = half_copy
        try:
            assert (
                ds.atomic_write(path, {"version": 1, "rows": []}, generations=1) is True
            )
        finally:
            ds.shutil.copyfile = real_copy
        assert _read(path + ".1") == keeper
        assert not os.path.exists(path + ".1.tmp")
        assert _read(path) == {"version": 1, "rows": []}
    print("ROTATION_COPY_FAILURE_OK")


def test_atomic_write_fsyncs_backups_and_directory():
    # #1965: recovery reads the rotated copies, so their bytes must reach
    # the disk before the rename publishes them, and the renames must reach
    # it before save() reports success.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "state.json")
        assert ds.atomic_write(path, {"version": 1, "value": 0}, generations=2) is True
        assert ds.atomic_write(path, {"version": 1, "value": 1}, generations=2) is True
        events = []
        real_fsync, real_replace = os.fsync, os.replace

        def name_of(fd):
            stat = os.fstat(fd)
            for name in ["."] + os.listdir(tmp):
                full = os.path.join(tmp, name)
                try:
                    other = os.stat(full)
                except OSError:
                    continue
                if (other.st_dev, other.st_ino) == (stat.st_dev, stat.st_ino):
                    return os.path.basename(tmp) if name == "." else name
            return "?"

        def traced_fsync(fd):
            events.append(("fsync", name_of(fd)))
            return real_fsync(fd)

        def traced_replace(src, dst):
            events.append(("replace", os.path.basename(src), os.path.basename(dst)))
            return real_replace(src, dst)

        os.fsync, os.replace = traced_fsync, traced_replace
        try:
            assert (
                ds.atomic_write(path, {"version": 1, "value": 2}, generations=2) is True
            )
        finally:
            os.fsync, os.replace = real_fsync, real_replace

        replaced = {
            event[2]: i for i, event in enumerate(events) if event[0] == "replace"
        }
        synced = {event[1]: i for i, event in enumerate(events) if event[0] == "fsync"}
        for backup in ("state.json.2", "state.json.1"):
            assert backup + ".tmp" in synced, events
            assert synced[backup + ".tmp"] < replaced[backup], (backup, events)
        if os.name != "nt":
            directory = os.path.basename(tmp)
            assert directory in synced, events
            assert synced[directory] > replaced["state.json"], events
    print("ATOMIC_WRITE_FSYNC_OK")


def test_failed_backup_fsync_keeps_backup():
    # A backup that cannot be flushed is skipped like a failed copy: the
    # old generation stays readable and the save still succeeds.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "state.json")
        keeper = {"version": 1, "rows": [{"id": 1}]}
        _write(path, {"version": 1, "rows": [{"id": 2}]})
        _write(path + ".1", keeper)
        real = ds.fsync_file

        def failing_fsync(target):
            raise OSError(28, "No space left on device")

        ds.fsync_file = failing_fsync
        try:
            assert (
                ds.atomic_write(path, {"version": 1, "rows": []}, generations=1) is True
            )
        finally:
            ds.fsync_file = real
        assert _read(path + ".1") == keeper
        assert not os.path.exists(path + ".1.tmp")
        assert _read(path) == {"version": 1, "rows": []}
    print("BACKUP_FSYNC_FAILURE_OK")


def test_on_saved_hook():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        saved = []
        demo.adapter.on_saved = lambda: saved.append(1)
        store = ds.Durable().register(demo.adapter)
        assert store.save() is True
        assert saved == [1]
        demo.adapter.write = lambda *args, **kwargs: False
        assert store.save() is False
        assert saved == [1]
    print("ON_SAVED_OK")


def test_settle_refuses_newer_file():
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp, version=2)
        store = ds.Durable().register(demo.adapter)
        _write(demo.path, {"version": 2, "rows": []})
        demo.adapter.versions = (1,)
        opened = store.open()
        assert opened.blocked is True, opened
        writes = []

        def clean():
            writes.append(1)
            return ds.atomic_write(demo.path, {"version": 1, "rows": []})

        recovery = ds.Recovery(
            path=demo.path,
            write=clean,
            settle=lambda: demo.settled.append("row"),
        )
        assert store.settle_recovery(recovery) is False
        assert writes == [], writes
        assert demo.settled == [], demo.settled
        assert demo.pending is recovery
        assert _read(demo.path) == {"version": 2, "rows": []}
        _write(demo.path, {"version": 1, "rows": []})
        assert store.settle_recovery(recovery) is True
        assert demo.settled == ["row"]
        assert demo.pending is None
    print("SETTLE_NEWER_FILE_OK")


def test_save_failure_is_reported_once():
    # A save loop retries forever, so a silent failure would never surface
    # and a per-attempt warning would spam. One warning per window, and a
    # success re-arms it.
    with tempfile.TemporaryDirectory() as tmp:
        demo = Demo(tmp)
        store = ds.Durable().register(demo.adapter)
        demo.adapter.write = lambda *args, **kwargs: False
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            assert store.save() is False
            assert store.save() is False
        assert output.getvalue().count("demo save failed") == 1, output.getvalue()
        old_window = ds.SAVE_FAILURE_LOG_SECONDS
        ds.SAVE_FAILURE_LOG_SECONDS = 0
        try:
            with contextlib.redirect_stdout(output):
                assert store.save() is False
        finally:
            ds.SAVE_FAILURE_LOG_SECONDS = old_window
        assert output.getvalue().count("demo save failed") == 2, output.getvalue()
        demo.adapter.write = None
        assert store.save() is True
        demo.adapter.write = lambda *args, **kwargs: False
        with contextlib.redirect_stdout(output):
            assert store.save() is False
        assert output.getvalue().count("demo save failed") == 3, output.getvalue()
    print("SAVE_FAILURE_REPORTED_OK")


def test_atomic_write_preserves_mode():
    if os.name == "nt":
        print("ATOMIC_WRITE_MODE_SKIPPED_WINDOWS")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "scores.json")
        _write(path, {"version": 1, "rows": []})
        os.chmod(path, 0o600)
        assert ds.atomic_write(path, {"version": 1, "rows": []}, generations=1)
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(path + ".1").st_mode) == 0o600
    print("ATOMIC_WRITE_MODE_OK")


def test_atomic_write_rotates_read_only_save():
    # copymode makes the backup read-only before fsync_file reopens it for
    # writing, so the rotation used to be dropped while the save reported
    # success (#2346).
    if os.name == "nt":
        print("ATOMIC_WRITE_READ_ONLY_SKIPPED_WINDOWS")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "scores.json")
        _write(path, {"version": 1, "rows": []})
        os.chmod(path, 0o400)
        try:
            assert ds.atomic_write(path, {"version": 1, "rows": [1]}, generations=1)
            assert os.path.exists(path + ".1")
            assert stat.S_IMODE(os.stat(path + ".1").st_mode) == 0o400
        finally:
            os.chmod(path, 0o600)
            if os.path.exists(path + ".1"):
                os.chmod(path + ".1", 0o600)
    print("ATOMIC_WRITE_READ_ONLY_OK")


if __name__ == "__main__":
    test_round_trip()
    test_rotation()
    test_open_sweeps_crash_leftovers()
    test_sweep_ignores_non_ascii_generation()
    test_newer_backup_survives_rotation()
    test_purge_backup_keeps_newer()
    test_recovery_from_backup()
    test_duplicate_keys_try_backup()
    test_version_marker_must_be_exact_int()
    test_bad_version_marker_falls_back_to_backup()
    test_unversioned_payload_still_loads()
    test_newer_version_blocks_before_reading_backup()
    test_unreadable_primary_blocks_saves()
    test_quiet_store_warns_on_corrupt_primary()
    test_retry_primary_blocks_without_backup()
    test_shape_falls_back_to_backup()
    test_blocked_file()
    test_dirty_batching()
    test_save_loop_batches()
    test_explicit_load_order()
    test_settlement_at_open()
    test_settlement_defers_when_clean_write_fails()
    test_nested_settle_at_open_refreshes_pending()
    test_nested_settle_recovery_refreshes_pending()
    test_settle_refuses_newer_file()
    test_atomic_write_failure()
    test_atomic_write_returns_false_on_too_deep_payload()
    test_failed_rotation_copy_keeps_backup()
    test_atomic_write_fsyncs_backups_and_directory()
    test_atomic_write_preserves_mode()
    test_atomic_write_rotates_read_only_save()
    test_failed_backup_fsync_keeps_backup()
    test_on_saved_hook()
    test_save_failure_is_reported_once()
    print("ALL_DURABLE_STATE_OK")

"""Shared durable-state policy for the server's JSON state files.

Every state file used to repeat the same policy: read the primary and its
rotated backup, reject a payload whose shape or version cannot be used,
suppress the next rotation after a backup recovery, write through one atomic
tmp+fsync+rotate+replace path, and settle rejected rows only after the clean
file has landed. An Adapter describes one file's quirks; Durable runs the
policy once for every registered store.

Settlement is a step inside open, not a side effect of decoding: when a decode
rejects rows it returns a Recovery, open writes the cleaned payload first (no
rotation), and only then calls Recovery.settle. A failed clean write defers
both the write and the settlement to the next save, so a crash between them
cannot pay the same claim twice.
"""

import asyncio
import errno
import json
import os
import shutil
import stat
import time
from dataclasses import dataclass, field


# A save loop retries every few seconds, so an unreported failure would repeat
# forever. One warning per store per window is enough to notice it.
SAVE_FAILURE_LOG_SECONDS = 60.0


class Ref:
    """A module global a store reads and writes.

    The legacy flags stay the source of truth so probes that assign them
    directly keep working after a store moves onto this module.
    """

    def __init__(self, get, set):
        self._get = get
        self._set = set

    def get(self):
        return self._get()

    def set(self, value):
        self._set(value)


class DirtySet:
    """Names of stores with unsaved mutations.

    A store may bind a legacy dirty flag; that flag is then the source of
    truth for membership.
    """

    def __init__(self):
        self._flags = {}
        self._names = set()

    def bind(self, name, ref):
        self._flags[name] = ref

    def add(self, name):
        ref = self._flags.get(name)
        if ref is None:
            self._names.add(name)
        else:
            ref.set(True)

    def discard(self, name):
        ref = self._flags.get(name)
        if ref is None:
            self._names.discard(name)
        else:
            ref.set(False)

    def __contains__(self, name):
        ref = self._flags.get(name)
        return ref.get() if ref is not None else name in self._names

    def names(self):
        found = set(self._names)
        found.update(name for name, ref in self._flags.items() if ref.get())
        return found


@dataclass
class Recovery:
    """Rows a decode rejected, and the one settlement step that pays them.

    write persists the cleaned file (no rotation) and settle runs only after
    it succeeds. A crash between the two loses the payout, exactly as the old
    per-store cleanup did; the order only guarantees the claim is never paid
    twice.
    """

    path: str
    write: object
    settle: object


RETRY = object()


class _DuplicateKey(ValueError):
    """A JSON object repeats a key: the parser would keep only the last one."""


def _unique_pairs(pairs):
    """object_pairs_hook that rejects a duplicate key instead of dropping one.

    A hand-edited or concatenated state file can carry two rows under one key.
    json keeps the last silently, so the decoder never sees the earlier row
    and the next save rotates the file over the readable backup (#2419).
    """
    result = dict(pairs)
    if len(result) != len(pairs):
        seen = set()
        for key, _ in pairs:
            if key in seen:
                raise _DuplicateKey(f"duplicate key {key!r}")
            seen.add(key)
    return result


def _empty_dict():
    return {}


def _one_generation():
    return 1


@dataclass
class Adapter:
    """One file's quirks, everything the shared policy does not decide."""

    name: str
    path: object
    decode: object
    encode: object = None
    empty: object = _empty_dict
    versions: tuple = (1,)
    # None rejects a payload without a version key. Scores accepts one as v1.
    unversioned_version: object = None
    # How many rotated copies the read side tries.
    read_generations: object = _one_generation
    # A payload that is valid JSON but not an object tries the backup instead
    # of failing the whole read (escrow stores do this, vaults do not).
    shape_falls_back: bool = False
    # Scores and the journal used to swallow read errors silently.
    quiet_read_errors: bool = False
    # An unknown version on the primary blocks saving until it is replaced.
    bad_version_blocks: bool = True
    # A store loaded from a path other than its own file must not set the
    # legacy blocked flag (companions is the one that checks).
    open_blocks_default_path_only: bool = False
    # "always" refuses every save while blocked; "default" only the save that
    # targets the store's own file, so a probe can still write elsewhere.
    blocked_save_scope: str = "always"
    clear_blocked_on_open: bool = False
    reset_recovered_on_open: bool = False
    blocked: object = None
    recovered: object = None
    dirty: object = None
    pending: object = None
    # A failed clean write blocks saving so the unrefunded rows cannot be
    # overwritten (vaults and freight do, market rows block via pending).
    block_on_pending_failure: bool = True
    warn_pending_once: bool = False
    clear_dirty_on_save: bool = False
    generations: object = _one_generation
    rotation_committed: object = None
    # A store whose tests patch a legacy writer can keep that indirection.
    write: object = None
    json_kwargs: dict = field(default_factory=dict)
    on_open_start: object = None
    on_opened: object = None
    on_blocked_save: object = None
    # Runs after a successful save, e.g. to drop a recovery sidecar whose
    # claim the saved payload now holds.
    on_saved: object = None
    # Return True when an already-reported bad version should stay quiet.
    quiet_bad_version: object = None


@dataclass
class Opened:
    state: object
    blocked: bool = False
    recovered: bool = False
    path: object = None
    recovery: object = None


def fsync_file(path):
    """Flush one file's bytes before a rename can publish it."""
    with open(path, "r+b") as handle:
        os.fsync(handle.fileno())


def fsync_dir(path):
    """Flush a rename's directory entry, where the platform supports it."""
    if os.name == "nt":
        # Windows refuses to open a directory, so there is no fd to flush.
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as exc:
        # A filesystem that cannot fsync a directory has nothing to flush.
        if exc.errno not in (errno.EINVAL, getattr(errno, "ENOTSUP", errno.EINVAL)):
            raise
    finally:
        os.close(fd)


def _newer_than_payload(path, payload):
    """True when the JSON at path carries a version past the payload's.

    Rotation copies the live file over the backup, so a backup written by a
    newer build would lose its only copy (#2168). Versions are monotonic
    integers per file, so the comparison needs no per-file table.
    """
    if not isinstance(payload, dict):
        return False
    want = payload.get("version")
    if isinstance(want, bool) or not isinstance(want, int):
        return False
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (
        FileNotFoundError,
        ValueError,
        OSError,
        UnicodeDecodeError,
        RecursionError,
    ):
        return False
    have = data.get("version") if isinstance(data, dict) else None
    if isinstance(have, bool) or not isinstance(have, int):
        return False
    return have > want


def _sidecar_generation(text):
    """The generation number in a sidecar suffix, or None when it is not one."""
    if not text or not text.isascii() or not text.isdigit():
        return None
    try:
        return int(text)
    except ValueError:
        return None


def sweep_sidecars(path, generations=1):
    """Remove interrupted-write temporaries and unreachable generations.

    A kill during atomic_write leaves <path>.tmp or <path>.N.tmp behind, and a
    store that dropped its generation count leaves <path>.N copies that open()
    never reads. Nothing else owns these names, so a boot-time sweep is safe.
    """
    directory = os.path.dirname(path) or "."
    prefix = os.path.basename(path) + "."
    try:
        names = os.listdir(directory)
    except OSError:
        return 0
    removed = 0
    for name in names:
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        drop = suffix == "tmp"
        if not drop and suffix.endswith(".tmp"):
            number = _sidecar_generation(suffix[:-4])
            drop = number is not None and number >= 1
        if not drop:
            number = _sidecar_generation(suffix)
            drop = number is not None and number > generations
        if not drop:
            continue
        try:
            os.remove(os.path.join(directory, name))
        except OSError:
            continue
        removed += 1
    return removed


def atomic_write(path, payload, generations=0, json_kwargs=None):
    """Write one payload through tmp+fsync, rotate copies, then replace.

    Backups are copied, never moved: the live path must stay present even if
    the final replace or a backup copy fails. A False return after the final
    rename means only that the directory entry could not be flushed.
    """
    tmp = path + ".tmp"
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        mode = None
    try:
        with open(tmp, "w") as handle:
            json.dump(payload, handle, **(json_kwargs or {}))
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None and os.name != "nt":
            os.chmod(tmp, mode)
        for index in range(generations, 0, -1):
            src = path if index == 1 else f"{path}.{index - 1}"
            dst = f"{path}.{index}"
            if os.path.exists(src) and not _newer_than_payload(dst, payload):
                backup_tmp = dst + ".tmp"
                try:
                    # Copy aside first: a torn copy over dst would destroy
                    # the last readable generation.
                    shutil.copyfile(src, backup_tmp)
                    # A rename can survive a power loss while the copied
                    # bytes do not, and recovery reads exactly this copy.
                    # Flush before the mode is applied: fsync_file reopens
                    # the copy for writing, which a read-only save refuses
                    # (#2346).
                    fsync_file(backup_tmp)
                    if os.name != "nt":
                        shutil.copymode(src, backup_tmp)
                    os.replace(backup_tmp, dst)
                except OSError:
                    try:
                        os.remove(backup_tmp)
                    except OSError:
                        pass
        os.replace(tmp, path)
        fsync_dir(os.path.dirname(path) or ".")
    except (OSError, TypeError, ValueError, RecursionError):
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False
    return True


def version_supported(version, versions):
    """True for an exact integer version marker this build reads.

    bool and float are int-equal to 1, so a plain membership test would accept
    `true` or `1.0` as version 1 and rewrite the file as current state.
    """
    return (
        isinstance(version, int)
        and not isinstance(version, bool)
        and version in versions
    )


def version_newer(version, versions):
    """True for an exact integer version marker from a newer build."""
    return (
        isinstance(version, int)
        and not isinstance(version, bool)
        and version > max(versions)
    )


def _newer_version(data, versions):
    """The version of a payload this build cannot write yet, or None."""
    version = data.get("version") if isinstance(data, dict) else None
    return version if version_newer(version, versions) else None


class Store:
    """One durable file: read, normalize, write, rotate and settle policy."""

    def __init__(self, durable, adapter):
        self.durable = durable
        self.adapter = adapter
        # Stores without a legacy blocked global still refuse saves after a
        # newer-version file was seen.
        self._own_blocked = False
        self._failure_logged_at = None

    @property
    def name(self):
        return self.adapter.name

    def _path(self, path):
        return path or self.adapter.path()

    def _blocked(self, path):
        if self.adapter.blocked_save_scope == "default":
            default = self.adapter.path()
            if os.path.normcase(os.path.abspath(path)) != os.path.normcase(
                os.path.abspath(default)
            ):
                return False
        return self._blocked_flag()

    def _blocked_flag(self):
        ref = self.adapter.blocked
        return bool(self._own_blocked if ref is None else ref.get())

    def _set_blocked(self, value):
        ref = self.adapter.blocked
        if ref is None:
            self._own_blocked = value
        else:
            ref.set(value)

    def _pending(self):
        ref = self.adapter.pending
        return None if ref is None else ref.get()

    def _set_pending(self, value):
        ref = self.adapter.pending
        if ref is not None:
            ref.set(value)

    def mark_dirty(self):
        self.durable.dirty.add(self.name)

    def clear_dirty(self):
        self.durable.dirty.discard(self.name)

    def is_dirty(self):
        return self.name in self.durable.dirty

    def _newer_on_disk(self, path):
        """The version at path when this build must never overwrite it."""
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (
            FileNotFoundError,
            ValueError,
            OSError,
            UnicodeDecodeError,
            RecursionError,
        ):
            return None
        return _newer_version(data, self.adapter.versions)

    def open(self, path=None):
        adapter = self.adapter
        path = self._path(path)
        if adapter.on_open_start is not None:
            adapter.on_open_start()
        if adapter.reset_recovered_on_open and adapter.recovered is not None:
            adapter.recovered.set(False)
        generations = adapter.read_generations()
        # A crash can leave temporaries and generations this read side never
        # touches; clear them before the read so a stale .tmp cannot linger.
        sweep_sidecars(path, generations)
        primary_failed = False
        for index in range(generations + 1):
            candidate = path if index == 0 else f"{path}.{index}"
            try:
                with open(candidate, encoding="utf-8") as handle:
                    data = json.load(handle, object_pairs_hook=_unique_pairs)
            except FileNotFoundError:
                continue
            # json.load raises plain ValueError for an integer literal past the
            # digit limit and RecursionError for deep nesting; both are a failed
            # read like JSONDecodeError and must try the backup (#1690).
            except (ValueError, OSError, UnicodeDecodeError, RecursionError) as error:
                if index == 0:
                    primary_failed = True
                if not adapter.quiet_read_errors or index == 0:
                    print(
                        f"Warning: could not load {os.path.basename(candidate)}: "
                        f"{error}"
                    )
                continue
            if not isinstance(data, dict):
                if adapter.shape_falls_back:
                    print(
                        f"Warning: {os.path.basename(candidate)} is not a "
                        "versioned state object; trying backup"
                    )
                    if index == 0:
                        primary_failed = True
                    continue
                version = None
            else:
                version = data.get("version", adapter.unversioned_version)
                if not version_supported(version, adapter.versions):
                    if _newer_version(data, adapter.versions) is None:
                        # A missing or non-integer marker is corruption, not a
                        # newer format, so the backup beside it is the better
                        # copy: try the next generation like a torn read (#2340).
                        if index == 0:
                            primary_failed = True
                        if not adapter.quiet_read_errors or index == 0:
                            print(
                                f"Warning: {os.path.basename(candidate)} version is "
                                f"not {adapter.versions}; trying backup"
                            )
                        continue
            if not isinstance(data, dict) or not version_supported(
                version, adapter.versions
            ):
                blocks = adapter.bad_version_blocks
                if adapter.open_blocks_default_path_only and os.path.abspath(
                    path
                ) != os.path.abspath(adapter.path()):
                    blocks = False
                quiet = (
                    adapter.quiet_bad_version() if adapter.quiet_bad_version else False
                )
                if blocks and (
                    candidate == path or _newer_version(data, adapter.versions)
                ):
                    self._set_blocked(True)
                if not quiet:
                    version_text = (
                        adapter.versions[0]
                        if len(adapter.versions) == 1
                        else adapter.versions
                    )
                    print(
                        f"Warning: {os.path.basename(candidate)} version is not "
                        f"{version_text}; not loaded"
                    )
                return Opened(adapter.empty(), blocked=self._blocked_flag(), path=path)
            if candidate != path:
                print(
                    f"Warning: {os.path.basename(path)} missing/corrupt, "
                    f"recovered from {os.path.basename(candidate)}"
                )
                if adapter.recovered is not None:
                    adapter.recovered.set(True)
            decoded = adapter.decode(data, candidate, path)
            if decoded is RETRY:
                if index == 0:
                    # The primary parsed but its rows are torn. Without a
                    # backup this is the same as an unreadable primary: the
                    # fallback must not save an empty state over it.
                    primary_failed = True
                continue
            state, recovery = decoded
            if recovery is not None:
                self._settle(recovery)
            if adapter.clear_blocked_on_open:
                self._set_blocked(False)
            if adapter.on_opened is not None:
                adapter.on_opened()
            return Opened(
                state,
                blocked=self._blocked_flag(),
                recovered=bool(
                    adapter.recovered is not None and adapter.recovered.get()
                ),
                path=candidate,
                recovery=recovery,
            )
        if primary_failed:
            # Nothing loaded and the primary exists: a save would replace the
            # only copy with an empty state, so refuse until an operator
            # repairs or removes the file (#2358).
            if adapter.bad_version_blocks and not (
                adapter.open_blocks_default_path_only
                and os.path.abspath(path) != os.path.abspath(adapter.path())
            ):
                self._set_blocked(True)
            outcome = (
                "saving is blocked until it is repaired"
                if self._blocked_flag()
                else "a save will replace it"
            )
            print(
                f"Warning: {os.path.basename(path)} loaded no usable state and "
                f"no backup generation did; {outcome}"
            )
        return Opened(adapter.empty(), blocked=self._blocked_flag(), path=None)

    def _settle(self, recovery):
        """Clean the file, then settle once. A failed clean defers both."""
        adapter = self.adapter
        pending = self._pending()
        if pending is not None and pending is not recovery:
            # One pending slot per store: retire the older recovery first, or
            # this one would replace it and lose its payout.
            if not self._settle(pending):
                return False
            pending = self._pending()
        if self._newer_on_disk(recovery.path) is not None:
            # A file this build cannot read is never cleaned away: the clean
            # write would replace newer state (#1973). The payout stays
            # pending so a later save retries it.
            if pending is not recovery:
                print(
                    f"Warning: {os.path.basename(recovery.path)} is newer; "
                    "not overwriting"
                )
            self._set_pending(recovery)
            return False
        if recovery.write():
            recovery.settle()
            # Only a slot this recovery owns, or one an older recovery just
            # emptied, may be cleared; a new pending from settlement stays.
            slot = self._pending()
            if slot is None or slot is recovery:
                self._set_pending(None)
                if adapter.block_on_pending_failure:
                    self._set_blocked(False)
            return True
        if not (adapter.warn_pending_once and pending is not None):
            print(
                f"Warning: could not clean {os.path.basename(recovery.path)}; "
                "saves blocked"
            )
        self._set_pending(recovery)
        if adapter.block_on_pending_failure:
            self._set_blocked(True)
        return False

    def purge_backup(self):
        """Overwrite the rotated copy with the current payload.

        A save rotates the pre-save file into .1, so a deletion that only
        reaches the primary comes back when open() recovers from that backup.
        Call this after the clean primary has landed. True when the backup is
        no longer stale: purged, or left alone because it is newer.
        """
        adapter = self.adapter
        path = self._path(None)
        if _newer_than_payload(f"{path}.1", adapter.encode()):
            # A newer backup is the only copy of that state; never purge it.
            return True
        write = adapter.write or atomic_write
        return write(f"{path}.1", adapter.encode(), 0, adapter.json_kwargs)

    def settle_recovery(self, recovery):
        """Clean a journaled file and pay it, retrying on the next save.

        For a recovery started after open, such as an expiry or cancel
        refund: a failed clean write is kept as pending, so the following
        save finishes it before writing anything else.
        """
        return self._settle(recovery)

    def _report_save_failure(self, path):
        """Warn about a failed write, at most once per window per store."""
        now = time.monotonic()
        if (
            self._failure_logged_at is not None
            and now - self._failure_logged_at < SAVE_FAILURE_LOG_SECONDS
        ):
            return
        self._failure_logged_at = now
        print(
            f"Warning: {self.name} save failed ({os.path.basename(path)}); "
            "will retry",
            flush=True,
        )

    def save(self, path=None, payload=None):
        adapter = self.adapter
        path = self._path(path)
        pending = self._pending()
        if pending is not None:
            if self._newer_on_disk(pending.path) is not None:
                print(
                    f"Warning: {os.path.basename(pending.path)} is newer; "
                    "not overwriting"
                )
                return False
            if not self._settle(pending):
                return False
        elif self._blocked(path):
            if adapter.on_blocked_save is not None:
                adapter.on_blocked_save()
            return False
        generations = adapter.generations()
        if generations and self._newer_on_disk(f"{path}.1") is not None:
            # The rotated copy holds a version this build cannot write. It is
            # the only copy of that newer state, so skip the rotation (#2168).
            generations = 0
        if payload is None:
            payload = adapter.encode()
        write = adapter.write or atomic_write
        if not write(path, payload, generations, adapter.json_kwargs):
            self._report_save_failure(path)
            return False
        self._failure_logged_at = None
        if generations and adapter.rotation_committed is not None:
            adapter.rotation_committed()
        if adapter.clear_dirty_on_save:
            self.clear_dirty()
        if adapter.recovered is not None:
            adapter.recovered.set(False)
        if adapter.on_saved is not None:
            adapter.on_saved()
        return True

    async def save_loop(self, interval, before_save=None):
        while True:
            await asyncio.sleep(interval)
            if before_save is not None:
                before_save()
            if self.is_dirty() and self.save():
                self.clear_dirty()


class Durable:
    """The store registry and its one dirty set."""

    def __init__(self):
        self.dirty = DirtySet()
        self._stores = {}

    def register(self, adapter):
        store = Store(self, adapter)
        self._stores[adapter.name] = store
        if adapter.dirty is not None:
            self.dirty.bind(adapter.name, adapter.dirty)
        return store

    def store(self, name):
        return self._stores[name]

    def mark_dirty(self, name):
        self.dirty.add(name)

    def open(self, name, path=None):
        return self._stores[name].open(path)

    def open_all(self, order):
        """Open stores in an explicit order and return the results by name."""
        return {name: self._stores[name].open() for name in order}

    def save(self, name, path=None):
        return self._stores[name].save(path)

    async def save_loop(self, name, interval, before_save=None):
        await self._stores[name].save_loop(interval, before_save)

    def dirty_names(self):
        return self.dirty.names()

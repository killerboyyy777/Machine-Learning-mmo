"""Surgical config-file writer for the dashboard editor (#63).

json.dump round-trips are unusable here. `src/ml/versioning.py` hashes the raw
bytes of server_config.json and ml/ml_config.json into every checkpoint's
config_hash, and `version_notes` reports "config differs" when it moves. A
rewrite that reorders keys, drops the blank lines between sections, or spells
0.10 as 0.1 would flip every checkpoint in the repo to "config differs" the
first time an operator saved a config from the browser.

So this rewrites only the lines it must. Each scalar sits alone on its own
line in both files, which makes the edit a match over that one line: the
file's indentation, key order, spacing, trailing commas and `_comment` all
survive untouched, and a save that changes nothing writes no bytes at all
(so the hash does not move). Adding a key inserts a line in its section;
removing one drops the line and fixes up the neighbor's comma.

Validated by json.loads before and after: a config file that does not parse is
never written, and a parse failure after the rewrite leaves the file on disk
untouched (the write is a single os.replace of a temp file).
"""

import json
import os
import re
import stat
import tempfile
import time

from config_schema import (
    CONFIG_VERSION,
    FILES,
    ConfigError,
    check_version,
    format_value,
    knob,
)

# A killed writer cannot remove its own temp file. An hour is long past any
# live write, so a later save may sweep it without racing a concurrent one.
CONFIG_TEMP_AGE_SECONDS = 3600


def _target_mode(path):
    """The mode a rewrite keeps: the file's own, or 0644 for a new one.

    mkstemp creates its temp file 0600, so a replace without this would
    silently narrow a shared config (or widen a restricted one).
    """
    try:
        return stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        return 0o644


# One scalar per line: "KEY": value, with the value running to the line end.
# Anchored on the full line so a key whose name is a prefix of another
# (XP_BASE vs XP_BASE2) cannot match across keys.
_ENTRY_RE = re.compile(r'^(\s*)"([A-Za-z0-9_]+)"(\s*:\s*)(.+?)(,?)\s*$')
_SECTION_RE = re.compile(r'^\s*"([A-Za-z0-9_]+)"(\s*:\s*\{)\s*$')


class _Absent:
    """Sentinel: the key is not in the file at all, so it is at its default."""

    def __repr__(self):
        return "<absent>"


_ABSENT = _Absent()


def _json_equal(a, b):
    """Compare as the loader would see them, so 2 and 2.0 are one value."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        try:
            return float(a) == float(b)
        except (OverflowError, ValueError):
            # A huge int has no float, but int == float is exact in Python,
            # so the loader's answer is still available (#2211).
            return a == b
    return a == b


def _sweep_config_temps(directory):
    """Remove .config-*.tmp files left by a killed writer."""
    try:
        names = os.listdir(directory)
    except OSError:
        return
    cutoff = time.time() - CONFIG_TEMP_AGE_SECONDS
    for name in names:
        if not (name.startswith(".config-") and name.endswith(".tmp")):
            continue
        candidate = os.path.join(directory, name)
        try:
            if os.path.getmtime(candidate) > cutoff:
                continue
            os.remove(candidate)
        except OSError:
            continue


def _read(path):
    """The file's text, "" when it does not exist, None when it cannot be read.

    A failed read must not look like an empty file: write_edits would rewrite
    the whole config from the edited section alone (#1770).
    """
    try:
        # newline="" keeps the file's own line endings: without it, Windows
        # text mode rewrites every LF to CRLF on write and the whole file's
        # bytes change, which is the exact provenance break this module exists
        # to avoid.
        with open(path, encoding="utf-8", newline="") as handle:
            return handle.read()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeDecodeError):
        # A file that is not UTF-8 cannot be edited safely either; callers
        # already treat None as unreadable (#2064).
        return None


def _indent_of(line):
    return line[: len(line) - len(line.lstrip())]


def _section_bounds(lines, section):
    """(header_index, first_body, closing_brace) line indices for a section."""
    for index, line in enumerate(lines):
        match = _SECTION_RE.match(line)
        if not match or match.group(1) != section:
            continue
        for close in range(index + 1, len(lines)):
            if lines[close].strip().startswith("}"):
                return index, index + 1, close
        return None
    return None


def _rendered(key, spec, value, comma):
    return f'"{key}": {format_value(spec, value)}{"," if comma else ""}'


def _root_close(lines):
    """(line index, column) of the root object's closing brace, or None."""
    for index in range(len(lines) - 1, -1, -1):
        if not lines[index].strip():
            continue
        col = lines[index].rfind("}")
        return (index, col) if col >= 0 else None
    return None


def _root_indent(lines):
    for line in lines:
        match = _SECTION_RE.match(line) or _ENTRY_RE.match(line)
        if match:
            return _indent_of(line)
    return "  "


def _create_section(lines, file_id, section, edits):
    """Append a root section the file does not have. Returns (ok, note)."""
    entries = [(key, value) for key, value in edits.items() if value is not None]
    if not entries:
        # Resets only: an absent section already holds every default.
        return True, ""
    found = _root_close(lines)
    if found is None:
        if any(line.strip() for line in lines):
            return False, f"section {section} not found in file"
        # The reader already treats an empty file as {}, so create that root.
        lines[:] = ["{", "}"]
        found = _root_close(lines)
    index, col = found
    prefix, suffix = lines[index][:col], lines[index][col:]

    def names_section(line):
        match = _SECTION_RE.match(line)
        if match and match.group(1) == section:
            return True
        match = _ENTRY_RE.match(line)
        return bool(match and match.group(2) == section)

    if re.search(r'"%s"\s*:' % re.escape(section), prefix) or any(
        names_section(line) for line in lines
    ):
        return (
            False,
            f"section {section} is not a multi-line object; rewrite it as one to edit",
        )

    def rendered(key, value, comma):
        return _rendered(key, knob(file_id, section, key).spec, value, comma)

    if not prefix.strip() and index > 0:
        # The closing brace sits on its own line: write a normal indented
        # section and keep the entry before it comma-separated.
        indent = _root_indent(lines)
        prev = index - 1
        while prev >= 0 and not lines[prev].strip():
            prev -= 1
        if prev >= 0:
            text = lines[prev].rstrip()
            if text and not text.endswith(("{", "[", ",")):
                lines[prev] = text + ","
        block = [f'{indent}"{section}": {{']
        for offset, (key, value) in enumerate(entries):
            block.append(
                indent + "  " + rendered(key, value, offset < len(entries) - 1)
            )
        block.append(indent + "}")
        lines[index:index] = block
        return True, ""

    # Compact root (for example "{}"): splice the section into that line so
    # every other byte of the file survives.
    head = prefix.rstrip()
    sep = "" if head.endswith("{") else ", "
    body = ", ".join(rendered(key, value, False) for key, value in entries)
    lines[index] = head + sep + f'"{section}": {{{body}}}' + suffix
    return True, ""


def _value_span(lines, index, close):
    """(end_index, parsed value) for the entry starting at lines[index].

    A multi-line array or object is one value spanning several lines, so an
    edit has to replace or delete the whole span, not just its opening line.
    None when the span does not parse as exactly one value.
    """
    match = _ENTRY_RE.match(lines[index])
    if not match:
        return None
    text = match.group(4)
    decoder = json.JSONDecoder()
    end = index
    while True:
        try:
            value, used = decoder.raw_decode(text)
        except (ValueError, RecursionError):
            end += 1
            if end >= close:
                return None
            text += "\n" + lines[end].strip()
            continue
        if text[used:].strip() not in ("", ","):
            return None
        return end, value


def _apply_section(lines, file_id, section, edits):
    """Apply {key: value_or_None} inside one section. Returns (ok, note).

    Resets (None) are applied first: removing a line shifts every index after
    it, and doing the removals in one pass keeps the remaining lookups valid.
    """
    bounds = _section_bounds(lines, section)
    if bounds is None:
        return _create_section(lines, file_id, section, edits)
    header, body_start, close = bounds
    indent = _indent_of(lines[header]) + "  "

    pending = dict(edits)
    for key, value in list(pending.items()):
        if value is not None:
            continue
        found = False
        for index in range(body_start, close):
            match = _ENTRY_RE.match(lines[index])
            if not match or match.group(2) != key:
                continue
            span = _value_span(lines, index, close)
            if span is None:
                return False, f"could not read {section}.{key} in file"
            end = span[0]
            del lines[index : end + 1]
            close -= end - index + 1
            _trim_trailing_comma(lines, body_start, close)
            found = True
            break
        if not found:
            # A key sharing its line with another entry has no span of its
            # own. Reporting success while leaving it in the file was the
            # silent failure (#2210).
            return False, f"could not find {section}.{key} on its own line"
        del pending[key]

    if pending:
        updates = {}
        for index in range(body_start, close):
            match = _ENTRY_RE.match(lines[index])
            if match and match.group(2) in pending:
                updates[match.group(2)] = index
        # Descending: replacing a multi-line value shortens the list, and
        # every earlier index stays valid.
        for key, index in sorted(
            updates.items(), key=lambda pair: pair[1], reverse=True
        ):
            span = _value_span(lines, index, close)
            if span is None:
                return False, f"could not read {section}.{key} in file"
            end, have = span
            # A submitted value that already parses to what the file says must
            # not be respelled. 0.10 and 0.1 are the same value to the loader
            # but different bytes, and a save that only retypes a value the
            # operator did not change would move the config hash and make every
            # existing checkpoint report "config differs".
            if _json_equal(have, pending[key]):
                continue
            spec = knob(file_id, section, key).spec
            comma = lines[end].rstrip().endswith(",")
            lines[index : end + 1] = [
                _indent_of(lines[index]) + _rendered(key, spec, pending[key], comma)
            ]
            close -= end - index
        added = [k for k in pending if k not in updates]
        if added:
            # New entries go after the last real line, before any blank lines
            # above the closing brace. A blank line is not an entry: appending
            # a comma to it wrote invalid JSON (#2210).
            anchor = close - 1
            while anchor >= body_start and not lines[anchor].strip():
                anchor -= 1
            insert_at = anchor + 1
            if anchor >= body_start:
                lines[anchor] = _ensure_comma(lines[anchor])
            for offset, key in enumerate(added):
                last = offset == len(added) - 1
                lines.insert(
                    insert_at + offset,
                    indent
                    + _rendered(
                        key, knob(file_id, section, key).spec, pending[key], not last
                    ),
                )
    return True, ""


def _trim_trailing_comma(lines, body_start, close):
    """Drop a comma that now ends the section after an entry is removed."""
    for index in range(close - 1, body_start - 1, -1):
        if not lines[index].strip():
            continue
        if lines[index].rstrip().endswith(","):
            lines[index] = _strip_comma(lines[index])
        return


def _strip_comma(line):
    return line.rstrip().rstrip(",")


def _ensure_comma(line):
    stripped = line.rstrip()
    return stripped if stripped.endswith(",") else stripped + ","


def write_edits(path, file_id, edits):
    """Write {section: {key: value_or_None}} into the config file at path.

    None means "delete the override" (reset to the code default). Returns
    (ok, message, changed_keys). Writes no bytes when every submitted value
    already matches what the file says.
    """
    wanted = {}
    for section, keys in edits.items():
        for key, value in keys.items():
            if knob(file_id, section, key) is None:
                return False, f"unknown key {section}.{key}", []
            wanted[(section, key)] = value

    original = _read(path)
    if original is None:
        # A read that failed (a sharing violation during another save, a
        # permission error) says nothing about the file's contents, so there
        # is no safe base to edit from.
        return False, f"could not read {os.path.basename(path)}", []
    try:
        before = json.loads(original) if original.strip() else {}
    except (ValueError, RecursionError) as exc:
        return False, f"{os.path.basename(path)} is not valid JSON ({exc})", []
    if not isinstance(before, dict):
        # The loader already refuses this file with a ConfigError; the writer
        # must answer the editor the same way instead of raising (#1695).
        return (
            False,
            f"{FILES[file_id]['label']}: top-level value must be an object",
            [],
        )
    try:
        # An older build must never rewrite a file from a newer one: its
        # unknown fields would be dropped or respelled (#2388).
        check_version(file_id, before)
    except ConfigError as exc:
        return False, str(exc), []

    lines = original.splitlines()
    changed = []
    for section, keys in edits.items():
        current = before.get(section) if isinstance(before.get(section), dict) else {}
        effective = {}
        for key, value in keys.items():
            have = current.get(key, _ABSENT)
            if _json_equal(have, value) or (value is None and have is _ABSENT):
                continue
            changed.append(f"{section}.{key}")
            effective[key] = value
        ok, note = _apply_section(lines, file_id, section, effective)
        if not ok:
            return False, note, []

    # The file's own line ending, not "\n". A checkout on Windows can hand us a
    # CRLF config, and these bytes are hashed into every checkpoint's
    # config_hash: rejoining with "\n" would rewrite every line of the file.
    newline = "\r\n" if "\r\n" in original else "\n"

    updated = newline.join(lines)
    if original.endswith(("\n", "\r")):
        updated += newline

    try:
        parsed = json.loads(updated)
    except (ValueError, RecursionError) as exc:
        return False, f"refusing to write invalid JSON ({exc})", []
    # The rewritten text must mean what was asked for, not merely parse. This
    # also covers a no-op rewrite: a requested value still in the file is a
    # failed edit, not "no changes" (#2210).
    for (section, key), value in wanted.items():
        got = (
            parsed.get(section, {}).get(key)
            if isinstance(parsed.get(section), dict)
            else None
        )
        if value is None:
            if got is not None:
                return False, f"{section}.{key} survived removal", []
        elif not _json_equal(got, value):
            return False, f"{section}.{key} did not round-trip", []
    if updated == original:
        return True, "no changes", []

    directory = os.path.dirname(os.path.abspath(path)) or "."
    _sweep_config_temps(directory)
    mode = _target_mode(path)
    try:
        handle, tmp = tempfile.mkstemp(dir=directory, prefix=".config-", suffix=".tmp")
    except OSError as exc:
        return False, f"could not write {os.path.basename(path)} ({exc})", []
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as out:
            out.write(updated)
            out.flush()
            os.fsync(out.fileno())
        if os.name != "nt":
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False, f"could not write {os.path.basename(path)} ({exc})", []
    return True, f"{len(changed)} value(s) written", changed


def _rejoin(text, lines):
    newline = "\r\n" if "\r\n" in text else "\n"
    updated = newline.join(lines)
    if text.endswith(("\n", "\r")):
        updated += newline
    return updated


def _root_entry(lines, name):
    """(line index, regex match) for a root-level entry, or None.

    Tracks brace depth so a section entry that happens to be called `name`
    is not mistaken for the envelope field.
    """
    depth = 0
    for index, line in enumerate(lines):
        match = _ENTRY_RE.match(line)
        if match and match.group(2) == name and depth == 1:
            return index, match
        depth += line.count("{") - line.count("}")
    return None


def _versioned_text(text):
    """The v0 file text with its version entry set to 1, other bytes kept.

    An explicit "version": 0 line is rewritten in place, so migrating twice is
    still a no-op. Otherwise the entry goes right after the opening brace using
    the file's own indentation. A compact object with no standalone brace falls
    back to a canonical dump with the version first.
    """
    data = json.loads(text)
    lines = text.splitlines()
    found = _root_entry(lines, "version")
    if found is not None:
        index, match = found
        # Another root entry may share the line: replace only the version
        # value, or rewriting the whole value group drops it (#1529).
        tail = lines[index][match.start(4) :]
        try:
            _value, end = json.JSONDecoder().raw_decode(tail)
        except ValueError:
            end = None
        if end is not None:
            lines[index] = (
                lines[index][: match.start(4)]
                + str(CONFIG_VERSION)
                + lines[index][match.start(4) + end :]
            )
            return _rejoin(text, lines)
    if "version" in data:
        ordered = {"version": CONFIG_VERSION}
        ordered.update((k, v) for k, v in data.items() if k != "version")
        return json.dumps(ordered, indent=2) + "\n"
    for index, line in enumerate(lines):
        if line.strip() != "{":
            continue
        indent = "  "
        for candidate in lines[index + 1 :]:
            match = _SECTION_RE.match(candidate) or _ENTRY_RE.match(candidate)
            if match:
                indent = _indent_of(candidate)
                break
        rest = [row for row in lines[index + 1 :] if row.strip() not in ("", "}")]
        entry = indent + '"version": %d' % CONFIG_VERSION
        if rest:
            entry += ","
        lines.insert(index + 1, entry)
        return _rejoin(text, lines)
    ordered = {"version": CONFIG_VERSION}
    ordered.update(data)
    return json.dumps(ordered, indent=2) + "\n"


def migrate_file(path, file_id):
    """Write the 1.0 version envelope into one config file.

    Returns (state, message) with state "migrated", "current" or "error".
    The original bytes are kept once as ``<path>.v0``; a second run on the
    versioned file writes nothing. The caller owns the decision to exit.
    """
    label = os.path.basename(path)
    original = _read(path)
    if original is None:
        return "error", f"{label}: could not read"
    if not original.strip():
        return "error", f"{label}: missing or empty"
    try:
        data = json.loads(original)
    except (ValueError, RecursionError) as exc:
        return "error", f"{label}: not valid JSON ({exc})"
    if not isinstance(data, dict):
        return "error", f"{label}: top-level value must be an object"
    have = data.get("version", 0)
    if isinstance(have, bool) or not isinstance(have, int):
        return "error", f"{label}: version {have!r} is not migratable"
    if have == CONFIG_VERSION:
        return "current", f"{label}: already version {CONFIG_VERSION}"
    if have != 0:
        return "error", f"{label}: version {have!r} is not migratable"

    try:
        updated = _versioned_text(original)
        json.loads(updated)
    except (ValueError, RecursionError) as exc:
        return "error", f"{label}: migration would write invalid JSON ({exc})"

    directory = os.path.dirname(os.path.abspath(path)) or "."
    _sweep_config_temps(directory)
    mode = _target_mode(path)
    try:
        handle, tmp = tempfile.mkstemp(dir=directory, prefix=".config-", suffix=".tmp")
    except OSError as exc:
        return "error", f"{label}: could not write ({exc})"
    # The backup is written only once the write itself can proceed, so a
    # failed save leaves no stray .v0 beside an untouched file.
    backup = path + ".v0"
    if not os.path.exists(backup):
        try:
            with open(backup, "w", encoding="utf-8", newline="") as out:
                out.write(original)
        except OSError as exc:
            try:
                os.remove(tmp)
            except OSError:
                pass
            return "error", f"{label}: could not write {backup} ({exc})"
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as out:
            out.write(updated)
            out.flush()
            os.fsync(out.fileno())
        if os.name != "nt":
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return "error", f"{label}: could not write ({exc})"
    return "migrated", f"{label}: added version {CONFIG_VERSION} (backup {backup})"

"""Playbook truth tests (#2291): the guide names real commands and stays ASCII.

Run from the repo root:  python tests/test_playbook.py
No server is started: the command table is imported, not dispatched.
"""

import os
import re
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
import server as srv  # noqa: E402

PLAYBOOK = os.path.join(BASE, "PLAYBOOK.md")


def read_playbook():
    with open(PLAYBOOK, encoding="utf-8") as fh:
        return fh.read()


def test_ascii_and_sections():
    text = read_playbook()
    assert text.isascii(), "PLAYBOOK.md must stay ASCII"
    for heading in (
        "## The loop",
        "## What to pursue",
        "## Economy",
        "## Other players",
        "## Common mistakes",
    ):
        assert heading in text, heading
    assert len(text) > 2000, len(text)
    print("PLAYBOOK_SECTIONS_OK")


def test_named_commands_exist():
    text = read_playbook()
    lines = text.splitlines()
    start = next(
        (i for i, ln in enumerate(lines) if ln.startswith("Core commands:")), None
    )
    assert start is not None, "the Core commands line is the checked command list"
    # The list wraps across lines and ends at the first blank line.
    chunk = [lines[start].split(":", 1)[1]]
    for ln in lines[start + 1 :]:
        if not ln.strip():
            break
        chunk.append(ln)
    names = [
        name.strip().rstrip(".") for name in " ".join(chunk).split(",") if name.strip()
    ]
    assert names, chunk
    for name in names:
        spec = srv.COMMANDS.get(name)
        assert spec is not None, f"playbook names unknown command {name!r}"
        assert spec.game is not None, f"playbook names non-player command {name!r}"
        assert not name.startswith("gm_"), f"playbook names GM command {name!r}"
    # `help` is the authoritative list the playbook points at.
    assert "help" in names
    print("PLAYBOOK_COMMANDS_OK")


def test_prose_commands_exist():
    # Every backticked command in the prose, including sub-action forms like
    # `quest accept`, names a real player command (#2291).
    text = read_playbook()
    named = []
    for token in re.findall(r"`([^`]+)`", text):
        parts = token.strip().split()
        if not parts:
            continue
        word = parts[0]
        named.append(word)
        spec = srv.COMMANDS.get(word)
        assert spec is not None, f"playbook names unknown command {word!r}"
        assert spec.game is not None, f"playbook names non-player command {word!r}"
        assert not word.startswith("gm_"), f"playbook names GM command {word!r}"
    assert "quest" in named and "market_expand" in named, named
    print("PLAYBOOK_PROSE_COMMANDS_OK")


def test_no_protocol_claims():
    # Internal-only names would mean the playbook reads like source, not play.
    text = read_playbook()
    for token in ("OBS_SIZE", "ACTIONS", "asyncio", "websocket", "dispatch("):
        assert token not in text, token
    print("PLAYBOOK_PROSE_OK")


def test_risk_zone_drop_matches_server():
    # The stated rate must track the constant, not drift into a guess (#2319).
    text = read_playbook()
    line = next(ln for ln in text.splitlines() if "risk zone" in ln and "pack" in ln)
    match = re.search(r"(\d+) percent", line)
    assert match is not None, line
    assert int(match.group(1)) == srv.DEATH_ITEM_DROP_PCT, line
    print("PLAYBOOK_RISK_DROP_OK")


def test_level_claim_matches_server():
    # Leveling adds max HP and attack; defense comes from gear (#2312).
    text = read_playbook()
    paragraph = text.split("Levels first.", 1)[1].split("\n-", 1)[0]
    assert "defense" not in paragraph.lower(), paragraph
    print("PLAYBOOK_LEVEL_CLAIM_OK")


if __name__ == "__main__":
    test_ascii_and_sections()
    test_named_commands_exist()
    test_prose_commands_exist()
    test_no_protocol_claims()
    test_risk_zone_drop_matches_server()
    test_level_claim_matches_server()
    print("ALL_PLAYBOOK_OK")

"""Golden v2 protocol session replay (#1495).

One recorded session lives in tests/fixtures/protocol/v2_session.json: the
client messages sent and the server events received. The replay is offline and
pins the v2 contract from both sides:

- every recorded client command still exists in the server's COMMANDS table
  and passes its string-argument guard;
- every recorded server event still parses through the ML env's _apply_event,
  and the state it produces matches the recorded expectation;
- the version constants agree, and a mismatched welcome warns instead of
  refusing the session.

Run from the repo root:  python tests/test_protocol_golden.py
Re-record after a deliberate protocol change by capturing a fresh session;
never edit the events by hand.
"""

import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import ml_env  # noqa: E402
import server as srv  # noqa: E402

FIXTURE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tests",
    "fixtures",
    "protocol",
    "v2_session.json",
)


def _session():
    with open(FIXTURE, encoding="utf-8") as handle:
        return json.load(handle)


def test_frozen_version():
    session = _session()
    # The 1.x line stays on v2; a v3 is a 2.0 change (#1495).
    assert srv.PROTOCOL_VERSION == 2, srv.PROTOCOL_VERSION
    assert ml_env.PROTOCOL_VERSION == srv.PROTOCOL_VERSION, (
        ml_env.PROTOCOL_VERSION,
        srv.PROTOCOL_VERSION,
    )
    assert session["protocol_version"] == srv.PROTOCOL_VERSION
    welcome = next(e for e in session["events"] if e["type"] == "welcome")
    assert welcome["protocol_version"] == srv.PROTOCOL_VERSION
    assert welcome["client_version"] == srv.PROTOCOL_VERSION
    # A matching client gets no warning at all.
    assert "version_mismatch" not in welcome
    print("PROTOCOL_VERSION_OK")


def test_client_messages_are_known():
    for message in _session()["client"]:
        cmd = message["cmd"]
        assert cmd in srv.COMMANDS, cmd
        assert srv.bad_string_arg(cmd, message) is None, cmd
    print("CLIENT_COMMANDS_OK")


def test_mismatch_warns_and_keeps_working():
    session = _session()
    welcome = next(e for e in session["events"] if e["type"] == "welcome")
    env = ml_env.TextMMOEnv("Golden", url="ws://127.0.0.1:1")
    env._apply_event(welcome)
    assert env._version_info()["version_match"] is True
    # A different client version is only reported, never refused: the server
    # adds version_mismatch to the welcome and the session continues.
    env._apply_event(dict(welcome, protocol_version=srv.PROTOCOL_VERSION + 1))
    info = env._version_info()
    assert info["version_match"] is False, info
    assert info["protocol_version"] == srv.PROTOCOL_VERSION
    assert info["server_version"] == srv.PROTOCOL_VERSION + 1
    print("MISMATCH_WARNS_OK")


def test_events_replay():
    session = _session()
    expect = session["expect"]
    env = ml_env.TextMMOEnv("Golden", url="ws://127.0.0.1:1")
    for event in session["events"]:
        env._apply_event(event)
    state = env._state
    assert state["server_version"] == expect["server_version"], state
    assert state["room_id"] == expect["final_room"], state
    # The room event must still describe the world file's room.
    assert state["exits"] == srv.WORLD["rooms"][expect["final_room"]]["exits"], state[
        "exits"
    ]
    assert state["player_names"] == expect["players"], state
    assert state["gold"] == expect["gold"], state
    assert state["bank"] == expect["bank"], state
    assert state["level"] == expect["level"], state
    assert state["hp"] == expect["hp"], state
    assert state["max_hp"] == expect["max_hp"], state
    assert state["pack_max"] == expect["pack_max"], state
    assert state["inv_names"] == expect["inv"], state
    assert state["score"] == expect["score"], state
    assert state["room_gold"] == expect["room_gold"], state
    print("EVENTS_REPLAY_OK")


if __name__ == "__main__":
    test_frozen_version()
    test_client_messages_are_known()
    test_mismatch_warns_and_keeps_working()
    test_events_replay()
    print("PROTOCOL_GOLDEN_OK")

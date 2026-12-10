"""Golden v2 protocol session replay (#1495).

One recorded session lives in tests/fixtures/protocol/v2_session.json: the
client messages sent and the server events received, plus a second login that
announces a future protocol version. The replay is offline and pins the v2
contract from both sides:

- every recorded client command still exists in the server's COMMANDS table
  and passes its string-argument guard;
- every recorded server event still carries the v2 fields for its type, and
  the state it produces through the ML env's _apply_event matches the
  recorded expectation;
- the version constants agree, and a future client version gets a warning in
  the welcome while the session continues.

The schema table below is the contract, written out by hand from the recorded
events. A removed or renamed field fails here even when the value would have
fallen back to the env's default.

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

# Required fields per server event type. Optional fields are listed in the
# comment beside the type; a field moving between events is a v3 change.
EVENT_KEYS = {
    "welcome": {"type", "text", "protocol_version", "client_version"},
    # auth_token only on the first login of a character.
    "room": {
        "type",
        "id",
        "name",
        "region",
        "density",
        "description",
        "exits",
        "npcs",
        "items",
        "gold",
        "players",
        "is_dungeon",
        "dungeon_floor",
        "party_size",
        "shelter",
        "wild",
        "gatherables",
    },
    "stats": {
        "type",
        "hp",
        "max_hp",
        "attack",
        "gold",
        "bank",
        "pack",
        "pack_max",
        "equipped",
        "armor",
        "offhand",
        "defense",
        "score",
        "variety",
        "level",
        "xp",
        "xp_to_next",
        "party_size",
        "inv",
        "gathered_units",
        "market_orders",
        "market_slots",
        "quest_guard_active",
        "guard_charm_crafted",
        "quest_delver_active",
        "quest_delver_ready",
        "quest_remedy_active",
        "quest_remedy_ready",
        "quest_tonic_active",
        "quest_tonic_ready",
        "buffs",
        "ammo",
        "companion",
        "death_preview",
    },
    "score": {"type", "gained", "total", "variety", "reason"},
    "xp": {"type", "gained", "total", "level", "xp_to_next", "reason"},
    "inventory": {"type", "items", "equipped", "armor", "offhand"},
    "message": {"type", "text"},
}


def _session():
    with open(FIXTURE, encoding="utf-8") as handle:
        return json.load(handle)


def _all_events(session):
    return session["events"] + session["mismatch"]["events"]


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
    session = _session()
    messages = session["client"] + [session["mismatch"]["client"]]
    for message in messages:
        cmd = message["cmd"]
        assert cmd in srv.COMMANDS, cmd
        assert srv.bad_string_arg(cmd, message) is None, cmd
    print("CLIENT_COMMANDS_OK")


def test_event_schema():
    session = _session()
    for event in _all_events(session):
        kind = event.get("type")
        assert kind in EVENT_KEYS, kind
        missing = EVENT_KEYS[kind] - set(event)
        assert not missing, (kind, sorted(missing))
    print("EVENT_SCHEMA_OK")


def test_mismatch_warns_and_keeps_working():
    session = _session()
    mismatch = session["mismatch"]
    assert mismatch["client"]["protocol_version"] != srv.PROTOCOL_VERSION
    welcome = next(e for e in mismatch["events"] if e["type"] == "welcome")
    # The real server warned, named both versions, and then served the room.
    assert welcome["protocol_version"] == srv.PROTOCOL_VERSION
    assert welcome["client_version"] == mismatch["client"]["protocol_version"]
    assert str(srv.PROTOCOL_VERSION) in welcome["version_mismatch"]
    assert str(mismatch["client"]["protocol_version"]) in welcome["version_mismatch"]
    assert any(e["type"] == "room" for e in mismatch["events"]), mismatch["events"]
    # The env reads the server's version from the same welcome; the warning is
    # about the client's version, so the server still counts as a match.
    env = ml_env.TextMMOEnv("Golden", url="ws://127.0.0.1:1")
    env._apply_event(welcome)
    info = env._version_info()
    assert info["server_version"] == srv.PROTOCOL_VERSION, info
    assert info["version_match"] is True, info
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
    test_event_schema()
    test_mismatch_warns_and_keeps_working()
    test_events_replay()
    print("PROTOCOL_GOLDEN_OK")

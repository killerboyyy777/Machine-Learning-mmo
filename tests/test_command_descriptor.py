"""One command descriptor: every command keeps its port identity.

Run from the repo root:  python tests/test_command_descriptor.py

The six tables the descriptor replaced each held one attribute of the same
command. These checks drive it the way dispatch does: registry key to row,
row to port handler, and the policy helpers that read it.
"""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)
import server as srv

GAME_PORT = srv.GamePort(None)
GM_PORT = srv.GMPort(None)


def main():
    game_commands = set()
    gm_commands = set()
    for name, spec in srv.COMMANDS.items():
        assert spec.name == name, (name, spec.name)
        assert srv.COMMANDS[spec.name] is spec, name
        assert spec.game is not None or spec.gm is not None, name
        assert GAME_PORT.handler_for(spec) is spec.game, name
        assert GM_PORT.handler_for(spec) is spec.gm, name
        if spec.game is not None:
            game_commands.add(name)
        if spec.gm is not None:
            gm_commands.add(name)
        if spec.string_args:
            assert isinstance(spec.string_args, tuple), name
        if spec.score_arg is not None:
            assert callable(spec.score_arg), name
    assert game_commands and gm_commands
    assert len(srv.COMMANDS) == 53, len(srv.COMMANDS)
    for name in game_commands:
        assert not name.startswith("gm_"), name
    for name in gm_commands:
        assert name.startswith("gm_"), name
    print("COMMAND_DESCRIPTOR_ROUND_TRIP_OK")

    for name in ("login", "look", "inventory", "intel", "claim", "market_list"):
        assert srv._command_ticks_buffs(name, {}) is False, name
    assert srv._command_ticks_buffs("quest", {"action": "list"}) is False
    assert srv._command_ticks_buffs("quest", {"action": "accept"}) is True
    assert srv._command_ticks_buffs("bank", {"action": "balance"}) is False
    assert srv._command_ticks_buffs("bank", {"action": "deposit"}) is True
    assert srv._command_ticks_buffs("craft", {"action": "status"}) is False
    assert srv._command_ticks_buffs("guild", {"action": "vault"}) is False
    assert (
        srv._command_ticks_buffs("guild", {"action": "vault", "op": "deposit"}) is True
    )
    # Read-only subcommands never spend a crafted buff (#1800).
    assert srv._command_ticks_buffs("arena", {"action": "status"}) is False
    assert srv._command_ticks_buffs("arena", {"action": "ladder"}) is False
    assert srv._command_ticks_buffs("arena", {"action": "enter"}) is True
    assert srv._command_ticks_buffs("freight", {"action": "list"}) is False
    assert srv._command_ticks_buffs("freight", {"action": "quote"}) is False
    assert srv._command_ticks_buffs("freight", {"action": "post"}) is True
    assert srv._command_ticks_buffs("companion", {"action": "status"}) is False
    assert srv._command_ticks_buffs("companion", {"action": "adopt"}) is True
    print("COMMAND_DESCRIPTOR_POLICY_OK")

    assert srv.bad_string_arg("move", {"dir": 3}) == "dir"
    assert srv.bad_string_arg("move", {"dir": "north"}) is None
    assert srv.bad_string_arg("take", {"item": "gold", "amount": 5}) is None
    print("COMMAND_DESCRIPTOR_ARGS_OK")

    class Watching:
        arena_spectating = True

    assert srv.arena_watch_blocks(Watching(), "arena") is False
    assert srv.arena_watch_blocks(Watching(), "help") is False
    assert srv.arena_watch_blocks(Watching(), "move") is True
    print("COMMAND_DESCRIPTOR_WATCH_OK")


if __name__ == "__main__":
    main()

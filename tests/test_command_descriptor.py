"""One command descriptor: every command keeps its port identity.

Run from the repo root:  python tests/test_command_descriptor.py

The six tables the descriptor replaced each held one attribute of the same
command. These checks drive it the way dispatch does: registry key to row,
row to port handler, and the policy helpers that read it.
"""

import asyncio
import json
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
    for name, msg in (
        ("arena", {"action": "status"}),
        ("arena", {"action": "ladder"}),
        ("freight", {}),
        ("freight", {"action": "list"}),
        ("freight", {"action": "quote"}),
        ("freight", {"action": "status"}),
        # An empty action falls back to list in the handler.
        ("freight", {"action": "", "sub": "post"}),
        ("companion", {}),
        ("companion", {"action": "status"}),
        ("companion", {"action": "script", "sub": "show"}),
    ):
        assert srv._command_ticks_buffs(name, msg) is False, (name, msg)
    for name, msg in (
        ("arena", {"action": "enter"}),
        ("arena", {"action": "watch"}),
        ("arena", {"action": "unwatch"}),
        ("freight", {"action": "post"}),
        ("freight", {"action": "claim"}),
        ("freight", {"action": "deliver"}),
        ("companion", {"action": "adopt"}),
        ("companion", {"action": "breed_accept"}),
        ("companion", {"action": "script", "sub": "set"}),
        ("companion", {"action": "script", "sub": "clear"}),
    ):
        assert srv._command_ticks_buffs(name, msg) is True, (name, msg)
    print("COMMAND_DESCRIPTOR_POLICY_OK")

    assert srv.bad_string_arg("move", {"dir": 3}) == "dir"
    assert srv.bad_string_arg("move", {"dir": "north"}) is None
    assert srv.bad_string_arg("take", {"item": "gold", "amount": 5}) is None
    # #2026: item commands declare their item argument.
    for name in ("buy", "drop"):
        assert srv.COMMANDS[name].string_args == ("item",), name
        assert srv.bad_string_arg(name, {"item": 5}) == "item", name
    assert srv.bad_string_arg("commission_post", {"target": 5}) == "target"
    print("COMMAND_DESCRIPTOR_ARGS_OK")

    # The gap showed as the generic dispatch failure, not a clean refusal.
    buyer = srv.Player(
        ws=None, id=97001, name="DescriptorBuyer", logged_in=True, room="market"
    )
    srv.players[buyer.id] = buyer
    srv.add_member(buyer)
    try:
        asyncio.run(srv.GamePort(buyer).dispatch("buy", {"item": 5}))
        replies = [json.loads(row) for row in buyer.outbound]
    finally:
        srv.remove_member(buyer)
        srv.players.pop(buyer.id, None)
    assert any(
        "'item' must be a string" in row.get("text", "") for row in replies
    ), replies
    assert not any(
        "failed on that input" in row.get("text", "") for row in replies
    ), replies
    print("COMMAND_DESCRIPTOR_DISPATCH_OK")

    class Watching:
        arena_spectating = True

    assert srv.arena_watch_blocks(Watching(), "arena") is False
    assert srv.arena_watch_blocks(Watching(), "help") is False
    assert srv.arena_watch_blocks(Watching(), "move") is True
    print("COMMAND_DESCRIPTOR_WATCH_OK")


if __name__ == "__main__":
    main()

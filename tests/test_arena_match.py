"""Arena match core (#652): queue, pair, fight, tear down.

Run from the repo root:  python tests/test_arena_match.py

The phase's acceptance is a 2v2 that runs start to finish with real clients,
and a match that moves no value: no loot, no gold, no gear, no death log, no
civ/wild counter. These cases drive the real handlers, not a mock match, so a
regression in dispatch or in the room view shows up here.
"""

import asyncio
import copy
import dataclasses
import json
import os
import sys
import time

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)
import server as srv


class FakeWS:
    remote_address = ("127.0.0.1", 1234)


async def main():
    inbox = {}

    async def fake_send(player, payload):
        inbox.setdefault(player.name, []).append(payload)

    async def yielding_send(player, payload):
        # An await point, so two attacks can interleave like the live loop.
        await asyncio.sleep(0)
        await fake_send(player, payload)

    saved_send = srv.send
    srv.send = fake_send

    def mkplayer(name, pid, room="town_square", hp=20, max_hp=20, attack=6):
        player = srv.Player(ws=FakeWS(), id=pid, name=name, logged_in=True)
        player.hp, player.max_hp, player.room = hp, max_hp, room
        player.base_attack = attack
        srv.players[pid] = player
        srv.add_member(player)
        return player

    def teardown(players_list):
        for player in players_list:
            srv.remove_member(player)
            srv.players.pop(player.id, None)
            srv.SCORES.pop(player.name.lower(), None)
            srv.name_owners.pop(player.name.lower(), None)
            srv.LAST_HIT.pop(player.id, None)

    def frames(name, kind):
        return [f for f in inbox.get(name, []) if f.get("type") == kind]

    def text_of(name):
        return [f.get("text", "") for f in inbox.get(name, [])]

    saved_matches = dict(srv.ARENA_MATCHES)
    saved_queues = {k: list(v) for k, v in srv.ARENA_QUEUES.items()}
    scores_before = copy.deepcopy(dict(srv.SCORES))
    deaths_before = len(srv.DEATH_LOG)
    try:
        # --- Queue and pairing -------------------------------------------
        one = mkplayer("ArenaOne", 62001)
        two = mkplayer("ArenaTwo", 62002)
        await srv.cmd_arena(one, {"action": "enter", "mode": "2v2"})
        assert srv.arena_queued_size(one) == 2
        assert not srv.match_for_player(one)
        await srv.cmd_arena(two, {"action": "enter", "mode": "2v2"})
        assert srv.arena_queued_size(two) == 2
        # A stale entry never holds a slot: an offline session is pruned.
        ghost = mkplayer("ArenaGhost", 62003)
        await srv.cmd_arena(ghost, {"action": "enter", "mode": "1v1"})
        ghost.logged_in = False
        three = mkplayer("ArenaThree", 62004)
        four = mkplayer("ArenaFour", 62005)
        await srv.cmd_arena(three, {"action": "enter", "mode": "2v2"})
        await srv.cmd_arena(four, {"action": "enter", "mode": "2v2"})
        assert len(srv.ARENA_MATCHES) == 1, srv.ARENA_MATCHES
        match = next(iter(srv.ARENA_MATCHES.values()))
        assert match.team_size == 2 and len(match.players) == 4
        assert not srv.ARENA_QUEUES[2]
        fighters = [one, two, three, four]
        assert all(
            p.arena_match == match.id and p.room == match.room_id for p in fighters
        )
        assert match.room_id not in srv.ROOMS
        print("PAIRING_OK")

        # Opponents share the room but are not allies (#2279).
        assert (
            one.attack == one.base_attack + srv.ALLY_ATTACK_BONUS_PER_PLAYER
        ), one.attack

        # --- The room view knows what it is ------------------------------
        view = srv.room_view(match.room_id)
        assert view["type"] == "room" and view["id"] == match.room_id
        assert view["arena"]["match_id"] == match.id
        assert sorted(view["arena"]["teams"]["team1"]) == ["ArenaOne", "ArenaTwo"]
        assert sorted(view["arena"]["teams"]["team2"]) == ["ArenaFour", "ArenaThree"]
        assert not view["exits"] and not view["npcs"] and view["gold"] == 0
        # Instanced rooms are invisible to the world and the ML action space.
        assert match.room_id not in srv.world_snapshot()["rooms"]
        # Walking out is refused; leaving is the forfeit path.
        await srv.cmd_move(one, {"dir": "north"})
        assert "arena leave" in text_of("ArenaOne")[-1]
        one.hp = 1
        await srv.cmd_flee(one, {})
        assert "no way out" in text_of("ArenaOne")[-1].lower()
        one.hp = one.max_hp
        print("ARENA_ROOM_OK")

        # --- A round: player-versus-player, no world side effects ---------
        await srv._arena_begin_round(match)
        assert match.round == 1 and match.state == "fighting"
        assert match.team_of(one.id) == 1 and match.team_of(three.id) == 2
        # Exercise the real WebSocket dispatcher: companion adoption and
        # equipment changes submitted during a match must be rejected.
        assert srv.COMMANDS["companion"].arena_blocked
        assert srv.COMMANDS["equip"].arena_blocked
        handler_calls = []
        saved_companion_spec = srv.COMMANDS["companion"]
        saved_arena_disconnect = srv.arena_on_disconnect
        companion_key = "arenadispatchguard"
        companion_store_before = copy.deepcopy(srv.COMPANION_PLAYERS.get(companion_key))
        acquisition_stats_before = copy.deepcopy(srv.ACQUISITION_STATS)

        async def companion_spy(player, msg):
            handler_calls.append((player, msg))

        class ArenaCommandWS(FakeWS):
            def __aiter__(self):
                async def messages():
                    player = next(p for p in srv.players.values() if p.ws is self)
                    player.name = "ArenaDispatchGuard"
                    player.logged_in = True
                    player.arena_match = match.id
                    player.gold = 123
                    player.inventory = [
                        "rusty_sword",
                        "reinforced_leather",
                        "old_shield",
                    ]
                    player.equipped = None
                    player.armor = None
                    player.offhand = None
                    srv.COMPANION_PLAYERS[companion_key] = {
                        "companions": [],
                        "active": 0,
                        "updated_at": time.time(),
                    }
                    companion_store_expected = copy.deepcopy(
                        srv.COMPANION_PLAYERS[companion_key]
                    )
                    yield json.dumps(
                        {
                            "cmd": "companion",
                            "action": "adopt",
                            "species": "wolf",
                        }
                    )
                    # The dispatcher has resumed the iterator only after it
                    # has either invoked the handler or rejected the command.
                    assert not handler_calls
                    assert player.gold == 123
                    assert (
                        srv.COMPANION_PLAYERS[companion_key] == companion_store_expected
                    )
                    assert srv.ACQUISITION_STATS == acquisition_stats_before

                    # Fighters cannot swap weapon, armor or offhand mid-match.
                    for item in ("rusty sword", "reinforced leather", "old shield"):
                        yield json.dumps({"cmd": "equip", "item": item})
                        assert (
                            player.equipped,
                            player.armor,
                            player.offhand,
                        ) == (None, None, None)
                        assert (
                            "You cannot 'equip' during a match."
                            in text_of("ArenaDispatchGuard")[-1]
                        )

                return messages()

        srv.COMMANDS["companion"] = dataclasses.replace(
            saved_companion_spec, game=companion_spy
        )

        async def no_arena_cleanup(player):
            return None

        srv.arena_on_disconnect = no_arena_cleanup
        try:
            await srv.handle_connection(ArenaCommandWS())
            assert not handler_calls
        finally:
            srv.COMMANDS["companion"] = saved_companion_spec
            srv.arena_on_disconnect = saved_arena_disconnect
            if companion_store_before is None:
                srv.COMPANION_PLAYERS.pop(companion_key, None)
            else:
                srv.COMPANION_PLAYERS[companion_key] = companion_store_before
        # Team-mates are not targets.
        await srv.cmd_attack(one, {"target": "ArenaTwo"})
        assert "team-mate" in text_of("ArenaOne")[-1]
        # Pin the damage roll high so a killing blow is more than 1 damage.
        real_randint = srv.random.randint

        def max_randint(a, b):
            return b

        three.hp = 1
        arena_mode = srv.select_mode("arena", {})
        one.mode = arena_mode
        srv.random.randint = max_randint
        try:
            await srv.cmd_attack(one, {"target": "ArenaThree"})
        finally:
            srv.random.randint = real_randint
        # A match kill credits the killer's mode ledger (#2377), and only the
        # mode's own ledger: the engine awarded nothing (#2456).
        arena_ledger = srv.mode_context(one, arena_mode).mode_state
        assert arena_ledger.get("kills") == 1, arena_ledger
        assert arena_ledger.get("arena_score") == arena_mode.kill_points, arena_ledger
        assert not arena_ledger.get("_engine"), arena_ledger
        one.mode = None
        one.mode_store.pop("arena", None)
        assert three.hp == 0, three.hp
        assert match.state == "pause" and match.scores[1] == 1
        round_line = f"ArenaThree is down. Score {match.scores[1]}-{match.scores[2]}."
        # One copy per fighter: the broadcast already reaches the room (#1704).
        assert text_of("ArenaOne").count(round_line) == 1, text_of("ArenaOne")
        assert text_of("ArenaThree").count(round_line) == 1, text_of("ArenaThree")
        # A killing blow never puts a negative HP on the wire (#1701).
        assert all(f["hp"] >= 0 for f in frames("ArenaThree", "stats")), frames(
            "ArenaThree", "stats"
        )
        assert len(srv.DEATH_LOG) == deaths_before
        for fighter in fighters:
            assert fighter.room == match.room_id
            assert srv.SCORES.get(fighter.name.lower(), {}).get("civ_deaths", 0) == 0
        print("PVP_ROUND_OK")

        # --- Round two, then the match ends and everyone goes home ---------
        match.timer = time.time() - 1
        await srv._arena_tick_match(match, time.time())
        assert (match.state, match.round) == ("fighting", 2), (match.state, match.round)
        assert all(p.hp == p.max_hp for p in fighters)
        # The round owns HP: world regen must not heal a fighter (#1699).
        one.hp = 5
        one.last_regen_ts = 0
        one.last_damage_ts = 0
        await srv.regen_players(time.time() + 100)
        assert one.hp == 5, one.hp
        three.hp = 1
        # Two attackers reach one death at once: it must pay one kill and one
        # round point (#2455). The yielding send is what lets them interleave.
        for fighter in (one, two):
            fighter.mode = arena_mode
        srv.random.randint = max_randint
        srv.send = yielding_send
        try:
            await asyncio.gather(
                srv.cmd_attack(one, {"target": "ArenaThree"}),
                srv.cmd_attack(two, {"target": "ArenaThree"}),
            )
        finally:
            srv.random.randint = real_randint
            srv.send = fake_send
        ledgers = [srv.mode_context(p, arena_mode).mode_state for p in (one, two)]
        for fighter in (one, two):
            fighter.mode = None
            fighter.mode_store.pop("arena", None)
        assert sum(row.get("kills", 0) for row in ledgers) == 1, ledgers
        assert all(not row.get("_engine") for row in ledgers), ledgers
        assert match.scores[1] == 2, match.scores
        match.timer = time.time() - 1
        await srv._arena_tick_match(match, time.time())
        assert match.id not in srv.ARENA_MATCHES
        end_line = "The match is over. Team 1 wins 2-0."
        for fighter in fighters:
            # One copy per fighter, not the broadcast plus an echo (#1704).
            assert text_of(fighter.name).count(end_line) == 1, (
                fighter.name,
                text_of(fighter.name),
            )
            assert fighter.arena_match == 0 and fighter.room == "town_square"
            assert fighter.hp == 20
        gold_before = 0
        assert all(p.gold == gold_before for p in fighters)
        assert not srv.room_items.get(match.room_id)
        assert not srv.room_gold.get(match.room_id)
        assert len(srv.DEATH_LOG) == deaths_before
        print("MATCH_TEARDOWN_OK")

        # An open-world kill by an arena-mode player records the engine's real
        # award in _engine, while the mode keeps its own ledger (#2456).
        one.mode = arena_mode
        try:
            srv.mode_award_kill(one, "Open World Rat", 3.0, 7.0)
        finally:
            one.mode = None
        ledger = srv.mode_context(one, arena_mode).mode_state
        assert ledger.get("_engine") == {"points": 3.0, "xp": 7.0}, ledger
        assert ledger.get("arena_score") == arena_mode.kill_points, ledger
        one.mode_store.pop("arena", None)

        # --- Disconnect forfeits and frees the others ---------------------
        one.room, two.room = "town_square", "town_square"
        three.room, four.room = "town_square", "town_square"
        for player in fighters:
            await srv.cmd_arena(player, {"action": "enter", "mode": "2v2"})
        match = next(iter(srv.ARENA_MATCHES.values()))
        # Forced race: the non-lethal blow resumes first, so only the lethal
        # blow may credit the kill (#2455).
        await srv._arena_begin_round(match)
        real_end = srv._arena_end_round

        async def no_end(_match, _winner, _reason):
            return

        srv._arena_end_round = no_end
        one.base_attack, two.base_attack = 1, 1000
        three.hp = 100
        for fighter in (one, two):
            fighter.mode = arena_mode
        srv.random.randint = max_randint
        srv.send = yielding_send
        try:
            await asyncio.gather(
                srv.cmd_attack(one, {"target": "ArenaThree"}),
                srv.cmd_attack(two, {"target": "ArenaThree"}),
            )
        finally:
            srv.random.randint = real_randint
            srv.send = fake_send
            srv._arena_end_round = real_end
            one.base_attack = two.base_attack = 6
        ledgers = [srv.mode_context(p, arena_mode).mode_state for p in (one, two)]
        for fighter in (one, two):
            fighter.mode = None
            fighter.mode_store.pop("arena", None)
        assert ledgers[1].get("kills") == 1, ledgers
        assert not ledgers[0].get("kills"), ledgers
        await srv.arena_on_disconnect(one)
        assert match.id not in srv.ARENA_MATCHES
        assert one.arena_match == 0
        for player in (two, three, four):
            assert player.arena_match == 0 and player.room == "town_square"
        # A queued session leaves no entry behind.
        two.logged_in = False
        await srv.cmd_arena(three, {"action": "enter", "mode": "1v1"})
        await srv.arena_on_disconnect(three)
        assert not srv.ARENA_QUEUES[1]
        two.logged_in = True
        print("DISCONNECT_FORFEIT_OK")

        # --- Leaving forfeits; an idle round times out -------------------
        await srv.cmd_arena(three, {"action": "enter", "mode": "1v1"})
        await srv.cmd_arena(four, {"action": "enter", "mode": "1v1"})
        match = next(iter(srv.ARENA_MATCHES.values()))
        # A 1-0 lead is not a decided match: the leaver must lose (#1700).
        match.scores[1] = 1
        await srv.cmd_arena(three, {"action": "leave"})
        assert match.id not in srv.ARENA_MATCHES
        assert four.arena_match == 0 and four.room == "town_square"
        assert any("leaves the arena" in t for t in text_of("ArenaFour"))
        rated = srv.ARENA_HISTORY[-1]
        assert rated["winner"] == 2, rated
        assert rated["deltas"]["ArenaThree"] < 0 < rated["deltas"]["ArenaFour"], rated
        assert any("Team 2 wins 1-0" in t for t in text_of("ArenaFour")), text_of(
            "ArenaFour"
        )
        await srv.cmd_arena(three, {"action": "enter", "mode": "1v1"})
        await srv.cmd_arena(four, {"action": "enter", "mode": "1v1"})
        match = next(iter(srv.ARENA_MATCHES.values()))
        match.state = "fighting"
        four.hp = 5
        match.timer = time.time() - 1
        await srv._arena_tick_match(match, time.time())
        assert match.state == "pause" and match.scores[1] == 1
        match.timer = time.time() - 1
        await srv._arena_tick_match(match, time.time())
        assert match.state == "fighting", match.state
        print("LEAVE_AND_TIMEOUT_OK")

        # --- Outside a match, a player is not a target -------------------
        await srv.cmd_arena(three, {"action": "leave"})
        assert not srv.ARENA_MATCHES
        inbox.clear()
        four.hp = four.max_hp = 20
        assert three.room == four.room == "town_square"
        await srv.cmd_attack(three, {"target": "ArenaFour"})
        assert four.hp == 20
        assert "No 'ArenaFour' here to attack." in text_of("ArenaThree")[-1]
        assert srv.COMMANDS["gather"].arena_blocked
        assert srv.COMMANDS["companion"].arena_blocked
        assert srv.COMMANDS["equip"].arena_blocked
        assert not srv.COMMANDS["attack"].arena_blocked
        print("NO_WORLD_PVP_OK")

        # --- The one command index actually names the arena --------------
        await srv.cmd_help(three, {})
        help_text = frames("ArenaThree", "help")[-1]["text"]
        assert "arena [enter|leave|status|ladder|watch|unwatch]" in help_text, help_text
        print("HELP_OK")

        print("ARENA_MATCH_OK")
    finally:
        srv.send = saved_send
        srv.ARENA_MATCHES.clear()
        srv.ARENA_MATCHES.update(saved_matches)
        for size, entries in saved_queues.items():
            srv.ARENA_QUEUES[size][:0] = entries
        # Remove only what this test created. A local scores.json can already
        # hold arena-named rows (the gate and ml/arena_probe.py write
        # Arena<seed><stamp> fighters), and deleting them by prefix would be
        # data loss the assertion below could then no longer see.
        for name in [n for n in srv.SCORES if n not in scores_before]:
            srv.SCORES.pop(name, None)
        # Every row that existed before the test must still be there, unchanged:
        # a match that moved gold, items, XP or a death counter on any of them
        # shows up here, and so does a cleanup that removed one.
        assert srv.SCORES == scores_before, {
            name: (scores_before.get(name), srv.SCORES.get(name))
            for name in set(srv.SCORES) | set(scores_before)
            if srv.SCORES.get(name) != scores_before.get(name)
        }


asyncio.run(main())

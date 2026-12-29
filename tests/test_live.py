"""Live end-to-end protocol test (needs a live server).

Prerequisites: fresh `scores.json` (`{"version": 1, "scores": {}}`), server started with
`TEXTMMO_GM_SEED=700`, then run from the repo root:
    python tests/test_live.py
Covers: GM-seeded treasury math, gear-up, graveyard + instanced dungeon
entry, sealed-floor rules, floor-1 retreat, market trade + tax, GM spends,
party invite/accept/shared dungeon, and the dashboard snapshot.

Note: the raw protocol requires FULL direction names (north/south/...,
up/down/enter) -- shorthand like `w` is rejected by the server.
"""

import asyncio
import json
import os
import re
import time

import websockets

# Ports are overridable so the same live protocol test can run on this
# seat's allowed :8770+ range (CI keeps the default 8765/8766/8767).
GAME_PORT = int(os.environ.get("TEXTMMO_TEST_PORT", "8765"))
HTTP_PORT = int(os.environ.get("TEXTMMO_TEST_HTTP_PORT", "8766"))
GM_PORT = int(os.environ.get("TEXTMMO_TEST_GM_PORT", "8767"))
URI = f"ws://127.0.0.1:{GAME_PORT}"
GM_URI = f"ws://127.0.0.1:{GM_PORT}"


async def recv(ws, timeout=3.0, want_type=None):
    deadline = time.time() + timeout
    out = []
    while time.time() < deadline:
        try:
            msg = json.loads(
                await asyncio.wait_for(ws.recv(), max(0.05, deadline - time.time()))
            )
        except TimeoutError:
            break
        out.append(msg)
        if want_type and msg.get("type") == want_type:
            return msg
    return out if not want_type else None


async def send(ws, obj):
    await ws.send(json.dumps(obj))


async def drain(ws, timeout=1.0):
    msgs = []
    while True:
        m = await recv(ws, timeout=0.1)
        if not m:
            break
        msgs.extend(m if isinstance(m, list) else [m])
    return msgs


async def wait_room(ws, timeout=5.0):
    r = await recv(ws, want_type="room", timeout=timeout)
    if r is not None:
        return r
    await drain(ws, 1.0)
    return None


async def move_for_room(ws, dir, timeout=5.0, retries=2):
    """Move, then wait for the room event; re-sync with `look` on timeout.

    CI runners can stall a broadcast past a single window, so a missing
    room is re-requested instead of failing outright. Returns None only
    when the server stays silent through every attempt."""
    await send(ws, {"cmd": "move", "dir": dir})
    for _ in range(retries + 1):
        room = await recv(ws, want_type="room", timeout=timeout)
        if room is not None:
            return room
        await send(ws, {"cmd": "look"})
    return None


async def fight_until_room(ws, target_room, dir_to_target, max_rounds=40):
    """Navigate to a room, attacking hostile NPCs (wolf/ghost/rat) that block
    the way. Dies are OK: death respawns you in town_square and this loops."""
    for _ in range(max_rounds):
        await send(ws, {"cmd": "look"})
        room = await wait_room(ws)
        if room is None:
            continue
        print(f"  [{target_room}] at {room['id']} npcs={room.get('npcs')}")
        if room["id"] == target_room:
            return room
        for npc in list(room.get("npcs", [])):
            for _ in range(20):
                await send(ws, {"cmd": "attack", "target": npc})
                await drain(ws, 0.3)
                await send(ws, {"cmd": "look"})
                r2 = await wait_room(ws)
                if r2 is None:
                    break
                room = r2
                if npc not in room.get("npcs", []):
                    break
            if room["id"] == target_room:
                return room
            if any("healing" in i.lower() for i in room.get("items", [])):
                await send(ws, {"cmd": "take", "item": "healing"})
                await drain(ws, 0.5)
        await send(ws, {"cmd": "move", "dir": dir_to_target})
        moved = await drain(ws, 1.0)
        for m in moved[:6]:
            print(
                f"    move-> {m.get('type')} {str(m.get('text', m.get('id', '')))[:50]}"
            )
        await drain(ws, 0.3)
    raise RuntimeError(f"Could not reach {target_room}")


async def recv_one(ws, timeout):
    """First message only, so a queued backlog is consumed in order."""
    try:
        raw = await asyncio.wait_for(ws.recv(), timeout)
    except TimeoutError:
        return None
    return json.loads(raw)


async def enter_dungeon_floor(ws, floor=1, budget=30.0, poll=5.0, reroutes=2):
    """Move 'enter' and wait for the settled dungeon floor view.

    Entering the archway races a stale pre-entry (graveyard) room view
    against the new floor view under CI load: combat ticks can queue
    several graveyard broadcasts before the move is processed, so a fixed
    attempt count can spend every read on that backlog and report a false
    failure. Drain the pre-entry backlog, then settle on a wall-clock
    budget while reading one message at a time, so a queued dungeon view
    is returned as soon as it arrives. A refusal (re-entry delay or a
    crowded floor) fails immediately with the server's text, which
    distinguishes a slow server from a rejected entry.

    A death while walking to or waiting at the entrance respawns in Town
    Square, where 'enter' is not an exit, so settling there can only burn
    the budget (#541). A room view that is neither the entrance nor a
    dungeon means the player was moved by death: walk back and re-issue
    the entry. The corpse run is excluded from the settle budget, since
    it is movement rather than the server stalling."""
    await drain(ws, 0.3)
    deadline = time.time() + budget
    last = None
    for _ in range(reroutes + 1):
        await send(ws, {"cmd": "move", "dir": "enter"})
        moved_away = False
        while time.time() < deadline:
            msg = await recv_one(ws, min(poll, max(0.05, deadline - time.time())))
            if msg is None:
                await send(ws, {"cmd": "look"})
                continue
            if msg.get("type") == "error":
                text = str(msg.get("text", ""))
                if "archway rejects" in text or "too crowded" in text:
                    raise RuntimeError(f"dungeon entry rejected: {text}")
                continue
            if msg.get("type") != "room":
                continue
            last = {
                "is_dungeon": msg.get("is_dungeon"),
                "dungeon_floor": msg.get("dungeon_floor"),
                "room_id": msg.get("id"),
            }
            if msg.get("is_dungeon") and msg.get("dungeon_floor") == floor:
                return msg
            if not msg.get("is_dungeon") and msg.get("id") != "graveyard":
                moved_away = True
                break
        if not moved_away:
            break
        started = time.time()
        await fight_until_room(ws, "graveyard", "south")
        deadline += time.time() - started
        await drain(ws, 0.3)
    raise RuntimeError(
        f"dungeon entry never settled on floor {floor} "
        f"within {budget:.0f}s (last room seen: {last})"
    )


async def wait_party(ws, size=2, attempts=6, timeout=5.0):
    """Poll party_info until the roster settles at `size` members.

    A's party_info races B's accept across two connections (no ordering
    guarantee), so the first party event can still show a one-member
    roster. Re-request party_info until the members settle instead of
    taking the first event blindly (no blind sleep retries)."""
    ev = None
    for _ in range(attempts):
        await send(ws, {"cmd": "party_info"})
        ev = await recv(ws, want_type="party", timeout=timeout)
        if ev is not None and len(ev.get("members", [])) >= size:
            return ev
    return ev


def open_guild_escrow():
    """Treasury gold currently earmarked by open standing bounties.

    The standing-bounty tick earmarks treasury escrow at post time (refunded
    on expiry), so exact-treasury asserts must subtract it, read at assert
    time (posting/expiry churn with world state). For open bounties escrow
    == reward_gold (only fills/expiry ever move it). Synchronous HTTP read of
    the dashboard snapshot, refreshed once a second."""
    import urllib.request

    with urllib.request.urlopen(
        f"http://127.0.0.1:{HTTP_PORT}/api/state", timeout=3
    ) as r:
        state = json.loads(r.read())
    return sum(
        c.get("reward_gold", 0)
        for c in state["commissions"]
        if c.get("status") == "open" and c.get("poster") == "Adventurers Guild"
    )


async def escrow_bracket(action):
    """Sample escrow on both sides of an action; the reply may reflect either.

    A standing-bounty tick can post or refund a bounty while the action runs,
    so no single HTTP snapshot is guaranteed to match the server's reply.
    """
    before = await asyncio.to_thread(open_guild_escrow)
    result = await action()
    return result, {before, await asyncio.to_thread(open_guild_escrow)}


def has_treasury(msgs, base, escrows, heal_tax=0):
    expected = {round(base - heal_tax - e, 2) for e in escrows}
    for msg in msgs:
        found = re.search(r"Treasury now (\d+(?:\.\d+)?)", msg.get("text", ""))
        if found and round(float(found.group(1)), 2) in expected:
            return True
    return False


def config_editor_http_check():
    # ---- Config editor over HTTP (#63): the gates the unit suite cannot reach
    import urllib.error
    import urllib.request

    ROOT = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
    )
    CFG_PATHS = [
        os.path.join(ROOT, "server_config.json"),
        os.path.join(ROOT, "ml", "ml_config.json"),
    ]

    def cfg_blob(path):
        with open(path, "rb") as fh:
            return fh.read()

    ORIGINALS = [cfg_blob(p) for p in CFG_PATHS]

    def cfg_read(idx=0):
        with open(CFG_PATHS[idx], encoding="utf-8") as fh:
            return json.load(fh)

    def cfg_restore():
        for path, blob in zip(CFG_PATHS, ORIGINALS, strict=False):
            with open(path, "wb") as fh:
                fh.write(blob)

    def cfg_post(payload, ctype="application/json", origin=None, raw=None):
        data = raw if raw is not None else json.dumps(payload).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{HTTP_PORT}/api/config", data=data, method="POST"
        )
        if ctype is not None:
            req.add_header("Content-Type", ctype)
        if origin is not None:
            req.add_header("Origin", origin)
        try:
            with urllib.request.urlopen(req, timeout=5) as res:
                return res.status, json.loads(res.read().decode())
        except urllib.error.HTTPError as exc:
            text = exc.read().decode()
            try:
                return exc.code, json.loads(text)
            except ValueError:
                return exc.code, {"error": text[:60]}

    def cfg_get():
        with urllib.request.urlopen(
            f"http://127.0.0.1:{HTTP_PORT}/api/config", timeout=5
        ) as res:
            return json.loads(res.read().decode())

    try:
        # Reset then set again: dropping an override has to stay reversible.
        status, body = cfg_post({"file": "server", "edits": {"economy.TAX_RATE": None}})
        assert status == 200 and body["changed"] == ["economy.TAX_RATE"], body
        status, body = cfg_post(
            {"file": "server", "edits": {"economy.TAX_RATE": "0.2"}}
        )
        assert status == 200 and body["changed"] == ["economy.TAX_RATE"], body
        assert cfg_read()["economy"]["TAX_RATE"] == 0.2, cfg_read()["economy"]

        # An override must report the code default, not its own file value.
        fields = {
            f["key"]: f
            for s in cfg_get()["files"][0]["sections"]
            if s["name"] == "economy"
            for f in s["fields"]
        }
        assert fields["TAX_RATE"]["value"] == 0.2, fields["TAX_RATE"]
        assert (
            fields["TAX_RATE"]["default"] == 0.1
        ), f"default followed the file value: {fields['TAX_RATE']}"
        assert fields["TAX_RATE"]["present"] is True, fields["TAX_RATE"]

        # Origin still gates, and a loopback Origin is not refused.
        status, body = cfg_post(
            {"file": "server", "edits": {"economy.TAX_RATE": "0.2"}},
            origin="http://192.168.1.4:8766",
        )
        assert status == 403 and body["ok"] is False, (status, body)
        status, body = cfg_post(
            {"file": "server", "edits": {"economy.TAX_RATE": "0.2"}},
            origin=f"http://127.0.0.1:{HTTP_PORT}",
        )
        assert status == 200, (status, body)

        # Content-Type gate: a missing or simple type cannot slip a write past
        # Origin, which a browser omits on some same-origin paths.
        untouched = cfg_blob(CFG_PATHS[0])
        for bad in ("text/plain", "application/x-www-form-urlencoded", None):
            status, body = cfg_post(
                {"file": "server", "edits": {"economy.TAX_RATE": "0.9"}}, ctype=bad
            )
            assert status == 415 and body["ok"] is False, (bad, status, body)
            assert "application/json" in body["error"], body
        assert cfg_blob(CFG_PATHS[0]) == untouched, "a refused type wrote bytes"
        status, body = cfg_post(
            {"file": "server", "edits": {"economy.TAX_RATE": "0.2"}},
            ctype="application/json; charset=utf-8",
        )
        assert status == 200, (status, body)

        # Body shapes that are not an edit object.
        for payload, fragment in (
            (
                {"file": None, "edits": {"economy.TAX_RATE": "0.2"}},
                "unknown config file",
            ),
            ({"file": 7, "edits": {"economy.TAX_RATE": "0.2"}}, "unknown config file"),
            ({"file": [], "edits": {"economy.TAX_RATE": "0.2"}}, "unknown config file"),
            ({"file": "server", "edits": [1, 2]}, "non-empty object"),
            ({"file": "server", "edits": "economy.TAX_RATE=0.2"}, "non-empty object"),
            ({"file": "server", "edits": {}}, "edits must be a non-empty object"),
            ({"edits": {"economy.TAX_RATE": "0.2"}}, "unknown config file"),
        ):
            status, body = cfg_post(payload)
            assert status == 400 and fragment in body["error"], (payload, status, body)
        status, body = cfg_post(None, raw=b"[1,2]")
        assert status == 400 and "JSON object" in body["error"], (status, body)

        # Exponent notation is a number JSON accepts, so the list parser
        # must not reject it by looking for a decimal point.
        status, body = cfg_post(
            {
                "file": "ml",
                "edits": {"curriculum.CURRICULUM_THRESHOLDS": "[0, 5, 1e2, 1.5e3]"},
            }
        )
        assert status == 200 and body["ok"], body
        assert cfg_read(1)["curriculum"]["CURRICULUM_THRESHOLDS"] == [0, 5, 100, 1500]
        print("CONFIG_EDITOR_HTTP_OK")
    finally:
        cfg_restore()
    assert cfg_blob(CFG_PATHS[0]) == ORIGINALS[0], "config not restored"
    assert cfg_blob(CFG_PATHS[1]) == ORIGINALS[1], "ml config not restored"

    # A thread, not a bare call: these are blocking sockets and file
    # reads inside an async main().


async def main():
    A = await websockets.connect(URI)
    B = await websockets.connect(URI)
    # GM commands go through the dedicated loopback GM stream, never the game port
    GM = await websockets.connect(GM_URI)

    async def gm_send(cmd, **kwargs):
        await GM.send(json.dumps({"cmd": cmd, **kwargs}))
        return await recv(GM, timeout=5.0)

    heal_spent = []  # treasury tax paid by gm_heal_full calls below

    async def gm_heal_full(player_name):
        # Flake guard (#274): the graveyard hits idlers every ~3s, so heal
        # to full immediately before each dungeon entry. From full HP the
        # seconds before the enter are arithmetically unsurvivable-to-fail.
        # Either reply proves full HP afterwards (healed, or already full).
        # Heals spend treasury tax, so the cost is parsed out for the
        # treasury asserts downstream (accounting stays exact, not weakened).
        got = await gm_send("gm_heal", player=player_name)
        assert any(
            "healed" in m.get("text", "") or "full HP" in m.get("text", "") for m in got
        ), got
        for m in got:
            mt = re.search(r"\((\d+) tax spent\)", m.get("text", ""))
            if mt:
                heal_spent.append(int(mt.group(1)))

    # ---- A: login + seed gold via GM (loopback, treasury at TEXTMMO_GM_SEED=700)
    await send(A, {"cmd": "login", "name": "LiveA"})
    ent = {}
    for m in await recv(A, timeout=5.0):
        ent.setdefault(m["type"], m)
    assert ent.get("room", {}).get("id") == "town_square"
    assert ent.get("welcome", {}).get("protocol_version") == 2, ent.get("welcome")
    msgs, escrows = await escrow_bracket(
        lambda: gm_send("gm_reward", player="LiveA", gold=30)
    )
    assert has_treasury(msgs, 670.0, escrows), (
        f'{msgs} -- did you reset scores.json to {{"version": 1, "scores": {{}}}} '
        "and start the server "
        f"with TEXTMMO_GM_SEED=700 in this same shell session?"
    )
    print("LOGIN_GM_SEED_OK")

    # ---- A: buy a sword (attack 7) so fights are quick
    await send(A, {"cmd": "move", "dir": "west"})
    await wait_room(A)
    await send(A, {"cmd": "buy", "item": "rusty"})
    await drain(A, 0.8)
    await send(A, {"cmd": "equip", "item": "rusty"})
    await drain(A, 0.5)
    print("GEAR_UP_OK")

    # ---- A: grab the free shield from the shop for later market sale
    await send(A, {"cmd": "move", "dir": "east"})
    await wait_room(A)
    await send(A, {"cmd": "move", "dir": "east"})
    await wait_room(A)
    await send(A, {"cmd": "take", "item": "shield"})
    await drain(A, 1.0)
    await send(A, {"cmd": "move", "dir": "west"})
    await wait_room(A)

    # ---- A: reach graveyard (fight the wandering wolf if it shows again)
    await fight_until_room(A, "graveyard", "south")
    await send(A, {"cmd": "look"})
    room = await recv(A, want_type="room", timeout=5.0)
    assert room is not None and room["id"] == "graveyard"
    assert "enter" in room["exits"]
    print("GRAVEYARD_OK")
    await gm_heal_full("LiveA")

    # ---- A: enter dungeon (solo auto-party, floor 1)
    droom = await enter_dungeon_floor(A)
    assert (
        droom is not None
        and droom["is_dungeon"] is True
        and droom["dungeon_floor"] == 1
    ), droom
    assert set(droom["exits"]) == {"up"}
    assert droom["party_size"] >= 1
    print("DUNGEON_ENTER_OK")

    await send(A, {"cmd": "move", "dir": "down"})
    # First error only (no full-window drain): every idle second in the
    # dungeon is a combat round tanked without fighting back.
    err = await recv(A, want_type="error", timeout=5.0)
    assert err is not None and "sealed" in err.get("text", "").lower(), err
    print("SEALED_DOWN_BLOCKED")

    # Floor 1 retreat is allowed even while sealed. Resilient to dying
    # while idle: a death respawns in town_square, so re-sync with `look`
    # and, if respawned, walk back and re-enter before retrying.
    room = None
    for _ in range(4):
        await send(A, {"cmd": "look"})
        cur = await recv(A, want_type="room", timeout=5.0)
        if cur is None:
            continue
        if cur["id"] == "graveyard":
            room = cur
            break
        if cur.get("is_dungeon"):
            room = await move_for_room(A, "up")
            if room is not None and room["id"] == "graveyard":
                break
            continue  # died mid-retreat; loop re-syncs
        await fight_until_room(A, "graveyard", "south")
        await move_for_room(A, "enter")
    assert room is not None and room["id"] == "graveyard", room
    print("FLOOR1_RETREAT_OK")

    # ---- B: login + seed gold, gear up, meet A at graveyard
    await send(B, {"cmd": "login", "name": "LiveB"})
    await drain(B, 1.5)
    msgs, escrows = await escrow_bracket(
        lambda: gm_send("gm_reward", player="LiveB", gold=250)
    )
    # 670 (after A's gold) - 250, minus any gm_heal tax spent above (#285:
    # A may reach the graveyard hurt, so the pre-dungeon heal debits before
    # this reward lands. Accounting stays exact; only the escrow snapshot
    # straddling the command is allowed to differ by one bounty tick).
    assert has_treasury(msgs, 420.0, escrows, sum(heal_spent)), msgs
    await send(B, {"cmd": "move", "dir": "west"})
    await wait_room(B)
    await send(B, {"cmd": "buy", "item": "rusty"})
    await drain(B, 0.8)
    await send(B, {"cmd": "equip", "item": "rusty"})
    await drain(B, 0.5)
    await send(B, {"cmd": "move", "dir": "east"})
    await wait_room(B)
    await fight_until_room(B, "graveyard", "south")
    print("B_GRAVEYARD_OK")

    # ---- Market: A posts the shield from ANYWHERE, B buys (market works anywhere)
    await send(A, {"cmd": "market_post", "item": "shield", "price": 50})
    await drain(A, 1.0)
    await send(B, {"cmd": "market_buy"})
    got = await recv(B, timeout=5.0)
    assert any(
        m.get("type") == "message" and "You buy" in m.get("text", "") for m in got
    ), got

    async def list_market():
        await send(A, {"cmd": "market_list"})
        return await recv(A, want_type="market", timeout=5.0)

    ml, escrows = await escrow_bracket(list_market)
    assert ml is not None
    # 420 (after B's gold) + 5 (tax on 50 sale) = 425, minus any gm_heal
    # tax spent getting here (solo-enter heal above, if A arrived hurt).
    assert (
        ml["tax_treasury"] in {425.0 - sum(heal_spent) - e for e in escrows}
        and ml["tax_collected_lifetime"] == 5.0
    ), (ml["tax_treasury"], ml)
    assert len(ml["orders"]) == 0
    print("MARKET_TRADE_TAX_OK")

    # ---- GM spends tax treasury
    got = await gm_send("gm_boss", room="deep_forest", strength=1)
    assert any("spawned" in m.get("text", "") for m in got), got
    got, escrows = await escrow_bracket(
        lambda: gm_send("gm_buff", type="xp", minutes=1)
    )
    assert has_treasury(got, 275.0, escrows, sum(heal_spent)), got
    print("GM_SPEND_OK")

    # ---- Party: invite + accept in graveyard
    # Either character may have died (respawning in town_square) while
    # idling in the hostile graveyard during B's setup + market + GM steps,
    # so make sure both are healed and actually standing there before inviting.
    pi = None
    for _ in range(3):
        await gm_heal_full("LiveA")
        await gm_heal_full("LiveB")
        await fight_until_room(A, "graveyard", "south")
        await fight_until_room(B, "graveyard", "south")
        await send(A, {"cmd": "party_invite", "target": "LiveB"})
        await drain(A, 0.5)
        await send(B, {"cmd": "party_accept"})
        await drain(B, 0.5)
        pi = await wait_party(A, size=2, attempts=3, timeout=1.0)
        if pi is not None and len(pi.get("members", [])) == 2:
            break
    assert (
        pi is not None
        and len(pi.get("members", [])) == 2
        and pi.get("leader") == "LiveA"
    ), pi
    print("PARTY_OK")
    await gm_heal_full("LiveA")
    await gm_heal_full("LiveB")

    # party dungeon instance is shared
    da = await enter_dungeon_floor(A)
    assert da is not None and da["is_dungeon"] and da["dungeon_floor"] == 1
    assert da["party_size"] == 2, da
    print("PARTY_DUNGEON_SHARED")

    # ---- Abrupt disconnect cleans up: the same name can log back in
    # (regression: cleanup skipped on writer CancelledError leaked the
    # name lock, failing relogin with "already in use" forever)
    C = await websockets.connect(URI)
    await send(C, {"cmd": "login", "name": "RelogProbe", "token": "relog-probe-token"})
    got = await recv(C, timeout=5.0)
    assert any(m.get("type") == "welcome" for m in got), got
    await C.close()
    await asyncio.sleep(1.5)
    C2 = await websockets.connect(URI)
    await send(C2, {"cmd": "login", "name": "RelogProbe", "token": "relog-probe-token"})
    got2 = await recv(C2, timeout=5.0)
    assert any(m.get("type") == "welcome" for m in got2), got2
    print("RELOGIN_OK")
    await C2.close()

    # ---- Dashboard snapshot has the new sections
    import urllib.request

    def read_state():
        with urllib.request.urlopen(
            f"http://127.0.0.1:{HTTP_PORT}/api/state", timeout=3
        ) as res:
            return json.loads(res.read())

    def guild_escrow(snap):
        # Standing guild bounties earmark treasury escrow at post time
        # (refunded on expiry): subtract open Adventurers Guild escrow from
        # expected. For open bounties escrow == reward_gold (only fills or
        # expiry ever move it).
        return sum(
            c.get("reward_gold", 0)
            for c in snap["commissions"]
            if c.get("status") == "open" and c.get("poster") == "Adventurers Guild"
        )

    state = await asyncio.to_thread(read_state)
    assert isinstance(state["dungeons"], list) and len(state["dungeons"]) >= 1
    heal_sum = sum(heal_spent)
    open_escrow = guild_escrow(state)
    expected = 275.0 - heal_sum - open_escrow
    if state["market"]["treasury"] != expected:
        # The dashboard serves a cached snapshot, rebuilt about once a second
        # while polled and kept for two: a read can predate the last heal that
        # already spent treasury. Read once more past that window so treasury
        # and escrow come from a rebuild that saw every heal.
        await asyncio.sleep(2.1)
        state = await asyncio.to_thread(read_state)
        open_escrow = guild_escrow(state)
        expected = 275.0 - heal_sum - open_escrow
    assert state["market"]["treasury"] == expected, (
        f"treasury {state['market']['treasury']} != expected {expected} "
        f"(275.0 - heal_spent {heal_sum} {heal_spent} - open_escrow {open_escrow})"
    )
    assert state["market"]["collected_lifetime"] == 5.0, state["market"]
    assert "buffs" in state and "bosses" in state
    assert state["server"]["ws_port"] == GAME_PORT
    town = next(r for r in state["rooms"] if r["id"] == "town_square")
    assert {e["dir"] for e in town["exits"]} == {"north", "east", "south", "west"}
    assert any(e["to"] == "market" and e["to_name"] == "Market" for e in town["exits"])
    pl = {pp["name"]: pp for pp in state["players"]}
    assert pl["LiveA"]["level"] == 1
    assert any(b["name"].startswith("Elite") for b in state["bosses"]), state["bosses"]
    print("DASHBOARD_SNAPSHOT_OK")

    await asyncio.to_thread(config_editor_http_check)

    print("LIVE_ALL_OK")
    await GM.close()
    await A.close()
    await B.close()


asyncio.run(main())

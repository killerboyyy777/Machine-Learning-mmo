"""Security regressions (no live server needed).

Run from the repo root:  python tests/test_security.py

Pins the login name-takeover fix: a name that already served a starting
purse counts as an existing account and must not be re-claimed by a
login without a valid token. Also pins the login name-length / charset
bound so a tokenless login cannot mint unbounded SCORES keys pre-auth.
"""

import asyncio
import contextlib
import dataclasses
import io
import json
import os
import sys
import tempfile

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)
import server as srv

INBOX = []


async def fake_send(player, payload):
    INBOX.append(payload if isinstance(payload, dict) else json.loads(payload))


class FakeWS:
    remote_address = ("127.0.0.1", 1234)


def texts():
    return [m.get("text", "") for m in INBOX if isinstance(m, dict)]


def unplayer(p):
    srv.remove_member(p)
    srv.players.pop(p.id, None)


def drop_entry(name):
    srv.SCORES.pop(srv.name_key(name), None)
    srv.name_owners.pop(srv.name_key(name), None)


async def test_json_hardening():
    class HostileWS:
        remote_address = ("127.0.0.1", 1234)

        def __init__(self, payloads):
            self.payloads = payloads

        def __aiter__(self):
            async def frames():
                for raw in self.payloads:
                    yield raw

            return frames()

        async def send(self, payload):
            raise AssertionError("outbound writer must stay disabled")

    async def noop_writer(player):
        return None

    huge = b'{"cmd":"noop","n":' + b"9" * 5000 + b"}"
    deep = b'{"cmd":"noop","n":' + b"[" * 100 + b"0" + b"]" * 100 + b"}"
    deeper = b'{"cmd":"noop","n":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}"
    hostile = [
        huge,
        deep,
        deeper,
        b'{"cmd":"noop","n":NaN}',
        b'{"cmd":"noop","n":Infinity}',
        b'{"cmd":"noop","n":-Infinity}',
        b'{"cmd":"noop","n":1e9999}',
    ]
    payloads = hostile + [b'{"cmd":"noop"}']
    ws = HostileWS(payloads)
    real_writer = srv._outbound_writer
    INBOX.clear()
    output = io.StringIO()
    try:
        srv._outbound_writer = noop_writer
        with contextlib.redirect_stdout(output):
            await srv.handle_connection(ws)
    except Exception as exc:
        raise AssertionError(f"hostile JSON escaped: {exc!r}") from exc
    finally:
        srv._outbound_writer = real_writer
    messages = list(INBOX)
    assert len(messages) == len(payloads), messages
    for raw, msg in zip(hostile, messages, strict=False):
        assert msg.get("type") == "error" and msg.get("text") == "invalid JSON", (
            raw[:60],
            msg,
        )
    assert messages[-1].get("text") == "You must 'login' first.", messages[-1]
    assert "Traceback" not in output.getvalue(), output.getvalue()


async def test_non_string_args():
    class ArgWS:
        remote_address = ("127.0.0.1", 1234)

        def __init__(self, payloads):
            self.payloads = payloads

        def __aiter__(self):
            async def frames():
                for raw in self.payloads:
                    yield raw

            return frames()

        async def send(self, payload):
            raise AssertionError("outbound writer must stay disabled")

    async def noop_writer(player):
        return None

    fields = {
        "move": "dir",
        "attack": "target",
        "take": "item",
        "equip": "item",
        "use": "item",
        "sell": "item",
        "market_post": "item",
        "party_invite": "target",
        "craft": "recipe",
    }
    numeric = [
        {"cmd": "take", "item": "gold", "amount": 5},
        {"cmd": "market_post", "item": "sword", "price": 99},
    ]
    payloads = (
        [b'{"cmd":"login","name":"ArgTypeBot"}']
        + [
            json.dumps({"cmd": cmd, field: 123}).encode()
            for cmd, field in fields.items()
        ]
        + [json.dumps(msg).encode() for msg in numeric]
    )
    calls = []

    async def spy(player, msg):
        calls.append(msg["cmd"])

    real_writer = srv._outbound_writer
    real_handlers = {cmd: srv.COMMANDS[cmd] for cmd in fields}
    for cmd in fields:
        srv.COMMANDS[cmd] = dataclasses.replace(srv.COMMANDS[cmd], game=spy)
    INBOX.clear()
    drop_entry("ArgTypeBot")
    try:
        srv._outbound_writer = noop_writer
        with contextlib.redirect_stdout(io.StringIO()):
            await srv.handle_connection(ArgWS(payloads))
    finally:
        srv._outbound_writer = real_writer
        for cmd, spec in real_handlers.items():
            srv.COMMANDS[cmd] = spec
        drop_entry("ArgTypeBot")
    replies = [m.get("text", "") for m in INBOX if isinstance(m, dict)]
    assert sum("must be a string" in text for text in replies) == len(fields), replies
    assert calls == [msg["cmd"] for msg in numeric], calls


async def main():
    real_send = srv.send
    srv.send = fake_send
    try:
        # --- 1. claimed name cannot be taken over without a token -----------
        # Owner claimed the name with a token, served the starting purse, then
        # went away. Attacker relogs with the same name and no token: the login
        # must be rejected, not treated as unowned.
        victim = srv.Player(ws=FakeWS(), id=92001, name="", logged_in=False)
        await srv.cmd_login(
            victim, {"name": "TakeoverVictim", "token": "owner-secret-012345"}
        )
        assert (
            srv.get_score_entry("TakeoverVictim").get("starting_purse_claimed") is True
        )
        assert victim.gold == srv.STARTING_GOLD
        srv.remove_member(victim)
        srv.players.pop(92001, None)
        srv.name_owners.pop("takeovervictim", None)

        attacker = srv.Player(ws=FakeWS(), id=92002, name="", logged_in=False)
        INBOX.clear()
        await srv.cmd_login(attacker, {"name": "TakeoverVictim"})
        assert not attacker.logged_in, attacker.logged_in
        assert any(m.get("type") == "error" for m in INBOX), INBOX
        assert "protected by a token" in texts()[-1], texts()
        unplayer(attacker)
        drop_entry("TakeoverVictim")

        # --- 1b. an unproved server-issued token is reclaimable (#1687) -----
        # The welcome may never reach the client, so the issued token is only
        # pending until a login proves it. A tokenless relogin replaces it;
        # once a client proves one, the name is protected again.
        lost = srv.Player(ws=FakeWS(), id=92101, name="", logged_in=False)
        await srv.cmd_login(lost, {"name": "WelcomeLost"})
        lost_entry = srv.get_score_entry("WelcomeLost")
        assert lost_entry.get("auth_token_unconfirmed") is True, lost_entry
        unplayer(lost)
        srv.name_owners.pop("welcomelost", None)

        INBOX.clear()
        retry = srv.Player(ws=FakeWS(), id=92102, name="", logged_in=False)
        await srv.cmd_login(retry, {"name": "WelcomeLost"})
        assert retry.logged_in, "an unproved token must not lock the account"
        fresh = next(m for m in INBOX if m.get("type") == "welcome").get("auth_token")
        assert fresh, INBOX
        unplayer(retry)
        srv.name_owners.pop("welcomelost", None)

        prove = srv.Player(ws=FakeWS(), id=92103, name="", logged_in=False)
        await srv.cmd_login(prove, {"name": "WelcomeLost", "token": fresh})
        assert prove.logged_in, "the delivered token must work"
        assert not lost_entry.get("auth_token_unconfirmed"), lost_entry
        unplayer(prove)
        srv.name_owners.pop("welcomelost", None)

        INBOX.clear()
        blocked = srv.Player(ws=FakeWS(), id=92104, name="", logged_in=False)
        await srv.cmd_login(blocked, {"name": "WelcomeLost"})
        assert not blocked.logged_in, "a proved token must protect the name"
        assert "protected by a token" in texts()[-1], texts()
        unplayer(blocked)
        drop_entry("WelcomeLost")

        # --- 1c. TTL eviction keeps the name claimed ------------------------
        # Progress expires after seven idle days, but the token stays as a
        # bounded stub: a stranger with a new token must not get the name,
        # and the owner's token must still work.
        old_prune = srv._last_score_prune
        try:
            keeper = srv.Player(ws=FakeWS(), id=92105, name="", logged_in=False)
            await srv.cmd_login(
                keeper, {"name": "DormantKept", "token": "dormant-secret-01"}
            )
            unplayer(keeper)
            srv.name_owners.pop("dormantkept", None)
            srv.SCORES["dormantkept"]["last_seen"] = 1
            srv._last_score_prune = 0.0
            srv.prune_score_entries()
            stub = srv.SCORES.get("dormantkept", {})
            assert stub.get("auth_token"), "eviction dropped the token"
            assert "level" not in stub and "starting_purse_claimed" not in stub, stub

            stranger = srv.Player(ws=FakeWS(), id=92106, name="", logged_in=False)
            INBOX.clear()
            await srv.cmd_login(
                stranger, {"name": "DormantKept", "token": "attacker-owned"}
            )
            assert (
                not stranger.logged_in
            ), "an evicted name was claimable with a new token"
            assert "protected by a token" in texts()[-1], texts()
            unplayer(stranger)

            owner = srv.Player(ws=FakeWS(), id=92107, name="", logged_in=False)
            await srv.cmd_login(
                owner, {"name": "DormantKept", "token": "dormant-secret-01"}
            )
            assert owner.logged_in, "the owner's token must survive eviction"
            unplayer(owner)
        finally:
            srv._last_score_prune = old_prune
            drop_entry("DormantKept")

        # --- 2. tokened owner relog and wrong-token probe -------------------
        owner = srv.Player(ws=FakeWS(), id=92003, name="", logged_in=False)
        await srv.cmd_login(owner, {"name": "Tokened", "token": "owner-secret-012345"})
        assert owner.gold == srv.STARTING_GOLD
        srv.remove_member(owner)
        srv.players.pop(92003, None)
        srv.name_owners.pop("tokened", None)

        relogin = srv.Player(ws=FakeWS(), id=92004, name="", logged_in=False)
        await srv.cmd_login(
            relogin, {"name": "Tokened", "token": "owner-secret-012345"}
        )
        assert relogin.logged_in, "tokened relogin must stay valid"
        assert relogin.gold == 0, relogin.gold
        srv.remove_member(relogin)
        srv.players.pop(92004, None)
        srv.name_owners.pop("tokened", None)

        bad = srv.Player(ws=FakeWS(), id=92005, name="", logged_in=False)
        INBOX.clear()
        await srv.cmd_login(bad, {"name": "Tokened", "token": "evil"})
        assert not bad.logged_in, bad.logged_in
        assert any(m.get("type") == "error" for m in INBOX), INBOX
        unplayer(bad)
        drop_entry("Tokened")

        # --- 3. fresh tokenless login (casual / bot-farm) still works --------
        casual = srv.Player(ws=FakeWS(), id=92006, name="", logged_in=False)
        INBOX.clear()
        await srv.cmd_login(casual, {"name": "CasualBot"})
        assert casual.logged_in, "fresh tokenless login must stay allowed"
        assert casual.gold == srv.STARTING_GOLD, casual.gold
        unplayer(casual)
        drop_entry("CasualBot")

        # --- 4. login name bounds --------------------------------------------
        # Bot-style handles stay valid; oversized or control-char names are
        # rejected before get_score_entry()/log_command can mint SCORES keys,
        # so a tokenless login cannot disk-fill scores.json with attacker
        # chosen keys.
        mlbot = srv.Player(ws=FakeWS(), id=92007, name="", logged_in=False)
        INBOX.clear()
        await srv.cmd_login(mlbot, {"name": "MLAgent"})
        assert mlbot.logged_in, "MLAgent must pass login validation"
        unplayer(mlbot)
        drop_entry("MLAgent")

        drop_entry("role_0")
        rolebot = srv.Player(ws=FakeWS(), id=92008, name="", logged_in=False)
        await srv.cmd_login(rolebot, {"name": "role_0"})
        assert rolebot.logged_in, "role_0 must pass login validation"
        unplayer(rolebot)
        drop_entry("role_0")

        long_name = "A" * (srv.MAX_NAME_LEN + 1)
        bad_long = srv.Player(ws=FakeWS(), id=92009, name="", logged_in=False)
        INBOX.clear()
        await srv.cmd_login(bad_long, {"name": long_name})
        assert not bad_long.logged_in, bad_long.logged_in
        assert any(m.get("type") == "error" for m in INBOX), INBOX
        assert (
            long_name.lower() not in srv.SCORES
        ), "rejected name must not mint a score entry"

        bad_ctrl = srv.Player(ws=FakeWS(), id=92010, name="", logged_in=False)
        INBOX.clear()
        await srv.cmd_login(bad_ctrl, {"name": "Bad\x01Ctrl"})
        assert not bad_ctrl.logged_in, bad_ctrl.logged_in
        assert any(m.get("type") == "error" for m in INBOX), INBOX
        assert (
            "bad\x01ctrl" not in srv.SCORES
        ), "control-char name must not mint a score entry"

        # --- 5. rejected fresh names must not mint or refresh accounts ----
        # With token auth enabled, a stream of valid-looking but unauthenticated
        # names must not grow SCORES or make dormant accounts eligible for LRU
        # eviction.
        old_required = srv.AUTH_TOKEN_REQUIRED
        old_prune = srv._last_score_prune
        victim_key = "dormantloginvictim"
        flood_names = [f"RejectedFlood{i}" for i in range(25)]
        try:
            srv.AUTH_TOKEN_REQUIRED = True
            victim_entry = srv.get_score_entry("DormantLoginVictim")
            victim_entry["auth_token"] = srv.hashlib.sha256(
                b"victim-secret"
            ).hexdigest()
            victim_entry["starting_purse_claimed"] = True
            victim_entry["last_seen"] = 1
            srv.mark_scores_dirty()
            for i, flood_name in enumerate(flood_names):
                rejected = srv.Player(
                    ws=FakeWS(), id=92100 + i, name="", logged_in=False
                )
                INBOX.clear()
                await srv.cmd_login(rejected, {"name": flood_name})
                assert not rejected.logged_in
                assert flood_name.lower() not in srv.SCORES, (
                    "rejected login created a score entry",
                    flood_name,
                )
                unplayer(rejected)
            assert (
                srv.SCORES[victim_key]["auth_token"]
                == srv.hashlib.sha256(b"victim-secret").hexdigest()
            )
        finally:
            srv.AUTH_TOKEN_REQUIRED = old_required
            srv._last_score_prune = old_prune
            srv.SCORES.pop(victim_key, None)
            for flood_name in flood_names:
                srv.SCORES.pop(flood_name.lower(), None)

        # --- 6. a pre-token account cannot be claimed with a new token -----
        # #647: progress but no stored hash means an offered token has nothing
        # to match, so accepting it would make the caller the owner. The login
        # must fail closed and must not bind the token it was handed.
        # A fresh tokenless login now binds a generated token (#956), so seed
        # the pre-token account shape directly instead of logging in.
        legacy_entry = srv.get_score_entry("LegacyOwner")
        legacy_entry["starting_purse_claimed"] = True
        assert not legacy_entry.get("auth_token")

        claimer = srv.Player(ws=FakeWS(), id=92201, name="", logged_in=False)
        INBOX.clear()
        await srv.cmd_login(claimer, {"name": "LegacyOwner", "token": "attacker-owned"})
        assert not claimer.logged_in, "legacy account was claimed by a new token"
        assert any(m.get("type") == "error" for m in INBOX), INBOX
        assert not srv.SCORES["legacyowner"].get(
            "auth_token"
        ), "rejected login bound the offered token"
        unplayer(claimer)

        # The operator lever restores the old claim path deliberately.
        old_claim = srv.ALLOW_LEGACY_TOKEN_CLAIM
        try:
            srv.ALLOW_LEGACY_TOKEN_CLAIM = True
            operator_claim = srv.Player(ws=FakeWS(), id=92202, name="", logged_in=False)
            INBOX.clear()
            await srv.cmd_login(
                operator_claim, {"name": "LegacyOwner", "token": "operator-approved"}
            )
            assert operator_claim.logged_in, "operator opt-in must allow the claim"
            assert (
                srv.SCORES["legacyowner"]["auth_token"]
                == srv.hashlib.sha256(b"operator-approved").hexdigest()
            )
            unplayer(operator_claim)
        finally:
            srv.ALLOW_LEGACY_TOKEN_CLAIM = old_claim
            srv.name_owners.pop("legacyowner", None)
            drop_entry("LegacyOwner")

        # --- 7. names that render alike are one identity (#2343) -----------
        # NFC/NFD, fullwidth/ASCII and sharp-s/SS pairs must land on one
        # account instead of letting a lookalike register beside the owner.
        for index, (first, second) in enumerate(
            (
                ("\u00e9clair", "e\u0301clair"),
                ("\uff21lice", "Alice"),
                ("Stra\u00dfe", "STRASSE"),
            )
        ):
            drop_entry(first)
            drop_entry(second)
            owner = srv.Player(
                ws=FakeWS(), id=92401 + 2 * index, name="", logged_in=False
            )
            INBOX.clear()
            await srv.cmd_login(owner, {"name": first})
            assert owner.logged_in, (first, texts())
            canonical = owner.name
            unplayer(owner)
            srv.name_owners.pop(srv.name_key(first), None)
            lookalike = srv.Player(
                ws=FakeWS(), id=92402 + 2 * index, name="", logged_in=False
            )
            INBOX.clear()
            await srv.cmd_login(lookalike, {"name": second})
            assert lookalike.logged_in, (first, second, texts())
            keys = [k for k in srv.SCORES if srv.name_key(k) == srv.name_key(first)]
            assert len(keys) == 1, (first, second, keys)
            assert lookalike.name == canonical, lookalike.name
            unplayer(lookalike)
            srv.name_owners.pop(srv.name_key(second), None)
            drop_entry(first)
            drop_entry(second)

        # Guild names fold the same way, and the normalized spelling is what
        # gets stored and echoed.
        guild_name, guild_error = srv._guild_name_error("e\u0301clair Guild")
        assert guild_error is None, guild_error
        assert guild_name == "\u00e9clair Guild", guild_name
        probe_guild = srv.new_guild_record(990001, "Stra\u00dfe Guild", "Founder")
        srv.GUILDS[990001] = probe_guild
        try:
            assert probe_guild["name_key"] == srv.name_key("STRASSE GUILD")
            assert srv._guild_for_name("STRASSE GUILD") is probe_guild
        finally:
            del srv.GUILDS[990001]

        # The founder row must be keyed like every later member lookup, or
        # the leader has no rank until a reload and leave orphans the row.
        founder_guild = srv.new_guild_record(990002, "Fold Guild", "Stra\u00dfe")
        assert (
            founder_guild["members"][srv.name_key("Stra\u00dfe")]["rank"] == "leader"
        ), founder_guild["members"]
        assert srv._guild_allows(founder_guild, "STRASSE", "invite"), founder_guild

        # A torn stored display name is not adopted at login.
        torn = srv.get_score_entry("TornDisplay")
        torn["display_name"] = "x" * (srv.MAX_NAME_LEN + 5)
        torn_player = srv.Player(ws=FakeWS(), id=92420, name="", logged_in=False)
        INBOX.clear()
        await srv.cmd_login(torn_player, {"name": "TornDisplay"})
        assert torn_player.logged_in, texts()
        assert torn_player.name == "TornDisplay", torn_player.name
        unplayer(torn_player)
        srv.name_owners.pop(srv.name_key("TornDisplay"), None)
        drop_entry("TornDisplay")

        # The pending gate keys by the same fold: a lookalike spelling of the
        # connection that holds an unconfirmed token must not slip past it.
        pending_name = "Stra\u00dfe"
        holder = srv.Player(ws=WriterWS(), id=92430, name="", logged_in=False)
        holder.outbound_event = asyncio.Event()
        srv.players[holder.id] = holder
        try:
            await srv.cmd_login(holder, {"name": pending_name})
            srv.name_owners.pop(srv.name_key(pending_name), None)
            lookalike = srv.Player(ws=WriterWS(), id=92431, name="", logged_in=False)
            lookalike.outbound = None
            await srv.cmd_login(lookalike, {"name": "STRASSE"})
            assert not lookalike.logged_in, "lookalike spelling bypassed the gate"
        finally:
            unplayer(holder)
            srv.name_owners.pop(srv.name_key(pending_name), None)
            getattr(srv, "_pending_token_pids", {}).pop(
                srv.name_key(pending_name), None
            )
            srv.SCORES.pop(srv.name_key(pending_name), None)

        # A legacy scores file keyed by lower() re-folds on load. When two
        # keys fold together the last entry in file order wins, like any
        # duplicate key.
        seeded = srv.get_score_entry("Stra\u00dfe")
        try:
            legacy_a = dict(seeded, level=3)
            legacy_b = dict(seeded, level=7)
            decoded, error = srv._decode_scores(
                {
                    "version": 1,
                    "scores": {"stra\u00dfe": legacy_a, "strasse": legacy_b},
                },
                "scores.json",
                os.path.join(tempfile.gettempdir(), "scores.json"),
            )
            assert error is None, error
            assert list(decoded) == ["strasse"], decoded
            assert decoded["strasse"]["level"] == 7, decoded
        finally:
            srv.SCORES.pop("strasse", None)

        await test_non_string_args()
        await test_json_hardening()
        print("SECURITY_NAME_BOUNDS_OK")
    finally:
        srv.send = real_send


class WriterWS:
    remote_address = ("127.0.0.1", 1234)

    def __init__(self):
        self.sent = []

    async def send(self, payload):
        self.sent.append(payload)


async def test_delivered_welcome_confirms_token():
    """#2398: a welcome that reached the socket confirms its token.

    Before the fix the unconfirmed mark survived delivery, so anyone who
    knew the name could log in tokenless and replace the owner's token.
    """
    name = "DeliveredVictim"
    drop_entry(name)
    victim = srv.Player(ws=WriterWS(), id=92301, name="", logged_in=False)
    victim.outbound_event = asyncio.Event()
    srv.players[victim.id] = victim
    try:
        await srv.cmd_login(victim, {"name": name})
        entry = srv.get_score_entry(name)
        assert entry.get("auth_token_unconfirmed") is True, entry
        writer = asyncio.create_task(srv._outbound_writer(victim))
        try:
            for _ in range(200):
                if not victim.outbound and not entry.get("auth_token_unconfirmed"):
                    break
                await asyncio.sleep(0.01)
        finally:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
        assert not entry.get("auth_token_unconfirmed"), entry
        assert any('"welcome"' in frame for frame in victim.ws.sent), victim.ws.sent
        unplayer(victim)
        srv.name_owners.pop(name.lower(), None)

        attacker = srv.Player(ws=WriterWS(), id=92302, name="", logged_in=False)
        attacker.outbound = None
        await srv.cmd_login(attacker, {"name": name})
        assert not attacker.logged_in, "a delivered welcome must confirm the token"
        assert any(
            m.get("type") == "error" and "protected by a token" in m.get("text", "")
            for m in (json.loads(frame) for frame in attacker.ws.sent)
        ), attacker.ws.sent
        unplayer(attacker)
    finally:
        drop_entry(name)


async def test_login_throttle():
    """#2399: a weak client token is refused and guessing is throttled.

    Before the fix a one-character token was bound as the account password
    and wrong-token attempts had no delay, counter or lockout.
    """
    old = (
        getattr(srv, "LOGIN_FAILURE_DELAY", 0.25),
        getattr(srv, "LOGIN_FAILURE_BURST", 20),
        getattr(srv, "LOGIN_LOCKOUT_SECONDS", 30.0),
    )
    failures = getattr(srv, "_login_failures", None)
    if failures is not None:
        failures.clear()
    drop_entry("WeakTokenProbe")
    drop_entry("ThrottleProbe")
    try:
        weak = srv.Player(ws=WriterWS(), id=92310, name="", logged_in=False)
        weak.outbound = None
        await srv.cmd_login(weak, {"name": "WeakTokenProbe", "token": "a"})
        assert not weak.logged_in, "a one-character token was accepted"
        assert "weaktokenprobe" not in srv.SCORES, "a weak token minted an account"
        assert any(
            "at least" in json.loads(frame).get("text", "") for frame in weak.ws.sent
        ), weak.ws.sent
        unplayer(weak)

        owner = srv.get_score_entry("ThrottleProbe")
        owner["auth_token"] = srv.hashlib.sha256(b"right-token-012345").hexdigest()
        owner["starting_purse_claimed"] = True
        srv.LOGIN_FAILURE_DELAY = 0.01
        srv.LOGIN_FAILURE_BURST = 3
        for attempt in range(3):
            guess = srv.Player(
                ws=WriterWS(), id=92311 + attempt, name="", logged_in=False
            )
            guess.outbound = None
            await srv.cmd_login(
                guess, {"name": "ThrottleProbe", "token": f"wrong-token-{attempt}"}
            )
            assert not guess.logged_in
            unplayer(guess)
        locked = srv.Player(ws=WriterWS(), id=92320, name="", logged_in=False)
        locked.outbound = None
        await srv.cmd_login(
            locked, {"name": "ThrottleProbe", "token": "right-token-012345"}
        )
        assert not locked.logged_in, "the correct token bypassed the lockout"
        assert any(
            "Too many failed logins" in json.loads(frame).get("text", "")
            for frame in locked.ws.sent
        ), locked.ws.sent
        unplayer(locked)
    finally:
        srv.LOGIN_FAILURE_DELAY, srv.LOGIN_FAILURE_BURST, srv.LOGIN_LOCKOUT_SECONDS = (
            old
        )
        if failures is not None:
            failures.clear()
        drop_entry("WeakTokenProbe")
        drop_entry("ThrottleProbe")


async def test_login_lockout_cap():
    """#2532: a full failure map evicts one peer, not every active lockout."""
    failures = srv._login_failures
    saved_cap, saved_burst = srv.MAX_PEER_CONNECTIONS, srv.LOGIN_FAILURE_BURST
    try:
        failures.clear()
        srv.MAX_PEER_CONNECTIONS = 4
        srv.LOGIN_FAILURE_BURST = 2
        now = srv.time.monotonic()
        peer_rows = {
            "198.51.100.1": [0, now + 10.0],
            "198.51.100.2": [0, now + 20.0],
            "198.51.100.3": [0, now + 30.0],
            "198.51.100.4": [0, now + 40.0],
        }
        failures.update(peer_rows)
        incoming = WriterWS()
        incoming.remote_address = ("198.51.100.5", 1234)
        newcomer = srv.Player(ws=incoming, id=92350, name="", logged_in=False)
        srv._login_failed(newcomer)
        assert len(failures) == 4, len(failures)
        assert "198.51.100.5" in failures, list(failures)
        for peer, row in peer_rows.items():
            if peer == "198.51.100.1":
                assert peer not in failures, list(failures)
            else:
                assert failures[peer] == row, (peer, failures.get(peer), row)
    finally:
        failures.clear()
        srv.MAX_PEER_CONNECTIONS, srv.LOGIN_FAILURE_BURST = saved_cap, saved_burst


async def test_reclaim_waits_for_pending_connection():
    """#2398 follow-up: no reclaim while the token-holding connection is live.

    The welcome may still be in flight, so replacing the token would race it.
    Once that connection is gone the token is truly lost and #1687 reclaims.
    """
    name = "PendingOwner"
    drop_entry(name)
    first = srv.Player(ws=WriterWS(), id=92331, name="", logged_in=False)
    first.outbound_event = asyncio.Event()
    srv.players[first.id] = first
    try:
        await srv.cmd_login(first, {"name": name})
        entry = srv.get_score_entry(name)
        assert entry.get("auth_token_unconfirmed") is True, entry
        # disconnect_player drops the name_owners claim before it removes the
        # connection, so reclaim must not race that window.
        srv.name_owners.pop(name.lower(), None)
        racer = srv.Player(ws=WriterWS(), id=92332, name="", logged_in=False)
        racer.outbound = None
        await srv.cmd_login(racer, {"name": name})
        assert not racer.logged_in, "reclaim raced a live welcome"
        assert any(
            "protected by a token" in json.loads(frame).get("text", "")
            for frame in racer.ws.sent
        ), racer.ws.sent
        unplayer(racer)
        # The issuing connection closes: the token is lost, reclaim resumes.
        unplayer(first)
        srv.name_owners.pop(name.lower(), None)
        retry = srv.Player(ws=WriterWS(), id=92333, name="", logged_in=False)
        retry.outbound = None
        await srv.cmd_login(retry, {"name": name})
        assert retry.logged_in, "a lost welcome must stay recoverable"
        unplayer(retry)
    finally:
        srv.players.pop(first.id, None)
        srv.name_owners.pop(name.lower(), None)
        getattr(srv, "_pending_token_pids", {}).pop(name.lower(), None)
        drop_entry(name)


async def test_stale_welcome_keeps_newer_gate():
    """#2435: an old connection's late welcome must not clear a newer gate.

    The pending map belongs to the connection holding the newest unconfirmed
    token, so a confirmation carrying an older hash leaves it alone.
    """
    name = "StaleWelcome"
    drop_entry(name)
    entry = srv.get_score_entry(name)
    newer_hash = srv.hashlib.sha256(b"newer-token-0123456").hexdigest()
    older_hash = srv.hashlib.sha256(b"older-token-0123456").hexdigest()
    entry["auth_token"] = newer_hash
    entry["auth_token_unconfirmed"] = True
    holder = srv.Player(ws=WriterWS(), id=92341, name="", logged_in=False)
    srv.players[holder.id] = holder
    srv._token_pending_set(name.lower(), holder.id)
    try:
        stale = srv.Player(ws=WriterWS(), id=92342, name="", logged_in=False)
        stale.token_ack = (name.lower(), older_hash, "welcome-old")
        srv._confirm_issued_token(stale, "welcome-old")
        assert (
            srv._pending_token_pids.get(name.lower()) == holder.id
        ), "a stale welcome cleared the newer connection's gate"
        assert entry.get("auth_token_unconfirmed") is True, entry
        holder.token_ack = (name.lower(), newer_hash, "welcome-new")
        srv._confirm_issued_token(holder, "welcome-new")
        assert name.lower() not in srv._pending_token_pids
        assert not entry.get("auth_token_unconfirmed"), entry
    finally:
        srv.players.pop(holder.id, None)
        srv._pending_token_pids.pop(name.lower(), None)
        drop_entry(name)


asyncio.run(test_delivered_welcome_confirms_token())
asyncio.run(test_reclaim_waits_for_pending_connection())
asyncio.run(test_login_throttle())
asyncio.run(test_login_lockout_cap())
asyncio.run(test_stale_welcome_keeps_newer_gate())
asyncio.run(main())

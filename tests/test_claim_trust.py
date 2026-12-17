"""Unverified claim channel and receiver trust tests (#627).

Run from the repo root:  python tests/test_claim_trust.py

The verified intel store is not touched here. These cases pin the default-off
gate, the sunk send cost, the versioned claim and trust stores, the query read
path, and the per-receiver trust updates. No live server is started.
"""

import asyncio
import copy
import json
import os
import sys
import tempfile
import time

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
)

import server as srv  # noqa: E402
from ml.ml_env import N_ACTIONS, OBS_SIZE  # noqa: E402


class FakeWS:
    remote_address = ("127.0.0.1", 1)


def texts(inbox):
    return [m["text"] for m in inbox if isinstance(m, dict) and "text" in m]


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


async def main():
    with tempfile.TemporaryDirectory() as tmp:
        saved = {
            "CLAIMS_ENABLED": srv.CLAIMS_ENABLED,
            "CLAIM_FILE": srv.CLAIM_FILE,
            "TRUST_FILE": srv.TRUST_FILE,
            "CLAIM_ROWS": srv.CLAIM_ROWS,
            "CLAIM_SEQ": srv.CLAIM_SEQ,
            "TRUST_ROWS": srv.TRUST_ROWS,
            "_REPORTED_OUTCOMES": srv._REPORTED_OUTCOMES,
            "save_claims": srv.save_claims,
            "save_trust": srv.save_trust,
            "CLAIM_RNG": srv.CLAIM_RNG,
            "send": srv.send,
            "GUILDS": srv.GUILDS,
            "GUILD_TOMBSTONES": srv.GUILD_TOMBSTONES,
            "GUILDS_FILE": srv.GUILDS_FILE,
            "_guilds_dirty": srv._guilds_dirty,
            "tax_treasury": srv.tax_treasury,
            "tax_collected_lifetime": srv.tax_collected_lifetime,
            "tax_sunk_lifetime": srv.tax_sunk_lifetime,
        }
        score_keys = set(srv.SCORES)
        inbox = []

        async def fake_send(player, payload):
            inbox.append(payload)

        def mkplayer(name, pid, room, gold=0):
            pl = srv.Player(ws=FakeWS(), id=pid, name=name, logged_in=True)
            pl.room = room
            pl.gold = gold
            srv.players[pid] = pl
            srv.add_member(pl)
            srv.get_score_entry(name)
            return pl

        def unplayer(pl):
            srv.remove_member(pl)
            srv.players.pop(pl.id, None)

        db = os.path.join(tmp, "claims.json")
        trust_db = os.path.join(tmp, "trust.json")
        srv.CLAIM_FILE = db
        srv.TRUST_FILE = trust_db
        srv.CLAIM_ROWS = []
        srv.CLAIM_SEQ = 0
        srv.TRUST_ROWS = {}
        srv._REPORTED_OUTCOMES = set()
        srv.CLAIM_RNG = srv.random.Random(1234)
        srv.GUILDS_FILE = os.path.join(tmp, "guilds.json")
        srv.GUILDS = {}
        srv.GUILD_TOMBSTONES = []
        srv.send = fake_send
        srv.tax_treasury = 0.0
        srv.tax_collected_lifetime = 0.0
        srv.tax_sunk_lifetime = 0.0
        players = []
        try:
            aria = mkplayer("Aria", 62701, "deep_forest", gold=100)
            bob = mkplayer("Bob", 62702, "market", gold=100)
            cid = mkplayer("Cid", 62703, "market", gold=0)
            players.extend([aria, bob, cid])
            joined = time.time()
            choir = srv.new_guild_record(1, "Claim Choir", "Aria", joined)
            for name in ("bob", "cid"):
                choir["members"][name] = {"rank": "member", "joined_ts": joined}
            srv.GUILDS[1] = choir
            srv._rebuild_guild_index()

            # The verb is wired like every other top-level command, and it
            # adds no action or observation dimension to the agent stack.
            assert srv.COMMANDS["claim"].game is srv.cmd_claim
            assert srv.COMMANDS["claim"].score_arg is None
            assert srv._command_ticks_buffs("claim", {}) is False
            assert N_ACTIONS == 69 and OBS_SIZE == 228
            await srv.cmd_help(aria, {})
            assert "claim [send|query|outcome]" in inbox[-1]["text"]
            print("SURFACE_OK")

            # Default off: no error text leak into state, gold or treasury.
            srv.CLAIMS_ENABLED = False
            inbox.clear()
            await srv.cmd_claim(
                aria,
                {
                    "action": "send",
                    "kind": "route",
                    "subject": "forest_edge",
                    "value": "north",
                    "worth": 100,
                },
            )
            assert texts(inbox) == ["The claim channel is disabled."], texts(inbox)
            assert aria.gold == 100
            assert srv.CLAIM_ROWS == [] and srv.TRUST_ROWS == {}
            assert srv.tax_collected_lifetime == 0.0
            assert not os.path.exists(db)
            print("DEFAULT_OFF_OK")

            # Send cost: a broker-style fee, debited and sunk. No bonus gold.
            srv.CLAIMS_ENABLED = True
            assert srv.claim_send_cost(100) == 5
            assert srv.claim_send_cost(0) == 1
            inbox.clear()
            await srv.cmd_claim(
                aria,
                {
                    "action": "send",
                    "kind": "route",
                    "subject": "forest_edge",
                    "value": "up",
                    "worth": 100,
                },
            )
            assert texts(inbox) == [
                "A route claim needs a known room and one of its exits."
            ], texts(inbox)
            assert aria.gold == 100 and srv.CLAIM_ROWS == []

            inbox.clear()
            await srv.cmd_claim(
                aria,
                {
                    "action": "send",
                    "kind": "route",
                    "subject": "forest_edge",
                    "value": "north",
                    "worth": 100,
                },
            )
            assert inbox[-1]["type"] == "claim" and inbox[-1]["action"] == "send"
            assert inbox[-1]["cost"] == 5
            assert aria.gold == 95, aria.gold
            assert srv.tax_collected_lifetime == 5 and srv.tax_treasury == 5
            assert len(srv.CLAIM_ROWS) == 1
            row = srv.CLAIM_ROWS[0]
            assert row["cost"] == 5 and row["sender"] == "aria"
            assert row["subject"] == "forest_edge" and row["value"] == "north"
            assert row["nonce"] > 0
            assert srv.claim_nonce(rng=srv.random.Random(9)) == srv.claim_nonce(
                rng=srv.random.Random(9)
            )
            assert "confidence" not in row, "a claim is not a verified sighting"
            assert read_json(db)["version"] == srv.CLAIM_VERSION
            assert read_json(db)["claims"][0]["cost"] == 5

            inbox.clear()
            await srv.cmd_claim(
                bob,
                {
                    "action": "send",
                    "kind": "price",
                    "subject": "rusty_sword",
                    "value": "3",
                    "worth": 0,
                },
            )
            assert bob.gold == 99, bob.gold
            assert srv.tax_collected_lifetime == 6 and srv.tax_treasury == 6

            inbox.clear()
            await srv.cmd_claim(
                cid, {"action": "send", "kind": "loot", "value": "sword"}
            )
            assert texts(inbox) == ["You need 1 gold to send a claim."], texts(inbox)
            assert cid.gold == 0 and len(srv.CLAIM_ROWS) == 2
            print("SEND_COST_OK")

            # _broker_fee converts worth to float, so an unbounded worth can
            # overflow before the gold check. An oversized int and a large
            # finite float must both return a refusal frame instead of raising.
            gold_before = aria.gold
            rows_before = len(srv.CLAIM_ROWS)
            seq_before = srv.CLAIM_SEQ
            treasury_before = srv.tax_collected_lifetime
            for huge in (10**400, 1e308):
                inbox.clear()
                await srv.cmd_claim(
                    aria,
                    {
                        "action": "send",
                        "kind": "loot",
                        "value": "sword",
                        "worth": huge,
                    },
                )
                assert texts(inbox) == [
                    f"A claim worth over {srv.CLAIM_SEND_WORTH_MAX} gold cannot be sent."
                ], texts(inbox)
                assert aria.gold == gold_before, aria.gold
                assert srv.tax_collected_lifetime == treasury_before
                assert len(srv.CLAIM_ROWS) == rows_before
                assert srv.CLAIM_SEQ == seq_before
                assert read_json(db)["claims"][0]["cost"] == 5
            print("SEND_WORTH_OVERFLOW_OK")

            # A valid worth still pays the 5 percent fee with a 1 gold floor
            # and stores a claim, including at the cap.
            assert srv.claim_send_cost(srv.CLAIM_SEND_WORTH_MAX) == (
                srv.CLAIM_SEND_WORTH_MAX * 5 // 100
            )
            inbox.clear()
            bob_before = bob.gold
            await srv.cmd_claim(
                bob,
                {
                    "action": "send",
                    "kind": "loot",
                    "value": "sword",
                    "worth": 100,
                },
            )
            assert inbox[-1]["type"] == "claim" and inbox[-1]["action"] == "send"
            assert inbox[-1]["cost"] == 5
            assert bob.gold == bob_before - 5, bob.gold
            assert len(srv.CLAIM_ROWS) == rows_before + 1
            assert srv.CLAIM_ROWS[-1]["cost"] == 5
            print("SEND_WORTH_VALID_OK")

            # The read path is additive: a query never charges or verifies.
            inbox.clear()
            gold_before = bob.gold
            await srv.cmd_claim(bob, {"action": "query", "room": "deep_forest"})
            assert inbox[-1]["type"] == "claim" and inbox[-1]["action"] == "query"
            assert inbox[-1]["count"] == 1
            assert inbox[-1]["rows"][0]["value"] == "north"
            assert "confidence" not in inbox[-1]["rows"][0]
            assert bob.gold == gold_before
            print("QUERY_OK")

            # Reads are guild-scoped like the send gate (#1602): a guildless
            # session is refused, another guild's rows are hidden, and a row
            # from before the guild field stays readable.
            dana = mkplayer("Dana", 62704, "deep_forest", gold=0)
            players.append(dana)
            try:
                inbox.clear()
                await srv.cmd_claim(dana, {"action": "query", "room": "deep_forest"})
                assert texts(inbox) == [srv.CLAIM_NO_GUILD], texts(inbox)
                base = next(r for r in srv.CLAIM_ROWS if r["room"] == "deep_forest")
                other = dict(base, id=srv.CLAIM_SEQ + 1, guild=2)
                legacy = dict(base, id=srv.CLAIM_SEQ + 2, guild=None)
                srv.CLAIM_ROWS.extend([other, legacy])
                try:
                    inbox.clear()
                    await srv.cmd_claim(bob, {"action": "query", "room": "deep_forest"})
                    ids = [row["id"] for row in inbox[-1]["rows"]]
                    assert other["id"] not in ids, ids
                    assert legacy["id"] in ids, ids
                finally:
                    del srv.CLAIM_ROWS[-2:]
            finally:
                unplayer(dana)
            print("QUERY_GUILD_SCOPE_OK")

            # A dissolved guild's claims go with it: the id is recycled, so a
            # successor must not read the dead guild's intel (#1805).
            eve = mkplayer("Eve", 62705, "market", gold=100)
            dead_id = max(srv.GUILDS) + 1
            first = srv.new_guild_record(dead_id, "First Charter", "Eve", time.time())
            srv.GUILDS[dead_id] = first
            srv._rebuild_guild_index()
            try:
                inbox.clear()
                await srv.cmd_claim(
                    eve,
                    {"action": "send", "kind": "loot", "value": "secret", "worth": 0},
                )
                assert inbox[-1]["action"] == "send", inbox[-1]
                srv._guild_dissolve(first, time.time())
                assert not [
                    row for row in srv.CLAIM_ROWS if row.get("guild") == dead_id
                ], srv.CLAIM_ROWS
                # The rotated copy must not bring them back (#1886).
                assert not [
                    row
                    for row in read_json(db + ".1")["claims"]
                    if row.get("guild") == dead_id
                ], read_json(db + ".1")
                successor = srv.new_guild_record(
                    dead_id, "Second Charter", "Eve", time.time()
                )
                srv.GUILDS[dead_id] = successor
                srv._rebuild_guild_index()
                inbox.clear()
                await srv.cmd_claim(eve, {"action": "query", "room": "market"})
                assert not [
                    row for row in inbox[-1]["rows"] if row["value"] == "secret"
                ], inbox[-1]
            finally:
                srv.GUILDS.pop(dead_id, None)
                unplayer(eve)
                srv._rebuild_guild_index()
            print("DISSOLVED_GUILD_CLAIMS_OK")

            # A claim is bounded: an oversized value or subject is refused
            # before the fee, and the loader drops one already on disk
            # (#1806).
            inbox.clear()
            gold_before = aria.gold
            rows_before = len(srv.CLAIM_ROWS)
            for msg, expected in (
                (
                    {
                        "action": "send",
                        "kind": "loot",
                        "value": "x" * (srv.CLAIM_VALUE_MAX + 1),
                    },
                    f"A claim value can be at most {srv.CLAIM_VALUE_MAX} characters.",
                ),
                (
                    {
                        "action": "send",
                        "kind": "loot",
                        "value": "ok",
                        "subject": "y" * (srv.CLAIM_SUBJECT_MAX + 1),
                    },
                    f"A claim subject can be at most {srv.CLAIM_SUBJECT_MAX} characters.",
                ),
            ):
                await srv.cmd_claim(aria, msg)
                assert texts(inbox) == [expected], texts(inbox)
                inbox.clear()
            assert aria.gold == gold_before, aria.gold
            assert len(srv.CLAIM_ROWS) == rows_before
            huge_db = os.path.join(tmp, "huge_claims.json")
            with open(huge_db, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "version": srv.CLAIM_VERSION,
                        "seq": 1,
                        "claims": [
                            {
                                "id": 1,
                                "sender": "aria",
                                "kind": "loot",
                                "room": "market",
                                "value": "x" * (srv.CLAIM_VALUE_MAX + 1),
                                "ts": time.time(),
                                "cost": 1,
                                "nonce": 1,
                            }
                        ],
                    },
                    handle,
                )
            assert srv.load_claims(huge_db) == ([], 1)
            print("CLAIM_SIZE_CAP_OK")

            # Receiver trust is keyed by receiver and source, never global.
            srv._trust_update("aria", "bob", True)
            assert srv._trust_score("aria", "bob") == 1.0
            srv._trust_update("aria", "bob", False)
            assert srv._trust_score("aria", "bob") == 0.5
            assert srv._trust_score("aria", "nobody") is None
            assert srv._trust_score("dana", "bob") is None
            inbox.clear()
            await srv.cmd_claim(
                aria, {"action": "outcome", "id": 2, "source": "Bob", "honest": True}
            )
            assert inbox[-1]["type"] == "claim" and inbox[-1]["action"] == "outcome"
            assert inbox[-1]["score"] == 2 / 3
            assert srv._trust_score("aria", "bob") == 2 / 3
            assert read_json(trust_db)["version"] == srv.TRUST_VERSION
            assert read_json(trust_db)["receivers"]["aria"]["bob"] == {
                "honest": 2,
                "total": 3,
            }
            print("RECEIVER_TRUST_OK")

            # A newer file is never overwritten: it stays on disk, the store
            # loads empty and reports blocked until an operator moves it.
            with open(db, "w", encoding="utf-8") as handle:
                json.dump({"version": srv.CLAIM_VERSION + 1, "claims": []}, handle)
            assert srv.load_claims(db) == ([], 0)
            assert srv.save_claims(db) is False
            assert read_json(db)["version"] == srv.CLAIM_VERSION + 1
            # The block lasts for the process by design; a restart after the
            # operator removes the newer file is what clears it.
            srv._CLAIMS_STORE._own_blocked = False
            with open(db + ".1", "w", encoding="utf-8") as handle:
                json.dump(
                    {"version": srv.CLAIM_VERSION, "seq": 7, "claims": [dict(row)]},
                    handle,
                )
            os.remove(db)
            recovered, seq = srv.load_claims(db)
            assert len(recovered) == 1 and seq == 7
            assert recovered[0]["value"] == "north"
            with open(trust_db, "w", encoding="utf-8") as handle:
                json.dump({"version": srv.TRUST_VERSION + 1, "receivers": {}}, handle)
            assert srv.load_trust(trust_db) == {}
            assert srv.save_trust(trust_db) is False
            assert read_json(trust_db)["version"] == srv.TRUST_VERSION + 1
            srv._TRUST_STORE._own_blocked = False

            # A v0.47.0 or v0.47.1 trust file has no reported ids. It still
            # loads, and an absent list starts with an empty guard.
            legacy = {"dana": {"aria": {"honest": 1, "total": 2}}}
            with open(trust_db, "w", encoding="utf-8") as handle:
                json.dump({"version": srv.TRUST_VERSION, "receivers": legacy}, handle)
            srv._REPORTED_OUTCOMES = {("stale", 7)}
            assert srv.load_trust(trust_db) == legacy
            assert srv._REPORTED_OUTCOMES == set()
            with open(trust_db, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "version": srv.TRUST_VERSION,
                        "receivers": legacy,
                        "reported": ["bogus", ["", 1], ["DANA", True], ["dana", 2]],
                    },
                    handle,
                )
            assert srv.load_trust(trust_db) == legacy
            assert srv._REPORTED_OUTCOMES == {("dana", 2)}
            print("STORE_VERSION_FALLBACK_OK")

            # An outcome must name a stored claim, carry the claim sender as
            # its source, take a real JSON boolean and be reported only once
            # per receiver and claim.
            trust_snapshot = copy.deepcopy(srv.TRUST_ROWS)
            inbox.clear()
            await srv.cmd_claim(
                bob,
                {
                    "action": "outcome",
                    "id": 999999,
                    "source": "arbitrary-name",
                    "honest": "false",
                },
            )
            assert texts(inbox) == [
                "An outcome needs a claim id, a source and a boolean honest value."
            ], texts(inbox)
            assert srv.TRUST_ROWS == trust_snapshot
            inbox.clear()
            await srv.cmd_claim(
                bob,
                {"action": "outcome", "id": 999999, "source": "aria", "honest": True},
            )
            assert texts(inbox) == ["No claim with id 999999."], texts(inbox)
            assert srv.TRUST_ROWS == trust_snapshot
            inbox.clear()
            await srv.cmd_claim(
                bob, {"action": "outcome", "id": 1, "source": "cid", "honest": True}
            )
            assert texts(inbox) == ["Claim 1 was not sent by cid."], texts(inbox)
            assert srv.TRUST_ROWS == trust_snapshot
            for forged in ("false", 1, None):
                inbox.clear()
                await srv.cmd_claim(
                    bob,
                    {"action": "outcome", "id": 1, "source": "aria", "honest": forged},
                )
                assert texts(inbox) == [
                    "An outcome needs a claim id, a source and a boolean honest value."
                ], texts(inbox)
                assert srv.TRUST_ROWS == trust_snapshot
            inbox.clear()
            await srv.cmd_claim(
                bob, {"action": "outcome", "id": 1, "source": "Aria", "honest": True}
            )
            assert inbox[-1]["type"] == "claim" and inbox[-1]["action"] == "outcome"
            assert inbox[-1]["source"] == "aria"
            assert inbox[-1]["score"] == 1.0
            assert srv._trust_score("bob", "aria") == 1.0
            assert ("bob", 1) in srv._REPORTED_OUTCOMES
            trusted = copy.deepcopy(srv.TRUST_ROWS)
            inbox.clear()
            await srv.cmd_claim(
                bob, {"action": "outcome", "id": 1, "source": "aria", "honest": False}
            )
            assert texts(inbox) == ["You already reported claim 1."], texts(inbox)
            assert srv.TRUST_ROWS == trusted
            print("OUTCOME_VALIDATION_OK")

            # Reported ids are saved with the trust rows. A fresh process
            # rebuilds the guard from trust.json and still refuses the report.
            trusted = copy.deepcopy(srv.TRUST_ROWS)
            assert ["bob", 1] in read_json(trust_db)["reported"]
            srv._REPORTED_OUTCOMES = set()
            srv.TRUST_ROWS = srv.load_trust()
            assert ("bob", 1) in srv._REPORTED_OUTCOMES, srv._REPORTED_OUTCOMES
            assert srv.TRUST_ROWS == trusted
            inbox.clear()
            await srv.cmd_claim(
                bob, {"action": "outcome", "id": 1, "source": "aria", "honest": False}
            )
            assert texts(inbox) == ["You already reported claim 1."], texts(inbox)
            assert srv.TRUST_ROWS == trusted
            print("OUTCOME_RESTART_DEDUPE_OK")

            # Reported ids for claims that no longer exist are pruned, so
            # trust.json cannot grow without bound (#1887).
            srv._REPORTED_OUTCOMES = {("aria", 10**6), ("aria", 1)}
            assert srv.save_trust()
            assert srv._REPORTED_OUTCOMES == {("aria", 1)}, srv._REPORTED_OUTCOMES
            assert ["aria", 10**6] not in read_json(trust_db)["reported"]
            print("REPORTED_OUTCOMES_PRUNED_OK")

            # Instanced dungeon rooms are not static world rooms: refuse the
            # send before the fee, refuse the query, and never persist a row
            # that the loader would discard on reload.
            inbox.clear()
            gold_before = bob.gold
            rows_before = len(srv.CLAIM_ROWS)
            seq_before = srv.CLAIM_SEQ
            treasury_before = srv.tax_collected_lifetime
            bob.room = "d_7_f1"
            try:
                await srv.cmd_claim(
                    bob, {"action": "send", "kind": "loot", "value": "sword"}
                )
                assert texts(inbox) == [
                    "Claims cannot be sent from room 'd_7_f1'."
                ], texts(inbox)
                assert bob.gold == gold_before, bob.gold
                assert len(srv.CLAIM_ROWS) == rows_before
                assert srv.CLAIM_SEQ == seq_before
                assert srv.tax_collected_lifetime == treasury_before
                assert not any(r["room"] == "d_7_f1" for r in srv.CLAIM_ROWS)
                inbox.clear()
                await srv.cmd_claim(bob, {"action": "query"})
                assert texts(inbox) == ["No room 'd_7_f1' in the world."], texts(inbox)
            finally:
                bob.room = "market"
            dungeon_db = os.path.join(tmp, "dungeon_claims.json")
            with open(dungeon_db, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "version": srv.CLAIM_VERSION,
                        "seq": 1,
                        "claims": [
                            {
                                "id": 1,
                                "sender": "bob",
                                "kind": "loot",
                                "room": "d_7_f1",
                                "value": "sword",
                                "ts": time.time(),
                                "cost": 1,
                                "nonce": 1,
                            }
                        ],
                    },
                    handle,
                )
            assert srv.load_claims(dungeon_db) == ([], 1)
            print("DUNGEON_ROOM_OK")

            # A malformed room value must be rejected before the ROOMS
            # membership test, with the claim channel off or on.
            srv.CLAIMS_ENABLED = False
            try:
                for index, bad_room in enumerate(([], {}, ["market"], {"x": 1})):
                    path = os.path.join(tmp, f"bad_room_{index}.json")
                    with open(path, "w", encoding="utf-8") as handle:
                        json.dump(
                            {
                                "version": srv.CLAIM_VERSION,
                                "seq": 1,
                                "claims": [
                                    {
                                        "id": 1,
                                        "sender": "aria",
                                        "kind": "route",
                                        "room": bad_room,
                                        "value": "north",
                                        "ts": time.time(),
                                        "cost": 1,
                                        "nonce": 1,
                                    }
                                ],
                            },
                            handle,
                        )
                    assert srv.load_claims(path) == ([], 1), bad_room
            finally:
                srv.CLAIMS_ENABLED = True
            print("MALFORMED_ROOM_OK")

            # A failed save rolls back the whole operation and reports an
            # error. A retry after the writer recovers succeeds once.
            assert srv.save_claims(db) is True
            with open(db, "rb") as handle:
                claims_blob = handle.read()
            gold_before = aria.gold
            rows_before = len(srv.CLAIM_ROWS)
            seq_before = srv.CLAIM_SEQ
            treasury_before = (
                srv.tax_treasury,
                srv.tax_collected_lifetime,
                srv.tax_sunk_lifetime,
            )
            saved_claims_writer = srv.save_claims
            srv.save_claims = lambda *args, **kwargs: False
            try:
                inbox.clear()
                await srv.cmd_claim(
                    aria,
                    {"action": "send", "kind": "loot", "value": "sword", "worth": 100},
                )
            finally:
                srv.save_claims = saved_claims_writer
            assert texts(inbox) == ["The claim could not be saved; try again."], texts(
                inbox
            )
            assert aria.gold == gold_before, aria.gold
            assert len(srv.CLAIM_ROWS) == rows_before
            assert srv.CLAIM_SEQ == seq_before
            assert (
                srv.tax_treasury,
                srv.tax_collected_lifetime,
                srv.tax_sunk_lifetime,
            ) == treasury_before
            with open(db, "rb") as handle:
                assert handle.read() == claims_blob
            inbox.clear()
            await srv.cmd_claim(
                aria, {"action": "send", "kind": "loot", "value": "sword", "worth": 100}
            )
            assert inbox[-1]["action"] == "send"
            assert aria.gold == gold_before - 5, aria.gold
            assert srv.CLAIM_SEQ == seq_before + 1
            print("CLAIM_SAVE_FAILURE_OK")

            with open(trust_db, "rb") as handle:
                trust_blob = handle.read()
            trust_snapshot = copy.deepcopy(srv.TRUST_ROWS)
            reported_snapshot = set(srv._REPORTED_OUTCOMES)
            saved_trust_writer = srv.save_trust
            srv.save_trust = lambda *args, **kwargs: False
            try:
                inbox.clear()
                await srv.cmd_claim(
                    cid,
                    {"action": "outcome", "id": 1, "source": "aria", "honest": True},
                )
            finally:
                srv.save_trust = saved_trust_writer
            assert texts(inbox) == [
                "The outcome could not be saved; try again."
            ], texts(inbox)
            assert srv.TRUST_ROWS == trust_snapshot
            assert srv._REPORTED_OUTCOMES == reported_snapshot
            with open(trust_db, "rb") as handle:
                assert handle.read() == trust_blob
            inbox.clear()
            await srv.cmd_claim(
                cid, {"action": "outcome", "id": 1, "source": "aria", "honest": True}
            )
            assert inbox[-1]["action"] == "outcome"
            assert ("cid", 1) in srv._REPORTED_OUTCOMES
            assert srv._trust_score("cid", "aria") == 1.0
            print("TRUST_SAVE_FAILURE_OK")
        finally:
            for pl in players:
                unplayer(pl)
            for key in set(srv.SCORES) - score_keys:
                srv.SCORES.pop(key, None)
            for key, value in saved.items():
                setattr(srv, key, value)
            srv._rebuild_guild_index()


def test_trust_caps():
    saved_rows = srv.TRUST_ROWS
    saved_reported = set(srv._REPORTED_OUTCOMES)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "trust.json")
        try:
            srv.TRUST_ROWS = {}
            srv._trust_update("r0", "s", True)
            for i in range(1, 4097):
                srv._trust_update(f"r{i}", "s", True)
                srv._trust_update(f"r{i}", "s", True)
            for _ in range(10):
                srv._trust_update("r4096", "s", True)
            assert srv.save_trust(path)
            loaded = srv.load_trust(path)
            assert len(loaded) == 4096, len(loaded)
            assert "r0" not in loaded, "lowest-evidence receiver was kept"
            assert "r4096" in loaded
            srv.TRUST_ROWS = {}
            for j in range(65):
                for _ in range(j + 1):
                    srv._trust_update("rx", f"s{j}", True)
            assert srv.save_trust(path)
            loaded = srv.load_trust(path)
            assert len(loaded["rx"]) == 64, len(loaded["rx"])
            assert "s0" not in loaded["rx"] and "s64" in loaded["rx"], loaded["rx"]
        finally:
            srv.TRUST_ROWS = saved_rows
            srv._REPORTED_OUTCOMES.clear()
            srv._REPORTED_OUTCOMES.update(saved_reported)
    print("TRUST_CAPS_OK")


test_trust_caps()
asyncio.run(main())
print("ALL_CLAIM_TRUST_OK")

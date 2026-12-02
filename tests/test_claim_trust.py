"""Unverified claim channel and receiver trust tests (#627).

Run from the repo root:  python tests/test_claim_trust.py

The verified intel store is not touched here. These cases pin the default-off
gate, the sunk send cost, the versioned claim and trust stores, the query read
path, and the per-receiver trust updates. No live server is started.
"""

import asyncio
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
            assert srv.HANDLERS["claim"] is srv.cmd_claim
            assert "claim" not in srv.SCORE_ARG_EXTRACTORS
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

            # Receiver trust is keyed by receiver and source, never global.
            srv._trust_update("aria", "bob", True)
            assert srv._trust_score("aria", "bob") == 1.0
            srv._trust_update("aria", "bob", False)
            assert srv._trust_score("aria", "bob") == 0.5
            assert srv._trust_score("aria", "nobody") is None
            assert srv._trust_score("dana", "bob") is None
            inbox.clear()
            await srv.cmd_claim(
                aria, {"action": "outcome", "id": 1, "source": "Bob", "honest": True}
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

            # New state uses a new version with an empty fallback, not a block.
            with open(db, "w", encoding="utf-8") as handle:
                json.dump({"version": srv.CLAIM_VERSION + 1, "claims": []}, handle)
            assert srv.load_claims(db) == ([], 0)
            assert srv.save_claims(db) is True
            assert read_json(db)["version"] == srv.CLAIM_VERSION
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
            assert srv.save_trust(trust_db) is True
            assert read_json(trust_db)["version"] == srv.TRUST_VERSION
            print("STORE_VERSION_FALLBACK_OK")
        finally:
            for pl in players:
                unplayer(pl)
            for key in set(srv.SCORES) - score_keys:
                srv.SCORES.pop(key, None)
            for key, value in saved.items():
                setattr(srv, key, value)
            srv._rebuild_guild_index()


asyncio.run(main())
print("ALL_CLAIM_TRUST_OK")

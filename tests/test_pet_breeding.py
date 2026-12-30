"""Gated pet breeding and its consent and journal contracts (#304, #1284, #1285).

Run from the repo root:  python tests/test_pet_breeding.py

The command runs against in-memory players and companion stores. Every gate
is exercised through cmd_companion, so the refusal order is covered too. A
breeding offer must never move gold or create a pet; only acceptance may, and
it rechecks every gate before the journal records both file payloads.
"""

import asyncio
import contextlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import time

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, ROOT)

import server as srv  # noqa: E402
from ml import ml_env, pet_breeding  # noqa: E402

SAVED = {
    "send": srv.send,
    "players": dict(srv.COMPANION_PLAYERS),
    "scores": dict(srv.SCORES),
    "treasury": srv.tax_treasury,
    "collected": srv.tax_collected_lifetime,
    "sunk": srv.tax_sunk_lifetime,
    "comp_dirty": srv._companions_dirty,
    "score_dirty": srv._scores_dirty,
}

INBOX = []


async def _send(_player, msg):
    INBOX.append(msg)


srv.send = _send


def _player(name, pid, gold):
    pl = srv.Player(
        ws=None,
        id=pid,
        name=name,
        logged_in=True,
        gold=gold,
        room="town_square",
    )
    srv.players[pid] = pl
    srv.add_member(pl)
    return pl


def _drop(pl):
    srv.remove_member(pl)
    srv.players.pop(pl.id, None)


def _pet(owner, species="wolf", hp=None, traits=None, caps=None):
    spec = srv.COMPANIONS[species]
    rec = srv._normalize_companion_record(
        {
            "species": species,
            "name": spec.get("name", species),
            "level": 1,
            "hp": spec.get("base_hp", 20) if hp is None else hp,
            "traits": traits or {},
            "caps": caps or {},
        }
    )
    srv.COMPANION_PLAYERS[owner.name.lower()] = {
        "companions": [rec],
        "active": 0,
        "updated_at": 0.0,
    }
    return rec


def _offer(owner, partner):
    INBOX.clear()
    asyncio.run(srv.cmd_companion(owner, {"action": "breed", "target": partner.name}))
    return INBOX[0]


def _offer_id():
    return list(srv.BREED_OFFERS)[-1]


def _accept(target, oid=None):
    INBOX.clear()
    msg = {"action": "breed_accept"}
    if oid:
        msg["offer"] = oid
    asyncio.run(srv.cmd_companion(target, msg))
    return INBOX[0]


def _decline(target, oid=None):
    INBOX.clear()
    msg = {"action": "breed_decline"}
    if oid:
        msg["offer"] = oid
    asyncio.run(srv.cmd_companion(target, msg))
    return INBOX[0]


def _breed(owner, partner):
    first = _offer(owner, partner)
    if first["type"] == "error":
        return first
    return _accept(partner, _offer_id())


def _pair(pid, gold=200):
    for name in ("BreedOwnerA", "BreedOwnerB"):
        srv.SCORES.pop(name.lower(), None)
    first = _player("BreedOwnerA", pid, gold)
    second = _player("BreedOwnerB", pid + 1, gold)
    return first, second


def _clear(first, second):
    for pl in (first, second):
        srv.COMPANION_PLAYERS.pop(pl.name.lower(), None)
        srv.BREED_OFFERS.clear()
        _drop(pl)


def test_threshold_refusal():
    first, second = _pair(91001, 500)
    try:
        _pet(first, hp=5)
        _pet(second)
        msg = _breed(first, second)
        assert msg["type"] == "error" and "health to breed" in msg["text"], msg
        assert first.gold == 500 and second.gold == 500
        print("THRESHOLD_REFUSAL_OK")
    finally:
        _clear(first, second)


def test_unsynced_traits():
    first, second = _pair(91011, 500)
    try:
        _pet(first)
        _pet(second, traits={"pack_fervor": 0.2})
        msg = _breed(first, second)
        assert msg["type"] == "error" and "out of sync" in msg["text"], msg
        assert first.gold == 500 and second.gold == 500
        print("UNSYNCED_TRAITS_OK")
    finally:
        _clear(first, second)


def test_cap_refusal():
    first, second = _pair(91021, 500)
    try:
        lead = _pet(first)
        _pet(second)
        store = srv.COMPANION_PLAYERS[first.name.lower()]
        store["companions"] = [dict(lead) for _ in range(srv.COMPANION_MAX_PER_PLAYER)]
        msg = _breed(first, second)
        assert msg["type"] == "error" and "pet cap" in msg["text"], msg
        assert first.gold == 500 and second.gold == 500
        print("CAP_REFUSAL_OK")
    finally:
        _clear(first, second)


def test_offer_alone_has_no_effect():
    first, second = _pair(91025, 200)
    try:
        _pet(first)
        _pet(second, hp=16)
        srv.tax_treasury = 0.0
        msg = _offer(first, second)
        assert msg["type"] == "message" and "offer sent" in msg["text"], msg
        assert INBOX[-1]["type"] == "breed_offer", INBOX
        assert INBOX[-1]["offer"] == _offer_id(), INBOX
        assert INBOX[-1]["cost"] == 48, INBOX
        assert (first.gold, second.gold) == (200, 200)
        assert srv.tax_treasury == 0.0, srv.tax_treasury
        assert len(srv.COMPANION_PLAYERS[first.name.lower()]["companions"]) == 1
        assert not srv._load_breeding_journal(), "offer must not journal a breed"
        print("OFFER_ALONE_NO_EFFECT_OK")
    finally:
        _clear(first, second)


def test_decline_has_no_effect():
    first, second = _pair(91027, 200)
    try:
        _pet(first)
        _pet(second)
        srv.tax_treasury = 0.0
        _offer(first, second)
        msg = _decline(second, _offer_id())
        assert msg["type"] == "message" and "declined" in msg["text"], msg
        assert (first.gold, second.gold) == (200, 200)
        assert srv.tax_treasury == 0.0, srv.tax_treasury
        assert len(srv.COMPANION_PLAYERS[first.name.lower()]["companions"]) == 1
        assert not srv.BREED_OFFERS, srv.BREED_OFFERS
        assert _accept(second)["type"] == "error", INBOX
        print("DECLINE_NO_EFFECT_OK")
    finally:
        _clear(first, second)


def test_expired_offer_has_no_effect():
    first, second = _pair(91029, 200)
    try:
        _pet(first)
        _pet(second)
        srv.tax_treasury = 0.0
        _offer(first, second)
        srv.BREED_OFFERS[_offer_id()]["expires_at"] = time.time() - 1
        msg = _accept(second, _offer_id())
        assert msg["type"] == "error" and "No pending" in msg["text"], msg
        assert (first.gold, second.gold) == (200, 200)
        assert srv.tax_treasury == 0.0, srv.tax_treasury
        assert len(srv.COMPANION_PLAYERS[first.name.lower()]["companions"]) == 1
        assert not srv.BREED_OFFERS, srv.BREED_OFFERS
        print("EXPIRED_OFFER_NO_EFFECT_OK")
    finally:
        _clear(first, second)


def test_accept_revalidates_every_gate():
    first, second = _pair(91033, 500)
    try:
        lead = _pet(first)
        other = _pet(second, hp=16)
        srv.tax_treasury = 0.0
        _offer(first, second)
        oid = _offer_id()

        second.room = "elsewhere"
        msg = _accept(second, oid)
        assert msg["type"] == "error" and "same room" in msg["text"], msg
        second.room = first.room

        other["hp"] = 5
        msg = _accept(second, oid)
        assert msg["type"] == "error" and "health to breed" in msg["text"], msg
        other["hp"] = 16

        other["traits"]["pack_fervor"] = 0.0
        msg = _accept(second, oid)
        assert msg["type"] == "error" and "out of sync" in msg["text"], msg
        other["traits"]["pack_fervor"] = 1.0

        second.gold = 10
        msg = _accept(second, oid)
        assert msg["type"] == "error" and "Breeding costs" in msg["text"], msg
        second.gold = 500

        store = srv.COMPANION_PLAYERS[first.name.lower()]
        store["companions"] = [dict(lead) for _ in range(srv.COMPANION_MAX_PER_PLAYER)]
        msg = _accept(second, oid)
        assert msg["type"] == "error" and "pet cap" in msg["text"], msg
        store["companions"] = [lead]

        assert (first.gold, second.gold) == (500, 500)
        assert srv.tax_treasury == 0.0, srv.tax_treasury
        assert len(store["companions"]) == 1
        final = _accept(second, oid)
        assert final["type"] == "message" and "bred" in final["text"], final
        assert (first.gold, second.gold) == (460, 452)
        assert srv.tax_treasury == 88.0, srv.tax_treasury
        print("ACCEPT_REVALIDATES_OK")
    finally:
        _clear(first, second)


def test_cost_drift_refuses_acceptance():
    first, second = _pair(91035, 200)
    try:
        pet = _pet(first)
        _pet(second, hp=16)
        srv.tax_treasury = 0.0
        _offer(first, second)
        pet["hp"] = 16
        msg = _accept(second, _offer_id())
        assert msg["type"] == "error" and "costs changed" in msg["text"], msg
        assert (first.gold, second.gold) == (200, 200)
        assert srv.tax_treasury == 0.0, srv.tax_treasury
        assert len(srv.COMPANION_PLAYERS[first.name.lower()]["companions"]) == 1
        print("COST_DRIFT_REFUSAL_OK")
    finally:
        _clear(first, second)


def test_two_parent_cost_split():
    first, second = _pair(91031)
    try:
        _pet(first)
        _pet(second, hp=16)
        srv.tax_treasury = 0.0
        expected = (
            pet_breeding.parent_cost(26, 26),
            pet_breeding.parent_cost(16, 26),
        )
        assert expected == (40, 48), expected
        _offer(first, second)
        assert (first.gold, second.gold) == (200, 200)
        msg = _accept(second, _offer_id())
        assert msg["type"] == "message" and "bred" in msg["text"], msg
        assert (first.gold, second.gold) == (160, 152)
        assert srv.tax_treasury == 88.0, srv.tax_treasury
        assert "You paid 48g, BreedOwnerA paid 40g" in msg["text"], msg
        assert "You paid 40g, BreedOwnerB paid 48g" in INBOX[1]["text"], INBOX
        store = srv.COMPANION_PLAYERS[first.name.lower()]
        assert len(store["companions"]) == 2, store
        child = store["companions"][1]
        assert set(child["traits"]) == set(pet_breeding.DEFAULT_TRAIT_NAMES)
        assert all(0.0 <= value <= 1.0 for value in child["traits"].values())
        assert srv.SCORES[first.name.lower()]["breeding_gold_spent"] == 40
        assert srv.SCORES[second.name.lower()]["breeding_gold_spent"] == 48
        assert "traits" not in srv._companion_view(first)
        assert "caps" not in srv._companion_view(first)
        print("TWO_PARENT_COST_SPLIT_OK")
    finally:
        _clear(first, second)


def test_trait_blend_bounds():
    rng = random.Random(304)
    first = {"carry_beast": 0.9, "gentle_blessing": 0.1, "pack_fervor": 0.5}
    second = {"carry_beast": 0.1, "gentle_blessing": 0.9, "pack_fervor": 0.5}
    drifted = False
    for _ in range(500):
        child = pet_breeding.breed_traits(first, second, rng)
        assert set(child) == set(first), child
        assert all(0.0 <= value <= 1.0 for value in child.values()), child
        drifted |= any(abs(child[key] - 0.5) > 1e-9 for key in child)
    assert drifted, "mutation never changed a trait"
    parent_caps = {"max_activation": 2.0, "max_energy": 50.0}
    for _ in range(500):
        caps = pet_breeding.breed_caps(parent_caps, rng)
        for key, value in caps.items():
            lo, hi = pet_breeding.CAP_HARD_BOUNDS[key]
            assert lo <= value <= hi, caps
    print("TRAIT_BLEND_BOUNDS_OK")


def test_traits_drive_passives():
    full = srv.COMPANION_WOLF_ATTACK_MULT
    half = srv._companion_attack_mult(
        {"species": "wolf", "traits": {"pack_fervor": 0.5}}
    )
    assert half == 1.0 + (full - 1.0) * 0.5, half
    assert srv._companion_attack_mult({"species": "wolf"}) == full
    print("TRAITS_DRIVE_PASSIVES_OK")


def test_version_migration_and_reload():
    assert srv.COMPANION_VERSION == 2, srv.COMPANION_VERSION
    assert srv.COMPANION_LOADABLE_VERSIONS == (2,)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "companions.json")
        legacy = {
            "version": 1,
            "players": {
                "legacy": {
                    "companions": [
                        {
                            "species": "wolf",
                            "name": "Wolf",
                            "level": 1,
                            "hp": 26,
                            "acquired_at": 1.0,
                        }
                    ],
                    "active": 0,
                }
            },
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(legacy, handle)
        assert srv.load_companions(path) == {}, "version 1 record was loaded"
        print("VERSION_ONE_REFUSED_OK")

        current = dict(legacy, version=2)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(current, handle)
        loaded = srv.load_companions(path)
        rec = loaded["legacy"]["companions"][0]
        assert set(rec["traits"]) == set(pet_breeding.DEFAULT_TRAIT_NAMES)
        assert all(value == 1.0 for value in rec["traits"].values()), rec
        assert rec["caps"] == pet_breeding.DEFAULT_CAPS, rec
        print("VERSION_TWO_DEFAULTS_OK")

        saved = srv.COMPANION_PLAYERS
        srv.COMPANION_PLAYERS = loaded
        try:
            assert srv.save_companions(path)
            reloaded = srv.load_companions(path)
            again = reloaded["legacy"]["companions"][0]
            assert again["traits"] == rec["traits"], again
            assert again["caps"] == rec["caps"], again
        finally:
            srv.COMPANION_PLAYERS = saved
        print("RESTART_RELOAD_OK")


def _isolate_journal(tmp):
    saved = (
        srv.SCORES_FILE,
        srv.COMPANIONS_FILE,
        srv.BREED_JOURNAL_FILE,
        srv.BREED_JOURNAL_ORDER,
        dict(srv.SCORES),
        dict(srv.COMPANION_PLAYERS),
        srv.tax_treasury,
        srv.tax_collected_lifetime,
        srv.tax_sunk_lifetime,
        srv._scores_dirty,
        srv._companions_dirty,
    )
    srv.SCORES_FILE = os.path.join(tmp, "scores.json")
    srv.COMPANIONS_FILE = os.path.join(tmp, "companions.json")
    srv.BREED_JOURNAL_FILE = os.path.join(tmp, "breeding_journal.json")
    return saved


def _restore_journal(saved):
    (
        srv.SCORES_FILE,
        srv.COMPANIONS_FILE,
        srv.BREED_JOURNAL_FILE,
        srv.BREED_JOURNAL_ORDER,
        scores,
        companions,
        srv.tax_treasury,
        srv.tax_collected_lifetime,
        srv.tax_sunk_lifetime,
        srv._scores_dirty,
        srv._companions_dirty,
    ) = saved
    srv.SCORES.clear()
    srv.SCORES.update(scores)
    srv.COMPANION_PLAYERS.clear()
    srv.COMPANION_PLAYERS.update(companions)


def _reload_split_state():
    srv.SCORES = srv.load_scores()
    srv.COMPANION_PLAYERS = srv.load_companions()


def _journal_state():
    with open(srv.BREED_JOURNAL_FILE, encoding="utf-8") as f:
        return json.load(f)


def _file_payload(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {} if default is None else default


def test_journal_both_write_orders():
    with tempfile.TemporaryDirectory() as tmp:
        saved = _isolate_journal(tmp)
        try:
            for oid, order in enumerate(("scores_first", "companions_first")):
                srv.BREED_JOURNAL_ORDER = order
                first = _player(f"JournalOwnerA{oid}", 93000 + oid * 2, 200)
                second = _player(f"JournalOwnerB{oid}", 93001 + oid * 2, 200)
                try:
                    _pet(first)
                    _pet(second, hp=16)
                    srv.tax_treasury = 0.0
                    _offer(first, second)
                    assert _accept(second, _offer_id())["type"] == "message"
                    scores = _file_payload(srv.SCORES_FILE)["scores"]
                    pets = _file_payload(srv.COMPANIONS_FILE)["players"]
                    assert scores[first.name.lower()]["breeding_gold_spent"] == 40
                    assert scores[second.name.lower()]["breeding_gold_spent"] == 48
                    assert len(pets[first.name.lower()]["companions"]) == 2, pets
                    assert srv.tax_treasury == 88.0, srv.tax_treasury
                    entries = _journal_state()["entries"]
                    assert entries and all(
                        e["state"] == "done" for e in entries
                    ), entries
                finally:
                    _clear(first, second)
            print("JOURNAL_BOTH_ORDERS_OK")
        finally:
            _restore_journal(saved)


def test_breeding_commit_uses_store_policy():
    """A breed saves through the stores, so the window and on_saved hold (#1586)."""
    with tempfile.TemporaryDirectory() as tmp:
        saved = _isolate_journal(tmp)
        saved_rotation = srv._last_scores_backup_rotation
        real_on_saved = srv._SCORES_STORE.adapter.on_saved
        on_saved_calls = []
        first = _player("StoreBreedA", 93500, 200)
        second = _player("StoreBreedB", 93501, 200)
        try:
            assert srv.save_scores()
            assert srv.save_companions()
            srv._last_scores_backup_rotation = time.time()
            assert not os.path.exists(srv.SCORES_FILE + ".1")
            srv._SCORES_STORE.adapter.on_saved = lambda: on_saved_calls.append(1)
            _pet(first)
            _pet(second, hp=16)
            _offer(first, second)
            assert _accept(second, _offer_id())["type"] == "message"
            assert not os.path.exists(
                srv.SCORES_FILE + ".1"
            ), "a breed rotated the scores backup inside the window"
            assert on_saved_calls, "the breeding commit skipped on_saved"
        finally:
            srv._SCORES_STORE.adapter.on_saved = real_on_saved
            srv._last_scores_backup_rotation = saved_rotation
            _clear(first, second)
            _restore_journal(saved)
    print("BREED_STORE_POLICY_OK")


def test_journal_one_sided_failure_and_recovery():
    for failed_path in ("scores", "companions"):
        with tempfile.TemporaryDirectory() as tmp:
            saved = _isolate_journal(tmp)
            first = _player("CrashOwnerA", 93100, 200)
            second = _player("CrashOwnerB", 93101, 200)
            writer = srv._atomic_json_write
            try:
                _pet(first)
                _pet(second, hp=16)
                srv.tax_treasury = 0.0
                assert srv.save_scores()
                assert srv.save_companions()
                target = (
                    srv.SCORES_FILE if failed_path == "scores" else srv.COMPANIONS_FILE
                )

                def failing(path, payload, generations=1, target=target, writer=writer):
                    if os.path.abspath(path) == os.path.abspath(target):
                        return False
                    return writer(path, payload, generations)

                srv._atomic_json_write = failing
                _offer(first, second)
                msg = _accept(second, _offer_id())
                assert msg["type"] == "error", msg
                pending = [
                    e for e in _journal_state()["entries"] if e["state"] == "pending"
                ]
                assert len(pending) == 1, pending
                _reload_split_state()
                if failed_path == "scores":
                    behind = _file_payload(srv.SCORES_FILE).get("scores", {})
                    assert not behind.get(first.name.lower(), {}).get(
                        "breeding_gold_spent"
                    ), "scores should be behind"
                    assert (
                        len(
                            _file_payload(srv.COMPANIONS_FILE)["players"][
                                first.name.lower()
                            ]["companions"]
                        )
                        == 2
                    )
                else:
                    assert (
                        _file_payload(srv.SCORES_FILE)["scores"][first.name.lower()][
                            "breeding_gold_spent"
                        ]
                        == 40
                    )
                    stale_pets = _file_payload(srv.COMPANIONS_FILE).get("players", {})
                    assert (
                        len(
                            stale_pets.get(first.name.lower(), {}).get("companions", [])
                        )
                        == 1
                    )
                srv.SCORES["bystander"] = {
                    "display_name": "Bystander",
                    "breeding_gold_spent": 7,
                    "last_seen": 1.0,
                }
                srv.COMPANION_PLAYERS["bystander"] = {
                    "companions": [
                        srv._normalize_companion_record(
                            {"species": "wolf", "name": "Wolf", "level": 1, "hp": 26}
                        )
                    ],
                    "active": 0,
                    "updated_at": 1.0,
                }
                srv._atomic_json_write = writer
                assert srv.reconcile_breeding_journal() == 1
                assert srv.reconcile_breeding_journal() == 0
                scores = _file_payload(srv.SCORES_FILE)["scores"]
                pets = _file_payload(srv.COMPANIONS_FILE)["players"]
                assert scores[first.name.lower()]["breeding_gold_spent"] == 40, scores
                assert scores[second.name.lower()]["breeding_gold_spent"] == 48, scores
                assert len(pets[first.name.lower()]["companions"]) == 2, pets
                assert scores["bystander"]["breeding_gold_spent"] == 7, scores
                assert len(pets["bystander"]["companions"]) == 1, pets
                assert srv.tax_treasury == 88.0, srv.tax_treasury
                assert all(
                    e["state"] == "done" for e in _journal_state()["entries"]
                ), _journal_state()
            finally:
                srv._atomic_json_write = writer
                _clear(first, second)
                _restore_journal(saved)
            print(f"JOURNAL_RECOVERY_{failed_path.upper()}_OK")


def test_startup_reconciliation_restores_treasury():
    with tempfile.TemporaryDirectory() as tmp:
        txid = "startup_reconcile_tx"
        entry = {
            "id": txid,
            "state": "pending",
            "created_at": 1.0,
            "order": "scores_first",
            "sender": "startera",
            "target": "starterb",
            "sender_cost": 40,
            "target_cost": 40,
            "treasury": {
                "tax_treasury": 123.0,
                "tax_collected_lifetime": 0.0,
                "tax_sunk_lifetime": 0.0,
            },
            "child": {
                "species": "wolf",
                "name": "Wolf",
                "level": 1,
                "hp": 26,
                "acquired_at": 1.0,
                "breed_tx": txid,
            },
        }
        with open(
            os.path.join(tmp, "breeding_journal.json"), "w", encoding="utf-8"
        ) as f:
            json.dump({"version": srv.BREED_JOURNAL_VERSION, "entries": [entry]}, f)
        with open(os.path.join(tmp, "scores.json"), "w", encoding="utf-8") as f:
            json.dump({"version": srv.SCORES_VERSION, "scores": {}}, f)
        with open(os.path.join(tmp, "companions.json"), "w", encoding="utf-8") as f:
            json.dump({"version": srv.COMPANION_VERSION, "players": {}}, f)
        env = dict(os.environ)
        env["TEXTMMO_DATA_DIR"] = tmp
        env["PYTHONPATH"] = ROOT
        script = (
            "import json, server as s; "
            "print(s.tax_treasury, s.tax_collected_lifetime, s.tax_sunk_lifetime); "
            "print(json.load(open(s.BREED_JOURNAL_FILE))['entries'][0]['state'])"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=os.path.dirname(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        assert lines[-2:] == ["123.0 0.0 0.0", "done"], result.stdout
        print("STARTUP_RECONCILIATION_OK")


def test_blocked_state_files_keep_their_bytes():
    for path_kind, version in (("scores", 2), ("companions", 99)):
        with tempfile.TemporaryDirectory() as tmp:
            txid = f"blocked_{path_kind}_tx"
            entry = {
                "id": txid,
                "state": "pending",
                "created_at": 1.0,
                "order": "scores_first",
                "sender": "blockeda",
                "target": "blockedb",
                "sender_cost": 40,
                "target_cost": 48,
                "treasury": {
                    "tax_treasury": 88.0,
                    "tax_collected_lifetime": 88.0,
                    "tax_sunk_lifetime": 0.0,
                },
                "child": {
                    "species": "wolf",
                    "name": "Wolf",
                    "level": 1,
                    "hp": 26,
                    "acquired_at": 1.0,
                    "breed_tx": txid,
                },
            }
            with open(
                os.path.join(tmp, "breeding_journal.json"), "w", encoding="utf-8"
            ) as f:
                json.dump({"version": srv.BREED_JOURNAL_VERSION, "entries": [entry]}, f)
            scores_path = os.path.join(tmp, "scores.json")
            companions_path = os.path.join(tmp, "companions.json")
            victim = {"display_name": "Victim", "gold_bank": 999}
            if path_kind == "scores":
                blocked = scores_path
                with open(blocked, "w", encoding="utf-8") as f:
                    json.dump({"version": version, "scores": {"victim": victim}}, f)
                with open(companions_path, "w", encoding="utf-8") as f:
                    json.dump({"version": srv.COMPANION_VERSION, "players": {}}, f)
                expected_flags = "True False"
            else:
                blocked = companions_path
                with open(blocked, "w", encoding="utf-8") as f:
                    json.dump({"version": version, "players": {"victim": victim}}, f)
                with open(scores_path, "w", encoding="utf-8") as f:
                    json.dump({"version": srv.SCORES_VERSION, "scores": {}}, f)
                expected_flags = "False True"
            with open(blocked, "rb") as f:
                before = f.read()
            env = dict(os.environ)
            env["TEXTMMO_DATA_DIR"] = tmp
            env["PYTHONPATH"] = ROOT
            script = (
                "import json, server as s; "
                "print(s.SCORES_FILE_BLOCKED, s.COMPANION_FILE_BLOCKED); "
                "print(json.load(open(s.BREED_JOURNAL_FILE))['entries'][0]['state'])"
            )
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=os.path.dirname(ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr
            lines = [line for line in result.stdout.splitlines() if line.strip()]
            assert lines[-2:] == [expected_flags, "pending"], result.stdout
            with open(blocked, "rb") as f:
                assert f.read() == before, f"{path_kind} file was rewritten"
            print(f"BLOCKED_{path_kind.upper()}_BYTES_OK")


def test_pending_entries_survive_the_bound():
    with tempfile.TemporaryDirectory() as tmp:
        saved = _isolate_journal(tmp)
        try:
            for i in range(16):
                child = srv._normalize_companion_record(
                    {
                        "species": "wolf",
                        "name": "Wolf",
                        "level": 1,
                        "hp": 26,
                        "breed_tx": f"pending_tx_{i:02d}",
                    }
                )
                assert srv.begin_breeding_journal(
                    f"pending_tx_{i:02d}",
                    f"sender{i}",
                    f"target{i}",
                    40,
                    48,
                    (100.0 + i, 0.0, 0.0),
                    child,
                    "scores_first",
                )
            assert (
                srv.begin_breeding_journal(
                    "pending_tx_16",
                    "sender16",
                    "target16",
                    40,
                    48,
                    (116.0, 0.0, 0.0),
                    child,
                    "scores_first",
                )
                is None
            )
            rows = _journal_state()["entries"]
            assert len(rows) == 16, rows
            assert [row["id"] for row in rows] == [
                f"pending_tx_{i:02d}" for i in range(16)
            ], rows
            assert all(row["state"] == "pending" for row in rows), rows
            assert "sender16" not in srv.SCORES, srv.SCORES
            assert srv.reconcile_breeding_journal() == 16
            scores = _file_payload(srv.SCORES_FILE)["scores"]
            pets = _file_payload(srv.COMPANIONS_FILE)["players"]
            for i in range(16):
                assert scores[f"sender{i}"]["breeding_gold_spent"] == 40, scores
                assert len(pets[f"sender{i}"]["companions"]) == 1, pets
                assert pets[f"sender{i}"]["companions"][0]["breed_tx"] == (
                    f"pending_tx_{i:02d}"
                ), pets
            assert "sender16" not in scores, scores
            assert srv.tax_treasury == 115.0, srv.tax_treasury
            assert all(
                row["state"] == "done" for row in _journal_state()["entries"]
            ), _journal_state()
            print("PENDING_ENTRIES_NOT_DROPPED_OK")
        finally:
            _restore_journal(saved)


_RESTART_BREED_SCRIPT = """
import asyncio, json, sys
sys.path.insert(0, %r)
import server as s
async def send(*_args):
    pass
s.send = send
def player(pid, name):
    return s.Player(
        ws=None, id=pid, name=name, logged_in=True, gold=200, room="town_square"
    )
a = player(1, "ReplayOwnerA")
b = player(2, "ReplayOwnerB")
s.players[1], s.players[2] = a, b
s.add_member(a)
s.add_member(b)
for pl in (a, b):
    spec = s.COMPANIONS["wolf"]
    rec = s._normalize_companion_record({
        "species": "wolf", "name": spec.get("name", "wolf"), "level": 1,
        "hp": spec.get("base_hp", 20), "traits": {}, "caps": {},
    })
    s.COMPANION_PLAYERS[pl.name.lower()] = {
        "companions": [rec], "active": 0, "updated_at": 0.0,
    }
asyncio.run(s.cmd_companion(a, {"action": "breed", "target": b.name}))
oid = list(s.BREED_OFFERS)[-1]
asyncio.run(s.cmd_companion(b, {"action": "breed_accept", "offer": oid}))
print(json.dumps(s.COMPANION_PLAYERS["replayownera"]["companions"][-1]["traits"]))
"""


def test_breeding_keeps_world_rng_and_replays():
    first, second = _pair(94001, 200)
    saved_rng = random.getstate()
    try:
        _pet(first)
        _pet(second)
        random.seed(900)
        before = random.getstate()
        expected = random.randint(1, 100)
        random.setstate(before)
        assert _breed(first, second)["type"] == "message"
        assert random.getstate() == before, "breed drew from the world RNG"
        assert random.randint(1, 100) == expected, "breed shifted the next world roll"
        traits = srv.COMPANION_PLAYERS[first.name.lower()]["companions"][-1]["traits"]
        assert any(value != 1.0 for value in traits.values()), traits

        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ)
            env["TEXTMMO_DATA_DIR"] = os.path.join(tmp, "restart")
            os.makedirs(env["TEXTMMO_DATA_DIR"])
            env["PYTHONPATH"] = ROOT
            env["TEXTMMO_GM_SEED"] = str(srv.WORLD_SEED)
            result = subprocess.run(
                [sys.executable, "-c", _RESTART_BREED_SCRIPT % ROOT],
                cwd=os.path.dirname(ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr
            replayed = json.loads(result.stdout.strip().splitlines()[-1])
            assert replayed == traits, (replayed, traits)
        print("BREED_WORLD_RNG_ISOLATION_OK")
    finally:
        random.setstate(saved_rng)
        _clear(first, second)


def test_later_done_breed_keeps_treasury_after_replay():
    with tempfile.TemporaryDirectory() as tmp:
        saved = _isolate_journal(tmp)
        writer = srv._atomic_json_write
        names = ("ReplayOwnerA", "ReplayOwnerB", "ReplayOwnerC", "ReplayOwnerD")
        players = [_player(name, 94200 + i, 500) for i, name in enumerate(names)]
        first, second, third, fourth = players
        try:
            _pet(first)
            _pet(second, hp=16)
            _pet(third)
            _pet(fourth, hp=16)
            srv.tax_treasury = 0.0
            assert srv.save_scores()
            assert srv.save_companions()

            def fail_scores(path, payload, generations=1):
                if os.path.abspath(path) == os.path.abspath(srv.SCORES_FILE):
                    return False
                return writer(path, payload, generations)

            srv._atomic_json_write = fail_scores
            _offer(first, second)
            assert _accept(second, _offer_id())["type"] == "error"
            srv._atomic_json_write = writer
            _offer(third, fourth)
            assert _accept(fourth, _offer_id())["type"] == "message"

            states = [entry["state"] for entry in srv._load_breeding_journal()]
            assert states == ["pending", "done"], states
            assert srv.tax_treasury == 176.0, srv.tax_treasury

            srv.tax_treasury = float(srv.WORLD_SEED)
            srv.tax_collected_lifetime = 0.0
            srv.tax_sunk_lifetime = 0.0
            _reload_split_state()
            assert srv.reconcile_breeding_journal() == 1
            assert srv.tax_treasury == 176.0, srv.tax_treasury

            scores = _file_payload(srv.SCORES_FILE)["scores"]
            pets = _file_payload(srv.COMPANIONS_FILE)["players"]
            spent = [scores[pl.name.lower()]["breeding_gold_spent"] for pl in players]
            assert spent == [40, 48, 40, 48], spent
            counts = [len(pets[pl.name.lower()]["companions"]) for pl in players]
            assert counts == [2, 1, 2, 1], counts
            assert all(
                entry["state"] == "done" for entry in srv._load_breeding_journal()
            ), srv._load_breeding_journal()
            print("LATER_DONE_BREED_TREASURY_OK")
        finally:
            srv._atomic_json_write = writer
            for pl in players:
                srv.SCORES.pop(pl.name.lower(), None)
            _clear(first, second)
            _clear(third, fourth)
            _restore_journal(saved)


def test_lineage_snapshot():
    srv._atomic_json_write(
        srv.BREED_JOURNAL_FILE,
        {
            "version": srv.BREED_JOURNAL_VERSION,
            "entries": [
                {
                    "id": "tx1",
                    "state": "done",
                    "created_at": 1.0,
                    "sender": "alice",
                    "target": "bob",
                    "child": {"breed_tx": "tx1"},
                },
                {
                    "id": "tx2",
                    "state": "done",
                    "created_at": 2.0,
                    "sender": "alice",
                    "target": "carol",
                    "child": {"breed_tx": "tx2"},
                },
                {
                    "id": "tx3",
                    "state": "pending",
                    "created_at": 3.0,
                    "sender": "dave",
                    "target": "erin",
                    "child": {"breed_tx": "tx3"},
                },
                {
                    "id": "tx4",
                    "state": "done",
                    "created_at": 4.0,
                    "sender": "bob",
                    "target": "erin",
                    "child": {"breed_tx": "tx4"},
                },
            ],
        },
        generations=0,
    )
    shot = srv._companion_lineage_snapshot()
    assert shot["breeds"] == 3, shot
    assert shot["parents"] == 4, shot
    assert shot["max_depth"] == 2, shot
    assert shot["depth"] == [
        {"depth": 1, "offspring": 2},
        {"depth": 2, "offspring": 1},
    ], shot
    assert shot["prolific"] == [
        {"parent": "alice", "offspring": 2},
        {"parent": "bob", "offspring": 2},
        {"parent": "carol", "offspring": 1},
        {"parent": "erin", "offspring": 1},
    ], shot
    assert srv.world_snapshot()["companion_lineage"] == shot
    assert len(srv._load_breeding_journal()) == 4, "snapshot changed the journal"
    print("LINEAGE_SNAPSHOT_OK")


def test_newest_treasury_survives_pruning():
    with tempfile.TemporaryDirectory() as tmp:
        saved = _isolate_journal(tmp)
        try:

            def entry(eid, state, created, treasury):
                return {
                    "id": eid,
                    "state": state,
                    "created_at": created,
                    "sender": "alice",
                    "target": "bob",
                    "sender_cost": 1,
                    "target_cost": 1,
                    "treasury": {
                        "tax_treasury": treasury,
                        "tax_collected_lifetime": treasury,
                        "tax_sunk_lifetime": 0.0,
                    },
                    "child": {"species": "wolf", "breed_tx": eid},
                }

            entries = [
                entry(f"p{i}", "pending", float(i), 100.0 + i) for i in range(16)
            ]
            entries.append(entry("newest-done", "done", 100.0, 9999.0))
            assert srv._write_breeding_journal(entries)
            journal = srv._load_breeding_journal()
            assert any(row["id"] == "newest-done" for row in journal), journal
            newest = srv._newest_breeding_treasury(journal)
            assert newest["tax_treasury"] == 9999.0, newest
            print("BREED_NEWEST_TREASURY_OK")
        finally:
            _restore_journal(saved)


def test_lineage_survives_journal_compaction():
    with tempfile.TemporaryDirectory() as tmp:
        saved = _isolate_journal(tmp)
        try:
            assert srv.save_scores()
            assert srv.save_companions()
            total = srv.BREED_JOURNAL_MAX_ENTRIES + 1
            for i in range(total):
                txid = f"lineage_compact_tx_{i:02d}"
                child = srv._normalize_companion_record(
                    {
                        "species": "wolf",
                        "name": "Wolf",
                        "level": 1,
                        "hp": 26,
                        "breed_tx": txid,
                    }
                )
                parent = "lineage-root" if i == 0 else f"lineage-player-{i - 1:02d}"
                assert srv.begin_breeding_journal(
                    txid,
                    f"lineage-player-{i:02d}",
                    parent,
                    1,
                    1,
                    (0.0, 0.0, 0.0),
                    child,
                    "scores_first",
                )
                assert srv.commit_breeding_journal(txid)
                assert srv.finish_breeding_journal(txid)

            state = _journal_state()
            assert len(state["entries"]) == srv.BREED_JOURNAL_MAX_ENTRIES, state
            summary = state["lineage"]
            assert set(summary) == {
                "version",
                "breeds",
                "max_depth",
                "depth",
                "parents",
                "owner_depth",
            }, summary
            assert summary["version"] == srv.LINEAGE_SUMMARY_VERSION
            assert summary["breeds"] == total - srv.BREED_JOURNAL_MAX_ENTRIES, summary

            shot = srv._companion_lineage_snapshot()
            assert shot == srv.world_snapshot()["companion_lineage"]
            assert shot["breeds"] == total, shot
            assert shot["depth"] == [
                {"depth": depth, "offspring": 1} for depth in range(1, total + 1)
            ], shot
            assert shot["max_depth"] == total, shot
            assert shot["parents"] == total + 1, shot
            assert len(shot["prolific"]) == 10, shot
            assert all(row["offspring"] == 2 for row in shot["prolific"]), shot

            env = dict(os.environ)
            env["TEXTMMO_DATA_DIR"] = tmp
            env["PYTHONPATH"] = ROOT
            script = (
                "import json, server as s; "
                "print(json.dumps(s.world_snapshot()['companion_lineage']))"
            )
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=os.path.dirname(ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout.strip().splitlines()[-1]) == shot
            assert srv.reconcile_breeding_journal() == 0
            assert srv._companion_lineage_snapshot() == shot
        finally:
            _restore_journal(saved)
        print("LINEAGE_COMPACTION_RESTART_OK")


def test_newer_lineage_summary_is_not_reset():
    # #2390: a nested summary version from a newer build blocks the next
    # write instead of being replaced with an empty one.
    with tempfile.TemporaryDirectory() as tmp:
        saved = _isolate_journal(tmp)
        was_blocked = srv.BREED_JOURNAL_FILE_BLOCKED
        try:
            srv._set_breed_journal_blocked(False)
            payload = {
                "version": srv.BREED_JOURNAL_VERSION,
                "entries": [],
                "lineage": {
                    "version": srv.LINEAGE_SUMMARY_VERSION + 1,
                    "breeds": 42,
                    "max_depth": 7,
                    "depth": {},
                    "parents": {},
                    "owner_depth": {},
                },
            }
            with open(srv.BREED_JOURNAL_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            with open(srv.BREED_JOURNAL_FILE, "rb") as f:
                before = f.read()
            base, _facts, _entries = srv._lineage_state(payload)
            assert srv.BREED_JOURNAL_FILE_BLOCKED, "a newer summary did not block"
            assert base["breeds"] == 0, base
            assert srv._write_breeding_journal([]) is False, "the file was rewritten"
            with open(srv.BREED_JOURNAL_FILE, "rb") as f:
                assert f.read() == before, "the newer summary was overwritten"
        finally:
            srv._set_breed_journal_blocked(was_blocked)
            _restore_journal(saved)
    print("LINEAGE_FORWARD_VERSION_OK")


def test_newer_lineage_summary_warns_once():
    # #2491: the blocked-journal warning must not repeat on every snapshot.
    was_blocked = srv.BREED_JOURNAL_FILE_BLOCKED
    try:
        srv._set_breed_journal_blocked(False)
        payload = {
            "version": srv.BREED_JOURNAL_VERSION,
            "entries": [],
            "lineage": {
                "version": srv.LINEAGE_SUMMARY_VERSION + 1,
                "breeds": 42,
                "max_depth": 7,
                "depth": {},
                "parents": {},
                "owner_depth": {},
            },
        }
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            srv._lineage_state(payload)
            srv._lineage_state(payload)
            srv._lineage_state(payload)
        text = out.getvalue()
        assert text.count("is newer than supported") == 1, text
    finally:
        srv._set_breed_journal_blocked(was_blocked)
    print("LINEAGE_WARN_ONCE_OK")


def test_lineage_uses_entry_time_order():
    with tempfile.TemporaryDirectory() as tmp:
        saved = _isolate_journal(tmp)
        try:
            entries = [
                {
                    "id": "txA",
                    "state": "pending",
                    "created_at": 1.0,
                    "sender": "alice",
                    "target": "bob",
                    "child": {"breed_tx": "txA"},
                },
                {
                    "id": "txB",
                    "state": "pending",
                    "created_at": 2.0,
                    "sender": "carol",
                    "target": "alice",
                    "child": {"breed_tx": "txB"},
                },
            ]
            srv._atomic_json_write(
                srv.BREED_JOURNAL_FILE,
                {"version": srv.BREED_JOURNAL_VERSION, "entries": entries},
                generations=0,
            )
            assert srv.finish_breeding_journal("txB")
            assert srv.finish_breeding_journal("txA")
            shot = srv._companion_lineage_snapshot()
            assert shot["breeds"] == 2, shot
            assert shot["max_depth"] == 2, shot
            assert shot["depth"] == [
                {"depth": 1, "offspring": 1},
                {"depth": 2, "offspring": 1},
            ], shot
        finally:
            _restore_journal(saved)
        print("LINEAGE_TIME_ORDER_OK")


def test_lineage_reflects_pending_state():
    with tempfile.TemporaryDirectory() as tmp:
        saved = _isolate_journal(tmp)
        try:
            child = srv._normalize_companion_record(
                {
                    "species": "wolf",
                    "name": "Wolf",
                    "level": 1,
                    "hp": 26,
                    "breed_tx": "pending_tx",
                }
            )
            assert srv.begin_breeding_journal(
                "pending_tx",
                "alice",
                "bob",
                1,
                1,
                (0.0, 0.0, 0.0),
                child,
                "scores_first",
            )
            assert srv.finish_breeding_journal("pending_tx")
            assert srv._companion_lineage_snapshot()["breeds"] == 1
            assert srv.finish_breeding_journal("pending_tx", done=False)
            assert srv._companion_lineage_snapshot()["breeds"] == 0
            assert srv.finish_breeding_journal("pending_tx")
            assert srv._companion_lineage_snapshot()["breeds"] == 1
        finally:
            _restore_journal(saved)
        print("LINEAGE_PENDING_STATE_OK")


def test_lineage_pending_finishes_after_compaction():
    with tempfile.TemporaryDirectory() as tmp:
        saved = _isolate_journal(tmp)
        try:
            assert srv.save_scores()
            assert srv.save_companions()

            def entry(txid, state, created_at, sender, target):
                return {
                    "id": txid,
                    "state": state,
                    "created_at": created_at,
                    "order": "scores_first",
                    "sender": sender,
                    "target": target,
                    "sender_cost": 1,
                    "target_cost": 1,
                    "treasury": {
                        "tax_treasury": 0.0,
                        "tax_collected_lifetime": 0.0,
                        "tax_sunk_lifetime": 0.0,
                    },
                    "child": srv._normalize_companion_record(
                        {
                            "species": "wolf",
                            "name": "Wolf",
                            "level": 1,
                            "hp": 26,
                            "breed_tx": txid,
                        }
                    ),
                }

            # The first newer row was already folded while the older row was
            # pending. The oldest done row is kept, not the one just finished.
            newer = [
                entry(
                    f"new_{i:02d}",
                    "done",
                    float(i + 1),
                    "b" if i == 1 else f"sender{i:02d}",
                    "a" if i == 1 else f"target{i:02d}",
                )
                for i in range(1, 17)
            ]
            first_fact = srv._lineage_fact(newer[0])
            payload = {
                "version": srv.BREED_JOURNAL_VERSION,
                "entries": [entry("old", "pending", 1.0, "a", "a")] + newer[1:],
                "lineage": {
                    "version": srv.LINEAGE_SUMMARY_VERSION,
                    "breeds": 1,
                    "max_depth": 1,
                    "depth": {"1": 1},
                    "parents": {"b": 1, "a": 1},
                    "owner_depth": {"b": 1},
                },
                "lineage_rows": [first_fact],
            }
            srv._atomic_json_write(srv.BREED_JOURNAL_FILE, payload, generations=0)

            assert srv.reconcile_breeding_journal() == 1
            state = _journal_state()
            assert len(state["entries"]) == srv.BREED_JOURNAL_MAX_ENTRIES, state
            shot = srv._companion_lineage_snapshot()
            assert shot["breeds"] == 17, shot
            assert shot["max_depth"] == 2, shot
            assert shot["depth"] == [
                {"depth": 1, "offspring": 16},
                {"depth": 2, "offspring": 1},
            ], shot

            env = dict(os.environ)
            env["TEXTMMO_DATA_DIR"] = tmp
            env["PYTHONPATH"] = ROOT
            script = (
                "import json, server as s; "
                "print(json.dumps(s.world_snapshot()['companion_lineage']))"
            )
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=os.path.dirname(ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout.strip().splitlines()[-1]) == shot
        finally:
            _restore_journal(saved)
        print("LINEAGE_LATE_PENDING_DEPTH_OK")


def test_observation_contract():
    assert ml_env.OBS_SIZE == 228, ml_env.OBS_SIZE
    assert ml_env.N_ACTIONS == 69, ml_env.N_ACTIONS
    assert ml_env.PROTOCOL_VERSION == 2, ml_env.PROTOCOL_VERSION
    assert srv.PROTOCOL_VERSION == 2, srv.PROTOCOL_VERSION
    print("OBSERVATION_CONTRACT_OK")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        scores_file = srv.SCORES_FILE
        companions_file = srv.COMPANIONS_FILE
        journal_file = srv.BREED_JOURNAL_FILE
        srv.SCORES_FILE = os.path.join(tmp, "scores.json")
        srv.COMPANIONS_FILE = os.path.join(tmp, "companions.json")
        srv.BREED_JOURNAL_FILE = os.path.join(tmp, "breeding_journal.json")
        srv.SCORES.clear()
        srv.COMPANION_PLAYERS.clear()
        try:
            test_threshold_refusal()
            test_unsynced_traits()
            test_cap_refusal()
            test_offer_alone_has_no_effect()
            test_cost_drift_refuses_acceptance()
            test_decline_has_no_effect()
            test_expired_offer_has_no_effect()
            test_accept_revalidates_every_gate()
            test_two_parent_cost_split()
            test_trait_blend_bounds()
            test_traits_drive_passives()
            test_version_migration_and_reload()
            test_journal_both_write_orders()
            test_breeding_commit_uses_store_policy()
            test_journal_one_sided_failure_and_recovery()
            test_startup_reconciliation_restores_treasury()
            test_blocked_state_files_keep_their_bytes()
            test_pending_entries_survive_the_bound()
            test_breeding_keeps_world_rng_and_replays()
            test_later_done_breed_keeps_treasury_after_replay()
            test_newest_treasury_survives_pruning()
            test_lineage_snapshot()
            test_lineage_survives_journal_compaction()
            test_lineage_uses_entry_time_order()
            test_lineage_reflects_pending_state()
            test_lineage_pending_finishes_after_compaction()
            test_newer_lineage_summary_is_not_reset()
            test_newer_lineage_summary_warns_once()
            test_observation_contract()
        finally:
            srv.SCORES_FILE = scores_file
            srv.COMPANIONS_FILE = companions_file
            srv.BREED_JOURNAL_FILE = journal_file
            srv.send = SAVED["send"]
            srv.COMPANION_PLAYERS.clear()
            srv.COMPANION_PLAYERS.update(SAVED["players"])
            srv.SCORES.clear()
            srv.SCORES.update(SAVED["scores"])
            srv.tax_treasury = SAVED["treasury"]
            srv.tax_collected_lifetime = SAVED["collected"]
            srv.tax_sunk_lifetime = SAVED["sunk"]
            srv._companions_dirty = SAVED["comp_dirty"]
            srv._scores_dirty = SAVED["score_dirty"]
    print("PET_BREEDING_OK")


if __name__ == "__main__":
    main()

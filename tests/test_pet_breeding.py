"""Gated pet breeding regressions (#304).

Run from the repo root:  python tests/test_pet_breeding.py

The command runs against in-memory players and companion stores. Every gate
is exercised through cmd_companion, so the refusal order is covered too.
"""

import asyncio
import json
import os
import random
import sys
import tempfile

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


def _breed(owner, partner):
    INBOX.clear()
    asyncio.run(srv.cmd_companion(owner, {"action": "breed", "target": partner.name}))
    return INBOX[0]


def _pair(pid, gold=200):
    first = _player("BreedOwnerA", pid, gold)
    second = _player("BreedOwnerB", pid + 1, gold)
    return first, second


def _clear(first, second):
    for pl in (first, second):
        srv.COMPANION_PLAYERS.pop(pl.name.lower(), None)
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
        msg = _breed(first, second)
        assert msg["type"] == "message" and "bred" in msg["text"], msg
        assert (first.gold, second.gold) == (160, 152)
        assert srv.tax_treasury == 88.0, srv.tax_treasury
        assert INBOX[-3]["text"].startswith("Wolf and Wolf bred a ")
        assert "You paid 40g, BreedOwnerB paid 48g" in INBOX[-3]["text"]
        assert "48g paid" in INBOX[-2]["text"]
        store = srv.COMPANION_PLAYERS[first.name.lower()]
        assert len(store["companions"]) == 2, store
        child = store["companions"][1]
        assert set(child["traits"]) == set(pet_breeding.DEFAULT_TRAIT_NAMES)
        assert all(0.0 <= value <= 1.0 for value in child["traits"].values())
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
    assert 1 in srv.COMPANION_LOADABLE_VERSIONS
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
        loaded = srv.load_companions(path)
        rec = loaded["legacy"]["companions"][0]
        assert set(rec["traits"]) == set(pet_breeding.DEFAULT_TRAIT_NAMES)
        assert all(value == 1.0 for value in rec["traits"].values()), rec
        assert rec["caps"] == pet_breeding.DEFAULT_CAPS, rec
        print("VERSION_MIGRATION_OK")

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


def test_observation_contract():
    assert ml_env.OBS_SIZE == 228, ml_env.OBS_SIZE
    assert ml_env.N_ACTIONS == 69, ml_env.N_ACTIONS
    assert ml_env.PROTOCOL_VERSION == 2, ml_env.PROTOCOL_VERSION
    assert srv.PROTOCOL_VERSION == 2, srv.PROTOCOL_VERSION
    print("OBSERVATION_CONTRACT_OK")


def main():
    try:
        test_threshold_refusal()
        test_unsynced_traits()
        test_cap_refusal()
        test_two_parent_cost_split()
        test_trait_blend_bounds()
        test_traits_drive_passives()
        test_version_migration_and_reload()
        test_observation_contract()
    finally:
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

"""Data-only territory substrate for #25 (v0.47.0).

Run from the repo root: python tests/test_territory_substrate.py
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import server as srv  # noqa: E402
from ml import ml_env, versioning  # noqa: E402

WORLD_PATH = os.path.join(ROOT, "src", "world.json")
OLD_WORLD_HASH = "f887854222791618"
EXPECTED_REGIONS = {
    "town": 8,
    "harbor": 9,
    "forest": 10,
    "highlands": 11,
    "necropolis": 5,
}
ROOM_KEYS = {
    "name",
    "description",
    "shelter",
    "exits",
    "rest_area",
    "wild",
    "region",
    "density",
}


def _world():
    with open(WORLD_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def test_schema_validation():
    assert srv.validate_world(srv.WORLD) == []
    world = _world()
    assert set(world["regions"]) == set(EXPECTED_REGIONS)
    assert all(isinstance(label, str) and label for label in world["regions"].values())
    assert world["territory"]["density_radius"] == 2

    bad = {**world, "rooms": dict(world["rooms"])}
    bad["rooms"]["market"] = {**bad["rooms"]["market"], "region": "atlantis"}
    errors = srv.validate_world(bad)
    assert any("market" in e and "unknown region" in e for e in errors), errors

    bad["rooms"]["market"]["region"] = 7
    errors = srv.validate_world(bad)
    assert any("market" in e and "invalid region" in e for e in errors), errors

    bad["rooms"]["market"]["region"] = "town"
    for density in (True, 0, -1, "5"):
        bad["rooms"]["market"]["density"] = density
        errors = srv.validate_world(bad)
        assert any("market" in e and "invalid density" in e for e in errors), errors

    bad["rooms"]["market"]["density"] = 12
    bad["regions"] = {**world["regions"], "town": ""}
    errors = srv.validate_world(bad)
    assert any("town" in e and "display name" in e for e in errors), errors

    bad["regions"] = world["regions"]
    bad["territory"] = {"density_radius": 0}
    errors = srv.validate_world(bad)
    assert any("density_radius" in e for e in errors), errors


def test_string_regions_reports_validation_error():
    bad = {**_world(), "regions": "town"}
    errors = srv.validate_world(bad)
    assert "regions must be an object" in errors, errors


def test_list_regions_reports_validation_error():
    bad = {**_world(), "regions": ["town"]}
    errors = srv.validate_world(bad)
    assert "regions must be an object" in errors, errors


def test_list_territory_reports_validation_error():
    bad = {**_world(), "territory": ["density_radius"]}
    errors = srv.validate_world(bad)
    assert "territory must be an object" in errors, errors


def test_additive_room_fields():
    world = _world()
    snapshot = {row["id"]: row for row in srv.world_snapshot()["rooms"]}
    for rid, spec in world["rooms"].items():
        assert set(spec) <= ROOM_KEYS, (rid, set(spec) - ROOM_KEYS)
        view = srv.room_view(rid)
        assert view["region"] == spec["region"], rid
        assert view["density"] == spec["density"], rid
        assert view["type"] == "room" and view["id"] == rid
        for key in (
            "name",
            "exits",
            "npcs",
            "items",
            "gold",
            "players",
            "shelter",
            "wild",
            "gatherables",
        ):
            assert key in view, (rid, key)
        row = snapshot[rid]
        assert row["region"] == spec["region"], rid
        assert row["density"] == spec["density"], rid
        for key in (
            "id",
            "name",
            "exits",
            "players",
            "npcs",
            "items",
            "gold",
            "shelter",
            "wild",
        ):
            assert key in row, (rid, key)


def test_room_count_and_obs_size():
    world = _world()
    assert len(world["rooms"]) == 43
    assert len(srv.ROOMS) == 43
    assert len(srv.world_snapshot()["rooms"]) == 43
    assert ml_env.OBS_SIZE == 228
    assert len(ml_env.ROOM_LIST) == 43
    assert len(ml_env.ACTIONS) == 69
    assert srv.PROTOCOL_VERSION == 2
    assert ml_env.PROTOCOL_VERSION == 2
    version = versioning.checkpoint_version(ml_env.OBS_SIZE, len(ml_env.ACTIONS))
    assert version["obs_size"] == 228, version
    assert version["n_actions"] == 69, version
    assert len(version["world_hash"]) == 16, version
    assert version["world_hash"] != OLD_WORLD_HASH, version


def test_density_matches_hop_helper():
    world = _world()
    radius = world["territory"]["density_radius"]
    counts = {}
    for rid, spec in world["rooms"].items():
        expected = len(srv._rooms_within_hops(rid, radius))
        assert spec["density"] == expected, (rid, spec["density"], expected)
        assert srv.ROOMS[rid]["density"] == expected, rid
        region = spec["region"]
        counts[region] = counts.get(region, 0) + 1
    assert counts == EXPECTED_REGIONS, counts


if __name__ == "__main__":
    test_schema_validation()
    test_string_regions_reports_validation_error()
    test_list_regions_reports_validation_error()
    test_list_territory_reports_validation_error()
    test_additive_room_fields()
    test_room_count_and_obs_size()
    test_density_matches_hop_helper()
    print("TERRITORY_SUBSTRATE_OK")

"""Tests for the pure view logic that drives the map window.

build_render_items turns a WorldState into drawable items: filtered to the
tracked champions, expired ones dropped, world coords projected to map-window
pixels (via the same CoordMapper, used in reverse), with an age label and an
age-based fade. The Qt widget is a thin renderer over these.
"""
import pytest

from leaguemap.geometry import CoordMapper
from leaguemap.state import Sighting, WorldState
from leaguemap.view import build_render_items, format_age

# A 100x100 map image: world center -> (50,50); world TL corner -> (0,0).
MAPPER = CoordMapper.from_corners([(0, 0), (100, 0), (100, 100), (0, 100)])
WORLD_CENTER = (7375.0, 7430.0)
WORLD_TL = (-120.0, 14980.0)


def sighting(key, xy, age, live, team="ENEMY"):
    return Sighting(key, team, xy, (0.0, 0.0), 0.9, 100.0, age, live)


def test_format_age():
    assert format_age(0) == "0s"
    assert format_age(12.7) == "12s"
    assert format_age(65) == "1m 05s"


def test_build_render_items_filters_to_tracked_and_projects_to_map_pixels():
    ws = WorldState(
        game_time=130.0,
        sightings={
            "Ahri": sighting("Ahri", WORLD_CENTER, 0.0, True),
            "Zed": sighting("Zed", WORLD_TL, 30.0, False),
            "Lux": sighting("Lux", WORLD_CENTER, 0.0, True),  # not tracked
        },
    )
    items = {i.champion_key: i for i in build_render_items(ws, MAPPER, {"Ahri", "Zed"}, max_age=60.0)}

    assert set(items) == {"Ahri", "Zed"}
    assert items["Ahri"].map_px == pytest.approx((50.0, 50.0), abs=0.5)
    assert items["Ahri"].is_live and items["Ahri"].alpha == 1.0
    assert items["Zed"].map_px == pytest.approx((0.0, 0.0), abs=0.5)
    assert items["Zed"].age_label == "30s"
    assert items["Zed"].alpha == 1.0  # stays fully visible (last-seen is key info)


def test_square_viewport_letterboxes_to_centered_square():
    from leaguemap.view import square_viewport

    assert square_viewport(800, 600) == (100, 0, 600)  # wide -> pillarbox
    assert square_viewport(600, 800) == (0, 100, 600)   # tall -> letterbox
    assert square_viewport(500, 500) == (0, 0, 500)


def test_build_render_items_excludes_expired():
    ws = WorldState(
        game_time=200.0,
        sightings={"Ahri": sighting("Ahri", WORLD_CENTER, 90.0, False)},  # age 90 > max 60
    )
    assert build_render_items(ws, MAPPER, {"Ahri"}, max_age=60.0) == []

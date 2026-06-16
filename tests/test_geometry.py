"""Tests for the minimap pixel <-> Summoner's Rift world coordinate mapping.

Summoner's Rift world bounds (Hextechdocs): min (-120, -120), max (14870, 14980).
The minimap is displayed north-up: image top = high world Y (north/red side),
image left = low world X (west). Screen Y grows downward, so there is a Y-flip
between image and world.

Image corner order used throughout: top-left, top-right, bottom-right, bottom-left.
"""
import pytest

from leaguemap.geometry import CoordMapper

CANON = 256
# A perfect canonical square crop; corners TL, TR, BR, BL.
SQUARE = [(0.0, 0.0), (CANON, 0.0), (CANON, CANON), (0.0, CANON)]

WORLD_CENTER = (7375.0, 7430.0)  # ((-120+14870)/2, (-120+14980)/2)


def test_image_center_maps_to_world_center():
    m = CoordMapper.from_corners(SQUARE)
    wx, wy = m.to_world((CANON / 2, CANON / 2))
    assert wx == pytest.approx(WORLD_CENTER[0], abs=1.0)
    assert wy == pytest.approx(WORLD_CENTER[1], abs=1.0)


def test_corners_map_with_y_flip():
    m = CoordMapper.from_corners(SQUARE)
    # image top-left -> north-west = (xmin, ymax)
    assert m.to_world((0, 0)) == pytest.approx((-120, 14980), abs=1.0)
    # image bottom-left -> south-west = (xmin, ymin): moving DOWN lowers world Y
    assert m.to_world((0, CANON)) == pytest.approx((-120, -120), abs=1.0)
    # image top-right -> north-east = (xmax, ymax)
    assert m.to_world((CANON, 0)) == pytest.approx((14870, 14980), abs=1.0)


def test_to_image_is_inverse_of_to_world():
    m = CoordMapper.from_corners(SQUARE)
    for px in [(10.0, 20.0), (128.0, 128.0), (200.0, 50.0), (255.0, 255.0)]:
        world = m.to_world(px)
        back = m.to_image(world)
        assert back == pytest.approx(px, abs=1e-3)

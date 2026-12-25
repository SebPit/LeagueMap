"""Tests for MinimapGeometry: 4 corners -> capture rect + canonical->world.

The user clicks two opposite corners, which give the minimap's four (TL, TR, BR,
BL) in screen pixels. From them we derive (a) the screen rect to capture, (b) where those
corners land after the crop is resized to a canonical square, and (c) a
CoordMapper from canonical-crop pixels to Summoner's Rift world coordinates.
Stored to disk so it survives until the user recalibrates.
"""
import pytest

from leaguemap.calibration import MinimapGeometry, load_calibration

# An axis-aligned square minimap, bottom-right of a 2560x1440 screen.
CORNERS = [(2180.0, 1060.0), (2460.0, 1060.0), (2460.0, 1340.0), (2180.0, 1340.0)]


def test_capture_rect_is_bounding_box_of_corners():
    g = MinimapGeometry(corners_screen=CORNERS, canonical_size=256)
    assert g.capture_rect() == (2180, 1060, 280, 280)  # x, y, w, h


def test_square_corners_map_to_canonical_box():
    g = MinimapGeometry(corners_screen=CORNERS, canonical_size=256)
    cc = g.corners_in_canonical()
    assert cc[0] == pytest.approx((0.0, 0.0))
    assert cc[1] == pytest.approx((256.0, 0.0))
    assert cc[2] == pytest.approx((256.0, 256.0))
    assert cc[3] == pytest.approx((0.0, 256.0))


def test_coord_mapper_maps_canonical_center_to_world_center():
    g = MinimapGeometry(corners_screen=CORNERS, canonical_size=256)
    wx, wy = g.coord_mapper().to_world((128.0, 128.0))
    assert (wx, wy) == pytest.approx((7375.0, 7430.0), abs=2.0)


def test_save_load_roundtrip(tmp_path):
    g = MinimapGeometry(corners_screen=CORNERS, canonical_size=256)
    path = tmp_path / "calibration.json"
    g.save(path)
    loaded = MinimapGeometry.load(path)
    assert loaded.corners_screen == g.corners_screen
    assert loaded.canonical_size == g.canonical_size


def test_load_calibration_returns_the_saved_one(tmp_path):
    g = MinimapGeometry(corners_screen=CORNERS)
    g.save(tmp_path / "minimap.json")
    assert load_calibration(tmp_path / "minimap.json") == g


@pytest.mark.parametrize("text", [
    "",
    "{",
    "[]",
    "{}",
    '{"corners_screen": [], "canonical_size": 256}',
    '{"corners_screen": [[0, 0], [9, 9]], "canonical_size": 256}',
    '{"corners_screen": [[300, 300], [300, 300], [300, 300], [300, 300]], "canonical_size": 256}',
    '{"corners_screen": [[0, 5], [9, 5], [9, 5], [0, 5]], "canonical_size": 256}',
])
def test_an_unusable_calibration_counts_as_not_calibrated(tmp_path, text):
    (tmp_path / "minimap.json").write_text(text)
    assert load_calibration(tmp_path / "minimap.json") is None


def test_no_calibration_file_is_not_calibrated(tmp_path):
    assert load_calibration(tmp_path / "minimap.json") is None

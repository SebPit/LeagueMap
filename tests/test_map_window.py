"""Offscreen render tests for the observer map window.

The pure geometry/decision logic lives in view.py (see test_view.py); these tests
verify the Qt widget actually paints the direction arrow for a missing champion,
and only when a heading exists.
"""
from leaguemap.geometry import CoordMapper
from leaguemap.state import Sighting, WorldState
from leaguemap.view import arrow_polygon, square_viewport

_PREV = (7375.0, 7430.0)
_WEST = (7375.0 - 4000.0, 7430.0)  # moved west; the timer pill is on the east side


def _missing(cur, prev):
    return Sighting("Ahri", "ENEMY", cur, (0.0, 0.0), 0.9, 100.0, 10.0, False, prev_world_xy=prev)


def _render(world_state, size=640):
    from PySide6.QtGui import QImage

    from leaguemap.map_window import MapWindow

    w = MapWindow()  # no background, no icon provider -> filled blips
    w.resize(size, size)
    w.set_state(world_state, {"ENEMY:Ahri"}, max_age=600.0)
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(0)
    w.render(img)
    return img, w


def _west_arrow_pixel(size=640):
    """The pixel just inside the tip of a west-pointing arrow for our champion."""
    ox, oy, side = square_viewport(size, size)
    mapper = CoordMapper.from_corners(
        [(ox, oy), (ox + side, oy), (ox + side, oy + side), (ox, oy + side)]
    )
    x, y = mapper.to_image(_WEST)
    r = max(12, side // 30) + 4  # missing champions use the bigger ring
    tip = arrow_polygon(x, y, -1.0, 0.0, r)[0]
    return int(tip[0]) + 2, int(tip[1])  # nudge toward the base, into the filled area


def test_map_window_paints_arrow_for_a_missing_moving_champion(qapp):
    ws = WorldState(200.0, {"ENEMY:Ahri": _missing(_WEST, _PREV)})
    img, _ = _render(ws)
    px, py = _west_arrow_pixel()
    c = img.pixelColor(px, py)
    assert c.red() > 150 and c.green() < 120 and c.blue() < 120  # enemy-red arrow


def test_map_window_paints_no_arrow_for_a_single_frame_champion(qapp):
    ws = WorldState(200.0, {"ENEMY:Ahri": _missing(_WEST, None)})  # never had a prior position
    img, _ = _render(ws)
    px, py = _west_arrow_pixel()
    c = img.pixelColor(px, py)
    assert not (c.red() > 150 and c.green() < 120 and c.blue() < 120)  # background, no arrow

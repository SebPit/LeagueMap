"""Offscreen render tests for the observer map window.

The pure geometry/decision logic lives in view.py (see test_view.py); these tests
verify the Qt widget paints the direction arrow, respects the selected heading
mode, and only draws when a heading exists.
"""
from leaguemap.geometry import CoordMapper
from leaguemap.state import Sighting, WorldState
from leaguemap.view import arrow_polygon, square_viewport

_WEST = (7375.0 - 4000.0, 7430.0)  # champion's last position; pill sits on the east side
_EAST_OF_WEST = (_WEST[0] + 4000.0, _WEST[1])  # a "previous" position east of it (=> heading west)


def _smoothed_west_track(n=8, dt=0.125, speed=350.0):
    """A track of n samples walking WEST, ending exactly at _WEST."""
    x_end, y = _WEST
    return tuple((100.0 + i * dt, x_end + speed * (n - 1 - i) * dt, y) for i in range(n))


def _sighting(prev=None, track=()):
    return Sighting("Ahri", "ENEMY", _WEST, (0.0, 0.0), 0.9, 100.0, 10.0, False,
                    prev_world_xy=prev, track=track)


def _render(sighting, mode=None, size=640):
    from PySide6.QtGui import QImage

    from leaguemap.map_window import MapWindow

    w = MapWindow()  # no background, no icon provider -> filled blips
    w.resize(size, size)
    if mode is not None:
        w.set_heading_mode(mode)
    w.set_state(WorldState(200.0, {"ENEMY:Ahri": sighting}), {"ENEMY:Ahri"}, max_age=600.0)
    img = QImage(size, size, QImage.Format_ARGB32)
    img.fill(0)
    w.render(img)
    return img


def _west_arrow_pixel(size=640):
    ox, oy, side = square_viewport(size, size)
    mapper = CoordMapper.from_corners(
        [(ox, oy), (ox + side, oy), (ox + side, oy + side), (ox, oy + side)]
    )
    x, y = mapper.to_image(_WEST)
    r = max(12, side // 30) + 4  # missing champions use the bigger ring
    tip = arrow_polygon(x, y, -1.0, 0.0, r)[0]
    return int(tip[0]) + 2, int(tip[1])  # nudge toward the base, into the filled area


def _is_enemy_red(c):
    return c.red() > 150 and c.green() < 120 and c.blue() < 120


def test_smoothed_mode_paints_arrow_for_a_moving_champion(qapp):
    img = _render(_sighting(track=_smoothed_west_track()), mode="smoothed")
    assert _is_enemy_red(img.pixelColor(*_west_arrow_pixel()))


def test_last2_mode_paints_arrow_from_the_previous_position(qapp):
    img = _render(_sighting(prev=_EAST_OF_WEST), mode="last2")
    assert _is_enemy_red(img.pixelColor(*_west_arrow_pixel()))


def test_no_arrow_for_a_single_frame_champion(qapp):
    img = _render(_sighting(prev=None, track=()), mode="smoothed")
    assert not _is_enemy_red(img.pixelColor(*_west_arrow_pixel()))


def test_heading_mode_setter_changes_what_is_drawn(qapp):
    # A champion with a smoothed track but NO prev: shows in smoothed, hidden in last2.
    s = _sighting(track=_smoothed_west_track())
    assert _is_enemy_red(_render(s, mode="smoothed").pixelColor(*_west_arrow_pixel()))
    assert not _is_enemy_red(_render(s, mode="last2").pixelColor(*_west_arrow_pixel()))

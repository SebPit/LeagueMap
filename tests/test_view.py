"""Tests for the pure view logic that drives the map window.

build_render_items turns a WorldState into drawable items: filtered to the
tracked champions, expired ones dropped, world coords projected to map-window
pixels (via the same CoordMapper, used in reverse), with an age label and an
age-based fade. The Qt widget is a thin renderer over these.
"""
import pytest

from leaguemap.geometry import CoordMapper
from leaguemap.state import Sighting, WorldState
from leaguemap.view import MIN_MOVE_WORLD, arrow_polygon, build_render_items, format_age

# A 100x100 map image: world center -> (50,50); world TL corner -> (0,0).
MAPPER = CoordMapper.from_corners([(0, 0), (100, 0), (100, 100), (0, 100)])
WORLD_CENTER = (7375.0, 7430.0)
WORLD_TL = (-120.0, 14980.0)


def sighting(key, xy, age, live, team="ENEMY", prev=None, track=()):
    return Sighting(key, team, xy, (0.0, 0.0), 0.9, 100.0, age, live,
                    prev_world_xy=prev, track=track)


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


# --- last-known-direction arrow on missing champions -------------------------


def _render_one(s, mode="smoothed"):
    ws = WorldState(game_time=200.0, sightings={"X": s})
    return build_render_items(ws, MAPPER, {"X"}, max_age=600.0, heading_mode=mode)[0]


def _line_track(x0, y0, vx, vy, n, t0=100.0, dt=0.125):
    """A straight (gametime, x, y) track of n samples, velocity (vx,vy) per second."""
    return tuple((t0 + i * dt, x0 + vx * i * dt, y0 + vy * i * dt) for i in range(n))


# ---- "last 2 frames" mode (the literal, frequency-sensitive method) ----


def test_last2_moving_east_points_screen_right():
    # Moved +world-X (east). World X grows toward image +x, so the arrow points right.
    cur = (WORLD_CENTER[0] + 4000.0, WORLD_CENTER[1])
    it = _render_one(sighting("X", cur, age=10.0, live=False, prev=WORLD_CENTER), mode="last2")
    assert it.dir_px == pytest.approx((1.0, 0.0), abs=1e-6)


def test_last2_moving_north_points_screen_up():
    # Moved +world-Y (north). The homography flips Y, so north must draw UP (-y).
    cur = (WORLD_CENTER[0], WORLD_CENTER[1] + 4000.0)
    it = _render_one(sighting("X", cur, age=10.0, live=False, prev=WORLD_CENTER), mode="last2")
    assert it.dir_px == pytest.approx((0.0, -1.0), abs=1e-6)  # screen-up proves the Y-flip


def test_last2_single_frame_gets_no_arrow():
    it = _render_one(sighting("X", WORLD_CENTER, age=10.0, live=False, prev=None), mode="last2")
    assert it.dir_px is None


def test_last2_stationary_gets_no_arrow():
    cur = (WORLD_CENTER[0] + MIN_MOVE_WORLD * 0.4, WORLD_CENTER[1])
    it = _render_one(sighting("X", cur, age=10.0, live=False, prev=WORLD_CENTER), mode="last2")
    assert it.dir_px is None


# ---- "smoothed" mode (velocity fit over a recent time window) ----


def test_smoothed_linear_east_points_screen_right_and_is_accurate():
    track = _line_track(WORLD_CENTER[0], WORLD_CENTER[1], 350.0, 0.0, n=8)
    cur = (track[-1][1], track[-1][2])
    it = _render_one(sighting("X", cur, age=8.0, live=False, track=track), mode="smoothed")
    assert it.dir_px is not None
    dx, dy = it.dir_px
    assert dx == pytest.approx(1.0, abs=1e-3) and dy == pytest.approx(0.0, abs=1e-3)


def test_smoothed_linear_north_points_screen_up():
    track = _line_track(WORLD_CENTER[0], WORLD_CENTER[1], 0.0, 350.0, n=8)
    cur = (track[-1][1], track[-1][2])
    it = _render_one(sighting("X", cur, age=8.0, live=False, track=track), mode="smoothed")
    dx, dy = it.dir_px
    assert dx == pytest.approx(0.0, abs=1e-3) and dy == pytest.approx(-1.0, abs=1e-3)


def test_smoothed_handles_a_juke_pointing_the_recent_direction():
    # East for 0.8s, then WEST for 0.7s, then vanish. The recent window is west,
    # so the arrow must point screen-LEFT, not average to ~zero.
    east = _line_track(WORLD_CENTER[0], WORLD_CENTER[1], 350.0, 0.0, n=7)
    x1, y1 = east[-1][1], east[-1][2]
    west = _line_track(x1, y1, -350.0, 0.0, n=7, t0=east[-1][0] + 0.125)
    track = east + west
    cur = (track[-1][1], track[-1][2])
    it = _render_one(sighting("X", cur, age=5.0, live=False, track=track), mode="smoothed")
    assert it.dir_px is not None
    assert it.dir_px[0] < -0.7  # points screen-left (west)


def test_smoothed_stationary_gets_no_arrow():
    track = tuple((100.0 + i * 0.125, WORLD_CENTER[0], WORLD_CENTER[1]) for i in range(8))
    it = _render_one(sighting("X", WORLD_CENTER, age=8.0, live=False, track=track), mode="smoothed")
    assert it.dir_px is None


def test_smoothed_too_few_frames_gets_no_arrow():
    track = _line_track(WORLD_CENTER[0], WORLD_CENTER[1], 350.0, 0.0, n=2)
    cur = (track[-1][1], track[-1][2])
    it = _render_one(sighting("X", cur, age=8.0, live=False, track=track), mode="smoothed")
    assert it.dir_px is None


def test_smoothed_works_at_low_frequency_with_sparse_frames():
    # 2 Hz: only ~3 frames in a second. A fixed 0.6s window would hold too few,
    # so the fit must reach back to the last few samples regardless of spacing.
    track = _line_track(WORLD_CENTER[0], WORLD_CENTER[1], 350.0, 0.0, n=3, dt=0.5)
    cur = (track[-1][1], track[-1][2])
    it = _render_one(sighting("X", cur, age=8.0, live=False, track=track), mode="smoothed")
    assert it.dir_px is not None
    assert it.dir_px[0] == pytest.approx(1.0, abs=1e-3)


def test_live_player_gets_no_direction_arrow_in_either_mode():
    track = _line_track(WORLD_CENTER[0], WORLD_CENTER[1], 350.0, 0.0, n=8)
    cur = (track[-1][1], track[-1][2])
    s = sighting("X", cur, age=0.0, live=True, prev=WORLD_CENTER, track=track)
    assert _render_one(s, mode="smoothed").dir_px is None
    assert _render_one(s, mode="last2").dir_px is None


def test_arrow_polygon_points_along_the_direction_and_sits_outside_the_ring():
    # Pure geometry: a 3-point triangle, tip beyond the ring along (dx, dy).
    pts = arrow_polygon(0.0, 0.0, 1.0, 0.0, r=10.0)
    assert len(pts) == 3
    tip = pts[0]
    # Tip is the furthest point along +x and clears the ring radius.
    assert tip[0] > 10.0
    assert tip[0] == max(p[0] for p in pts)
    assert tip[1] == pytest.approx(0.0, abs=1e-9)
    # The two base vertices straddle the axis symmetrically.
    base = pts[1:]
    assert base[0][0] == pytest.approx(base[1][0])
    assert base[0][1] == pytest.approx(-base[1][1])


def test_arrow_polygon_orients_upward_for_a_screen_up_vector():
    pts = arrow_polygon(0.0, 0.0, 0.0, -1.0, r=10.0)
    tip = pts[0]
    assert tip[1] < -10.0  # tip points up, clear of the ring
    assert tip[1] == min(p[1] for p in pts)

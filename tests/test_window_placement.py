"""Saved window geometry must only be restored while it's still visible.

Monitor layouts change between sessions (docking, projectors, a monitor
moving from the right side to the left). A geometry saved on a screen that
no longer exists must NOT be restored, or the window opens off-screen and
looks like it "never opened"."""
from leaguemap.app import rect_is_visible

# The real-world layout that triggered the bug: primary 2048x1152 at (0,0),
# secondary 1707x1067 to the LEFT (negative x). The old map_geom was saved
# when a monitor lived at x >= 2560.
SCREENS = [(0, 0, 2048, 1152), (-2048, 0, 1707, 1067)]


def test_fully_on_primary_is_visible():
    assert rect_is_visible((417, 361, 706, 631), SCREENS)


def test_on_left_secondary_is_visible():
    assert rect_is_visible((-2028, 40, 1600, 950), SCREENS)


def test_stale_geometry_right_of_all_screens_is_not_visible():
    # The actual saved map_geom that made the map window vanish.
    assert not rect_is_visible((2566, -48, 1702, 972), SCREENS)


def test_sliver_overlap_is_not_visible():
    # 10px poking into the primary is not enough to grab or see the window.
    assert not rect_is_visible((2038, 100, 800, 600), SCREENS)


def test_partial_but_grabbable_overlap_is_visible():
    # 300px of the window (including the title-bar corner) is on-screen.
    assert rect_is_visible((1748, 100, 800, 600), SCREENS)


def test_above_all_screens_is_not_visible():
    assert not rect_is_visible((100, -700, 800, 600), SCREENS)


def test_no_screens_is_never_visible():
    assert not rect_is_visible((0, 0, 800, 600), [])

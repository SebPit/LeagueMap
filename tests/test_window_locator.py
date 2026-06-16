"""Tests for the (dev) window locator. The Windows implementation is I/O glue."""
from leaguemap.window_locator import DummyWindowLocator


def test_dummy_locator_reports_league_at_fixed_rect():
    info = DummyWindowLocator(rect=(0, 0, 2560, 1440)).find_league()
    assert info is not None
    assert info.rect == (0, 0, 2560, 1440)
    assert "League" in info.title

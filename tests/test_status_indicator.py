"""The control panel's running indicator: a status dot whose colour reflects
whether perception is tracking, idle-waiting, or off. Start/Stop buttons were
removed (the worker auto-runs and self-idles), so the dot is the only running cue."""
from leaguemap.control_panel import DOT_COLORS, status_level


def test_status_level_tracking():
    assert status_level("In game — tracking 2 champ(s) (3 on map)") == "tracking"


def test_status_level_off_when_league_absent():
    assert status_level("League not running") == "off"


def test_status_level_off_when_stopped():
    assert status_level("Perception stopped") == "off"


def test_status_level_waiting_is_the_default():
    for msg in [
        "Ready — waiting for a game…",
        "Tab INTO League — it must be the front window to capture",
        "League running — click Calibrate",
        "Calibrated ✓ — waiting for a game…",
        "Waiting for League…",
    ]:
        assert status_level(msg) == "waiting", msg


def test_status_level_of_an_error_ignores_the_words_in_it():
    assert status_level("Error: OSError: tracking device not running (see Debug Console)") == "waiting"


def test_every_level_has_a_colour():
    assert set(DOT_COLORS) == {"tracking", "waiting", "off"}


def test_start_stop_buttons_are_gone(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    assert not hasattr(panel, "start_btn")
    assert not hasattr(panel, "stop_btn")


def test_set_status_updates_dot_colour(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.set_status("In game — tracking 1 champ(s) (1 on map)")
    assert DOT_COLORS["tracking"] in panel.status_dot.styleSheet()
    panel.set_status("League not running")
    assert DOT_COLORS["off"] in panel.status_dot.styleSheet()

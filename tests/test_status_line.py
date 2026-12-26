"""The status line and its dot, with the app's real worker: the state of League and the
game is what stays, a message about something else is shown for a moment."""
import time
from types import SimpleNamespace

import pytest
from test_controller import CORNERS, FRAME, StubDetector, load_roster
from test_game_lifecycle import (  # noqa: F401 (an autouse fixture applies where imported)
    _app_with_models,
    _make_app,
    free_apps_after_each_test,
)

import leaguemap.app as app_mod
from leaguemap.calibration import MinimapGeometry
from leaguemap.capture import ImageCaptureSource
from leaguemap.control_panel import DOT_COLORS

GREEN, AMBER, GREY = "tracking", "waiting", "off"
GOOD = "data/models/good/best.pt"


@pytest.fixture
def live(qapp, tmp_path, monkeypatch):
    """The app in a calibrated state. `live.play(n)` runs n rounds of its worker on this
    thread, with League and the game as `live.league`, `live.game` and `live.front` say."""
    app, pick, loads, _saved = _app_with_models(tmp_path, monkeypatch)
    monkeypatch.setattr(app, "_check_model_updates", lambda: None)
    live = SimpleNamespace(app=app, league=True, game=True, front=True)
    now, roster = [1000.0], load_roster()
    app.controller.geometry = MinimapGeometry(CORNERS)
    app.controller.detector = StubDetector()
    app.controller.read_game = lambda: (300.0, roster) if live.game else None
    app.controller.capture_factory = lambda geom: ImageCaptureSource([FRAME], loop=True)
    app.controller.capture_gate = app._capture_gate = lambda: live.front
    app._league_running = lambda: live.league
    monkeypatch.setattr(app_mod.PerceptionWorker, "start", lambda self: None)
    app_mod.LeagueMapApp.start(app)

    def play(rounds):
        left = [rounds]

        def _sleep(seconds):
            now[0] += seconds
            left[0] -= 1
            app._worker._running = left[0] > 0

        clock = SimpleNamespace(monotonic=lambda: now[0], sleep=_sleep)
        monkeypatch.setattr("leaguemap.worker.time", clock)
        monkeypatch.setattr(app_mod, "time", clock)
        app._worker._running = True
        app._worker.run()

    def load(path):
        pick(path)
        loads.pop(0)()

    def shown():
        """The text up to its dash, and the level the dot shows."""
        colour = app.control_panel.status_dot.styleSheet()
        level = next(name for name, value in DOT_COLORS.items() if value in colour)
        return app.control_panel.status.text().split(" — ")[0], level

    live.play, live.load, live.shown = play, load, shown
    return live


def _until(qapp, done):
    deadline = time.monotonic() + 5
    while not done():
        assert time.monotonic() < deadline
        qapp.processEvents()


# --- the end of a game ------------------------------------------------------


@pytest.mark.parametrize("ticks_before", [0, 1, 5, 9])
def test_the_game_ends_when_league_is_closed_right_after_it(live, ticks_before):
    app = live.app
    live.play(3)
    assert app.map_window.isVisible() and live.shown() == ("In game", GREEN)

    live.game = False  # the game is over, then the client is closed
    if ticks_before:
        live.play(ticks_before)
    live.league = False
    live.play(20)
    assert not app.map_window.isVisible() and not app.control_panel.map_btn.isEnabled()
    assert app._roster is None and not app.control_panel.has_roster()
    assert live.shown() == ("League not running", GREY)


def test_one_failed_look_for_league_does_not_end_the_game(live):
    app = live.app
    live.play(3)
    engine = app.controller._engine
    live.league = False
    live.play(4)
    live.league = True
    live.play(8)
    assert app.controller._engine is engine  # with all positions
    assert app.map_window.isVisible() and live.shown() == ("In game", GREEN)


def test_after_a_game_the_status_is_the_workers(live):
    live.play(3)
    live.game = False
    live.play(20)
    assert live.shown() == ("Ready", AMBER)


# --- messages ---------------------------------------------------------------


def _off(live):
    live.league = live.game = False
    return "League not running", GREY


def _not_calibrated(live):
    live.app.controller.geometry, live.game = None, False
    return "League running", AMBER


def _paused(live):
    live.front = False
    return "Tab INTO League", AMBER


@pytest.mark.parametrize("arrange", [_off, _not_calibrated, _paused])
def test_the_state_comes_back_after_a_result(qapp, live, monkeypatch, arrange):
    monkeypatch.setattr(app_mod, "_RESULT_SEC", 0.05)
    state = arrange(live)
    live.play(3)
    assert live.shown() == state
    live.load(GOOD)
    assert live.shown() == ("Model good/best.pt loaded", state[1])  # the dot stays right
    live.play(3)
    _until(qapp, lambda: live.shown() == state)


def test_a_model_name_does_not_change_the_dot(live):
    _off(live)
    live.play(3)
    live.app._show_result("Model tracking-v2/weights/best.pt loaded")
    assert live.shown()[1] == GREY


def test_the_dot_follows_the_game_while_a_result_is_shown(live):
    live.front = False
    live.play(3)
    live.load(GOOD)
    live.app.controller.detector = StubDetector()
    live.front = True
    live.play(1)
    assert live.shown() == ("Model good/best.pt loaded", GREEN)


def test_calibrating_again_during_a_pause_goes_back_to_the_pause(qapp, live, monkeypatch):
    monkeypatch.setattr(app_mod, "_RESULT_SEC", 0.05)
    live.front = False
    live.play(3)
    live.app.calibrate()
    live.app._overlay.corners_captured.emit(CORNERS)
    live.app._overlay.close()
    assert live.shown() == ("Calibrated ✓", AMBER)
    live.play(3)
    _until(qapp, lambda: live.shown() == ("Tab INTO League", AMBER))


def test_the_result_of_a_training_waits_for_its_reader(qapp, live, monkeypatch):
    """It comes after hours: whoever started it is not in front of the screen."""
    monkeypatch.setattr(app_mod, "_RESULT_SEC", 0.0)
    _off(live)
    live.play(3)
    result = "Training 'mine' failed: OutOfMemoryError"
    monkeypatch.setattr(app_mod, "result_after", lambda start, name: result)
    monkeypatch.setattr(live.app, "_sweep_training_scratch", lambda: None)
    live.app._retrain_proc = SimpleNamespace(poll=lambda: 1)
    live.app._check_training_proc()
    ends = time.monotonic() + 0.2
    _until(qapp, lambda: time.monotonic() > ends)
    live.play(3)
    assert live.shown() == (result, GREY)
    live.league = True  # news
    live.play(5)
    assert live.shown() == ("Ready", AMBER)

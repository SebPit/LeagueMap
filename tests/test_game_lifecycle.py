"""Cross-game lifecycle: the map window exists only while a game is on, the
tracked ROLES carry over to whoever fills them next game, a mid-game champion
swap (Viego's possession) is not a new game, and the map window's placement
(position, maximized, fullscreen) survives restarts."""
import gc
import json

import pytest
from PySide6.QtWidgets import QWidget

from leaguemap.app import apply_placement, window_placement
from leaguemap.gamestate import PlayerEntry, Roster

_ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]


def _roster(enemies, allies):
    players = [
        PlayerEntry(k, k, "CHAOS", f"E{i}", position=_ROLES[i]) for i, k in enumerate(enemies)
    ]
    players += [
        PlayerEntry(k, k, "ORDER", f"A{i}", is_active=(i == 0), position=_ROLES[i])
        for i, k in enumerate(allies)
    ]
    return Roster(players=tuple(players), active_team="ORDER")


GAME1 = _roster(
    ["Amumu", "Aatrox", "Sivir", "Vladimir", "Kled"],
    ["Gwen", "Corki", "Heimerdinger", "Ahri", "Lux"],
)
GAME2 = _roster(
    ["Garen", "Sett", "Zed", "Jinx", "Thresh"],
    ["Gwen", "Corki", "Heimerdinger", "Ahri", "Lux"],
)
# The same players before and during the enemy Viego's possession of our Ahri:
# the API reports him as Ahri until it ends.
VIEGO_GAME = _roster(
    ["Amumu", "Viego", "Sivir", "Vladimir", "Kled"],
    ["Gwen", "Corki", "Heimerdinger", "Ahri", "Lux"],
)
VIEGO_POSSESSING = _roster(
    ["Amumu", "Ahri", "Sivir", "Vladimir", "Kled"],
    ["Gwen", "Corki", "Heimerdinger", "Ahri", "Lux"],
)


@pytest.fixture(autouse=True)
def free_apps_after_each_test():
    """Free each test's app (its widgets sit in reference cycles) right away.

    Left for pytest's final garbage collection, a pile of abandoned apps'
    widgets can crash the interpreter there (a segfault inside PySide6, after
    every test passed); freed one test at a time they never do."""
    yield
    gc.collect()


class FakeAnnouncer:
    """Stands in for VoiceAnnouncer: records what the app asks of the voice and
    never touches a real speech engine (tests also run on Windows)."""

    def __init__(self, available=True):
        self._available = available
        self.availability_checks = 0
        self.spoken = []  # (text, key, force)
        self.is_enabled = True
        self.volume = None
        self.stops = 0
        self.engine_resets = 0

    def available(self):
        self.availability_checks += 1
        return self._available

    def set_enabled(self, enabled):
        self.is_enabled = enabled

    def set_volume(self, percent):
        self.volume = percent

    def announce(self, text, key=None, force=False):
        self.spoken.append((text, key, force))

    def stop(self):
        self.stops += 1

    def reset_engine(self):
        self.engine_resets += 1


def _make_app(
    tmp_path, monkeypatch, cfg=None, model_path=None, announcer=None, track_everyone=False
):
    import leaguemap.app as app_mod

    monkeypatch.setattr(app_mod, "LOG_FILE", tmp_path / "leaguemap.log")
    monkeypatch.setattr(app_mod, "CONFIG_FILE", tmp_path / "config.json")
    if cfg:
        (tmp_path / "config.json").write_text(json.dumps(cfg))
    with monkeypatch.context() as m:
        # No startup sweep: it would scan the real checkout's data/, and its
        # daemon thread, still running when a short pytest run exits, can hang
        # or crash PySide6's shutdown. Later calls use the real sweep again.
        m.setattr(app_mod.LeagueMapApp, "_sweep_training_scratch", lambda self: None)
        app = app_mod.LeagueMapApp(
            detector=object(),
            geometry=None,
            gamestate_reader=lambda: None,
            capture_factory=lambda geom: None,
            league_running=lambda: False,
            calibration_path=tmp_path / "minimap.json",
            model_path=model_path,
            announcer=announcer if announcer is not None else FakeAnnouncer(),
            track_everyone=track_everyone,
        )
    monkeypatch.setattr(app, "start", lambda: None)  # no worker thread in tests
    return app


def test_map_window_hidden_until_a_game_starts(qapp, tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    app.show()
    assert app.control_panel.isVisible()
    assert not app.map_window.isVisible()


def test_map_window_shows_in_game_and_hides_between_games(qapp, tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    app.show()
    app._on_roster(GAME1)
    assert app.map_window.isVisible()
    app._on_game_ended()
    assert not app.map_window.isVisible()
    assert not app.control_panel.has_roster()
    # next game reopens it
    app._on_roster(GAME2)
    assert app.map_window.isVisible()


def test_tracked_roles_carry_to_the_next_games_roster(qapp, tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch, cfg={"tracked_roles": ["ENEMY:JUNGLE"]})
    app._on_roster(GAME1)
    assert app.control_panel.selected_champions() == {"ENEMY:Aatrox"}

    # user also tracks the enemy mid this game -> the MIDDLE role is remembered
    app.control_panel.set_champion_checked("ENEMY:Sivir", True)
    assert set(app._cfg["tracked_roles"]) == {"ENEMY:JUNGLE", "ENEMY:MIDDLE"}

    app._on_game_ended()
    app._on_roster(GAME2)
    # same ROLES, this game's champions
    assert app.control_panel.selected_champions() == {"ENEMY:Sett", "ENEMY:Zed"}


def test_ticks_in_dev_mode_leave_the_saved_roles_alone(qapp, tmp_path, monkeypatch):
    # --dev ticks all ten champions; the live app reads the same config file.
    app = _make_app(
        tmp_path, monkeypatch, cfg={"tracked_roles": ["ENEMY:JUNGLE"]}, track_everyone=True
    )
    app._on_roster(GAME1)
    assert len(app.control_panel.selected_champions()) == 10

    app.control_panel.set_champion_checked("ALLY:Lux", False)
    assert len(app.control_panel.selected_champions()) == 9  # the click itself counts
    app._save_config()
    assert json.loads((tmp_path / "config.json").read_text())["tracked_roles"] == ["ENEMY:JUNGLE"]


def test_champion_swap_keeps_an_empty_selection(qapp, tmp_path, monkeypatch):
    # The user hid everyone; Viego's possession must not bring them all back.
    app = _make_app(tmp_path, monkeypatch)
    app._on_roster(VIEGO_GAME)
    for key in app.control_panel.selected_champions():
        app.control_panel.set_champion_checked(key, False)

    app._on_roster(VIEGO_POSSESSING)
    assert app.control_panel.selected_champions() == set()


def test_champion_swap_moves_each_players_checkbox_to_his_new_champion(
    qapp, tmp_path, monkeypatch
):
    app = _make_app(tmp_path, monkeypatch, cfg={"tracked_roles": ["ENEMY:JUNGLE"]})
    app._on_roster(VIEGO_GAME)
    app.control_panel.set_champion_checked("ALLY:Lux", True)
    assert app.control_panel.selected_champions() == {"ENEMY:Viego", "ALLY:Lux"}

    app._on_roster(VIEGO_POSSESSING)
    assert app.control_panel.selected_champions() == {"ENEMY:Ahri", "ALLY:Lux"}
    app._on_roster(VIEGO_GAME)  # possession over
    assert app.control_panel.selected_champions() == {"ENEMY:Viego", "ALLY:Lux"}


def test_champion_swap_leaves_a_hidden_map_hidden(qapp, tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    app.show()
    app._on_roster(VIEGO_GAME)
    app.map_window.hide()  # the user closed the map mid-game
    app._on_roster(VIEGO_POSSESSING)
    assert not app.map_window.isVisible()


def test_same_players_after_a_game_end_are_a_new_game(qapp, tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch, cfg={"tracked_roles": ["ENEMY:JUNGLE"]})
    app.show()
    app._on_roster(VIEGO_GAME)
    app.control_panel.set_champion_checked("ALLY:Lux", True)
    app._on_game_ended()
    app._on_roster(VIEGO_GAME)  # a rematch: the roles decide, and the map reopens
    assert app.map_window.isVisible()
    assert app.control_panel.selected_champions() == {"ENEMY:Viego", "ALLY:Lux"}


def test_window_placement_roundtrip_normal(qapp):
    w = QWidget()
    apply_placement(w, [15, 25, 320, 240], "normal")
    rect, state = window_placement(w)
    assert rect == [15, 25, 320, 240]
    assert state == "normal"


def test_window_placement_roundtrip_maximized(qapp):
    w = QWidget()
    apply_placement(w, [15, 25, 320, 240], "maximized")
    assert w.isMaximized()
    _rect, state = window_placement(w)
    assert state == "maximized"


def test_window_placement_roundtrip_fullscreen(qapp):
    w = QWidget()
    apply_placement(w, [15, 25, 320, 240], "fullscreen")
    assert w.isFullScreen()
    _rect, state = window_placement(w)
    assert state == "fullscreen"


def test_place_windows_restores_maximized_map(qapp, tmp_path, monkeypatch):
    app = _make_app(
        tmp_path, monkeypatch, cfg={"map_geom": [10, 10, 400, 300], "map_state": "maximized"}
    )
    app._place_windows()
    assert app.map_window.isMaximized()


def test_save_config_persists_map_state(qapp, tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    app.map_window.setGeometry(12, 22, 300, 200)
    apply_placement(app.map_window, None, "maximized")
    app._save_config()
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["map_state"] == "maximized"


def test_selected_model_persists_to_config(qapp, tmp_path, monkeypatch):
    # The model the app started with is written back on save, so reopening the
    # program keeps the same detector.
    app = _make_app(tmp_path, monkeypatch, model_path="data/models/boboyes/yolo11s-minimap.pt")
    app._save_config()
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["model_path"] == "data/models/boboyes/yolo11s-minimap.pt"

    # A later in-app switch also persists.
    app._model_path = "data/models/custom/best.pt"
    app._save_config()
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["model_path"] == "data/models/custom/best.pt"


GOOD, BROKEN = "data/models/good/best.pt", "data/models/broken/best.pt"


def _app_with_models(tmp_path, monkeypatch):
    """An app whose dropdown lists a loadable and a broken model; the list of
    pending loads lets a test run them when (and in the order) it wants."""
    from types import SimpleNamespace

    import leaguemap.app as app_mod
    import leaguemap.detector as detector_mod

    def _detector(path, conf):
        if path == BROKEN:
            raise RuntimeError("failed finding central directory")
        return SimpleNamespace(path=path, device="cpu", model=SimpleNamespace(names={0: "Ahri"}))

    app = _make_app(tmp_path, monkeypatch, model_path="data/models/boboyes/yolo11s-minimap.pt")
    app.control_panel.set_models([app._model_path, GOOD, BROKEN], app._model_path)
    loads = []
    monkeypatch.setattr(detector_mod, "Detector", _detector)
    monkeypatch.setattr(
        app_mod.threading, "Thread",
        lambda target, daemon: SimpleNamespace(start=lambda: loads.append(target)),
    )

    def pick(path):
        app.control_panel.model_combo.setCurrentIndex(app.control_panel._model_values.index(path))

    def saved():
        app._save_config()
        return json.loads((tmp_path / "config.json").read_text())["model_path"]

    return app, pick, loads, saved


def test_a_picked_model_is_saved_only_after_it_loaded(qapp, tmp_path, monkeypatch):
    app, pick, loads, saved = _app_with_models(tmp_path, monkeypatch)
    start = app._model_path

    pick(BROKEN)
    assert saved() == start
    loads.pop()()  # fails
    assert saved() == start

    pick(GOOD)
    assert saved() == start
    loads.pop()()
    assert saved() == GOOD
    assert app.controller.detector.path == GOOD


def test_the_last_picked_model_wins_over_a_slower_load(qapp, tmp_path, monkeypatch):
    app, pick, loads, saved = _app_with_models(tmp_path, monkeypatch)
    start = app._model_path
    pick(GOOD)
    pick(start)  # changed his mind while GOOD still loads
    good, back = loads
    back()
    good()
    assert app.controller.detector.path == start
    assert saved() == start


def test_new_champion_note_names_the_training_button(qapp, tmp_path, monkeypatch):
    import leaguemap.training.champions as champions

    app = _make_app(tmp_path, monkeypatch)
    app._model_classes = ["Ahri"]
    monkeypatch.setattr(champions, "current_champion_keys", lambda: ["Ahri", "Zaahen"])
    app._check_model_updates()
    assert app.control_panel.training_btn.text() in app.control_panel.update_note.text()


def test_stop_waits_for_a_tick_stuck_in_the_game_api_timeout(qapp, tmp_path, monkeypatch):
    import time
    from types import SimpleNamespace

    from leaguemap.worker import PerceptionWorker

    app = _make_app(tmp_path, monkeypatch)
    ticking = []
    slow = SimpleNamespace(geometry=None, tick=lambda: (ticking.append(1), time.sleep(2.0)))
    worker = app._worker = PerceptionWorker(slow, lambda: 8, lambda: True)
    worker.start()
    try:
        while not ticking:
            time.sleep(0.01)
        app.stop()
        assert not worker.isRunning()  # destroying a running QThread aborts the process
    finally:
        worker.wait()

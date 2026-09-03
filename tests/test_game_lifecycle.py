"""Cross-game lifecycle: the map window exists only while a game is on, the
tracked ROLES carry over to whoever fills them next game, and the map window's
placement (position, maximized, fullscreen) survives restarts."""
import json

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


def _make_app(tmp_path, monkeypatch, cfg=None, model_path=None):
    import leaguemap.app as app_mod

    monkeypatch.setattr(app_mod, "LOG_FILE", tmp_path / "leaguemap.log")
    monkeypatch.setattr(app_mod, "CONFIG_FILE", tmp_path / "config.json")
    if cfg:
        (tmp_path / "config.json").write_text(json.dumps(cfg))
    app = app_mod.LeagueMapApp(
        detector=object(),
        geometry=None,
        gamestate_reader=lambda: None,
        capture_factory=lambda geom: None,
        league_running=lambda: False,
        calibration_path=tmp_path / "minimap.json",
        model_path=model_path,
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

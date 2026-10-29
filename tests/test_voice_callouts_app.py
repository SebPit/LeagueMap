"""Voice callouts wired into the app: the world states the worker delivers reach
the callout rules, their lines reach the voice, and the control panel's voice
settings reach both and survive a restart.

The voice is a FakeAnnouncer (tests/test_game_lifecycle.py), so nothing here
needs, or ever plays through, a real speech engine."""
import json

from test_game_lifecycle import (  # noqa: F401 (an autouse fixture applies where imported)
    GAME1,
    GAME2,
    VIEGO_GAME,
    VIEGO_POSSESSING,
    FakeAnnouncer,
    _make_app,
    free_apps_after_each_test,
)

from leaguemap.callouts import CalloutSettings
from leaguemap.state import Sighting, WorldState
from leaguemap.voice import SAMPLE_LINE

DT = 0.125  # 8 Hz
ENEMY_TOP_JUNGLE = (7101.0, 10900.0)  # from the blue side (ORDER, our team)
BOT_RIVER = (9800.0, 5200.0)


def _world(t, live):
    """A world state with the given unit keys seen live at the given positions."""
    sightings = {}
    for key, xy in live.items():
        team, champ = key.split(":")
        sightings[key] = Sighting(
            champion_key=champ, team=team, world_xy=xy, minimap_px=(0.0, 0.0),
            confidence=0.9, last_seen_gametime=t, age_seconds=0.0, is_live=True,
        )
    return WorldState(game_time=t, sightings=sightings)


def _play(app, start, seconds, live=None):
    """Feed `seconds` of 8 Hz world states starting at game time `start`."""
    for i in range(round(seconds / DT)):
        app._on_world_state(_world(start + i * DT, live or {}), set(), 60.0)


def test_enemy_jungler_first_seen_is_spoken_once(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, announcer=voice)
    app._on_roster(GAME1)  # enemy jungler: Aatrox; we are ORDER (blue)

    _play(app, 95.0, 3.0, {"ENEMY:Aatrox": ENEMY_TOP_JUNGLE})

    assert voice.spoken == [("Jungler, enemy top side jungle", "JUNGLE", False)]
    log = (tmp_path / "leaguemap.log").read_text(encoding="utf-8")
    assert "1:35" in log and "Jungler, enemy top side jungle" in log


def test_one_frame_misdetection_is_not_spoken(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, announcer=voice)
    app._on_roster(GAME1)

    _play(app, 95.0, DT, {"ENEMY:Aatrox": ENEMY_TOP_JUNGLE})
    _play(app, 95.0 + DT, 1.0)
    assert voice.spoken == []


def test_reappearance_is_spoken_but_not_after_15_minutes(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, announcer=voice)
    app._on_roster(GAME1)
    aatrox_in_river = {"ENEMY:Aatrox": BOT_RIVER}

    _play(app, 300.0, 1.0, aatrox_in_river)
    _play(app, 301.0, 20.0)                   # in the fog 20 s
    _play(app, 321.0, 1.0, aatrox_in_river)   # shows up again: said again
    assert [text for text, _key, _force in voice.spoken] == ["Jungler, bot river"] * 2

    # In the fog until 15:02 (frames in between change nothing: only the gap counts).
    _play(app, 902.0, 2.0, aatrox_in_river)
    assert len(voice.spoken) == 2             # laning phase over: silent


def test_viego_possession_while_visible_is_not_a_new_callout(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, announcer=voice)
    app._on_roster(VIEGO_GAME)  # the enemy jungler is Viego

    _play(app, 200.0, 1.0, {"ENEMY:Viego": ENEMY_TOP_JUNGLE})
    app._on_roster(VIEGO_POSSESSING)  # same players: he now shows as Ahri
    _play(app, 201.0, 2.0, {"ENEMY:Ahri": ENEMY_TOP_JUNGLE})
    app._on_roster(VIEGO_GAME)  # and back
    _play(app, 203.0, 2.0, {"ENEMY:Viego": ENEMY_TOP_JUNGLE})

    assert voice.spoken == [("Jungler, enemy top side jungle", "JUNGLE", False)]


def test_game_end_stops_the_voice_and_forgets_the_game(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, announcer=voice)
    app._on_roster(GAME1)
    _play(app, 100.0, 1.0, {"ENEMY:Aatrox": BOT_RIVER})
    assert len(voice.spoken) == 1

    app._on_game_ended()
    assert voice.stops == 1  # a line still queued or playing is about the old game

    # Next game: his first sighting counts as a first sighting again, even though
    # the previous game saw him moments before on the game clock.
    app._on_roster(GAME1)
    _play(app, 101.0, 1.0, {"ENEMY:Aatrox": BOT_RIVER})
    assert len(voice.spoken) == 2


def test_each_new_game_gets_a_fresh_speech_engine(qapp, tmp_path, monkeypatch):
    # winrt binds the Windows default audio output when the engine is created,
    # so the engine made at startup may talk to a device the user left since.
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, announcer=voice)

    app._on_roster(VIEGO_GAME)
    assert voice.engine_resets == 1
    app._on_roster(VIEGO_POSSESSING)  # a champion swap is not a new game
    app._on_roster(VIEGO_GAME)
    app._on_roster(VIEGO_GAME)  # nor is the same roster again
    assert voice.engine_resets == 1

    app._on_game_ended()
    app._on_roster(GAME2)
    assert voice.engine_resets == 2


def test_startup_applies_voice_config(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    cfg = {
        "voice_enabled": False, "voice_roles": ["JUNGLE", "MIDDLE"],
        "voice_hidden_seconds": 20, "voice_cutoff_minutes": 0, "voice_volume": 35,
    }
    app = _make_app(tmp_path, monkeypatch, cfg=cfg, announcer=voice)

    assert app.control_panel.voice_settings() == {
        "enabled": False, "roles": ["JUNGLE", "MIDDLE"],
        "hidden_seconds": 20, "cutoff_minutes": 0, "volume": 35,
    }
    assert app.callouts.settings == CalloutSettings(
        roles=frozenset({"JUNGLE", "MIDDLE"}), hidden_seconds=20, cutoff_minutes=0
    )
    assert voice.is_enabled is False
    assert voice.volume == 35
    assert voice.availability_checks == 1


def test_config_without_voice_keys_uses_the_defaults(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, cfg={"max_age": 30}, announcer=voice)

    assert app.callouts.settings == CalloutSettings(
        roles=frozenset({"JUNGLE"}), hidden_seconds=12, cutoff_minutes=15
    )
    assert voice.is_enabled is True
    assert voice.volume == 80


def test_panel_changes_reach_the_callouts_and_the_voice(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, announcer=voice)
    panel = app.control_panel

    panel.voice_role_checks["MIDDLE"].setChecked(True)
    panel.voice_hidden_spin.setValue(20)
    panel.voice_cutoff_spin.setValue(0)
    panel.voice_volume.setValue(35)
    panel.voice_check.setChecked(False)

    assert app.callouts.settings == CalloutSettings(
        roles=frozenset({"JUNGLE", "MIDDLE"}), hidden_seconds=20, cutoff_minutes=0
    )
    assert voice.volume == 35
    assert voice.is_enabled is False
    assert app._cfg["voice_enabled"] is False
    assert app._cfg["voice_roles"] == ["JUNGLE", "MIDDLE"]


def test_settings_change_mid_game_keeps_what_the_callouts_know(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, announcer=voice)
    app._on_roster(GAME1)
    _play(app, 100.0, 1.0, {"ENEMY:Aatrox": BOT_RIVER})

    app.control_panel.voice_hidden_spin.setValue(20)  # while he stays visible
    _play(app, 101.0, 2.0, {"ENEMY:Aatrox": BOT_RIVER})
    assert len(voice.spoken) == 1


def test_test_button_speaks_the_sample_even_when_voice_is_off(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, announcer=voice)
    app.control_panel.voice_check.setChecked(False)

    app.control_panel.voice_test_btn.click()
    assert voice.spoken == [(SAMPLE_LINE, "test", True)]


def test_no_speech_engine_disables_the_voice_controls(qapp, tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch, announcer=FakeAnnouncer(available=False))
    panel = app.control_panel
    assert not panel.voice_check.isEnabled()
    assert not panel.voice_test_btn.isEnabled()
    assert panel.voice_note.text()
    assert not panel.voice_note.isHidden()


def test_working_speech_engine_shows_no_note(qapp, tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch, announcer=FakeAnnouncer(available=True))
    assert app.control_panel.voice_check.isEnabled()
    assert app.control_panel.voice_note.isHidden()


def test_app_builds_its_own_voice_announcer_by_default(qapp, tmp_path, monkeypatch):
    import leaguemap.app as app_mod
    import leaguemap.voice as voice_mod

    def no_engine():
        raise RuntimeError("no usable text-to-speech engine")

    # The default factory is the real Windows TTS; never create it in a test.
    monkeypatch.setattr(voice_mod, "default_tts_factory", no_engine)
    monkeypatch.setattr(app_mod, "LOG_FILE", tmp_path / "leaguemap.log")
    monkeypatch.setattr(app_mod, "CONFIG_FILE", tmp_path / "config.json")
    # As in _make_app: no startup sweep of the real data/ in a background thread.
    monkeypatch.setattr(app_mod.LeagueMapApp, "_sweep_training_scratch", lambda self: None)
    app = app_mod.LeagueMapApp(
        detector=object(),
        geometry=None,
        gamestate_reader=lambda: None,
        capture_factory=lambda geom: None,
        league_running=lambda: False,
        calibration_path=tmp_path / "minimap.json",
    )
    assert isinstance(app.announcer, voice_mod.VoiceAnnouncer)
    assert not app.control_panel.voice_check.isEnabled()
    assert not app.control_panel.voice_note.isHidden()


def test_shutdown_stops_the_voice(qapp, tmp_path, monkeypatch):
    voice = FakeAnnouncer()
    app = _make_app(tmp_path, monkeypatch, announcer=voice)
    app._shutdown()
    assert voice.stops == 1


def test_voice_settings_persist_across_restart(qapp, tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    panel = app.control_panel
    panel.voice_check.setChecked(False)
    panel.voice_role_checks["UTILITY"].setChecked(True)
    panel.voice_hidden_spin.setValue(8)
    panel.voice_cutoff_spin.setValue(20)
    panel.voice_volume.setValue(55)
    app._save_config()

    saved = json.loads((tmp_path / "config.json").read_text())
    assert {k: v for k, v in saved.items() if k.startswith("voice_")} == {
        "voice_enabled": False, "voice_roles": ["JUNGLE", "UTILITY"],
        "voice_hidden_seconds": 8, "voice_cutoff_minutes": 20, "voice_volume": 55,
    }

    voice = FakeAnnouncer()
    again = _make_app(tmp_path, monkeypatch, announcer=voice)  # reopening the program
    assert again.control_panel.voice_settings() == panel.voice_settings()
    assert again.callouts.settings == CalloutSettings(
        roles=frozenset({"JUNGLE", "UTILITY"}), hidden_seconds=8, cutoff_minutes=20
    )
    assert (voice.is_enabled, voice.volume) == (False, 55)

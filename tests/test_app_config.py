"""Tests for persisted UI config (settings + window geometry between runs)."""
import json

from leaguemap.app_config import DEFAULTS, load_config, save_config


def test_load_returns_defaults_when_missing(tmp_path):
    cfg = load_config(tmp_path / "none.json")
    assert cfg["max_age"] == DEFAULTS["max_age"]
    assert cfg["update_hz"] == DEFAULTS["update_hz"]


def test_save_then_load_roundtrip(tmp_path):
    p = tmp_path / "config.json"
    save_config(p, {"max_age": 25, "update_hz": 5, "panel_geom": [0, 0, 300, 600], "map_geom": [300, 0, 600, 600]})
    cfg = load_config(p)
    assert cfg["max_age"] == 25
    assert cfg["update_hz"] == 5
    assert cfg["map_geom"] == [300, 0, 600, 600]


def test_load_merges_partial_over_defaults(tmp_path):
    p = tmp_path / "config.json"
    p.write_text('{"max_age": 30}')
    cfg = load_config(p)
    assert cfg["max_age"] == 30
    assert cfg["update_hz"] == DEFAULTS["update_hz"]  # missing keys filled


def test_heading_mode_defaults_to_smoothed_and_persists(tmp_path):
    assert DEFAULTS["heading_mode"] == "smoothed"
    p = tmp_path / "config.json"
    save_config(p, {"heading_mode": "last2"})
    assert load_config(p)["heading_mode"] == "last2"


VOICE_KEYS = (
    "voice_enabled", "voice_roles", "voice_hidden_seconds", "voice_cutoff_minutes", "voice_volume"
)


def test_voice_callouts_default_to_the_enemy_jungler_only():
    assert DEFAULTS["voice_enabled"] is True
    assert DEFAULTS["voice_roles"] == ["JUNGLE"]
    assert DEFAULTS["voice_hidden_seconds"] == 12
    assert DEFAULTS["voice_cutoff_minutes"] == 15
    assert DEFAULTS["voice_volume"] == 80


def test_config_from_before_voice_callouts_gets_voice_defaults(tmp_path):
    # A real pre-voice config file: every key it has is kept, the voice keys
    # it lacks come from DEFAULTS.
    p = tmp_path / "config.json"
    p.write_text(json.dumps({
        "max_age": 30, "update_hz": 8, "panel_geom": [0, 0, 320, 640], "map_geom": None,
        "map_state": "normal", "tracked_roles": ["ENEMY:JUNGLE"], "league_screen": 1,
        "display_scale": 1.25, "heading_mode": "last2", "model_path": None,
    }))
    cfg = load_config(p)
    assert cfg["max_age"] == 30
    assert cfg["tracked_roles"] == ["ENEMY:JUNGLE"]
    assert {k: cfg[k] for k in VOICE_KEYS} == {k: DEFAULTS[k] for k in VOICE_KEYS}


def test_voice_settings_roundtrip(tmp_path):
    p = tmp_path / "config.json"
    voice = {
        "voice_enabled": False, "voice_roles": ["JUNGLE", "MIDDLE"],
        "voice_hidden_seconds": 20, "voice_cutoff_minutes": 0, "voice_volume": 35,
    }
    save_config(p, voice)
    cfg = load_config(p)
    assert {k: cfg[k] for k in VOICE_KEYS} == voice


def test_loaded_config_does_not_share_default_lists(tmp_path):
    # The app edits list values of its config; that must never leak into
    # DEFAULTS (and from there into the next load).
    cfg = load_config(tmp_path / "none.json")
    cfg["voice_roles"].append("MIDDLE")
    cfg["tracked_roles"].append("ENEMY:TOP")
    assert DEFAULTS["voice_roles"] == ["JUNGLE"]
    assert DEFAULTS["tracked_roles"] == []

"""Tests for persisted UI config (settings + window geometry between runs)."""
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

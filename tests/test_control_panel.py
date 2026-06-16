"""Offscreen tests for the ControlPanel selection logic."""
import json
from pathlib import Path

from leaguemap.gamestate import parse_roster


def _roster():
    data = json.loads((Path(__file__).parent / "fixtures" / "game_10players.json").read_text())
    return parse_roster(data)


def test_control_panel_defaults_to_tracking_enemies(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.set_roster(_roster())

    selected = panel.selected_champions()
    assert selected == {"ENEMY:Darius", "ENEMY:LeeSin", "ENEMY:Ahri", "ENEMY:Ezreal", "ENEMY:Nautilus"}
    assert "ALLY:Garen" not in selected  # allies present but unchecked


def test_control_panel_toggle_updates_selection(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.set_roster(_roster())
    panel.set_champion_checked("ALLY:Garen", True)

    assert "ALLY:Garen" in panel.selected_champions()


def test_control_panel_update_note_shows_and_hides(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.update_note_ready.emit("3 new champions")
    assert panel.update_note.text() == "3 new champions"
    assert not panel.update_note.isHidden()


def test_control_panel_heading_mode_defaults_to_smoothed_and_roundtrips(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    assert panel.heading_mode() == "smoothed"  # the robust method is the default
    panel.set_heading_mode("last2")
    assert panel.heading_mode() == "last2"


def test_control_panel_heading_mode_change_emits_signal(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    seen = []
    panel.heading_mode_changed.connect(lambda: seen.append(panel.heading_mode()))
    panel.set_heading_mode("last2")
    assert seen == ["last2"]

    panel.update_note_ready.emit("")  # nothing to report -> non-obstructive
    assert panel.update_note.isHidden()


def test_control_panel_display_scale(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    assert panel.display_scale() == 0.0  # Auto by default
    panel.set_display_scale(1.25)
    assert panel.display_scale() == 1.25
    panel.set_display_scale(999.0)  # unknown -> Auto
    assert panel.display_scale() == 0.0


def test_control_panel_max_age_reflects_slider(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.set_max_age(25)
    assert panel.max_age() == 25.0

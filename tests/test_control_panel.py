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


def test_control_panel_scrolls_instead_of_outgrowing_short_screens(qapp):
    """With a full roster the content is far taller than 1366x768 or a 1080p
    laptop at 150% leaves room for: the panel scrolls it rather than demanding
    that height, and every champion checkbox is still in the scrolled content."""
    from PySide6.QtWidgets import QCheckBox, QScrollArea

    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.set_roster(_roster())
    content = panel.findChild(QScrollArea).widget()

    assert content.minimumSizeHint().height() > 450  # it doesn't all fit...
    assert panel.minimumSizeHint().height() < 450  # ...yet the window can be short
    champs = panel.champ_box.findChildren(QCheckBox)
    assert len(champs) == 10
    assert all(content.isAncestorOf(w) for w in [*champs, panel.voice_box, panel.status])


def test_control_panel_scroll_area_is_invisible_and_vertical_only(qapp):
    from PySide6.QtCore import QMargins, Qt
    from PySide6.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget

    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.set_roster(_roster())
    scroll = panel.findChild(QScrollArea)
    content = scroll.widget()
    window = QWidget()  # styles give a window's layout wider margins than a child's

    # When everything fits the panel looks exactly as before: no frame, and the
    # content keeps the margins the window itself used to have.
    assert scroll.widgetResizable()
    assert scroll.frameShape() == QFrame.NoFrame
    assert panel.layout().contentsMargins() == QMargins(0, 0, 0, 0)
    assert content.layout().contentsMargins() == QVBoxLayout(window).contentsMargins()
    # Never scrolled sideways: the window can't get narrower than the content
    # plus a vertical scrollbar (with Windows' fonts that's 296 px, inside the
    # default 320; not asserted, as offscreen fallback fonts are far wider).
    assert scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    need = content.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width()
    assert panel.minimumSizeHint().width() >= need


def test_control_panel_widens_for_a_champion_label_wider_than_it(qapp):
    """The roster arrives after the panel is shown. Nothing scrolls sideways, so
    a label wider than the panel must widen the window rather than be cut off."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QScrollArea

    from leaguemap.control_panel import ControlPanel
    from leaguemap.gamestate import PlayerEntry, Roster

    panel = ControlPanel()
    panel.setAttribute(Qt.WA_DontShowOnScreen, True)
    panel.resize(320, 640)
    panel.show()
    qapp.processEvents()
    try:
        nunu = PlayerEntry("Nunu", "Nunu & Willump with a far longer name", "CHAOS", "E", position="JUNGLE")
        panel.set_roster(Roster(players=(nunu,), active_team="ORDER"))
        for _ in range(3):
            qapp.processEvents()
        scroll = panel.findChild(QScrollArea)
        needed = scroll.widget().minimumSizeHint().width()
        assert needed > 320  # the label really is wider than the panel was
        assert scroll.viewport().width() >= needed
    finally:
        panel.close()


# --- mouse wheel in the scrolled panel ------------------------------------------

_WHEELED_SETTINGS = (  # every control that would take a wheel notch, top to bottom
    "expiry", "hz", "arrow_combo", "screen_combo", "scale_combo", "model_combo",
    "voice_hidden_spin", "voice_cutoff_spin", "voice_volume",
)


def _short_active_panel(qapp):
    """A full panel too short for its content, 'shown' off screen and active, so
    QTest's wheel events reach it like a user's: to the widget under the cursor
    first (focusing it if its policy says so), then up until one accepts."""
    import warnings
    from types import SimpleNamespace

    from PySide6.QtCore import QRect, Qt
    from PySide6.QtWidgets import QApplication

    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.setAttribute(Qt.WA_DontShowOnScreen, True)
    panel.set_models(["a.pt", "b.pt", "c.pt"], current="a.pt")
    screen = SimpleNamespace(geometry=lambda: QRect(0, 0, 1920, 1080))
    panel.populate_screens([screen, screen])
    panel.set_roster(_roster())
    panel.resize(320, 250)
    panel.show()
    with warnings.catch_warnings():  # offscreen has no window manager to click it active
        warnings.simplefilter("ignore", DeprecationWarning)
        QApplication.setActiveWindow(panel)
    qapp.processEvents()
    return panel


def _panel_settings(panel) -> dict:
    return {
        "model": panel.selected_model(), "arrow": panel.heading_mode(),
        "screen": panel.selected_screen_index(), "scale": panel.display_scale(),
        "max_age": panel.max_age(), "hz": panel.update_hz(), **panel.voice_settings(),
    }


def _scroll_to(panel, widget):
    """Scroll `widget` to near the top of the view; returns the scrollbar."""
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QScrollArea

    scroll = panel.findChild(QScrollArea)
    bar = scroll.verticalScrollBar()
    bar.setValue(widget.mapTo(scroll.widget(), QPoint(0, 0)).y() - 20)
    assert bar.value() < bar.maximum()  # still room to scroll down
    return bar


def _wheel_down_over(panel, widget) -> None:
    """One notch down with the cursor on `widget` (which must be in view)."""
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    pos = widget.mapTo(panel, widget.rect().center())
    under = panel.childAt(pos)
    assert under is widget or widget.isAncestorOf(under)  # really under the cursor
    QTest.wheelEvent(panel.windowHandle(), pos, QPoint(0, -120))


def test_mouse_wheel_scrolls_past_settings_instead_of_changing_them(qapp):
    """Wheeling down to the champion list slides combos, spin boxes and sliders
    under a still cursor: one the user hasn't clicked passes the wheel on to the
    panel rather than switching the model or turning the volume down."""
    panel = _short_active_panel(qapp)
    try:
        before = _panel_settings(panel)
        for name in _WHEELED_SETTINGS:
            widget = getattr(panel, name)
            bar = _scroll_to(panel, widget)
            start = bar.value()
            _wheel_down_over(panel, widget)
            assert _panel_settings(panel) == before, name
            assert bar.value() > start, name
            assert not widget.hasFocus(), name  # the wheel doesn't focus it either
    finally:
        panel.close()


def test_a_clicked_setting_takes_the_wheel_until_the_panel_is_scrolled(qapp):
    """Clicking a control first still lets the wheel adjust it. Scrolling the
    panel with the cursor elsewhere moves on from it, so it can't grab the
    wheel later as it slides under the cursor."""
    from PySide6.QtCore import Qt

    panel = _short_active_panel(qapp)
    try:
        volume = panel.voice_settings()["volume"]
        _scroll_to(panel, panel.voice_volume)
        panel.voice_volume.setFocus(Qt.MouseFocusReason)  # as clicking it does
        _wheel_down_over(panel, panel.voice_volume)
        assert panel.voice_settings()["volume"] < volume

        volume = panel.voice_settings()["volume"]
        _wheel_down_over(panel, panel.voice_test_btn)  # scroll from beside it
        assert not panel.voice_volume.hasFocus()
        bar = _scroll_to(panel, panel.voice_volume)
        start = bar.value()
        _wheel_down_over(panel, panel.voice_volume)
        assert panel.voice_settings()["volume"] == volume
        assert bar.value() > start
    finally:
        panel.close()


# --- voice callouts -------------------------------------------------------------

VOICE_DEFAULTS = {
    "enabled": True, "roles": ["JUNGLE"], "hidden_seconds": 12, "cutoff_minutes": 15, "volume": 80,
}
OTHER_VOICE = {
    "enabled": False, "roles": ["JUNGLE", "MIDDLE", "UTILITY"],
    "hidden_seconds": 20, "cutoff_minutes": 0, "volume": 35,
}


def _voice_controls(panel):
    return [
        panel.voice_check, *panel.voice_role_checks.values(), panel.voice_hidden_spin,
        panel.voice_cutoff_spin, panel.voice_volume, panel.voice_test_btn,
    ]


def test_voice_settings_default_to_the_jungler_only(qapp):
    from leaguemap.control_panel import ControlPanel

    assert ControlPanel().voice_settings() == VOICE_DEFAULTS


def test_voice_section_sits_above_the_champion_list(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    column = panel.champ_box.parentWidget().layout()  # the panel's (scrolled) content
    assert panel.voice_box.title() == "Voice callouts"
    assert column.indexOf(panel.voice_box) == column.indexOf(panel.champ_box) - 1


def test_voice_role_checkboxes_follow_the_callout_roles(qapp):
    from leaguemap.callouts import ROLES
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    assert tuple(panel.voice_role_checks) == ROLES
    assert [cb.text() for cb in panel.voice_role_checks.values()] == [
        "Jungler", "Mid", "Top", "Bot", "Support"
    ]


def test_voice_number_controls_ranges_and_units(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    hidden, cutoff, volume = panel.voice_hidden_spin, panel.voice_cutoff_spin, panel.voice_volume
    assert (hidden.minimum(), hidden.maximum(), hidden.suffix()) == (5, 30, " s")
    assert (cutoff.minimum(), cutoff.maximum(), cutoff.suffix()) == (0, 60, " min")
    assert (volume.minimum(), volume.maximum()) == (0, 100)
    assert cutoff.specialValueText() == "never"  # 0 = keep talking all game


def test_voice_settings_roundtrip(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.set_voice_settings(**{**OTHER_VOICE, "roles": ["UTILITY", "MIDDLE", "JUNGLE"]})
    assert panel.voice_settings() == OTHER_VOICE  # roles come back sorted
    assert panel.voice_cutoff_spin.text() == "never"


def test_set_voice_settings_ignores_unknown_roles(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.set_voice_settings(**{**VOICE_DEFAULTS, "roles": ["JUNGLE", "ADC"]})
    assert panel.voice_settings()["roles"] == ["JUNGLE"]


def test_set_voice_settings_does_not_emit(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    seen = []
    panel.voice_settings_changed.connect(lambda: seen.append(panel.voice_settings()))
    panel.set_voice_settings(**OTHER_VOICE)
    assert seen == []


def test_user_changes_emit_voice_settings_changed(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    seen = []
    panel.voice_settings_changed.connect(lambda: seen.append(panel.voice_settings()))

    panel.voice_check.setChecked(False)
    panel.voice_role_checks["MIDDLE"].setChecked(True)
    panel.voice_hidden_spin.setValue(20)
    panel.voice_cutoff_spin.setValue(0)
    panel.voice_volume.setValue(35)

    assert len(seen) == 5
    assert seen[0]["enabled"] is False
    assert seen[1]["roles"] == ["JUNGLE", "MIDDLE"]
    assert seen[-1] == {**OTHER_VOICE, "roles": ["JUNGLE", "MIDDLE"]}


def test_voice_test_button_emits(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    clicks = []
    panel.voice_test_clicked.connect(lambda: clicks.append(True))
    panel.voice_test_btn.click()
    assert clicks == [True]


def test_voice_unavailable_disables_controls_and_shows_note(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    assert panel.voice_note.isHidden()  # nothing to say while voice works

    panel.set_voice_available(False, "No speech engine on this PC")
    assert not any(w.isEnabled() for w in _voice_controls(panel))
    assert panel.voice_note.text() == "No speech engine on this PC"
    assert not panel.voice_note.isHidden()
    assert panel.voice_settings() == VOICE_DEFAULTS  # the saved choice is kept

    panel.set_voice_available(True)
    assert all(w.isEnabled() for w in _voice_controls(panel))
    assert panel.voice_note.isHidden()


def test_voice_unavailable_without_a_reason_still_says_so(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    panel.set_voice_available(False)
    assert panel.voice_note.text()
    assert not panel.voice_note.isHidden()


def test_control_panel_shows_an_ampersand_in_a_champion_name(qapp):
    from dataclasses import replace

    from leaguemap.control_panel import ControlPanel

    roster = _roster()
    first = replace(roster.players[0], display_name="Nunu & Willump")
    panel = ControlPanel()
    panel.set_roster(replace(roster, players=[first, *roster.players[1:]]))

    # Qt takes a single & for a keyboard shortcut and does not draw it
    assert any(cb.text().startswith("Nunu && Willump (") for cb in panel._checks.values())

"""The control-panel window (PySide6): track selection + settings + actions.

Populated from the live roster: a checkbox per champion (enemies checked by
default), plus expiry/update-rate sliders, Calibrate, and the voice-callout
settings. Exposes a small plain-Python API (selected_champions, max_age,
update_hz, voice_settings) so its logic is testable offscreen.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .app_config import DEFAULTS, model_display_label
from .callouts import ROLES

# Running-state dot: green while capturing, amber while idle-waiting, grey off.
DOT_COLORS = {"tracking": "#3fb950", "waiting": "#d29922", "off": "#8b949e"}


def status_level(text: str) -> str:
    """Classify a status message into a running-indicator level."""
    t = text.lower()
    if t.startswith("error"):  # whatever words the error message contains
        return "waiting"
    if "tracking" in t or "in game" in t:
        return "tracking"
    if "not running" in t or "stopped" in t:
        return "off"
    return "waiting"


_SCALE_VALUES = [0.0, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
_SCALE_LABELS = ["Auto", "100%", "125%", "150%", "175%", "200%", "250%"]

# Heading-arrow method: internal value <-> dropdown label (order matters).
_HEADING_VALUES = ["smoothed", "last2"]
_HEADING_LABELS = ["Smoothed (recent path)", "Last 2 frames"]

# Voice-callout role checkboxes: short labels so all five fit the narrow panel.
_VOICE_ROLE_LABELS = {
    "JUNGLE": "Jungler", "MIDDLE": "Mid", "TOP": "Top", "BOTTOM": "Bot", "UTILITY": "Support",
}
_NO_VOICE_NOTE = "No speech engine found on this PC — voice callouts are off."

# Custom and blind-pick games: the ticks can't follow the saved roles, nor become them.
_NO_POSITIONS_NOTE = "No positions in this game — changes here are not remembered."
_ROLES_UNKNOWN_NOTE = (
    "No positions in this game — all enemies are ticked instead of your saved roles. "
    "Changes here are not remembered."
)

# Controls that take a mouse-wheel notch as a change of their value. Only these:
# QScrollBar is a slider too, and the scroll area's own must keep the wheel.
_WHEEL_GRABBERS = (QComboBox, QAbstractSpinBox, QSlider)


class _VerticalScrollArea(QScrollArea):
    """Frameless, vertical-only scrolling: never narrower than its content (plus
    a scrollbar), so nothing is cut off sideways, but as short as you like."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        if self.widget() is not None:
            bar = self.verticalScrollBar().sizeHint().width()
            hint.setWidth(self.widget().minimumSizeHint().width() + bar)
        return hint

    def event(self, e: QEvent) -> bool:
        if e.type() == QEvent.LayoutRequest:  # the content was re-laid out (e.g. roster)
            self.updateGeometry()  # so the window re-reads the minimum width above
        return super().event(e)

    # The wheel scrolls the panel. Scrolling slides combos, spin boxes and sliders
    # under a still cursor, and each would take the wheel and change its setting
    # (switch the model, turn the volume down), so one takes it only once clicked.
    def setWidget(self, w: QWidget) -> None:
        super().setWidget(w)
        for c in w.findChildren(QWidget):
            if isinstance(c, _WHEEL_GRABBERS):
                c.setFocusPolicy(Qt.StrongFocus)  # not WheelFocus: the wheel mustn't focus it
                c.installEventFilter(self)

    def eventFilter(self, obj, e: QEvent) -> bool:
        if e.type() == QEvent.Wheel and isinstance(obj, _WHEEL_GRABBERS) and not obj.hasFocus():
            e.ignore()  # so Qt hands it on up to this scroll area
            return True
        return super().eventFilter(obj, e)

    def wheelEvent(self, e) -> None:
        super().wheelEvent(e)
        # Scrolling moves on from a clicked control, or it would grab the wheel
        # as soon as it slides under the cursor.
        focused = QApplication.focusWidget()
        if isinstance(focused, _WHEEL_GRABBERS) and self.widget().isAncestorOf(focused):
            focused.clearFocus()


class ControlPanel(QWidget):
    closed = Signal()  # the user closed the panel
    calibrate_clicked = Signal()
    debug_clicked = Signal()
    show_map_clicked = Signal()
    selection_changed = Signal()
    heading_mode_changed = Signal()  # arrow-direction method toggled
    model_changed = Signal()  # user picked a different detector checkpoint
    model_loaded = Signal(str, object)  # background load -> path, detector (None: failed)
    training_clicked = Signal()  # open the Training dialog
    update_note_ready = Signal(str)  # background model-currency check -> note
    voice_settings_changed = Signal()  # the user changed a voice-callout setting
    voice_test_clicked = Signal()  # speak a sample line now

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LeagueMap — Control")
        self._checks: dict[str, QCheckBox] = {}
        self._roster = None
        self._model_values: list[str] = []
        self._populating_models = False
        self._setting_voice = False
        self._build()

    def _build(self) -> None:
        # Everything lives in a scroll area: with a full roster and the voice box
        # the content is ~850 px tall, more than a 1366x768 screen or a 1080p
        # laptop at 150% has room for, and Qt won't shrink a window below it.
        content = QWidget()
        root = QVBoxLayout(content)

        # Running indicator: a colored dot + the status text. The perception
        # worker auto-runs and self-idles, so the dot (not a Start/Stop button)
        # is how the user sees whether it's tracking, waiting, or off.
        status_row = QHBoxLayout()
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet(f"color: {DOT_COLORS['off']};")
        status_row.addWidget(self.status_dot)
        self.status = QLabel("Waiting for League…")
        self.status.setWordWrap(True)  # an error text would widen the whole panel
        status_row.addWidget(self.status, 1)
        root.addLayout(status_row)

        # Small, non-obstructive note: only shown if the model is missing champions.
        self.update_note = QLabel("")
        self.update_note.setStyleSheet("color: #b9a44a; font-size: 10px;")
        self.update_note.setWordWrap(True)
        self.update_note.setVisible(False)
        root.addWidget(self.update_note)
        self.update_note_ready.connect(self._apply_update_note)

        buttons = QHBoxLayout()
        self.calibrate_btn = QPushButton("Calibrate")
        self.debug_btn = QPushButton("Debug Console")
        self.calibrate_btn.clicked.connect(self.calibrate_clicked)
        self.debug_btn.clicked.connect(self.debug_clicked)
        for b in (self.calibrate_btn, self.debug_btn):
            buttons.addWidget(b)
        root.addLayout(buttons)
        self.map_btn = QPushButton("Show map")
        self.map_btn.setToolTip("Open the map window again. Only during a game.")
        self.map_btn.setEnabled(False)
        self.map_btn.clicked.connect(self.show_map_clicked)
        root.addWidget(self.map_btn)

        self.expiry = QSlider(Qt.Horizontal)
        self.expiry.setRange(5, 180)
        self.expiry.setValue(60)
        self.expiry_label = QLabel("Hide after: 60s")
        self.expiry.valueChanged.connect(lambda v: self.expiry_label.setText(f"Hide after: {v}s"))
        root.addWidget(self.expiry_label)
        root.addWidget(self.expiry)

        self.hz = QSlider(Qt.Horizontal)
        self.hz.setRange(2, 10)
        self.hz.setValue(8)
        self.hz_label = QLabel("Update: 8 Hz")
        self.hz.valueChanged.connect(lambda v: self.hz_label.setText(f"Update: {v} Hz"))
        root.addWidget(self.hz_label)
        root.addWidget(self.hz)

        # Direction-arrow method for missing champions (see view.HEADING_MODES).
        arrow_row = QHBoxLayout()
        arrow_row.addWidget(QLabel("Direction arrow:"))
        self.arrow_combo = QComboBox()
        self.arrow_combo.addItems(_HEADING_LABELS)
        self.arrow_combo.currentIndexChanged.connect(lambda _i: self.heading_mode_changed.emit())
        arrow_row.addWidget(self.arrow_combo, 1)
        root.addLayout(arrow_row)

        # League's monitor + its display scaling (used for calibration).
        mon_row = QHBoxLayout()
        mon_row.addWidget(QLabel("League monitor:"))
        self.screen_combo = QComboBox()
        mon_row.addWidget(self.screen_combo, 1)
        root.addLayout(mon_row)

        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("Display scale:"))
        self.scale_combo = QComboBox()
        self.scale_combo.addItems(_SCALE_LABELS)
        scale_row.addWidget(self.scale_combo, 1)
        root.addLayout(scale_row)

        # Detector checkpoint; repopulated from data/models at startup. The
        # Training button lives here because it produces/updates these checkpoints.
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._emit_model_changed)
        model_row.addWidget(self.model_combo, 1)
        self.training_btn = QPushButton("Training…")
        self.training_btn.setToolTip(
            "Make or retrain a detector model: choose a base model, name, and "
            "parameters. Runs on your GPU (hours — don't play League meanwhile); "
            "a retrained model becomes active only if it passes the checks."
        )
        self.training_btn.clicked.connect(self.training_clicked)
        model_row.addWidget(self.training_btn)
        root.addLayout(model_row)

        root.addWidget(self._build_voice_box())

        self.champ_box = QGroupBox("Track champions")
        self.champ_layout = QVBoxLayout(self.champ_box)
        # Only shown in a game without positions (custom, blind pick).
        self.roster_note = QLabel("")
        self.roster_note.setStyleSheet("color: #b9a44a; font-size: 10px;")
        self.roster_note.setWordWrap(True)
        self.roster_note.setVisible(False)
        self.champ_layout.addWidget(self.roster_note)
        root.addWidget(self.champ_box)
        root.addStretch(1)

        scroll = _VerticalScrollArea()
        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        # Styles give a window wider margins than a child widget: move the
        # window's onto the content so it sits exactly where it used to.
        root.setContentsMargins(outer.contentsMargins())
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def _build_voice_box(self) -> QGroupBox:
        """Spoken callouts during laning: who to announce, when, and how loud."""
        self.voice_box = QGroupBox("Voice callouts")
        box = QVBoxLayout(self.voice_box)

        self.voice_check = QCheckBox("Speak when enemies are spotted")
        box.addWidget(self.voice_check)

        roles = QGridLayout()  # 3 per row: one row of five doesn't fit the panel
        self.voice_role_checks: dict[str, QCheckBox] = {}
        for i, role in enumerate(ROLES):
            cb = QCheckBox(_VOICE_ROLE_LABELS[role])
            self.voice_role_checks[role] = cb
            roles.addWidget(cb, i // 3, i % 3)
        self.voice_role_checks["JUNGLE"].setToolTip(
            "When the enemy jungler appears on the minimap after being off it a while."
        )
        for role in ROLES[1:]:
            self.voice_role_checks[role].setToolTip(
                "When this enemy laner is first seen outside his own lane (a roam)."
            )
        box.addLayout(roles)

        self.voice_hidden_spin = QSpinBox()
        self.voice_hidden_spin.setRange(5, 30)
        self.voice_hidden_spin.setSuffix(" s")
        self.voice_hidden_spin.setToolTip(
            "The jungler is announced again only after he was off the minimap this long."
        )
        box.addLayout(self._voice_row("Off map at least:", self.voice_hidden_spin))

        self.voice_cutoff_spin = QSpinBox()
        self.voice_cutoff_spin.setRange(0, 60)
        self.voice_cutoff_spin.setSuffix(" min")
        self.voice_cutoff_spin.setSpecialValueText("never")  # 0 = talk all game
        self.voice_cutoff_spin.setToolTip("Stop the callouts at this game time (end of laning).")
        box.addLayout(self._voice_row("Quiet after:", self.voice_cutoff_spin))

        volume_row = QHBoxLayout()
        volume_row.addWidget(QLabel("Volume:"))
        self.voice_volume = QSlider(Qt.Horizontal)
        self.voice_volume.setRange(0, 100)
        volume_row.addWidget(self.voice_volume, 1)
        self.voice_test_btn = QPushButton("Test")
        self.voice_test_btn.setToolTip("Speak a sample callout now.")
        self.voice_test_btn.clicked.connect(self.voice_test_clicked)
        volume_row.addWidget(self.voice_test_btn)
        box.addLayout(volume_row)

        # Only shown when this PC can't speak (no Windows speech engine).
        self.voice_note = QLabel("")
        self.voice_note.setStyleSheet("color: #b9a44a; font-size: 10px;")
        self.voice_note.setWordWrap(True)
        self.voice_note.setVisible(False)
        box.addWidget(self.voice_note)

        self.set_voice_settings(
            enabled=DEFAULTS["voice_enabled"],
            roles=DEFAULTS["voice_roles"],
            hidden_seconds=DEFAULTS["voice_hidden_seconds"],
            cutoff_minutes=DEFAULTS["voice_cutoff_minutes"],
            volume=DEFAULTS["voice_volume"],
        )
        self.voice_check.toggled.connect(self._emit_voice_settings_changed)
        for cb in self.voice_role_checks.values():
            cb.toggled.connect(self._emit_voice_settings_changed)
        self.voice_hidden_spin.valueChanged.connect(self._emit_voice_settings_changed)
        self.voice_cutoff_spin.valueChanged.connect(self._emit_voice_settings_changed)
        self.voice_volume.valueChanged.connect(self._emit_voice_settings_changed)
        return self.voice_box

    @staticmethod
    def _voice_row(label: str, spin: QSpinBox) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        row.addWidget(spin)
        row.addStretch(1)
        return row

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().closeEvent(event)
        self.closed.emit()

    # --- API -------------------------------------------------------------
    def set_status(self, text: str, state: str | None = None) -> None:
        """Show a text. The dot goes by `state` if the text is a message about something
        else, such as a model, whose name can contain any word."""
        self.status.setText(text)
        self.status_dot.setStyleSheet(f"color: {DOT_COLORS[status_level(state or text)]};")

    def _apply_update_note(self, text: str) -> None:
        self.update_note.setText(text)
        self.update_note.setVisible(bool(text))

    def set_roster(self, roster, tracked_roles=None, checked=None) -> None:
        """One checkbox per player, checked by the remembered roles, or exactly
        the unit keys in `checked` (a mid-game champion swap keeps the picks)."""
        from .gamestate import unit_key
        from .tracking import default_tracked_keys, has_positions, roles_unknown

        for cb in self._checks.values():
            cb.setParent(None)
        self._checks.clear()
        self._roster = roster

        if checked is None:  # a new game; a swap keeps the note too
            checked = default_tracked_keys(roster, tracked_roles or [])
            note = "" if has_positions(roster) else _NO_POSITIONS_NOTE
            if roles_unknown(roster, tracked_roles or []):
                note = _ROLES_UNKNOWN_NOTE
            self.roster_note.setText(note)
            self.roster_note.setVisible(bool(note))
        # enemies first, then allies, ordered by role then champion
        players = sorted(
            roster.players,
            key=lambda p: (roster.label_of(p) != "ENEMY", p.position, p.champion_key),
        )
        for p in players:
            label = roster.label_of(p)
            uk = unit_key(label, p.champion_key)
            role = f" — {p.position.title()}" if p.position else ""
            name = (p.display_name or p.champion_key).replace("&", "&&")  # a single & would be a shortcut
            cb = QCheckBox(f"{name} ({label.lower()}{role})")
            cb.setChecked(uk in checked)
            cb.toggled.connect(lambda _checked: self.selection_changed.emit())
            self._checks[uk] = cb
            self.champ_layout.addWidget(cb)
        self.map_btn.setEnabled(True)

    def has_roster(self) -> bool:
        return bool(self._checks)

    def tracked_roles(self) -> set[str]:
        from .tracking import tracked_roles_of

        if self._roster is None:
            return set()
        return tracked_roles_of(self._roster, self.selected_champions())

    def clear_roster(self) -> None:
        for cb in self._checks.values():
            cb.setParent(None)
        self._checks.clear()
        self.roster_note.setVisible(False)
        self.map_btn.setEnabled(False)

    def set_champion_checked(self, key: str, checked: bool) -> None:
        if key in self._checks:
            self._checks[key].setChecked(checked)

    def selected_champions(self) -> set[str]:
        return {k for k, cb in self._checks.items() if cb.isChecked()}

    def max_age(self) -> float:
        return float(self.expiry.value())

    def set_max_age(self, value: float) -> None:
        self.expiry.setValue(int(value))

    def update_hz(self) -> int:
        return int(self.hz.value())

    def set_update_hz(self, value: int) -> None:
        self.hz.setValue(int(value))

    def heading_mode(self) -> str:
        return _HEADING_VALUES[self.arrow_combo.currentIndex()]

    def set_heading_mode(self, mode: str) -> None:
        try:
            self.arrow_combo.setCurrentIndex(_HEADING_VALUES.index(mode))
        except ValueError:
            self.arrow_combo.setCurrentIndex(0)  # default: smoothed

    def populate_screens(self, screens) -> None:
        self.screen_combo.clear()
        for i, s in enumerate(screens):
            g = s.geometry()
            self.screen_combo.addItem(f"{i + 1}: {g.width()}x{g.height()}")

    def selected_screen_index(self) -> int:
        return max(0, self.screen_combo.currentIndex())

    def set_selected_screen_index(self, idx: int) -> None:
        if 0 <= idx < self.screen_combo.count():
            self.screen_combo.setCurrentIndex(idx)

    def _emit_model_changed(self, _index: int) -> None:
        if not self._populating_models:
            self.model_changed.emit()

    def set_models(self, paths, current: str | None = None) -> None:
        """Populate the model dropdown without firing model_changed."""
        self._populating_models = True
        try:
            self.model_combo.clear()
            self._model_values = [str(p) for p in paths]
            for p in self._model_values:
                self.model_combo.addItem(model_display_label(p))
        finally:
            self._populating_models = False
        self.select_model(current)

    def select_model(self, path: str | None) -> None:
        """Show this model as the chosen one without firing model_changed."""
        self._populating_models = True
        try:
            if path in self._model_values:
                self.model_combo.setCurrentIndex(self._model_values.index(path))
        finally:
            self._populating_models = False

    def selected_model(self) -> str | None:
        i = self.model_combo.currentIndex()
        return self._model_values[i] if 0 <= i < len(self._model_values) else None

    def _emit_voice_settings_changed(self, *_args) -> None:
        if not self._setting_voice:
            self.voice_settings_changed.emit()

    def voice_settings(self) -> dict:
        return {
            "enabled": self.voice_check.isChecked(),
            "roles": sorted(r for r, cb in self.voice_role_checks.items() if cb.isChecked()),
            "hidden_seconds": self.voice_hidden_spin.value(),
            "cutoff_minutes": self.voice_cutoff_spin.value(),
            "volume": self.voice_volume.value(),
        }

    def set_voice_settings(
        self, *, enabled: bool, roles, hidden_seconds, cutoff_minutes, volume
    ) -> None:
        """Show saved settings without firing voice_settings_changed. Values
        outside a control's range are clamped; unknown roles are ignored."""
        roles = set(roles)
        self._setting_voice = True
        try:
            self.voice_check.setChecked(bool(enabled))
            for role, cb in self.voice_role_checks.items():
                cb.setChecked(role in roles)
            self.voice_hidden_spin.setValue(round(float(hidden_seconds)))
            self.voice_cutoff_spin.setValue(round(float(cutoff_minutes)))
            self.voice_volume.setValue(round(float(volume)))
        finally:
            self._setting_voice = False

    def set_voice_available(self, available: bool, note: str = "") -> None:
        """Grey out the voice controls (keeping their values) when this PC has no
        speech engine, with a short note saying why."""
        for w in (
            self.voice_check, *self.voice_role_checks.values(), self.voice_hidden_spin,
            self.voice_cutoff_spin, self.voice_volume, self.voice_test_btn,
        ):
            w.setEnabled(available)
        self.voice_note.setText("" if available else (note or _NO_VOICE_NOTE))
        self.voice_note.setVisible(not available)

    def display_scale(self) -> float:
        return _SCALE_VALUES[self.scale_combo.currentIndex()]

    def set_display_scale(self, value: float) -> None:
        try:
            self.scale_combo.setCurrentIndex(_SCALE_VALUES.index(float(value)))
        except ValueError:
            self.scale_combo.setCurrentIndex(0)  # Auto

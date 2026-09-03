"""The control-panel window (PySide6): track selection + settings + actions.

Populated from the live roster: a checkbox per champion (enemies checked by
default), plus expiry/update-rate sliders and Start/Stop/Calibrate. Exposes a
small plain-Python API (selected_champions, max_age, update_hz) so its logic is
testable offscreen.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .app_config import model_display_label

# Running-state dot: green while capturing, amber while idle-waiting, grey off.
DOT_COLORS = {"tracking": "#3fb950", "waiting": "#d29922", "off": "#8b949e"}


def status_level(text: str) -> str:
    """Classify a status message into a running-indicator level."""
    t = text.lower()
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


class ControlPanel(QWidget):
    calibrate_clicked = Signal()
    debug_clicked = Signal()
    selection_changed = Signal()
    heading_mode_changed = Signal()  # arrow-direction method toggled
    model_changed = Signal()  # user picked a different detector checkpoint
    training_clicked = Signal()  # open the Training dialog
    update_note_ready = Signal(str)  # background model-currency check -> note

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LeagueMap — Control")
        self._checks: dict[str, QCheckBox] = {}
        self._roster = None
        self._model_values: list[str] = []
        self._populating_models = False
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)

        # Running indicator: a colored dot + the status text. The perception
        # worker auto-runs and self-idles, so the dot (not a Start/Stop button)
        # is how the user sees whether it's tracking, waiting, or off.
        status_row = QHBoxLayout()
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet(f"color: {DOT_COLORS['off']};")
        status_row.addWidget(self.status_dot)
        self.status = QLabel("Waiting for League…")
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
        # Retrain button lives here because it produces/updates these checkpoints.
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._emit_model_changed)
        model_row.addWidget(self.model_combo, 1)
        self.training_btn = QPushButton("Training…")
        self.training_btn.setToolTip(
            "Make or retrain a detector model: choose a base model, name, and "
            "parameters. Runs on your GPU (hours — don't play League meanwhile); "
            "a retrained model becomes active only if it passes the regression gate."
        )
        self.training_btn.clicked.connect(self.training_clicked)
        model_row.addWidget(self.training_btn)
        root.addLayout(model_row)

        self.champ_box = QGroupBox("Track champions")
        self.champ_layout = QVBoxLayout(self.champ_box)
        root.addWidget(self.champ_box)
        root.addStretch(1)

    # --- API -------------------------------------------------------------
    def set_status(self, text: str) -> None:
        self.status.setText(text)
        self.status_dot.setStyleSheet(f"color: {DOT_COLORS[status_level(text)]};")

    def _apply_update_note(self, text: str) -> None:
        self.update_note.setText(text)
        self.update_note.setVisible(bool(text))

    def set_roster(self, roster, tracked_roles=None) -> None:
        from .gamestate import unit_key
        from .tracking import default_tracked_keys

        for cb in self._checks.values():
            cb.setParent(None)
        self._checks.clear()
        self._roster = roster

        checked = default_tracked_keys(roster, tracked_roles or [])
        # enemies first, then allies, ordered by role then champion
        players = sorted(
            roster.players,
            key=lambda p: (roster.label_of(p) != "ENEMY", p.position, p.champion_key),
        )
        for p in players:
            label = roster.label_of(p)
            uk = unit_key(label, p.champion_key)
            role = f" — {p.position.title()}" if p.position else ""
            cb = QCheckBox(f"{p.display_name or p.champion_key} ({label.lower()}{role})")
            cb.setChecked(uk in checked)
            cb.toggled.connect(lambda _checked: self.selection_changed.emit())
            self._checks[uk] = cb
            self.champ_layout.addWidget(cb)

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
            if current in self._model_values:
                self.model_combo.setCurrentIndex(self._model_values.index(current))
        finally:
            self._populating_models = False

    def selected_model(self) -> str | None:
        i = self.model_combo.currentIndex()
        return self._model_values[i] if 0 <= i < len(self._model_values) else None

    def display_scale(self) -> float:
        return _SCALE_VALUES[self.scale_combo.currentIndex()]

    def set_display_scale(self, value: float) -> None:
        try:
            self.scale_combo.setCurrentIndex(_SCALE_VALUES.index(float(value)))
        except ValueError:
            self.scale_combo.setCurrentIndex(0)  # Auto

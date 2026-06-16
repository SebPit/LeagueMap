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
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class ControlPanel(QWidget):
    start_clicked = Signal()
    stop_clicked = Signal()
    calibrate_clicked = Signal()
    debug_clicked = Signal()
    selection_changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LeagueMap — Control")
        self._checks: dict[str, QCheckBox] = {}
        self._roster = None
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)

        self.status = QLabel("Waiting for League…")
        root.addWidget(self.status)

        buttons = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.stop_btn = QPushButton("Stop")
        self.calibrate_btn = QPushButton("Calibrate")
        self.debug_btn = QPushButton("Debug Console")
        self.start_btn.clicked.connect(self.start_clicked)
        self.stop_btn.clicked.connect(self.stop_clicked)
        self.calibrate_btn.clicked.connect(self.calibrate_clicked)
        self.debug_btn.clicked.connect(self.debug_clicked)
        for b in (self.start_btn, self.stop_btn, self.calibrate_btn, self.debug_btn):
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

        self.champ_box = QGroupBox("Track champions")
        self.champ_layout = QVBoxLayout(self.champ_box)
        root.addWidget(self.champ_box)
        root.addStretch(1)

    # --- API -------------------------------------------------------------
    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def set_roster(self, roster, tracked_roles=None) -> None:
        from .tracking import default_tracked_keys

        for cb in self._checks.values():
            cb.setParent(None)
        self._checks.clear()
        self._roster = roster

        labels = roster.team_labels()
        checked = default_tracked_keys(roster, tracked_roles or [])
        # enemies first, then allies, ordered by role then name
        players = sorted(
            roster.players,
            key=lambda p: (labels.get(p.champion_key) != "ENEMY", p.position, p.champion_key),
        )
        for p in players:
            is_enemy = labels.get(p.champion_key) == "ENEMY"
            role = f" — {p.position.title()}" if p.position else ""
            cb = QCheckBox(f"{p.display_name or p.champion_key} ({'enemy' if is_enemy else 'ally'}{role})")
            cb.setChecked(p.champion_key in checked)
            cb.toggled.connect(lambda _checked: self.selection_changed.emit())
            self._checks[p.champion_key] = cb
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

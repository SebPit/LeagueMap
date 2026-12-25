"""The Training dialog: pick a base model, an output name, and training
parameters for making/retraining a detector, then launch the pipeline.

Kept as a thin widget with a plain-dict `options()` API (and field accessors)
so its logic is testable offscreen without driving the modal event loop.
"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from .app_config import model_display_label
from .training import (
    DEFAULT_EPOCHS,
    DEFAULT_NUM_IMAGES,
    DEFAULT_PATIENCE,
    MODEL_NAME_HINT,
    valid_model_name,
)

LATEST = "Latest published (Hugging Face)"


class TrainingDialog(QDialog):
    def __init__(self, default_name: str = "retrain", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LeagueMap — Training")
        self._build(default_name)

    def _build(self, default_name: str) -> None:
        root = QVBoxLayout(self)
        root.addWidget(
            QLabel(
                "Make or retrain a detector model for the current patch.\n"
                "Runs in its own console window; the new model appears in the "
                "Model dropdown."
            )
        )

        preset_row = QHBoxLayout()
        self.preset_btn = QPushButton("Update for current patch (defaults)")
        self.preset_btn.clicked.connect(self.apply_update_preset)
        preset_row.addWidget(self.preset_btn)
        preset_row.addStretch(1)
        root.addLayout(preset_row)

        form = QFormLayout()
        # Base-model combo: display name is the label; the real path/sentinel is
        # stored as Qt item data (no parallel list to keep in sync).
        self.base_combo = QComboBox()
        self.base_combo.addItem(LATEST, LATEST)
        form.addRow("Base model (warm start):", self.base_combo)

        self.name_edit = QLineEdit(default_name)
        self.name_edit.textChanged.connect(self._check_name)
        form.addRow("Output name:", self.name_edit)
        self.name_hint = QLabel(MODEL_NAME_HINT)
        self.name_hint.setWordWrap(True)
        form.addRow("", self.name_hint)

        self.images_spin = QSpinBox()
        self.images_spin.setRange(100, 200000)
        self.images_spin.setSingleStep(1000)
        self.images_spin.setValue(DEFAULT_NUM_IMAGES)
        form.addRow("Synthetic images:", self.images_spin)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 500)
        self.epochs_spin.setValue(DEFAULT_EPOCHS)
        form.addRow("Epochs:", self.epochs_spin)

        self.patience_spin = QSpinBox()
        self.patience_spin.setRange(0, 200)
        self.patience_spin.setValue(DEFAULT_PATIENCE)
        self.patience_spin.setToolTip("Stop early if val hasn't improved for this many epochs (0 = never).")
        form.addRow("Early-stop patience:", self.patience_spin)

        self.badges_check = QCheckBox("Level-badge augmentation (recommended)")
        self.badges_check.setChecked(True)
        self.badges_check.setToolTip("Occlude icons with level plaques so badged champions (e.g. Sett) still detect.")
        form.addRow("Augmentation:", self.badges_check)

        self.set_default_check = QCheckBox("Set as active model if it passes the regression gate")
        self.set_default_check.setChecked(True)
        form.addRow("After training:", self.set_default_check)

        self.force_check = QCheckBox("Install even if it regresses on shared champions (force)")
        self.force_check.setChecked(False)
        form.addRow("", self.force_check)

        root.addLayout(form)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Start training")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        root.addWidget(self.buttons)
        self._check_name()

    def _check_name(self) -> None:
        """No start with a name that can't be a folder name; the hint says why."""
        ok = valid_model_name(self.options()["name"])
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)
        self.name_hint.setVisible(not ok)

    # --- API -------------------------------------------------------------
    def set_models(self, paths, current: str | None = None) -> None:
        """Populate the base-model dropdown: Latest + every on-disk model."""
        self.base_combo.clear()
        self.base_combo.addItem(LATEST, LATEST)
        for p in paths:
            self.base_combo.addItem(model_display_label(str(p)), str(p))
        if current is not None:
            i = self.base_combo.findData(str(current))
            if i >= 0:
                self.base_combo.setCurrentIndex(i)

    def base_values(self) -> list[str]:
        return [self.base_combo.itemData(i) for i in range(self.base_combo.count())]

    def set_base(self, value: str) -> None:
        i = self.base_combo.findData(value)
        if i >= 0:
            self.base_combo.setCurrentIndex(i)

    def _selected_base(self) -> str:
        val = self.base_combo.currentData()
        return "latest" if val == LATEST else val

    def apply_update_preset(self) -> None:
        self.set_base(LATEST)
        self.images_spin.setValue(DEFAULT_NUM_IMAGES)
        self.epochs_spin.setValue(DEFAULT_EPOCHS)
        self.patience_spin.setValue(DEFAULT_PATIENCE)
        self.badges_check.setChecked(True)
        self.set_default_check.setChecked(True)
        self.force_check.setChecked(False)

    def options(self) -> dict:
        return {
            "name": self.name_edit.text().strip() or "retrain",
            "base": self._selected_base(),
            "num": self.images_spin.value(),
            "epochs": self.epochs_spin.value(),
            "patience": self.patience_spin.value(),
            "badges": self.badges_check.isChecked(),
            "set_default": self.set_default_check.isChecked(),
            "force": self.force_check.isChecked(),
        }

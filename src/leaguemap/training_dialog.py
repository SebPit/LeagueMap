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
    QMessageBox,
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
    free_model_name,
    model_file,
    valid_model_name,
)

LATEST = "Latest published (Hugging Face)"


class TrainingDialog(QDialog):
    def __init__(self, default_name: str = "retrain", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LeagueMap — Training")
        self._default_name = free_model_name(default_name, for_a_run=True)
        self._first_base = LATEST
        self._overwrite = False  # the user agreed to replace the model of that name
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.addWidget(
            QLabel(
                "Make or retrain a detector model for the current patch.\n"
                "Runs in its own console window; the new model appears in the "
                "Model dropdown."
            )
        )

        preset_row = QHBoxLayout()
        self.preset_btn = QPushButton("Reset to recommended settings")
        self.preset_btn.setToolTip("Set every field except the name back. Starts nothing.")
        self.preset_btn.clicked.connect(self.apply_update_preset)
        preset_row.addWidget(self.preset_btn)
        preset_row.addStretch(1)
        root.addLayout(preset_row)

        form = QFormLayout()
        # Base-model combo: display name is the label; the real path/sentinel is
        # stored as Qt item data (no parallel list to keep in sync).
        self.base_combo = QComboBox()
        self.base_combo.addItem(LATEST, LATEST)
        self.base_combo.setToolTip(
            "The model the training starts from. The new one is compared with it afterwards."
        )
        form.addRow("Base model (warm start):", self.base_combo)

        self.name_edit = QLineEdit(self._default_name)
        self.name_edit.setToolTip("The new model appears under this name in the Model dropdown.")
        self.name_edit.textChanged.connect(self._check_name)
        form.addRow("Output name:", self.name_edit)
        self.name_hint = QLabel(MODEL_NAME_HINT)
        self.name_hint.setWordWrap(True)
        form.addRow("", self.name_hint)

        self.images_spin = QSpinBox()
        self.images_spin.setRange(100, 200000)
        self.images_spin.setSingleStep(1000)
        self.images_spin.setValue(DEFAULT_NUM_IMAGES)
        self.images_spin.setToolTip("Minimap images made for the training. More take longer.")
        form.addRow("Synthetic images:", self.images_spin)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 500)
        self.epochs_spin.setValue(DEFAULT_EPOCHS)
        self.epochs_spin.setToolTip("How often the training goes through all images, at most.")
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

        self.set_default_check = QCheckBox("Set as active model if it passes the checks")
        self.set_default_check.setChecked(True)
        self.set_default_check.setToolTip(
            "Use the new model if it finds at least 85 % of champions on test images\n"
            "and is not clearly worse than its base model. During a game: from the next start."
        )
        form.addRow("After training:", self.set_default_check)

        self.force_check = QCheckBox("Install even if the checks fail")
        self.force_check.setChecked(False)
        self.force_check.setToolTip("Use the new model whatever the checks say.")
        self.set_default_check.toggled.connect(self.force_check.setEnabled)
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

    def accept(self) -> None:
        """Start, but never replace a model without asking. No: back to the dialog."""
        opts = self.options()
        self._overwrite = model_file(opts["name"]).exists()
        if self._overwrite:
            when = "" if opts["force"] else " if the new one passes the checks"
            text = f"There is already a model named '{opts['name']}'. Replace it{when}?"
            yes, no = QMessageBox.Yes, QMessageBox.No
            if QMessageBox.question(self, self.windowTitle(), text, yes | no, no) != yes:
                return
        super().accept()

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
        self._first_base = self.base_combo.currentData()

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
        self.set_base(self._first_base)
        self.images_spin.setValue(DEFAULT_NUM_IMAGES)
        self.epochs_spin.setValue(DEFAULT_EPOCHS)
        self.patience_spin.setValue(DEFAULT_PATIENCE)
        self.badges_check.setChecked(True)
        self.set_default_check.setChecked(True)
        self.force_check.setChecked(False)

    def options(self) -> dict:
        return {
            "name": self.name_edit.text().strip() or self._default_name,
            "base": self._selected_base(),
            "num": self.images_spin.value(),
            "epochs": self.epochs_spin.value(),
            "patience": self.patience_spin.value(),
            "badges": self.badges_check.isChecked(),
            "set_default": self.set_default_check.isChecked(),
            "force": self.set_default_check.isChecked() and self.force_check.isChecked(),
            "overwrite": self._overwrite,
        }

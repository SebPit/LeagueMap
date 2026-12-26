"""The Training dialog: field defaults, the reset button, base-model population,
the question before a model is replaced, and the pure argv builder that turns its
options into a `leaguemap.training make` command line."""
import json
import ntpath
import os
from types import SimpleNamespace

import pytest
from test_game_lifecycle import (  # noqa: F401 (an autouse fixture applies where imported)
    _make_app,
    free_apps_after_each_test,
)

from leaguemap.app import console_python, training_make_argv

# ---- pure argv builder -----------------------------------------------------

BASE_OPTS = {
    "name": "my-model",
    "base": "data/models/boboyes/yolo11s-minimap.pt",
    "num": 40000,
    "epochs": 60,
    "patience": 15,
    "badges": True,
    "set_default": True,
    "force": False,
}


def test_console_python_swaps_pythonw():
    assert console_python(r"C:\v\Scripts\pythonw.exe") == r"C:\v\Scripts\python.exe"
    assert console_python("/usr/bin/python3") == "/usr/bin/python3"


def test_training_argv_full():
    argv = training_make_argv("/usr/bin/pythonw", BASE_OPTS)
    assert argv[:4] == ["/usr/bin/pythonw", "-m", "leaguemap.training", "make"]
    assert "--name" in argv and argv[argv.index("--name") + 1] == "my-model"
    assert argv[argv.index("--weights") + 1] == "data/models/boboyes/yolo11s-minimap.pt"
    assert argv[argv.index("--num") + 1] == "40000"
    assert argv[argv.index("--epochs") + 1] == "60"
    assert argv[argv.index("--patience") + 1] == "15"
    assert "--set-default" in argv
    assert "--no-badges" not in argv  # badges on -> flag absent
    assert "--force" not in argv
    assert "--overwrite" not in argv


def test_training_argv_flags_toggle():
    opts = {**BASE_OPTS, "badges": False, "set_default": False, "force": True, "base": "latest",
            "overwrite": True}
    argv = training_make_argv("/usr/bin/pythonw", opts)
    assert "--no-badges" in argv
    assert "--set-default" not in argv
    assert "--force" in argv
    assert "--overwrite" in argv
    assert argv[argv.index("--weights") + 1] == "latest"


def test_training_argv_swaps_pythonw_to_console():
    argv = training_make_argv(r"C:\v\Scripts\pythonw.exe", BASE_OPTS)
    assert argv[0] == r"C:\v\Scripts\python.exe"


# ---- dialog widget ---------------------------------------------------------


def test_dialog_defaults_match_update_preset(qapp):
    from leaguemap.training_dialog import TrainingDialog

    dlg = TrainingDialog()
    opts = dlg.options()
    assert opts["num"] == 40000
    assert opts["epochs"] == 60
    assert opts["badges"] is True
    assert opts["set_default"] is True
    assert opts["force"] is False
    assert opts["name"]  # a non-empty default name


def test_dialog_base_dropdown_lists_models_plus_latest(qapp):
    from leaguemap.training_dialog import LATEST, TrainingDialog

    dlg = TrainingDialog()
    dlg.set_models(["data/models/boboyes/yolo11s-minimap.pt", "data/models/foo/best.pt"])
    values = dlg.base_values()
    assert LATEST in values
    assert "data/models/boboyes/yolo11s-minimap.pt" in values
    # selecting latest surfaces in options
    dlg.set_base(LATEST)
    assert dlg.options()["base"] == "latest"


def test_dialog_edits_flow_into_options(qapp):
    from leaguemap.training_dialog import TrainingDialog

    dlg = TrainingDialog()
    dlg.name_edit.setText("custom-a")
    dlg.images_spin.setValue(5000)
    dlg.epochs_spin.setValue(25)
    dlg.badges_check.setChecked(False)
    opts = dlg.options()
    assert opts["name"] == "custom-a"
    assert opts["num"] == 5000
    assert opts["epochs"] == 25
    assert opts["badges"] is False


def test_preset_button_restores_update_defaults(qapp):
    from leaguemap.training_dialog import TrainingDialog

    dlg = TrainingDialog()
    dlg.images_spin.setValue(100)
    dlg.epochs_spin.setValue(3)
    dlg.badges_check.setChecked(False)
    dlg.apply_update_preset()
    opts = dlg.options()
    assert opts["num"] == 40000 and opts["epochs"] == 60 and opts["badges"] is True


def test_dialog_disables_start_for_a_name_that_is_no_folder_name(qapp):
    from PySide6.QtWidgets import QDialogButtonBox

    from leaguemap.training_dialog import TrainingDialog

    dlg = TrainingDialog()
    start = dlg.buttons.button(QDialogButtonBox.Ok)
    assert start.isEnabled() and dlg.name_hint.isHidden()
    for bad in ("..", "/home/me/Documents", r"C:\Users\me\Desktop", "a/b", "x."):
        dlg.name_edit.setText(bad)
        assert not start.isEnabled(), bad
        assert not dlg.name_hint.isHidden() and dlg.name_hint.text()
    for good in ("my-model", "Patch 16.24", "a", "", "  padded  "):  # empty = the default name
        dlg.name_edit.setText(good)
        assert start.isEnabled() and dlg.name_hint.isHidden(), good


def _save_models(tmp_path, monkeypatch, *names):
    monkeypatch.chdir(tmp_path)
    for name in names:
        path = tmp_path / "data" / "models" / name / "weights" / "best.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"m")


@pytest.mark.parametrize("there, filled_in", [
    ([], "retrain"), (["retrain"], "retrain-2"), (["retrain", "retrain-2", "mine"], "retrain-3"),
])
def test_dialog_fills_in_a_free_name(qapp, tmp_path, monkeypatch, there, filled_in):
    from leaguemap.training_dialog import TrainingDialog

    _save_models(tmp_path, monkeypatch, *there)
    dlg = TrainingDialog()
    assert dlg.name_edit.text() == filled_in
    dlg.name_edit.clear()
    assert dlg.options()["name"] == filled_in


def test_dialog_asks_before_a_model_is_replaced(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialogButtonBox, QMessageBox

    from leaguemap.training_dialog import TrainingDialog

    _save_models(tmp_path, monkeypatch, "mine")
    asked, answers = [], [QMessageBox.No, QMessageBox.Yes]
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args: asked.append(args[2]) or answers.pop(0)
    )

    def _start(name):
        dlg.name_edit.setText(name)
        dlg.buttons.button(QDialogButtonBox.Ok).click()
        return dlg.result() == TrainingDialog.DialogCode.Accepted

    dlg = TrainingDialog()
    assert not _start("mine")  # No: back to the dialog, to type another name
    assert len(asked) == 1 and "'mine'" in asked[0]
    assert _start("mine") and dlg.options()["overwrite"] is True

    dlg = TrainingDialog()
    assert _start("new") and dlg.options()["overwrite"] is False
    assert len(asked) == 2  # a free name needs no question


def test_the_force_box_needs_set_as_active(qapp):
    from leaguemap.training_dialog import TrainingDialog

    dlg = TrainingDialog()
    assert dlg.force_check.text() == "Install even if the checks fail"
    assert dlg.force_check.isEnabled()
    dlg.force_check.setChecked(True)
    assert dlg.options()["force"] is True
    dlg.set_default_check.setChecked(False)
    assert not dlg.force_check.isEnabled() and dlg.options()["force"] is False
    dlg.set_default_check.setChecked(True)
    assert dlg.force_check.isEnabled()


def test_the_reset_button_says_what_it_does_and_restores_the_first_values(qapp):
    from leaguemap.training_dialog import LATEST, TrainingDialog

    dlg = TrainingDialog()
    dlg.set_models(["data/models/a/best.pt", "data/models/b/best.pt"], "data/models/b/best.pt")
    assert dlg.preset_btn.text() == "Reset to recommended settings"
    first = dlg.options()
    dlg.preset_btn.click()
    assert dlg.options() == first  # nothing to reset yet
    dlg.set_base(LATEST)
    dlg.epochs_spin.setValue(3)
    dlg.preset_btn.click()
    assert dlg.options() == first


def test_every_field_is_described(qapp):
    from leaguemap.training_dialog import TrainingDialog

    dlg = TrainingDialog()
    for field in ("preset_btn", "base_combo", "name_edit", "images_spin", "epochs_spin",
                  "patience_spin", "badges_check", "set_default_check", "force_check"):
        assert getattr(dlg, field).toolTip(), field


# ---- opened from the app ---------------------------------------------------


@pytest.fixture
def opened(qapp, tmp_path, monkeypatch):
    """`opened(model)`: the app with that model in use, and the dialog its Training
    button opens, or None. There is one more model, "other"."""
    from leaguemap.training_dialog import TrainingDialog

    _save_models(tmp_path, monkeypatch, "mine", "other")
    dialogs = []
    monkeypatch.setattr(TrainingDialog, "exec", lambda self: dialogs.append(self) or 0)

    def _open(model):
        app = _make_app(tmp_path, monkeypatch, model_path=model)
        app._on_training_clicked()
        return app, (dialogs or [None])[-1]

    return _open


MINE, OTHER = "data/models/mine/weights/best.pt", "data/models/other/weights/best.pt"


@pytest.mark.parametrize("typed, paths", [
    (MINE, os.path),
    ("data/models/other/../mine/weights/best.pt", os.path),
    ("{here}/data/models/mine/weights/best.pt", os.path),
    (r"data\models\mine\weights\best.pt", ntpath),  # as Windows completes it
    (r".\Data\Models\mine\weights\best.pt", ntpath),
])
def test_the_model_in_use_is_the_base_however_its_path_was_typed(
    opened, tmp_path, monkeypatch, typed, paths
):
    from leaguemap.training_dialog import LATEST

    monkeypatch.setattr("leaguemap.app_config.os", SimpleNamespace(path=paths), raising=False)
    app, dialog = opened(typed.format(here=tmp_path))
    assert dialog.options()["base"] == MINE
    assert dialog.base_values() == [LATEST, MINE, OTHER]
    assert app.control_panel._model_values == [MINE, OTHER]  # not the same file twice
    assert app.control_panel.selected_model() == MINE
    # The next start gets it from there.
    assert json.loads((tmp_path / "config.json").read_text())["model_path"] == MINE


def test_a_model_in_use_from_elsewhere_can_be_the_base(opened, tmp_path):
    elsewhere = str(tmp_path / "Downloads" / "m.pt")
    app, dialog = opened(elsewhere)
    assert dialog.options()["base"] == elsewhere
    assert dialog.base_values()[1:] == app.control_panel._model_values == [elsewhere, MINE, OTHER]


def test_no_second_training_while_one_from_before_a_restart_is_going(opened, tmp_path):
    from leaguemap.training.__main__ import local_work_dir
    from leaguemap.training.scratch import scratch_run

    with scratch_run(local_work_dir()):  # any program's run that is alive
        app, dialog = opened(MINE)
        assert dialog is None
        assert "already going" in app.control_panel.status.text()
    app._on_training_clicked()
    assert opened(MINE)[1] is not None

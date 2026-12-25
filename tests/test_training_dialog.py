"""The Training dialog: field defaults, the 'Update for current patch' preset,
base-model population, and the pure argv builder that turns its options into a
`leaguemap.training make` command line."""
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


def test_training_argv_flags_toggle():
    opts = {**BASE_OPTS, "badges": False, "set_default": False, "force": True, "base": "latest"}
    argv = training_make_argv("/usr/bin/pythonw", opts)
    assert "--no-badges" in argv
    assert "--set-default" not in argv
    assert "--force" in argv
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

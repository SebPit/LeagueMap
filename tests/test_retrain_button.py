"""The in-app Retrain button: signal wiring, the console-python argv it runs,
and the install gate that guards a retrained model."""
from leaguemap.app import retrain_argv
from leaguemap.training.evaluate import should_install


def test_retrain_button_emits_signal(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    fired = []
    panel.retrain_clicked.connect(lambda: fired.append(True))
    panel.retrain_btn.click()
    assert fired


def test_retrain_argv_swaps_pythonw_for_console_python():
    argv = retrain_argv(r"C:\Users\x\.leaguemap\venv\Scripts\pythonw.exe")
    assert argv[0] == r"C:\Users\x\.leaguemap\venv\Scripts\python.exe"
    assert argv[1:] == ["-m", "leaguemap.training", "update"]


def test_retrain_argv_keeps_console_python():
    argv = retrain_argv("/usr/bin/python3")
    assert argv[0] == "/usr/bin/python3"


def _stats(recall, precision):
    return {"recall": recall, "precision": precision}


def test_install_gate_accepts_equal_or_better():
    assert should_install(_stats(0.95, 0.90), _stats(0.96, 0.91))
    assert should_install(_stats(0.95, 0.90), _stats(0.95, 0.90))


def test_install_gate_tolerates_tiny_dips():
    assert should_install(_stats(0.95, 0.90), _stats(0.93, 0.88))


def test_install_gate_rejects_recall_regression():
    assert not should_install(_stats(0.95, 0.90), _stats(0.85, 0.95))


def test_install_gate_rejects_precision_regression():
    assert not should_install(_stats(0.95, 0.90), _stats(0.97, 0.80))

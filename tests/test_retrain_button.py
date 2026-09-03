"""The in-app Training button: signal wiring and the install gate that guards a
retrained model."""
from leaguemap.training.evaluate import should_install


def test_training_button_emits_signal(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    fired = []
    panel.training_clicked.connect(lambda: fired.append(True))
    panel.training_btn.click()
    assert fired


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

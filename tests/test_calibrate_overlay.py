"""The calibration overlay: two clicks -> the minimap's corners in physical pixels."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QEvent, QPointF, QRect, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from leaguemap.calibrate import CalibrationOverlay


def _overlay(**kwargs):
    overlay, captured = CalibrationOverlay(**kwargs), []
    overlay.corners_captured.connect(captured.append)
    return overlay, captured


def _send(overlay, kind, x, y):
    buttons = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton
    pos = QPointF(x, y)
    QApplication.sendEvent(
        overlay, QMouseEvent(kind, pos, pos, Qt.LeftButton, buttons, Qt.NoModifier)
    )


def _click(overlay, x, y):
    _send(overlay, QEvent.MouseButtonPress, x, y)
    _send(overlay, QEvent.MouseButtonRelease, x, y)


def test_two_clicks_give_the_four_corners(qapp):
    overlay, captured = _overlay(scale_override=1.0)
    _click(overlay, 100, 200)
    _click(overlay, 400, 500)
    assert captured == [[(100, 200), (400, 200), (400, 500), (100, 500)]]


def test_a_double_click_counts_as_one_click(qapp):
    overlay, captured = _overlay(scale_override=1.0)
    _click(overlay, 300, 300)
    _send(overlay, QEvent.MouseButtonDblClick, 300, 300)
    _send(overlay, QEvent.MouseButtonRelease, 300, 300)
    _click(overlay, 303, 600)  # still no width
    assert captured == [] and overlay.isVisible()

    _click(overlay, 600, 600)  # the real second corner
    assert captured == [[(300, 300), (600, 300), (600, 600), (300, 600)]]


def test_scaling_starts_at_the_screens_origin(qapp):
    # A 2560x1440 monitor at 125 %, right of a 2560 px wide one: Qt's logical
    # geometry has the physical origin (2560) but the scaled-down size.
    second = SimpleNamespace(geometry=lambda: QRect(2560, 0, 2048, 1152))
    overlay, captured = _overlay(target_screen=second, scale_override=1.25)
    _click(overlay, 2560 + 1700, 800)
    _click(overlay, 2560 + 2000, 1100)
    assert captured == [[(4685, 1000), (5060, 1000), (5060, 1375), (4685, 1375)]]


def test_esc_ends_the_calibrate_command(tmp_path):
    code = """
        from PySide6.QtCore import QTimer, Qt
        from PySide6.QtTest import QTest
        import leaguemap.calibrate as calibrate
        from leaguemap.__main__ import main

        class Overlay(calibrate.CalibrationOverlay):
            def showEvent(self, event):
                QTimer.singleShot(50, lambda: QTest.keyClick(self, Qt.Key_Escape))

        calibrate.CalibrationOverlay = Overlay
        raise SystemExit(main(["--calibrate"]))
    """
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], cwd=tmp_path, env=env, timeout=20
    )
    assert done.returncode == 0
    assert not (tmp_path / "data" / "calibration" / "minimap.json").exists()

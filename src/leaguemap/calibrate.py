"""Fullscreen calibration overlay (PySide6, runs on the real screen).

The user clicks the minimap's four corners in order (TL, TR, BR, BL); the overlay
emits them as screen-pixel points, which become a MinimapGeometry. Windows-side
glue — there is no headless test for the click interaction.
"""
from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

_ORDER = ["top-left", "bottom-right"]


class CalibrationOverlay(QWidget):
    corners_captured = Signal(list)  # [(x, y), (x, y), (x, y), (x, y)] in screen pixels

    def __init__(self, target_screen=None, scale_override: float = 0.0) -> None:
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.CrossCursor)
        self._points: list[tuple[int, int]] = []
        self._scale_override = scale_override
        # Calibrate on the monitor League runs on (default: primary).
        screen = target_screen or QGuiApplication.primaryScreen()
        try:
            self.setScreen(screen)
        except Exception:
            pass
        self.setGeometry(screen.geometry())
        self.showFullScreen()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        gp = event.globalPosition()  # logical (device-independent) coords
        self._points.append((gp.x(), gp.y()))  # kept logical for drawing
        self.update()
        if len(self._points) == 2:
            # The minimap is square: derive 4 axis-aligned corners from the two
            # opposite clicks (TL, BR), then convert to PHYSICAL pixels so they
            # match mss capture under Windows display scaling (125% -> dpr 1.25).
            (ax, ay), (bx, by) = self._points
            x0, x1 = sorted((ax, bx))
            y0, y1 = sorted((ay, by))
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]  # TL, TR, BR, BL
            dpr = self._scale_override if self._scale_override else self.devicePixelRatioF()
            physical = [(round(x * dpr), round(y * dpr)) for x, y in corners]
            self.corners_captured.emit(physical)
            self.close()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key_Escape:
            self.close()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 110))
        p.setPen(QColor(255, 255, 255))
        idx = len(self._points)
        if idx < 2:
            p.drawText(40, 50, f"Click the minimap {_ORDER[idx]} corner ({idx + 1}/2).  Esc to cancel.")
        p.setPen(QPen(QColor(0, 255, 120), 2))
        for x, y in self._points:
            local = self.mapFromGlobal(QPoint(int(x), int(y)))
            p.drawLine(local.x() - 10, local.y(), local.x() + 10, local.y())
            p.drawLine(local.x(), local.y() - 10, local.x(), local.y() + 10)
        p.end()

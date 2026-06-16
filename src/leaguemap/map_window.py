"""The observer map window (PySide6).

A freely-resizable window that renders the Summoner's Rift map and the tracked
champions' last-known positions, each with a "last seen Xs ago" timer that fades
as it ages. It is a thin renderer: give it a WorldState + the tracked set +
expiry, and it projects to its *current* size on every paint, so resizing (and
dragging to a second monitor) just works.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from .geometry import CoordMapper
from .view import build_render_items, square_viewport

_ALLY = QColor(70, 150, 255)
_ENEMY = QColor(235, 70, 70)


class MapWindow(QWidget):
    def __init__(self, background_path: str | None = None, icon_provider=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LeagueMap — Observer")
        self.resize(640, 640)
        self.setMinimumSize(200, 200)
        self._bg = QPixmap(background_path) if background_path else QPixmap()
        self._icon_provider = icon_provider  # (champion_key) -> QPixmap | None
        self._gray_cache: dict[str, QPixmap] = {}
        self._ws = None
        self._tracked: set[str] = set()
        self._max_age = 60.0

    def _gray(self, key: str, pixmap: QPixmap) -> QPixmap:
        """Grayscale version of an icon (alpha preserved), cached per champion."""
        if key not in self._gray_cache:
            img = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            w, h = img.width(), img.height()
            arr = np.frombuffer(img.constBits(), np.uint8).reshape((h, w, 4)).copy()
            lum = (arr[:, :, :3].astype(np.float32) @ np.array([0.3, 0.59, 0.11], np.float32)).astype(np.uint8)
            arr[:, :, 0] = arr[:, :, 1] = arr[:, :, 2] = lum
            data = arr.tobytes()
            self._gray_cache[key] = QPixmap.fromImage(QImage(data, w, h, QImage.Format.Format_RGBA8888))
        return self._gray_cache[key]

    def set_state(self, world_state, tracked_keys, max_age: float) -> None:
        self._ws = world_state
        self._tracked = set(tracked_keys)
        self._max_age = max_age
        self.update()

    def clear(self) -> None:
        self._ws = None
        self.update()

    def _mapper(self, ox: int, oy: int, side: int) -> CoordMapper:
        return CoordMapper.from_corners(
            [(ox, oy), (ox + side, oy), (ox + side, oy + side), (ox, oy + side)]
        )

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(0, 0, 0))  # black letterbox bars

        ox, oy, side = square_viewport(self.width(), self.height())
        square = QRectF(ox, oy, side, side)
        if not self._bg.isNull():
            p.drawPixmap(square, self._bg, QRectF(self._bg.rect()))
        else:
            p.fillRect(square, QColor(16, 18, 24))

        if self._ws is not None:
            items = build_render_items(self._ws, self._mapper(ox, oy, side), self._tracked, self._max_age)
            radius = max(12, side // 30)
            font = QFont()
            font.setBold(True)
            font.setPointSize(max(12, side // 34))  # a bit bigger
            p.setFont(font)
            for it in items:
                x, y = it.map_px
                colour = QColor(_ALLY if it.team == "ALLY" else _ENEMY)
                # live = solid ring + full-colour icon; missing = dashed ring + grayscale
                pen = QPen(colour, 3)
                if not it.is_live:
                    pen.setStyle(Qt.DashLine)
                pixmap = self._icon_provider(it.champion_key) if self._icon_provider else None
                if pixmap is not None and not pixmap.isNull():
                    draw = pixmap if it.is_live else self._gray(it.champion_key, pixmap)
                    p.setOpacity(it.alpha)
                    p.setPen(pen)
                    p.setBrush(Qt.NoBrush)
                    p.drawEllipse(QPointF(x, y), radius + 1, radius + 1)
                    p.drawPixmap(
                        QRectF(x - radius, y - radius, 2 * radius, 2 * radius),
                        draw,
                        QRectF(draw.rect()),
                    )
                    p.setOpacity(1.0)
                else:
                    fill = QColor(colour if it.is_live else QColor(120, 120, 120))
                    fill.setAlphaF(it.alpha)
                    p.setBrush(fill)
                    p.setPen(pen)
                    p.drawEllipse(QPointF(x, y), radius, radius)
                if it.age_label != "0s":  # only a timer when stale; no champion name
                    p.setPen(QColor(255, 255, 255, int(255 * it.alpha)))
                    p.drawText(QPointF(x + radius + 5, y + 5), it.age_label)
        p.end()

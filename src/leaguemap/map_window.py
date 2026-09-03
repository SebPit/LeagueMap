"""The observer map window (PySide6).

A freely-resizable window that renders the Summoner's Rift map and the tracked
champions' last-known positions, each with a "last seen Xs ago" timer that fades
as it ages. It is a thin renderer: give it a WorldState + the tracked set +
expiry, and it projects to its *current* size on every paint, so resizing (and
dragging to a second monitor) just works.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QWidget

from .geometry import CoordMapper
from .view import DEFAULT_HEADING_MODE, arrow_polygon, build_render_items, square_viewport

_ALLY = QColor(70, 150, 255)
_ENEMY = QColor(235, 70, 70)


class MapWindow(QWidget):
    def __init__(self, background_path: str | None = None, icon_provider=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LeagueMap — Observer")
        # Auto-shown when a game starts — never steal focus from League (the
        # capture gate needs League to stay the foreground window).
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.resize(640, 640)
        self.setMinimumSize(200, 200)
        self._bg = QPixmap(background_path) if background_path else QPixmap()
        self._icon_provider = icon_provider  # (champion_key) -> QPixmap | None
        self._ws = None
        self._tracked: set[str] = set()
        self._max_age = 60.0
        self._heading_mode = DEFAULT_HEADING_MODE

    def set_state(self, world_state, tracked_keys, max_age: float) -> None:
        self._ws = world_state
        self._tracked = set(tracked_keys)
        self._max_age = max_age
        self.update()

    def set_heading_mode(self, mode: str) -> None:
        """Switch the missing-champion direction-arrow method, repainting at once."""
        self._heading_mode = mode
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
            items = build_render_items(
                self._ws, self._mapper(ox, oy, side), self._tracked, self._max_age, self._heading_mode
            )
            radius = max(12, side // 30)
            font = QFont()
            font.setBold(True)
            font.setPointSize(max(12, side // 34))
            p.setFont(font)
            fm = p.fontMetrics()
            for it in items:
                x, y = it.map_px
                colour = QColor(_ALLY if it.team == "ALLY" else _ENEMY)
                pixmap = self._icon_provider(it.champion_key) if self._icon_provider else None
                # Last-seen (missing) champs are the headline: full colour, a BIGGER
                # bold dashed ring; live champs get a normal solid ring.
                if it.is_live:
                    r, pen = radius, QPen(colour, 3)
                else:
                    r, pen = radius + 4, QPen(colour, 4)
                    pen.setStyle(Qt.DashLine)
                if pixmap is not None and not pixmap.isNull():
                    p.setPen(pen)
                    p.setBrush(Qt.NoBrush)
                    p.drawEllipse(QPointF(x, y), r + 1, r + 1)
                    p.drawPixmap(
                        QRectF(x - r, y - r, 2 * r, 2 * r), pixmap, QRectF(pixmap.rect())
                    )
                else:
                    p.setBrush(colour)
                    p.setPen(pen)
                    p.drawEllipse(QPointF(x, y), r, r)
                if it.age_label != "0s":  # timer for missing champs, on a dark pill
                    tw = fm.horizontalAdvance(it.age_label)
                    th = fm.height()
                    tx, ty = x + r + 4, y - th / 2
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(0, 0, 0, 170))
                    p.drawRoundedRect(QRectF(tx - 3, ty, tw + 6, th), 4, 4)
                    p.setPen(QColor(255, 255, 255))
                    p.drawText(QPointF(tx, ty + fm.ascent()), it.age_label)
                # The "where were they heading" arrow for missing champs, drawn
                # last so it stays visible where it meets the timer pill.
                if it.dir_px is not None:
                    self._draw_direction_arrow(p, x, y, it.dir_px, r, colour)
        p.end()

    def _draw_direction_arrow(self, p, x, y, dir_px, r, colour) -> None:
        """A small filled arrowhead just outside the ring, pointing the way a
        missing champion was last travelling (geometry from view.arrow_polygon)."""
        pts = arrow_polygon(x, y, dir_px[0], dir_px[1], r)
        poly = QPolygonF([QPointF(px, py) for px, py in pts])
        p.setPen(QPen(QColor(0, 0, 0, 180), 1))  # thin dark edge -> visible on any map
        p.setBrush(colour)
        p.drawPolygon(poly)

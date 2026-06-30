"""A debug console window: live log view + Copy/Clear/Open-file buttons.

Logging may arrive from any thread, so records come in via a Qt signal and are
appended on the GUI thread. `append_line` is wired as the logging gui_callback.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class LogConsole(QWidget):
    _line = Signal(str)

    def __init__(self, log_file=None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LeagueMap — Debug Console")
        self.resize(720, 360)
        self._log_file = log_file

        layout = QVBoxLayout(self)
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(5000)
        layout.addWidget(self.view)

        row = QHBoxLayout()
        copy_btn = QPushButton("Copy all")
        copy_btn.clicked.connect(self._copy_all)
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self.view.clear)
        row.addWidget(copy_btn)
        row.addWidget(clear_btn)
        if log_file:
            open_btn = QPushButton("Open log file")
            open_btn.clicked.connect(self._open_file)
            row.addWidget(open_btn)
        layout.addLayout(row)

        self._line.connect(self.view.appendPlainText)  # thread-safe append

    def append_line(self, msg: str) -> None:
        """Logging callback — safe to call from any thread."""
        self._line.emit(msg)

    def _copy_all(self) -> None:
        QGuiApplication.clipboard().setText(self.view.toPlainText())

    def _open_file(self) -> None:
        if self._log_file:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self._log_file).resolve())))

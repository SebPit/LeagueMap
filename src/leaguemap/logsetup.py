"""Logging setup: stream + rotating file + an in-app console callback.

Everything logs under the "leaguemap" logger. setup_logging wires a stream
handler, a file handler (so the user can paste the log), and a CallbackLogHandler
that forwards formatted lines to the GUI debug console.
"""
from __future__ import annotations

import logging
from collections import deque
from pathlib import Path

LOGGER_NAME = "leaguemap"
_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_DATEFMT = "%H:%M:%S"


class CallbackLogHandler(logging.Handler):
    """Buffers formatted records and forwards each to an optional callback."""

    def __init__(self, callback=None) -> None:
        super().__init__()
        self.records = deque(maxlen=5000)  # bounded so RAM can't grow over a long session
        self.callback = callback

    def emit(self, record) -> None:
        msg = self.format(record)
        self.records.append(msg)
        if self.callback is not None:
            try:
                self.callback(msg)
            except Exception:
                pass  # never let logging break the app


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")


def setup_logging(level=logging.INFO, log_file=None, gui_callback=None) -> CallbackLogHandler:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.handlers.clear()
    fmt = logging.Formatter(_FORMAT, _DATEFMT)

    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    callback_handler = CallbackLogHandler(gui_callback)
    callback_handler.setFormatter(fmt)
    logger.addHandler(callback_handler)
    return callback_handler

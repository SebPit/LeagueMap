"""Shared test fixtures. Force Qt to the offscreen platform so widget tests run
headlessly (no display needed in WSL/CI)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app

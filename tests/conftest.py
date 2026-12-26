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


@pytest.fixture(autouse=True)
def own_training_work_dir(tmp_path_factory, monkeypatch):
    """On Windows training works in %USERPROFILE%\\.leaguemap, where a user keeps his
    runs: give every test, and the programs it starts, a profile of its own."""
    import leaguemap.training.__main__ as cli

    monkeypatch.setenv("USERPROFILE", str(tmp_path_factory.mktemp("profile")))
    monkeypatch.setattr(cli, "SYNTH_DIR", str(cli.local_work_dir() / "datasets" / "synthetic"))

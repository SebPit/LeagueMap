"""Closing the control panel ends the program with everything it started. The app
runs in a process of its own here, with the real worker, windows and event loop."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent

APP = """
    import os
    import sys

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from leaguemap.app import LeagueMapApp
    from leaguemap.calibration import MinimapGeometry
    from leaguemap.capture import ImageCaptureSource
    from test_controller import CORNERS, FRAME, StubDetector, load_roster
    from test_game_lifecycle import FakeAnnouncer

    in_game, others = sys.argv[1] == "game", sys.argv[2:]
    qt, roster, voice = QApplication([]), load_roster(), FakeAnnouncer()
    app = LeagueMapApp(
        detector=StubDetector(),
        geometry=MinimapGeometry(CORNERS),
        gamestate_reader=lambda: (300.0, roster) if in_game else None,
        capture_factory=lambda geom: ImageCaptureSource([FRAME], loop=True),
        league_running=lambda: True,
        calibration_path="minimap.json",
        announcer=voice,
    )
    app.show()

    def close_the_panel():
        ready = "tracking" if in_game else "Ready"
        if ready not in app.control_panel.status.text():
            return
        poll.stop()
        assert app.map_window.isVisible() == in_game
        if "console" in others:
            app.log_console.show()
        if "calibrating" in others:
            app.calibrate()
        app.control_panel.close()

    poll = QTimer(interval=20, timeout=close_the_panel)
    poll.start()
    QTimer.singleShot(8000, lambda: os._exit(3))  # still running
    qt.exec()
    assert not app._worker.isRunning()
    assert voice.stops
    assert not [w for w in qt.topLevelWidgets() if w.isVisible()]
"""


@pytest.mark.parametrize("state", [["lobby"], ["game"], ["game", "console", "calibrating"]])
def test_closing_the_control_panel_ends_the_app(tmp_path, state):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(TESTS.parent / "src"), str(TESTS)])}
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(APP), *state], cwd=tmp_path, env=env, timeout=30
    )
    assert done.returncode == 0
    assert json.loads((tmp_path / "data" / "config.json").read_text())["panel_geom"]  # saved

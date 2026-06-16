"""Application assembly: wire the control panel + map window + controller loop.

`build_live_app` is the real Windows app (BetterCam capture, 2999 API, file
calibration). `build_dev_app` swaps in a recorded frame + a fake game so the
whole UI runs anywhere — including headless, for validation.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QTimer

from .calibration import MinimapGeometry
from .control_panel import ControlPanel
from .controller import Controller
from .gamestate import PlayerEntry, Roster
from .map_window import MapWindow

DEFAULT_CALIBRATION = Path("data/calibration/minimap.json")


class LeagueMapApp:
    def __init__(
        self,
        *,
        detector,
        geometry,
        gamestate_reader,
        capture_factory,
        background_path: str | None = None,
    ) -> None:
        self.control_panel = ControlPanel()
        self.map_window = MapWindow(background_path)
        self.controller = Controller(
            detector,
            geometry,
            gamestate_reader,
            capture_factory,
            on_world_state=self._on_world_state,
            on_roster=self._on_roster,
        )
        self._timer = QTimer()
        self._timer.timeout.connect(self.controller.tick)
        self.control_panel.start_clicked.connect(self.start)
        self.control_panel.stop_clicked.connect(self.stop)

    def _on_roster(self, roster) -> None:
        self.control_panel.set_roster(roster)
        self.control_panel.set_status("Game live — tracking")

    def _on_world_state(self, ws, tracked, max_age) -> None:
        tracked = self.control_panel.selected_champions() or tracked
        self.map_window.set_state(ws, tracked, self.control_panel.max_age())

    def start(self) -> None:
        self._timer.start(max(1, int(1000 / self.control_panel.update_hz())))

    def stop(self) -> None:
        self._timer.stop()

    def show(self) -> None:
        self.control_panel.show()
        self.map_window.show()


def build_live_app(
    model_path, calibration_path=DEFAULT_CALIBRATION, background_path: str | None = None
) -> LeagueMapApp:
    from .capture import BetterCamCaptureSource
    from .detector import Detector
    from .gamestate import make_client, read_game

    geometry = MinimapGeometry.load(calibration_path)
    detector = Detector(model_path)
    client = make_client()

    def reader():
        try:
            return read_game(client)
        except Exception:
            return None  # game not running / API unavailable

    def capture_factory(geom):
        return BetterCamCaptureSource(geom.capture_rect())

    return LeagueMapApp(
        detector=detector,
        geometry=geometry,
        gamestate_reader=reader,
        capture_factory=capture_factory,
        background_path=background_path,
    )


def _dev_roster() -> Roster:
    """A fake 5v5 whose champions match what the dev sample frame contains."""
    enemies = ["Amumu", "Aatrox", "Sivir", "Vladimir", "Kled"]
    allies = ["Gwen", "Corki", "Heimerdinger", "Ahri", "Lux"]
    players = [PlayerEntry(k, k, "CHAOS", f"E{i}") for i, k in enumerate(enemies)]
    players += [
        PlayerEntry(k, k, "ORDER", f"A{i}", is_active=(i == 0)) for i, k in enumerate(allies)
    ]
    return Roster(players=tuple(players), active_team="ORDER")


def build_dev_app(model_path, sample_path, background_path: str | None = None) -> LeagueMapApp:
    import cv2

    from .capture import ImageCaptureSource
    from .detector import Detector

    sample = cv2.imread(str(sample_path))
    h, w = sample.shape[:2]
    geometry = MinimapGeometry([(0, 0), (w, 0), (w, h), (0, h)], canonical_size=256)
    detector = Detector(model_path)
    roster = _dev_roster()
    clock = {"t": 300.0}

    def reader():
        clock["t"] += 1.0
        return (clock["t"], roster)

    def capture_factory(geom):
        return ImageCaptureSource([sample], loop=True)

    return LeagueMapApp(
        detector=detector,
        geometry=geometry,
        gamestate_reader=reader,
        capture_factory=capture_factory,
        background_path=background_path,
    )

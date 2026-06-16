"""Background perception worker.

Runs the controller loop off the GUI thread so the UI never blocks on the 2999
HTTP call, screen capture, inference, or process/window checks. Results are
delivered to the GUI thread via Qt signals (queued cross-thread connections).
"""
from __future__ import annotations

import time

from PySide6.QtCore import QThread, Signal

from .logsetup import get_logger


class PerceptionWorker(QThread):
    world_state = Signal(object, object, float)  # ws, tracked_keys, max_age
    roster_loaded = Signal(object)
    game_ended = Signal()
    status = Signal(str)

    def __init__(self, controller, hz_provider, league_running, capture_gate=None) -> None:
        super().__init__()
        self.controller = controller
        self.hz_provider = hz_provider
        self.league_running = league_running
        self.capture_gate = capture_gate
        self._running = True
        self._last_status = None
        self._tracking = False

    def run(self) -> None:  # runs on the worker thread
        # Route the controller's callbacks through our signals (-> GUI thread).
        self.controller.on_world_state = self._on_ws
        self.controller.on_roster = self.roster_loaded.emit
        self.controller.on_game_ended = self.game_ended.emit
        log = get_logger("worker")

        while self._running:
            self._tracking = False
            try:
                self.controller.tick()
            except Exception:
                log.exception("perception tick failed")
            self._emit_status()
            time.sleep(max(0.05, 1.0 / max(1, int(self.hz_provider()))))

    def _on_ws(self, ws, tracked, max_age) -> None:
        self._tracking = True
        self.world_state.emit(ws, tracked, max_age)

    def _emit_status(self) -> None:
        if not self.league_running():
            s = "League not running"
        elif self.controller.geometry is None:
            s = "League running — click Calibrate"
        elif self._tracking:
            return  # the GUI sets the tracking status (it has the count)
        elif self.capture_gate is not None and not self.capture_gate():
            s = "Tab INTO League — it must be the front window to capture"
        else:
            s = "Ready — waiting for a game…"
        if s != self._last_status:
            self._last_status = s
            self.status.emit(s)

    def stop(self) -> None:
        self._running = False

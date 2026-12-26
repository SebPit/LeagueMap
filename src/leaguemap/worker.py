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
        self._error = None  # why the last tick failed
        self._lr_at = 0.0
        self._lr_val = False

    def run(self) -> None:  # runs on the worker thread
        # Route the controller's callbacks through our signals (-> GUI thread).
        self.controller.on_world_state = self._on_ws
        self.controller.on_roster = self.roster_loaded.emit
        self.controller.on_game_ended = self.game_ended.emit
        log = get_logger("worker")

        while self._running:
            self._tracking = False
            self._error = None
            if self._is_league_running():  # cached; skip all work when League is closed
                try:
                    self.controller.tick()
                except Exception as exc:
                    log.exception("perception tick failed")
                    # One short line: CUDA errors run over several.
                    self._error = " ".join(f"{type(exc).__name__}: {exc}".split())[:120]
            else:  # closed right after a game: that has to end as well
                self.controller.no_game()
            self._emit_status()
            # Full rate only while actively capturing; idle slowly otherwise so
            # the refused HTTP + process scan don't starve the GUI thread.
            hz = max(1, int(self.hz_provider())) if self._tracking else 2
            time.sleep(1.0 / hz)

    def _on_ws(self, ws, tracked, max_age) -> None:
        self._tracking = True
        self.world_state.emit(ws, tracked, max_age)

    def _is_league_running(self) -> bool:
        # Cache the (expensive) process scan; refresh at most every ~1.5 s.
        now = time.monotonic()
        if now - self._lr_at > 1.5:
            self._lr_at = now
            self._lr_val = self.league_running()
        return self._lr_val

    def _emit_status(self) -> None:
        if not self._is_league_running():
            s = "League not running"
        elif self.controller.geometry is None:
            s = "League running — click Calibrate"
        elif self._error is not None:
            s = f"Error: {self._error} (see Debug Console)"
        elif self._tracking:
            # The GUI sets the tracking status (it has the count). That replaced
            # ours, so the next one is sent even if it is the same as before.
            self._last_status = None
            return
        elif self.controller.no_own_player:
            s = "Replays and spectating are not supported — you have no player in this game"
        elif self.capture_gate is not None and self.controller.in_game and not self.capture_gate():
            s = "Tab INTO League — it must be the front window to capture"
        else:
            s = "Ready — waiting for a game…"
        # An error is sent every time: the tracking status may have replaced it.
        if s != self._last_status or self._error is not None:
            self._last_status = s
            self.status.emit(s)

    def stop(self) -> None:
        self._running = False

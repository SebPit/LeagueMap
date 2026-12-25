"""Application assembly: control panel + map window + the live loop.

Behaviour:
- A slow status poll detects whether League is running and whether we're
  calibrated, and updates the control-panel status.
- The Calibrate button launches the 2-click (top-left + bottom-right) overlay,
  saves, and applies the geometry live.
- A ~10 Hz perception loop runs continuously; each tick reads the 2999 clock +
  roster, captures the minimap, detects + maps, and updates the map window. It
  no-ops cleanly until calibrated and in a game.
- Each world state also feeds the voice callouts (callouts.py decides what is
  worth saying, voice.py says it), configured from the control panel.

`build_live_app` is the real Windows app; `build_dev_app` swaps in a recorded
frame + fake game so the whole thing runs anywhere.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from . import window_locator
from .worker import PerceptionWorker
from .app_config import available_models, load_config, save_config
from .calibration import MinimapGeometry, load_calibration
from .callouts import CalloutEngine, CalloutSettings
from .control_panel import ControlPanel
from .controller import Controller, players_of
from .gamestate import PlayerEntry, Roster, unit_key
from .icons import ChampionIcons
from .log_console import LogConsole
from .logsetup import get_logger, setup_logging
from .map_window import MapWindow
from .voice import SAMPLE_LINE, VoiceAnnouncer

DEFAULT_CALIBRATION = Path("data/calibration/minimap.json")
LOG_FILE = Path("data/leaguemap.log")
CONFIG_FILE = Path("data/config.json")

# A restored window must have at least this many px on some screen in both
# axes, or it can be neither seen nor grabbed by its title bar.
_MIN_VISIBLE_PX = 40


def console_python(python_exe) -> str:
    """The sibling console interpreter for a possibly-windowed one.

    The GUI runs under pythonw.exe (no console); training must run under the
    sibling python.exe so its progress shows in a real console window. (String
    surgery, not pathlib: a Windows path parsed on POSIX has no .name.)"""
    exe = str(python_exe)
    if exe.lower().endswith("pythonw.exe"):
        exe = exe[: -len("pythonw.exe")] + "python.exe"
    return exe


def training_make_argv(python_exe, opts: dict) -> list[str]:
    """Console-python argv for `leaguemap.training make` from dialog options."""
    argv = [
        console_python(python_exe), "-m", "leaguemap.training", "make",
        "--name", str(opts["name"]),
        "--weights", str(opts["base"]),
        "--num", str(opts["num"]),
        "--epochs", str(opts["epochs"]),
        "--patience", str(opts["patience"]),
    ]
    if not opts["badges"]:
        argv.append("--no-badges")
    if opts["set_default"]:
        argv.append("--set-default")
    if opts["force"]:
        argv.append("--force")
    return argv


def window_placement(widget) -> tuple[list[int], str]:
    """(normal-geometry rect, state) for persisting a window's placement.

    A maximized/fullscreen window's geometry() is the blown-up rect; persist
    the NORMAL rect plus the state so a restart restores both the flag and
    where the window lands when un-maximized."""
    if widget.isFullScreen():
        state = "fullscreen"
    elif widget.isMaximized():
        state = "maximized"
    else:
        state = "normal"
    g = widget.normalGeometry() if state != "normal" else widget.geometry()
    if g.isNull():  # never left normal state -> normalGeometry can be null
        g = widget.geometry()
    return [g.x(), g.y(), g.width(), g.height()], state


def apply_placement(widget, rect, state: str) -> None:
    """Restore a window_placement() result (without showing the widget)."""
    from PySide6.QtCore import Qt

    if rect:
        widget.setGeometry(*rect)
    if state == "maximized":
        widget.setWindowState(Qt.WindowState.WindowMaximized)
    elif state == "fullscreen":
        widget.setWindowState(Qt.WindowState.WindowFullScreen)
    else:
        widget.setWindowState(Qt.WindowState.WindowNoState)


def rect_is_visible(geom, screen_rects, min_px: int = _MIN_VISIBLE_PX) -> bool:
    """True if (x, y, w, h) overlaps some screen by at least min_px in both axes.

    Saved geometries can reference monitors that no longer exist (layout
    changed between sessions); restoring one puts the window off-screen."""
    x, y, w, h = geom
    for sx, sy, sw, sh in screen_rects:
        overlap_w = min(x + w, sx + sw) - max(x, sx)
        overlap_h = min(y + h, sy + sh) - max(y, sy)
        if overlap_w >= min_px and overlap_h >= min_px:
            return True
    return False


def callout_settings(voice: dict) -> CalloutSettings:
    """The callout rules' settings from ControlPanel.voice_settings()."""
    return CalloutSettings(
        roles=frozenset(voice["roles"]),
        hidden_seconds=float(voice["hidden_seconds"]),
        cutoff_minutes=float(voice["cutoff_minutes"]),
    )


def game_clock(seconds: float) -> str:
    """Game time as the in-game clock shows it, e.g. 95.1 -> '1:35'."""
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def make_icon_provider(icons: ChampionIcons):
    """GUI-safe champion_key -> QPixmap provider that NEVER blocks on network.

    The provider only loads files already cached on disk; call
    provider.prefetch(keys) from a background thread to warm the cache (download
    + mask + Data-Dragon-id resolution all happen there, off the GUI thread).
    """
    from PySide6.QtGui import QPixmap

    paths: dict[str, str | None] = {}
    pixmaps: dict[str, QPixmap] = {}

    def prefetch(keys):  # background thread
        for k in keys:
            if k not in paths:
                try:
                    paths[k] = str(icons.icon_path(k))
                except Exception:
                    paths[k] = None

    def provider(key: str):  # GUI thread, no network
        if key in pixmaps:
            return pixmaps[key]
        path = paths.get(key)
        if path:
            pixmaps[key] = QPixmap(path)
            return pixmaps[key]
        return QPixmap()  # not warmed yet -> blank this frame, retried next paint

    provider.prefetch = prefetch
    return provider


class LeagueMapApp:
    def __init__(
        self,
        *,
        detector,
        geometry,
        gamestate_reader,
        capture_factory,
        league_running=None,
        capture_gate=None,
        icon_provider=None,
        background_path: str | None = None,
        calibration_path=DEFAULT_CALIBRATION,
        debug: bool = False,
        model_path: str | None = None,
        announcer=None,
        track_everyone: bool = False,
    ) -> None:
        self.calibration_path = Path(calibration_path)
        self._model_path = str(model_path) if model_path else None  # the loaded model
        self._chosen_model = self._model_path  # the dropdown's choice, maybe still loading
        self._track_everyone = track_everyone
        self.control_panel = ControlPanel()
        self.map_window = MapWindow(background_path, icon_provider=icon_provider)
        self.controller = Controller(
            detector,
            geometry,
            gamestate_reader,
            capture_factory,
            on_world_state=self._on_world_state,
            on_roster=self._on_roster,
            capture_gate=capture_gate,
            on_game_ended=self._on_game_ended,
        )
        self._league_running = league_running or window_locator.league_running
        self._capture_gate = capture_gate
        self._last_ws_at = 0.0
        self._roster = None    # the current game's roster, and
        self._players = None   # its players: same players + new champions = a swap
        # Speaks the callouts; creates its speech engine lazily (needs the
        # QApplication, which exists by now). Tests inject a fake.
        self.announcer = announcer if announcer is not None else VoiceAnnouncer()

        # Snapshot the model's classes once now (before the loop runs) so the
        # update check never touches the live model during inference.
        self._update_checked = False
        try:
            self._model_classes = sorted(self.controller.detector.model.names.values())
        except Exception:
            self._model_classes = []

        self.log_console = LogConsole(log_file=LOG_FILE)
        setup_logging(
            logging.DEBUG if debug else logging.INFO, LOG_FILE, self.log_console.append_line
        )
        self.log = get_logger("app")
        self.log.info("LeagueMap started (debug=%s, calibrated=%s)", debug, geometry is not None)

        self._cfg = load_config(CONFIG_FILE)
        self.control_panel.set_max_age(self._cfg["max_age"])
        self.control_panel.set_update_hz(self._cfg["update_hz"])
        self.control_panel.populate_screens(QGuiApplication.screens())
        self.control_panel.set_selected_screen_index(self._cfg.get("league_screen", 0))
        self.control_panel.set_display_scale(self._cfg.get("display_scale", 0.0))
        self.control_panel.set_heading_mode(self._cfg.get("heading_mode", "smoothed"))
        self.map_window.set_heading_mode(self.control_panel.heading_mode())
        QApplication.instance().aboutToQuit.connect(self._shutdown)

        # Voice callouts. Settings go through the panel first so the rules and
        # the voice use the values its controls hold (clamped to their ranges).
        self.control_panel.set_voice_settings(
            enabled=self._cfg["voice_enabled"],
            roles=self._cfg["voice_roles"],
            hidden_seconds=self._cfg["voice_hidden_seconds"],
            cutoff_minutes=self._cfg["voice_cutoff_minutes"],
            volume=self._cfg["voice_volume"],
        )
        voice = self.control_panel.voice_settings()
        self.callouts = CalloutEngine(callout_settings(voice))
        self.announcer.set_enabled(voice["enabled"])
        self.announcer.set_volume(voice["volume"])
        if not self.announcer.available():  # logs why (once)
            self.control_panel.set_voice_available(False)

        models = available_models()
        if self._model_path and self._model_path not in models:
            models.insert(0, self._model_path)
        self.control_panel.set_models(models, self._model_path)

        self.control_panel.calibrate_clicked.connect(self.calibrate)
        self.control_panel.debug_clicked.connect(self._show_console)
        self.control_panel.selection_changed.connect(self._on_selection_changed)
        self.control_panel.heading_mode_changed.connect(self._on_heading_mode_changed)
        self.control_panel.model_changed.connect(self._on_model_changed)
        self.control_panel.training_clicked.connect(self._on_training_clicked)
        self.control_panel.voice_settings_changed.connect(self._on_voice_settings_changed)
        self.control_panel.voice_test_clicked.connect(self._on_voice_test_clicked)

        self._icon_prefetch = getattr(icon_provider, "prefetch", None)
        self._retrain_proc = None
        self._worker: PerceptionWorker | None = None
        # A training console closed mid-run can't clean up after itself; watch
        # the child and sweep its temporary data once it's gone (and now, for
        # anything left by runs that died while the app was closed).
        self._retrain_watch = QTimer(self.control_panel)
        self._retrain_watch.setInterval(2000)
        self._retrain_watch.timeout.connect(self._check_training_proc)
        self._sweep_training_scratch()

    # --- loop callbacks --------------------------------------------------
    def _on_roster(self, roster) -> None:
        # Every roster change, a swap included: the callouts follow each player
        # across his champions, so a swap is neither a new appearance nor a reset.
        self.callouts.set_roster(roster)
        players = players_of(roster)
        if players == self._players and self.control_panel.has_roster():
            self._on_champion_swap(roster)
        else:
            if not self.map_window.isVisible():
                self.map_window.show()  # a game is on — bring the map back
            everyone = {unit_key(roster.label_of(p), p.champion_key) for p in roster.players}
            self.control_panel.set_roster(
                roster,
                self._cfg.get("tracked_roles"),
                checked=everyone if self._track_everyone else None,
            )
            self.log.info("game roster loaded: %s", [p.champion_key for p in roster.players])
            # A fresh speech engine per game: winrt binds the Windows default audio
            # output when the engine is created, and the user may have switched since.
            self.announcer.reset_engine()
        self._roster, self._players = roster, players
        if self._icon_prefetch:  # warm icon cache off the GUI thread
            keys = [p.champion_key for p in roster.players]
            threading.Thread(target=self._icon_prefetch, args=(keys,), daemon=True).start()

    def _on_champion_swap(self, roster) -> None:
        """Same players, other champions (Viego's possession), or the same roster
        again (the Controller rebuilt its engine for a recalibration or a model
        switch): not a new game.

        Each player keeps his checkbox state under his new champion (re-deriving
        it from the remembered roles would lose an all-unchecked selection and
        picks of players without a role), and a map the user closed stays closed."""
        old, picked = self._roster, self.control_panel.selected_champions()
        kept = {
            (p.team, p.summoner_name)
            for p in old.players
            if unit_key(old.label_of(p), p.champion_key) in picked
        }
        checked = {
            unit_key(roster.label_of(p), p.champion_key)
            for p in roster.players
            if (p.team, p.summoner_name) in kept
        }
        self.control_panel.set_roster(roster, checked=checked)
        self.log.info("roster updated mid-game: %s", [p.champion_key for p in roster.players])

    def _on_selection_changed(self) -> None:
        # Remember which *roles* are tracked so they carry to the next game. Not with
        # everyone ticked from the start: those ticks aren't the user's choice.
        if self.control_panel.has_roster() and not self._track_everyone:
            self._cfg["tracked_roles"] = sorted(self.control_panel.tracked_roles())

    def _on_model_changed(self) -> None:
        """Load the chosen checkpoint off the GUI thread, then swap it in. It counts
        as the app's model (and is saved) only once loaded: a broken file isn't kept."""
        path = self.control_panel.selected_model()
        if not path or path == self._chosen_model:
            return
        self._chosen_model = path
        self._set_status(f"Loading model {path}…")

        conf = getattr(self.controller.detector, "conf", 0.45)

        def _load():
            try:
                from .detector import Detector

                det = Detector(path, conf=conf)
                if path != self._chosen_model:
                    return  # another model was chosen while this one loaded
                self.controller.set_detector(det)
                self._model_path = self._cfg["model_path"] = path
                self._model_classes = sorted(det.model.names.values())
                self.log.info(
                    "model switched -> %s (%d classes, device=%s)",
                    path, len(det.model.names), det.device,
                )
            except Exception as exc:
                self.log.warning("model switch failed for %s: %s", path, exc)

        threading.Thread(target=_load, daemon=True).start()

    def _on_heading_mode_changed(self) -> None:
        # Re-render missing-champion arrows with the chosen method, immediately.
        mode = self.control_panel.heading_mode()
        self._cfg["heading_mode"] = mode
        self.map_window.set_heading_mode(mode)

    def _on_voice_settings_changed(self) -> None:
        voice = self.control_panel.voice_settings()
        self._cfg.update(
            voice_enabled=voice["enabled"],
            voice_roles=voice["roles"],
            voice_hidden_seconds=voice["hidden_seconds"],
            voice_cutoff_minutes=voice["cutoff_minutes"],
            voice_volume=voice["volume"],
        )
        self.callouts.set_settings(callout_settings(voice))  # keeps what it knows
        self.announcer.set_enabled(voice["enabled"])
        self.announcer.set_volume(voice["volume"])

    def _on_voice_test_clicked(self) -> None:
        # force: the user asked to hear it, even with callouts switched off.
        self.announcer.announce(SAMPLE_LINE, key="test", force=True)

    def _on_game_ended(self) -> None:
        """Game ended/left — reset to a clean waiting state, ready for the next game."""
        self.map_window.clear()
        self.map_window.hide()  # no game, no map; _on_roster reopens it
        self.control_panel.clear_roster()
        self.callouts.reset()
        self.announcer.stop()  # a line still queued is about the old game
        self._roster = self._players = None
        self._last_ws_at = 0.0
        self._set_status("Waiting for a game…")
        self.log.info("game ended — reset to waiting state")

    def _set_status(self, text: str) -> None:
        if text != getattr(self, "_status_text", None):
            self._status_text = text
            self.log.info("status: %s", text)
        self.control_panel.set_status(text)

    def _on_world_state(self, ws, tracked, _max_age) -> None:
        self._last_ws_at = time.monotonic()
        # Once a roster's checkboxes exist, honour the user's exact selection — even
        # "none" (so they can hide everyone). Only fall back to the default tracked
        # set before any roster has loaded (no checkboxes yet), so the map isn't empty
        # while waiting for the first game state.
        if self.control_panel.has_roster():
            chosen = self.control_panel.selected_champions()
        else:
            chosen = tracked
        self.map_window.set_state(ws, chosen, self.control_panel.max_age())
        live = sum(1 for s in ws.sightings.values() if s.is_live)
        self._set_status(f"In game — tracking {len(chosen)} champ(s) ({live} on map)")
        self.log.debug(
            "tick t=%.0fs sightings=%d live=%d tracked=%d", ws.game_time, len(ws.sightings), live, len(chosen)
        )
        for c in self.callouts.update(ws):
            self.log.info("callout at %s: %s", game_clock(c.game_time), c.text)
            self.announcer.announce(c.text, key=c.role)  # newer news on him replaces queued

    # --- actions ---------------------------------------------------------
    def _on_training_clicked(self) -> None:
        """Open the Training dialog and, on accept, run the pipeline in a console."""
        import os
        import subprocess
        import sys

        from .training_dialog import TrainingDialog

        if self._retrain_proc is not None and self._retrain_proc.poll() is None:
            self._set_status("A training run is already going — see its console window.")
            return

        dlg = TrainingDialog(parent=self.control_panel)
        dlg.set_models(available_models(), self._model_path)
        if dlg.exec() != TrainingDialog.DialogCode.Accepted:
            return
        opts = dlg.options()

        # The child runs `-m leaguemap.training` from this checkout. When the app
        # was launched from \\wsl.localhost (a local stub chdir'd here), the module
        # is importable only via src on PYTHONPATH — sys.path from this process
        # doesn't propagate to a subprocess, so pass it explicitly.
        checkout = os.getcwd()
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(checkout, "src") + os.pathsep + env.get("PYTHONPATH", "")
        flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
        argv = training_make_argv(sys.executable, opts)
        self._retrain_proc = subprocess.Popen(argv, creationflags=flags, cwd=checkout, env=env)
        self._retrain_watch.start()
        self._set_status(f"Training '{opts['name']}' started in a separate console window…")
        self.log.info("training launched: %s (pid %s, cwd %s)", argv, self._retrain_proc.pid, checkout)

    def _check_training_proc(self) -> None:
        if self._retrain_proc is None or self._retrain_proc.poll() is None:
            return
        self._retrain_watch.stop()
        self.log.info("training process exited (code %s)", self._retrain_proc.returncode)
        self._sweep_training_scratch()

    def _sweep_training_scratch(self) -> None:
        """Delete temp data of interrupted training runs, off the GUI thread
        (a 40k-image dataset takes a while)."""

        def _sweep():
            try:
                from .training.__main__ import local_work_dir
                from .training.scratch import sweep

                if removed := sweep(local_work_dir()):
                    self.log.info("removed temporary data of an interrupted training run: %s",
                                  [str(p) for p in removed])
            except Exception:
                self.log.exception("training scratch cleanup failed")

        threading.Thread(target=_sweep, daemon=True).start()

    def _show_console(self) -> None:
        self.log_console.show()
        self.log_console.raise_()
        self.log_console.activateWindow()

    def calibrate(self) -> None:
        from .calibrate import CalibrationOverlay

        screens = QGuiApplication.screens()
        idx = self.control_panel.selected_screen_index()
        screen = screens[idx] if 0 <= idx < len(screens) else None
        scale = self.control_panel.display_scale()
        self.log.info("calibration overlay opened (screen=%d, scale=%s)", idx, scale or "auto")
        self._overlay = CalibrationOverlay(target_screen=screen, scale_override=scale)

        def on_corners(points):
            geom = MinimapGeometry(corners_screen=points)
            self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
            geom.save(self.calibration_path)
            self.controller.set_geometry(geom)
            self._set_status("Calibrated ✓ — waiting for a game…")
            self.log.info("calibrated corners=%s rect=%s -> %s", points, geom.capture_rect(), self.calibration_path)

        self._overlay.corners_captured.connect(on_corners)
        self._overlay.show()

    def start(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._worker = PerceptionWorker(
            self.controller, self.control_panel.update_hz, self._league_running, self._capture_gate
        )
        self._worker.world_state.connect(self._on_world_state)
        self._worker.roster_loaded.connect(self._on_roster)
        self._worker.game_ended.connect(self._on_game_ended)
        self._worker.status.connect(self._set_status)
        self._worker.start()
        self.log.info("perception worker started")

    def stop(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop()
            # A tick can sit in the game API's 2 s timeout, and destroying a thread
            # that still runs aborts the process.
            self._worker.wait(5000)
            self.log.info("perception worker stopped")

    def _shutdown(self) -> None:
        self.stop()
        self.announcer.stop()
        self._save_config()

    def _place_windows(self) -> None:
        """Restore saved window geometry, else default to the SECOND monitor
        (the one League isn't on). A saved geometry is only trusted while it is
        still visible on the CURRENT screen layout — monitors move between
        sessions, and restoring a stale rect opens the window off-screen."""
        screens = QGuiApplication.screens()
        primary = QGuiApplication.primaryScreen()
        secondary = next((s for s in screens if s != primary), primary)
        area = secondary.availableGeometry()
        rects = [
            (g.x(), g.y(), g.width(), g.height())
            for g in (s.availableGeometry() for s in screens)
        ]

        panel_geom = self._cfg.get("panel_geom")
        if panel_geom and rect_is_visible(panel_geom, rects):
            self.control_panel.setGeometry(*panel_geom)
        else:
            if panel_geom:
                self.log.info("saved panel_geom %s is off-screen — using default", panel_geom)
            self.control_panel.setGeometry(area.left() + 20, area.top() + 20, 320, 640)
        map_geom = self._cfg.get("map_geom")
        map_state = self._cfg.get("map_state", "normal")
        if map_geom and rect_is_visible(map_geom, rects):
            apply_placement(self.map_window, map_geom, map_state)
        else:
            if map_geom:
                self.log.info("saved map_geom %s is off-screen — using default", map_geom)
            apply_placement(
                self.map_window, [area.left() + 360, area.top() + 20, 640, 640], map_state
            )

    def _save_config(self) -> None:
        pg = self.control_panel.geometry()
        mg, map_state = window_placement(self.map_window)
        voice = self.control_panel.voice_settings()
        save_config(
            CONFIG_FILE,
            {
                "max_age": int(self.control_panel.max_age()),
                "update_hz": self.control_panel.update_hz(),
                "panel_geom": [pg.x(), pg.y(), pg.width(), pg.height()],
                "map_geom": mg,
                "map_state": map_state,
                "tracked_roles": self._cfg.get("tracked_roles", []),
                "league_screen": self.control_panel.selected_screen_index(),
                "display_scale": self.control_panel.display_scale(),
                "heading_mode": self.control_panel.heading_mode(),
                "model_path": self._model_path,
                "voice_enabled": voice["enabled"],
                "voice_roles": voice["roles"],
                "voice_hidden_seconds": voice["hidden_seconds"],
                "voice_cutoff_minutes": voice["cutoff_minutes"],
                "voice_volume": voice["volume"],
            },
        )
        self.log.info("config saved")

    def _check_model_updates(self) -> None:
        """Background, runs ONCE: note if the model lacks new champions, then stop."""
        if self._update_checked:
            return
        self._update_checked = True
        if not self._model_classes:
            return
        try:
            from .training.champions import current_champion_keys, missing_champions

            missing = missing_champions(current_champion_keys(), self._model_classes)
        except Exception as exc:
            self.log.debug("model-currency check skipped: %s", exc)
            return
        if missing:
            self.log.info("model missing %d champion(s): %s", len(missing), missing)
            self.control_panel.update_note_ready.emit(
                f"ℹ {len(missing)} new champion(s) not in model — click Training… to update it"
            )

    def show(self) -> None:
        self.control_panel.show()
        # The map window stays hidden until a game's roster arrives (_on_roster
        # shows it, _on_game_ended hides it again) — no game, no map.
        self._place_windows()
        self.start()  # perception runs on a background thread
        threading.Thread(target=self._check_model_updates, daemon=True).start()


def _load_detector(model_path, fallback_model=None, **kwargs):
    """(detector, its path): model_path, or fallback_model if that doesn't load."""
    from .detector import Detector

    try:
        return Detector(model_path, **kwargs), str(model_path)
    except Exception as exc:
        if fallback_model is None or str(fallback_model) == str(model_path):
            raise
        get_logger("app").warning("model %s doesn't load, using %s: %s", model_path, fallback_model, exc)
        return Detector(fallback_model, **kwargs), str(fallback_model)


def build_live_app(
    model_path,
    calibration_path=DEFAULT_CALIBRATION,
    background_path: str | None = None,
    debug: bool = False,
    fast: bool = False,
    fallback_model: str | None = None,
) -> LeagueMapApp:
    from .capture import BetterCamCaptureSource, MSSCaptureSource, SnapshotCapture
    from .gamestate import make_client, read_game

    log = get_logger("live")
    calibration_path = Path(calibration_path)
    geometry = load_calibration(calibration_path)
    log.info(
        "live app: model=%s calibrated=%s rect=%s",
        model_path,
        geometry is not None,
        geometry.capture_rect() if geometry else None,
    )
    # higher conf + roster mask -> safer (fewer misclassifications)
    detector, model_path = _load_detector(model_path, fallback_model, conf=0.45)
    client = make_client()
    conn = {"in": False, "warned": False}

    def reader():
        try:
            game_time, roster = read_game(client)
            conn["warned"] = False
            if not conn["in"]:
                conn["in"] = True
                log.info(
                    "CONNECTED to game: t=%.0fs players=%d active_team=%s enemies=%s",
                    game_time, len(roster.players), roster.active_team,
                    [p.champion_key for p in roster.enemies()],
                )
            else:
                log.debug("2999 t=%.0fs players=%d", game_time, len(roster.players))
            return game_time, roster
        except Exception as exc:
            if conn["in"]:
                conn["in"] = False
                log.info("game ended / 2999 lost: %s", str(exc)[:80])
            elif not conn["warned"]:
                conn["warned"] = True
                log.info("2999 not reachable yet (in lobby, or not in a game): %s", str(exc)[:120])
            else:
                log.debug("2999 unavailable: %s", str(exc)[:80])
            return None

    def capture_factory(geom):
        rect = geom.capture_rect()
        src = None
        if fast:
            try:
                src = BetterCamCaptureSource(rect)
                log.info("capture: BetterCam OK for rect=%s", rect)
            except Exception as exc:
                log.warning("capture: BetterCam failed (%s) -> mss", exc)
        if src is None:
            src = MSSCaptureSource(rect)
            log.info("capture: mss OK for rect=%s", rect)
        # Always save the first captured frame so we can see exactly what's grabbed.
        return SnapshotCapture(src, Path("data/snapshots/first_frame.png"), logger=log)

    return LeagueMapApp(
        detector=detector,
        geometry=geometry,
        gamestate_reader=reader,
        capture_factory=capture_factory,
        league_running=window_locator.league_running,
        capture_gate=window_locator.league_is_foreground,
        icon_provider=make_icon_provider(ChampionIcons()),
        background_path=background_path,
        calibration_path=calibration_path,
        debug=debug,
        model_path=model_path,
    )


def _dev_roster() -> Roster:
    """A fake 5v5 matching the dev sample frame, where Gwen and Aatrox have a red
    (enemy) ring and Kled, Amumu, Vladimir and Sivir a blue one. The rest isn't on it."""
    enemies = ["Gwen", "Aatrox", "Ahri", "Corki", "Lux"]
    allies = ["Kled", "Amumu", "Vladimir", "Sivir", "Heimerdinger"]
    roles = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
    players = [PlayerEntry(k, k, "CHAOS", f"E{i}", position=roles[i]) for i, k in enumerate(enemies)]
    players += [
        PlayerEntry(k, k, "ORDER", f"A{i}", is_active=(i == 0), position=roles[i])
        for i, k in enumerate(allies)
    ]
    return Roster(players=tuple(players), active_team="ORDER")


def build_dev_app(
    model_path,
    sample_path,
    background_path: str | None = None,
    debug: bool = False,
    fallback_model: str | None = None,
) -> LeagueMapApp:
    import cv2

    from .capture import ImageCaptureSource

    sample = cv2.imread(str(sample_path))
    if sample is None:
        raise FileNotFoundError(f"can't read the sample image {sample_path}")
    h, w = sample.shape[:2]
    geometry = MinimapGeometry([(0, 0), (w, 0), (w, h), (0, h)], canonical_size=256)
    detector, model_path = _load_detector(model_path, fallback_model)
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
        league_running=lambda: True,
        icon_provider=make_icon_provider(ChampionIcons()),
        background_path=background_path,
        calibration_path=DEFAULT_CALIBRATION,
        debug=debug,
        model_path=model_path,
        track_everyone=True,  # the sample shows allies too
    )

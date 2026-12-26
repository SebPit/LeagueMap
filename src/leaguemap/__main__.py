"""Entry point: `python -m leaguemap [--dev] [--model PATH] [--sample PATH]`.

--dev runs the whole UI against a recorded frame + a fake game (no League, no
calibration needed). Without --dev it runs the live Windows app, loading the
saved calibration (run `--calibrate` once first to create it).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .logsetup import get_logger, setup_logging
from .paths import TypedPath, enter_project_root

DEFAULT_MODEL = "data/models/boboyes/yolo11s-minimap.pt"
DEFAULT_SAMPLE = "assets/sample_minimap.png"
DEFAULT_BACKGROUND = "assets/lolmap.png"


def _snapshot() -> int:
    """Capture the calibrated minimap region once and save it, to verify capture."""
    from .calibration import load_calibration

    geometry = load_calibration(Path("data/calibration/minimap.json"))
    if geometry is None:
        print("No calibration found. Run:  python -m leaguemap --calibrate")
        return 1
    rect = geometry.capture_rect()

    from .capture import MSSCaptureSource

    src, backend = MSSCaptureSource(rect), "mss"

    frame = None
    for _ in range(15):  # BetterCam may need a few grabs for the first frame
        frame = src.grab()
        if frame is not None:
            break
    if frame is None:
        print(f"[{backend}] capture returned no frame for rect={rect}")
        return 1

    import cv2

    out = Path("data/snapshots/minimap.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    print(f"[{backend}] captured rect={rect} shape={frame.shape} -> {out.resolve()}")
    print("Open that PNG: it should show your minimap. If it shows your terminal/desktop,")
    print("the game wasn't visible there (run borderless, keep the minimap unobstructed).")
    return 0


def main(argv=None) -> int:
    try:
        return _run(argv)
    except Exception as exc:
        if sys.stderr is not None:
            raise  # the console shows it
        _show_startup_error(exc)  # pythonw.exe (the desktop shortcut) has no console
        return 1


def _show_startup_error(exc: Exception) -> None:
    # First of all: after an installation that stopped halfway, PySide6 can be missing.
    get_logger("app").error("LeagueMap could not start", exc_info=exc)

    from PySide6.QtWidgets import QApplication, QMessageBox

    _qt = QApplication.instance() or QApplication([])  # a message box needs one
    QMessageBox.critical(
        None,
        "LeagueMap",
        f"LeagueMap could not start.\n\n{type(exc).__name__}: {exc}\n\n"
        f"Details are in {Path('data/leaguemap.log').absolute()}",
    )


def _run(argv) -> int:
    parser = argparse.ArgumentParser(prog="leaguemap")
    parser.add_argument("--dev", action="store_true", help="run against a recorded frame + fake game")
    parser.add_argument("--model", default=None, action=TypedPath, help=f"detector weights (default: last dropdown choice, else {DEFAULT_MODEL})")
    parser.add_argument("--sample", default=DEFAULT_SAMPLE, action=TypedPath, help="dev capture frame")
    parser.add_argument("--background", default=DEFAULT_BACKGROUND, action=TypedPath, help="map window backdrop")
    parser.add_argument("--calibrate", action="store_true", help="(live) click the minimap top-left & bottom-right corners and save")
    parser.add_argument("--snapshot", action="store_true", help="capture the calibrated minimap once and save it")
    parser.add_argument("--fast", action="store_true", help="(live) use BetterCam instead of mss capture")
    parser.add_argument("--debug", action="store_true", help="verbose logging in the debug console")
    args = parser.parse_args(argv)
    setup_logging(logging.DEBUG if args.debug or args.snapshot else logging.INFO, Path("data/leaguemap.log"))

    fallback_model = None  # an explicit --model has to work
    if args.model is None:
        # No explicit --model: prefer the model last chosen in the dropdown.
        fallback_model = DEFAULT_MODEL
        from .app_config import load_config

        saved = load_config(Path("data/config.json")).get("model_path")
        args.model = saved if saved and Path(saved).exists() else DEFAULT_MODEL

    if args.snapshot:
        return _snapshot()

    from PySide6.QtWidgets import QApplication

    qt = QApplication(sys.argv[:1])

    if args.calibrate:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication

        from .app_config import load_config
        from .calibrate import CalibrationOverlay
        from .calibration import MinimapGeometry

        # Respect the saved League-monitor + display-scale so CLI calibration works
        # on multi-monitor setups, exactly like the in-app Calibrate button.
        cfg = load_config(Path("data/config.json"))
        screens = QGuiApplication.screens()
        idx = cfg.get("league_screen", 0)
        screen = screens[idx] if 0 <= idx < len(screens) else None
        scale = cfg.get("display_scale", 0.0)

        out = Path("data/calibration/minimap.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        overlay = CalibrationOverlay(target_screen=screen, scale_override=scale)

        def _save(points):
            MinimapGeometry(corners_screen=points).save(out)
            print(f"saved calibration -> {out}")
            qt.quit()

        overlay.corners_captured.connect(_save)
        overlay.setAttribute(Qt.WA_QuitOnClose)  # Esc closes it; a tool window doesn't quit by default
        overlay.show()
        return qt.exec()

    from .app import build_dev_app, build_live_app

    if args.dev:
        app = build_dev_app(args.model, args.sample, background_path=args.background, debug=args.debug,
                            fallback_model=fallback_model)
    else:
        app = build_live_app(args.model, background_path=args.background, debug=args.debug, fast=args.fast,
                             fallback_model=fallback_model)

    app.show()
    return qt.exec()


if __name__ == "__main__":
    enter_project_root()
    raise SystemExit(main())

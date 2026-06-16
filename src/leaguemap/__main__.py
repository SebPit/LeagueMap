"""Entry point: `python -m leaguemap [--dev] [--model PATH] [--sample PATH]`.

--dev runs the whole UI against a recorded frame + a fake game (no League, no
calibration needed). Without --dev it runs the live Windows app, loading the
saved calibration (run `--calibrate` once first to create it).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_MODEL = "data/models/boboyes/yolo11n-minimap.pt"
DEFAULT_SAMPLE = "reference/DeeperLeague/example_cropped_image.png"
DEFAULT_BACKGROUND = "reference/DeeperLeague/assets/lolmap.png"


def _snapshot() -> int:
    """Capture the calibrated minimap region once and save it, to verify capture."""
    import logging

    from .calibration import MinimapGeometry
    from .logsetup import get_logger, setup_logging

    setup_logging(logging.DEBUG, Path("data/leaguemap.log"))
    log = get_logger("snapshot")

    calib = Path("data/calibration/minimap.json")
    if not calib.exists():
        print("No calibration found. Run:  python -m leaguemap --calibrate")
        return 1
    rect = MinimapGeometry.load(calib).capture_rect()

    try:
        from .capture import BetterCamCaptureSource

        src, backend = BetterCamCaptureSource(rect), "BetterCam"
    except Exception as exc:
        log.warning("BetterCam failed (%s) -> mss", exc)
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
    parser = argparse.ArgumentParser(prog="leaguemap")
    parser.add_argument("--dev", action="store_true", help="run against a recorded frame + fake game")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sample", default=DEFAULT_SAMPLE, help="dev capture frame")
    parser.add_argument("--background", default=DEFAULT_BACKGROUND, help="map window backdrop")
    parser.add_argument("--calibrate", action="store_true", help="(live) capture 4 corners and save")
    parser.add_argument("--snapshot", action="store_true", help="capture the calibrated minimap once and save it")
    parser.add_argument("--debug", action="store_true", help="verbose logging in the debug console")
    args = parser.parse_args(argv)

    if args.snapshot:
        return _snapshot()

    from PySide6.QtWidgets import QApplication

    qt = QApplication(sys.argv[:1])

    if args.calibrate:
        from .calibrate import CalibrationOverlay
        from .calibration import MinimapGeometry

        out = Path("data/calibration/minimap.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        overlay = CalibrationOverlay()

        def _save(points):
            MinimapGeometry(corners_screen=points).save(out)
            print(f"saved calibration -> {out}")
            qt.quit()

        overlay.corners_captured.connect(_save)
        overlay.show()
        return qt.exec()

    from .app import build_dev_app, build_live_app

    if args.dev:
        app = build_dev_app(args.model, args.sample, background_path=args.background, debug=args.debug)
    else:
        app = build_live_app(args.model, background_path=args.background, debug=args.debug)

    app.show()
    return qt.exec()


if __name__ == "__main__":
    raise SystemExit(main())

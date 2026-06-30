"""Capture sources: grab the minimap region as a BGR numpy frame.

The perception loop depends only on the `grab() -> frame | None` interface, so it
runs identically on a recorded clip (dev) and a live screen (Windows). Live
sources lazy-import their backends so the package imports cleanly on any OS.
"""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class CaptureSource(Protocol):
    def grab(self) -> Optional[np.ndarray]:
        """Return the next BGR frame, or None when no frame is available."""
        ...


class ImageCaptureSource:
    """Replay a fixed list of BGR frames (dev / testing on a recording)."""

    def __init__(self, frames, loop: bool = False) -> None:
        self._frames = list(frames)
        self._loop = loop
        self._i = 0

    def grab(self) -> Optional[np.ndarray]:
        if self._i >= len(self._frames):
            if not (self._loop and self._frames):
                return None
            self._i = 0
        frame = self._frames[self._i]
        self._i += 1
        return frame


class SnapshotCapture:
    """Wraps a CaptureSource and saves the first non-None frame to disk (debug aid)."""

    def __init__(self, inner, save_path, logger=None) -> None:
        from pathlib import Path

        self.inner = inner
        self.save_path = Path(save_path)
        self.logger = logger
        self._saved = False

    def grab(self) -> Optional[np.ndarray]:
        frame = self.inner.grab()
        if frame is not None and not self._saved:
            self._saved = True
            try:
                import cv2

                self.save_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(self.save_path), frame)
                if self.logger:
                    self.logger.info("saved capture snapshot %s shape=%s", self.save_path, frame.shape)
            except Exception as exc:  # pragma: no cover - disk/encoding edge
                if self.logger:
                    self.logger.warning("snapshot save failed: %s", exc)
        return frame


class MSSCaptureSource:
    """Grab a screen rect via python-mss (cross-platform dev/runtime)."""

    def __init__(self, rect: tuple[int, int, int, int]) -> None:
        import mss

        self._sct = mss.mss()
        x, y, w, h = rect
        self._region = {"left": x, "top": y, "width": w, "height": h}

    def grab(self) -> Optional[np.ndarray]:
        shot = self._sct.grab(self._region)
        # mss returns BGRA; drop alpha to get BGR for OpenCV/ultralytics.
        return np.asarray(shot)[:, :, :3].copy()


class BetterCamCaptureSource:
    """Live Windows capture of a screen rect via BetterCam (DXGI)."""

    def __init__(self, rect: tuple[int, int, int, int]) -> None:
        import bettercam

        self._cam = bettercam.create(output_color="BGR")
        x, y, w, h = rect
        self._region = (x, y, x + w, y + h)  # left, top, right, bottom

    def grab(self) -> Optional[np.ndarray]:
        return self._cam.grab(region=self._region)

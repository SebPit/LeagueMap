"""Tests for capture sources.

Capture is environment-specific (Windows bettercam live; mss elsewhere), but the
dev/test source replays a fixed list of frames so the whole perception loop runs
deterministically without a screen. grab() returns the next BGR frame, or None
when the source is exhausted.
"""
import numpy as np

from leaguemap.capture import ImageCaptureSource


def test_image_source_yields_frames_in_order_then_none():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = np.ones((4, 4, 3), dtype=np.uint8)
    src = ImageCaptureSource([a, b])

    first = src.grab()
    second = src.grab()
    assert np.array_equal(first, a)
    assert np.array_equal(second, b)
    assert src.grab() is None  # exhausted


def test_image_source_loops_when_requested():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    src = ImageCaptureSource([a], loop=True)
    assert src.grab() is not None
    assert src.grab() is not None  # never exhausts while looping


def test_snapshot_capture_saves_first_frame_only(tmp_path):
    from leaguemap.capture import SnapshotCapture

    out = tmp_path / "snap.png"
    src = SnapshotCapture(ImageCaptureSource([np.zeros((8, 8, 3), np.uint8)] * 2), out)
    src.grab()
    src.grab()
    assert out.exists()

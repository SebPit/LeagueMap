"""Tests for synthetic-data YOLO label geometry."""
import pytest

from leaguemap.training.synth import yolo_label


def test_yolo_label_normalizes_center_and_size():
    # icon of size 24 centered on a 256x256 image
    cls, cx, cy, w, h = yolo_label(3, 128, 128, 24, 256)
    assert cls == 3
    assert (cx, cy) == pytest.approx((0.5, 0.5))
    assert (w, h) == pytest.approx((24 / 256, 24 / 256))


def test_yolo_label_corner():
    _, cx, cy, _, _ = yolo_label(0, 0, 256, 24, 256)
    assert (cx, cy) == pytest.approx((0.0, 1.0))

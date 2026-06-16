"""Tests for ring-color team detection (distinguishes mirror champions)."""
import cv2
import numpy as np

from leaguemap.vision import team_from_ring


def _ring(color_bgr):
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    cv2.circle(img, (20, 20), 10, color_bgr, 3)
    return img


def test_red_ring_is_enemy():
    assert team_from_ring(_ring((0, 0, 255)), (20, 20)) == "ENEMY"


def test_blue_ring_is_ally():
    assert team_from_ring(_ring((255, 0, 0)), (20, 20)) == "ALLY"


def test_green_ring_is_ally():
    # your own champion / allied highlight reads as ally
    assert team_from_ring(_ring((0, 255, 0)), (20, 20)) == "ALLY"

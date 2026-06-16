"""Tests for the PerceptionEngine wiring.

The engine ties capture -> canonical resize -> detect -> world mapping -> state.
We inject a fake capture + detector so the test verifies the wiring and the
coordinate transform deterministically, without loading the real model.
"""
import cv2
import numpy as np
import pytest

from leaguemap.calibration import MinimapGeometry
from leaguemap.capture import ImageCaptureSource
from leaguemap.detector import RawDetection
from leaguemap.engine import PerceptionEngine

CORNERS = [(2180.0, 1060.0), (2460.0, 1060.0), (2460.0, 1340.0), (2180.0, 1340.0)]
# 256x256 frame with a RED ring at the centre -> team_from_ring -> ENEMY
FRAME = np.zeros((256, 256, 3), dtype=np.uint8)
cv2.circle(FRAME, (128, 128), 10, (0, 0, 255), 3)


class FakeDetector:
    """Returns a scripted detection per call (canonical-frame coords)."""

    def __init__(self, per_call):
        self._per_call = list(per_call)
        self._i = 0

    def detect(self, image, allowed_keys=None):
        dets = self._per_call[self._i] if self._i < len(self._per_call) else []
        self._i += 1
        if allowed_keys is not None:
            dets = [d for d in dets if d.champion_key in allowed_keys]
        return dets


def test_engine_maps_detection_center_to_world_and_builds_worldstate():
    engine = PerceptionEngine(
        ImageCaptureSource([FRAME]),
        FakeDetector([[RawDetection("Ahri", (128.0, 128.0), 0.9)]]),
        MinimapGeometry(CORNERS, canonical_size=256),
    )
    ws = engine.step(game_time=100.0, roster_keys={"Ahri"})
    s = ws.sightings["ENEMY:Ahri"]
    assert s.team == "ENEMY"
    assert s.is_live is True
    assert s.world_xy == pytest.approx((7375.0, 7430.0), abs=2.0)  # canonical center -> world center


def test_engine_returns_none_when_capture_exhausted():
    engine = PerceptionEngine(
        ImageCaptureSource([]), FakeDetector([]), MinimapGeometry(CORNERS)
    )
    assert engine.step(game_time=0.0, roster_keys=set()) is None


def test_engine_persists_last_known_across_steps():
    engine = PerceptionEngine(
        ImageCaptureSource([FRAME, FRAME]),
        FakeDetector([[RawDetection("Ahri", (128.0, 128.0), 0.9)], []]),  # seen, then gone
        MinimapGeometry(CORNERS, canonical_size=256),
    )
    engine.step(game_time=100.0, roster_keys={"Ahri"})
    ws = engine.step(game_time=115.0, roster_keys={"Ahri"})
    s = ws.sightings["ENEMY:Ahri"]
    assert s.is_live is False
    assert s.age_seconds == pytest.approx(15.0)
    assert s.world_xy == pytest.approx((7375.0, 7430.0), abs=2.0)  # last-known retained

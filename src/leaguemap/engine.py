"""PerceptionEngine: one tick of the live loop.

capture a frame -> resize to the canonical crop -> detect (roster-masked) ->
map each blob centre to world coordinates -> fold into the WorldState. The
caller supplies the game clock and roster (from the 2999 API) each tick.
"""
from __future__ import annotations

import cv2

from .calibration import MinimapGeometry
from .state import Detection, StateManager, WorldState
from .vision import team_from_ring


class PerceptionEngine:
    def __init__(
        self,
        capture,
        detector,
        geometry: MinimapGeometry,
        state_manager: StateManager | None = None,
    ) -> None:
        self.capture = capture
        self.detector = detector
        self.geometry = geometry
        self.mapper = geometry.coord_mapper()
        self.state = state_manager or StateManager()

    def step(self, game_time: float, roster_keys, dead_keys=()) -> WorldState | None:
        frame = self.capture.grab()
        if frame is None:
            return None

        size = self.geometry.canonical_size
        crop = cv2.resize(frame, (size, size))
        raw = self.detector.detect(crop, allowed_keys=roster_keys)

        detections = [
            Detection(
                champion_key=r.champion_key,
                team=team_from_ring(crop, r.center_px),  # team from ring colour, per instance
                world_xy=self.mapper.to_world(r.center_px),
                minimap_px=r.center_px,
                confidence=r.confidence,
            )
            for r in raw
        ]
        return self.state.update(detections, game_time, dead_keys=dead_keys)

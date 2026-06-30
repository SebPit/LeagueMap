"""Minimap pixel <-> Summoner's Rift world coordinate mapping.

The user calibrates by clicking the four corners of the on-screen minimap. Those
four image points map to the four world corners of Summoner's Rift, which fully
determines a homography (exact for the affine/rectangular case, robust to a
slightly non-square click quad).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Summoner's Rift world bounds (Hextechdocs authoritative figures).
WORLD_MIN = (-120.0, -120.0)
WORLD_MAX = (14870.0, 14980.0)

# World corners in the same order as image corners: top-left, top-right,
# bottom-right, bottom-left. The map is drawn north-up while screen Y grows
# downward, so image-top maps to high world Y (Y-flip).
_WORLD_CORNERS = np.array(
    [
        [WORLD_MIN[0], WORLD_MAX[1]],  # TL -> (xmin, ymax)
        [WORLD_MAX[0], WORLD_MAX[1]],  # TR -> (xmax, ymax)
        [WORLD_MAX[0], WORLD_MIN[1]],  # BR -> (xmax, ymin)
        [WORLD_MIN[0], WORLD_MIN[1]],  # BL -> (xmin, ymin)
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class CoordMapper:
    """Maps points between a minimap image frame and SR world coordinates."""

    image_to_world: np.ndarray  # 3x3 homography

    @classmethod
    def from_corners(cls, corners) -> "CoordMapper":
        """Build from four image-space corners: TL, TR, BR, BL."""
        src = np.asarray(corners, dtype=np.float32)
        h = cv2.getPerspectiveTransform(src, _WORLD_CORNERS)
        return cls(image_to_world=h)

    def to_world(self, pt) -> tuple[float, float]:
        """Map an (x, y) point in the minimap image frame to world (x, y)."""
        x, y = pt
        v = self.image_to_world @ np.array([x, y, 1.0], dtype=np.float64)
        return (float(v[0] / v[2]), float(v[1] / v[2]))

    def to_image(self, world_pt) -> tuple[float, float]:
        """Map a world (x, y) point back into the minimap image frame."""
        wx, wy = world_pt
        inv = np.linalg.inv(self.image_to_world)
        v = inv @ np.array([wx, wy, 1.0], dtype=np.float64)
        return (float(v[0] / v[2]), float(v[1] / v[2]))

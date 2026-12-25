"""Minimap calibration: two corner clicks -> capture rect + canonical->world.

The user clicks two opposite corners of the minimap once in a custom game. We
store its four corners and derive everything else: the screen rectangle to
grab, the corners' positions after the crop is resized to a canonical square
(what the detector runs on), and the CoordMapper to world coordinates.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .geometry import CoordMapper
from .logsetup import get_logger


@dataclass(frozen=True)
class MinimapGeometry:
    corners_screen: tuple  # 4 (x, y) screen points, order TL, TR, BR, BL
    canonical_size: int = 256

    def __post_init__(self) -> None:
        # Normalize to a tuple of float pairs so equality / hashing are stable.
        object.__setattr__(
            self,
            "corners_screen",
            tuple((float(x), float(y)) for x, y in self.corners_screen),
        )

    def capture_rect(self) -> tuple[int, int, int, int]:
        """Screen rectangle (x, y, w, h) bounding the four corners."""
        xs = [c[0] for c in self.corners_screen]
        ys = [c[1] for c in self.corners_screen]
        x, y = int(min(xs)), int(min(ys))
        return (x, y, int(max(xs) - min(xs)), int(max(ys) - min(ys)))

    def corners_in_canonical(self) -> list[tuple[float, float]]:
        """Corner positions after cropping to capture_rect and resizing to canonical."""
        x, y, w, h = self.capture_rect()
        sx = self.canonical_size / w
        sy = self.canonical_size / h
        return [((cx - x) * sx, (cy - y) * sy) for cx, cy in self.corners_screen]

    def coord_mapper(self) -> CoordMapper:
        """Map canonical-crop pixels -> Summoner's Rift world coordinates."""
        return CoordMapper.from_corners(self.corners_in_canonical())

    def save(self, path) -> None:
        data = {
            "corners_screen": [list(c) for c in self.corners_screen],
            "canonical_size": self.canonical_size,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path) -> "MinimapGeometry":
        with open(path) as f:
            data = json.load(f)
        return cls(
            corners_screen=tuple(tuple(c) for c in data["corners_screen"]),
            canonical_size=int(data["canonical_size"]),
        )


def load_calibration(path) -> MinimapGeometry | None:
    """The saved calibration, or None (= not calibrated) if there is none or the
    file can't be used: unreadable, or a rectangle without any area."""
    try:
        geometry = MinimapGeometry.load(path)
        geometry.coord_mapper()  # what every tick needs; divides by the size
    except FileNotFoundError:
        return None
    except Exception as exc:
        get_logger("calibration").warning("ignoring the saved calibration %s: %r", path, exc)
        return None
    return geometry

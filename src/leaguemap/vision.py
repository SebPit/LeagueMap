"""Pixel-level minimap helpers.

Champion identity comes from the detector, but the *team* must come from the
ring colour drawn around each blip (red = enemy, blue/green = ally). That's the
only way to tell apart the same champion on both teams (blind-pick mirrors).
"""
from __future__ import annotations

import math

import numpy as np


def team_from_ring(crop_bgr, center, radius: int = 10, samples: int = 24) -> str:
    """'ENEMY' (red ring) or 'ALLY' (blue/green ring) by sampling around a blip."""
    h, w = crop_bgr.shape[:2]
    cx, cy = center
    pts = []
    for i in range(samples):
        ang = 2 * math.pi * i / samples
        x = int(round(cx + radius * math.cos(ang)))
        y = int(round(cy + radius * math.sin(ang)))
        if 0 <= x < w and 0 <= y < h:
            pts.append(crop_bgr[y, x][:3])
    if not pts:
        return "ENEMY"
    arr = np.asarray(pts, dtype=np.float32)  # BGR
    b, g, r = arr[:, 0].mean(), arr[:, 1].mean(), arr[:, 2].mean()
    return "ENEMY" if (r > b and r > g) else "ALLY"

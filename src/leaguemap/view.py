"""Pure view logic for the observer map window (no Qt).

Turns a WorldState into drawable RenderItems: filtered to the tracked champions,
expired ones dropped, world coords projected to map-window pixels, with a "last
seen" label and an age-based fade. Keeping this Qt-free makes it fully testable
and lets the widget stay a thin renderer.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RenderItem:
    champion_key: str
    team: str
    map_px: tuple[float, float]
    age_label: str
    is_live: bool
    alpha: float  # 1.0 live, fading toward MIN_ALPHA as it ages out


MIN_ALPHA = 0.25


def square_viewport(width: int, height: int) -> tuple[int, int, int]:
    """Largest centered square (ox, oy, side) fitting in a width x height window.

    Used to keep the map square with black bars when the window is a rectangle.
    """
    side = min(width, height)
    return ((width - side) // 2, (height - side) // 2, side)


def format_age(age_seconds: float) -> str:
    """Human "last seen" label, e.g. 12 -> '12s', 65 -> '1m 05s'."""
    s = int(age_seconds)
    if s < 60:
        return f"{s}s"
    return f"{s // 60}m {s % 60:02d}s"


def build_render_items(world_state, mapper, tracked_keys, max_age: float) -> list[RenderItem]:
    """Drawable items for the tracked, non-expired champions of a WorldState."""
    items: list[RenderItem] = []
    for key, s in world_state.tracked(tracked_keys).items():
        if s.age_seconds > max_age:
            continue
        if s.is_live:
            alpha = 1.0
        elif max_age > 0:
            alpha = max(MIN_ALPHA, 1.0 - s.age_seconds / max_age)
        else:
            alpha = 1.0
        items.append(
            RenderItem(
                champion_key=key,
                team=s.team,
                map_px=mapper.to_image(s.world_xy),
                age_label=format_age(s.age_seconds),
                is_live=s.is_live,
                alpha=alpha,
            )
        )
    return items

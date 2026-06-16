"""Pure view logic for the observer map window (no Qt).

Turns a WorldState into drawable RenderItems: filtered to the tracked champions,
expired ones dropped, world coords projected to map-window pixels, with a "last
seen" label and an age-based fade. Keeping this Qt-free makes it fully testable
and lets the widget stay a thin renderer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RenderItem:
    champion_key: str
    team: str
    map_px: tuple[float, float]
    age_label: str
    is_live: bool
    alpha: float  # 1.0 live, fading toward MIN_ALPHA as it ages out
    # Unit (dx, dy) in map-window pixels: which way a *missing* champion was last
    # heading, for a small direction arrow. None for live champions, for ones
    # seen only a single frame, and for ones that didn't really move.
    dir_px: tuple[float, float] | None = None


MIN_ALPHA = 0.25

# Minimum world-space distance between a champion's two most recent known
# positions before we believe it actually moved. Below this we draw no arrow, so
# detector jitter on a standing champion doesn't point a random direction. (The
# map spans ~15000 world units, so this is well under 1% of the map.)
MIN_MOVE_WORLD = 50.0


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
        # Always fully visible — recency is conveyed by the timer, not by fading.
        # Last-seen positions are the headline info, so they stay bright.
        map_px = mapper.to_image(s.world_xy)
        items.append(
            RenderItem(
                champion_key=s.champion_key,
                team=s.team,
                map_px=map_px,
                age_label=format_age(s.age_seconds),
                is_live=s.is_live,
                alpha=1.0,
                dir_px=_heading_px(s, mapper, map_px),
            )
        )
    return items


def _heading_px(s, mapper, map_px) -> tuple[float, float] | None:
    """Unit screen-space heading for a *missing* champion that moved, else None.

    Both world endpoints are projected through the (viewport-dependent) mapper so
    the direction respects the world->screen Y-flip baked into the homography;
    the move test is in world space so it's independent of the window size.
    """
    if s.is_live or s.prev_world_xy is None:
        return None  # live champs need no hint; one-frame champs have no heading
    wdx = s.world_xy[0] - s.prev_world_xy[0]
    wdy = s.world_xy[1] - s.prev_world_xy[1]
    if math.hypot(wdx, wdy) < MIN_MOVE_WORLD:
        return None  # didn't meaningfully move
    qx, qy = mapper.to_image(s.prev_world_xy)
    sdx, sdy = map_px[0] - qx, map_px[1] - qy
    mag = math.hypot(sdx, sdy)
    if mag == 0.0:
        return None
    return (sdx / mag, sdy / mag)


def arrow_polygon(x, y, dx, dy, r, gap=None, length=None, half_width=None):
    """The 3 points of a small arrowhead for a radius-`r` ring centred at (x, y),
    pointing along the unit vector (dx, dy).

    The arrowhead sits a small `gap` *outside* the ring so it never covers the
    champion icon. Returns [tip, base_left, base_right] in (x, y)'s pixel space.
    Pure geometry (no Qt) so it's unit-testable; the widget turns it into a
    QPolygonF.
    """
    gap = r * 0.18 if gap is None else gap
    length = r * 0.7 if length is None else length
    half_width = r * 0.42 if half_width is None else half_width
    bx, by = x + dx * (r + gap), y + dy * (r + gap)  # base centre, at the ring edge
    tx, ty = bx + dx * length, by + dy * length      # tip, further out along (dx, dy)
    px, py = -dy, dx                                 # unit perpendicular
    return [
        (tx, ty),
        (bx + px * half_width, by + py * half_width),
        (bx - px * half_width, by - py * half_width),
    ]

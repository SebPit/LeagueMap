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

# Two ways to infer a missing champion's heading (selectable in the control panel):
#   "last2"    — the literal "last 2 frames" delta. Simple, but frequency-sensitive
#                and noisy: at 8 Hz a walking champ moves <1 detector pixel per frame.
#   "smoothed" — a least-squares velocity fit over a short *time* window. Robust to
#                detector jitter and to the update frequency, and still tracks a
#                rapid direction change because the window is short.
HEADING_MODES = ("smoothed", "last2")
DEFAULT_HEADING_MODE = "smoothed"

# "last2": minimum world-space step between the two most recent positions before we
# believe it actually moved (else detector jitter draws a random arrow).
MIN_MOVE_WORLD = 50.0

# "smoothed": fit window in seconds (the *frame count* follows from the update
# frequency); a minimum sample count so a low frequency still has enough to fit;
# the minimum fitted displacement over the window; and a trajectory-coherence floor
# (R^2 of the linear fit) so incoherent jitter on a standing champion is rejected.
SMOOTH_WINDOW_SEC = 0.6
MIN_FIT_SAMPLES = 3
MIN_MOVE_SMOOTH = 80.0
SMOOTH_R2_MIN = 0.4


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


def shown_sightings(world_state, tracked_keys, max_age: float) -> list:
    """What the map shows of a WorldState: the tracked, non-expired champions."""
    return [s for s in world_state.tracked(tracked_keys).values() if s.age_seconds <= max_age]


def build_render_items(
    world_state, mapper, tracked_keys, max_age: float, heading_mode: str = DEFAULT_HEADING_MODE
) -> list[RenderItem]:
    """Drawable items for the tracked, non-expired champions of a WorldState."""
    items: list[RenderItem] = []
    for s in shown_sightings(world_state, tracked_keys, max_age):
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
                dir_px=_heading_px(s, mapper, map_px, heading_mode),
            )
        )
    return items


def _heading_px(s, mapper, map_px, mode) -> tuple[float, float] | None:
    """Unit screen-space heading for a *missing* champion that moved, else None.

    The chosen method yields a world-space anchor *behind* the champion; both it
    and the current position are projected through the (viewport-dependent) mapper
    so the on-screen direction respects the world->screen Y-flip and any skew.
    """
    if s.is_live:
        return None  # live champs are right there; no hint needed
    anchor = _heading_anchor_world(s, mode)
    if anchor is None:
        return None
    qx, qy = mapper.to_image(anchor)
    sdx, sdy = map_px[0] - qx, map_px[1] - qy
    mag = math.hypot(sdx, sdy)
    if mag == 0.0:
        return None
    return (sdx / mag, sdy / mag)


def _heading_anchor_world(s, mode):
    """A world-space point behind the champion along its heading, or None."""
    if mode == "last2":
        prev = s.prev_world_xy
        if prev is None:
            return None  # only ever seen once
        if math.hypot(s.world_xy[0] - prev[0], s.world_xy[1] - prev[1]) < MIN_MOVE_WORLD:
            return None  # didn't meaningfully move
        return prev
    return smoothed_anchor(s.track, s.world_xy)


def smoothed_anchor(track, world_xy):
    """Anchor behind `world_xy` from a least-squares velocity fit over the recent
    track, or None if there's too little data, too little movement, or the path is
    too incoherent (e.g. a standing champion jittering).

    Window is in *time*; if the frequency is so low that the window holds too few
    frames, we reach back to the last MIN_FIT_SAMPLES samples instead.
    """
    if len(track) < MIN_FIT_SAMPLES:
        return None
    t_last = track[-1][0]
    window = [p for p in track if p[0] >= t_last - SMOOTH_WINDOW_SEC]
    if len(window) < MIN_FIT_SAMPLES:
        window = list(track[-MIN_FIT_SAMPLES:])
    n = len(window)
    tb = sum(p[0] for p in window) / n
    xb = sum(p[1] for p in window) / n
    yb = sum(p[2] for p in window) / n
    den = sum((p[0] - tb) ** 2 for p in window)
    if den <= 0.0:
        return None
    vx = sum((p[0] - tb) * (p[1] - xb) for p in window) / den
    vy = sum((p[0] - tb) * (p[2] - yb) for p in window) / den
    span = window[-1][0] - window[0][0]
    dx, dy = vx * span, vy * span
    if math.hypot(dx, dy) < MIN_MOVE_SMOOTH:
        return None  # not enough net movement over the window
    ss_tot = sum((p[1] - xb) ** 2 + (p[2] - yb) ** 2 for p in window)
    ss_res = sum(
        (p[1] - (xb + vx * (p[0] - tb))) ** 2 + (p[2] - (yb + vy * (p[0] - tb))) ** 2
        for p in window
    )
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    if r2 < SMOOTH_R2_MIN:
        return None  # path isn't coherent enough to call a direction
    return (world_xy[0] - dx, world_xy[1] - dy)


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

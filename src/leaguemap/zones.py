"""Name the part of Summoner's Rift a world position is in ("bot river").

Voice callouts say *where* a champion showed up, so the map needs a handful of
coarse, human-sized regions, not pixel-exact terrain. Rather than a painted zone
mask (opaque, and redrawn whenever Riot touches the map) every zone is a few
hand-measured shapes: lane and river centerlines with a half-width, a disc per
base and per objective pit. The constants were measured off the clean minimap
art and real in-game captures (brightness and river-colour profiles), then
checked on zone overlays; tests/test_zones.py holds the landmark table they
must satisfy.

Precedence: base > lane > river > jungle. A lane wins over the river where they
meet, so the centre of the map, where the river crosses mid, is "mid lane".
Whatever is left is jungle, split into four quadrants by which side of the
river it is on (whose jungle) and which side of the mid diagonal (top or bot).

Summoner's Rift is point-symmetric about its centre, and a callout must not
depend on the side the user plays. So only the blue/top geometry is written
down and the red/bottom geometry is its point mirror. Every predicate below is
sign-symmetric arithmetic on mirrored coordinates, which keeps the symmetry
exact (not merely close) for integer positions: a test grid checks it.
"""
from __future__ import annotations

import math

TOP_LANE, MID_LANE, BOT_LANE = "TOP_LANE", "MID_LANE", "BOT_LANE"
TOP_RIVER, BOT_RIVER = "TOP_RIVER", "BOT_RIVER"
BLUE_BASE, RED_BASE = "BLUE_BASE", "RED_BASE"
BLUE_TOP_JUNGLE, BLUE_BOT_JUNGLE = "BLUE_TOP_JUNGLE", "BLUE_BOT_JUNGLE"
RED_TOP_JUNGLE, RED_BOT_JUNGLE = "RED_TOP_JUNGLE", "RED_BOT_JUNGLE"

ALL_ZONES = (
    TOP_LANE, MID_LANE, BOT_LANE,
    TOP_RIVER, BOT_RIVER,
    BLUE_BASE, RED_BASE,
    BLUE_TOP_JUNGLE, BLUE_BOT_JUNGLE, RED_TOP_JUNGLE, RED_BOT_JUNGLE,
)

LANES = ("TOP", "MID", "BOT")

# A point is in a lane / the river when it is closer than this (world units) to
# that centerline. The walkable lanes and river are ~500 either side of it; the
# extra margin takes the lane bushes and river banks (and some detection
# jitter) while keeping the blue gromp, just behind the top lane wall, jungle.
LANE_HALF_WIDTH = 700.0
RIVER_HALF_WIDTH = 650.0
# Distance from the map corner to the edge of the base platform; the
# inhibitor turrets are inside.
BASE_RADIUS = 5200.0
# The baron / dragon pit is a disc of ~520 hanging off the river, plus its rim.
PIT_RADIUS = 600.0

# mirror(x, y) = (MX - x, MY - y) is the point reflection about the map centre
# (7375, 7430).
_MX, _MY = 14750.0, 14860.0
_CENTER = (_MX / 2, _MY / 2)


def _mirror(p: tuple[float, float]) -> tuple[float, float]:
    return (_MX - p[0], _MY - p[1])


# --- the blue/top half, measured off the minimap ----------------------------

_BLUE_BASE_CENTER = (0.0, 0.0)
_BARON_PIT = (4870.0, 10540.0)

# Top lane from the blue inhibitor turret, up the west edge, round the top-left
# corner and along the north edge to the red inhibitor turret. (Both ends lie
# inside the bases, which take precedence.)
_TOP_LANE_LINE = ((1200.0, 4300.0), (1200.0, 12300.0), (2500.0, 13700.0), (10500.0, 13700.0))
# Blue half of mid: from the blue inhibitor turret to the centre.
_MID_HALF_LINE = ((3600.0, 3600.0), _CENTER)
# Top half of the river: from its mouth in top lane, past baron, to the centre.
# Kept monotone along the river direction (y - x falls), see _river_u_at.
_RIVER_HALF_LINE = (
    (2050.0, 12550.0),
    (2700.0, 11900.0),
    (3150.0, 11450.0),
    (3400.0, 10850.0),
    (3650.0, 10250.0),
    (4150.0, 9750.0),
    (4800.0, 9300.0),
    (5500.0, 8950.0),
    (6300.0, 8250.0),
    _CENTER,
)


# --- derived geometry (both halves) ------------------------------------------

_Segment = tuple[float, float, float, float]  # ax, ay, bx, by


def _segments(line) -> tuple[_Segment, ...]:
    return tuple((a[0], a[1], b[0], b[1]) for a, b in zip(line, line[1:]))


def _mirrored(line):
    # Mirror point by point, keeping the order: a mirrored segment then runs in
    # the mirrored direction, which is what makes distances bit-identical.
    return tuple(_mirror(p) for p in line)


_LANE_SEGMENTS: dict[str, tuple[_Segment, ...]] = {
    "TOP": _segments(_TOP_LANE_LINE),
    "MID": _segments(_MID_HALF_LINE) + _segments(_mirrored(_MID_HALF_LINE)),
    "BOT": _segments(_mirrored(_TOP_LANE_LINE)),
}
_LANE_ZONE = {"TOP": TOP_LANE, "MID": MID_LANE, "BOT": BOT_LANE}
# Lanes that run along the map edge; their polylines walk clockwise round the
# map (blue base -> red base for top, red -> blue for bot), so "left" is out.
_EDGE_LANES = ("TOP", "BOT")
_RIVER_SEGMENTS = _segments(_RIVER_HALF_LINE) + _segments(_mirrored(_RIVER_HALF_LINE))
_BASES = ((_BLUE_BASE_CENTER, BLUE_BASE), (_mirror(_BLUE_BASE_CENTER), RED_BASE))
_PITS = (_BARON_PIT, _mirror(_BARON_PIT))

# The river and the mid diagonal in "diagonal" coordinates: v = y - x runs along
# the river (high v = top-left), u = x + y runs across it (high u = red side).
# Mirroring maps v -> 110 - v and u -> 29610 - u; the centre is (_V0, _U0).
_V0 = _MY / 2 - _MX / 2
_U0 = _MX / 2 + _MY / 2
_RIVER_VU = tuple(
    (y - x, x + y)
    for x, y in _RIVER_HALF_LINE + tuple(reversed(_mirrored(_RIVER_HALF_LINE)))[1:]
)  # v strictly falling, top-left end first


def _segment_distance(px: float, py: float, seg: _Segment) -> float:
    ax, ay, bx, by = seg
    dx, dy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    t = min(1.0, max(0.0, (wx * dx + wy * dy) / (dx * dx + dy * dy)))
    # w - t*d rather than p - (a + t*d): negating every input negates this
    # exactly, so a mirrored point gets the bit-identical distance.
    return math.hypot(wx - t * dx, wy - t * dy)


def _line_distance(px: float, py: float, segments) -> float:
    return min(_segment_distance(px, py, s) for s in segments)


def _toward_map_edge(px: float, py: float, segments) -> bool:
    """Left of a side lane's walking direction, i.e. between it and the map edge.

    Only the lane lies out there, so a champion pushed past the outer lane wall
    by detection or calibration slop must not read as jungle. (The half-planes
    reach into the corners too, but there the bases take precedence.)"""
    # The cross product is unchanged when both vectors are negated, so the
    # mirrored lane gives the bit-identical answer for the mirrored point.
    return any((bx - ax) * (py - ay) - (by - ay) * (px - ax) > 0 for ax, ay, bx, by in segments)


def _within(px: float, py: float, centre, radius: float) -> bool:
    dx, dy = px - centre[0], py - centre[1]
    return dx * dx + dy * dy < radius * radius


def _river_u_at(v: float) -> float:
    """The river centerline's u at diagonal position v (held flat past its ends)."""
    pts = _RIVER_VU
    if v >= pts[0][0]:
        return pts[0][1]
    for (v1, u1), (v2, u2) in zip(pts, pts[1:]):
        if v >= v2:
            return u1 + (v - v1) / (v2 - v1) * (u2 - u1)
    # Past the bottom-right end (or NaN, which fails every comparison).
    return pts[-1][1]


def _beyond(primary: float, tie_break: float) -> bool:
    # Exact ties (an integer point on a dividing line) are split by a second
    # quantity that the mirror also negates, so the two halves stay images.
    return primary > 0 or (primary == 0 and tie_break > 0)


def _top_side(x: float, y: float) -> bool:
    """Above the mid diagonal (the side of top lane)."""
    return _beyond((y - x) - _V0, _U0 - (x + y))


def _red_side(x: float, y: float) -> bool:
    """On the red base's side of the river."""
    v = y - x
    return _beyond((x + y) - _river_u_at(v), _V0 - v)


_JUNGLE = {
    (False, True): BLUE_TOP_JUNGLE,
    (False, False): BLUE_BOT_JUNGLE,
    (True, True): RED_TOP_JUNGLE,
    (True, False): RED_BOT_JUNGLE,
}


# --- public API ----------------------------------------------------------------


def lane_distance(world_xy, lane: str) -> float:
    """World-unit distance from a point to a lane's centerline (lane in LANES).

    Pure geometry: unlike zone_at it knows nothing of bases or of the strip
    between a side lane and the map edge (which zone_at counts as lane)."""
    try:
        segments = _LANE_SEGMENTS[lane]
    except KeyError:
        raise ValueError(f"unknown lane {lane!r}; expected one of {LANES}") from None
    return _line_distance(float(world_xy[0]), float(world_xy[1]), segments)


def zone_at(world_xy) -> str:
    """The zone id (one of ALL_ZONES) a world position lies in."""
    x, y = float(world_xy[0]), float(world_xy[1])
    for centre, zone in _BASES:
        if _within(x, y, centre, BASE_RADIUS):
            return zone
    for lane in LANES:
        # Lanes only come within a half-width of each other inside the bases.
        segments = _LANE_SEGMENTS[lane]
        if _line_distance(x, y, segments) < LANE_HALF_WIDTH or (
            lane in _EDGE_LANES and _toward_map_edge(x, y, segments)
        ):
            return _LANE_ZONE[lane]
    top = _top_side(x, y)
    if _line_distance(x, y, _RIVER_SEGMENTS) < RIVER_HALF_WIDTH or any(
        _within(x, y, pit, PIT_RADIUS) for pit in _PITS
    ):
        return TOP_RIVER if top else BOT_RIVER
    return _JUNGLE[(_red_side(x, y), top)]


_NEUTRAL_WORDS = {
    TOP_LANE: "top lane",
    MID_LANE: "mid lane",
    BOT_LANE: "bot lane",
    TOP_RIVER: "top river",
    BOT_RIVER: "bot river",
}
# Team-owned zones: (owning team, what it is).
_OWNED = {
    BLUE_BASE: ("ORDER", "base"),
    RED_BASE: ("CHAOS", "base"),
    BLUE_TOP_JUNGLE: ("ORDER", "top side jungle"),
    BLUE_BOT_JUNGLE: ("ORDER", "bot side jungle"),
    RED_TOP_JUNGLE: ("CHAOS", "top side jungle"),
    RED_BOT_JUNGLE: ("CHAOS", "bot side jungle"),
}
_COLOUR = {"ORDER": "blue", "CHAOS": "red"}


def spoken_zone(zone: str, my_team: str | None) -> str:
    """How a zone is said aloud, from the user's point of view.

    Jungles and bases are "our"/"enemy" relative to my_team ('ORDER'/'CHAOS');
    with the team unknown they fall back to the side's colour ("red base").
    No hyphens: TTS engines read "top-side" oddly."""
    if zone in _NEUTRAL_WORDS:
        return _NEUTRAL_WORDS[zone]
    if zone not in _OWNED:
        raise ValueError(f"unknown zone {zone!r}")
    owner, what = _OWNED[zone]
    if my_team in _COLOUR:
        whose = "our" if owner == my_team else "enemy"
    else:
        whose = _COLOUR[owner]
    return f"{whose} {what}"


def place_name(world_xy, my_team: str | None) -> str:
    """The spoken place for a world position, e.g. 'enemy top side jungle'."""
    return spoken_zone(zone_at(world_xy), my_team)

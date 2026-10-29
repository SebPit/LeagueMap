"""Tests for the map zones behind the voice callouts ("Jungler, bot river").

World coordinates are Summoner's Rift units: x in [-120, 14870], y in
[-120, 14980], north (top of the minimap) = high y. ORDER (blue) owns the
bottom-left base, CHAOS (red) the top-right one. The map is point-symmetric
about C = (7375, 7430), so mirror(x, y) = (14750 - x, 14860 - y) swaps the two
teams' halves and the top side with the bot side.

The landmark table is the ground truth the geometry was fitted to (checked by
eye against the minimap art and real in-game captures).
"""
import math

import pytest

from leaguemap.zones import (
    ALL_ZONES,
    BLUE_BASE,
    BLUE_BOT_JUNGLE,
    BLUE_TOP_JUNGLE,
    BOT_LANE,
    BOT_RIVER,
    LANE_HALF_WIDTH,
    LANES,
    MID_LANE,
    RED_BASE,
    RED_BOT_JUNGLE,
    RED_TOP_JUNGLE,
    TOP_LANE,
    TOP_RIVER,
    lane_distance,
    place_name,
    spoken_zone,
    zone_at,
)

CENTER = (7375.0, 7430.0)


def mirror(xy):
    """Point mirror about the map centre (written out independently of zones.py)."""
    return (14750 - xy[0], 14860 - xy[1])


# The zone a mirrored point must land in: blue <-> red, top side <-> bot side.
MIRRORED_ZONE = {
    TOP_LANE: BOT_LANE,
    BOT_LANE: TOP_LANE,
    MID_LANE: MID_LANE,
    TOP_RIVER: BOT_RIVER,
    BOT_RIVER: TOP_RIVER,
    BLUE_BASE: RED_BASE,
    RED_BASE: BLUE_BASE,
    BLUE_TOP_JUNGLE: RED_BOT_JUNGLE,
    RED_BOT_JUNGLE: BLUE_TOP_JUNGLE,
    BLUE_BOT_JUNGLE: RED_TOP_JUNGLE,
    RED_TOP_JUNGLE: BLUE_BOT_JUNGLE,
}

LANDMARKS = [
    # bases
    ((400, 450), BLUE_BASE, "blue fountain"),
    ((2500, 2500), BLUE_BASE, "blue nexus area"),
    ((14340, 14390), RED_BASE, "red fountain"),
    ((12300, 12400), RED_BASE, "red nexus area"),
    # top lane
    ((981, 10441), TOP_LANE, "blue top outer turret"),
    ((1512, 6699), TOP_LANE, "blue top inner turret"),
    ((4318, 13875), TOP_LANE, "red top outer turret"),
    ((7943, 13411), TOP_LANE, "red top inner turret"),
    ((1500, 13300), TOP_LANE, "top lane corner"),
    # bot lane
    ((10504, 1029), BOT_LANE, "blue bot outer turret"),
    ((6919, 1483), BOT_LANE, "blue bot inner turret"),
    ((13866, 4505), BOT_LANE, "red bot outer turret"),
    ((13327, 8226), BOT_LANE, "red bot inner turret"),
    ((13300, 1500), BOT_LANE, "bot lane corner"),
    # mid lane, including where the river crosses it
    ((5846, 6396), MID_LANE, "blue mid outer turret"),
    ((8955, 8510), MID_LANE, "red mid outer turret"),
    (CENTER, MID_LANE, "map centre (river crosses mid)"),
    # river, including the pits and the scuttle spots
    ((4950, 10400), TOP_RIVER, "baron pit"),
    ((4400, 9600), TOP_RIVER, "top scuttle"),
    ((9866, 4414), BOT_RIVER, "dragon pit"),
    ((10500, 5170), BOT_RIVER, "bot scuttle"),
    # jungle camps
    ((3821, 7901), BLUE_TOP_JUNGLE, "blue side blue buff"),
    ((2088, 8426), BLUE_TOP_JUNGLE, "blue side gromp (just outside top lane)"),
    ((3780, 6443), BLUE_TOP_JUNGLE, "blue side wolves"),
    ((7765, 4020), BLUE_BOT_JUNGLE, "blue side red buff"),
    ((6943, 5422), BLUE_BOT_JUNGLE, "blue side raptors"),
    ((8370, 2648), BLUE_BOT_JUNGLE, "blue side krugs"),
    ((7101, 10900), RED_TOP_JUNGLE, "red side red buff"),
    ((7852, 9471), RED_TOP_JUNGLE, "red side raptors"),
    ((6317, 12146), RED_TOP_JUNGLE, "red side krugs"),
    ((10984, 6960), RED_BOT_JUNGLE, "red side blue buff"),
    ((12703, 6444), RED_BOT_JUNGLE, "red side gromp"),
    ((11008, 8387), RED_BOT_JUNGLE, "red side wolves"),
]


@pytest.mark.parametrize("xy, zone, what", LANDMARKS, ids=[w for _, _, w in LANDMARKS])
def test_landmark_lies_in_its_zone(xy, zone, what):
    assert zone_at(xy) == zone


def test_all_zones_lists_the_eleven_distinct_ids():
    assert len(ALL_ZONES) == 11
    assert set(ALL_ZONES) == set(MIRRORED_ZONE)


def test_lanes_are_the_three_lane_names():
    assert LANES == ("TOP", "MID", "BOT")


def _map_grid(step):
    # Integer coordinates: mirroring them is exact in floating point, so this
    # checks the geometry is *exactly* symmetric, not just approximately.
    for x in range(-120, 14871, step):
        for y in range(-120, 14981, step):
            yield (x, y)


def test_zones_are_exactly_point_symmetric_about_the_map_centre():
    mismatches = [
        (xy, zone_at(xy), zone_at(mirror(xy)))
        for xy in _map_grid(73)
        if zone_at(mirror(xy)) != MIRRORED_ZONE[zone_at(xy)]
    ]
    assert mismatches == []


def test_every_zone_occurs_on_the_map():
    seen = {zone_at(xy) for xy in _map_grid(250)}
    assert seen == set(ALL_ZONES)


@pytest.mark.parametrize(
    "xy, zone",
    [
        ((100, 9000), TOP_LANE),  # between top lane's outer edge and the map border
        ((-300, 9000), TOP_LANE),  # a little off the map (calibration slop)
        ((6000, 14900), TOP_LANE),
        ((150, 14850), TOP_LANE),  # the dead top-left corner
        ((9000, -100), BOT_LANE),
        ((14700, 6000), BOT_LANE),
        ((14600, 50), BOT_LANE),  # the dead bot-right corner
    ],
)
def test_beyond_a_side_lane_towards_the_map_edge_is_that_lane(xy, zone):
    # Nothing but the lane lies between it and the map edge, so a detection
    # pushed past the outer lane wall must not be called "jungle".
    assert zone_at(xy) == zone


def test_zone_at_accepts_points_slightly_off_the_map():
    # Calibration slop can put a detection a little outside the world bounds.
    assert zone_at((-300.0, -300.0)) == BLUE_BASE
    assert zone_at((15000.0, 15100.0)) == RED_BASE
    assert zone_at((-300.0, 9000.0)) in ALL_ZONES


def test_zone_at_never_raises_on_a_nan_position():
    # A degenerate homography must not take the callout loop down.
    assert zone_at((float("nan"), float("nan"))) in ALL_ZONES
    assert zone_at((float("nan"), 7000.0)) in ALL_ZONES


# --- spoken_zone / place_name ------------------------------------------------

NEUTRAL_WORDS = {
    TOP_LANE: "top lane",
    MID_LANE: "mid lane",
    BOT_LANE: "bot lane",
    TOP_RIVER: "top river",
    BOT_RIVER: "bot river",
}


@pytest.mark.parametrize("zone, words", NEUTRAL_WORDS.items())
@pytest.mark.parametrize("my_team", ["ORDER", "CHAOS", None])
def test_lanes_and_river_are_named_the_same_for_every_team(zone, words, my_team):
    assert spoken_zone(zone, my_team) == words


def test_blue_side_user_owns_the_blue_zones():
    assert spoken_zone(BLUE_BASE, "ORDER") == "our base"
    assert spoken_zone(RED_BASE, "ORDER") == "enemy base"
    assert spoken_zone(BLUE_TOP_JUNGLE, "ORDER") == "our top side jungle"
    assert spoken_zone(BLUE_BOT_JUNGLE, "ORDER") == "our bot side jungle"
    assert spoken_zone(RED_TOP_JUNGLE, "ORDER") == "enemy top side jungle"
    assert spoken_zone(RED_BOT_JUNGLE, "ORDER") == "enemy bot side jungle"


def test_red_side_user_owns_the_red_zones():
    assert spoken_zone(BLUE_BASE, "CHAOS") == "enemy base"
    assert spoken_zone(RED_BASE, "CHAOS") == "our base"
    assert spoken_zone(BLUE_TOP_JUNGLE, "CHAOS") == "enemy top side jungle"
    assert spoken_zone(BLUE_BOT_JUNGLE, "CHAOS") == "enemy bot side jungle"
    assert spoken_zone(RED_TOP_JUNGLE, "CHAOS") == "our top side jungle"
    assert spoken_zone(RED_BOT_JUNGLE, "CHAOS") == "our bot side jungle"


@pytest.mark.parametrize("unknown", [None, "", "NEUTRAL"])
def test_unknown_team_names_the_side_by_colour(unknown):
    assert spoken_zone(BLUE_BASE, unknown) == "blue base"
    assert spoken_zone(RED_BASE, unknown) == "red base"
    assert spoken_zone(BLUE_TOP_JUNGLE, unknown) == "blue top side jungle"
    assert spoken_zone(BLUE_BOT_JUNGLE, unknown) == "blue bot side jungle"
    assert spoken_zone(RED_TOP_JUNGLE, unknown) == "red top side jungle"
    assert spoken_zone(RED_BOT_JUNGLE, unknown) == "red bot side jungle"


@pytest.mark.parametrize("my_team", ["ORDER", "CHAOS", None])
def test_spoken_names_have_no_hyphens(my_team):
    # TTS engines read "top-side" oddly; keep every phrase plain words.
    for zone in ALL_ZONES:
        words = spoken_zone(zone, my_team)
        assert words and "-" not in words


def test_spoken_zone_rejects_unknown_zone():
    with pytest.raises(ValueError):
        spoken_zone("NOWHERE", "ORDER")


@pytest.mark.parametrize("xy, zone, what", LANDMARKS, ids=[w for _, _, w in LANDMARKS])
@pytest.mark.parametrize("my_team", ["ORDER", "CHAOS", None])
def test_place_name_speaks_the_zone_at_the_point(xy, zone, what, my_team):
    assert place_name(xy, my_team) == spoken_zone(zone, my_team)


def test_place_name_examples_from_the_user_point_of_view():
    # Enemy jungler (red side) in his own top side jungle, seen by a blue user.
    assert place_name((7101, 10900), "ORDER") == "enemy top side jungle"
    # The same spot seen by a red user is their own jungle.
    assert place_name((7101, 10900), "CHAOS") == "our top side jungle"
    assert place_name((9866, 4414), "ORDER") == "bot river"


# --- lane_distance ------------------------------------------------------------


@pytest.mark.parametrize(
    "xy, lane",
    [
        ((1200, 8000), "TOP"),  # on the vertical stretch of top lane
        ((6000, 13700), "TOP"),  # on the horizontal stretch of top lane
        (mirror((1200, 8000)), "BOT"),
        (mirror((6000, 13700)), "BOT"),
        (CENTER, "MID"),  # the mirror-symmetric mid line must pass the centre
    ],
)
def test_lane_distance_is_zero_on_the_centerline(xy, lane):
    # Measured centerline points; the tolerance leaves room to retune the
    # geometry by a little without rewriting this test.
    assert lane_distance(xy, lane) < 60.0


def test_lane_distance_grows_moving_away_from_the_lane():
    # Step east from the top lane, into the blue jungle.
    ds = [lane_distance((1200 + dx, 8000), "TOP") for dx in (0, 300, 700, 1500, 4000)]
    assert ds == sorted(ds)
    assert ds[-1] > 3000
    # Step perpendicular off mid, towards the top side.
    off = [lane_distance((7375 - d / math.sqrt(2), 7430 + d / math.sqrt(2)), "MID") for d in (0, 500, 1000)]
    assert off[1] == pytest.approx(500, abs=60)
    assert off[2] == pytest.approx(1000, abs=60)


def test_lane_distance_matches_the_lane_zones():
    # Inside a lane zone the point is within the half-width of that lane.
    assert lane_distance((981, 10441), "TOP") < LANE_HALF_WIDTH
    assert lane_distance((981, 10441), "BOT") > LANE_HALF_WIDTH
    # The gromp sits just outside top lane.
    assert lane_distance((2088, 8426), "TOP") > LANE_HALF_WIDTH


def test_lane_distance_is_mirror_symmetric():
    for xy in [(1000, 9000), (3000, 12000), (5000, 6000), (8000, 2000)]:
        assert lane_distance(mirror(xy), "BOT") == lane_distance(xy, "TOP")
        assert lane_distance(mirror(xy), "MID") == lane_distance(xy, "MID")


def test_lane_distance_rejects_unknown_lane():
    with pytest.raises(ValueError):
        lane_distance((0, 0), "JUNGLE")

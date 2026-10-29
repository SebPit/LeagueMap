"""Tests for the callout rules engine: when an enemy's minimap appearance is
worth saying out loud during laning.

Scenario-driven: we play 8 Hz world states (0.125 s apart) into the engine the
way the StateManager produces them (a champion not seen this frame lingers as a
non-live last-known sighting) and inject fake zone functions, so the rules are
tested without the real map geometry.
"""
import os
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

from leaguemap.callouts import (
    LEAVE_LANE_DIST,
    MAX_FRAME_GAP_SECONDS,
    RETURN_LANE_DIST,
    ROLE_LANE,
    ROLE_WORDS,
    ROLES,
    Callout,
    CalloutEngine,
    CalloutSettings,
)
from leaguemap.gamestate import PlayerEntry, Roster
from leaguemap.state import Sighting, WorldState

DT = 0.125  # 8 Hz

ME = PlayerEntry("Ahri", "Ahri", "ORDER", "me", is_active=True, position="MIDDLE")
ALLY_JG = PlayerEntry("Vi", "Vi", "ORDER", "allyjg", position="JUNGLE")
JG = PlayerEntry("LeeSin", "Lee Sin", "CHAOS", "enemyjg", position="JUNGLE")
MID = PlayerEntry("Lux", "Lux", "CHAOS", "enemymid", position="MIDDLE")
TOP = PlayerEntry("Garen", "Garen", "CHAOS", "enemytop", position="TOP")
SUP = PlayerEntry("Thresh", "Thresh", "CHAOS", "enemysup", position="UTILITY")

EJG = "ENEMY:LeeSin"
EMID = "ENEMY:Lux"
ETOP = "ENEMY:Garen"
ESUP = "ENEMY:Thresh"

# Fake lane geometry: the distance from a lane is just the x coordinate, so
# IN_LANE / OUT_OF_LANE / BETWEEN read as what they mean.
IN_LANE = (100.0, 0.0)
BETWEEN = ((RETURN_LANE_DIST + LEAVE_LANE_DIST) / 2, 0.0)  # inside the hysteresis gap
OUT_OF_LANE = (LEAVE_LANE_DIST + 500.0, 0.0)
JUNGLE_XY = (5000.0, 9000.0)


def roster(*players, active_team="ORDER"):
    return Roster(players=(ME, ALLY_JG) + players, active_team=active_team)


class FakeZones:
    """Records what the engine asks the zone functions."""

    def __init__(self, place="enemy top side jungle", lane_distance=None):
        self.place = place
        self.place_calls = []
        self.lane_calls = []
        self._lane_distance = lane_distance or (lambda xy, lane: xy[0])

    def place_name(self, xy, my_team):
        self.place_calls.append((xy, my_team))
        return self.place

    def lane_distance(self, xy, lane):
        self.lane_calls.append((xy, lane))
        return self._lane_distance(xy, lane)


def make_engine(settings=None, zones=None, **kw):
    zones = zones or FakeZones()
    if kw:
        settings = replace(settings or CalloutSettings(), **kw)
    engine = CalloutEngine(settings, place_name=zones.place_name, lane_distance=zones.lane_distance)
    return engine, zones


class Feed:
    """Drives an engine with 8 Hz world states, mimicking the StateManager's
    fog of war: a champion missing from `live` lingers as a non-live sighting."""

    def __init__(self, engine, t=0.0):
        self.engine = engine
        self.t = t
        self.last: dict[str, Sighting] = {}

    def frame(self, live=None, conf=None) -> list[Callout]:
        live = live or {}
        conf = conf or {}
        for k, s in list(self.last.items()):
            if k not in live:
                self.last[k] = replace(s, is_live=False, age_seconds=self.t - s.last_seen_gametime)
        for k, xy in live.items():
            team, champ = k.split(":")
            self.last[k] = Sighting(
                champion_key=champ, team=team, world_xy=xy, minimap_px=(0.0, 0.0),
                confidence=conf.get(k, 0.9), last_seen_gametime=self.t, age_seconds=0.0,
                is_live=True,
            )
        out = self.engine.update(WorldState(game_time=self.t, sightings=dict(self.last)))
        self.t += DT
        return out

    def run(self, seconds, live=None) -> list[Callout]:
        out = []
        for _ in range(round(seconds / DT)):
            out += self.frame(live)
        return out

    def pause(self, seconds):
        """No world states at all (capture paused, e.g. the user alt-tabbed)."""
        self.t += seconds


def jungle_engine(**kw):
    engine, zones = make_engine(**kw)
    engine.set_roster(roster(JG, MID))
    return engine, zones, Feed(engine)


def mid_engine(**kw):
    engine, zones = make_engine(roles=frozenset({"MIDDLE"}), **kw)
    zones.place = "bot river"
    engine.set_roster(roster(JG, MID))
    return engine, zones, Feed(engine)


# --- constants / settings ---------------------------------------------------------


def test_public_constants():
    assert ROLES == ("JUNGLE", "MIDDLE", "TOP", "BOTTOM", "UTILITY")
    assert ROLE_WORDS == {
        "JUNGLE": "Jungler", "MIDDLE": "Mid laner", "TOP": "Top laner",
        "BOTTOM": "Bot laner", "UTILITY": "Support",
    }
    assert ROLE_LANE == {"TOP": "TOP", "MIDDLE": "MID", "BOTTOM": "BOT", "UTILITY": "BOT"}
    assert RETURN_LANE_DIST < LEAVE_LANE_DIST  # hysteresis gap
    assert MAX_FRAME_GAP_SECONDS == 1.0


def test_default_settings_announce_only_the_jungler():
    s = CalloutSettings()
    assert s.roles == frozenset({"JUNGLE"})
    assert s.hidden_seconds == 12.0
    assert s.cutoff_minutes == 15.0
    assert s.confirm_frames == 2


def test_settings_roles_accept_any_iterable():
    # The config file stores roles as a JSON list.
    s = CalloutSettings(roles=["JUNGLE", "MIDDLE"])
    assert s.roles == frozenset({"JUNGLE", "MIDDLE"})
    hash(s)  # still a hashable value type


# --- jungler: first sighting / confirmation -----------------------------------------


def test_first_sighting_is_announced_once_on_the_second_live_frame():
    _, _, feed = jungle_engine()
    assert feed.frame({EJG: JUNGLE_XY}) == []  # one frame is not enough
    out = feed.frame({EJG: JUNGLE_XY})
    assert out == [Callout(role="JUNGLE", text="Jungler, enemy top side jungle", game_time=DT)]


def test_single_frame_blip_is_ignored():
    _, _, feed = jungle_engine()
    out = feed.frame({EJG: JUNGLE_XY})
    out += feed.run(5.0)
    assert out == []


def test_single_frame_blip_does_not_count_as_seen():
    # A misdetection blip in the middle of a long absence must not shorten the
    # measured off-map time.
    _, _, feed = jungle_engine()
    assert len(feed.run(1.0, {EJG: JUNGLE_XY})) == 1
    feed.run(8.0)
    assert feed.frame({EJG: JUNGLE_XY}) == []  # blip, 8 s after last seen
    feed.run(5.0)  # 13+ s since the last *confirmed* sighting
    assert len(feed.run(1.0, {EJG: JUNGLE_XY})) == 1


def test_long_visibility_is_announced_only_once():
    _, _, feed = jungle_engine()
    out = feed.run(60.0, {EJG: JUNGLE_XY})
    assert len(out) == 1


def test_position_changes_while_visible_do_not_repeat():
    # Walking river -> lane while staying on the minimap is one appearance.
    _, zones, feed = jungle_engine()
    out = feed.run(2.0, {EJG: JUNGLE_XY})
    out += feed.run(2.0, {EJG: (7000.0, 7000.0)})
    out += feed.run(2.0, {EJG: IN_LANE})
    assert len(out) == 1


def test_reappearance_after_11s_off_map_is_silent():
    _, _, feed = jungle_engine()
    assert len(feed.run(2.0, {EJG: JUNGLE_XY})) == 1
    feed.run(11.0)
    assert feed.run(3.0, {EJG: JUNGLE_XY}) == []


def test_reappearance_after_12s_off_map_is_announced_once():
    _, _, feed = jungle_engine()
    assert len(feed.run(2.0, {EJG: JUNGLE_XY})) == 1
    feed.run(12.0)
    out = feed.run(3.0, {EJG: JUNGLE_XY})
    assert len(out) == 1
    assert out[0].text == "Jungler, enemy top side jungle"


def test_off_map_exactly_hidden_seconds_counts():
    _, _, feed = jungle_engine()
    feed.run(2.0, {EJG: JUNGLE_XY})  # last seen at 1.875
    feed.run(12.0 - DT)              # back at 13.875: exactly 12 s later
    assert len(feed.run(1.0, {EJG: JUNGLE_XY})) == 1


def test_hidden_seconds_setting_is_respected():
    _, _, feed = jungle_engine(hidden_seconds=5.0)
    assert len(feed.run(2.0, {EJG: JUNGLE_XY})) == 1
    feed.run(5.0)
    assert len(feed.run(1.0, {EJG: JUNGLE_XY})) == 1


def test_one_missed_frame_while_visible_does_not_repeat():
    _, _, feed = jungle_engine()
    out = feed.run(5.0, {EJG: JUNGLE_XY})
    out += feed.frame({})  # detector missed him once
    out += feed.run(5.0, {EJG: JUNGLE_XY})
    assert len(out) == 1


def test_frames_further_apart_than_max_gap_do_not_confirm():
    _, _, feed = jungle_engine()
    assert feed.frame({EJG: JUNGLE_XY}) == []
    feed.pause(MAX_FRAME_GAP_SECONDS + 1.0)  # capture paused
    assert feed.frame({EJG: JUNGLE_XY}) == []  # not consecutive -> streak restarts
    feed.run(3.0)
    # ...and a fresh pair of consecutive frames does confirm.
    feed.pause(5.0)
    assert feed.frame({EJG: JUNGLE_XY}) == []
    assert len(feed.frame({EJG: JUNGLE_XY})) == 1


def test_low_update_rate_still_confirms():
    # The worker can run at 2 Hz (0.5 s apart): still consecutive frames.
    engine, _, _ = jungle_engine()

    def ws(t):
        s = Sighting("LeeSin", "ENEMY", JUNGLE_XY, (0.0, 0.0), 0.9, t, 0.0, True)
        return WorldState(t, {EJG: s})

    assert engine.update(ws(10.0)) == []
    assert len(engine.update(ws(10.5))) == 1


# --- cutoff -----------------------------------------------------------------


def test_silent_after_cutoff():
    engine, _ = make_engine()
    engine.set_roster(roster(JG))
    feed = Feed(engine, t=15 * 60 + 1.0)
    assert feed.run(5.0, {EJG: JUNGLE_XY}) == []


def test_announced_just_before_cutoff():
    engine, _ = make_engine()
    engine.set_roster(roster(JG))
    feed = Feed(engine, t=15 * 60 - 2.0)
    assert len(feed.run(1.0, {EJG: JUNGLE_XY})) == 1


def test_custom_cutoff_minutes():
    engine, _ = make_engine(cutoff_minutes=10.0)
    engine.set_roster(roster(JG))
    feed = Feed(engine, t=10 * 60 + 1.0)
    assert feed.run(2.0, {EJG: JUNGLE_XY}) == []


def test_cutoff_zero_never_stops():
    engine, _ = make_engine(cutoff_minutes=0.0)
    engine.set_roster(roster(JG))
    feed = Feed(engine, t=40 * 60.0)
    assert len(feed.run(2.0, {EJG: JUNGLE_XY})) == 1


def test_state_keeps_updating_after_cutoff():
    # The appearance that happened during the quiet period is consumed: lifting
    # the cutoff later must not suddenly announce a jungler who's been visible.
    engine, _ = make_engine()
    engine.set_roster(roster(JG))
    feed = Feed(engine, t=15 * 60 + 10.0)
    assert feed.run(2.0, {EJG: JUNGLE_XY}) == []
    engine.set_settings(replace(engine.settings, cutoff_minutes=0.0))
    assert feed.run(2.0, {EJG: JUNGLE_XY}) == []


# --- who is announced ---------------------------------------------------------


def test_ally_jungler_is_never_announced():
    _, _, feed = jungle_engine()
    # His own key, and a ring-colour misread of him as an enemy: neither is an
    # enemy *player*'s key.
    assert feed.run(5.0, {"ALLY:Vi": JUNGLE_XY, "ENEMY:Vi": JUNGLE_XY}) == []


def test_jungle_role_disabled_is_silent():
    _, _, feed = jungle_engine(roles=frozenset())
    assert feed.run(5.0, {EJG: JUNGLE_XY}) == []


def test_nothing_without_a_known_team():
    # Without active_team nobody is labelled ENEMY, so nobody is tracked.
    engine, _ = make_engine()
    engine.set_roster(roster(JG, active_team=None))
    assert Feed(engine).run(5.0, {EJG: JUNGLE_XY, "CHAOS:LeeSin": JUNGLE_XY}) == []


def test_update_before_set_roster_returns_nothing():
    engine, _ = make_engine()
    assert Feed(engine).run(2.0, {EJG: JUNGLE_XY}) == []


def test_place_name_gets_position_and_my_team():
    engine, zones = make_engine()
    engine.set_roster(roster(JG, active_team="CHAOS"))
    # active_team CHAOS: the ORDER players are now the enemies.
    feed = Feed(engine)
    out = feed.run(1.0, {"ENEMY:Vi": (1234.0, 5678.0)})
    assert len(out) == 1
    assert zones.place_calls == [((1234.0, 5678.0), "CHAOS")]


def at_x(xy, my_team):
    return f"at {xy[0]:.0f}"


def test_text_uses_the_triggering_frames_position():
    zones = FakeZones()
    zones.place_name = at_x
    engine, _ = make_engine(zones=zones)
    engine.set_roster(roster(JG))
    feed = Feed(engine)
    assert feed.frame({EJG: (1.0, 0.0)}) == []
    assert feed.frame({EJG: (2.0, 0.0)})[0].text == "Jungler, at 2"


@pytest.mark.parametrize("order", [(MID, JG), (JG, MID)])
def test_simultaneous_callouts_put_the_jungler_first(order):
    engine, zones = make_engine(roles=frozenset(ROLES))
    engine.set_roster(roster(*order))
    out = Feed(engine).run(1.0, {EMID: OUT_OF_LANE, EJG: JUNGLE_XY})
    assert [c.role for c in out] == ["JUNGLE", "MIDDLE"]


def test_role_known_only_from_a_later_roster():
    # The API's position can arrive late (or be filled in by the Smite
    # fallback): the role follows the latest roster.
    engine, _ = make_engine()
    engine.set_roster(roster(replace(JG, position="")))
    feed = Feed(engine)
    assert feed.run(1.0, {EJG: JUNGLE_XY}) == []
    feed.run(12.0)
    engine.set_roster(roster(JG))
    assert len(feed.run(1.0, {EJG: JUNGLE_XY})) == 1


def test_role_kept_if_a_later_roster_lacks_it():
    engine, _ = make_engine()
    engine.set_roster(roster(JG))
    engine.set_roster(roster(replace(JG, position="")))
    assert len(Feed(engine).run(1.0, {EJG: JUNGLE_XY})) == 1


# --- laners -------------------------------------------------------------------


def test_mid_laner_in_lane_is_silent():
    _, _, feed = mid_engine()
    assert feed.run(30.0, {EMID: IN_LANE}) == []


def test_mid_laner_leaving_lane_is_announced_once_per_trip():
    _, _, feed = mid_engine()
    feed.run(5.0, {EMID: IN_LANE})
    out = feed.run(2.0, {EMID: OUT_OF_LANE})
    assert out == [Callout(role="MIDDLE", text="Mid laner, bot river", game_time=5.0 + DT)]
    assert feed.run(20.0, {EMID: OUT_OF_LANE}) == []  # stays out: nothing more


def test_mid_laner_first_seen_out_of_lane_is_announced():
    _, _, feed = mid_engine()
    assert len(feed.run(2.0, {EMID: OUT_OF_LANE})) == 1


def test_mid_laner_rearms_after_returning_to_lane():
    _, _, feed = mid_engine()
    assert len(feed.run(2.0, {EMID: OUT_OF_LANE})) == 1
    feed.run(30.0, {EMID: IN_LANE})
    assert len(feed.run(2.0, {EMID: OUT_OF_LANE})) == 1


def test_mid_laner_second_trip_after_rearming_is_announced_at_once():
    # Back in lane for only a few seconds, then off again: a new trip, said as
    # soon as it's confirmed (no waiting out the first call).
    _, _, feed = mid_engine()
    assert len(feed.run(2.0, {EMID: OUT_OF_LANE})) == 1  # called at t=0.125
    feed.run(5.0, {EMID: IN_LANE})                        # re-armed, t=2..6.875
    out = feed.run(5.0, {EMID: OUT_OF_LANE})
    assert out == [Callout(role="MIDDLE", text="Mid laner, bot river", game_time=7.0 + DT)]


def test_mid_laner_short_trips_in_quick_succession_are_each_announced():
    _, _, feed = mid_engine()
    feed.run(2.0, {EMID: IN_LANE})
    out = []
    for _ in range(4):  # 4 trips of 1 s within 12 s
        out += feed.run(1.0, {EMID: OUT_OF_LANE})
        out += feed.run(2.0, {EMID: IN_LANE})
    assert [c.game_time for c in out] == pytest.approx([2.0 + DT + 3.0 * i for i in range(4)])


def test_hysteresis_gap_does_not_rearm():
    _, _, feed = mid_engine()
    assert len(feed.run(2.0, {EMID: OUT_OF_LANE})) == 1
    feed.run(30.0, {EMID: BETWEEN})  # near, but not back in lane
    assert feed.run(2.0, {EMID: OUT_OF_LANE}) == []


def test_mid_laner_hovering_at_the_lane_edge_does_not_flap():
    # Standing about the leave distance, he keeps crossing it: one trip, one
    # line, until he's seen properly back in lane.
    _, _, feed = mid_engine()
    feed.run(2.0, {EMID: IN_LANE})
    out = []
    for _ in range(10):
        out += feed.run(1.0, {EMID: OUT_OF_LANE})
        out += feed.run(1.0, {EMID: BETWEEN})
    assert len(out) == 1


def test_one_mislocated_frame_does_not_count_as_leaving_lane():
    # He stays visible, but one frame puts his icon out of lane (e.g. another
    # champion's icon misread as his): the leave must hold for confirm_frames.
    _, _, feed = mid_engine()
    out = feed.run(2.0, {EMID: IN_LANE})
    out += feed.frame({EMID: OUT_OF_LANE})
    out += feed.run(2.0, {EMID: IN_LANE})
    assert out == []


def test_one_mislocated_frame_in_lane_does_not_rearm():
    _, _, feed = mid_engine()
    assert len(feed.run(2.0, {EMID: OUT_OF_LANE})) == 1
    feed.run(30.0, {EMID: OUT_OF_LANE})
    feed.frame({EMID: IN_LANE})
    assert feed.run(2.0, {EMID: OUT_OF_LANE}) == []


def test_laners_are_measured_against_their_own_lane():
    # Only the bot lane is "in lane" here: the support (bot) stays silent, the
    # top laner is out of his lane.
    def only_bot_is_lane(xy, lane):
        return 0.0 if lane == "BOT" else 5000.0

    zones = FakeZones(place="bot lane", lane_distance=only_bot_is_lane)
    engine, _ = make_engine(roles=frozenset({"TOP", "UTILITY"}), zones=zones)
    engine.set_roster(roster(TOP, SUP))
    out = Feed(engine).run(2.0, {ETOP: (0.0, 0.0), ESUP: (0.0, 0.0)})
    assert out == [Callout(role="TOP", text="Top laner, bot lane", game_time=DT)]
    assert {lane for _, lane in zones.lane_calls} == {"TOP", "BOT"}


def test_jungler_is_not_judged_by_lane_distance():
    engine, zones = make_engine(roles=frozenset(ROLES))
    engine.set_roster(roster(JG))
    Feed(engine).run(5.0, {EJG: JUNGLE_XY})
    assert zones.lane_calls == []


# --- mid-game changes -----------------------------------------------------------


VIEGO = PlayerEntry("Viego", "Viego", "CHAOS", "enemyjg", position="JUNGLE")


def test_viego_possession_while_visible_is_not_a_new_appearance():
    engine, _ = make_engine()
    engine.set_roster(roster(VIEGO))
    feed = Feed(engine)
    assert len(feed.run(2.0, {"ENEMY:Viego": JUNGLE_XY})) == 1
    engine.set_roster(roster(replace(VIEGO, champion_key="Ahri", display_name="Ahri")))
    assert feed.run(5.0, {"ENEMY:Ahri": JUNGLE_XY}) == []


def test_viego_hidden_time_carries_across_the_possession():
    engine, _ = make_engine()
    engine.set_roster(roster(VIEGO))
    feed = Feed(engine)
    assert len(feed.run(2.0, {"ENEMY:Viego": JUNGLE_XY})) == 1
    feed.run(5.0)
    engine.set_roster(roster(replace(VIEGO, champion_key="Ahri")))
    assert feed.run(2.0, {"ENEMY:Ahri": JUNGLE_XY}) == []  # only 5 s off the map
    feed.run(12.0)
    engine.set_roster(roster(VIEGO))  # possession over: back to his own key
    out = feed.run(2.0, {"ENEMY:Viego": JUNGLE_XY})
    assert [c.text for c in out] == ["Jungler, enemy top side jungle"]


def test_old_viego_key_still_identifies_him():
    # The roster can lag the minimap: the icon may change before the API does.
    engine, _ = make_engine()
    engine.set_roster(roster(VIEGO))
    engine.set_roster(roster(replace(VIEGO, champion_key="Ahri")))
    assert len(Feed(engine).run(1.0, {"ENEMY:Viego": JUNGLE_XY})) == 1


def test_key_now_held_by_another_player_is_not_his():
    engine, _ = make_engine()
    engine.set_roster(roster(replace(VIEGO, champion_key="Ahri"), MID))
    # Later the jungler is Viego again and Ahri belongs to someone else.
    engine.set_roster(roster(VIEGO, replace(MID, champion_key="Ahri")))
    assert Feed(engine).run(2.0, {"ENEMY:Ahri": JUNGLE_XY}) == []


def test_highest_confidence_live_key_gives_the_position():
    zones = FakeZones()
    zones.place_name = at_x
    engine, _ = make_engine(zones=zones)
    engine.set_roster(roster(VIEGO))
    engine.set_roster(roster(replace(VIEGO, champion_key="Ahri")))
    feed = Feed(engine)
    live = {"ENEMY:Viego": (1.0, 0.0), "ENEMY:Ahri": (2.0, 0.0)}
    feed.frame(live, conf={"ENEMY:Viego": 0.4, "ENEMY:Ahri": 0.8})
    out = feed.frame(live, conf={"ENEMY:Viego": 0.4, "ENEMY:Ahri": 0.8})
    assert [c.text for c in out] == ["Jungler, at 2"]


def test_identity_falls_back_to_position_without_summoner_name():
    nameless = replace(VIEGO, summoner_name="")
    engine, _ = make_engine()
    engine.set_roster(roster(nameless))
    feed = Feed(engine)
    assert len(feed.run(2.0, {"ENEMY:Viego": JUNGLE_XY})) == 1
    engine.set_roster(roster(replace(nameless, champion_key="Ahri")))
    assert feed.run(2.0, {"ENEMY:Ahri": JUNGLE_XY}) == []


def test_repeating_the_same_roster_keeps_state():
    engine, _, feed = jungle_engine()
    assert len(feed.run(2.0, {EJG: JUNGLE_XY})) == 1
    engine.set_roster(roster(JG, MID))
    engine.set_roster(roster(replace(JG, is_dead=True), MID))  # roster churn
    assert feed.run(2.0, {EJG: JUNGLE_XY}) == []


def test_reset_makes_the_next_sighting_count_as_first():
    engine, _, feed = jungle_engine()
    assert len(feed.run(2.0, {EJG: JUNGLE_XY})) == 1
    feed.run(1.0)
    engine.reset()
    assert feed.run(2.0, {EJG: JUNGLE_XY}) == []  # no roster: next game not started
    engine.set_roster(roster(JG, MID))
    assert len(feed.run(2.0, {EJG: JUNGLE_XY})) == 1


def test_set_settings_mid_game_keeps_state():
    engine, _, feed = jungle_engine()
    assert len(feed.run(2.0, {EJG: JUNGLE_XY})) == 1
    engine.set_settings(CalloutSettings(roles=frozenset({"JUNGLE", "MIDDLE"}), hidden_seconds=20.0))
    assert engine.settings.hidden_seconds == 20.0
    assert feed.run(2.0, {EJG: JUNGLE_XY}) == []  # same appearance
    feed.run(15.0)
    assert feed.run(2.0, {EJG: JUNGLE_XY}) == []  # 15 s < the new 20 s


def test_enabling_a_role_mid_game_uses_history_from_while_it_was_off():
    engine, _, feed = jungle_engine(roles=frozenset())
    assert feed.run(2.0, {EJG: JUNGLE_XY}) == []
    feed.run(3.0)
    engine.set_settings(replace(engine.settings, roles=frozenset({"JUNGLE"})))
    assert feed.run(2.0, {EJG: JUNGLE_XY}) == []  # only 3 s off the map
    feed.run(12.0)
    assert len(feed.run(2.0, {EJG: JUNGLE_XY})) == 1


def test_confirm_frames_setting():
    _, _, feed = jungle_engine(confirm_frames=3)
    assert feed.frame({EJG: JUNGLE_XY}) == []
    assert feed.frame({EJG: JUNGLE_XY}) == []
    assert len(feed.frame({EJG: JUNGLE_XY})) == 1


# --- zone defaults are resolved lazily ------------------------------------------


def test_module_import_does_not_need_zones():
    # zones may be unimportable (or not yet written); only the defaults need it.
    code = (
        "import sys; sys.modules['leaguemap.zones'] = None\n"
        "import leaguemap.callouts as c\n"
        "c.CalloutEngine(place_name=lambda xy, t: 'x', lane_distance=lambda xy, lane: 0.0)\n"
    )
    src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src)}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_defaults_come_from_the_zones_module(monkeypatch):
    fake = types.ModuleType("leaguemap.zones")
    fake.place_name = lambda xy, my_team: "our base"
    fake.lane_distance = lambda xy, lane: 0.0
    monkeypatch.setitem(sys.modules, "leaguemap.zones", fake)
    engine = CalloutEngine()
    engine.set_roster(roster(JG))
    assert [c.text for c in Feed(engine).run(1.0, {EJG: JUNGLE_XY})] == ["Jungler, our base"]

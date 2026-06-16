"""Tests for the State Manager: fog-of-war last-known-position tracking.

Identity is the *player* (team + champion), keyed as "TEAM:champion", so the same
champion on both teams (blind-pick mirrors) is tracked as two separate units.
"""
import pytest

from leaguemap.state import MIN_TRACK_KEEP, TRACK_WINDOW_SEC, Detection, StateManager


def det(key, team="ENEMY", xy=(1000.0, 2000.0), px=(10.0, 20.0), conf=0.9):
    return Detection(champion_key=key, team=team, world_xy=xy, minimap_px=px, confidence=conf)


def test_detection_creates_live_sighting_with_zero_age():
    sm = StateManager()
    ws = sm.update([det("Ahri", xy=(500.0, 600.0))], game_time=100.0)
    s = ws.sightings["ENEMY:Ahri"]
    assert s.is_live is True
    assert s.age_seconds == 0.0
    assert s.last_seen_gametime == 100.0
    assert s.world_xy == (500.0, 600.0)


def test_unseen_champion_persists_as_last_known_with_growing_age():
    sm = StateManager()
    sm.update([det("Ahri", xy=(500.0, 600.0))], game_time=100.0)
    ws = sm.update([], game_time=112.0)  # Ahri no longer visible
    s = ws.sightings["ENEMY:Ahri"]
    assert s.is_live is False
    assert s.age_seconds == pytest.approx(12.0)
    assert s.world_xy == (500.0, 600.0)  # retains last-known position


def test_redetection_refreshes_position_and_resets_age():
    sm = StateManager()
    sm.update([det("Ahri", xy=(500.0, 600.0))], game_time=100.0)
    sm.update([], game_time=110.0)
    ws = sm.update([det("Ahri", xy=(800.0, 900.0))], game_time=120.0)
    s = ws.sightings["ENEMY:Ahri"]
    assert s.is_live is True
    assert s.age_seconds == 0.0
    assert s.world_xy == (800.0, 900.0)


def test_mirror_champions_tracked_as_separate_units():
    sm = StateManager()
    ws = sm.update(
        [det("Lux", team="ENEMY", xy=(100.0, 100.0)), det("Lux", team="ALLY", xy=(900.0, 900.0))],
        game_time=50.0,
    )
    assert ws.sightings["ENEMY:Lux"].world_xy == (100.0, 100.0)
    assert ws.sightings["ALLY:Lux"].world_xy == (900.0, 900.0)


def test_dead_unit_is_removed_and_forgotten():
    sm = StateManager()
    sm.update([det("Ahri", xy=(500.0, 600.0))], game_time=100.0)
    ws = sm.update([], game_time=110.0, dead_keys={"ENEMY:Ahri"})
    assert "ENEMY:Ahri" not in ws.sightings
    ws2 = sm.update([], game_time=115.0)
    assert "ENEMY:Ahri" not in ws2.sightings


def test_tracked_filters_to_selected_units():
    sm = StateManager()
    ws = sm.update([det("Ahri"), det("Darius"), det("Lux")], game_time=50.0)
    assert set(ws.tracked({"ENEMY:Ahri", "ENEMY:Lux"}).keys()) == {"ENEMY:Ahri", "ENEMY:Lux"}


def test_active_within_excludes_expired_sightings():
    sm = StateManager()
    sm.update([det("Ahri")], game_time=100.0)
    ws = sm.update([], game_time=140.0)  # age 40s
    assert "ENEMY:Ahri" not in ws.active_within(30.0)
    assert "ENEMY:Ahri" in ws.active_within(60.0)


# --- last-known direction: a player's previous position, for the "where were
# they heading" arrow drawn on missing champions ------------------------------


def test_first_sighting_has_no_previous_position():
    sm = StateManager()
    ws = sm.update([det("Ahri", xy=(500.0, 600.0))], game_time=100.0)
    # Only one frame seen -> no prior position -> caller must draw no arrow.
    assert ws.sightings["ENEMY:Ahri"].prev_world_xy is None


def test_second_sighting_records_the_prior_position():
    sm = StateManager()
    sm.update([det("Ahri", xy=(500.0, 600.0))], game_time=100.0)
    ws = sm.update([det("Ahri", xy=(800.0, 900.0))], game_time=101.0)
    s = ws.sightings["ENEMY:Ahri"]
    assert s.world_xy == (800.0, 900.0)
    assert s.prev_world_xy == (500.0, 600.0)  # where it was the frame before


def test_missing_player_freezes_its_last_heading():
    sm = StateManager()
    sm.update([det("Ahri", xy=(500.0, 600.0))], game_time=100.0)
    sm.update([det("Ahri", xy=(800.0, 900.0))], game_time=101.0)
    ws = sm.update([], game_time=110.0)  # Ahri vanishes
    s = ws.sightings["ENEMY:Ahri"]
    assert s.is_live is False
    assert s.world_xy == (800.0, 900.0)        # last-known position, frozen
    assert s.prev_world_xy == (500.0, 600.0)   # ...and the heading, frozen too


def test_single_frame_player_when_missing_has_no_previous_position():
    sm = StateManager()
    sm.update([det("Ahri", xy=(500.0, 600.0))], game_time=100.0)
    ws = sm.update([], game_time=110.0)  # vanishes after a single sighting
    # Seen only once -> no direction can be inferred -> no arrow.
    assert ws.sightings["ENEMY:Ahri"].prev_world_xy is None


def test_redetection_after_a_gap_uses_the_last_known_as_previous():
    sm = StateManager()
    sm.update([det("Ahri", xy=(500.0, 600.0))], game_time=100.0)
    sm.update([], game_time=105.0)  # missing for a while
    sm.update([], game_time=110.0)
    ws = sm.update([det("Ahri", xy=(800.0, 900.0))], game_time=115.0)
    # The two most recent *known* positions define the heading.
    assert ws.sightings["ENEMY:Ahri"].prev_world_xy == (500.0, 600.0)


# --- recent position track: time-stamped history for the smoothed heading -----
# Stored in TIME, so the number of frames it spans follows the update frequency.


def test_track_records_timestamped_recent_positions():
    sm = StateManager()
    sm.update([det("Ahri", xy=(100.0, 100.0))], game_time=10.0)
    ws = sm.update([det("Ahri", xy=(140.0, 100.0))], game_time=10.125)
    tr = ws.sightings["ENEMY:Ahri"].track
    assert tr[-1] == (10.125, 140.0, 100.0)
    assert tr[-2] == (10.0, 100.0, 100.0)


def test_track_is_frozen_while_missing():
    sm = StateManager()
    sm.update([det("Ahri", xy=(100.0, 100.0))], game_time=10.0)
    sm.update([det("Ahri", xy=(140.0, 100.0))], game_time=10.125)
    ws = sm.update([], game_time=12.0)  # vanishes -> track must not grow or shift
    tr = ws.sightings["ENEMY:Ahri"].track
    assert len(tr) == 2
    assert tr[-1] == (10.125, 140.0, 100.0)


def test_track_trims_to_the_time_window_when_frames_are_dense():
    sm = StateManager()
    t = 100.0
    for k in range(40):  # 5 s of 8 Hz frames
        sm.update([det("Ahri", xy=(100.0 + k, 100.0))], game_time=t)
        t += 0.125
    tr = sm.update([det("Ahri", xy=(200.0, 100.0))], game_time=t).sightings["ENEMY:Ahri"].track
    assert tr[-1][0] - tr[0][0] <= TRACK_WINDOW_SEC + 1e-9  # bounded by the time window
    assert len(tr) >= MIN_TRACK_KEEP


def test_track_keeps_minimum_samples_even_when_frames_are_sparse():
    # Low frequency: 1 s between frames, wider than the window. We must still keep
    # enough samples for the smoothed fit (the count follows from the frequency).
    sm = StateManager()
    t = 0.0
    for k in range(6):
        sm.update([det("Ahri", xy=(float(k), 0.0))], game_time=t)
        t += 1.0
    tr = sm.update([det("Ahri", xy=(99.0, 0.0))], game_time=t).sightings["ENEMY:Ahri"].track
    assert len(tr) >= MIN_TRACK_KEEP


def test_dead_unit_track_is_forgotten_and_restarts_fresh():
    sm = StateManager()
    sm.update([det("Ahri", xy=(1.0, 1.0))], game_time=10.0)
    sm.update([det("Ahri", xy=(2.0, 2.0))], game_time=10.125)
    sm.update([], game_time=11.0, dead_keys={"ENEMY:Ahri"})
    ws = sm.update([det("Ahri", xy=(5.0, 5.0))], game_time=20.0)  # respawned elsewhere
    assert ws.sightings["ENEMY:Ahri"].track == ((20.0, 5.0, 5.0),)  # no stale pre-death points

"""Tests for the State Manager: fog-of-war last-known-position tracking.

Identity is the *player* (team + champion), keyed as "TEAM:champion", so the same
champion on both teams (blind-pick mirrors) is tracked as two separate units.
"""
import pytest

from leaguemap.state import Detection, StateManager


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

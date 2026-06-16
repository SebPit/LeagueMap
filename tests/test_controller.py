"""Tests for the Controller — the per-tick orchestration.

Each tick: read the 2999 clock+roster; on a new game build the engine (live
capture + detector + geometry) and default the tracked set to the enemies; then
step the engine and push the WorldState out. Dependencies are injected so the
loop is fully testable without Qt, a live game, or a real screen.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from leaguemap.calibration import MinimapGeometry
from leaguemap.capture import ImageCaptureSource
from leaguemap.controller import Controller
from leaguemap.detector import RawDetection
from leaguemap.gamestate import parse_roster

CORNERS = [(0, 0), (256, 0), (256, 256), (0, 256)]
FRAME = np.zeros((256, 256, 3), dtype=np.uint8)
cv2.circle(FRAME, (128, 128), 10, (0, 0, 255), 3)  # red ring -> Ahri reads as ENEMY


def load_roster():
    data = json.loads((Path(__file__).parent / "fixtures" / "game_10players.json").read_text())
    return parse_roster(data)


class StubDetector:
    def detect(self, image, allowed_keys=None):
        dets = [RawDetection("Ahri", (128.0, 128.0), 0.9)]  # Ahri is CHAOS (enemy) in the fixture
        if allowed_keys is not None:
            dets = [d for d in dets if d.champion_key in allowed_keys]
        return dets


def make_controller(reader, frames=2, on_world_state=None, on_roster=None):
    return Controller(
        detector=StubDetector(),
        geometry=MinimapGeometry(CORNERS),
        gamestate_reader=reader,
        capture_factory=lambda g: ImageCaptureSource([FRAME] * frames),
        on_world_state=on_world_state or (lambda *a: None),
        on_roster=on_roster or (lambda r: None),
    )


def test_controller_is_idle_when_no_game():
    ws_calls = []
    make_controller(reader=lambda: None, on_world_state=lambda *a: ws_calls.append(a)).tick()
    assert ws_calls == []


def test_controller_builds_engine_and_emits_worldstate_with_enemy_default_tracking():
    roster = load_roster()
    ws_calls, roster_calls = [], []
    c = make_controller(
        reader=lambda: (300.0, roster),
        on_world_state=lambda ws, tracked, max_age: ws_calls.append(ws),
        on_roster=lambda r: roster_calls.append(r),
    )
    c.tick()

    assert len(roster_calls) == 1
    assert len(ws_calls) == 1
    assert ws_calls[0].sightings["ENEMY:Ahri"].team == "ENEMY"
    assert "ENEMY:Ahri" in c.tracked_keys  # default tracking = enemies


def test_controller_skips_when_not_yet_calibrated():
    ws_calls = []
    c = Controller(
        detector=StubDetector(),
        geometry=None,  # not calibrated yet
        gamestate_reader=lambda: (300.0, load_roster()),
        capture_factory=lambda g: ImageCaptureSource([FRAME]),
        on_world_state=lambda *a: ws_calls.append(a),
    )
    c.tick()
    assert ws_calls == []


def test_set_geometry_forces_engine_rebuild():
    roster = load_roster()
    roster_calls = []
    c = make_controller(reader=lambda: (300.0, roster), frames=4, on_roster=lambda r: roster_calls.append(r))
    c.tick()
    assert len(roster_calls) == 1
    c.set_geometry(MinimapGeometry(CORNERS))  # recalibrated
    c.tick()
    assert len(roster_calls) == 2  # engine rebuilt with the new geometry


def test_controller_fires_game_ended_once_after_game_disappears():
    roster = load_roster()
    seq = [(300.0, roster), (300.0, roster)] + [None] * 20  # in game, then gone
    it = iter(seq)
    ended = []
    c = Controller(
        detector=StubDetector(),
        geometry=MinimapGeometry(CORNERS),
        gamestate_reader=lambda: next(it, None),
        capture_factory=lambda g: ImageCaptureSource([FRAME] * 30),
        on_world_state=lambda *a: None,
        on_game_ended=lambda: ended.append(True),
        game_end_ticks=5,
    )
    for _ in range(len(seq)):
        c.tick()
    assert len(ended) == 1  # fired exactly once, after the debounce


def _roster(keys):
    from leaguemap.gamestate import PlayerEntry, Roster

    players = [PlayerEntry(k, k, "CHAOS", f"E{i}") for i, k in enumerate(keys[:5])]
    players += [PlayerEntry(k, k, "ORDER", f"A{i}", is_active=(i == 0)) for i, k in enumerate(keys[5:])]
    return Roster(players=tuple(players), active_team="ORDER")


def test_controller_refreshes_roster_on_new_game_after_end():
    a = _roster(["Ahri", "Zed", "Lux", "Jinx", "Thresh", "Garen", "Darius", "Ezreal", "Leona", "Yasuo"])
    b = _roster(["Veigar", "Diana", "Sivir", "Volibear", "Taric", "Gwen", "Corki", "Ekko", "Ashe", "Gragas"])
    seq = [(100.0, a), (100.0, a)] + [None] * 6 + [(50.0, b), (50.0, b)]  # game A -> ended -> game B
    it = iter(seq)
    seen = []
    c = Controller(
        detector=StubDetector(),
        geometry=MinimapGeometry(CORNERS),
        gamestate_reader=lambda: next(it, None),
        capture_factory=lambda g: ImageCaptureSource([FRAME] * 40),
        on_world_state=lambda *a: None,
        on_roster=lambda r: seen.append(tuple(p.champion_key for p in r.players)),
        game_end_ticks=5,
    )
    for _ in range(len(seq)):
        c.tick()
    assert len(seen) == 2          # roster loaded for each game
    assert seen[0] != seen[1]      # the second game refreshed to the new roster


def test_controller_skips_capture_when_gate_blocks_but_keeps_roster():
    roster = load_roster()
    ws_calls, roster_calls = [], []
    c = Controller(
        detector=StubDetector(),
        geometry=MinimapGeometry(CORNERS),
        gamestate_reader=lambda: (300.0, roster),
        capture_factory=lambda g: ImageCaptureSource([FRAME, FRAME]),
        on_world_state=lambda *a: ws_calls.append(a),
        on_roster=lambda r: roster_calls.append(r),
        capture_gate=lambda: False,  # e.g. League not in foreground
    )
    c.tick()
    assert len(roster_calls) == 1  # roster / champ list still updates
    assert ws_calls == []          # but nothing is captured while gated


def test_controller_recovers_if_engine_build_fails_once():
    """A one-off capture/engine build failure must not corrupt state into a
    permanent 'NoneType has no attribute step' crash — it should retry."""
    roster = load_roster()
    calls = {"n": 0}

    def flaky_capture(_geom):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("BetterCam init failed")
        return ImageCaptureSource([FRAME, FRAME])

    ws_calls = []
    c = Controller(
        detector=StubDetector(),
        geometry=MinimapGeometry(CORNERS),
        gamestate_reader=lambda: (300.0, roster),
        capture_factory=flaky_capture,
        on_world_state=lambda ws, *a: ws_calls.append(ws),
    )
    with pytest.raises(RuntimeError):
        c.tick()  # first build fails
    c.tick()      # must rebuild, not call step() on a None engine
    assert len(ws_calls) == 1


def test_controller_does_not_rebuild_engine_for_same_game():
    roster = load_roster()
    roster_calls = []
    c = make_controller(
        reader=lambda: (300.0, roster), frames=3, on_roster=lambda r: roster_calls.append(r)
    )
    c.tick()
    c.tick()
    assert len(roster_calls) == 1  # engine/roster set up only once per game

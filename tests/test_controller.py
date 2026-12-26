"""Tests for the Controller — the per-tick orchestration.

Each tick: read the 2999 clock+roster; on a new game build the engine (live
capture + detector + geometry) and default the tracked set to the enemies; then
step the engine and push the WorldState out. Dependencies are injected so the
loop is fully testable without Qt, a live game, or a real screen.
"""
import json
from dataclasses import replace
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
    first = c._engine
    c.set_geometry(MinimapGeometry(CORNERS))  # recalibrated
    c.tick()
    assert len(roster_calls) == 2  # engine rebuilt with the new geometry
    assert c._engine is not first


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


def _roster(keys, lobby=""):
    """Five CHAOS enemies then five ORDER allies; `lobby` varies the summoner names."""
    from leaguemap.gamestate import PlayerEntry, Roster

    players = [PlayerEntry(k, k, "CHAOS", f"{lobby}E{i}") for i, k in enumerate(keys[:5])]
    players += [
        PlayerEntry(k, k, "ORDER", f"{lobby}A{i}", is_active=(i == 0)) for i, k in enumerate(keys[5:])
    ]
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
    engine = c._engine
    c.tick()
    assert len(roster_calls) == 1  # engine/roster set up only once per game
    assert c._engine is engine


# --- game identity: the players, not their champions --------------------------
# Viego's possession swaps his rawChampionName to the possessed champion's
# mid-game. Keyed on champion keys, every possession looked like a new game and
# wiped all last-known positions (seen every ~10 s in a real game log).

LOBBY = ["Viego", "Ahri", "Lux", "Jinx", "Thresh", "Yone", "Darius", "Ezreal", "Leona", "Garen"]
# Viego (enemy jungler) killed our Yone and wears him: same players, new champion.
POSSESSED = ["Yone"] + LOBBY[1:]


class ScriptedDetector:
    """Sees Ahri (an enemy) only on the frames scripted True; records every roster mask."""

    def __init__(self, sees):
        self._sees = list(sees)
        self.masks = []

    def detect(self, image, allowed_keys=None):
        self.masks.append(set(allowed_keys) if allowed_keys is not None else None)
        seen = self._sees.pop(0) if self._sees else False
        return [RawDetection("Ahri", (128.0, 128.0), 0.9)] if seen else []


def _scripted_controller(seq, detector, game_end_ticks=8):
    """A controller fed `seq` (None = no game this tick); returns it + its outputs."""
    it = iter(seq)
    out = {"ws": [], "roster": []}
    c = Controller(
        detector=detector,
        geometry=MinimapGeometry(CORNERS),
        gamestate_reader=lambda: next(it, None),
        capture_factory=lambda g: ImageCaptureSource([FRAME] * 40),
        on_world_state=lambda ws, tracked, _max_age: out["ws"].append((ws, set(tracked))),
        on_roster=out["roster"].append,
        game_end_ticks=game_end_ticks,
    )
    return c, out


def test_viego_possession_keeps_engine_and_last_known_positions():
    before, during = _roster(LOBBY), _roster(POSSESSED)
    det = ScriptedDetector(sees=[True, False])  # Ahri seen, then gone into fog
    c, out = _scripted_controller([(100.0, before), (105.0, during)], det)

    c.tick()
    engine = c._engine
    c.tick()

    assert c._engine is engine  # no rebuild, the StateManager is the same
    ws, tracked = out["ws"][-1]
    ahri = ws.sightings["ENEMY:Ahri"]  # survived the champion swap
    assert ahri.is_live is False
    assert ahri.last_seen_gametime == pytest.approx(100.0)
    assert ahri.age_seconds == pytest.approx(5.0)
    assert out["roster"] == [before, during]  # the UI still hears about the swap
    assert det.masks[-1] == set(POSSESSED)  # the detector looks for the new champion
    assert "Viego" not in det.masks[-1]
    assert c.tracked_keys == tracked == {
        "ENEMY:Yone", "ENEMY:Ahri", "ENEMY:Lux", "ENEMY:Jinx", "ENEMY:Thresh"
    }


def test_viego_possession_round_trip_never_rebuilds():
    seq = [(100.0, _roster(LOBBY)), (105.0, _roster(POSSESSED)), (110.0, _roster(LOBBY))]
    det = ScriptedDetector(sees=[True])
    c, out = _scripted_controller(seq, det)

    c.tick()
    engine = c._engine
    c.tick()
    c.tick()

    assert c._engine is engine
    assert len(out["roster"]) == 3  # one refresh per swap
    assert "ENEMY:Ahri" in out["ws"][-1][0].sightings
    assert det.masks == [set(LOBBY), set(POSSESSED), set(LOBBY)]  # Viego is back
    assert "ENEMY:Viego" in c.tracked_keys


def test_different_players_rebuild_engine():
    other_game = _roster(LOBBY, lobby="next-")  # same champions, different people
    seq = [(100.0, _roster(LOBBY)), (30.0, other_game)]
    c, out = _scripted_controller(seq, ScriptedDetector(sees=[True, False]))

    c.tick()
    engine = c._engine
    c.tick()

    assert c._engine is not engine
    assert "ENEMY:Ahri" not in out["ws"][-1][0].sightings  # fresh game, fresh state
    assert out["roster"] == [_roster(LOBBY), other_game]


def test_same_players_after_game_end_rebuild_engine():
    roster = _roster(LOBBY)
    seq = [(100.0, roster)] + [None] * 5 + [(20.0, roster)]  # game over, then requeued together
    c, out = _scripted_controller(seq, ScriptedDetector(sees=[True, False]), game_end_ticks=5)

    c.tick()
    engine = c._engine
    for _ in seq[1:]:
        c.tick()

    assert c._engine is not None and c._engine is not engine
    assert len(out["roster"]) == 2
    assert "ENEMY:Ahri" not in out["ws"][-1][0].sightings


def test_set_detector_forces_engine_rebuild_with_the_new_model():
    roster = _roster(LOBBY)
    c, out = _scripted_controller([(100.0, roster), (101.0, roster)], ScriptedDetector(sees=[]))

    c.tick()
    first = c._engine
    new_model = ScriptedDetector(sees=[True])
    c.set_detector(new_model)
    c.tick()

    assert c._engine is not first
    assert c._engine.detector is new_model
    assert len(out["roster"]) == 2
    assert new_model.masks == [set(LOBBY)]


# --- game identity ignores the players' order ---------------------------------
# The Live Client API reorders allPlayers within a game (the active player is
# listed first while loading, and two players once swapped places 23 minutes
# in for one poll). The same ten players in another order are the same game.


def _reordered(roster, order):
    """The same roster with its players listed in `order` (indices into it)."""
    from leaguemap.gamestate import Roster

    return Roster(players=tuple(roster.players[i] for i in order), active_team=roster.active_team)


def test_players_of_ignores_order_but_counts_duplicates():
    from leaguemap.controller import players_of
    from leaguemap.gamestate import PlayerEntry, Roster

    roster = _roster(LOBBY)
    assert players_of(_reordered(roster, [5, 0, 1, 2, 3, 4, 6, 7, 8, 9])) == players_of(roster)
    # A sorted tuple, not a set: two players with no name are still two players.
    one, two = (
        Roster(players=tuple(PlayerEntry(k, k, "CHAOS", "") for k in keys), active_team="ORDER")
        for keys in (["Ahri"], ["Ahri", "Lux"])
    )
    assert players_of(one) != players_of(two)


def test_reordered_players_keep_engine_and_last_known_positions():
    lobby = _roster(LOBBY)
    active_first = _reordered(lobby, [5, 0, 1, 2, 3, 4, 6, 7, 8, 9])  # as while loading
    det = ScriptedDetector(sees=[True])  # Ahri seen, then gone into fog
    seq = [(100.0, active_first), (105.0, lobby), (110.0, active_first)]
    c, out = _scripted_controller(seq, det)

    c.tick()
    engine = c._engine
    c.tick()
    c.tick()

    assert c._engine is engine  # no rebuild, the StateManager is the same
    ahri = out["ws"][-1][0].sightings["ENEMY:Ahri"]  # survived both reorders
    assert ahri.is_live is False
    assert ahri.last_seen_gametime == pytest.approx(100.0)
    assert out["roster"] == [active_first, lobby, active_first]  # the UI follows each order


def test_without_an_own_player_there_is_no_game_to_track():
    # A replay or spectating: nobody is an enemy, so nothing could be on the map.
    mine = load_roster()
    replay = replace(mine, active_team=None)
    seen = {"ws": 0, "rosters": [], "ended": 0}
    data = [replay, replay, mine, replay, replay, replay]
    c = make_controller(
        reader=lambda: (300.0, data.pop(0)), frames=9,
        on_world_state=lambda *a: seen.update(ws=seen["ws"] + 1),
        on_roster=seen["rosters"].append,
    )
    c.game_end_ticks = 2
    c.on_game_ended = lambda: seen.update(ended=seen["ended"] + 1)

    c.tick()
    c.tick()
    assert c.no_own_player and not c.in_game
    assert seen == {"ws": 0, "rosters": [], "ended": 0}  # the map stays closed
    c.tick()  # a game of his own (the API may name him late)
    assert not c.no_own_player and c.in_game
    assert seen["ws"] == 1 and seen["rosters"] == [mine]
    for _ in range(3):
        c.tick()
    assert c.no_own_player and not c.in_game
    assert seen["ws"] == 1 and seen["ended"] == 1

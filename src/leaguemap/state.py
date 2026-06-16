"""State Manager: fuse per-frame detections + the game clock into a WorldState.

Fog-of-war semantics: a champion seen this frame is `is_live` with age 0; a
champion not seen this frame persists at its last-known position with a growing
`age_seconds` until re-detected. WorldState never auto-deletes — the Step-2 GUI
decides what to show (`tracked`) and when to hide it (`active_within`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

from .gamestate import unit_key

# Recent-position track kept per champion for the "smoothed" heading. Stored in
# TIME, so the number of frames it spans follows the update frequency; we keep a
# minimum sample count so a low frequency (few frames per window) still fits.
TRACK_WINDOW_SEC = 1.5
MIN_TRACK_KEEP = 4


@dataclass(frozen=True)
class Detection:
    """A champion localized + identified on a single frame."""

    champion_key: str
    team: str
    world_xy: tuple[float, float]
    minimap_px: tuple[float, float]
    confidence: float


@dataclass(frozen=True)
class Sighting:
    """The latest known state of one champion."""

    champion_key: str
    team: str
    world_xy: tuple[float, float]
    minimap_px: tuple[float, float]
    confidence: float
    last_seen_gametime: float
    age_seconds: float
    is_live: bool
    # The position at the *previous* sighting, or None if this is the first one
    # we've ever had for this champion. With world_xy this gives the heading the
    # champion was last travelling — the view draws an arrow from it. Frozen
    # (alongside world_xy) once the champion goes missing.
    prev_world_xy: tuple[float, float] | None = None
    # Recent (gametime, x, y) samples, newest last — the input to the "smoothed"
    # heading (a velocity fit). Frozen when the champion goes missing.
    track: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class WorldState:
    game_time: float
    sightings: dict[str, Sighting]

    def tracked(self, keys) -> dict[str, Sighting]:
        """Only the selected champions (the GUI's who-to-show filter)."""
        keyset = set(keys)
        return {k: v for k, v in self.sightings.items() if k in keyset}

    def active_within(self, max_age_seconds: float) -> dict[str, Sighting]:
        """Sightings no older than the window (the GUI's expire-after-N filter)."""
        return {k: v for k, v in self.sightings.items() if v.age_seconds <= max_age_seconds}


class StateManager:
    """Stateful: accumulates last-known sightings across frames."""

    def __init__(self) -> None:
        self._last: dict[str, Sighting] = {}
        self._track: dict[str, deque] = {}

    def update(self, detections, game_time: float, dead_keys=()) -> WorldState:
        dead = set(dead_keys)
        seen: set[str] = set()
        for d in detections:
            uk = unit_key(d.team, d.champion_key)
            if uk in dead:
                continue  # ignore detections of players the API says are dead
            seen.add(uk)
            prev = self._last.get(uk)  # last-known position becomes the heading's tail
            track = self._track.setdefault(uk, deque())
            track.append((game_time, d.world_xy[0], d.world_xy[1]))
            # Trim to the time window, but always keep a minimum count so a low
            # update frequency (few frames per window) still has enough to fit.
            while len(track) > MIN_TRACK_KEEP and track[0][0] < game_time - TRACK_WINDOW_SEC:
                track.popleft()
            self._last[uk] = Sighting(
                champion_key=d.champion_key,
                team=d.team,
                world_xy=d.world_xy,
                minimap_px=d.minimap_px,
                confidence=d.confidence,
                last_seen_gametime=game_time,
                age_seconds=0.0,
                is_live=True,
                prev_world_xy=prev.world_xy if prev is not None else None,
                track=tuple(track),
            )
        for key in list(self._last):
            if key in dead:
                del self._last[key]  # dead -> forget last-known position
                self._track.pop(key, None)
            elif key not in seen:
                s = self._last[key]
                self._last[key] = replace(  # track frozen alongside world_xy
                    s, age_seconds=game_time - s.last_seen_gametime, is_live=False
                )
        return WorldState(game_time=game_time, sightings=dict(self._last))

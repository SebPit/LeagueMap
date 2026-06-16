"""State Manager: fuse per-frame detections + the game clock into a WorldState.

Fog-of-war semantics: a champion seen this frame is `is_live` with age 0; a
champion not seen this frame persists at its last-known position with a growing
`age_seconds` until re-detected. WorldState never auto-deletes — the Step-2 GUI
decides what to show (`tracked`) and when to hide it (`active_within`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .gamestate import unit_key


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

    def update(self, detections, game_time: float, dead_keys=()) -> WorldState:
        dead = set(dead_keys)
        seen: set[str] = set()
        for d in detections:
            uk = unit_key(d.team, d.champion_key)
            if uk in dead:
                continue  # ignore detections of players the API says are dead
            seen.add(uk)
            prev = self._last.get(uk)  # last-known position becomes the heading's tail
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
            )
        for key in list(self._last):
            if key in dead:
                del self._last[key]  # dead -> forget last-known position
            elif key not in seen:
                s = self._last[key]
                self._last[key] = replace(
                    s, age_seconds=game_time - s.last_seen_gametime, is_live=False
                )
        return WorldState(game_time=game_time, sightings=dict(self._last))

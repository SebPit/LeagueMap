"""Callout rules: decide when an enemy's minimap sighting is worth saying out loud.

During laning the player's eyes are on their lane, not the minimap, so what's
worth a voice line is a *change*: the enemy jungler showing up after a while in
the fog, or a laner leaving his lane (a roam). This module turns the ~8 Hz
stream of WorldStates into a few short lines; it is pure Python so the rules
can be tested, and the voice (Qt TTS) lives elsewhere.

Per enemy player:
- Jungler: one line per *appearance*, i.e. the first time he's seen this game, or
  when he shows up after >= hidden_seconds off the map. Staying visible (even
  walking river -> lane) says nothing more.
- Laners: one line per trip out of their own lane. The trip re-arms only once
  he's seen back in lane; the gap between the leave and return distances
  (hysteresis) stops a laner on the lane's edge from flapping.
- Nothing counts until it holds on confirm_frames consecutive world states, so
  a one-frame misdetection (or a one-frame mislocated icon) never speaks.
- Silent after the laning phase (cutoff_minutes), but the state keeps updating
  so lifting the cutoff, or enabling a role mid-game, judges from real history.

State is kept per *player*, not per champion icon: Viego's possession changes
his champion mid-game, and that must neither look like a new appearance nor
lose how long he's been hidden.

Dead champions need no special case: the Controller passes the API's dead
players as dead_keys to the StateManager, which drops their detections and
their sightings, so a dead enemy is never live here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .gamestate import unit_key

ROLES = ("JUNGLE", "MIDDLE", "TOP", "BOTTOM", "UTILITY")  # UI order
ROLE_WORDS = {
    "JUNGLE": "Jungler",
    "MIDDLE": "Mid laner",
    "TOP": "Top laner",
    "BOTTOM": "Bot laner",
    "UTILITY": "Support",
}
ROLE_LANE = {"TOP": "TOP", "MIDDLE": "MID", "BOTTOM": "BOT", "UTILITY": "BOT"}

# This far from his lane's centerline a laner has left the lane: far enough to
# clear the river bushes next to mid, where mid laners stand without roaming.
LEAVE_LANE_DIST = 1600.0
# Back within this he's in lane again and the next trip may be called. The gap
# to LEAVE_LANE_DIST keeps one standing near the edge from flapping.
RETURN_LANE_DIST = 900.0
# World states further apart than this don't count as consecutive: capture was
# paused (e.g. alt-tab), so we can't tell what happened in between.
MAX_FRAME_GAP_SECONDS = 1.0


@dataclass(frozen=True)
class CalloutSettings:
    roles: frozenset[str] = frozenset({"JUNGLE"})
    hidden_seconds: float = 12.0   # jungler off the map this long = a new appearance
    cutoff_minutes: float = 15.0   # silent after this game time; 0 = never stop
    confirm_frames: int = 2

    def __post_init__(self) -> None:
        # The config file stores roles as a JSON list; keep the value hashable.
        object.__setattr__(self, "roles", frozenset(self.roles))


@dataclass(frozen=True)
class Callout:
    role: str
    text: str
    game_time: float


@dataclass
class _PlayerTrack:
    """What we remember about one enemy player between world states."""

    role: str
    keys: set[str] = field(default_factory=set)  # every unit key he's had this game
    streak: int = 0                 # consecutive live world states
    streak_start: float = 0.0
    confirmed: bool = False         # the current streak reached confirm_frames
    last_seen: float | None = None  # latest live frame of a confirmed streak
    out_run: int = 0                # consecutive live frames out of his lane
    in_run: int = 0                 # consecutive live frames back in his lane
    armed: bool = True              # next trip out of lane may be called


def player_id(p) -> tuple[str, str]:
    """Identity that survives a champion change: the summoner, else the role
    (bots in custom games can lack names), else the champion as a last resort."""
    return (p.team, p.summoner_name or p.position or p.champion_key)


def live_position(ws, keys) -> tuple[float, float] | None:
    """His position this frame: the most confident live sighting among his keys."""
    live = [s for k in sorted(keys) if (s := ws.sightings.get(k)) is not None and s.is_live]
    if not live:
        return None
    return max(live, key=lambda s: s.confidence).world_xy


class CalloutEngine:
    """Stateful: fed every WorldState, returns the lines to speak for it.

    `settings` may be swapped from another thread (set_settings): update() reads
    it once per call, so one frame never mixes old and new settings."""

    def __init__(self, settings: CalloutSettings | None = None, place_name=None,
                 lane_distance=None) -> None:
        self.settings = settings or CalloutSettings()
        if place_name is None or lane_distance is None:
            # Lazily: the zone geometry is only needed for the real defaults.
            from .zones import lane_distance as default_lane_distance
            from .zones import place_name as default_place_name

            place_name = place_name or default_place_name
            lane_distance = lane_distance or default_lane_distance
        self._place_name = place_name        # (world_xy, my_team) -> 'bot river'
        self._lane_distance = lane_distance  # (world_xy, 'TOP'|'MID'|'BOT') -> float
        self.reset()

    def set_settings(self, settings: CalloutSettings) -> None:
        self.settings = settings

    def reset(self) -> None:
        """Game ended: forget everything."""
        # Every enemy player seen this game, even one a glitchy partial roster
        # left out, so he doesn't come back as a "first sighting".
        self._tracks: dict[tuple[str, str], _PlayerTrack] = {}
        self._active: list[tuple[str, str]] = []  # enemies in the current roster
        self._my_team: str | None = None
        self._prev_time: float | None = None

    def set_roster(self, roster) -> None:
        self._my_team = roster.active_team
        enemies = [p for p in roster.players if roster.label_of(p) == "ENEMY"]
        current = {player_id(p): unit_key("ENEMY", p.champion_key) for p in enemies}
        for p in enemies:
            pid = player_id(p)
            track = self._tracks.get(pid)
            if track is None:
                track = self._tracks[pid] = _PlayerTrack(role=p.position)
            track.role = p.position or track.role
            track.keys.add(current[pid])
            # A key someone else now holds is his icon, not this player's.
            track.keys -= {k for other, k in current.items() if other != pid}
        self._active = list(current)

    def update(self, ws) -> list[Callout]:
        s = self.settings
        consecutive = (
            self._prev_time is not None
            and 0.0 <= ws.game_time - self._prev_time <= MAX_FRAME_GAP_SECONDS
        )
        self._prev_time = ws.game_time
        quiet = s.cutoff_minutes > 0 and ws.game_time > s.cutoff_minutes * 60

        out: list[Callout] = []
        for pid in self._active:
            track = self._tracks[pid]
            xy = live_position(ws, track.keys)
            if not self._step(track, xy, ws.game_time, consecutive, s):
                continue
            # State advances for every enemy; only enabled roles are spoken.
            if not quiet and track.role in s.roles:
                text = f"{ROLE_WORDS[track.role]}, {self._place_name(xy, self._my_team)}"
                out.append(Callout(role=track.role, text=text, game_time=ws.game_time))
        out.sort(key=lambda c: ROLES.index(c.role))  # jungler first
        return out

    def _step(self, track, xy, t, consecutive, s) -> bool:
        """Advance one player by a world state; True if this frame earns a line."""
        need = max(1, s.confirm_frames)
        if xy is None:
            track.streak = track.out_run = track.in_run = 0
            track.confirmed = False
            return False
        if consecutive and track.streak:
            track.streak += 1
        else:
            track.streak, track.streak_start, track.confirmed = 1, t, False
            track.out_run = track.in_run = 0

        fire = False
        if track.streak >= need:
            if not track.confirmed:  # this frame confirms a new appearance
                track.confirmed = True
                if track.role == "JUNGLE":
                    fire = (
                        track.last_seen is None
                        or track.streak_start - track.last_seen >= s.hidden_seconds
                    )
            track.last_seen = t
        lane = ROLE_LANE.get(track.role)
        if lane is not None:
            fire = self._lane_step(track, xy, lane, need) or fire
        return fire

    def _lane_step(self, track, xy, lane, need) -> bool:
        # The runs only count frames of the current live streak, so reaching
        # `need` implies the sighting itself is confirmed too.
        d = self._lane_distance(xy, lane)
        track.out_run = track.out_run + 1 if d > LEAVE_LANE_DIST else 0
        track.in_run = track.in_run + 1 if d < RETURN_LANE_DIST else 0
        if track.armed and track.out_run >= need:
            track.armed = False
            return True
        elif not track.armed and track.in_run >= need:
            track.armed = True
        return False

"""Controller: one tick of the application loop, dependency-injected.

Reads the 2999 clock + roster; on a new game it builds the perception engine
(live capture for the calibrated rect + detector + geometry) and defaults the
tracked set to the enemies; then steps the engine and pushes the WorldState out
via callbacks. Qt-, game-, and screen-free so it stays fully testable.

A game is identified by its players, not their champions: Viego's possession
changes his rawChampionName mid-game, and treating that as a new game would
wipe every last-known position each time he possesses someone.
"""
from __future__ import annotations

from .engine import PerceptionEngine
from .gamestate import unit_key


def players_of(roster) -> tuple[tuple[str, str], ...]:
    """The game's identity: (team, summoner_name) of every player, order-insensitive.

    The API reorders allPlayers mid-game, so the pairs are sorted; a sorted tuple
    rather than a set, so players with the same (e.g. empty) name still count."""
    return tuple(sorted((p.team, p.summoner_name) for p in roster.players))


class Controller:
    def __init__(
        self,
        detector,
        geometry,
        gamestate_reader,
        capture_factory,
        on_world_state,
        on_roster=None,
        capture_gate=None,
        on_game_ended=None,
        game_end_ticks: int = 8,
    ) -> None:
        self.detector = detector
        self.geometry = geometry
        self.read_game = gamestate_reader          # () -> (game_time, Roster) | None
        self.capture_factory = capture_factory      # (geometry) -> CaptureSource
        self.on_world_state = on_world_state         # (WorldState, tracked_keys, max_age) -> None
        self.on_roster = on_roster or (lambda r: None)
        self.capture_gate = capture_gate             # () -> bool; skip capture when False
        self.on_game_ended = on_game_ended or (lambda: None)
        self.game_end_ticks = game_end_ticks         # consecutive no-game ticks before reset

        self._engine: PerceptionEngine | None = None
        self._players: tuple[tuple[str, str], ...] | None = None  # the current game
        self._roster_keys: tuple[str, ...] | None = None
        self.tracked_keys: set[str] = set()
        self.max_age = 60.0
        self._in_game = False
        self._missing_ticks = 0
        self.no_own_player = False  # the last tick found a replay, or a game being watched

    @property
    def in_game(self) -> bool:
        """The last tick found a game. Not true any more while its end is debounced."""
        return self._in_game and self._missing_ticks == 0

    def set_geometry(self, geometry) -> None:
        """Apply a (re)calibration; the engine rebuilds on the next tick."""
        self.geometry = geometry
        self._players = None  # force rebuild with the new geometry

    def set_detector(self, detector) -> None:
        """Swap the detection model; the engine rebuilds on the next tick.

        Safe to call from another thread: the attribute swap is atomic and the
        worker only picks the new detector up at its next engine (re)build."""
        self.detector = detector
        self._players = None

    def tick(self) -> None:
        if self.geometry is None:
            return  # not calibrated yet
        data = self.read_game()
        # Without an own player nobody is an enemy or an ally, so nothing could be shown.
        self.no_own_player = data is not None and not data[1].active_team
        if data is None or self.no_own_player:
            self.no_game()
            return

        self._missing_ticks = 0
        self._in_game = True
        game_time, roster = data
        keys = tuple(p.champion_key for p in roster.players)
        players = players_of(roster)
        if players != self._players or self._engine is None:  # new game / not yet built
            # Build the engine BEFORE committing state, so a failed build (e.g.
            # capture init) doesn't mark the game as set up with no engine.
            capture = self.capture_factory(self.geometry)
            self._engine = PerceptionEngine(capture, self.detector, self.geometry)
            self._players = players
            self._adopt_roster(roster, keys)
        elif keys != self._roster_keys:
            # Same players, other champions (a Viego possession starting or
            # ending) or just listed in another order. Keep the engine so
            # positions and timers survive; only the detector's roster mask, the
            # tracked set and the UI follow the swap.
            self._adopt_roster(roster, keys)

        if self.capture_gate is not None and not self.capture_gate():
            return  # roster updated, but don't capture (e.g. League not in front)

        dead_keys = {
            unit_key(roster.label_of(p), p.champion_key) for p in roster.players if p.is_dead
        }
        ws = self._engine.step(game_time, roster_keys=set(keys), dead_keys=dead_keys)
        if ws is not None:
            self.on_world_state(ws, self.tracked_keys, self.max_age)

    def no_game(self) -> None:
        """One tick without a game. The worker also reports one while League is closed."""
        # Debounce: only declare the game over after several no-game ticks,
        # so a transient 2999 blip doesn't wipe the roster/selection.
        self._missing_ticks += 1
        if self._in_game and self._missing_ticks >= self.game_end_ticks:
            self._in_game = False
            self._engine = None
            self._players = None  # force a fresh rebuild + roster refresh next game
            self._roster_keys = None
            self.on_game_ended()

    def _adopt_roster(self, roster, keys: tuple[str, ...]) -> None:
        """Make this roster's champions current: roster mask, default tracking, UI."""
        self._roster_keys = keys
        self.tracked_keys = {unit_key("ENEMY", p.champion_key) for p in roster.enemies()}
        self.on_roster(roster)

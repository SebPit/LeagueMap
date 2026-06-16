"""Parse Riot's local Live Client Data API (https://127.0.0.1:2999) payloads.

The API gives us the authoritative game clock and the 10-champion roster, but
deliberately no champion coordinates. We parse the `allgamedata`-shaped object
(which also backs /playerlist and /gamestats).

Champion identity is taken from `rawChampionName`
("game_character_displayname_<Key>"), whose suffix matches the detector's Data
Dragon class keys (e.g. Wukong -> MonkeyKing), unlike the display `championName`.
"""
from __future__ import annotations

from dataclasses import dataclass

_RAW_PREFIX = "game_character_displayname_"


def champion_key_from_raw(raw_champion_name: str) -> str:
    """Extract the internal/Data-Dragon champion key from rawChampionName."""
    if raw_champion_name and _RAW_PREFIX in raw_champion_name:
        return raw_champion_name.split(_RAW_PREFIX, 1)[1]
    return raw_champion_name


def parse_game_time(allgamedata: dict) -> float:
    """Game clock in seconds from gameData.gameTime."""
    return float(allgamedata["gameData"]["gameTime"])


@dataclass(frozen=True)
class PlayerEntry:
    champion_key: str       # Data Dragon key, e.g. "MonkeyKing"
    display_name: str       # e.g. "Wukong"
    team: str               # "ORDER" | "CHAOS"
    summoner_name: str
    is_active: bool = False  # the local player
    is_dead: bool = False
    respawn_timer: float = 0.0
    position: str = ""       # TOP | JUNGLE | MIDDLE | BOTTOM | UTILITY | ""


@dataclass(frozen=True)
class Roster:
    players: tuple[PlayerEntry, ...]
    active_team: str | None

    def allies(self) -> list[PlayerEntry]:
        if not self.active_team:
            return []
        return [p for p in self.players if p.team == self.active_team]

    def enemies(self) -> list[PlayerEntry]:
        if not self.active_team:
            return []
        return [p for p in self.players if p.team != self.active_team]

    def team_labels(self) -> dict[str, str]:
        """champion_key -> 'ALLY' | 'ENEMY' relative to the local player."""
        if not self.active_team:
            return {p.champion_key: p.team for p in self.players}
        return {
            p.champion_key: ("ALLY" if p.team == self.active_team else "ENEMY")
            for p in self.players
        }

    def label_of(self, player) -> str:
        """'ALLY' | 'ENEMY' for a specific player (handles mirror champions)."""
        if not self.active_team:
            return player.team
        return "ALLY" if player.team == self.active_team else "ENEMY"


def unit_key(team_label: str, champion_key: str) -> str:
    """Identity for a tracked player: team + champion (e.g. 'ENEMY:Lux')."""
    return f"{team_label}:{champion_key}"


def parse_roster(allgamedata: dict) -> Roster:
    """Build the roster and determine which team is the local player's."""
    active = allgamedata.get("activePlayer", {})
    active_name = active.get("summonerName") or active.get("riotIdGameName")

    players: list[PlayerEntry] = []
    active_team: str | None = None
    for p in allgamedata.get("allPlayers", []):
        key = champion_key_from_raw(p.get("rawChampionName", "")) or p.get("championName", "")
        name = p.get("summonerName") or p.get("riotIdGameName") or ""
        is_active = bool(active_name) and name == active_name
        entry = PlayerEntry(
            champion_key=key,
            display_name=p.get("championName", ""),
            team=p.get("team", ""),
            summoner_name=name,
            is_active=is_active,
            is_dead=bool(p.get("isDead", False)),
            respawn_timer=float(p.get("respawnTimer", 0.0) or 0.0),
            position=(p.get("position", "") or "").upper(),
        )
        if is_active:
            active_team = entry.team
        players.append(entry)

    return Roster(players=tuple(players), active_team=active_team)


def make_client(base_url: str = "https://127.0.0.1:2999", timeout: float = 2.0):
    """An httpx client for the local Live Client Data API (self-signed cert)."""
    import httpx

    return httpx.Client(base_url=base_url, verify=False, timeout=timeout)


def fetch_allgamedata(client) -> dict:
    """GET /liveclientdata/allgamedata (clock + roster + events) as a dict."""
    resp = client.get("/liveclientdata/allgamedata")
    resp.raise_for_status()
    return resp.json()


def read_game(client) -> tuple[float, Roster]:
    """Convenience: fetch and parse the clock + roster in one call."""
    data = fetch_allgamedata(client)
    return parse_game_time(data), parse_roster(data)

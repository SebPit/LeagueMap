"""Parse Riot's local Live Client Data API (https://127.0.0.1:2999) payloads.

The API gives us the authoritative game clock and the 10-champion roster, but
deliberately no champion coordinates. We parse the `allgamedata`-shaped object
(which also backs /playerlist and /gamestats).

Champion identity is taken from `rawChampionName`
("game_character_displayname_<Key>"), whose suffix matches the detector's Data
Dragon class keys (e.g. Wukong -> MonkeyKing), unlike the display `championName`.

Riot leaves `position` blank in custom and blind-pick games, so there a
team's only Smite holder is taken to be its jungler.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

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
    # Both summoner spells' rawDisplayName (displayName if the raw one is missing),
    # e.g. "GeneratedTip_SummonerSpell_SummonerFlash_DisplayName".
    summoner_spells: tuple[str, ...] = ()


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


_SPELL_SLOTS = ("summonerSpellOne", "summonerSpellTwo")


def _spell_names(player: dict) -> list[tuple[str, str]]:
    """(rawDisplayName, displayName) of each summoner spell the player has."""
    spells = player.get("summonerSpells") or {}
    names = []
    for slot in _SPELL_SLOTS:
        spell = spells.get(slot) or {}
        raw, display = spell.get("rawDisplayName") or "", spell.get("displayName") or ""
        if raw or display:
            names.append((raw, display))
    return names


def is_smite(raw_name: str, display_name: str = "") -> bool:
    """Whether a summoner spell is Smite, including its upgraded variants.

    displayName is localized ("Châtiment" on a French client), so the raw key is
    matched first; it contains "SummonerSmite" for every variant (e.g.
    "S5_SummonerSmitePlayerGanker", "SummonerSmiteAvatarOffensive")."""
    return "summonersmite" in raw_name.lower() or "Smite" in display_name


def unit_key(team_label: str, champion_key: str) -> str:
    """Identity for a tracked player: team + champion (e.g. 'ENEMY:Lux')."""
    return f"{team_label}:{champion_key}"


def parse_roster(allgamedata: dict) -> Roster:
    """Build the roster and determine which team is the local player's."""
    active = allgamedata.get("activePlayer", {})
    active_name = active.get("summonerName") or active.get("riotIdGameName")

    players: list[PlayerEntry] = []
    smite: list[bool] = []  # per player: carries Smite
    active_team: str | None = None
    for p in allgamedata.get("allPlayers", []):
        key = champion_key_from_raw(p.get("rawChampionName", "")) or p.get("championName", "")
        name = p.get("summonerName") or p.get("riotIdGameName") or ""
        is_active = bool(active_name) and name == active_name
        spells = _spell_names(p)
        entry = PlayerEntry(
            champion_key=key,
            display_name=p.get("championName", ""),
            team=p.get("team", ""),
            summoner_name=name,
            is_active=is_active,
            is_dead=bool(p.get("isDead", False)),
            respawn_timer=float(p.get("respawnTimer", 0.0) or 0.0),
            position=(p.get("position", "") or "").upper(),
            summoner_spells=tuple(raw or display for raw, display in spells),
        )
        if is_active:
            active_team = entry.team
        players.append(entry)
        smite.append(any(is_smite(raw, display) for raw, display in spells))

    # Riot leaves position blank in custom/blind games; Smite marks the jungler
    # there, one per team. A real position always wins (a Smite top laner is
    # TOP), and when it is ambiguous (two blank Smite holders, or a teammate
    # already JUNGLE) nobody is made jungler: no jungler callout beats a wrong one.
    for team in {p.team for p in players}:
        mates = [i for i, p in enumerate(players) if p.team == team]
        holders = [i for i in mates if smite[i] and not players[i].position]
        if len(holders) == 1 and all(players[i].position != "JUNGLE" for i in mates):
            players[holders[0]] = replace(players[holders[0]], position="JUNGLE")

    return Roster(players=tuple(players), active_team=active_team)


def make_client(base_url: str = "https://127.0.0.1:2999", timeout: float = 2.0):
    """An httpx client for the local Live Client Data API (self-signed cert).

    trust_env=False: a system proxy can't reach this machine's own 127.0.0.1."""
    import httpx

    return httpx.Client(base_url=base_url, verify=False, timeout=timeout, trust_env=False)


def fetch_allgamedata(client) -> dict:
    """GET /liveclientdata/allgamedata (clock + roster + events) as a dict."""
    resp = client.get("/liveclientdata/allgamedata")
    resp.raise_for_status()
    return resp.json()


def read_game(client) -> tuple[float, Roster]:
    """Convenience: fetch and parse the clock + roster in one call."""
    data = fetch_allgamedata(client)
    return parse_game_time(data), parse_roster(data)

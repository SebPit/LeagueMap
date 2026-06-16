"""Tests for parsing Riot's local Live Client Data API (port 2999) payloads.

We parse the `allgamedata`-shaped payload: gameData.gameTime for the clock and
allPlayers + activePlayer for the roster. Champion identity comes from
rawChampionName ("game_character_displayname_<Key>"), whose suffix aligns with
the detector's Data Dragon class keys (e.g. Wukong -> MonkeyKing).
"""
import json
from pathlib import Path

import pytest

from leaguemap.gamestate import champion_key_from_raw, parse_game_time, parse_roster

FIX = Path(__file__).parent / "fixtures"


def load(name: str):
    return json.loads((FIX / name).read_text())


def test_parse_game_time_reads_seconds():
    assert parse_game_time(load("game_10players.json")) == pytest.approx(754.3)


def test_champion_key_strips_displayname_prefix():
    assert champion_key_from_raw("game_character_displayname_MonkeyKing") == "MonkeyKing"
    assert champion_key_from_raw("game_character_displayname_LeeSin") == "LeeSin"


def test_parse_roster_extracts_ten_with_ddragon_keys():
    roster = parse_roster(load("game_10players.json"))
    assert len(roster.players) == 10
    keys = {p.champion_key for p in roster.players}
    assert "MonkeyKing" in keys  # Wukong, via rawChampionName not display name
    assert "Khazix" in keys


def test_parse_roster_splits_allies_and_enemies_by_active_team():
    roster = parse_roster(load("game_10players.json"))
    assert {p.champion_key for p in roster.allies()} == {"Garen", "Khazix", "MonkeyKing", "Lux", "Thresh"}
    assert {p.champion_key for p in roster.enemies()} == {"Darius", "LeeSin", "Ahri", "Ezreal", "Nautilus"}


def test_parse_roster_reads_is_dead():
    roster = parse_roster(load("game_10players.json"))
    by_key = {p.champion_key: p for p in roster.players}
    assert by_key["Darius"].is_dead is True
    assert by_key["Darius"].respawn_timer == pytest.approx(15.0)
    assert by_key["Ahri"].is_dead is False


def test_team_labels_marks_allies_and_enemies():
    roster = parse_roster(load("game_10players.json"))
    labels = roster.team_labels()
    assert labels["Garen"] == "ALLY"   # active player's team (ORDER)
    assert labels["Ahri"] == "ENEMY"   # CHAOS


def test_fetch_allgamedata_calls_endpoint_and_returns_json():
    import httpx

    from leaguemap.gamestate import fetch_allgamedata

    sample = load("game_10players.json")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        return httpx.Response(200, json=sample)

    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://127.0.0.1:2999")
    data = fetch_allgamedata(client)

    assert seen["path"] == "/liveclientdata/allgamedata"
    assert data["gameData"]["gameTime"] == pytest.approx(754.3)

"""Tests for parsing Riot's local Live Client Data API (port 2999) payloads.

We parse the `allgamedata`-shaped payload: gameData.gameTime for the clock and
allPlayers + activePlayer for the roster. Champion identity comes from
rawChampionName ("game_character_displayname_<Key>"), whose suffix aligns with
the detector's Data Dragon class keys (e.g. Wukong -> MonkeyKing).
"""
import json
from pathlib import Path

import pytest

from leaguemap.gamestate import (
    champion_key_from_raw,
    fetch_allgamedata,
    make_client,
    parse_game_time,
    parse_roster,
)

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


# --- jungler fallback: Smite --------------------------------------------------
# Riot leaves `position` blank in custom/blind games; whoever carries Smite is
# the jungler there. The raw spell key is matched first because displayName is
# localized ("Châtiment" on a French client).

FLASH = {
    "displayName": "Flash",
    "rawDisplayName": "GeneratedTip_SummonerSpell_SummonerFlash_DisplayName",
}
SMITE = {
    "displayName": "Smite",
    "rawDisplayName": "GeneratedTip_SummonerSpell_SummonerSmite_DisplayName",
}


def _game(position, spell_one, spell_two):
    """A one-player allgamedata with the given position and summoner spells."""
    player = {
        "championName": "Lee Sin",
        "rawChampionName": "game_character_displayname_LeeSin",
        "team": "CHAOS",
        "summonerName": "EnemyJungle",
        "position": position,
        "summonerSpells": {"summonerSpellOne": spell_one, "summonerSpellTwo": spell_two},
    }
    return {"activePlayer": {"summonerName": "Me"}, "allPlayers": [player]}


def only_player(data):
    (player,) = parse_roster(data).players
    return player


def test_parse_roster_reads_summoner_spell_raw_names():
    # The real 2999 shape: no Smite and a blank position, which must stay blank.
    annie = only_player(load("liveclientdata_sample.json"))
    assert annie.summoner_spells == (
        "GeneratedTip_SummonerSpell_SummonerFlash_DisplayName",
        "GeneratedTip_SummonerSpell_SummonerDot_DisplayName",
    )
    assert annie.position == ""


def test_summoner_spells_fall_back_to_display_name():
    p = only_player(_game("", {"displayName": "Flash"}, {"displayName": "Smite"}))
    assert p.summoner_spells == ("Flash", "Smite")


def test_players_without_spell_data_have_none():
    roster = parse_roster(load("game_10players.json"))  # fixture has no summonerSpells
    assert all(p.summoner_spells == () for p in roster.players)
    assert {p.position for p in roster.players} == {"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"}


def test_blank_position_with_smite_is_jungle():
    assert only_player(_game("", FLASH, SMITE)).position == "JUNGLE"
    assert only_player(_game("", SMITE, FLASH)).position == "JUNGLE"  # either slot


def test_smite_never_overrides_a_real_position():
    assert only_player(_game("top", FLASH, SMITE)).position == "TOP"  # a Smite top laner


@pytest.mark.parametrize(
    "raw",
    [
        "GeneratedTip_SummonerSpell_S5_SummonerSmitePlayerGanker_DisplayName",
        "GeneratedTip_SummonerSpell_SummonerSmiteAvatarOffensive_DisplayName",
        "generatedtip_summonerspell_summonersmite_displayname",  # case-insensitive
    ],
)
def test_upgraded_smite_raw_names_count(raw):
    upgraded = {"displayName": "Unleashed Smite", "rawDisplayName": raw}
    assert only_player(_game("", FLASH, upgraded)).position == "JUNGLE"


def test_localized_display_name_with_raw_smite_is_jungle():
    french = {"displayName": "Châtiment", "rawDisplayName": SMITE["rawDisplayName"]}
    assert only_player(_game("", FLASH, french)).position == "JUNGLE"


def test_display_name_smite_counts_when_raw_name_missing():
    assert only_player(_game("", FLASH, {"displayName": "Smite"})).position == "JUNGLE"


def test_no_smite_keeps_position_blank():
    ignite = {
        "displayName": "Ignite",
        "rawDisplayName": "GeneratedTip_SummonerSpell_SummonerDot_DisplayName",
    }
    assert only_player(_game("", FLASH, ignite)).position == ""


def test_player_entry_positional_construction_still_works():
    from leaguemap.gamestate import PlayerEntry

    p = PlayerEntry("Ahri", "Ahri", "CHAOS", "E0", False, False, 0.0, "MIDDLE")
    assert p.position == "MIDDLE"
    assert p.summoner_spells == ()


# The fallback assumes one Smite holder per team. With two (blind pick, a Smite
# top laner, custom games) one of them is not the jungler, and since we can't
# tell which, neither is called the jungler: no callout beats a wrong one.


def _team_game(*players):
    """allgamedata for (team, summonerName, position, spells) players; we are ORDER."""
    return {
        "activePlayer": {"summonerName": "A0"},
        "allPlayers": [
            {
                "championName": name,
                "rawChampionName": f"game_character_displayname_{name}",
                "team": team,
                "summonerName": name,
                "position": position,
                "summonerSpells": {"summonerSpellOne": FLASH, "summonerSpellTwo": spell},
            }
            for team, name, position, spell in players
        ],
    }


IGNITE = {
    "displayName": "Ignite",
    "rawDisplayName": "GeneratedTip_SummonerSpell_SummonerDot_DisplayName",
}


def _positions(data):
    return [(p.summoner_name, p.position) for p in parse_roster(data).players]


def test_two_smite_holders_on_one_team_are_both_left_blank():
    data = _team_game(
        ("CHAOS", "Kayle", "", SMITE),
        ("CHAOS", "LeeSin", "", SMITE),
        ("CHAOS", "Ahri", "", IGNITE),
        ("ORDER", "A0", "", IGNITE),
    )
    assert _positions(data) == [("Kayle", ""), ("LeeSin", ""), ("Ahri", ""), ("A0", "")]
    roster = parse_roster(data)
    assert roster.active_team == "ORDER"
    assert [p.summoner_spells[1] for p in roster.players[:2]] == [SMITE["rawDisplayName"]] * 2


def test_one_smite_holder_per_team_is_each_teams_jungler():
    data = _team_game(
        ("ORDER", "A0", "", IGNITE),
        ("CHAOS", "LeeSin", "", SMITE),
        ("ORDER", "Vi", "", SMITE),
        ("CHAOS", "Ahri", "", IGNITE),
    )
    assert _positions(data) == [("A0", ""), ("LeeSin", "JUNGLE"), ("Vi", "JUNGLE"), ("Ahri", "")]
    assert parse_roster(data).active_team == "ORDER"


def test_smite_holder_with_a_real_position_keeps_it_beside_a_smite_jungler():
    data = _team_game(("CHAOS", "Kayle", "TOP", SMITE), ("CHAOS", "LeeSin", "", SMITE))
    assert _positions(data) == [("Kayle", "TOP"), ("LeeSin", "JUNGLE")]


def test_blank_smite_holder_is_not_jungle_when_a_teammate_already_is():
    data = _team_game(("CHAOS", "Kayle", "", SMITE), ("CHAOS", "LeeSin", "JUNGLE", IGNITE))
    assert _positions(data) == [("Kayle", ""), ("LeeSin", "JUNGLE")]


def test_game_api_request_never_goes_to_a_proxy(monkeypatch):
    # The API is on this machine: a proxy would look for it on its own.
    import socket

    import httpx

    for name in ("no_proxy", "NO_PROXY", "https_proxy", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    with socket.create_server(("127.0.0.1", 0)) as proxy, socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))  # a port nobody listens on
        monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{proxy.getsockname()[1]}")
        client = make_client(f"https://127.0.0.1:{unused.getsockname()[1]}", timeout=0.5)
        with pytest.raises(httpx.HTTPError):
            fetch_allgamedata(client)
        proxy.setblocking(False)
        with pytest.raises(BlockingIOError):  # nobody connected to the proxy
            proxy.accept()


def test_a_payload_without_an_own_player_has_no_own_team():
    # What the API is said to answer for a spectator; the players are all there.
    players = [
        {"rawChampionName": "game_character_displayname_Ahri", "summonerName": "E", "team": "CHAOS"}
    ]
    for active in ({"error": "Spectator mode doesn't currently support this feature"}, {}):
        roster = parse_roster({"activePlayer": active, "allPlayers": players})
        assert roster.active_team is None and len(roster.players) == 1

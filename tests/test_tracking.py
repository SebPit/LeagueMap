"""Tests for role-based tracking persistence."""
import json
from dataclasses import replace
from pathlib import Path

from leaguemap.gamestate import parse_roster
from leaguemap.tracking import default_tracked_keys, role_key, tracked_roles_of


def _roster():
    return parse_roster(json.loads((Path(__file__).parent / "fixtures" / "game_10players.json").read_text()))


def test_role_key():
    assert role_key("ENEMY", "MIDDLE") == "ENEMY:MIDDLE"


def test_default_tracks_enemies_when_no_roles_saved():
    assert default_tracked_keys(_roster(), []) == {
        "ENEMY:Darius", "ENEMY:LeeSin", "ENEMY:Ahri", "ENEMY:Ezreal", "ENEMY:Nautilus"
    }


def test_default_tracks_champs_in_saved_roles():
    # saved preference: enemy mid + enemy jungle -> whoever fills them this game
    assert default_tracked_keys(_roster(), ["ENEMY:MIDDLE", "ENEMY:JUNGLE"]) == {"ENEMY:Ahri", "ENEMY:LeeSin"}


def test_tracked_roles_of_checked_units():
    assert tracked_roles_of(_roster(), {"ENEMY:Ahri", "ENEMY:LeeSin"}) == {"ENEMY:MIDDLE", "ENEMY:JUNGLE"}


# --- games without positions (custom, blind pick) ---------------------------


def _without_positions(*smite):
    """The same game without positions; only the `smite` holders are recognised."""
    r = _roster()
    return replace(r, players=tuple(
        replace(p, position="JUNGLE" if p.champion_key in smite else "") for p in r.players
    ))


ENEMIES = {"ENEMY:Darius", "ENEMY:LeeSin", "ENEMY:Ahri", "ENEMY:Ezreal", "ENEMY:Nautilus"}


def test_without_positions_the_saved_roles_fall_back_to_all_enemies():
    assert default_tracked_keys(_without_positions(), ["ENEMY:MIDDLE", "ENEMY:TOP"]) == ENEMIES
    # Smite tells the jungler only: the mid laner could still be anyone.
    blind = _without_positions("LeeSin", "Khazix")
    assert default_tracked_keys(blind, ["ENEMY:MIDDLE", "ENEMY:JUNGLE"]) == ENEMIES


def test_without_positions_a_jungler_known_by_smite_is_enough():
    blind = _without_positions("LeeSin", "Khazix")
    assert default_tracked_keys(blind, ["ENEMY:JUNGLE"]) == {"ENEMY:LeeSin"}


def test_a_role_nobody_plays_is_not_a_missing_position():
    r = _roster()
    no_mid = replace(r, players=tuple(p for p in r.players if p.position != "MIDDLE"))
    assert default_tracked_keys(no_mid, ["ENEMY:MIDDLE", "ENEMY:TOP"]) == {"ENEMY:Darius"}

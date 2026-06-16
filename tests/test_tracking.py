"""Tests for role-based tracking persistence."""
import json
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

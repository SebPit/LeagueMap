"""The Live Client API reorders allPlayers within a game (the active player is
listed first while loading, and two players once swapped places 23 minutes in
for one poll). The app must treat the same players in another order as the
same game: no new-game reset of the user's picks or of a map he closed."""
from test_game_lifecycle import (  # noqa: F401 (an autouse fixture applies where imported)
    GAME1,
    _make_app,
    free_apps_after_each_test,
)

from leaguemap.gamestate import Roster

# Two enemies swapped places, as in the logged mid-game reorder.
GAME1_REORDERED = Roster(
    players=(GAME1.players[1], GAME1.players[0]) + GAME1.players[2:],
    active_team=GAME1.active_team,
)


def test_mid_game_reorder_keeps_picks_and_a_hidden_map(qapp, tmp_path, monkeypatch):
    app = _make_app(tmp_path, monkeypatch)
    app.show()
    app._on_roster(GAME1)
    # The user hid everyone (a new game would bring all the enemies back) and
    # closed the map.
    for key in app.control_panel.selected_champions():
        app.control_panel.set_champion_checked(key, False)
    app.map_window.hide()

    app._on_roster(GAME1_REORDERED)
    app._on_roster(GAME1)  # and back, a second later

    assert not app.map_window.isVisible()
    assert app.control_panel.selected_champions() == set()
    log = (tmp_path / "leaguemap.log").read_text(encoding="utf-8")
    assert log.count("game roster loaded") == 1
    assert log.count("roster updated mid-game") == 2

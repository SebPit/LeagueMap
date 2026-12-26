"""Role-based tracking: persist *which roles* to track and apply them to whoever
fills those roles in the next game.

A role key is "TEAM:ROLE" (e.g. "ENEMY:MIDDLE"). If no roles are saved we default
to all enemies. Custom and blind-pick games have no positions (at most a jungler
known by Smite): if a saved role can't be found there, the default applies too.
"""
from __future__ import annotations

from .gamestate import unit_key


def role_key(team_label: str, position: str) -> str:
    return f"{team_label}:{position}"


def has_positions(roster) -> bool:
    """Whether every player's role is known, so that ticks can be saved as roles."""
    return all(p.position for p in roster.players)


def roles_unknown(roster, tracked_roles) -> bool:
    """True if a saved role can't be found because players have no position."""
    known = {role_key(roster.label_of(p), p.position) for p in roster.players if p.position}
    return not has_positions(roster) and not known.issuperset(tracked_roles)


def default_tracked_keys(roster, tracked_roles) -> set[str]:
    """Unit keys (team:champion) to track this game given the saved role prefs."""
    if not tracked_roles or roles_unknown(roster, tracked_roles):
        return {
            unit_key(roster.label_of(p), p.champion_key)
            for p in roster.players
            if roster.label_of(p) == "ENEMY"
        }
    wanted = set(tracked_roles)
    return {
        unit_key(roster.label_of(p), p.champion_key)
        for p in roster.players
        if p.position and role_key(roster.label_of(p), p.position) in wanted
    }


def tracked_roles_of(roster, checked_units) -> set[str]:
    """The role keys covered by the currently-checked units (to persist)."""
    checked = set(checked_units)
    return {
        role_key(roster.label_of(p), p.position)
        for p in roster.players
        if p.position and unit_key(roster.label_of(p), p.champion_key) in checked
    }

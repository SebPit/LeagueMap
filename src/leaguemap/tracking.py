"""Role-based tracking: persist *which roles* to track and apply them to whoever
fills those roles in the next game.

A role key is "TEAM:ROLE" (e.g. "ENEMY:MIDDLE"). If no roles are saved we default
to all enemies; if the API doesn't expose positions, role keys are simply unknown
and those champions fall back to the default.
"""
from __future__ import annotations

from .gamestate import unit_key


def role_key(team_label: str, position: str) -> str:
    return f"{team_label}:{position}"


def default_tracked_keys(roster, tracked_roles) -> set[str]:
    """Unit keys (team:champion) to track this game given the saved role prefs."""
    if not tracked_roles:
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

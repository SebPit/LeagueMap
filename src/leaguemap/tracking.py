"""Role-based tracking: persist *which roles* to track and apply them to whoever
fills those roles in the next game.

A role key is "TEAM:ROLE" (e.g. "ENEMY:MIDDLE"). If no roles are saved we default
to all enemies; if the API doesn't expose positions, role keys are simply unknown
and those champions fall back to the default.
"""
from __future__ import annotations


def role_key(team_label: str, position: str) -> str:
    return f"{team_label}:{position}"


def default_tracked_keys(roster, tracked_roles) -> set[str]:
    """Champion keys to track this game given the saved role preferences."""
    labels = roster.team_labels()
    if not tracked_roles:
        return {p.champion_key for p in roster.players if labels.get(p.champion_key) == "ENEMY"}
    wanted = set(tracked_roles)
    return {
        p.champion_key
        for p in roster.players
        if p.position and role_key(labels.get(p.champion_key, ""), p.position) in wanted
    }


def tracked_roles_of(roster, checked_keys) -> set[str]:
    """The role keys covered by the currently-checked champions (to persist)."""
    labels = roster.team_labels()
    checked = set(checked_keys)
    return {
        role_key(labels.get(p.champion_key, ""), p.position)
        for p in roster.players
        if p.champion_key in checked and p.position
    }

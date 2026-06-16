"""Orchestration: decide whether the detector needs updating, and how.

Flow: diff current champions vs the model. If none missing -> up to date. If the
upstream author already ships a model covering them -> pull it. Otherwise ->
retrain locally, warm-started from the current weights.
"""
from __future__ import annotations

from .champions import current_champion_keys, missing_champions, model_champion_keys


def decide_action(missing: list[str], upstream_newer: bool) -> str:
    if not missing:
        return "up_to_date"
    return "pull_upstream" if upstream_newer else "retrain"


def check(model_path, fetch=None) -> list[str]:
    """Champions on the current patch that the model can't classify."""
    return missing_champions(current_champion_keys(fetch=fetch), model_champion_keys(model_path))

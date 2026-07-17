"""Orchestration: decide whether the detector needs updating, and how.

Flow: diff current champions vs the model. If none missing -> up to date. If the
upstream author already ships a model covering them -> pull it. Otherwise ->
retrain locally, warm-started from the current weights.
"""
from __future__ import annotations

from .champions import current_champion_keys, missing_champions, model_champion_keys


def decide_action(missing: list[str], upstream_missing: list[str] | None = None) -> str:
    """Pulling upstream only helps if the published model covers *every* current
    champion; a partial improvement still leaves champions undetectable, so
    anything short of full coverage means retraining locally."""
    if not missing:
        return "up_to_date"
    if upstream_missing is not None and not upstream_missing:
        return "pull_upstream"
    return "retrain"


def check(model_path, fetch=None) -> list[str]:
    """Champions on the current patch that the model can't classify."""
    return missing_champions(current_champion_keys(fetch=fetch), model_champion_keys(model_path))

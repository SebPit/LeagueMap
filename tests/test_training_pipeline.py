"""Tests for the retrain-decision logic."""
from leaguemap.training.pipeline import decide_action


def test_up_to_date_when_nothing_missing():
    assert decide_action(missing=[], upstream_missing=[]) == "up_to_date"
    assert decide_action(missing=[], upstream_missing=["Ambessa"]) == "up_to_date"
    assert decide_action(missing=[], upstream_missing=None) == "up_to_date"


def test_pull_upstream_when_author_covers_all_champs():
    assert decide_action(missing=["Ambessa"], upstream_missing=[]) == "pull_upstream"


def test_retrain_when_upstream_incomplete_or_unknown():
    # Partial upstream coverage still leaves champions undetectable -> retrain.
    assert decide_action(missing=["Ambessa"], upstream_missing=["Ambessa"]) == "retrain"
    assert decide_action(missing=["Ambessa"], upstream_missing=None) == "retrain"

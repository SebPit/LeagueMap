"""Tests for the retrain-decision logic."""
from leaguemap.training.pipeline import decide_action


def test_up_to_date_when_nothing_missing():
    assert decide_action(missing=[], upstream_newer=False) == "up_to_date"
    assert decide_action(missing=[], upstream_newer=True) == "up_to_date"


def test_pull_upstream_when_author_covers_new_champs():
    assert decide_action(missing=["Ambessa"], upstream_newer=True) == "pull_upstream"


def test_retrain_when_new_champs_and_no_upstream_update():
    assert decide_action(missing=["Ambessa"], upstream_newer=False) == "retrain"

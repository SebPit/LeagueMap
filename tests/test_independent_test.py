"""The independent test-set sanity gate: an absolute quality floor on a
fresh-seed, badged synthetic set the model never trained on, checked before the
old-vs-new regression comparison."""
from leaguemap.training.evaluate import is_sane


def _s(recall, precision):
    return {"recall": recall, "precision": precision}


def test_is_sane_passes_a_good_model():
    assert is_sane(_s(0.95, 0.96))


def test_is_sane_fails_low_recall():
    assert not is_sane(_s(0.60, 0.96))


def test_is_sane_fails_low_precision():
    assert not is_sane(_s(0.95, 0.60))


def test_is_sane_thresholds_are_configurable():
    assert is_sane(_s(0.82, 0.82), min_recall=0.80, min_precision=0.80)
    assert not is_sane(_s(0.82, 0.82), min_recall=0.90, min_precision=0.90)


def test_independent_test_uses_a_distinct_seed(monkeypatch):
    """independent_test must generate its own set (not reuse train/regression
    data) and summarize the new model's absolute performance."""
    import leaguemap.training.evaluate as ev

    seen = {}

    def fake_generate(out, n, champs, *, base_path, seed, badge_prob=0.35, **kw):
        seen["seed"] = seed
        seen["badge_prob"] = badge_prob
        return out

    monkeypatch.setattr(ev, "generate_dataset", fake_generate)
    monkeypatch.setattr(ev, "load_samples", lambda *a, **k: [("img", [])])
    monkeypatch.setattr(
        ev, "evaluate_model",
        lambda *a, **k: {"tp": 9, "fn": 1, "fp": 0, "loc_errors": [1.0]},
    )

    stats = ev.independent_test(
        "new.pt", ["Ahri", "Sett", "Zed"], base_path="m.png", out_dir="d",
        n_images=100, seed=999,
    )
    assert seen["seed"] == 999                 # not the train seed (0) or regression seed (123)
    assert seen["badge_prob"] == 0.35          # badged: realistic conditions
    assert stats["recall"] == 0.9

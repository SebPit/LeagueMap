"""Min-delta early-stopping: negligible fitness gains count as no improvement,
so a metric that only creeps in the 5th decimal still stops on time (ultralytics'
built-in resets its patience on ANY increase, however tiny)."""
from leaguemap.training.train import _MinDeltaStopper


def test_stops_after_patience_with_no_improvement():
    s = _MinDeltaStopper(patience=3, min_delta=0.001)
    assert not s.update(1, 0.90)   # first: new best
    assert not s.update(2, 0.90)   # 1 since best
    assert not s.update(3, 0.90)   # 2 since best
    assert s.update(4, 0.90)       # 3 since best -> stop


def test_real_improvement_resets_patience():
    s = _MinDeltaStopper(patience=3, min_delta=0.001)
    s.update(1, 0.90)
    s.update(2, 0.90)
    assert not s.update(3, 0.95)   # clear improvement -> reset
    assert not s.update(4, 0.95)
    assert not s.update(5, 0.95)
    assert s.update(6, 0.95)       # 3 since the epoch-3 best


def test_sub_min_delta_creep_does_not_defer_stop():
    # The exact scenario that fooled the built-in stopper: +0.0001 each epoch,
    # all below min_delta=0.001, so none counts as a real improvement.
    s = _MinDeltaStopper(patience=3, min_delta=0.001)
    assert not s.update(1, 0.9000)
    assert not s.update(2, 0.9001)
    assert not s.update(3, 0.9002)
    assert s.update(4, 0.9003)     # still no >=min_delta gain -> stop at patience


def test_delta_measured_from_best_not_previous():
    # Cumulative creep that eventually exceeds min_delta vs the best DOES reset.
    s = _MinDeltaStopper(patience=5, min_delta=0.001)
    s.update(1, 0.9000)
    s.update(2, 0.9004)
    assert not s.update(3, 0.9011)  # 0.9011 > 0.9000 + 0.001 -> new best, reset


def test_patience_zero_never_stops():
    s = _MinDeltaStopper(patience=0, min_delta=0.001)
    assert not any(s.update(epoch, 0.90) for epoch in range(1, 500))

"""Detection-matching logic for the old-vs-new model comparison."""
from __future__ import annotations

from leaguemap.training.evaluate import match_detections, summarize


def test_near_match_with_case_difference_is_a_true_positive():
    gt = [("FiddleSticks", 100.0, 100.0)]
    dets = [("fiddlesticks", 103.0, 101.0, 0.9)]

    m = match_detections(gt, dets, radius=8.0)

    assert (m["tp"], m["fn"], m["fp"]) == (1, 0, 0)
    assert len(m["loc_errors"]) == 1
    assert m["loc_errors"][0] < 4.0


def test_unmatched_gt_is_fn_and_unmatched_detection_is_fp():
    gt = [("Ahri", 50.0, 50.0), ("Zed", 200.0, 200.0)]
    dets = [("Ahri", 52.0, 50.0, 0.8), ("Lux", 10.0, 10.0, 0.7)]

    m = match_detections(gt, dets, radius=8.0)

    assert (m["tp"], m["fn"], m["fp"]) == (1, 1, 1)


def test_right_name_but_too_far_away_counts_as_both_fn_and_fp():
    gt = [("Ahri", 50.0, 50.0)]
    dets = [("Ahri", 90.0, 90.0, 0.9)]

    m = match_detections(gt, dets, radius=8.0)

    assert (m["tp"], m["fn"], m["fp"]) == (0, 1, 1)


def test_duplicate_detections_greedy_match_nearest_and_leave_extra_as_fp():
    gt = [("Ahri", 50.0, 50.0)]
    dets = [("Ahri", 56.0, 50.0, 0.6), ("Ahri", 51.0, 50.0, 0.9)]

    m = match_detections(gt, dets, radius=8.0)

    assert (m["tp"], m["fn"], m["fp"]) == (1, 0, 1)
    assert m["loc_errors"] == [1.0]


def test_summarize_computes_precision_recall_and_mean_error():
    s = summarize({"tp": 8, "fn": 2, "fp": 4, "loc_errors": [1.0, 3.0]})

    assert s["recall"] == 0.8
    assert s["precision"] == 8 / 12
    assert s["mean_loc_err"] == 2.0


def test_summarize_handles_zero_division():
    s = summarize({"tp": 0, "fn": 0, "fp": 0, "loc_errors": []})

    assert s["recall"] == 0.0
    assert s["precision"] == 0.0
    assert s["mean_loc_err"] == 0.0

"""Tests for detector result parsing and per-game roster masking.

The model emits 170-way champion boxes; we convert them to RawDetections and
keep only champions actually in this match (from the 2999 API roster). The
roster mask is what turns a noisy 170-way detector into a robust read.
"""
from pathlib import Path

import pytest

from leaguemap.detector import Detector, RawDetection, filter_to_roster, parse_detections

NAMES = {0: "Aatrox", 1: "Ahri", 2: "Amumu", 3: "Veigar"}

_MODEL = Path("data/models/boboyes/yolo11n-minimap.pt")
_SAMPLE = Path("reference/DeeperLeague/example_cropped_image.png")


def test_parse_detections_maps_class_ids_to_champion_keys():
    dets = parse_detections(
        class_ids=[0, 2],
        centers=[(10.0, 20.0), (30.0, 40.0)],
        confidences=[0.9, 0.7],
        names=NAMES,
    )
    assert [d.champion_key for d in dets] == ["Aatrox", "Amumu"]
    assert dets[0].center_px == (10.0, 20.0)
    assert dets[1].confidence == 0.7


def test_filter_to_roster_drops_off_roster_champions():
    dets = [
        RawDetection("Aatrox", (10.0, 20.0), 0.9),
        RawDetection("Veigar", (30.0, 40.0), 0.43),  # not in this game
        RawDetection("Amumu", (50.0, 60.0), 0.8),
    ]
    kept = filter_to_roster(dets, allowed_keys={"Aatrox", "Amumu", "Ahri"})
    assert [d.champion_key for d in kept] == ["Aatrox", "Amumu"]


def test_filter_to_roster_is_case_insensitive_and_canonicalizes():
    dets = [RawDetection("FiddleSticks", (10.0, 20.0), 0.9)]
    kept = filter_to_roster(dets, allowed_keys={"Fiddlesticks", "Ahri"})
    assert [d.champion_key for d in kept] == ["Fiddlesticks"]  # matched + canonicalized


@pytest.mark.skipif(
    not _MODEL.exists() or not _SAMPLE.exists(), reason="pretrained model / sample frame not present"
)
def test_detector_returns_only_roster_champions_on_real_frame():
    import cv2

    try:
        detector = Detector(_MODEL, conf=0.25)
    except Exception as exc:  # ultralytics/torch unavailable
        pytest.skip(f"detector unavailable: {exc}")

    img = cv2.imread(str(_SAMPLE))
    roster = {"Amumu", "Aatrox", "Sivir", "Vladimir", "Kled"}
    found = {d.champion_key for d in detector.detect(img, allowed_keys=roster)}

    assert found <= roster                          # nothing off-roster leaks through
    assert {"Amumu", "Aatrox", "Sivir"} <= found    # the high-confidence ones survive

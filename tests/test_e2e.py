"""Full-stack integration: real frame + real model through the whole engine.

Treats a real minimap sample as the captured crop, runs the actual YOLO11
detector through the PerceptionEngine, and asserts the produced WorldState has
only roster champions, each at plausible Summoner's Rift world coordinates.
Skips cleanly when the model/sample aren't present.
"""
from pathlib import Path

import pytest

_MODEL = Path("data/models/boboyes/yolo11n-minimap.pt")
_SAMPLE = Path("reference/DeeperLeague/example_cropped_image.png")

pytestmark = pytest.mark.skipif(
    not _MODEL.exists() or not _SAMPLE.exists(), reason="pretrained model / sample frame not present"
)

# Generous SR world bounds for a sanity check (min -120, max ~14980, plus slack).
WORLD_LO, WORLD_HI = -250.0, 15200.0


def test_full_engine_produces_roster_world_positions_on_real_frame():
    import cv2

    from leaguemap.calibration import MinimapGeometry
    from leaguemap.capture import ImageCaptureSource
    from leaguemap.detector import Detector
    from leaguemap.engine import PerceptionEngine

    try:
        detector = Detector(_MODEL, conf=0.25)
    except Exception as exc:  # ultralytics/torch unavailable
        pytest.skip(f"detector unavailable: {exc}")

    sample = cv2.imread(str(_SAMPLE))
    h, w = sample.shape[:2]
    # Treat the sample itself as the captured minimap crop.
    geometry = MinimapGeometry(
        corners_screen=[(0, 0), (w, 0), (w, h), (0, h)], canonical_size=256
    )
    roster = {"Amumu", "Aatrox", "Sivir", "Vladimir", "Kled"}
    team_of = {"Amumu": "ALLY", "Aatrox": "ALLY", "Sivir": "ENEMY", "Vladimir": "ENEMY", "Kled": "ENEMY"}

    engine = PerceptionEngine(
        ImageCaptureSource([sample]), detector, geometry, team_of=team_of
    )
    ws = engine.step(game_time=600.0, roster_keys=roster)

    assert ws is not None
    found = set(ws.sightings)
    assert found <= roster                          # roster mask holds end-to-end
    assert {"Amumu", "Aatrox", "Sivir"} <= found    # the confident ones come through
    for s in ws.sightings.values():
        wx, wy = s.world_xy
        assert WORLD_LO <= wx <= WORLD_HI
        assert WORLD_LO <= wy <= WORLD_HI
        assert s.is_live is True
        assert s.team in {"ALLY", "ENEMY"}

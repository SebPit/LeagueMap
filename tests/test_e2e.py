"""Full-stack integration: real frame + real model through the whole engine.

Treats a real minimap sample as the captured crop, runs the actual YOLO11
detector through the PerceptionEngine, and asserts the produced WorldState has
only roster champions, each at plausible Summoner's Rift world coordinates.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_MODEL = _ROOT / "data/models/boboyes/yolo11n-minimap.pt"
_SAMPLE = _ROOT / "assets/sample_minimap.png"

# Generous SR world bounds for a sanity check (min -120, max ~14980, plus slack).
WORLD_LO, WORLD_HI = -250.0, 15200.0


def test_full_engine_produces_roster_world_positions_on_real_frame():
    import cv2

    from leaguemap.calibration import MinimapGeometry
    from leaguemap.capture import ImageCaptureSource
    from leaguemap.detector import Detector
    from leaguemap.engine import PerceptionEngine

    assert _MODEL.exists() and _SAMPLE.exists()  # both are part of the repository
    detector = Detector(_MODEL, conf=0.25)
    sample = cv2.imread(str(_SAMPLE))
    h, w = sample.shape[:2]
    # Treat the sample itself as the captured minimap crop.
    geometry = MinimapGeometry(
        corners_screen=[(0, 0), (w, 0), (w, h), (0, h)], canonical_size=256
    )
    roster = {"Amumu", "Aatrox", "Sivir", "Vladimir", "Kled"}

    engine = PerceptionEngine(ImageCaptureSource([sample]), detector, geometry)
    ws = engine.step(game_time=600.0, roster_keys=roster)

    assert ws is not None
    found = {s.champion_key for s in ws.sightings.values()}
    assert found <= roster                          # roster mask holds end-to-end
    assert {"Amumu", "Aatrox", "Sivir"} <= found    # the confident ones come through
    for s in ws.sightings.values():
        wx, wy = s.world_xy
        assert WORLD_LO <= wx <= WORLD_HI
        assert WORLD_LO <= wy <= WORLD_HI
        assert s.is_live is True
        assert s.team in {"ALLY", "ENEMY"}


def test_dev_mode_shows_every_champion_on_the_sample(qapp, tmp_path, monkeypatch):
    import leaguemap.app as app_mod
    from leaguemap.__main__ import DEFAULT_BACKGROUND, DEFAULT_MODEL, DEFAULT_SAMPLE
    from leaguemap.view import build_render_items

    sys.path.insert(0, str(Path(__file__).parent))
    from test_game_lifecycle import FakeAnnouncer

    monkeypatch.setattr(app_mod, "LOG_FILE", tmp_path / "leaguemap.log")
    monkeypatch.setattr(app_mod, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(app_mod, "VoiceAnnouncer", FakeAnnouncer)
    monkeypatch.setattr(app_mod.LeagueMapApp, "_sweep_training_scratch", lambda self: None)
    app = app_mod.build_dev_app(
        _ROOT / DEFAULT_MODEL, _ROOT / DEFAULT_SAMPLE, str(_ROOT / DEFAULT_BACKGROUND)
    )
    app._icon_prefetch = None  # no downloads

    app.controller.tick()

    window = app.map_window
    items = build_render_items(window._ws, window._mapper(0, 0, 500), window._tracked, window._max_age)
    shown = {i.champion_key for i in items}
    assert shown == {s.champion_key for s in window._ws.sightings.values()}
    assert shown == {"Kled", "Amumu", "Vladimir", "Sivir", "Gwen", "Aatrox"}
    assert not window._bg.isNull()

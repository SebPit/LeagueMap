"""Model discovery, config persistence, runtime detector swap, device pick,
and the control-panel model dropdown."""
from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from leaguemap.app_config import available_models, load_config, save_config
from leaguemap.controller import Controller
from leaguemap.detector import Detector
from leaguemap.gamestate import PlayerEntry, Roster


# --- available_models -------------------------------------------------------


def test_available_models_finds_loadable_pt_only(tmp_path):
    boboyes = tmp_path / "boboyes"
    boboyes.mkdir()
    (boboyes / "yolo11s-minimap.pt").write_bytes(b"m")
    (boboyes / "yolo11n-minimap.pt").write_bytes(b"m")
    (boboyes / "yolo11s-minimap.orig.pt").write_bytes(b"m")  # loadable backup
    (boboyes / "yolo11s-minimap.pt.orig").write_bytes(b"m")  # legacy: YOLO can't load it
    retr = tmp_path / "retrained" / "minimap" / "weights"
    retr.mkdir(parents=True)
    (retr / "best.pt").write_bytes(b"m")
    cache = boboyes / ".cache" / "huggingface"
    cache.mkdir(parents=True)
    (cache / "stray.pt").write_bytes(b"m")

    models = available_models(tmp_path)

    names = [m.rsplit("/", 1)[-1] for m in models]
    assert "yolo11s-minimap.pt" in names
    assert "yolo11n-minimap.pt" in names
    assert "yolo11s-minimap.orig.pt" in names
    assert "best.pt" in names
    assert "stray.pt" not in names  # .cache is internal
    assert "yolo11s-minimap.pt.orig" not in names  # would crash YOLO's suffix check
    assert models == sorted(models)


def test_available_models_missing_root_is_empty(tmp_path):
    assert available_models(tmp_path / "nope") == []


# --- config persistence -----------------------------------------------------


def test_model_path_round_trips_through_config(tmp_path):
    cfg_file = tmp_path / "config.json"
    cfg = load_config(cfg_file)
    assert cfg["model_path"] is None

    cfg["model_path"] = "data/models/boboyes/yolo11s-minimap.pt"
    save_config(cfg_file, cfg)

    assert load_config(cfg_file)["model_path"] == "data/models/boboyes/yolo11s-minimap.pt"


# --- Controller.set_detector ------------------------------------------------


class _FakeGeometry:
    canonical_size = 256

    def coord_mapper(self):
        return None

    def capture_rect(self):
        return (0, 0, 10, 10)


def _roster():
    players = [PlayerEntry("Ahri", "Ahri", "CHAOS", "E0", position="MIDDLE")]
    return Roster(players=tuple(players), active_team="ORDER")


def test_set_detector_swaps_engine_on_next_tick():
    captures = []

    def capture_factory(_geom):
        captures.append(object())
        return SimpleNamespace(grab=lambda: None)

    det1, det2 = object(), object()
    roster = _roster()
    c = Controller(
        det1, _FakeGeometry(), lambda: (10.0, roster), capture_factory,
        on_world_state=lambda *a: None,
    )
    c.tick()
    assert c._engine.detector is det1

    c.set_detector(det2)
    assert c.detector is det2

    c.tick()
    assert c._engine.detector is det2
    assert len(captures) == 2


# --- Detector device selection ---------------------------------------------


def _stub_ml(monkeypatch, cuda_available: bool, cuda_works: bool = True):
    class StubYOLO:
        def __init__(self, path):
            self.names = {0: "Ahri"}

        def predict(self, image, *, device, **kw):
            assert image.shape == (256, 256, 3) and not image.any()
            if device != "cpu" and not cuda_works:
                raise RuntimeError("CUDA error: no kernel image is available for execution on the device")
            empty = SimpleNamespace(tolist=lambda: [])
            return [SimpleNamespace(boxes=SimpleNamespace(cls=empty, xywh=empty, conf=empty))]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=StubYOLO))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda_available)),
    )


def test_detector_defaults_to_gpu_when_available(monkeypatch):
    _stub_ml(monkeypatch, cuda_available=True)
    assert Detector("x.pt").device == 0


def test_detector_defaults_to_cpu_without_cuda(monkeypatch):
    _stub_ml(monkeypatch, cuda_available=False)
    assert Detector("x.pt").device == "cpu"


def test_detector_falls_back_to_cpu_when_the_gpu_cannot_run_the_model(monkeypatch, caplog):
    # An old card: torch reports CUDA, but the installed build has no kernels for it.
    _stub_ml(monkeypatch, cuda_available=True, cuda_works=False)
    det = Detector("x.pt")
    assert det.device == "cpu"
    assert "no kernel image" in caplog.text
    assert det.detect(np.zeros((256, 256, 3), np.uint8)) == []


def test_detector_honours_explicit_device(monkeypatch):
    _stub_ml(monkeypatch, cuda_available=True)
    assert Detector("x.pt", device="cpu").device == "cpu"


# --- ControlPanel dropdown --------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


def test_model_dropdown_selection_and_signal(qapp):
    from leaguemap.control_panel import ControlPanel

    panel = ControlPanel()
    fired = []
    panel.model_changed.connect(lambda: fired.append(1))

    panel.set_models(
        ["data/models/boboyes/yolo11s-minimap.pt", "data/models/boboyes/yolo11s-minimap.orig.pt"],
        current="data/models/boboyes/yolo11s-minimap.orig.pt",
    )
    assert panel.selected_model() == "data/models/boboyes/yolo11s-minimap.orig.pt"
    assert not fired  # programmatic populate must not trigger a model reload

    panel.model_combo.setCurrentIndex(0)
    assert panel.selected_model() == "data/models/boboyes/yolo11s-minimap.pt"
    assert fired


def test_model_label_marks_orig_backup_as_original():
    from leaguemap.app_config import model_display_label

    assert model_display_label("data/models/boboyes/yolo11s-minimap.orig.pt") == (
        "boboyes/yolo11s-minimap (original)"
    )
    assert model_display_label("data/models/boboyes/yolo11s-minimap.pt") == "boboyes/yolo11s-minimap.pt"


# --- _install_model backup naming ------------------------------------------


def test_install_model_backs_up_original_as_loadable_pt(tmp_path, monkeypatch):
    import leaguemap.training.__main__ as tm

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "m.pt").write_bytes(b"old")
    monkeypatch.setattr(tm, "MODELS_DIR", str(models_dir))
    src = tmp_path / "new.pt"
    src.write_bytes(b"new")

    out = tm._install_model(src, name="m.pt")

    assert out.read_bytes() == b"new"
    assert (models_dir / "m.orig.pt").read_bytes() == b"old"

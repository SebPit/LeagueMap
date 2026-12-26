"""A Windows user folder can be called Sean O'Brien, and all training paths are below it.
Ultralytics takes the ' out of the path of a model file, and then doesn't find it."""
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from leaguemap.detector import Detector
from leaguemap.training.champions import model_champion_keys
from leaguemap.training.evaluate import evaluate_model
from leaguemap.training.train import train

MODEL = Path(__file__).resolve().parents[1] / "data/models/boboyes/yolo11n-minimap.pt"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """That folder, and ultralytics as it is after its import."""
    from ultralytics.utils import downloads

    monkeypatch.setattr(downloads, "attempt_download_asset", downloads.attempt_download_asset)
    # It looks for a file it doesn't find on GitHub.
    monkeypatch.setattr(downloads, "get_github_assets", lambda *args: ("", []))
    home = tmp_path / "Sean O'Brien"
    home.mkdir()
    return home


@pytest.mark.parametrize("load", [
    model_champion_keys,
    lambda path: evaluate_model(path, []),
    lambda path: Detector(path, device="cpu"),
])
def test_a_model_below_that_folder_loads(home, load):
    assert load(shutil.copy2(MODEL, home / "m.pt"))


def test_a_training_finds_its_model_again_after_the_last_epoch(home, monkeypatch):
    """It failed only then, after hours, and the clean-up deleted the finished model."""
    from ultralytics import YOLO
    from ultralytics.nn.tasks import torch_safe_load

    def _train(self, *, project, name, **kw):
        best = Path(project) / name / "weights" / "best.pt"
        best.parent.mkdir(parents=True)
        shutil.copy2(MODEL, best)
        self.trainer = SimpleNamespace(save_dir=best.parent.parent)
        torch_safe_load(best)  # as the real one does, for its last validation

    monkeypatch.setattr(YOLO, "train", _train)
    for run in ("a", "b"):
        assert train("data.yaml", MODEL, out_dir=home / run).exists()


def test_other_paths_leave_ultralytics_alone(home, tmp_path):
    from ultralytics.utils import downloads

    before = downloads.attempt_download_asset
    model_champion_keys(shutil.copy2(MODEL, tmp_path / "m.pt"))
    assert downloads.attempt_download_asset is before

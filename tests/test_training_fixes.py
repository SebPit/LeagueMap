"""Retraining-pipeline regressions: the weights path train() reports, the
train/val split of the synthetic dataset, and the upstream-coverage decision."""
from __future__ import annotations

import io
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from leaguemap.icons import ChampionIcons
from leaguemap.training.pipeline import decide_action
from leaguemap.training.synth import generate_dataset
from leaguemap.training.train import train


# --- decide_action: pulling upstream is only enough if it covers EVERY champion ---


def test_up_to_date_when_nothing_missing():
    assert decide_action([], upstream_missing=None) == "up_to_date"


def test_pull_upstream_when_upstream_covers_everything():
    assert decide_action(["Locke", "Yunara", "Zaahen"], upstream_missing=[]) == "pull_upstream"


def test_partial_upstream_coverage_still_retrains():
    # Upstream knowing 2 of the 3 new champions must NOT short-circuit the retrain.
    assert decide_action(["Locke", "Yunara", "Zaahen"], upstream_missing=["Zaahen"]) == "retrain"


def test_unavailable_upstream_retrains():
    assert decide_action(["Locke"], upstream_missing=None) == "retrain"


# --- train(): must report the checkpoint where ultralytics actually wrote it ---


def _stub_ultralytics(monkeypatch, tmp_path, recorded):
    class StubTrainer:
        def __init__(self, save_dir):
            self.save_dir = save_dir

    class StubYOLO:
        def __init__(self, weights):
            recorded["weights"] = weights
            self.trainer = None
            recorded["callbacks"] = []

        def add_callback(self, event, cb):
            recorded["callbacks"].append(event)

        def train(self, **kwargs):
            recorded["kwargs"] = kwargs
            # Ultralytics picks its own run dir (e.g. it prefixes runs/detect/ when
            # the project path is relative) — emulate that drift here.
            actual = tmp_path / "ultralytics-chose-this" / "minimap"
            (actual / "weights").mkdir(parents=True)
            (actual / "weights" / "best.pt").write_bytes(b"ckpt")
            self.trainer = StubTrainer(str(actual))

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=StubYOLO))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
    )


def test_train_returns_the_checkpoint_the_trainer_wrote(tmp_path, monkeypatch):
    recorded = {}
    _stub_ultralytics(monkeypatch, tmp_path, recorded)

    best = train(tmp_path / "data.yaml", "base.pt", epochs=1)

    assert best == tmp_path / "ultralytics-chose-this" / "minimap" / "weights" / "best.pt"
    assert best.exists()


def test_train_passes_an_absolute_project_dir(tmp_path, monkeypatch):
    recorded = {}
    _stub_ultralytics(monkeypatch, tmp_path, recorded)

    train(tmp_path / "data.yaml", "base.pt", epochs=1)

    assert Path(recorded["kwargs"]["project"]).is_absolute()


# --- generate_dataset: a real held-out val split, not val == train ---


def _fake_fetch(url: str) -> bytes:
    if url.endswith("versions.json"):
        return b'["16.14.1"]'
    if url.endswith("champion.json"):
        return json.dumps({"data": {"Ahri": {}, "Locke": {}, "Zaahen": {}}}).encode()
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 40, 40)).save(buf, format="PNG")
    return buf.getvalue()


def test_generated_dataset_has_disjoint_train_and_val_splits(tmp_path):
    base = tmp_path / "map.png"
    Image.new("RGB", (128, 128), (20, 60, 20)).save(base)
    icons = ChampionIcons(cache_dir=tmp_path / "icons", fetch=_fake_fetch)

    out = generate_dataset(
        tmp_path / "ds", 20, ["Ahri", "Locke", "Zaahen"], base_path=base, icons=icons, seed=1
    )

    yaml_text = (out / "data.yaml").read_text()
    assert "train: images/train" in yaml_text
    assert "val: images/val" in yaml_text
    train_imgs = {p.name for p in (out / "images" / "train").glob("*.jpg")}
    val_imgs = {p.name for p in (out / "images" / "val").glob("*.jpg")}
    assert train_imgs and val_imgs
    assert len(train_imgs) + len(val_imgs) == 20
    assert not (train_imgs & val_imgs)
    for split, names in (("train", train_imgs), ("val", val_imgs)):
        for n in names:
            label = out / "labels" / split / n.replace(".jpg", ".txt")
            assert label.exists()


def test_regeneration_removes_stale_files_from_previous_runs(tmp_path):
    # A rerun with a different -n (or after a roster change) must not keep old
    # files: same-name leftovers leak between splits (fixed seed) or carry
    # shifted class indices.
    base = tmp_path / "map.png"
    Image.new("RGB", (128, 128), (20, 60, 20)).save(base)
    icons = ChampionIcons(cache_dir=tmp_path / "icons", fetch=_fake_fetch)
    out_dir = tmp_path / "ds"
    stale_img = out_dir / "images" / "train" / "999999.jpg"
    stale_lbl = out_dir / "labels" / "train" / "999999.txt"
    stale_img.parent.mkdir(parents=True)
    stale_lbl.parent.mkdir(parents=True)
    stale_img.write_bytes(b"stale")
    stale_lbl.write_text("0 0.5 0.5 0.1 0.1\n")

    generate_dataset(out_dir, 10, ["Ahri", "Locke", "Zaahen"], base_path=base, icons=icons)

    assert not stale_img.exists()
    assert not stale_lbl.exists()


def test_cli_defaults_match_the_validated_training_run():
    # 40k images @ 60 epochs is what the 2026-07-17 retrain validated; keep it.
    from leaguemap.training.__main__ import _build_parser

    p = _build_parser()
    assert p.parse_args(["update"]).num == 40000
    assert p.parse_args(["update"]).epochs == 60
    assert p.parse_args(["generate"]).num == 40000


def test_generate_rejects_too_few_images_for_a_split(tmp_path):
    base = tmp_path / "map.png"
    Image.new("RGB", (128, 128), (20, 60, 20)).save(base)
    icons = ChampionIcons(cache_dir=tmp_path / "icons", fetch=_fake_fetch)

    with pytest.raises(ValueError, match="n_images"):
        generate_dataset(tmp_path / "ds", 1, ["Ahri", "Locke", "Zaahen"], base_path=base, icons=icons)

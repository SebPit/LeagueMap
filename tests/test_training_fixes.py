"""Retraining-pipeline regressions: the weights path train() reports, the
train/val split of the synthetic dataset, and the upstream-coverage decision."""
from __future__ import annotations

import io
import json
import sys
import types
from pathlib import Path

import pytest
import yaml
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


@pytest.mark.parametrize("user", ["José", "Łukasz", "a #1", "Sean O'Brien", "\U0001F3AE"])
def test_data_yaml_names_a_folder_of_any_name(tmp_path, monkeypatch, user):
    """Windows writes text files in its own code page by default, but ultralytics reads
    this one as UTF-8 and skips what isn't: it then looked for the images in C:/Users/Jos."""
    base = tmp_path / "map.png"
    Image.new("RGB", (128, 128), (20, 60, 20)).save(base)
    icons = ChampionIcons(cache_dir=tmp_path / "icons", fetch=_fake_fetch)
    monkeypatch.setattr(io, "text_encoding", lambda encoding, *a: encoding or "cp1252")

    out = generate_dataset(
        tmp_path / user / "ds", 4, ["Ahri", "Locke", "Zaahen"], base_path=base, icons=icons
    )

    read = (out / "data.yaml").read_bytes().decode("utf-8", errors="ignore")
    assert yaml.safe_load(read)["path"] == out.resolve().as_posix()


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


# --- generate_dataset: a champion without an icon would never be learned ------


def _labels(dataset):
    """The class index of every label in the dataset."""
    return {
        int(line.split()[0])
        for path in (dataset / "labels").rglob("*.txt") for line in path.read_text().splitlines()
    }


@pytest.fixture
def small_dataset(tmp_path, monkeypatch):
    """generate_dataset() for four champions; `waits` has the pauses between downloads."""
    import leaguemap.icons as icons_mod
    import leaguemap.training.synth as synth

    Image.new("RGB", (128, 128), (20, 60, 20)).save(tmp_path / "map.png")
    waits = []
    monkeypatch.setattr(synth, "time", types.SimpleNamespace(sleep=waits.append))
    monkeypatch.setattr(icons_mod, "_ASK_AGAIN_SEC", 0.0)

    def _generate(fetch):
        icons = ChampionIcons(cache_dir=tmp_path / "icons", fetch=fetch)
        champions = ["Ahri", "Locke", "Zaahen", "Zed"]
        return generate_dataset(
            tmp_path / "ds", 20, champions, base_path=tmp_path / "map.png", icons=icons
        )

    _generate.waits = waits
    return _generate


def test_an_icon_that_fails_once_is_downloaded_again(small_dataset):
    failed = []

    def _fetch(url):
        if url.endswith("Ahri.png") and not failed:
            failed.append(url)
            raise ConnectionError("no answer")
        return _fake_fetch(url)

    dataset = small_dataset(_fetch)
    assert _labels(dataset) == {0, 1, 2, 3}
    assert len(small_dataset.waits) == 1
    # Which images a run gets must not depend on the order of the downloads.
    images = {p.name: p.read_bytes() for p in dataset.rglob("*.jpg")}
    again = small_dataset(_fake_fetch)
    assert images == {p.name: p.read_bytes() for p in again.rglob("*.jpg")}


def test_a_champion_without_an_icon_ends_the_run(small_dataset):
    def _fetch(url):
        if url.endswith("Zaahen.png"):
            raise ConnectionError("no answer")
        return _fake_fetch(url)

    with pytest.raises(RuntimeError) as failed:
        small_dataset(_fetch)
    assert str(failed.value) == "no icon for 1 champion(s) (ConnectionError: no answer): ['Zaahen']"


def test_without_a_connection_the_checks_use_the_icons_on_disk(small_dataset):
    """They start hours after the training images were made, with the same champions."""
    def _offline(url):
        raise ConnectionError("no answer")

    small_dataset(_fake_fetch)
    assert _labels(small_dataset(_offline)) == {0, 1, 2, 3}
    assert small_dataset.waits == []

"""After training, periodic epoch checkpoints are pruned to save disk — only
best.pt (and last.pt, for resume/warm-start) are kept."""
from pathlib import Path

from leaguemap.training.train import prune_checkpoints


def _mk(weights_dir, names):
    weights_dir.mkdir(parents=True)
    for n in names:
        (weights_dir / n).write_bytes(b"x" * 10)


def test_prune_removes_periodic_keeps_best_and_last(tmp_path):
    wdir = tmp_path / "minimap" / "weights"
    _mk(wdir, ["best.pt", "last.pt", "epoch0.pt", "epoch5.pt", "epoch10.pt"])

    removed = prune_checkpoints(tmp_path / "minimap")

    assert (wdir / "best.pt").exists()
    assert (wdir / "last.pt").exists()
    assert not (wdir / "epoch0.pt").exists()
    assert not (wdir / "epoch5.pt").exists()
    assert not (wdir / "epoch10.pt").exists()
    assert removed == 3


def test_prune_is_safe_when_no_periodic_checkpoints(tmp_path):
    wdir = tmp_path / "minimap" / "weights"
    _mk(wdir, ["best.pt", "last.pt"])
    assert prune_checkpoints(tmp_path / "minimap") == 0
    assert (wdir / "best.pt").exists()


def test_prune_tolerates_missing_dir(tmp_path):
    assert prune_checkpoints(tmp_path / "nope") == 0


def test_a_checkpoint_in_use_is_left_and_does_not_end_the_run(tmp_path, monkeypatch):
    """A virus scanner can hold it open on Windows; the training is done by then."""
    wdir = tmp_path / "minimap" / "weights"
    _mk(wdir, ["best.pt", "epoch0.pt", "epoch5.pt", "epoch10.pt"])
    unlink = Path.unlink

    def _unlink(self, *args, **kw):
        if self.name == "epoch5.pt":
            raise PermissionError(13, "in use by another process", str(self))
        unlink(self, *args, **kw)

    monkeypatch.setattr(Path, "unlink", _unlink)
    assert prune_checkpoints(tmp_path / "minimap") == 2
    assert sorted(p.name for p in wdir.iterdir()) == ["best.pt", "epoch5.pt"]

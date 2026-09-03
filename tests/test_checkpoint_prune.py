"""After training, periodic epoch checkpoints are pruned to save disk — only
best.pt (and last.pt, for resume/warm-start) are kept."""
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

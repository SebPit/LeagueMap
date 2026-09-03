"""Fine-tune the YOLO minimap detector, warm-started from existing weights."""
from __future__ import annotations

from pathlib import Path

from . import DEFAULT_PATIENCE

# Checkpoints worth keeping after a run: the selected best, and last for resume.
_KEEP_CHECKPOINTS = ("best.pt", "last.pt")


def prune_checkpoints(save_dir, keep=_KEEP_CHECKPOINTS) -> int:
    """Delete periodic epoch*.pt checkpoints, keeping only `keep`.

    Periodic checkpoints (save_period) are insurance DURING training; once the
    best is chosen they are pure disk cost (~20-57 MB each). Returns how many
    were removed. Tolerant of a missing weights dir."""
    wdir = Path(save_dir) / "weights"
    if not wdir.is_dir():
        return 0
    removed = 0
    for pt in wdir.glob("epoch*.pt"):
        if pt.name not in keep:
            pt.unlink()
            removed += 1
    return removed


def train(dataset_yaml, base_weights, *, out_dir="data/models/retrained", epochs=60, imgsz=256,
          device=None, workers=None, prune=True, **overrides):
    """Warm-start from base_weights and fine-tune on the synthetic dataset.

    Returns the path to the best checkpoint. Extra keyword args are forwarded
    to ultralytics model.train() verbatim (they win over our defaults). With
    prune=True the periodic epoch checkpoints are deleted afterward (best/last
    kept)."""
    import os

    from ultralytics import YOLO

    if device is None:  # GPU when present, else fall back to CPU instead of crashing
        import torch

        device = 0 if torch.cuda.is_available() else "cpu"

    if workers is None:
        # Windows' spawn-based DataLoader workers stall this pipeline (a 1-epoch run
        # hung for 20+ min at workers=8 but took ~20 s at workers=0), so load in the
        # main process on Windows. Linux/WSL can parallelize safely.
        workers = 0 if os.name == "nt" else 8

    model = YOLO(str(base_weights))  # warm start from the current weights
    train_args = dict(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=imgsz,
        device=device,
        workers=workers,
        # Absolute path: ultralytics >=8.4 relocates relative project dirs under runs/detect/.
        project=str(Path(out_dir).resolve()),
        name="minimap",
        exist_ok=True,
        # Fine-tune recipe (EMA, AMP and close_mosaic are ultralytics defaults):
        cos_lr=True,               # cosine LR decay instead of linear
        save_period=5,             # periodic epoch checkpoints alongside best/last
        patience=DEFAULT_PATIENCE,  # early-stop a plateaued run instead of burning GPU-hours
    )
    train_args.update(overrides)
    model.train(**train_args)
    # The trainer's save_dir is authoritative for where weights actually landed.
    save_dir = Path(model.trainer.save_dir)
    if prune:
        prune_checkpoints(save_dir)
    return save_dir / "weights" / "best.pt"

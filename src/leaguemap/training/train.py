"""Fine-tune the YOLO minimap detector, warm-started from existing weights."""
from __future__ import annotations

from pathlib import Path


def train(dataset_yaml, base_weights, *, out_dir="data/models/retrained", epochs=60, imgsz=256,
          device=None, workers=None, **overrides):
    """Warm-start from base_weights and fine-tune on the synthetic dataset.

    Returns the path to the best checkpoint. Extra keyword args are forwarded
    to ultralytics model.train() verbatim (they win over our defaults).
    """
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
        cos_lr=True,       # cosine LR decay instead of linear
        save_period=5,     # periodic epoch checkpoints alongside best/last
        patience=15,       # early-stop a plateaued run instead of burning GPU-hours
    )
    train_args.update(overrides)
    model.train(**train_args)
    # The trainer's save_dir is authoritative for where weights actually landed.
    return Path(model.trainer.save_dir) / "weights" / "best.pt"

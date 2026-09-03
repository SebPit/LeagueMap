"""Fine-tune the YOLO minimap detector, warm-started from existing weights."""
from __future__ import annotations

from pathlib import Path


def train(dataset_yaml, base_weights, *, out_dir="data/models/retrained", epochs=60, imgsz=256,
          device=None, workers=None):
    """Warm-start from base_weights and fine-tune on the synthetic dataset.

    Returns the path to the best checkpoint.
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
    model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=imgsz,
        device=device,
        workers=workers,
        # Absolute path: ultralytics >=8.4 relocates relative project dirs under runs/detect/.
        project=str(Path(out_dir).resolve()),
        name="minimap",
        exist_ok=True,
    )
    # The trainer's save_dir is authoritative for where weights actually landed.
    return Path(model.trainer.save_dir) / "weights" / "best.pt"

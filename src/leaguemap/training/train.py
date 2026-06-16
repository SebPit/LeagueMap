"""Fine-tune the YOLO minimap detector, warm-started from existing weights."""
from __future__ import annotations

from pathlib import Path


def train(dataset_yaml, base_weights, *, out_dir="data/models/retrained", epochs=60, imgsz=256, device=0):
    """Warm-start from base_weights and fine-tune on the synthetic dataset.

    Returns the path to the best checkpoint.
    """
    from ultralytics import YOLO

    model = YOLO(str(base_weights))  # warm start from the current weights
    model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=imgsz,
        device=device,
        project=str(out_dir),
        name="minimap",
        exist_ok=True,
    )
    return Path(out_dir) / "minimap" / "weights" / "best.pt"

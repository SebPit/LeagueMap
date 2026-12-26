"""Fine-tune the YOLO minimap detector, warm-started from existing weights."""
from __future__ import annotations

from pathlib import Path

from ..yolo import load_yolo
from . import DEFAULT_MIN_DELTA, DEFAULT_PATIENCE

# Checkpoints worth keeping after a run: the selected best, and last for resume.
_KEEP_CHECKPOINTS = ("best.pt", "last.pt")


class _MinDeltaStopper:
    """Early-stop helper: negligible fitness gains count as no improvement.

    Ultralytics' built-in EarlyStopping resets its patience window on ANY fitness
    increase, even 1e-5, so a metric that keeps inching up in the 5th decimal can
    defer stopping far past the point of real convergence. This treats gains below
    `min_delta` as noise and reports "stop" after `patience` epochs without a real
    improvement. It only ever stops EARLIER than the built-in stopper, and never
    affects which checkpoint is kept (the trainer selects best.pt itself)."""

    def __init__(self, patience: int, min_delta: float) -> None:
        self.patience = patience or float("inf")  # 0 = never stop, as in ultralytics
        self.min_delta = min_delta
        self.best = None
        self.best_epoch = 0

    def update(self, epoch: int, fitness: float) -> bool:
        if self.best is None or fitness > self.best + self.min_delta:
            self.best, self.best_epoch = fitness, epoch
            return False
        return (epoch - self.best_epoch) >= self.patience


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
            try:
                pt.unlink()
            except OSError:  # in use, e.g. by a virus scanner: no reason to fail now
                continue
            removed += 1
    return removed


def train(dataset_yaml, base_weights, *, out_dir="data/models/retrained", epochs=60, imgsz=256,
          device=None, workers=None, prune=True, min_delta=DEFAULT_MIN_DELTA, **overrides):
    """Warm-start from base_weights and fine-tune on the synthetic dataset.

    Returns the path to the best checkpoint. Extra keyword args are forwarded
    to ultralytics model.train() verbatim (they win over our defaults). With
    prune=True the periodic epoch checkpoints are deleted afterward (best/last
    kept). min_delta adds noise-aware early stopping on top of ultralytics'
    built-in stopper (set min_delta=0 to disable)."""
    import os

    if device is None:  # GPU when present, else fall back to CPU instead of crashing
        import torch

        device = 0 if torch.cuda.is_available() else "cpu"

    if workers is None:
        # Windows' spawn-based DataLoader workers stall this pipeline (a 1-epoch run
        # hung for 20+ min at workers=8 but took ~20 s at workers=0), so load in the
        # main process on Windows. Linux/WSL can parallelize safely.
        workers = 0 if os.name == "nt" else 8

    model = load_yolo(base_weights, out_dir)  # warm start from the current weights

    # Noise-aware early stop: fires (only earlier than the built-in) once fitness
    # hasn't gained >= min_delta for `patience` epochs. on_fit_epoch_end runs
    # before the trainer's `if self.stop: break`, so setting stop there is honored.
    if min_delta and min_delta > 0:
        stopper = _MinDeltaStopper(overrides.get("patience", DEFAULT_PATIENCE), min_delta)

        def _min_delta_early_stop(trainer):
            try:
                fitness = trainer.fitness
                if fitness is not None and stopper.update(int(trainer.epoch), float(fitness)):
                    trainer.stop = True
            except Exception:
                pass  # never let the stopper break training

        model.add_callback("on_fit_epoch_end", _min_delta_early_stop)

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

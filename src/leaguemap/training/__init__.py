"""Offline retraining pipeline: keep the minimap detector current as new
champions are released (synthetic data + warm-started fine-tune, or pull an
updated upstream model)."""
import re
from pathlib import Path

# Validated by the 2026-07-17 retrain (40k imgs / 60 epochs): val mAP50 0.993,
# real-frame parity with the published model, ~4h on an RTX 5070 Ti Laptop.
# Shared by the CLI (leaguemap.training) and the in-app Training dialog so the
# recommended settings there can never drift from the CLI's defaults.
DEFAULT_NUM_IMAGES = 40000
DEFAULT_EPOCHS = 60
# ~17% of the schedule: this warm-started fine-tune hits the ceiling almost
# immediately and only creeps in the 3rd decimal, so a shorter patience saves
# GPU with negligible risk (best.pt is the best-val checkpoint regardless).
DEFAULT_PATIENCE = 10
# Fitness gains below this count as noise for early-stopping: ultralytics' own
# stopper resets patience on ANY increase (even 1e-5), which can keep a flat run
# alive; treating sub-DELTA gains as "no improvement" makes patience meaningful.
DEFAULT_MIN_DELTA = 0.001

# The output name becomes folder names, which an interrupted run deletes again: no
# path syntax, and no trailing dot or space (Windows drops those from a folder name).
MODEL_NAME_HINT = "Letters, digits, spaces and - _ . only, starting with a letter or digit."


def valid_model_name(name: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9]([A-Za-z0-9 _.-]*[A-Za-z0-9_-])?", name) is not None


def model_file(name: str) -> Path:
    """Where a trained model of that name is saved; the app's Model dropdown lists it."""
    return Path("data/models") / name / "weights" / "best.pt"


def _trained_file(name: str) -> Path:
    """Where a run of that name trains its model, before it saves a copy as model_file()."""
    from .__main__ import local_work_dir  # here, because that module imports this one

    return local_work_dir() / "runs" / name / "minimap" / "weights" / "best.pt"


def free_model_name(name: str, *, for_a_run: bool = False) -> str:
    """The name itself, or the first of name-2, name-3, … that no model has yet.

    A new run replaces the _trained_file() of its name, which is the only copy if the
    earlier run ended during its checks. So with for_a_run, that file must not exist either."""
    free, n = name, 1
    while model_file(free).exists() or (for_a_run and _trained_file(free).exists()):
        n += 1
        free = f"{name}-{n}"
    return free

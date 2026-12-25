"""Offline retraining pipeline: keep the minimap detector current as new
champions are released (synthetic data + warm-started fine-tune, or pull an
updated upstream model)."""
import re

# Validated by the 2026-07-17 retrain (40k imgs / 60 epochs): val mAP50 0.993,
# real-frame parity with the published model, ~4h on an RTX 5070 Ti Laptop.
# Shared by the CLI (leaguemap.training) and the in-app Training dialog so the
# "Update for current patch" preset can never drift from the CLI's defaults.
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

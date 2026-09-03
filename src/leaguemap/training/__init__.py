"""Offline retraining pipeline: keep the minimap detector current as new
champions are released (synthetic data + warm-started fine-tune, or pull an
updated upstream model)."""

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

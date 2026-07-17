# Retraining pipeline

Keeps the minimap detector current as Riot releases new champions. Run on a
machine with the CUDA GPU (your Windows box, or WSL).

## Why it's needed
The detector classifies champions from a fixed set of classes baked into the
model. A champion released *after* the model was trained isn't a class, so it
can't be identified. This pipeline detects that and fixes it — either by pulling
an updated model from the author, or by retraining locally (warm-started from the
current weights, on freshly generated synthetic data that includes the new
champions).

## One command
```bash
python -m leaguemap.training update
```
It will:
1. **check** — diff Data Dragon's current champions vs the model's classes.
2. if none missing → stop (up to date).
3. else **try upstream** — download the author's latest model; if it now covers
   the new champions, it tells you to use that (no training needed).
4. else **retrain** — scrape current-patch champion icons, generate a synthetic
   YOLO dataset (with a held-out val split), and fine-tune **warm-started from
   your current weights** (or the author's newer model, if it covers more
   champions). Installs the result over the default weights, keeping a one-time
   `.orig` backup.

The retrained model is installed over the default weights automatically; just start
LeagueMap normally. The previous weights stay selectable in the app's Model
dropdown (and on disk as `yolo11s-minimap.orig.pt`).

## Sub-commands
- `python -m leaguemap.training check` — list missing champions.
- `python -m leaguemap.training generate -n 20000` — build a synthetic dataset.
- `python -m leaguemap.training train --data data/datasets/synthetic/data.yaml` — fine-tune.
- `python -m leaguemap.training compare` — regression-check the installed model
  against the `.orig.pt` backup on champions both know (name-based matching).

## Notes
- Synthetic data uses Data Dragon icons composited onto the SR minimap with
  domain randomization (size, team ring, rotation, overlap, brightness, JPEG noise).
- A future, retrain-free alternative is *detect-then-classify*: use the model only
  to find blobs and identify each against live Data-Dragon icons — then new
  champions never need retraining. This pipeline is the pragmatic path for now.

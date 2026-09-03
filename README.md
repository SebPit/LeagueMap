# LeagueMap

Read League of Legends champion positions off **your own minimap** (vision-limited by fog of war) and the game clock, in real time, and maintain a last-known-position state for every champion. A separate observer window (Step 2) renders chosen champions with "last seen Xs ago" timers.

## How it works (Step 1 — perception)

1. **Calibrate once** — click your minimap's top-left then bottom-right corner in a custom game (borderless). Stored until you recalibrate.
2. **Capture** the minimap rect at ~10 Hz, resize to a canonical input.
3. **Detect** champion blobs (YOLO11), **identify** each against *this game's 10 champions* (from Riot's local Live Client Data API + Data Dragon icons), **track** for stable IDs.
4. **Fuse** with the API game clock into a `WorldState` of last-known positions.

The detector finds *where*; identity comes from a per-match 10-way classifier, so it's robust to patches, skins, and new champions.

## Two environments

- **Dev / training / validation:** WSL or Linux (CUDA-in-WSL works). All logic, the model, and offline evaluation run here.
- **Live runtime:** **native Windows** — League + Vanguard run on Windows, and the screen can only be captured there (`bettercam`). The live app is a Windows process.

## Setup (dev, WSL/Linux)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
# Blackwell (RTX 50xx) GPUs need the cu128 torch build:
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## Run

**Dev (no League needed — drives the whole UI on a recorded frame + fake game):**
```bash
python -m leaguemap --dev
```

**Live (Windows, League running):**
```bash
python -m leaguemap --calibrate   # once, in a custom game: click minimap top-left then bottom-right
python -m leaguemap               # start tracking; opens the control panel + map window
```
The control panel lists the 10 champions (enemies tracked by default); the map window is freely resizable onto a second screen, showing last-known positions with "last seen Xs ago" timers that fade and expire on the adjustable slider. A **Model** dropdown switches between the detector checkpoints under `data/models/` at runtime (the updater keeps the previous weights selectable as "… (original)"); the choice persists across runs. Inference runs on the GPU when available.

## Status

Phase 1 pipeline complete and validated: live perception (capture → detect → roster-mask → world-map → last-known state) + the observer GUI, wired into a runnable app. Conditional Phase 2 (self-train) only if the §9 accuracy bar isn't met. The live capture / 2999 API / window detection / calibration run on Windows; everything else is validated headlessly in WSL.

## Acknowledgements / prior art

Builds on the DeepLeague → DeeperLeague → DeepestLeague lineage and uses Riot's Data Dragon assets. Reference repos are cloned under `reference/` (git-ignored) and mined, not vendored. Licenses tracked in the spec §13.

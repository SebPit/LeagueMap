# Running LeagueMap on Windows

This folder (`C:\LeagueMap`) is a ready-to-run bundle: the code, the
pretrained model weights, and a sample frame for the dev UI.

## Prerequisite
- **Windows Python 3.11–3.13** installed (from python.org or the Microsoft Store).
  Check with `python --version` (this project uses `python`, not the `py` launcher).
  If it shows 3.14+, install 3.13 instead — some wheels (torch) may not exist for 3.14 yet.

## 1. One-time setup
Double-click **`setup_windows.bat`** (or run it in a terminal opened in this folder).
It creates `.venv-win`, installs CUDA-12.8 PyTorch (for your RTX 5070 Ti), the rest
of the deps, and the package. Takes a few minutes (torch is a big download).

It ends by printing `torch ... cuda True` — if `cuda` is `True`, the GPU is good.

## 2. See the UI (no League needed)
```
.venv-win\Scripts\python -m leaguemap --dev
```
This opens the **control panel** (10 champion toggles, enemies checked) and the
**observer map** (resizable — drag it to your second screen). It runs the real
detector on a sample minimap, so you'll see champions plotted with "last seen"
timers. This confirms the whole UI works before going live.

## 3. Go live (in an actual game)
Run League in **borderless** mode. Then, **once**, in a custom game with the minimap visible:
```
.venv-win\Scripts\python -m leaguemap --calibrate
```
A dimmed fullscreen overlay appears — **click the minimap's top-left corner, then its
bottom-right corner** (2 clicks; the square minimap's other two corners are derived). It
saves to `data\calibration\minimap.json`. Recalibrate only if you change the Minimap-Scale slider.

Then start tracking:
```
.venv-win\Scripts\python -m leaguemap
```
The control panel shows this game's 10 champions; the map shows the tracked ones'
last-known positions. Adjust who-to-show and the hide-after-N-seconds slider live.

Tip: `--model data\models\boboyes\yolo11s-minimap.pt` uses the slightly more
accurate (still fast) model.

## Debugging / sending me errors
- Click **Debug Console** in the control panel to open a live log window. Reproduce
  the issue, hit **Copy all**, and paste it here.
- Everything is also written to **`data\leaguemap.log`** (the console's "Open log file"
  button opens it) — paste that if the app won't open.
- Run with **`--debug`** for verbose per-tick logging:
  `.venv-win\Scripts\python -m leaguemap --debug`
- Loop errors (capture/detect/API) are caught and logged with a full traceback instead
  of crashing — so the console/log will show exactly what failed.

## If something breaks
Tell me the exact command + the full error text and I'll fix it. Likely spots:
- **`py` not found** → install Windows Python, reopen terminal.
- **`cuda False`** → the cu128 torch didn't take; we'll reinstall it.
- **BetterCam capture error** → we can switch the live capture to the `mss` fallback.
- **Live mode says calibration missing** → run `--calibrate` first (step 3).
- **2999 connection refused** → only works while you're *in* a live game (loading screen onward).

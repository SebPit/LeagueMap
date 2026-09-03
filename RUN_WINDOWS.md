# Running LeagueMap on Windows

The one and only checkout lives in WSL:
`\\wsl.localhost\Ubuntu\home\you\LeagueMap`
(the same folder as `~/LeagueMap` inside WSL). Windows runs
it directly from that UNC path — there is no separate Windows copy any more.
The Python venv lives OUTSIDE the checkout at `%USERPROFILE%\.leaguemap\venv`.

## Prerequisite
- **Windows Python 3.11–3.13** installed (from python.org or the Microsoft Store).
  Check with `python --version` (this project uses `python`, not the `py` launcher).
  If it shows 3.14+, install 3.13 instead — some wheels (torch) may not exist for 3.14 yet.

## 1. One-time setup
Double-click **`setup_windows.bat`** (in this folder, via Explorer's address bar:
`\\wsl.localhost\Ubuntu\home\you\LeagueMap`). It creates the venv at
`%USERPROFILE%\.leaguemap\venv`, installs CUDA-12.8 PyTorch (for your RTX 5070 Ti)
and the rest of the deps. Takes a few minutes (torch is a big download).

It ends by printing `torch ... cuda True` — if `cuda` is `True`, the GPU is good.

Then double-click **`create_desktop_shortcut.bat`** to (re)create the desktop
shortcut pointing at this checkout.

## 2. See the UI (no League needed)
```
run_leaguemap.bat --dev
```
This opens the **control panel** (10 champion toggles, enemies checked) and the
**observer map** (resizable — drag it to your second screen). It runs the real
detector on a sample minimap, so you'll see champions plotted with "last seen"
timers. This confirms the whole UI works before going live.

## 3. Go live (in an actual game)
Run League in **borderless** mode. Then, **once**, in a custom game with the minimap
visible, use the **Calibrate** button in the control panel (or `run_leaguemap.bat
--calibrate`). A dimmed fullscreen overlay appears — **click the minimap's top-left
corner, then its bottom-right corner** (2 clicks; the square minimap's other two
corners are derived). It saves to `data\calibration\minimap.json`. Recalibrate only
if you change the Minimap-Scale slider.

Then start tracking via the **desktop shortcut** (or `run_leaguemap.bat`).
The control panel shows this game's 10 champions; the map shows the tracked ones'
last-known positions. Adjust who-to-show and the hide-after-N-seconds slider live.

The **map window opens itself when a game is found and closes between games** —
across games it keeps tracking the same *roles* (e.g. enemy jungle + mid), applied
to whoever plays them next game, and it reopens exactly where you left it
(position, size, maximized or fullscreen).

Tip: the **Model** dropdown in the control panel switches detector checkpoints
(e.g. `boboyes/yolo11s-minimap` is slightly more accurate, still fast).

## Debugging / sending me errors
- Click **Debug Console** in the control panel to open a live log window. Reproduce
  the issue, hit **Copy all**, and paste it here.
- Everything is also written to **`data\leaguemap.log`** (the console's "Open log file"
  button opens it) — paste that if the app won't open.
- Run **`run_leaguemap_debug.bat`** for a console window + verbose per-tick logging.
- Loop errors (capture/detect/API) are caught and logged with a full traceback instead
  of crashing — so the console/log will show exactly what failed.

## If something breaks
Tell me the exact command + the full error text and I'll fix it. Likely spots:
- **venv not found** → run `setup_windows.bat` (it builds `%USERPROFILE%\.leaguemap\venv`).
- **`cuda False`** → the cu128 torch didn't take; we'll reinstall it.
- **BetterCam capture error** → we can switch the live capture to the `mss` fallback.
- **Live mode says calibration missing** → run the Calibrate step (step 3).
- **2999 connection refused** → only works while you're *in* a live game (loading screen onward).
- **Map window doesn't appear** → it now re-places itself on-screen automatically if
  the saved position is on a monitor that no longer exists; check `data\leaguemap.log`
  for "off-screen" lines if it still hides.

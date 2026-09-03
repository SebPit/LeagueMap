# Running LeagueMap on Windows

There is ONE checkout — this WSL folder
(`~/LeagueMap` = `\\wsl.localhost\Ubuntu\home\you\LeagueMap`).
Windows runs the app **from that folder**; there is no second Windows copy.

Because Windows can read/write files over `\\wsl.localhost` but can't reliably
*execute* a script located there, a tiny launcher stub and the venv live on the
local disk (`%USERPROFILE%\.leaguemap`) and point back at this checkout — which
stays the single source of truth for code and data.

## Prerequisite
- **Windows Python 3.11–3.13** on PATH (`python --version`). If it shows 3.14+,
  install 3.13 — some wheels (torch) may not exist for 3.14 yet.

## Install (once per PC)
From WSL, in this folder:
```
./install_windows.sh
```
It creates the Windows venv at `%USERPROFILE%\.leaguemap\venv` (CUDA-12.8 torch
for the RTX GPU + the rest), writes the local launcher stub, and creates the
**LeagueMap desktop shortcut**. Re-run it any time — and after moving the
checkout, so the baked path updates. It ends by printing `torch ... cuda True`.

## Run
Double-click the **LeagueMap desktop shortcut** (or, equivalently,
`%USERPROFILE%\.leaguemap\venv\Scripts\pythonw.exe "%USERPROFILE%\.leaguemap\launch.py"`).
Pass `--dev` to try the UI on a sample frame with no League running.

- The **control panel** lists this game's champions (enemies tracked by default).
- The **map window** opens itself when a game is found and closes between games;
  across games it keeps tracking the same *roles* (e.g. enemy jungle + mid),
  applied to whoever fills them, and reopens where you left it (position, size,
  maximized or fullscreen). It never steals focus from League.

## Calibrate (once, or after changing minimap scale)
In a game with the minimap visible, click **Calibrate**, then click the minimap's
**top-left** corner and its **bottom-right** corner (2 clicks). Saved to
`data\calibration\minimap.json`.

## Update the model
Click **Retrain…** in the control panel. If the newest published model already
covers every current champion it just downloads it (minutes); otherwise it trains
locally on your GPU (hours — close League first). A retrained model is installed
**only if** it holds the previous model's accuracy on the champions both know
(so covering new champions never silently regresses the rest). It runs in its own
console window; the finished model appears in the **Model** dropdown.

## Debugging
- **Debug Console** button → live log window (Copy all to paste it).
- Everything is also in `data\leaguemap.log`.
- Verbose per-tick logging: launch with `--debug`.

## If something breaks
- **Shortcut does nothing** → re-run `./install_windows.sh` (regenerates the stub
  + shortcut for the current checkout path).
- **`cuda False`** → delete `%USERPROFILE%\.leaguemap\venv` and re-run the installer.
- **Live mode says calibration missing** → run the Calibrate step.
- **2999 connection refused** → only works while you're *in* a live game.
- **Map window doesn't appear** → it re-places itself on-screen automatically if
  the saved position is on a monitor that no longer exists; check
  `data\leaguemap.log` for "off-screen" lines.

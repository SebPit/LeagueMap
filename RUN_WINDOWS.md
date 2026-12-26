# Running LeagueMap on Windows

## Install

You need [Python](https://www.python.org/downloads/) 3.11–3.13 and git. In a command prompt:

```bat
git clone https://github.com/SebPit/LeagueMap.git
cd LeagueMap
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e ".[windows]"
```

The `torch` line installs the build for NVIDIA GPUs (RTX 50xx cards need CUDA 12.8 or newer). Skip it to run on the CPU. For other GPUs, get the right line from [pytorch.org](https://pytorch.org/get-started/locally/).

## Start

```bat
.venv\Scripts\python -m leaguemap          (live)
.venv\Scripts\python -m leaguemap --dev    (demo without League)
```

Two windows belong to the app: the **control panel**, and the **map window**, which opens when a game is found and hides when it ends. On first start they go to your second monitor if you have one. Later they reopen where you left them.

Closing the control panel quits the app, also during a game. If you close only the map window, **Show map** in the control panel opens it again while the game is running.

## Calibrate

Do this once, and again after changing the resolution or the minimap scale.

1. Set League to borderless mode and start a game, so the minimap is visible.
2. If you have several monitors, choose the one with the game under **League monitor**.
3. Click **Calibrate**, then the minimap's **top-left** corner, then its **bottom-right** corner. Esc cancels.

The demo needs no calibration, so **Calibrate** is switched off there.

The result is saved to `data\calibration\minimap.json`. To check it, open `data\snapshots\first_frame.png` after a game has started: it should show exactly your minimap. If it is offset, set **Display scale** to your Windows scaling and calibrate again.

## The control panel

The dot next to the status line is green while the app is tracking, amber while it waits, is paused or reports an error, and grey when League is not running.

| Control | What it does |
|---|---|
| Track champions | Which players appear on the map. The list is empty until a game starts. Enemies are ticked by default, and your choice of roles carries over to the next game. Custom and blind-pick games have no positions: if your saved roles cannot be found there, all enemies are ticked, and changes in such a game are not remembered. |
| Hide after | How long a missing champion stays on the map (5–180 s, default 60). |
| Update | How often the minimap is read (2–10 Hz, default 8). |
| Direction arrow | How the heading of a missing champion is worked out: *Smoothed (recent path)* or *Last 2 frames*. |
| League monitor, Display scale | Used for calibration. |
| Model | The detector in use. Lists every `.pt` file under `data\models`. The status line says whether the model was loaded; if it cannot be loaded, the previous one stays in use. |
| Training… | Trains a new detector, see below. |
| Voice callouts | On/off, roles, timings, volume and a test button. See the [README](README.md#voice-callouts). |
| Show map | Opens the map window again if you closed or minimised it. Only during a game. |
| Debug Console | Live log. The same text is in `data\leaguemap.log`. |

Changing the model or calibrating during a game clears the positions remembered so far.

Settings are saved in `data\config.json` when you quit the app by closing the control panel. The demo starts with the same settings but does not save any.

## New champions

When Riot releases a champion the model does not know, the control panel shows a note. Click **Training…** to train a new detector. This needs an NVIDIA GPU and takes hours (about 4 on an RTX 5070 Ti Laptop with the default settings), so close League first.

With the recommended settings, the new model is used only if it passes the quality checks. The app then switches to it by itself, or at its next start if a game is running. A model that fails the checks replaces nothing and is kept with `-failed` in its name. If the checks could not run, for example because no GPU memory was left, the name has `-unchecked` instead.

The console window of the training stays open at the end until you press a key. The result is also written to `data\training.log` and, if the app is still open, shown in its status line. The dialog's fields, details and command-line options: [training](src/leaguemap/training/README.md).

## Command-line options

| Option | Effect |
|---|---|
| `--dev` | Demo on a recorded minimap image |
| `--calibrate` | Only run the calibration |
| `--model PATH` | Use this model file, and remember it |
| `--snapshot` | Save one capture to `data\snapshots\minimap.png` |
| `--fast` | Capture with BetterCam (DXGI) instead of MSS |
| `--debug` | Write a detailed log |

## Troubleshooting

- **"Tab INTO League"** in the status line: a game is running, but League is not the window in front, so tracking is paused. Clicking the control panel or the map pauses it too, until you go back to the game.
- **"Replays and spectating are not supported"** in the status line: the app needs your own player to tell enemies from allies, so the map stays closed.
- **The map window does not open:** calibrate first. If you closed the map during a game, click **Show map** in the control panel.
- **Dots are offset or nothing is found:** calibrate again and check `first_frame.png` as described above.
- **No game is detected:** Riot's local API only answers while you are in a game, not in the client or in champion select.
- **Champions are plain dots without a picture:** their icons could not be downloaded. The app tries again every 30 seconds for ten minutes, and in the next game. If Riot's server does not answer, icons from earlier games are used.
- **"Error: … (see Debug Console)"** in the status line: the minimap could not be read. The Debug Console shows the full message.
- **It runs on the CPU although you have an NVIDIA GPU:** run `.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"`. If it prints `False`, uninstall `torch` and `torchvision` and install them again with the line above. If it prints `True`, this PyTorch build does not support your card, and the app switched to the CPU by itself.
- **Voice callouts are greyed out:** Windows has no text-to-speech voice installed.

## Alternative: checkout inside WSL

If you develop in WSL, you can keep a single checkout there and run it from Windows. In WSL, inside the checkout:

```bash
./install_windows.sh
```

This creates a Windows environment in `%USERPROFILE%\.leaguemap`, with the CUDA 12.8 build of PyTorch, and a **LeagueMap** desktop shortcut that starts the app from the WSL checkout. Run it again after moving the checkout, or if it stopped before it said `Done`: it then installs what is missing. To rebuild the environment, delete `%USERPROFILE%\.leaguemap\venv` first.

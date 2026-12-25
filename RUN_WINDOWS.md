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

## Calibrate

Do this once, and again after changing the resolution or the minimap scale.

1. Set League to borderless mode and start a game, so the minimap is visible.
2. If you have several monitors, choose the one with the game under **League monitor**.
3. Click **Calibrate**, then the minimap's **top-left** corner, then its **bottom-right** corner. Esc cancels.

The result is saved to `data\calibration\minimap.json`. To check it, open `data\snapshots\first_frame.png` after a game has started: it should show exactly your minimap. If it is offset, set **Display scale** to your Windows scaling and calibrate again.

## The control panel

| Control | What it does |
|---|---|
| Track champions | Which players appear on the map. Enemies are ticked by default, and your choice of roles carries over to the next game. |
| Hide after | How long a missing champion stays on the map (5–180 s, default 60). |
| Update | How often the minimap is read (2–10 Hz, default 8). |
| Direction arrow | How the heading of a missing champion is worked out: *Smoothed (recent path)* or *Last 2 frames*. |
| League monitor, Display scale | Used for calibration. |
| Model | The detector in use. Lists every `.pt` file under `data\models`. |
| Training… | Trains a new detector, see below. |
| Voice callouts | On/off, roles, timings, volume and a test button. See the [README](README.md#voice-callouts). |
| Debug Console | Live log. The same text is in `data\leaguemap.log`. |

Settings are saved in `data\config.json` when you quit the app.

## New champions

When Riot releases a champion the model does not know, the control panel shows a note. Click **Training…** to train a new detector. This needs an NVIDIA GPU and takes hours (about 4 on an RTX 5070 Ti Laptop with the default settings), so close League first.

The new model becomes the default only if it passes the quality checks. Restart the app to see it in the **Model** list. Details and command-line options: [training](src/leaguemap/training/README.md).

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

- **"Tab INTO League"** in the status line: League must be the window in front. Clicking the control panel or the map pauses tracking until you go back to the game.
- **The map window does not open:** calibrate first. If you closed the map during a game, it opens again in the next one.
- **Dots are offset or nothing is found:** calibrate again and check `first_frame.png` as described above.
- **No game is detected:** Riot's local API only answers while you are in a game, not in the client or in champion select.
- **"Error: … (see Debug Console)"** in the status line: the minimap could not be read. The Debug Console shows the full message.
- **It runs on the CPU although you have an NVIDIA GPU:** run `.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"`. If it prints `False`, uninstall `torch` and `torchvision` and install them again with the line above. If it prints `True`, this PyTorch build does not support your card, and the app switched to the CPU by itself.
- **Voice callouts are greyed out:** Windows has no text-to-speech voice installed.

## Alternative: checkout inside WSL

If you develop in WSL, you can keep a single checkout there and run it from Windows. In WSL, inside the checkout:

```bash
./install_windows.sh
```

This creates a Windows environment in `%USERPROFILE%\.leaguemap`, with the CUDA 12.8 build of PyTorch, and a **LeagueMap** desktop shortcut that starts the app from the WSL checkout. Run it again after moving the checkout. To rebuild the environment, delete `%USERPROFILE%\.leaguemap\venv` first.

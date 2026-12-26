# LeagueMap

A Windows app that reads your own League of Legends minimap and shows, in a separate window, where each champion was last seen and how long ago. It can also say out loud when the enemy jungler appears.

> [!WARNING]
> **Using this in live games may break Riot's rules and could cost you your account.** Read the [disclaimer](#disclaimer) first.

<img src="assets/screenshot.png" alt="Map window in demo mode, with six champions at their positions" width="420">

## Features

- **Map window** for a second monitor: every tracked champion at its last-known position. Solid ring = visible now. Dashed ring with a timer = last seen that long ago. Champions disappear from the map after an adjustable time (5–180 s) and when they die.
- **Direction arrow** on missing champions, showing which way they were heading.
- **Voice callouts** for the enemy jungler and, if you want, for roaming laners.
- **Role-based tracking:** tick the players you care about, for example enemy jungle and mid. The same roles are ticked again in the next game. In custom or blind-pick games without positions, all enemies are ticked if your roles cannot be found, and your saved roles stay as they are.
- **Starts and stops by itself:** the map opens when a game begins and hides when it ends. Closing the control panel quits the app.
- Handles the same champion on both teams, Viego's possessions, and custom or blind-pick games without assigned positions (the jungler is recognised by Smite).
- **Model switching and training:** choose the detector in the app, or train one yourself when new champions are released.

## Getting started

You need Windows and Python 3.11–3.13. An NVIDIA GPU is used if there is one; otherwise the detector runs on the CPU.

```bat
git clone https://github.com/SebPit/LeagueMap.git
cd LeagueMap
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e ".[windows]"
.venv\Scripts\python -m leaguemap --dev
```

The last command opens a demo on a recorded minimap, so you can look around without League. Without an NVIDIA GPU, skip the `torch` line. For other GPUs, get the right line from [pytorch.org](https://pytorch.org/get-started/locally/).

For real use, start `.venv\Scripts\python -m leaguemap`, click **Calibrate** in a game, then click the top-left and bottom-right corner of your minimap. More detail and troubleshooting: [RUN_WINDOWS.md](RUN_WINDOWS.md). It also describes a desktop shortcut for a checkout inside WSL.

Good to know:

- League must be the window in front (borderless mode). While another window is active, tracking pauses.
- Only Summoner's Rift is supported, and only games you play yourself: no replays and no spectating.
- Calibrate again after changing the minimap scale or the resolution. If the dots look offset, that is the reason.

## Voice callouts

Lines are short, `<role>, <place>`, seen from your side of the map: *"Jungler, enemy top side jungle"*, *"Mid laner, bot river"*. English only, using the Windows text-to-speech voice.

- **Enemy jungler** (on by default): the first time he is seen, and whenever he reappears after at least *Off map at least* seconds (12 by default).
- **Enemy laners** (Mid, Top, Bot, Support; off by default): once per trip, when they are seen outside their own lane. This needs positions from the game, so it does not work in custom or blind-pick games.
- A sighting must hold for two frames, and dead champions are never announced. Lines that come more than about 3 s late are dropped.
- Callouts stop after *Quiet after* (15:00 game time by default; 0 means never).

Callouts do not depend on which champions are ticked for the map.

## How it works

1. **Capture** the calibrated minimap rectangle, 8 times per second by default (2–10).
2. **Detect** champions with a YOLO11 model. Its classes are the champions, and detections are limited to the ten in your game. The ring colour decides the team.
3. **Combine** with the roster and game clock from Riot's local Live Client Data API (`127.0.0.1:2999`) into a last-known position per player.
4. **Show** the result in the map window and the voice callouts.

Champions released after the model was trained are not recognised until the model is updated. The app tells you when that is the case. See [training](src/leaguemap/training/README.md).

## Privacy and network use

Screenshots stay on your PC. The first minimap capture of each game is saved to `data/snapshots/first_frame.png`, so you can check the calibration.

The app downloads champion lists and icons from Riot's Data Dragon. Training can also download model weights from Hugging Face. The Ultralytics library used for detection sends anonymous usage statistics by default; `yolo settings sync=False` turns that off.

## Development

The code also runs on Linux and WSL, without live capture:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m leaguemap --dev
pytest
ruff check .
```

## Disclaimer

LeagueMap isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.

LeagueMap is an unofficial, non-commercial hobby project. It has not been registered with, reviewed by or approved by Riot Games.

LeagueMap remembers where enemy champions were last visible on your minimap, shows how long ago that was, and can announce the enemy jungler. The game does not do this for you. Riot's developer policy forbids products that give some players an advantage others would not otherwise have, and its Terms of Service forbid unauthorized third-party programs. See the [League developer policy](https://developer.riotgames.com/docs/lol), Riot's page on [third-party applications](https://support.riotgames.com/en-us/riot/events/third-party-applications) and the [Terms of Service](https://www.riotgames.com/en/terms-of-service).

Technically, it captures the minimap area of your own screen, reads the local Live Client Data API, and checks process names and window titles to see whether League is running. It does not read or write game memory, inject code, modify game files or send input to the game. That describes how it works. It does not mean that Riot allows it.

It is published for research and learning. Do not use it in ranked or matchmade games. You use it at your own risk.

## License and credits

The source code is under the [MIT License](LICENSE). It depends on Ultralytics YOLO (AGPL-3.0), so the combined program, and anything you distribute that includes it, is subject to the AGPL-3.0. The model weights (CC BY-NC 4.0, non-commercial use only) and the images in `assets/` have their own terms: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- Detector: based on [boboyes/leagueoflegends-minimap-detection](https://huggingface.co/boboyes/leagueoflegends-minimap-detection), using [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics).
- Map images: [DeeperLeague](https://github.com/davidweatherall/DeeperLeague) by David Weatherall.
- Champion icons and data: Riot Games Data Dragon.
- Ideas: the DeepLeague, DeeperLeague and [DeepestLeague](https://github.com/bsowlx/DeepestLeague) minimap readers.

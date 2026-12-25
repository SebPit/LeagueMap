# Third-party notices

The MIT License in `LICENSE` covers the source code written for LeagueMap. It does not cover the following material.

## Included in this repository

| Files | Origin | License |
|---|---|---|
| `data/models/boboyes/yolo11n-minimap.pt` | Unmodified from [boboyes/leagueoflegends-minimap-detection](https://huggingface.co/boboyes/leagueoflegends-minimap-detection) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| `data/models/boboyes/yolo11s-minimap.pt` | **Modified:** fine-tuned from the `yolo11s` model of the same project, see [its README](data/models/boboyes/README.md) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| `assets/lolmap.png`, `assets/sample_minimap.png` | Unmodified from [DeeperLeague](https://github.com/davidweatherall/DeeperLeague) by David Weatherall (there `assets/lolmap.png` and `example_cropped_image.png`) | GPL-3.0, text in [assets/LICENSE-GPL-3.0.txt](assets/LICENSE-GPL-3.0.txt) |
| `assets/screenshot.png` | LeagueMap showing `lolmap.png` and champion icons from Data Dragon | as above; icons belong to Riot Games, Inc. |

Both models were trained with Ultralytics YOLO, and their metadata also names the AGPL-3.0. The images show artwork from League of Legends, which belongs to Riot Games, Inc.

## Installed as dependencies

| Package | License |
|---|---|
| [Ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| [PySide6 / Qt for Python](https://doc.qt.io/qtforpython-6/) | LGPL-3.0 |
| PyTorch, OpenCV, NumPy, Pillow, HTTPX, huggingface-hub, MSS, psutil, PyGetWindow, BetterCam | see each package |

## Downloaded while running

Champion names, icons and lists come from Riot Games' [Data Dragon](https://developer.riotgames.com/docs/lol#data-dragon). They belong to Riot Games, Inc. and are not included here.

# Minimap detectors

| File | Classes | Origin |
|---|---|---|
| `yolo11s-minimap.pt` (default) | 173 champions | **Modified.** Fine-tuned for LeagueMap on 2026-09-03 from the original `yolo11s` model, on synthetic minimap images. Adds Locke, Yunara and Zaahen. |
| `yolo11n-minimap.pt` | 170 champions | Unmodified original. Smaller and faster. |

Original models: [boboyes/leagueoflegends-minimap-detection](https://huggingface.co/boboyes/leagueoflegends-minimap-detection) by boboyes, trained with Ultralytics YOLO11.

Both files are shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only, with credit to boboyes. The accuracy figures on the original model page describe the original models, not the modified one.

The author of the original models intends them for research and post-game analysis only, and warns that using them for an advantage in live games violates Riot Games' Terms of Service and leads to a permanent ban.

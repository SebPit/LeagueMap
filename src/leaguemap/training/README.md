# Training the detector

The detector knows a fixed set of champions. A champion released after it was trained cannot be recognised until the model is updated. These commands train a new model on synthetic minimap images, made from current champion icons, starting from an existing model.

Training needs an NVIDIA GPU and takes hours with the default settings. In the app, the **Training…** button runs `make` for you.

Run the commands from the repository root, inside the virtual environment:

| Command | What it does |
|---|---|
| `python -m leaguemap.training check` | Lists current champions the model does not know. |
| `python -m leaguemap.training update` | Does nothing if the model is up to date. Otherwise installs the published model if that covers every champion, or trains a new one. |
| `python -m leaguemap.training make --name my-model` | Trains a named model into `data/models/my-model/`. `--set-default` also installs it as the default if it passes the checks. |
| `python -m leaguemap.training compare --old OLD.pt` | Compares the default model with another one on champions both know. |
| `python -m leaguemap.training generate -n 40000` | Only builds a synthetic dataset. |
| `python -m leaguemap.training train --data PATH/data.yaml` | Only trains, on a dataset you generated. Runs no checks and installs nothing. |
| `python -m leaguemap.training pull` | Replaces the bundled models with the ones published by [boboyes](https://huggingface.co/boboyes/leagueoflegends-minimap-detection). |

Add `--help` to a command to see its options.

> [!CAUTION]
> The bundled `yolo11s` model already covers more champions than the published one (173 instead of 170 in December 2026). `pull` is therefore usually a step back. It installs a file only if it loads, and keeps your previous model as `*.orig.pt` the first time.

## Checks before a model is installed

`update` and `make --set-default` replace the default model only if the new one

1. finds and names at least 85 % of champions correctly on fresh synthetic images, and
2. is at most 3 percentage points worse than its base model on the champions both know.

`--force` skips these checks. The first install keeps the previous model as `yolo11s-minimap.orig.pt`, which stays selectable in the app. Later installs do not make another backup.

All checks use synthetic images, so try a new model in a real replay or custom game before relying on it.

## Where the data goes

On Windows, datasets and training runs are written to `%USERPROFILE%\.leaguemap`; elsewhere to `data/`. If `make` or `update` is interrupted, its temporary files are removed at the next training run or app start.

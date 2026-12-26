# Training the detector

The detector knows a fixed set of champions. A champion released after it was trained cannot be recognised until the model is updated. These commands train a new model on synthetic minimap images, made from current champion icons, starting from an existing model.

Training needs an NVIDIA GPU and takes hours with the default settings. In the app, the **Training…** button runs `make` for you, see [the training dialog](#the-training-dialog). `make` and `update` write the result of a training run to `data/training.log`, in a line marked `Result:`.

The app, `make` and `update` refuse to start a training while another `make` or `update` is running.

Run the commands from the repository root, inside the virtual environment:

| Command | What it does |
|---|---|
| `python -m leaguemap.training check` | Lists current champions the model does not know. |
| `python -m leaguemap.training update` | Does nothing if the model is up to date. Otherwise installs the published model if that covers every champion, or trains a new one. |
| `python -m leaguemap.training make --name my-model` | Trains a named model into `data/models/my-model/`. `--set-default` also makes it the app's active model if it passes the checks. A name that is already in use is refused unless you add `--overwrite`. |
| `python -m leaguemap.training compare --old OLD.pt` | Compares the default model with another one on champions both know. |
| `python -m leaguemap.training generate -n 40000` | Only builds a synthetic dataset, in `datasets/synthetic` (see [below](#where-the-data-goes)) or in the folder you name with `--out`. If that folder already has `images`, `labels` or `data.yaml`, nothing is made unless you add `--overwrite`, which deletes and replaces them. |
| `python -m leaguemap.training train --data PATH/data.yaml` | Only trains, on a dataset you generated, and runs no checks. The model is saved as `data/models/retrained/minimap/weights/best.pt`. The app lists it in its **Model** dropdown from its next start, but does not switch to it. If there is one from an earlier `train`, nothing is trained unless you add `--overwrite`, which replaces it. |
| `python -m leaguemap.training pull` | Replaces the bundled models with the ones published by [boboyes](https://huggingface.co/boboyes/leagueoflegends-minimap-detection). |

Add `--help` to a command to see its options.

> [!CAUTION]
> The bundled `yolo11s` model already covers more champions than the published one (173 instead of 170 in December 2026). `pull` is therefore usually a step back. It installs a file only if it loads, and keeps your previous model as `*.orig.pt` the first time.

If the icon of a champion cannot be downloaded, no images are made and the command ends with an error, because the model would never learn that champion. If Riot's server does not answer, icons from an earlier download are used.

## The training dialog

| Field | Meaning |
|---|---|
| Reset to recommended settings | Sets every field except the name back. It does not start anything. |
| Base model | The model the training starts from. The new one is compared with it afterwards. The model in use is preselected; *Latest published* downloads the one from boboyes (see the note above). |
| Output name | The name of the new model in the app's **Model** list. A free name is filled in, and you are asked before an existing model is replaced. |
| Synthetic images | How many images are made for the training (40000). More take longer. |
| Epochs | How often the training goes through all images, at most (60). |
| Early-stop patience | Stops earlier after this many epochs without improvement (10; 0 = never). |
| Level-badge augmentation | Covers parts of the icons with level badges, as the minimap does in some game modes. Leave it on. |
| Set as active model | The app uses the new model if it passes the checks below: at once, or from its next start if a game is running. |
| Install even if the checks fail | The app uses the new model whatever the checks say. Only together with *Set as active model*. |

## Checks before a model is installed

`update` and `make --set-default` install the new model only if it

1. finds and names at least 85 % of champions correctly on fresh synthetic images, and
2. is at most 3 percentage points worse than its base model on the champions both know.

With `--force`, the run installs its model even if it fails. A model from `make` that fails replaces nothing and is kept as `my-model-failed`. A model from `update` that fails is not installed either, and the command says where its file is and how to use it. Adding `--force` afterwards does not install that file: `update` trains again, for hours, into the same folder.

If the checks cannot run, for example because no GPU memory is left, that says nothing about the model. `make` then keeps it as `my-model-unchecked` and replaces nothing, unless you used `--force`. `update` ends with an error that names the file of the model.

Installing replaces the bundled `yolo11s-minimap.pt`. The first install keeps the previous file as `yolo11s-minimap.orig.pt`, which stays selectable in the app. Later installs do not make another backup. `make --set-default` also selects the new model in the app. `update` and `pull` do not: if another model is selected there (picked by you, or set active by a training), pick `boboyes/yolo11s-minimap.pt`.

All checks use synthetic images, so try a new model in a custom game before relying on it. Replays do not work, because the app needs your own player.

## Where the data goes

On Windows, datasets and the training runs of `make` and `update` are written to `%USERPROFILE%\.leaguemap`; elsewhere to `data/`. `train` always writes to `data/models/retrained`. `make` deletes its training images when the training is done. You can delete the `datasets` folder when no training is running. If `make` or `update` is interrupted, its temporary files are removed at the next `make`, `update` or app start. This keeps a dataset that you made with `generate` in the meantime. An `update` that trains a new model still replaces the one in `datasets/synthetic`, so use `--out` for a dataset you want to keep.

Once the training itself is done, the trained model is not removed any more. If something fails after that, the `Result:` line names its file. If you close the console window during the checks, the app that started the training writes that line, and also says where to copy the file. Without the app there is no such line. The file is then `runs/my-model/minimap/weights/best.pt` in the folder named above, or `runs/minimap/weights/best.pt` for `update`.

If the model is not in `data/models` yet, copy it into a folder of its own there: LeagueMap lists it from its next start. Do this before you train again under the same name, because that replaces the file. The training dialog fills in another name while the file is there.

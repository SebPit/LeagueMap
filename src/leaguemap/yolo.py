"""Loading a model file with Ultralytics (imported only then: it takes seconds)."""
from __future__ import annotations

from pathlib import Path


def load_yolo(model_path, train_in="."):
    """Ultralytics' YOLO for this file; `train_in` is the folder a training of it writes to."""
    from ultralytics import YOLO

    if "'" in f"{Path(model_path).resolve()}{Path(train_in).resolve()}":
        _keep_apostrophes()
    return YOLO(str(model_path))


def _keep_apostrophes() -> None:
    """Ultralytics takes each ' out of the path of a model file, also when a training loads
    its best.pt again after the last epoch. Below C:\\Users\\Sean O'Brien it then finds
    nothing. So from here on it uses a file that exists as it is."""
    from ultralytics.utils import downloads

    find_or_download = downloads.attempt_download_asset
    if find_or_download.__module__ == __name__:
        return  # done already

    def _find(file, *args, **kwargs):
        return str(file) if Path(file).is_file() else find_or_download(file, *args, **kwargs)

    downloads.attempt_download_asset = _find

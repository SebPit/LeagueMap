"""Persisted UI config: slider settings + window geometry, kept between runs."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

DEFAULTS = {
    "max_age": 60,        # expiry slider (seconds)
    "update_hz": 8,       # perception cadence
    "panel_geom": None,   # [x, y, w, h] or None
    "map_geom": None,     # [x, y, w, h] or None (the NORMAL rect, see map_state)
    "map_state": "normal",  # "normal" | "maximized" | "fullscreen"
    "tracked_roles": [],  # ["ENEMY:MIDDLE", ...] — persisted across games
    "league_screen": 0,   # index of the monitor League runs on
    "display_scale": 0.0, # 0 = auto (devicePixelRatio); else override e.g. 1.25
    "heading_mode": "smoothed",  # missing-champion arrow: "smoothed" | "last2"
    "model_path": None,   # detector chosen in the dropdown; None = built-in default
    # Spoken callouts during laning (see callouts.py / voice.py).
    "voice_enabled": True,       # master switch
    "voice_roles": ["JUNGLE"],   # enemy roles to announce (callouts.ROLES)
    "voice_hidden_seconds": 12,  # jungler off the map this long = a new appearance
    "voice_cutoff_minutes": 15,  # silent after this game time; 0 = never stop
    "voice_volume": 80,          # percent
}


def model_display_label(path: str) -> str:
    """Short, human label for a model path: the part below data/models, with
    .orig.pt backups marked '(original)'. Shared by the Model dropdown and the
    Training dialog's base-model list so they render the same names."""
    parts = path.replace("\\", "/").split("/")
    label = "/".join(parts[parts.index("models") + 1:]) if "models" in parts else parts[-1]
    return label[: -len(".orig.pt")] + " (original)" if label.endswith(".orig.pt") else label


def available_models(models_root="data/models") -> list[str]:
    """Every switchable detector checkpoint on disk. Only *.pt files: YOLO's
    suffix check rejects anything else, so e.g. legacy *.pt.orig backups are
    excluded (the updater now names backups *.orig.pt, which do match)."""
    root = Path(models_root)
    if not root.is_dir():
        return []
    return sorted(
        p.as_posix() for p in root.rglob("*.pt") if ".cache" not in p.parts
    )


def listed_model(path, models) -> str:
    """The entry of `models` for this file, or the path itself if it isn't among them.
    A typed path can be absolute, or have backslashes, and still mean a listed file."""
    def _key(p):
        return os.path.normcase(os.path.abspath(p))

    return next((m for m in models if _key(m) == _key(path)), str(path))


def load_config(path) -> dict:
    """The saved config over DEFAULTS: keys an older file lacks get defaults.
    A deep copy, so the app editing a list value can never change DEFAULTS."""
    p = Path(path)
    if not p.exists():
        return copy.deepcopy(DEFAULTS)
    try:
        data = json.loads(p.read_text())
    except Exception:
        return copy.deepcopy(DEFAULTS)
    return copy.deepcopy({**DEFAULTS, **{k: data[k] for k in DEFAULTS if k in data}})


def save_config(path, cfg: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({k: cfg.get(k, DEFAULTS[k]) for k in DEFAULTS}, indent=2))


def save_model_choice(path, model_path: str) -> None:
    """Make this the model of the next start; every other setting stays as saved."""
    cfg = load_config(path)
    if cfg["model_path"] != model_path:
        save_config(path, {**cfg, "model_path": model_path})

"""Persisted UI config: slider settings + window geometry, kept between runs."""
from __future__ import annotations

import json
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
}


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


def load_config(path) -> dict:
    p = Path(path)
    if not p.exists():
        return dict(DEFAULTS)
    try:
        data = json.loads(p.read_text())
    except Exception:
        return dict(DEFAULTS)
    return {**DEFAULTS, **{k: data[k] for k in DEFAULTS if k in data}}


def save_config(path, cfg: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({k: cfg.get(k, DEFAULTS[k]) for k in DEFAULTS}, indent=2))

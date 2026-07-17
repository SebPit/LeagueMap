"""Synthetic minimap generation for (re)training the detector.

Composites current-patch champion circle icons onto the Summoner's Rift minimap
with domain randomization (size jitter, team rings, rotation, overlap, brightness,
JPEG noise) and writes a YOLO-format dataset whose classes are the *current*
champion list — so new champions are included automatically.
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from ..icons import ChampionIcons, circle_mask

_RINGS = {"ally": (80, 160, 255), "enemy": (235, 70, 70)}


def yolo_label(class_idx: int, cx: float, cy: float, icon_size: float, img_size: float):
    """Normalized YOLO label (class, cx, cy, w, h) for an icon on a square image."""
    s = icon_size / img_size
    return (class_idx, cx / img_size, cy / img_size, s, s)


def _with_ring(icon: Image.Image, color) -> Image.Image:
    out = icon.copy()
    d = ImageDraw.Draw(out)
    w, h = out.size
    d.ellipse((1, 1, w - 2, h - 2), outline=(*color, 255), width=max(2, w // 12))
    return out


def generate_sample(base, icons_by_key, class_index, *, rng, img_size=256, max_champs=10, icon_px=(16, 26)):
    img = base.resize((img_size, img_size)).convert("RGBA")
    keys = list(icons_by_key)
    rng.shuffle(keys)
    n = rng.randint(3, min(max_champs, len(keys))) if keys else 0
    labels = []
    for key in keys[:n]:
        size = rng.randint(*icon_px)
        icon = _with_ring(circle_mask(icons_by_key[key], size), rng.choice(list(_RINGS.values())))
        if rng.random() < 0.3:
            icon = icon.rotate(rng.uniform(-15, 15))
        cx = rng.randint(size, img_size - size)
        cy = rng.randint(size, img_size - size)
        img.alpha_composite(icon, (cx - size // 2, cy - size // 2))
        labels.append(yolo_label(class_index[key], cx, cy, size, img_size))
    out = ImageEnhance.Brightness(img.convert("RGB")).enhance(rng.uniform(0.8, 1.2))
    return out, labels


def generate_dataset(out_dir, n_images, class_list, *, base_path, icon_size=64, seed=0,
                     icons=None, val_fraction=0.1):
    """Write n_images synthetic samples + labels + data.yaml to out_dir,
    split into disjoint train/val subsets so validation metrics mean something."""
    if n_images < 2:
        raise ValueError(f"n_images must be >= 2 to build disjoint train/val splits, got {n_images}")
    out = Path(out_dir)
    n_val = min(max(1, round(n_images * val_fraction)), n_images - 1)
    # Remove leftovers from previous runs: same-name files would otherwise leak
    # between splits (fixed seed) or carry shifted class indices after a roster change.
    for sub in ("images", "labels"):
        shutil.rmtree(out / sub, ignore_errors=True)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    icons = icons or ChampionIcons(cache_dir="data/icons", size=icon_size)
    icons_by_key = {}
    skipped = []
    for k in class_list:
        try:
            icons_by_key[k] = Image.open(icons.icon_path(k)).convert("RGBA")
        except Exception:
            skipped.append(k)  # icon couldn't be fetched -> champion gets NO examples
    if skipped:
        import logging

        logging.getLogger("leaguemap.training").warning(
            "no icon for %d champion(s); they will have NO training examples and won't be "
            "learned: %s",
            len(skipped),
            skipped,
        )
    class_index = {k: i for i, k in enumerate(class_list)}
    base = Image.open(base_path).convert("RGBA")

    for i in range(n_images):
        split = "val" if i < n_val else "train"
        img, labels = generate_sample(base, icons_by_key, class_index, rng=rng)
        img.save(out / "images" / split / f"{i:06d}.jpg", quality=rng.randint(60, 95))
        (out / "labels" / split / f"{i:06d}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels)
        )

    # Write an ABSOLUTE dataset root. Ultralytics resolves a relative `path:` against
    # the CWD (or its datasets_dir), not against this file — `path: .` made it look for
    # `<cwd>/images` and fail. as_posix() keeps it backslash-free for the YAML.
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n"
        f"train: images/train\nval: images/val\n"
        f"nc: {len(class_list)}\nnames: {json.dumps(class_list)}\n"
    )
    return out

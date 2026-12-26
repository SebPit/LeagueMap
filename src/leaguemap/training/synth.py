"""Synthetic minimap generation for (re)training the detector.

Composites current-patch champion circle icons onto the Summoner's Rift minimap
with domain randomization (size jitter, team rings, rotation, overlap, brightness,
JPEG noise) and writes a YOLO-format dataset whose classes are the *current*
champion list — so new champions are included automatically.
"""
from __future__ import annotations

import json
import logging
import random
import shutil
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from ..icons import ChampionIcons, circle_mask

_RINGS = {"ally": (80, 160, 255), "enemy": (235, 70, 70)}
_ICON_TRIES, _ICON_WAIT_SEC = 3, 10.0


def yolo_label(class_idx: int, cx: float, cy: float, icon_size: float, img_size: float):
    """Normalized YOLO label (class, cx, cy, w, h) for an icon on a square image."""
    s = icon_size / img_size
    return (class_idx, cx / img_size, cy / img_size, s, s)


def _with_ring(icon: Image.Image, color, denom: int = 12) -> Image.Image:
    out = icon.copy()
    d = ImageDraw.Draw(out)
    w, h = out.size
    d.ellipse((1, 1, w - 2, h - 2), outline=(*color, 255), width=max(2, w // denom))
    return out


def _draw_level_badge(img: Image.Image, icon_box, rng) -> None:
    """Occlude the icon's corner with a small level plaque.

    Game modes that show champion levels draw a dark numbered badge over the
    icon's lower-left; the July-2026 model never saw one and misclassified a
    badged Sett as Zed. Labels are untouched — the box is still the icon."""
    x0, y0, size = icon_box
    b = max(7, int(size * 0.5))
    bx = max(0, x0 - 2)
    by = min(img.size[1] - b - 1, y0 + size - b + 2)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(
        (bx, by, bx + b, by + b), radius=2,
        fill=(18, 20, 26, 255), outline=(190, 195, 205, 255), width=1,
    )
    d.text((bx + max(1, b // 4), by - 1), str(rng.randint(1, 18)), fill=(225, 228, 235, 255))


def generate_sample(base, icons_by_key, class_index, *, rng, img_size=256, max_champs=10,
                    icon_px=(16, 26), badge_prob=0.35):
    img = base.resize((img_size, img_size)).convert("RGBA")
    keys = list(icons_by_key)
    rng.shuffle(keys)
    n = rng.randint(3, min(max_champs, len(keys))) if keys else 0
    labels = []
    placed = []
    for key in keys[:n]:
        size = rng.randint(*icon_px)
        ring_denom = rng.choice([8, 10, 12, 14])  # real ring thickness varies by mode
        icon = _with_ring(circle_mask(icons_by_key[key], size), rng.choice(list(_RINGS.values())), ring_denom)
        if rng.random() < 0.3:
            icon = icon.rotate(rng.uniform(-15, 15))
        cx = rng.randint(size, img_size - size)
        cy = rng.randint(size, img_size - size)
        img.alpha_composite(icon, (cx - size // 2, cy - size // 2))
        placed.append((cx - size // 2, cy - size // 2, size))
        labels.append(yolo_label(class_index[key], cx, cy, size, img_size))
    # Badges draw from a DERIVED rng seeded off the main stream at a fixed point,
    # so toggling badge_prob can never shift icon placement (labels stay stable
    # for a given seed, and same-seed runs stay reproducible).
    badge_rng = random.Random(rng.getrandbits(32))
    for box in placed:
        if badge_rng.random() < badge_prob:
            _draw_level_badge(img, box, badge_rng)
    out = ImageEnhance.Brightness(img.convert("RGB")).enhance(rng.uniform(0.8, 1.2))
    return out, labels


def _load_icons(icons: ChampionIcons, class_list) -> dict[str, Image.Image]:
    """The icon of every champion, in the order of class_list. Downloads that fail are
    tried again. One icon still missing is an error: the model would never see that
    champion, yet it would count as known."""
    loaded: dict[str, Image.Image] = {}
    missing = class_list
    for attempt in range(_ICON_TRIES):
        if attempt:
            logging.getLogger("leaguemap.training").warning(
                "no icon yet for %d champion(s), trying again: %s", len(missing), missing
            )
            time.sleep(_ICON_WAIT_SEC)
        for k in missing:
            try:
                loaded[k] = Image.open(icons.icon_path(k)).convert("RGBA")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        missing = [k for k in class_list if k not in loaded]
        if not missing:
            return {k: loaded[k] for k in class_list}
    raise RuntimeError(f"no icon for {len(missing)} champion(s) ({error}): {missing}")


def generate_dataset(out_dir, n_images, class_list, *, base_path, icon_size=64, seed=0,
                     icons=None, val_fraction=0.1, badge_prob=0.35):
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
    icons_by_key = _load_icons(icons, class_list)
    class_index = {k: i for i, k in enumerate(class_list)}
    base = Image.open(base_path).convert("RGBA")

    for i in range(n_images):
        split = "val" if i < n_val else "train"
        img, labels = generate_sample(base, icons_by_key, class_index, rng=rng, badge_prob=badge_prob)
        img.save(out / "images" / split / f"{i:06d}.jpg", quality=rng.randint(60, 95))
        (out / "labels" / split / f"{i:06d}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels)
        )

    # Write an ABSOLUTE dataset root. Ultralytics resolves a relative `path:` against
    # the CWD (or its datasets_dir), not against this file — `path: .` made it look for
    # `<cwd>/images` and fail. as_posix() keeps it backslash-free for the YAML. It is read
    # as UTF-8, which isn't Windows' default: a user folder can be called José. Quoted,
    # because it can also be called "a #1", where YAML would take #1 for a comment.
    (out / "data.yaml").write_text(
        f"path: {json.dumps(out.resolve().as_posix(), ensure_ascii=False)}\n"
        f"train: images/train\nval: images/val\n"
        f"nc: {len(class_list)}\nnames: {json.dumps(class_list)}\n",
        encoding="utf-8",
    )
    return out

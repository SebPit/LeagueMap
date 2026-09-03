"""Compare two detector checkpoints on synthetic minimaps.

Matching is by champion NAME + center distance, not class index, so models with
different class lists (e.g. the 170-class published model vs a 173-class local
retrain) are comparable on the champions they share. This mirrors how the app
consumes detections (names, roster-masked), which is what actually matters.
"""
from __future__ import annotations

from pathlib import Path

from .synth import generate_dataset


def match_detections(gt, dets, radius: float = 10.0) -> dict:
    """Greedy nearest-first matching of detections to ground truth.

    gt: [(name, cx, cy)]; dets: [(name, cx, cy, conf)]. Names compare
    case-insensitively (model 'FiddleSticks' vs Data Dragon 'Fiddlesticks').
    """
    by_name_gt: dict[str, list[tuple[int, float, float]]] = {}
    for i, (name, x, y) in enumerate(gt):
        by_name_gt.setdefault(name.lower(), []).append((i, x, y))

    pairs = []
    for j, (name, x, y, _conf) in enumerate(dets):
        for i, gx, gy in by_name_gt.get(name.lower(), []):
            d = ((x - gx) ** 2 + (y - gy) ** 2) ** 0.5
            if d <= radius:
                pairs.append((d, i, j))

    matched_gt: set[int] = set()
    matched_det: set[int] = set()
    loc_errors: list[float] = []
    for d, i, j in sorted(pairs):
        if i in matched_gt or j in matched_det:
            continue
        matched_gt.add(i)
        matched_det.add(j)
        loc_errors.append(d)

    return {
        "tp": len(matched_gt),
        "fn": len(gt) - len(matched_gt),
        "fp": len(dets) - len(matched_det),
        "loc_errors": loc_errors,
    }


def summarize(counts: dict) -> dict:
    tp, fn, fp = counts["tp"], counts["fn"], counts["fp"]
    errs = counts["loc_errors"]
    return {
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "mean_loc_err": sum(errs) / len(errs) if errs else 0.0,
        "tp": tp,
        "fn": fn,
        "fp": fp,
    }


def is_sane(stats, *, min_recall: float = 0.85, min_precision: float = 0.85) -> bool:
    """Absolute-quality floor: the model must clear a minimum recall AND
    precision on a held-out test set, independent of any old model. Catches a
    run that trained to garbage even if it happens to beat the old model."""
    return stats["recall"] >= min_recall and stats["precision"] >= min_precision


def independent_test(model_path, champions, *, base_path, out_dir, n_images: int = 1000,
                     seed: int = 999, conf: float = 0.25, device=None, badge_prob: float = 0.35) -> dict:
    """Evaluate a model on a FRESH synthetic test set it never trained on.

    Distinct seed from the training set (0) and the regression eval (123), so it
    is genuinely held out; badged (badge_prob>0) to mirror real minimap
    conditions. Returns summarized absolute stats."""
    generate_dataset(out_dir, n_images, champions, base_path=base_path, seed=seed, badge_prob=badge_prob)
    samples = load_samples(out_dir, champions)
    return summarize(evaluate_model(model_path, samples, conf=conf, device=device))


def should_install(old_stats, new_stats, *, tolerance: float = 0.03) -> bool:
    """Install gate: the new model must hold the old one's shared-champion
    quality (recall AND precision, within tolerance). Covering new champions
    never excuses a regression on the champions both models know."""
    return (
        new_stats["recall"] >= old_stats["recall"] - tolerance
        and new_stats["precision"] >= old_stats["precision"] - tolerance
    )


def load_samples(dataset_dir, class_list, img_size: int = 256):
    """(image_path, [(name, cx, cy)]) pairs from a generated dataset, both splits."""
    root = Path(dataset_dir)
    samples = []
    for split in ("train", "val"):
        for img in sorted((root / "images" / split).glob("*.jpg")):
            label = root / "labels" / split / (img.stem + ".txt")
            gt = []
            for line in label.read_text().splitlines():
                c, x, y, _w, _h = line.split()
                gt.append((class_list[int(c)], float(x) * img_size, float(y) * img_size))
            samples.append((img, gt))
    return samples


def evaluate_model(model_path, samples, *, conf: float = 0.25, radius: float = 10.0,
                   device=None, batch: int = 64) -> dict:
    """Aggregate match counts for one model over (image, gt) samples."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    totals = {"tp": 0, "fn": 0, "fp": 0, "loc_errors": []}
    for start in range(0, len(samples), batch):
        chunk = samples[start : start + batch]
        results = model.predict([str(p) for p, _ in chunk], conf=conf, verbose=False, device=device)
        for (_, gt), res in zip(chunk, results):
            dets = [
                (model.names[int(c)], float(xywh[0]), float(xywh[1]), float(cf))
                for c, xywh, cf in zip(
                    res.boxes.cls.tolist(), res.boxes.xywh.tolist(), res.boxes.conf.tolist()
                )
            ]
            m = match_detections(gt, dets, radius=radius)
            totals["tp"] += m["tp"]
            totals["fn"] += m["fn"]
            totals["fp"] += m["fp"]
            totals["loc_errors"].extend(m["loc_errors"])
    return totals


def compare(old_model, new_model, *, n_images: int = 2000, base_path, out_dir="data/datasets/eval",
            seed: int = 123, conf: float = 0.25, device=None, badge_prob: float = 0.0) -> dict:
    """Old vs new on shared champions, plus new model on its exclusive champions.

    The shared eval set contains only champions BOTH models know, so any gap
    there is a genuine regression rather than a coverage difference. It is
    generated clean (badge_prob=0) by default: the regression check compares on
    the kind of data the OLD model was trained for, per the install criterion.
    """
    from .champions import model_champion_keys

    old_names = {n.lower() for n in model_champion_keys(old_model)}
    new_classes = model_champion_keys(new_model)
    shared = [n for n in new_classes if n.lower() in old_names]
    exclusive = [n for n in new_classes if n.lower() not in old_names]

    shared_dir = Path(out_dir) / "shared"
    generate_dataset(shared_dir, n_images, shared, base_path=base_path, seed=seed, badge_prob=badge_prob)
    samples = load_samples(shared_dir, shared)
    report = {
        "shared_champions": len(shared),
        "old": summarize(evaluate_model(old_model, samples, conf=conf, device=device)),
        "new": summarize(evaluate_model(new_model, samples, conf=conf, device=device)),
    }

    # The 3-champ exclusive set needs >=3 champions per image; skip if smaller.
    if len(exclusive) >= 3:
        excl_dir = Path(out_dir) / "exclusive"
        n_excl = max(200, n_images // 10)
        generate_dataset(excl_dir, n_excl, exclusive, base_path=base_path, seed=seed + 1)
        excl_samples = load_samples(excl_dir, exclusive)
        report["exclusive_champions"] = exclusive
        report["new_on_exclusive"] = summarize(
            evaluate_model(new_model, excl_samples, conf=conf, device=device)
        )
    return report

"""Retraining CLI:  python -m leaguemap.training <check|pull|generate|train|update>

- check    : list champions on the current patch the model can't classify
- pull     : download the newest *published* model from the public HF repo (no training)
- generate : build a synthetic dataset for the current champion list
- train    : fine-tune (warm start) on a dataset
- update   : full auto flow — check, try an updated upstream model, else retrain

`pull` is the fast path (update_model.bat): it just grabs the author's latest weights.
`update` (retrain.bat) is the thorough path: if the published model still lacks the
newest champions it trains a fresh one locally, warm-started from the current weights.
"""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

DEFAULT_REPO = "boboyes/leagueoflegends-minimap-detection"
MODELS_DIR = "data/models/boboyes"
DEFAULT_MODEL = f"{MODELS_DIR}/yolo11s-minimap.pt"
BASE_MAP = "reference/DeeperLeague/assets/lolmap.png"
SYNTH_DIR = "data/datasets/synthetic"


def _coverage_report(model_path) -> list[str]:
    """Print how many current champions a model covers; return the missing ones."""
    from .champions import current_champion_keys, missing_champions, model_champion_keys

    current = current_champion_keys()
    classes = model_champion_keys(model_path)
    missing = missing_champions(current, classes)
    name = Path(model_path).name
    if missing:
        print(f"  {name}: {len(classes)} classes, missing {len(missing)} current champion(s): {missing}")
    else:
        print(f"  {name}: {len(classes)} classes -- covers every current champion.")
    return missing


def _install_model(src, name=None) -> Path:
    """Copy a model into the app's default models dir so it's used without --model.

    The first time it overwrites a stock file it keeps a one-time backup at <name>.orig
    so the original published weights are never lost."""
    src = Path(src)
    dst = Path(MODELS_DIR) / (name or src.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    backup = dst.with_suffix(dst.suffix + ".orig")
    if dst.exists() and not backup.exists():
        shutil.copy2(dst, backup)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return dst


def _pull(args) -> int:
    """Download the newest published model(s) from the public HF repo. Never trains."""
    from huggingface_hub import hf_hub_download

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    # Default to refreshing whatever .pt files are already here (the app uses yolo11s).
    files = args.files or sorted(p.name for p in dest.glob("*.pt")) or [
        "yolo11n-minimap.pt",
        "yolo11s-minimap.pt",
    ]
    print(f"Pulling newest model(s) from {args.repo}: {files}")

    pulled: list[Path] = []
    for fname in files:
        try:
            path = hf_hub_download(args.repo, fname, local_dir=str(dest))
            pulled.append(Path(path))
            print(f"  [ok]   {fname} -> {path}")
        except Exception as exc:
            print(f"  [fail] {fname}: {exc}")

    if not pulled:
        print("No model files were pulled. Check the internet connection and the repo name.")
        return 1

    print("Champion coverage of the pulled model(s):")
    missing_sets: dict[str, list[str]] = {}
    for p in pulled:
        try:
            missing_sets[p.name] = _coverage_report(p)
        except Exception as exc:
            print(f"  (coverage check skipped for {p.name}: {exc})")
    still_missing = max(missing_sets.values(), key=len) if missing_sets else []

    if still_missing:
        print(
            "\nThe newest PUBLISHED model still does not include the champion(s) above.\n"
            "Pulling cannot add them -- only retraining can. Run retrain.bat (needs the GPU) to add them."
        )
    print(f"\nDone. The app loads {DEFAULT_MODEL} by default, so just start LeagueMap normally.")
    return 0


def _update(args) -> int:
    from huggingface_hub import hf_hub_download

    from .champions import current_champion_keys, missing_champions, model_champion_keys
    from .pipeline import decide_action
    from .synth import generate_dataset
    from .train import train

    current = current_champion_keys()
    missing = missing_champions(current, model_champion_keys(args.model))
    if not missing:
        print("Up to date -- the model already knows every current champion.")
        return 0
    print(f"Missing {len(missing)} champion(s): {missing}")

    upstream_newer = False
    up = None
    try:
        up = hf_hub_download(
            args.repo,
            Path(args.model).name,
            local_dir="data/models/boboyes_latest",
        )
        upstream_newer = len(missing_champions(current, model_champion_keys(up))) < len(missing)
    except Exception as exc:
        print("Upstream check failed (continuing to local retrain):", exc)

    action = decide_action(missing, upstream_newer)
    print("Decision:", action)
    if action == "pull_upstream":
        installed = _install_model(up)
        print("The author's latest published model covers the new champion(s); installed it:")
        print(f"  {installed}")
        print("Start LeagueMap normally -- it will use the updated model.")
        return 0

    if args.no_retrain:
        print(
            "No published model covers the new champion(s) yet, and --no-retrain was set.\n"
            "Nothing was trained. Use update_model.bat to just pull, or re-run without --no-retrain."
        )
        return 0

    print(f"Generating {args.num} synthetic images for {len(current)} champions...")
    generate_dataset(SYNTH_DIR, args.num, current, base_path=args.base)
    print("Training (warm start from current weights)...")
    best = train(Path(SYNTH_DIR) / "data.yaml", args.model, epochs=args.epochs)
    installed = _install_model(best, name=Path(args.model).name)
    print(f"Retrained model -> {best}")
    print(f"Installed as     -> {installed}")
    print("Start LeagueMap normally -- it will use the retrained model.")
    return 0


def main(argv=None) -> int:
    from ..logsetup import setup_logging

    setup_logging(logging.INFO, Path("data/training.log"))

    p = argparse.ArgumentParser(prog="python -m leaguemap.training")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="list champions the model is missing")
    c.add_argument("--model", default=DEFAULT_MODEL)

    pl = sub.add_parser("pull", help="download the newest published model (no training)")
    pl.add_argument("--repo", default=DEFAULT_REPO)
    pl.add_argument("--dest", default=MODELS_DIR)
    pl.add_argument("--files", nargs="*", default=None, help="specific .pt files (default: refresh existing)")

    g = sub.add_parser("generate", help="build a synthetic dataset")
    g.add_argument("--out", default=SYNTH_DIR)
    g.add_argument("-n", "--num", type=int, default=20000)
    g.add_argument("--base", default=BASE_MAP)

    t = sub.add_parser("train", help="fine-tune on a dataset")
    t.add_argument("--data", required=True)
    t.add_argument("--weights", default=DEFAULT_MODEL)
    t.add_argument("--epochs", type=int, default=60)

    u = sub.add_parser("update", help="auto: check -> pull upstream or retrain")
    u.add_argument("--model", default=DEFAULT_MODEL)
    u.add_argument("--repo", default=DEFAULT_REPO)
    u.add_argument("-n", "--num", type=int, default=20000)
    u.add_argument("--epochs", type=int, default=60)
    u.add_argument("--base", default=BASE_MAP)
    u.add_argument(
        "--no-retrain",
        action="store_true",
        help="if no published model covers the new champs, stop instead of training",
    )

    args = p.parse_args(argv)

    if args.cmd == "check":
        from .pipeline import check

        missing = check(args.model)
        print(f"Missing ({len(missing)}): {missing}" if missing else "Up to date -- no missing champions.")
        return 0
    if args.cmd == "pull":
        return _pull(args)
    if args.cmd == "generate":
        from .champions import current_champion_keys
        from .synth import generate_dataset

        classes = current_champion_keys()
        print(f"Generating {args.num} images for {len(classes)} champions -> {args.out}")
        generate_dataset(args.out, args.num, classes, base_path=args.base)
        print("Done.", Path(args.out) / "data.yaml")
        return 0
    if args.cmd == "train":
        from .train import train

        print("Trained ->", train(args.data, args.weights, epochs=args.epochs))
        return 0
    if args.cmd == "update":
        return _update(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

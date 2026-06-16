"""Retraining CLI:  python -m leaguemap.training <check|generate|train|update>

- check    : list champions on the current patch the model can't classify
- generate : build a synthetic dataset for the current champion list
- train    : fine-tune (warm start) on a dataset
- update   : full auto flow — check, try an updated upstream model, else retrain
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

DEFAULT_MODEL = "data/models/boboyes/yolo11s-minimap.pt"
BASE_MAP = "reference/DeeperLeague/assets/lolmap.png"
SYNTH_DIR = "data/datasets/synthetic"


def _update(args) -> int:
    from huggingface_hub import hf_hub_download

    from .champions import current_champion_keys, missing_champions, model_champion_keys
    from .pipeline import decide_action
    from .synth import generate_dataset
    from .train import train

    current = current_champion_keys()
    missing = missing_champions(current, model_champion_keys(args.model))
    if not missing:
        print("Up to date — the model already knows every current champion.")
        return 0
    print(f"Missing {len(missing)} champion(s): {missing}")

    upstream_newer = False
    try:
        up = hf_hub_download(
            "boboyes/leagueoflegends-minimap-detection",
            Path(args.model).name,
            local_dir="data/models/boboyes_latest",
        )
        upstream_newer = len(missing_champions(current, model_champion_keys(up))) < len(missing)
    except Exception as exc:
        print("Upstream check failed (continuing to local retrain):", exc)

    action = decide_action(missing, upstream_newer)
    print("Decision:", action)
    if action == "pull_upstream":
        print("The author's latest model covers the new champions. Use it:")
        print(f"  python -m leaguemap --model data/models/boboyes_latest/{Path(args.model).name}")
        return 0

    print(f"Generating {args.num} synthetic images for {len(current)} champions…")
    generate_dataset(SYNTH_DIR, args.num, current, base_path=args.base)
    print("Training (warm start from current weights)…")
    best = train(Path(SYNTH_DIR) / "data.yaml", args.model, epochs=args.epochs)
    print(f"Retrained model -> {best}")
    print(f"Use it:  python -m leaguemap --model {best}")
    return 0


def main(argv=None) -> int:
    from ..logsetup import setup_logging

    setup_logging(logging.INFO, Path("data/training.log"))

    p = argparse.ArgumentParser(prog="python -m leaguemap.training")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="list champions the model is missing")
    c.add_argument("--model", default=DEFAULT_MODEL)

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
    u.add_argument("-n", "--num", type=int, default=20000)
    u.add_argument("--epochs", type=int, default=60)
    u.add_argument("--base", default=BASE_MAP)

    args = p.parse_args(argv)

    if args.cmd == "check":
        from .pipeline import check

        missing = check(args.model)
        print(f"Missing ({len(missing)}): {missing}" if missing else "Up to date — no missing champions.")
        return 0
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

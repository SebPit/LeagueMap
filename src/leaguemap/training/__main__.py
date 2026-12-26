"""Retraining CLI:  python -m leaguemap.training <check|pull|generate|train|update>

- check    : list champions on the current patch the model can't classify
- pull     : download the newest *published* model from the public HF repo (no training)
- generate : build a synthetic dataset for the current champion list
- train    : fine-tune (warm start) on a dataset
- update   : full auto flow — check, try an updated upstream model, else retrain

`pull` is the fast path: it just grabs the author's latest weights.
`update` is the thorough path: if the published model still lacks the
newest champions it trains a fresh one locally, warm-started from the current weights.
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import traceback
from pathlib import Path

from ..app_config import model_display_label, save_model_choice
from ..paths import TypedPath, enter_project_root
from . import DEFAULT_EPOCHS, DEFAULT_NUM_IMAGES, DEFAULT_PATIENCE  # shared, validated defaults
from . import MODEL_NAME_HINT, free_model_name, model_file, valid_model_name
from .console import FROM_NEXT_START, LOG_FILE, log_result


def local_work_dir() -> Path:
    """Where heavy training artifacts (datasets, runs) go: a LOCAL disk.

    On Windows the checkout may live on \\\\wsl.localhost, where reading 40k
    small files per epoch over the 9P share adds hours; %USERPROFILE% is
    always local NTFS. Elsewhere the checkout's data/ dir is already local."""
    return Path.home() / ".leaguemap" if os.name == "nt" else Path("data")


DEFAULT_REPO = "boboyes/leagueoflegends-minimap-detection"
MODELS_DIR = "data/models/boboyes"
DEFAULT_MODEL = f"{MODELS_DIR}/yolo11s-minimap.pt"
CONFIG_FILE = "data/config.json"  # the app's settings, with the model it starts with
BASE_MAP = "assets/lolmap.png"
SYNTH_DIR = str(local_work_dir() / "datasets" / "synthetic")
DATASET_PARTS = ("images", "labels", "data.yaml")  # what generate_dataset() replaces
TRAIN_DIR = "data/models/retrained"  # where `train` writes to


def _hf_fetch(repo: str, filename: str) -> Path:
    """Download `filename` from HF into local_work_dir().

    huggingface_hub file-locks inside local_dir, and on Windows msvcrt.locking
    fails (EINVAL) on the \\\\wsl.localhost share the checkout lives on — so the
    download itself must land on local disk; only the finished file is copied over."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, local_dir=str(local_work_dir() / "hf" / repo)))


def _print_regression(report: dict) -> None:
    """Print a compare() report's old/new (and exclusive) champion stats."""
    for tag in ("old", "new"):
        s = report[tag]
        print(
            f"  {tag:3s}: recall {s['recall']:.3f}  precision {s['precision']:.3f}  "
            f"mean-loc-err {s['mean_loc_err']:.2f}px  (tp {s['tp']} fn {s['fn']} fp {s['fp']})"
        )
    if "new_on_exclusive" in report:
        s = report["new_on_exclusive"]
        print(
            f"  new-only champions {report['exclusive_champions']}: "
            f"recall {s['recall']:.3f}  precision {s['precision']:.3f}"
        )


def _quality_gates(run, new_model, base_model, current, base_map) -> tuple[bool, bool]:
    """Both post-training checks, printed. Returns (sane, regression_ok):

    - sane: absolute quality on a fresh, held-out, badged test set (does the new
      model even make sense on its own).
    - regression_ok: no worse than the base on the champions both know, on clean
      old-style data.
    A model should be installed only when BOTH hold (or the user forces)."""
    from .evaluate import compare, independent_test, is_sane, should_install

    run.track(local_work_dir() / "datasets" / "test")
    run.track(local_work_dir() / "datasets" / "eval")

    print("Independent test (held-out, badged, unseen during training)...")
    test = independent_test(
        new_model, current, base_path=base_map,
        out_dir=str(local_work_dir() / "datasets" / "test"),
    )
    print(
        f"  test: recall {test['recall']:.3f}  precision {test['precision']:.3f}  "
        f"mean-loc-err {test['mean_loc_err']:.2f}px  (tp {test['tp']} fn {test['fn']} fp {test['fp']})"
    )
    sane = is_sane(test)
    print("Sanity:", "PASS" if sane else "FAIL")

    print("Regression check: base vs new on shared champions...")
    report = compare(
        base_model, new_model, n_images=2000, base_path=base_map,
        out_dir=str(local_work_dir() / "datasets" / "eval"),
    )
    _print_regression(report)
    regression_ok = should_install(report["old"], report["new"])
    print("Regression gate:", "PASS" if regression_ok else "FAIL")
    return sane, regression_ok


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


def _install_model(src, name=None, models_dir=None) -> Path:
    """Copy a model into models_dir, by default the app's so it's used without --model.

    The first time it overwrites a stock file it keeps a one-time backup at
    <name>.orig.pt — the .pt suffix stays last so YOLO can still load the backup
    (for the model dropdown and `training compare`)."""
    src = Path(src)
    dst = Path(models_dir or MODELS_DIR) / (name or src.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    backup = dst.with_suffix(".orig.pt")
    if dst.exists() and not backup.exists():
        shutil.copy2(dst, backup)
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return dst


def _pick_hint(model) -> str:
    """`pull` and `update` only replace a file. The app starts with the model selected
    last, which a training can have set active too, so say what to select."""
    label = model_display_label(str(model))
    return f"Pick {label} in the Model dropdown if another model is selected there."


def _pull(args) -> int:
    """Download the newest published model(s) from the public HF repo. Never trains.

    Each file is installed only once it loads, so a bad download never replaces a
    working model."""
    from .champions import model_champion_keys

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    # Default to refreshing whatever .pt files are already here (the app uses yolo11s).
    files = args.files or sorted(
        p.name for p in dest.glob("*.pt") if not p.name.endswith(".orig.pt")  # our own backups
    ) or [
        "yolo11n-minimap.pt",
        "yolo11s-minimap.pt",
    ]
    print(f"Pulling newest model(s) from {args.repo}: {files}")

    pulled: list[Path] = []
    broken: list[str] = []
    for fname in files:
        try:
            path = _hf_fetch(args.repo, fname)
            try:
                model_champion_keys(path)
            except Exception as exc:
                broken.append(fname)
                raise RuntimeError(f"not installed, the downloaded file doesn't load: {exc}") from exc
            pulled.append(_install_model(path, fname, dest))
            print(f"  [ok]   {fname} -> {pulled[-1]}")
        except Exception as exc:
            print(f"  [fail] {fname}: {exc}")

    if not pulled:
        if not broken:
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
            "Pulling cannot add them -- only retraining can. Run "
            "`python -m leaguemap.training update` (needs the GPU) to add them."
        )
    print(f"\nDone. Start LeagueMap normally. {_pick_hint(DEFAULT_MODEL)}")
    return 1 if broken else 0


def _update(args, run) -> int:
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

    up = None
    up_missing = None
    try:
        up = _hf_fetch(args.repo, Path(args.model).name)
        up_missing = missing_champions(current, model_champion_keys(up))
    except Exception as exc:
        print("Upstream check failed (continuing to local retrain):", exc)

    action = decide_action(missing, upstream_missing=up_missing)
    print("Decision:", action)
    if action == "pull_upstream":
        installed = _install_model(up)
        print("The author's latest published model covers the new champion(s); installed it:")
        print(f"  {installed}")
        print(f"Start LeagueMap normally to use it. {_pick_hint(installed)}")
        return 0

    if args.no_retrain:
        print(
            "No published model covers the new champion(s) yet, and --no-retrain was set.\n"
            "Nothing was trained. Run `python -m leaguemap.training pull` to just get the newest\n"
            "published model, or re-run without --no-retrain."
        )
        return 0

    # Warm-start from the best available weights: the upstream model, if it
    # covers more current champions than the installed one.
    base_weights = args.model
    if up is not None and up_missing is not None and len(up_missing) < len(missing):
        print(f"Upstream model is better ({len(up_missing)} missing vs {len(missing)}); warm-starting from it.")
        base_weights = up

    print(f"Generating {args.num} synthetic images for {len(current)} champions...")
    run.track(SYNTH_DIR)
    generate_dataset(SYNTH_DIR, args.num, current, base_path=args.base)
    print(f"Training (warm start from {base_weights})...")
    # Claimed only now: until training starts it may hold the previous candidate.
    runs = run.track(local_work_dir() / "runs" / "minimap")
    best = train(
        Path(SYNTH_DIR) / "data.yaml",
        base_weights,
        out_dir=str(local_work_dir() / "runs"),
        epochs=args.epochs,
    )
    run.keep(runs, best)
    print(f"Retrained model -> {best}")

    # Install criteria: the new model must make sense on its own (independent
    # test) AND be no worse than the old one on the champions both know, on top
    # of covering the new ones.
    sane, regression_ok = _quality_gates(run, best, args.model, current, args.base)
    if not (sane and regression_ok) and not args.force:
        reason = "failed the independent-test sanity floor" if not sane else "regressed vs the old model"
        copy_to = model_file(free_model_name("update-failed"))
        print(
            f"\nThe new model is kept: {best}\n"
            f"To use it anyway, copy it to {copy_to}, restart LeagueMap\n"
            "and pick it in the Model dropdown. Do that before you run `update` again, because\n"
            "that trains a new model into the same folder. `update --force` does so too, but\n"
            "installs the new model even if it fails the checks."
        )
        log_result(f"Update finished. NOT installed: the new model {reason}.")
        return 1

    installed = _install_model(best, name=Path(args.model).name)
    print(f"Installed as     -> {installed}")
    log_result(
        "Update finished: the retrained model is installed. Start LeagueMap normally to use it. "
        + _pick_hint(installed)
    )
    return 0


def _make(args, run) -> int:
    """Make/retrain a named model: generate -> warm-start train -> gate -> save.

    Unlike `update` (which pull-shortcuts and always targets the default model),
    `make` trains a model the user names, saves it under data/models/<name>/ so
    it appears in the app's Model dropdown, and only sets it as the active model
    when it passes both checks (or --force)."""
    from .champions import current_champion_keys
    from .synth import generate_dataset
    from .train import train

    if not valid_model_name(args.name):
        print(f"Invalid --name {args.name!r}. {MODEL_NAME_HINT}")
        return 1
    if model_file(args.name).exists() and not args.overwrite:
        print(
            f"There is already a model named '{args.name}'. Choose another name, for example "
            f"'{free_model_name(args.name, for_a_run=True)}', or add --overwrite to replace it."
        )
        return 1

    current = current_champion_keys()

    base = args.weights
    if base == "latest":
        print("Fetching the latest published model to warm-start from…")
        base = _hf_fetch(args.repo, Path(DEFAULT_MODEL).name)

    # Let generate_dataset's own default badge probability stand unless disabled.
    badge_kw = {"badge_prob": 0.0} if args.no_badges else {}
    synth = run.track(local_work_dir() / "datasets" / f"synth_{args.name}")
    print(f"Generating {args.num} synthetic images for {len(current)} champions (badges={not args.no_badges})…")
    generate_dataset(str(synth), args.num, current, base_path=args.base_map, **badge_kw)

    print(f"Training '{args.name}' (warm start from {base}, {args.epochs} epochs, patience {args.patience})…")
    # Claimed only now, as in _update: it may hold the model of a run that failed later on.
    runs = run.track(local_work_dir() / "runs" / args.name)
    best = train(
        Path(synth) / "data.yaml",
        base,
        out_dir=str(runs),
        epochs=args.epochs,
        patience=args.patience,
    )
    run.keep(runs, best)
    # Not needed any more. Each run has its own name, so they would pile up on the disk.
    print("Deleting the training images…")
    shutil.rmtree(synth, ignore_errors=True)

    # Two checks before it is saved: the model must make sense on its own
    # (independent, held-out, badged test) AND be no worse than its warm-start
    # base on the champions both know. With --set-default this base may differ
    # from the default it overwrites, so the regression gate means "no worse than
    # what it trained from" — deliberate, since that base is our best comparison.
    # Saved only afterwards: with --overwrite the base can be the file it replaces.
    error = None
    try:
        sane, regression_ok = _quality_gates(run, best, base, current, args.base_map)
    except Exception as exc:  # e.g. no GPU memory left, which says nothing about the model
        traceback.print_exc()
        sane = regression_ok = False
        error = " ".join(f"{type(exc).__name__}: {exc}".split())[:120]

    if error is not None:
        verdict = f"could not be checked ({error})"
    elif not sane:
        verdict = "failed the independent-test sanity floor"
    else:
        verdict = "passed the checks" if regression_ok else "regressed on shared champions"
    done = f"Training '{args.name}' finished: the new model {verdict}"
    wanted = (sane and regression_ok) or (args.set_default and args.force)

    # Under data/models/<name>/ the app's Model dropdown lists it. A failed or unchecked
    # model gets a name that says so, and only --overwrite lets a good one replace another.
    name = args.name if wanted else f"{args.name}-{'failed' if error is None else 'unchecked'}"
    if not (wanted and args.overwrite):
        name = free_model_name(name)
    dest = model_file(name)
    folder = run.track(dest.parent.parent, only_if_new=True)  # half a copy mustn't stay there
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest)
    run.keep(folder, dest)
    print(f"Saved new model -> {dest}")

    if not wanted:
        kept = f"It is kept as '{name}' and replaced nothing."
        if args.set_default:
            log_result(f"{done}. It was NOT made the active model (--force overrides that). {kept}")
            return 1
        log_result(f"{done}. {kept}")
    elif args.set_default:
        installed = _install_model(dest, name=Path(DEFAULT_MODEL).name)
        print(f"Set as active model -> {installed}")
        # The app starts with the model last picked there, so this one has to be the pick.
        save_model_choice(CONFIG_FILE, dest.as_posix())
        log_result(f"{done}. {FROM_NEXT_START}")
    else:
        # An app that uses it already still has the old weights loaded.
        log_result(
            f"{done}. Pick '{name}' in the Model dropdown, or restart LeagueMap if it is "
            "picked already."
        )
    return 0


def _kept(run) -> str:
    """For the result of a run that ended early: where its model is, once it has one."""
    if run is None or run.result is None:
        return ""
    return f" after the training (the trained model is kept: {run.result})"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m leaguemap.training")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="list champions the model is missing")
    c.add_argument("--model", default=DEFAULT_MODEL, action=TypedPath)

    pl = sub.add_parser("pull", help="download the newest published model (no training)")
    pl.add_argument("--repo", default=DEFAULT_REPO)
    pl.add_argument("--dest", default=MODELS_DIR, action=TypedPath)
    pl.add_argument("--files", nargs="*", default=None, help="specific .pt files (default: refresh existing)")

    g = sub.add_parser("generate", help="build a synthetic dataset")
    g.add_argument("--out", default=SYNTH_DIR, action=TypedPath,
                   help="folder for the dataset; it must not hold another one yet")
    g.add_argument("-n", "--num", type=int, default=DEFAULT_NUM_IMAGES)
    g.add_argument("--base", default=BASE_MAP, action=TypedPath)
    g.add_argument("--overwrite", action="store_true",
                   help=f"delete and replace what the --out folder has of {', '.join(DATASET_PARTS)}")

    t = sub.add_parser("train", help="fine-tune on a dataset")
    t.add_argument("--data", required=True, action=TypedPath)
    t.add_argument("--weights", default=DEFAULT_MODEL, action=TypedPath)
    t.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    t.add_argument("--overwrite", action="store_true",
                   help=f"replace the model an earlier `train` left in {TRAIN_DIR}")

    cp = sub.add_parser("compare", help="old vs new model on shared champions (regression check)")
    cp.add_argument("--old", default=DEFAULT_MODEL.replace(".pt", ".orig.pt"), action=TypedPath)
    cp.add_argument("--new", default=DEFAULT_MODEL, action=TypedPath)
    cp.add_argument("-n", "--num", type=int, default=2000)
    cp.add_argument("--base", default=BASE_MAP, action=TypedPath)

    u = sub.add_parser("update", help="auto: check -> pull upstream or retrain")
    u.add_argument("--model", default=DEFAULT_MODEL, action=TypedPath)
    u.add_argument("--repo", default=DEFAULT_REPO)
    u.add_argument("-n", "--num", type=int, default=DEFAULT_NUM_IMAGES)
    u.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    u.add_argument("--base", default=BASE_MAP, action=TypedPath)
    u.add_argument(
        "--no-retrain",
        action="store_true",
        help="if no published model covers the new champs, stop instead of training",
    )
    u.add_argument(
        "--force",
        action="store_true",
        help="install the retrained model even if it fails the checks",
    )

    m = sub.add_parser("make", help="make/retrain a NAMED model with custom parameters")
    m.add_argument("--name", required=True, help="output model name (saved to data/models/<name>/)")
    m.add_argument("--weights", default=DEFAULT_MODEL, action=TypedPath,
                   help="base model to warm-start from, or 'latest'")
    m.add_argument("--repo", default=DEFAULT_REPO)
    m.add_argument("-n", "--num", type=int, default=DEFAULT_NUM_IMAGES)
    m.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    m.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    m.add_argument("--no-badges", action="store_true", help="disable level-badge augmentation")
    m.add_argument("--base-map", default=BASE_MAP, action=TypedPath)
    m.add_argument("--overwrite", action="store_true", help="replace the model of that name, if there is one")
    m.add_argument("--set-default", action="store_true", help="make it the app's active model if it passes the checks")
    m.add_argument("--force", action="store_true", help="with --set-default: do so even if it fails the checks")
    return p


def main(argv=None) -> int:
    from ..logsetup import setup_logging

    setup_logging(logging.INFO, LOG_FILE)
    args = _build_parser().parse_args(argv)

    if args.cmd == "check":
        from .pipeline import check

        missing = check(args.model)
        print(f"Missing ({len(missing)}): {missing}" if missing else "Up to date -- no missing champions.")
        return 0
    if args.cmd == "pull":
        return _pull(args)
    if args.cmd == "generate":
        from .champions import current_champion_keys
        from .scratch import take_over
        from .synth import generate_dataset

        # In a folder the user named, these can be a dataset of his own.
        there = [part for part in DATASET_PARTS if (Path(args.out) / part).exists()]
        if there and args.out != SYNTH_DIR and not args.overwrite:
            print(
                f"{args.out} already has {', '.join(there)}. Choose another folder, or add "
                "--overwrite to delete and replace them."
            )
            return 1
        classes = current_champion_keys()
        print(f"Generating {args.num} images for {len(classes)} champions -> {args.out}")
        take_over(local_work_dir(), args.out)  # an `update` that was killed may still name it
        generate_dataset(args.out, args.num, classes, base_path=args.base)
        print("Done.", Path(args.out) / "data.yaml")
        return 0
    if args.cmd == "train":
        from .train import train

        best = Path(TRAIN_DIR) / "minimap" / "weights" / "best.pt"
        if best.exists() and not args.overwrite:
            print(
                f"{best} is there already, from an earlier `train`. To keep it, copy it to "
                f"{model_file(free_model_name('my-model'))} first. Then add --overwrite."
            )
            return 1
        print("Trained ->", train(args.data, args.weights, out_dir=TRAIN_DIR, epochs=args.epochs))
        return 0
    if args.cmd == "compare":
        from .evaluate import compare

        report = compare(
            args.old, args.new, n_images=args.num, base_path=args.base,
            # Not "eval": a `make` or `update` that is running has the images of its checks there.
            out_dir=str(local_work_dir() / "datasets" / "compare"),
        )
        print(f"Shared champions ({report['shared_champions']}), {args.num} synthetic images:")
        for tag, label in (("old", args.old), ("new", args.new)):
            s = report[tag]
            print(
                f"  {tag:3s} {label}: recall {s['recall']:.3f}  precision {s['precision']:.3f}  "
                f"mean-loc-err {s['mean_loc_err']:.2f}px  (tp {s['tp']} fn {s['fn']} fp {s['fp']})"
            )
        if "new_on_exclusive" in report:
            s = report["new_on_exclusive"]
            print(
                f"  new-only champions {report['exclusive_champions']}: recall {s['recall']:.3f}  "
                f"precision {s['precision']:.3f}  (tp {s['tp']} fn {s['fn']} fp {s['fp']})"
            )
        return 0
    if args.cmd in ("update", "make"):
        from .scratch import running, scratch_run, sweep

        # A console closed mid-run (or a killed process) never got to clean up.
        if removed := sweep(local_work_dir()):
            print(f"Removed {len(removed)} leftover temporary path(s) from an interrupted run.")
        if running(local_work_dir()):  # they share folders, which a failing run deletes
            print("A training run is already going. Start this one when it has ended.")
            return 1
        what = "Update" if args.cmd == "update" else f"Training '{args.name}'"
        run = None
        try:
            with scratch_run(local_work_dir(), what) as run:
                return (_update if args.cmd == "update" else _make)(args, run)
        except KeyboardInterrupt:
            log_result(f"{what} was interrupted{_kept(run)}.")
            raise
        except Exception as exc:
            log_result(f"{what} failed{_kept(run)}: {type(exc).__name__}: {exc}")
            raise
    return 1


if __name__ == "__main__":
    enter_project_root()
    raise SystemExit(main())

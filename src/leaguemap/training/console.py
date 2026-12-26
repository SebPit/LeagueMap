"""The console window the app opens for a training run on Windows.

It would close together with the run, and take the result with it. So here the run is
a child process, and the window then waits for a key. A child, so that this also works
after a hard crash, and the GPU is free again while the window waits.

Every run logs its result as one marked line, which the app reads for its status line.
"""
from __future__ import annotations

import logging
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from ..logsetup import get_logger, setup_logging
from ..paths import enter_project_root
from . import free_model_name, model_file

LOG_FILE = Path("data/training.log")
RESULT = "Result: "
# Ends the result of a run that made its model the app's active one; the app looks for it.
FROM_NEXT_START = "LeagueMap uses it from its next start."


def log_result(text: str) -> None:
    """Log a run's result, on one line."""
    get_logger("training").info("%s%s", RESULT, " ".join(text.split())[:400])


def log_end() -> int:
    """Where the log ends now; pass it to result_after() for a run started next."""
    return LOG_FILE.stat().st_size if LOG_FILE.exists() else 0


def result_after(start: int, name: str) -> str | None:
    """The last result logged after `start` by the training run of that name, or None.
    Other runs, started in a terminal, write to the same log."""
    if not LOG_FILE.exists():
        return None
    with LOG_FILE.open("rb") as f:
        f.seek(start)
        lines = f.read().decode("utf-8", errors="replace").splitlines()
    own = " ".join(f"{RESULT}Training '{name}'".split())  # as log_result() writes it
    return next((x.partition(RESULT)[2] for x in reversed(lines) if f"{own} " in x), None)


def no_result(name: str, code: int) -> str:
    """The result of the training run of that name if it logged none itself, because its
    window was closed or it crashed hard. It can have trained its model before that."""
    from .__main__ import local_work_dir  # here, because that module imports this one
    from .scratch import kept_result

    what = f"Training '{name}'"
    text = f"{what} ended without a result (exit code {code})."
    kept = kept_result(local_work_dir(), what)
    if not kept:
        return text
    copy_to = model_file(free_model_name(name))
    return (
        f"{text} The trained model is kept: {kept} — to use it, copy it to {copy_to}, "
        "restart LeagueMap and pick it in the Model dropdown."
    )


def log_closed_run(text: str) -> None:
    """Log the result of a run whose window was closed. For the app, whose own logger
    writes to another file."""
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')} INFO leaguemap.training: {RESULT}{text}\n")


def _wait_for_key() -> None:
    import msvcrt  # Windows only, like this window

    while msvcrt.kbhit():  # pressed during the run
        msvcrt.getch()
    print("\nPress any key to close this window…", flush=True)
    msvcrt.getch()


def main(argv=None) -> int:
    """Run `python -m leaguemap.training <argv>`, a `make`, then keep the window open."""
    argv = sys.argv[1:] if argv is None else argv
    # Ctrl+C reaches the run as well, which then deletes its data: wait for that.
    signal.signal(signal.SIGINT, lambda *_: None)
    try:
        name, start = argv[argv.index("--name") + 1], log_end()
        code = subprocess.call([sys.executable, "-m", "leaguemap.training", *argv])
        if result_after(start, name) is None:  # it crashed too hard to say so itself
            setup_logging(logging.INFO, LOG_FILE)
            log_result(no_result(name, code))
    except Exception:
        traceback.print_exc()
        code = 1
    _wait_for_key()
    return code


if __name__ == "__main__":
    enter_project_root()  # as the run does: its log is there
    raise SystemExit(main())

"""The project root: data/ and assets/ are paths relative to it, so the program
must run in it. A start from another directory moves there first."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).absolute().parents[2]

_started_in: Path | None = None  # set when the program was started somewhere else


def enter_project_root() -> None:
    """Make the project root the current directory, unless this already is a
    checkout (then nothing changes) or the package isn't run from one."""
    global _started_in
    here = Path.cwd()
    if (here / "src" / "leaguemap").is_dir() or not (ROOT / "assets").is_dir():
        return
    _started_in = here
    os.chdir(ROOT)


class TypedPath(argparse.Action):
    """A path option: what the user types is relative to the directory he started
    in, while the option's default stays relative to the project root."""

    def __call__(self, parser, namespace, value, option_string=None) -> None:
        if _started_in is not None and value != "latest":  # "latest": a model choice, no file
            value = str(_started_in / value)
        setattr(namespace, self.dest, value)

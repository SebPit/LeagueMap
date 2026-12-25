"""Scratch-data bookkeeping so an interrupted training run leaves nothing behind.

A run records the paths it is about to create in a journal file BEFORE creating
them. Finishing normally just drops the journal (outputs are kept); an exception
or Ctrl+C deletes the paths on the way out. Closing the console window or killing
the process gives Python no reliable chance to clean up (Windows allows ~5 s, far
too little to delete a 40k-image dataset), so `sweep()` — run by the next training
run and by the app — deletes the paths of every journal whose process is gone.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import psutil

JOURNAL_DIR = "in_progress"
log = logging.getLogger("leaguemap.training")


def _create_time(pid: int) -> float | None:
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return None


def _owner_alive(entry: dict) -> bool:
    """True if the journal's process still runs. The create time guards against
    Windows' quick PID reuse making a dead run look alive forever."""
    ct = _create_time(entry.get("pid", -1))
    return ct is not None and abs(ct - entry.get("create_time", 0.0)) < 1.0


def _remove(path: Path) -> bool:
    """Delete a file or tree; True when it is gone (retried later otherwise,
    e.g. while a just-killed dataloader worker still holds a file open)."""
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        try:
            path.unlink()
        except OSError:
            pass
    return not path.exists()


def _is_scratch(path: Path, work_dir: Path) -> bool:
    """True only strictly inside the work dir or data/models, the places runs write to."""
    roots = [work_dir.resolve(), Path("data/models").resolve()]
    path = path.resolve()
    return path not in roots and any(r in path.parents for r in roots)


class ScratchRun:
    """One run's journal: the paths to delete if the run never finishes."""

    def __init__(self, work_dir: Path) -> None:
        jdir = Path(work_dir) / JOURNAL_DIR
        jdir.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        self.journal = jdir / f"{pid}-{time.time_ns()}.json"
        self._entry = {"pid": pid, "create_time": _create_time(pid) or 0.0, "paths": []}
        self._write()

    def _write(self) -> None:
        tmp = self.journal.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._entry, indent=1))
        os.replace(tmp, self.journal)

    def track(self, path, *, only_if_new: bool = False) -> Path:
        """Register `path` for deletion on abort. With only_if_new, a path that
        already exists (e.g. re-training an existing model name) is left alone."""
        path = Path(path).resolve()
        if not (only_if_new and path.exists()):
            self._entry["paths"].append(str(path))
            self._write()
        return path

    def finish(self) -> None:
        """The run completed: keep its outputs, forget the journal."""
        self.journal.unlink(missing_ok=True)

    def abort(self) -> list[Path]:
        return _abort_entry(self.journal, self._entry)


def _abort_entry(journal: Path, entry: dict) -> list[Path]:
    work_dir = journal.parent.parent
    removed, left = [], []
    for p in map(Path, entry.get("paths", [])):
        if not _is_scratch(p, work_dir):
            log.warning("not deleting %s: it is outside %s and data/models", p, work_dir)
            continue
        (removed if _remove(p) else left).append(p)
    if left:  # keep the journal so the next sweep retries what is still locked
        entry["paths"] = [str(p) for p in left]
        journal.write_text(json.dumps(entry, indent=1))
    else:
        journal.unlink(missing_ok=True)
    return removed


def sweep(work_dir) -> list[Path]:
    """Delete the scratch data of every run whose process is no longer alive."""
    jdir = Path(work_dir) / JOURNAL_DIR
    removed: list[Path] = []
    for journal in sorted(jdir.glob("*.json")) if jdir.is_dir() else []:
        try:
            entry = json.loads(journal.read_text())
        except (OSError, ValueError):
            journal.unlink(missing_ok=True)  # torn write from a killed run: nothing tracked yet
            continue
        if not _owner_alive(entry):
            removed += _abort_entry(journal, entry)
    return removed


@contextmanager
def scratch_run(work_dir):
    """Journal a run: exceptions / Ctrl+C clean up now; hard kills via sweep()."""
    run = ScratchRun(work_dir)
    try:
        yield run
    except BaseException:
        removed = run.abort()
        if removed:
            print(f"Run interrupted — removed {len(removed)} temporary path(s).")
        raise
    run.finish()

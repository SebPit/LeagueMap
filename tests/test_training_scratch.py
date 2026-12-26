"""Interrupted training runs must not leave their temporary data behind."""
import json
import os
import sys
from pathlib import Path

import psutil
import pytest

from leaguemap.training.scratch import JOURNAL_DIR, running, scratch_run, sweep


def _mk(p: Path) -> Path:
    p.mkdir(parents=True)
    (p / "img.png").write_bytes(b"x")
    return p


def test_exception_deletes_tracked_paths_only(tmp_path):
    keep = _mk(tmp_path / "keep")
    with pytest.raises(KeyboardInterrupt):
        with scratch_run(tmp_path / "work") as run:
            synth = _mk(run.track(tmp_path / "work" / "synth"))
            raise KeyboardInterrupt
    assert not synth.exists()
    assert keep.exists()
    assert not list((tmp_path / "work" / JOURNAL_DIR).glob("*.json"))


def test_normal_finish_keeps_outputs_and_drops_journal(tmp_path):
    with scratch_run(tmp_path / "work") as run:
        synth = _mk(run.track(tmp_path / "work" / "synth"))
    assert synth.exists()
    assert not list((tmp_path / "work" / JOURNAL_DIR).glob("*.json"))


def test_only_if_new_leaves_preexisting_path_alone(tmp_path):
    existing = _mk(tmp_path / "work" / "models" / "mine")
    with pytest.raises(RuntimeError):
        with scratch_run(tmp_path / "work") as run:
            run.track(existing, only_if_new=True)
            raise RuntimeError
    assert existing.exists()


def test_an_abort_leaves_a_finished_result_alone(tmp_path):
    work = tmp_path / "work"
    with pytest.raises(KeyboardInterrupt):
        with scratch_run(work) as run:
            images, trained = _mk(run.track(work / "synth")), _mk(run.track(work / "runs" / "x"))
            run.keep(trained, trained / "img.png")
            raise KeyboardInterrupt
    assert trained.exists() and not images.exists()


def _locked(monkeypatch, *names):
    """Make these Path methods fail for a journal, as while a virus scanner reads it."""
    def _fail_for_journals(real):
        def _call(self, *args, **kw):
            if self.suffix in (".json", ".tmp"):
                raise PermissionError(13, "in use by another process", str(self))
            return real(self, *args, **kw)
        return _call

    for name in names:
        monkeypatch.setattr(Path, name, _fail_for_journals(getattr(Path, name)))


def test_a_finished_run_keeps_its_result_when_the_journal_is_locked(tmp_path, monkeypatch):
    import leaguemap.training.scratch as scratch

    work = tmp_path / "work"
    with monkeypatch.context() as m:
        with scratch_run(work) as run:
            trained = _mk(run.track(work / "runs" / "x"))
            run.keep(trained, trained / "img.png")
            _locked(m, "unlink")
    assert len(list((work / JOURNAL_DIR).glob("*.json"))) == 1
    monkeypatch.setattr(scratch, "_owner_alive", lambda entry: False)  # the run is over
    assert sweep(work) == []
    assert trained.exists()


def test_a_journal_locked_after_the_training_does_not_end_the_run(tmp_path, monkeypatch):
    work = tmp_path / "work"
    with scratch_run(work) as run:
        trained = _mk(run.track(work / "runs" / "x"))
        with monkeypatch.context() as m:
            _locked(m, "write_text")
            run.keep(trained, trained / "img.png")
        run.track(work / "datasets" / "test")  # the next entry brings the file up to date
        assert str(trained) not in json.loads(run.journal.read_text())["paths"]


def _journal(work: Path, pid: int, create_time: float, paths) -> Path:
    j = work / JOURNAL_DIR / f"{pid}-1.json"
    j.parent.mkdir(parents=True, exist_ok=True)
    j.write_text(json.dumps({"pid": pid, "create_time": create_time, "paths": [str(p) for p in paths]}))
    return j


def _dead_pid() -> int:
    pid = 999_999
    while psutil.pid_exists(pid):
        pid += 1
    return pid


def test_sweep_cleans_runs_whose_process_is_gone(tmp_path):
    """Console closed / process killed: no in-process cleanup ran."""
    work = tmp_path / "work"
    synth = _mk(work / "synth")
    j = _journal(work, _dead_pid(), 123.0, [synth])
    assert sweep(work) == [synth.resolve()] or not synth.exists()
    assert not synth.exists() and not j.exists()


def test_sweep_leaves_live_runs_alone(tmp_path):
    work = tmp_path / "work"
    synth = _mk(work / "synth")
    me = psutil.Process(os.getpid())
    j = _journal(work, me.pid, me.create_time(), [synth])
    assert sweep(work) == []
    assert synth.exists() and j.exists()


def test_sweep_treats_reused_pid_as_dead(tmp_path):
    """Windows recycles PIDs: same pid, different start time = a different process."""
    work = tmp_path / "work"
    synth = _mk(work / "synth")
    _journal(work, os.getpid(), 1.0, [synth])
    sweep(work)
    assert not synth.exists()


@pytest.mark.parametrize("only_if_new", [False, True])
def test_a_new_run_owns_a_path_that_a_dead_run_still_names(tmp_path, monkeypatch, only_if_new):
    """The dead run's journal stays while another program holds one of its folders."""
    import leaguemap.training.scratch as scratch

    work = tmp_path / "work"
    folder, other = _mk(work / "runs" / "x"), _mk(work / "synth_old")
    _journal(work, _dead_pid(), 0.0, [folder, other])
    run = scratch.ScratchRun(work, "Training 'x'")
    trained = run.track(folder, only_if_new=only_if_new) / "best.pt"
    trained.write_bytes(b"x")
    run.keep(folder, trained)
    monkeypatch.setattr(scratch, "_owner_alive", lambda entry: False)  # its window was closed
    assert sweep(work) == [other]
    assert trained.exists()


def test_a_dead_run_loses_only_what_was_taken_over(tmp_path):
    from leaguemap.training.scratch import take_over

    work = tmp_path / "work"
    images, runs = work / "datasets" / "synthetic", work / "runs" / "x"
    dead = _journal(work, _dead_pid(), 0.0, [images, runs])
    me = psutil.Process(os.getpid())
    alive = _journal(work, me.pid, me.create_time(), [images])
    (work / JOURNAL_DIR / "1-1.json").write_text("{")  # torn
    take_over(work, work / "datasets")  # its other folders are not written to
    assert json.loads(dead.read_text())["paths"] == [str(images), str(runs)]
    take_over(work, images / "mine")  # goes when the folder around it goes
    assert json.loads(dead.read_text())["paths"] == [str(runs)]
    assert json.loads(alive.read_text())["paths"] == [str(images)]


def test_a_run_goes_on_when_the_journal_of_a_dead_one_is_locked(tmp_path, monkeypatch, caplog):
    work = tmp_path / "work"
    images = work / "synth"
    dead = _journal(work, _dead_pid(), 0.0, [images])
    real = Path.write_text

    def _write_text(self, *args, **kw):
        if self == dead:
            raise PermissionError(13, "in use by another process", str(self))
        return real(self, *args, **kw)

    monkeypatch.setattr(Path, "write_text", _write_text)
    with scratch_run(work) as run:
        run.track(images)
    assert dead.name in caplog.text


def test_running_finds_a_run_of_any_process_that_still_lives(tmp_path):
    work = tmp_path / "work"
    assert not running(work)  # no run was ever started here
    _journal(work, _dead_pid(), 123.0, [])
    (work / JOURNAL_DIR / "1-1.json").write_text("{")  # torn
    assert not running(work)
    me = psutil.Process(os.getpid())
    _journal(work, me.pid, me.create_time(), [])
    assert running(work)


def test_sweep_keeps_journal_when_deletion_fails(tmp_path, monkeypatch):
    import leaguemap.training.scratch as scratch

    work = tmp_path / "work"
    synth = _mk(work / "synth")
    j = _journal(work, _dead_pid(), 0.0, [synth])
    monkeypatch.setattr(scratch, "_remove", lambda p: False)  # e.g. file still locked
    sweep(work)
    assert j.exists()  # retried by the next sweep


def test_a_swept_run_no_longer_offers_its_model(tmp_path, monkeypatch):
    """A later run of that name replaces the file: it isn't that run's when it dies early."""
    import leaguemap.training.scratch as scratch

    work = tmp_path / "work"
    run = scratch.ScratchRun(work, "Training 'x'")
    images, trained = _mk(run.track(work / "synth")), _mk(run.track(work / "runs" / "x"))
    assert scratch.kept_result(work, "Training 'x'") is None  # still training
    run.keep(trained, trained / "img.png")
    assert scratch.kept_result(work, "Training 'x'") == str(trained / "img.png")
    monkeypatch.setattr(scratch, "_owner_alive", lambda entry: False)
    monkeypatch.setattr(scratch, "_remove", lambda p: False)  # e.g. file still locked
    sweep(work)
    assert run.journal.exists() and str(images) in json.loads(run.journal.read_text())["paths"]
    assert scratch.kept_result(work, "Training 'x'") is None


def test_sweep_never_deletes_outside_the_work_dir_and_data_models(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    work = checkout / "data"  # as on Linux, where data/models lies in the work dir too
    documents = _mk(tmp_path / "Documents")
    models = _mk(work / "models")
    unfinished = _mk(models / "x")
    j = _journal(work, _dead_pid(), 0.0, [documents, work, work / "..", models, unfinished])
    assert sweep(work) == [unfinished]
    assert (documents / "img.png").exists() and (models / "img.png").exists()
    assert not unfinished.exists() and not j.exists()


def test_abort_deletes_a_model_folder_but_nothing_outside(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    documents = _mk(tmp_path / "Documents")
    with pytest.raises(KeyboardInterrupt):
        with scratch_run(tmp_path / "localdisk") as run:
            run.track(documents)
            model = _mk(run.track(Path("data/models/x")))
            raise KeyboardInterrupt
    assert documents.exists() and not model.exists()


def test_tests_never_use_the_users_own_work_folder(tmp_path_factory):
    """On Windows it is below Path.home(), which the conftest fixture redirects."""
    import ntpath

    import leaguemap.training.__main__ as cli

    home = Path(ntpath.expanduser("~"))  # what Path.home() is there
    assert tmp_path_factory.getbasetemp() in home.parents
    assert cli.SYNTH_DIR == str(cli.local_work_dir() / "datasets" / "synthetic")


# --- through the CLI ------------------------------------------------------

def _cli(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).parent))
    from test_training_make import _install_fakes

    import leaguemap.training.__main__ as cli

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    work = tmp_path / "localdisk"
    monkeypatch.setattr(cli, "local_work_dir", lambda: work)
    calls = {}
    _install_fakes(monkeypatch, tmp_path, calls)
    return cli, checkout, work


def test_make_interrupted_during_training_removes_its_temp_data(tmp_path, monkeypatch):
    cli, checkout, work = _cli(tmp_path, monkeypatch)
    run_dir = work / "runs" / "x"

    def _train(data, weights, *, out_dir, **kw):
        assert Path(out_dir) == run_dir
        _mk(Path(out_dir) / "weights")
        raise KeyboardInterrupt  # user hit Ctrl+C mid-epoch

    monkeypatch.setattr(sys.modules["leaguemap.training.train"], "train", _train)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["make", "--name", "x"])
    assert not (work / "datasets" / "synth_x").exists()
    assert not run_dir.exists()
    assert not (checkout / "data" / "models" / "x").exists()


@pytest.mark.parametrize("name", ["..", ".", "", "a/b", "a\\b", "../x", "C:x", ".hidden", "-x", "x.", "x\n"])
def test_make_refuses_a_name_that_is_not_a_plain_folder_name(tmp_path, monkeypatch, capsys, name):
    cli, checkout, work = _cli(tmp_path, monkeypatch)
    precious = _mk(work / "datasets")
    monkeypatch.setattr(
        sys.modules["leaguemap.training.synth"], "generate_dataset",
        lambda *a, **k: pytest.fail("the run started"),
    )
    assert cli.main(["make", f"--name={name}"]) == 1
    assert "Invalid --name" in capsys.readouterr().out
    assert precious.exists()


def test_make_refuses_an_absolute_name(tmp_path, monkeypatch):
    cli, checkout, work = _cli(tmp_path, monkeypatch)
    documents = _mk(tmp_path / "Documents")

    def _full_disk(*a, **k):
        raise OSError("no space left")

    monkeypatch.setattr(sys.modules["leaguemap.training.synth"], "generate_dataset", _full_disk)
    assert cli.main(["make", "--name", str(documents)]) == 1
    assert (documents / "img.png").exists()


def test_make_sweeps_leftovers_of_a_killed_run_first(tmp_path, monkeypatch):
    cli, checkout, work = _cli(tmp_path, monkeypatch)
    stale = _mk(work / "datasets" / "synth_old")
    _journal(work, _dead_pid(), 0.0, [stale])
    assert cli.main(["make", "--name", "x"]) == 0
    assert not stale.exists()
    # a finished run keeps its outputs
    assert (checkout / "data" / "models" / "x" / "weights" / "best.pt").exists()


def test_a_dataset_made_after_a_killed_update_is_kept(tmp_path, monkeypatch):
    cli, checkout, work = _cli(tmp_path, monkeypatch)
    images, runs = _mk(work / "datasets" / "synthetic"), _mk(work / "runs" / "minimap")
    monkeypatch.setattr(cli, "SYNTH_DIR", str(images))
    _journal(work, _dead_pid(), 0.0, [images, runs])
    assert cli.main(["generate"]) == 0
    assert sweep(work) == [runs]  # as the next app start does
    assert (images / "data.yaml").exists()


def test_a_sweep_during_a_run_spares_what_a_dead_run_of_that_name_left(tmp_path, monkeypatch):
    import leaguemap.training.scratch as scratch

    cli, checkout, work = _cli(tmp_path, monkeypatch)
    _journal(work, _dead_pid(), 0.0, [work / "datasets" / "synth_x", work / "runs" / "x"])
    remove = scratch._remove
    monkeypatch.setattr(scratch, "_remove", lambda p: False)  # another program is in there

    def _train(data, weights, *, out_dir, **kw):
        best = _mk(Path(out_dir)) / "img.png"
        monkeypatch.setattr(scratch, "_remove", remove)  # and now it isn't
        assert sweep(work) == []  # LeagueMap is started
        assert Path(data).exists() and best.exists()
        return best

    monkeypatch.setattr(sys.modules["leaguemap.training.train"], "train", _train)
    assert cli.main(["make", "--name", "x"]) == 0


@pytest.mark.parametrize("command", [["make", "--name", "x"], ["update"]])
def test_a_second_run_is_refused_while_one_is_going(tmp_path, monkeypatch, capsys, command):
    """Both would use the same folders, and the first to fail would delete them."""
    cli, checkout, work = _cli(tmp_path, monkeypatch)
    monkeypatch.setattr(
        sys.modules["leaguemap.training.champions"], "current_champion_keys",
        lambda: pytest.fail("the run started"),
    )
    images = _mk(work / "datasets" / "synth_x")
    me = psutil.Process(os.getpid())
    journal = _journal(work, me.pid, me.create_time(), [images])
    assert cli.main(command) == 1
    assert "already going" in capsys.readouterr().out
    assert images.exists() and journal.exists()
    # Not logged as a result: an app that waits for the first run would take it for its own.
    assert "Result: " not in (checkout / "data" / "training.log").read_text(encoding="utf-8")


def test_app_sweeps_when_the_training_console_is_closed(tmp_path, monkeypatch, qapp):
    """The app outlives a closed training console, so it does the cleanup."""
    import time
    import types

    import leaguemap.training.__main__ as cli

    sys.path.insert(0, str(Path(__file__).parent))
    from test_game_lifecycle import _make_app

    monkeypatch.chdir(tmp_path)  # the app logs the closed run in data/training.log
    (tmp_path / "data").mkdir()
    work = tmp_path / "localdisk"
    monkeypatch.setattr(cli, "local_work_dir", lambda: work)
    app = _make_app(tmp_path, monkeypatch)

    synth = _mk(work / "datasets" / "synth_x")
    _journal(work, _dead_pid(), 0.0, [synth])
    app._retrain_proc = types.SimpleNamespace(poll=lambda: 0xC000013A, returncode=0xC000013A)
    app._check_training_proc()

    deadline = time.monotonic() + 5
    while synth.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not synth.exists()

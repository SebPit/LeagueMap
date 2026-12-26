"""The result of a training run stays visible: in the run's own console window, which
waits for a key, and in the app that started it."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_game_lifecycle import (  # noqa: F401 (an autouse fixture applies where imported)
    GAME1,
    _make_app,
    free_apps_after_each_test,
)
from test_training_make import _install_fakes, _raise, _train_into_runs

from leaguemap.app import training_make_argv
from leaguemap.training import console

OPTS = {
    "name": "mine", "base": "latest", "num": 100, "epochs": 1, "patience": 1,
    "badges": True, "set_default": True, "force": False,
}


def _log(tmp_path, text):
    log = tmp_path / "data" / "training.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"12:00:00 INFO leaguemap.training: {text}\n")


# --- the console window -----------------------------------------------------


@pytest.fixture
def window(tmp_path, monkeypatch):
    """console.main() for a run that does `run()`; returns what happened, in order."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(console.signal, "signal", lambda *a: None)
    events = []

    def _open(run):
        def _call(argv):
            events.append(argv[1:])
            return run()

        monkeypatch.setattr(console.subprocess, "call", _call)
        monkeypatch.setattr(console, "_wait_for_key", lambda: events.append("key"))
        return console.main(["make", "--name", "mine"]), events

    return _open


@pytest.mark.parametrize("code, result", [(0, "passed"), (1, "NOT made the default"), (1, "failed")])
def test_the_window_waits_for_a_key_after_the_run(tmp_path, window, code, result):
    result = f"Training 'mine' {result}"

    def _run():
        _log(tmp_path, f"Result: {result}")
        return code

    assert window(_run) == (code, [["-m", "leaguemap.training", "make", "--name", "mine"], "key"])
    assert console.result_after(0, "mine") == result


def test_a_run_that_dies_without_a_word_still_gets_a_result(tmp_path, window):
    _log(tmp_path, "Result: Training 'mine' passed, an older run")

    def _run():  # and another one, in a terminal, ends meanwhile
        _log(tmp_path, "Result: Training 'other' passed")
        return -11

    code, events = window(_run)
    assert code == -11 and events[-1] == "key"
    assert "exit code -11" in console.result_after(0, "mine")


@pytest.fixture
def killed_after_the_training(tmp_path, monkeypatch):
    """`make --name NAME` stops dead during its checks, so that not even its clean-up runs.
    Returns the file of the trained model."""
    import leaguemap.training.__main__ as cli
    import leaguemap.training.scratch as scratch

    def _killed(name):
        _install_fakes(monkeypatch, tmp_path, {})
        _train_into_runs(monkeypatch)
        with monkeypatch.context() as m:
            m.setattr(scratch.ScratchRun, "abort", lambda self: [])
            m.setattr(cli, "log_result", lambda text: None)
            sys.modules["leaguemap.training.evaluate"].compare = _raise(KeyboardInterrupt())
            with pytest.raises(KeyboardInterrupt):
                cli.main(["make", "--name", name])
        monkeypatch.setattr(scratch, "_owner_alive", lambda entry: False)
        return (cli.local_work_dir() / "runs" / name / "minimap/weights/best.pt").resolve()

    return _killed


def test_a_run_that_dies_during_the_checks_names_its_model(window, killed_after_the_training):
    kept = []

    def _run():
        kept.append(killed_after_the_training("mine"))
        return -11

    window(_run)
    result = console.result_after(0, "mine")
    assert "exit code -11" in result
    assert f"The trained model is kept: {kept[0]} " in result and kept[0].exists()
    assert "copy it to data/models/mine/weights/best.pt" in result.replace("\\", "/")


def test_the_dialog_proposes_another_name_than_that_of_a_model_not_saved_yet(
    qapp, tmp_path, monkeypatch, killed_after_the_training
):
    """A run of the same name would replace the only copy of that model."""
    from leaguemap.training.__main__ import local_work_dir
    from leaguemap.training.scratch import sweep
    from leaguemap.training_dialog import TrainingDialog

    monkeypatch.chdir(tmp_path)
    kept = killed_after_the_training("retrain")
    sweep(local_work_dir())  # as the app does next: only the file itself is left
    assert kept.exists()
    assert TrainingDialog().options()["name"] == "retrain-2"


def test_the_window_stays_open_when_the_run_cannot_even_start(window, capsys):
    def _run():
        raise OSError("python.exe not found")

    code, events = window(_run)
    assert code == 1 and events[-1] == "key"
    assert "python.exe not found" in capsys.readouterr().err


def test_a_result_is_found_by_the_name_of_its_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(console, "get_logger", lambda name: SimpleNamespace(
        info=lambda fmt, *args: _log(tmp_path, fmt % args)))
    console.log_result("Training 'my  model' finished")  # two spaces are a valid name
    console.log_result("Training 'my' failed after Training 'x' failed")
    assert console.result_after(0, "my  model") == "Training 'my model' finished"
    assert console.result_after(0, "x") is None


def test_a_key_pressed_during_the_run_does_not_close_the_window(monkeypatch):
    typed, read = ["a", "b"], []

    def _getch():
        read.append(typed.pop(0) if typed else "the key pressed now")

    fake = SimpleNamespace(kbhit=lambda: bool(typed), getch=_getch)
    monkeypatch.setitem(console.sys.modules, "msvcrt", fake)
    console._wait_for_key()
    assert read == ["a", "b", "the key pressed now"]


# --- the app ----------------------------------------------------------------


def test_only_a_run_in_its_own_console_waits():
    argv = training_make_argv("python", OPTS)
    held = training_make_argv("python", OPTS, own_console=True)
    assert argv[:4] == ["python", "-m", "leaguemap.training", "make"]
    assert held == ["python", "-m", "leaguemap.training.console", *argv[3:]]


@pytest.fixture
def app(qapp, tmp_path, monkeypatch):
    """The app on Windows with a training run started from its dialog; `app.proc`
    is that run, and `app.started` the command line and creation flags."""
    import leaguemap.app as app_mod
    from leaguemap.training_dialog import TrainingDialog

    monkeypatch.chdir(tmp_path)
    app = _make_app(tmp_path, monkeypatch, model_path="data/models/boboyes/yolo11s-minimap.pt")
    app.models = ["data/models/boboyes/yolo11s-minimap.pt"]
    app.proc = SimpleNamespace(poll=lambda: None, pid=1)
    app.started = []

    def _popen(argv, *, creationflags, **kw):
        app.started.append((argv, creationflags))
        return app.proc

    monkeypatch.setattr(app_mod, "available_models", lambda: list(app.models))
    monkeypatch.setattr(app, "_sweep_training_scratch", lambda: None)
    monkeypatch.setattr(TrainingDialog, "exec", lambda self: TrainingDialog.DialogCode.Accepted)
    monkeypatch.setattr(TrainingDialog, "options", lambda self: OPTS)
    monkeypatch.setattr(subprocess, "Popen", _popen)
    monkeypatch.setattr(subprocess, "CREATE_NEW_CONSOLE", 16, raising=False)
    _log(tmp_path, "Result: an older run passed")
    with monkeypatch.context() as m:
        m.setattr("leaguemap.training_dialog.free_model_name", lambda name, **kw: name)
        m.setattr(app, "_training_is_going", lambda: False)
        m.setattr(os, "name", "nt")  # no new Path objects while this is so
        app._on_training_clicked()
    yield app
    app._retrain_watch.stop()


def test_the_app_starts_the_run_in_a_console_that_stays_open(app):
    ((argv, flags),) = app.started
    assert argv[2:4] == ["leaguemap.training.console", "make"] and flags == 16


def test_the_app_shows_the_result_while_the_console_still_waits(app, tmp_path):
    status = app.control_panel.status
    app._check_training_proc()
    assert "started" in status.text()  # still training; the older result isn't its own

    new = "data/models/mine/weights/best.pt"
    app.models.append(new)
    _log(tmp_path, "Result: Training 'mine' finished: the new model passed the checks.")
    app._check_training_proc()
    assert status.text() == "Training 'mine' finished: the new model passed the checks."
    assert new in app.control_panel._model_values  # can be picked without a restart
    assert app.control_panel.selected_model() == app._model_path

    app._on_training_clicked()  # the old window may stay open: the next run can start
    assert len(app.started) == 2


@pytest.mark.parametrize("other", [
    "Training 'other' finished: the new model passed the checks.",
    "Update finished: the retrained model is installed.",
])
def test_a_run_from_a_terminal_is_not_shown_as_the_apps_own(app, tmp_path, other):
    status = app.control_panel.status
    _log(tmp_path, f"Result: {other}")
    app._check_training_proc()
    assert "started" in status.text()
    assert app._retrain_watch.isActive()  # still waiting for its own
    app._on_training_clicked()
    assert len(app.started) == 1 and "already going" in status.text()

    _log(tmp_path, "Result: Training 'mine' failed: OutOfMemoryError")
    _log(tmp_path, f"Result: {other}")
    app._check_training_proc()
    assert status.text() == "Training 'mine' failed: OutOfMemoryError"


def test_the_app_reports_a_console_closed_during_the_run(app, tmp_path):
    app.proc.returncode = 0xC000013A
    app.proc.poll = lambda: app.proc.returncode
    app._check_training_proc()
    text = app.control_panel.status.text()
    assert "mine" in text and "without a result" in text and str(0xC000013A) in text
    # The run could not write it any more, so the app does.
    last = (tmp_path / "data" / "training.log").read_text(encoding="utf-8").splitlines()[-1]
    assert last[2] == last[5] == ":" and last.endswith(f"leaguemap.training: Result: {text}")


def test_the_app_names_the_model_of_a_console_closed_during_the_checks(
    app, killed_after_the_training
):
    from leaguemap.training.__main__ import local_work_dir
    from leaguemap.training.scratch import sweep

    kept = killed_after_the_training("mine")
    app.proc.poll = lambda: 0xC000013A
    app._check_training_proc()
    text = app.control_panel.status.text()
    assert "without a result" in text and f"The trained model is kept: {kept} " in text
    sweep(local_work_dir())  # as the app does next
    assert kept.exists()


def test_the_model_of_another_run_is_not_named(app, killed_after_the_training):
    killed_after_the_training("other")
    app.proc.poll = lambda: 0xC000013A
    app._check_training_proc()
    text = app.control_panel.status.text()
    assert "without a result" in text and "kept" not in text


# --- the model in use after a run with "Set as active model" -----------------

BUNDLED, PICKED = "data/models/boboyes/yolo11s-minimap.pt", "data/models/picked/weights/best.pt"
MINE = "data/models/mine/weights/best.pt"


@pytest.fixture
def trained(app, tmp_path, monkeypatch):
    """`trained(...)`: the run the app started ends, with the real command writing its
    files, log and settings. The app had the model PICKED in use."""
    import leaguemap.app as app_mod
    import leaguemap.detector as detector_mod
    import leaguemap.training.__main__ as cli
    from leaguemap.app_config import available_models

    for path in (BUNDLED, PICKED):
        Path(path).parent.mkdir(parents=True)
        Path(path).write_bytes(b"OLD")
    app.config = tmp_path / "data" / "config.json"
    monkeypatch.setattr(app_mod, "CONFIG_FILE", app.config)
    monkeypatch.setattr(app_mod, "available_models", available_models)
    monkeypatch.setattr(app, "_check_model_updates", lambda: None)
    monkeypatch.setattr(
        app_mod.threading, "Thread", lambda target, daemon: SimpleNamespace(start=target)
    )

    def _detector(path, conf):
        if app.broken:
            raise RuntimeError("failed finding central directory")
        weights = Path(path).read_bytes()
        return SimpleNamespace(
            weights=weights, device="cpu", model=SimpleNamespace(names={0: "Ahri"})
        )

    app.broken = False
    monkeypatch.setattr(detector_mod, "Detector", _detector)
    app._list_models()
    app.control_panel.model_combo.setCurrentIndex(app.control_panel._model_values.index(PICKED))
    assert app._model_path == PICKED

    def _end(*options, **fakes):
        _install_fakes(monkeypatch, tmp_path, {}, **fakes)
        monkeypatch.setattr(cli, "_hf_fetch", lambda repo, name: tmp_path / "published.pt")
        ((argv, _flags),) = app.started
        cli.main([*argv[3:], *options])
        app._check_training_proc()
        return app.control_panel.status.text()

    return _end


def _next_start(app):
    app._save_config()
    return json.loads(app.config.read_text())["model_path"]


def test_a_model_set_active_is_selected_in_the_running_app(app, trained):
    status = trained()
    assert app.control_panel.selected_model() == app._model_path == MINE
    assert app.controller.detector.weights == b"NEWMODEL"
    assert "'mine' finished: the new model passed the checks" in status
    assert "Model mine/weights/best.pt loaded" in status and "next start" not in status
    assert _next_start(app) == MINE


def test_during_a_game_the_new_model_waits_for_the_next_start(app, trained):
    app._on_roster(GAME1)
    before = app.controller.detector
    status = trained()
    assert app.controller.detector is before
    assert app.control_panel.selected_model() == app._model_path == PICKED
    assert "from its next start" in status and "picked/weights/best.pt" in status
    app._on_game_ended()
    assert _next_start(app) == MINE


def test_a_model_picked_after_the_run_wins(app, trained):
    app._on_roster(GAME1)
    trained()
    combo = app.control_panel.model_combo
    combo.setCurrentIndex(app.control_panel._model_values.index(BUNDLED))
    assert _next_start(app) == BUNDLED


def test_a_model_that_failed_the_checks_is_not_selected(app, trained):
    status = trained(gate_pass=False)
    assert "NOT made the active model" in status
    assert app.control_panel.selected_model() == PICKED
    assert "data/models/mine-failed/weights/best.pt" in app.control_panel._model_values
    assert _next_start(app) == PICKED


def test_a_new_model_that_does_not_load_leaves_the_old_one_in_use(app, trained):
    app.broken = True
    status = trained()
    assert "could not be loaded" in status and "still using picked/weights/best.pt" in status
    assert app.control_panel.selected_model() == PICKED
    assert _next_start(app) == PICKED


def test_another_file_that_does_not_load_keeps_the_new_model_for_the_next_start(app, trained):
    app._on_roster(GAME1)
    trained()
    app.broken = True
    combo = app.control_panel.model_combo
    combo.setCurrentIndex(app.control_panel._model_values.index(BUNDLED))
    assert "still using picked/weights/best.pt" in app.control_panel.status.text()
    assert _next_start(app) == MINE  # as the run's result said


def _use_mine(app):
    """An older model of the run's name is the one in use."""
    Path(MINE).parent.mkdir(parents=True)
    Path(MINE).write_bytes(b"OLD")
    app._list_models()
    app.control_panel.model_combo.setCurrentIndex(app.control_panel._model_values.index(MINE))


def test_the_model_in_use_retrained_during_a_game_is_called_the_old_version(app, trained):
    _use_mine(app)
    app._on_roster(GAME1)
    status = trained("--overwrite")
    assert app.controller.detector.weights == b"OLD"
    assert status.endswith("from its next start. Until then it uses the old version.")


def test_retraining_the_model_in_use_loads_the_new_file(app, trained):
    _use_mine(app)
    assert app.controller.detector.weights == b"OLD"
    assert "Model mine/weights/best.pt loaded" in trained("--overwrite")
    assert app.controller.detector.weights == b"NEWMODEL"


def test_a_run_from_a_terminal_chooses_the_next_starts_model_too(
    app, trained, tmp_path, monkeypatch
):
    import leaguemap.training.__main__ as cli

    _install_fakes(monkeypatch, tmp_path, {})
    assert cli.main(["make", "--name", "other", "--set-default"]) == 0
    app._check_training_proc()
    assert app.control_panel.selected_model() == PICKED  # not the app's own run
    assert _next_start(app) == "data/models/other/weights/best.pt"

"""Starting the program: from any directory, with a broken saved model, and with a
failure nobody would see because there is no console."""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import leaguemap.__main__ as entry
import leaguemap.app as app_mod
import leaguemap.detector as detector_mod
import leaguemap.paths as paths

SRC = Path(__file__).resolve().parents[1] / "src"


# --- the project root -------------------------------------------------------


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A checkout with the real code; paths.ROOT points at it."""
    root = tmp_path / "checkout"
    shutil.copytree(SRC, root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "assets").mkdir()
    monkeypatch.setattr(paths, "ROOT", root)
    monkeypatch.setattr(paths, "_started_in", None)
    return root


@pytest.fixture
def elsewhere(tmp_path, monkeypatch):
    d = tmp_path / "elsewhere"
    d.mkdir()
    monkeypatch.chdir(d)
    return d


def _typed(*argv):
    p = paths.argparse.ArgumentParser()
    p.add_argument("--model", default="data/models/m.pt", action=paths.TypedPath)
    return p.parse_args(argv).model


def test_a_start_in_a_checkout_changes_nothing(checkout, monkeypatch):
    other = checkout.parent / "other checkout"  # not even the one the code is from
    (other / "src" / "leaguemap").mkdir(parents=True)
    monkeypatch.chdir(other)
    paths.enter_project_root()
    assert Path.cwd() == other
    assert _typed("--model", "mine.pt") == "mine.pt"


def test_a_start_elsewhere_moves_to_the_project_root(checkout, elsewhere):
    paths.enter_project_root()
    assert Path.cwd() == checkout
    assert _typed() == "data/models/m.pt"  # the default: relative to the root
    assert _typed("--model", "mine.pt") == str(elsewhere / "mine.pt")
    assert _typed("--model=/abs/mine.pt") == str(Path("/abs/mine.pt").absolute())
    assert _typed("--model", "latest") == "latest"


def test_an_installed_package_without_assets_stays_put(checkout, elsewhere):
    (checkout / "assets").rmdir()
    paths.enter_project_root()
    assert Path.cwd() == elsewhere


@pytest.mark.parametrize("command, written", [
    (["-m", "leaguemap", "--snapshot"], "data/leaguemap.log"),
    (["-m", "leaguemap.training", "make", "--name=.."], "data/training.log"),
])
def test_commands_use_the_project_roots_data_folder(checkout, elsewhere, command, written):
    env = {**os.environ, "PYTHONPATH": str(checkout / "src")}
    done = subprocess.run([sys.executable, *command], env=env, timeout=30)
    assert done.returncode == 1  # not calibrated / not a valid name
    assert (checkout / written).exists()
    assert list(elsewhere.iterdir()) == []


# --- the saved state --------------------------------------------------------


@pytest.fixture
def live_app(tmp_path, monkeypatch, qapp):
    """build_live_app() with a Detector that can't load the file "broken.pt"."""
    from test_game_lifecycle import FakeAnnouncer

    def _detector(path, **kw):
        if "broken" in str(path):
            raise RuntimeError("failed finding central directory")
        return SimpleNamespace(conf=0.45, device="cpu", model=SimpleNamespace(names={0: "Ahri"}))

    monkeypatch.setattr(app_mod, "LOG_FILE", tmp_path / "leaguemap.log")
    monkeypatch.setattr(app_mod, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(app_mod, "VoiceAnnouncer", FakeAnnouncer)
    monkeypatch.setattr(app_mod.LeagueMapApp, "_sweep_training_scratch", lambda self: None)
    monkeypatch.setattr(detector_mod, "Detector", _detector)
    calibration = tmp_path / "minimap.json"
    return lambda model, **kw: app_mod.build_live_app(model, calibration, **kw), calibration


def test_a_broken_saved_model_falls_back_to_the_default(live_app):
    build, _calibration = live_app
    app = build("broken.pt", fallback_model="default.pt")
    assert app._model_path == "default.pt"
    assert app.control_panel.selected_model() == "default.pt"


def test_a_broken_model_named_on_the_command_line_is_an_error(live_app):
    build, _calibration = live_app
    with pytest.raises(RuntimeError, match="central directory"):
        build("broken.pt")


def test_an_empty_calibration_file_starts_uncalibrated(live_app):
    build, calibration = live_app
    calibration.write_text("")
    assert build("good.pt").controller.geometry is None


def test_calibrate_in_the_demo_keeps_the_real_calibration(live_app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    real = tmp_path / app_mod.DEFAULT_CALIBRATION
    real.parent.mkdir(parents=True)
    real.write_text("the real one")

    app = app_mod.build_dev_app("good.pt", SRC.parent / "assets" / "sample_minimap.png")
    button = app.control_panel.calibrate_btn
    button.click()
    if hasattr(app, "_overlay"):  # it opened: two clicks somewhere on the desktop
        app._overlay.corners_captured.emit([(0, 0), (99, 0), (99, 99), (0, 99)])
        app._overlay.close()
    assert real.read_text() == "the real one"
    assert not button.isEnabled() and "demo" in button.toolTip()


def test_the_demo_leaves_the_live_apps_settings_alone(live_app, tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"max_age": 25, "model_path": "live.pt"}')
    app = app_mod.build_dev_app("good.pt", SRC.parent / "assets" / "sample_minimap.png")
    assert app.control_panel.max_age() == 25  # it looks like the live app
    app.control_panel.set_max_age(90)
    app.map_window.setGeometry(1, 2, 300, 300)
    app._chosen_model = "other.pt"
    app._on_model_loaded("other.pt", app.controller.detector)
    app._shutdown()
    assert config.read_text() == '{"max_age": 25, "model_path": "live.pt"}'


def test_the_live_app_saves_its_settings(live_app, tmp_path):
    build, _calibration = live_app
    app = build("good.pt")
    app.control_panel.set_max_age(90)
    app._shutdown()
    saved = app_mod.load_config(tmp_path / "config.json")
    assert (saved["max_age"], saved["model_path"]) == (90, "good.pt")


def test_the_live_app_can_be_calibrated(live_app):
    build, _calibration = live_app
    assert build("good.pt").control_panel.calibrate_btn.isEnabled()


# --- a start-up failure -----------------------------------------------------


def _failing(argv):
    raise FileNotFoundError("data/models/boboyes/yolo11s-minimap.pt")


def test_without_a_console_a_failure_is_shown_in_a_message_box(qapp, monkeypatch, caplog):
    from PySide6.QtWidgets import QMessageBox

    boxes = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: boxes.append(args))
    monkeypatch.setattr(entry, "_run", _failing)
    monkeypatch.setattr(sys, "stderr", None)  # pythonw.exe
    assert entry.main([]) == 1
    assert len(boxes) == 1 and "yolo11s-minimap.pt" in boxes[0][2]
    assert "could not start" in caplog.text


def test_the_log_has_the_failure_when_no_message_box_can_be_shown(monkeypatch, caplog):
    """An installation that stopped halfway has no PySide6."""
    monkeypatch.setattr(entry, "_run", _failing)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", None)
    with pytest.raises(ImportError):
        entry.main([])
    assert "could not start" in caplog.text and "yolo11s-minimap.pt" in caplog.text


def test_with_a_console_a_failure_is_a_traceback(monkeypatch):
    monkeypatch.setattr(entry, "_run", _failing)
    with pytest.raises(FileNotFoundError):
        entry.main([])


def test_dev_mode_names_the_missing_sample():
    with pytest.raises(FileNotFoundError, match="nope.png"):
        app_mod.build_dev_app("m.pt", "nope.png")

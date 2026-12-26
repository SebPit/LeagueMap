"""The `leaguemap.training make` subcommand: argument parsing and that it drives
generate -> train -> gate -> save/install with the chosen parameters."""
import json
import sys
import types
from pathlib import Path

import pytest


def _install_fakes(monkeypatch, tmp_path, calls, gate_pass=True, sane=True):
    """Stub the heavy training/eval deps so the CLI flow is testable offline."""
    champs = types.ModuleType("leaguemap.training.champions")
    champs.current_champion_keys = lambda *a, **k: ["Ahri", "Sett", "Zed"]
    monkeypatch.setitem(sys.modules, "leaguemap.training.champions", champs)

    synth = types.ModuleType("leaguemap.training.synth")

    def _gen(out, n, classes, *, base_path, badge_prob=0.35, **kw):
        calls["generate"] = {"out": str(out), "n": n, "badge_prob": badge_prob}
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "data.yaml").write_text("names: []\n")
        return Path(out)

    synth.generate_dataset = _gen
    monkeypatch.setitem(sys.modules, "leaguemap.training.synth", synth)

    trainmod = types.ModuleType("leaguemap.training.train")

    def _train(data, weights, *, out_dir="x", epochs=60, patience=15, **kw):
        calls["train"] = {"weights": str(weights), "epochs": epochs, "patience": patience}
        best = tmp_path / "run" / "weights" / "best.pt"
        best.parent.mkdir(parents=True, exist_ok=True)
        best.write_bytes(b"NEWMODEL")
        return best

    trainmod.train = _train
    monkeypatch.setitem(sys.modules, "leaguemap.training.train", trainmod)

    evalmod = types.ModuleType("leaguemap.training.evaluate")
    evalmod.compare = lambda *a, **k: {
        "shared_champions": 2,
        "old": {"recall": 0.9, "precision": 0.9, "mean_loc_err": 1.0, "tp": 9, "fn": 1, "fp": 0},
        "new": {"recall": 0.9, "precision": 0.9, "mean_loc_err": 1.0, "tp": 9, "fn": 1, "fp": 0},
    }
    evalmod.should_install = lambda old, new, **k: gate_pass
    evalmod.independent_test = lambda *a, **k: {
        "recall": 0.95, "precision": 0.95, "mean_loc_err": 1.0, "tp": 19, "fn": 1, "fp": 0,
    }
    evalmod.is_sane = lambda stats, **k: sane
    monkeypatch.setitem(sys.modules, "leaguemap.training.evaluate", evalmod)


def test_make_generates_trains_and_saves_named_model(tmp_path, monkeypatch, capsys):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    calls = {}
    _install_fakes(monkeypatch, tmp_path, calls, gate_pass=True)

    rc = main(["make", "--name", "custom-a", "--num", "5000", "--epochs", "25", "--patience", "8"])
    assert rc == 0
    assert calls["generate"]["n"] == 5000
    assert calls["generate"]["badge_prob"] == 0.35   # default: badges on
    assert calls["train"]["epochs"] == 25
    assert calls["train"]["patience"] == 8
    # saved under data/models/<name>/ so the dropdown finds it
    assert (tmp_path / "data" / "models" / "custom-a" / "weights" / "best.pt").read_bytes() == b"NEWMODEL"


def test_make_no_badges_flag(tmp_path, monkeypatch):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    calls = {}
    _install_fakes(monkeypatch, tmp_path, calls)
    main(["make", "--name", "clean", "--no-badges"])
    assert calls["generate"]["badge_prob"] == 0.0


def test_make_set_default_installs_when_gate_passes(tmp_path, monkeypatch):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    default = tmp_path / "data" / "models" / "boboyes" / "yolo11s-minimap.pt"
    default.parent.mkdir(parents=True)
    default.write_bytes(b"OLD")
    _install_fakes(monkeypatch, tmp_path, {}, gate_pass=True)

    rc = main(["make", "--name", "c", "--set-default"])
    assert rc == 0
    assert default.read_bytes() == b"NEWMODEL"  # installed as default


def test_make_set_default_blocked_when_gate_fails(tmp_path, monkeypatch):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    default = tmp_path / "data" / "models" / "boboyes" / "yolo11s-minimap.pt"
    default.parent.mkdir(parents=True)
    default.write_bytes(b"OLD")
    _install_fakes(monkeypatch, tmp_path, {}, gate_pass=False)

    rc = main(["make", "--name", "c", "--set-default"])
    assert rc == 1
    assert default.read_bytes() == b"OLD"  # NOT replaced

    # ...but --force overrides the gate
    rc = main(["make", "--name", "c", "--set-default", "--force"])
    assert rc == 0
    assert default.read_bytes() == b"NEWMODEL"


def test_make_set_default_blocked_when_independent_test_fails(tmp_path, monkeypatch):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    default = tmp_path / "data" / "models" / "boboyes" / "yolo11s-minimap.pt"
    default.parent.mkdir(parents=True)
    default.write_bytes(b"OLD")
    # Regression passes but the independent-test sanity floor fails -> blocked.
    _install_fakes(monkeypatch, tmp_path, {}, gate_pass=True, sane=False)

    rc = main(["make", "--name", "c", "--set-default"])
    assert rc == 1
    assert default.read_bytes() == b"OLD"


@pytest.mark.parametrize("gate_pass", [True, False])
def test_make_deletes_its_images_after_the_training(tmp_path, monkeypatch, gate_pass):
    """Every run has a new name, so 40000 images each would pile up."""
    import leaguemap.training.__main__ as cli

    monkeypatch.chdir(tmp_path)
    calls = {}
    _install_fakes(monkeypatch, tmp_path, calls, gate_pass=gate_pass)
    training = sys.modules["leaguemap.training.train"]
    train = training.train

    def _train(data, *a, **kw):
        assert Path(data).exists()
        return train(data, *a, **kw)

    training.train = _train
    other = cli.local_work_dir() / "datasets" / "synth_other"
    other.mkdir(parents=True)
    assert cli.main(["make", "--name", "c"]) == 0
    assert calls["generate"]["out"].endswith("synth_c")
    assert [p.name for p in other.parent.glob("synth_*")] == ["synth_other"]


# --- generate: a folder the user names can hold his own dataset ---------------


@pytest.mark.parametrize("own", ["images/holiday.jpg", "labels/holiday.txt", "data.yaml"])
def test_generate_replaces_nothing_in_a_named_folder_unasked(tmp_path, monkeypatch, capsys, own):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    calls = {}
    _install_fakes(monkeypatch, tmp_path, calls)
    (tmp_path / "mydata" / own).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "mydata" / own).write_bytes(b"MINE")
    assert main(["generate", "--out", "mydata"]) == 1
    assert calls == {}
    said = capsys.readouterr().out
    assert own.partition("/")[0] in said and "--overwrite" in said

    assert main(["generate", "--out", "mydata", "--overwrite"]) == 0
    assert calls["generate"]["out"] == "mydata"


def test_generate_needs_no_permission_for_an_unused_or_its_default_folder(tmp_path, monkeypatch):
    import leaguemap.training.__main__ as cli

    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {})
    (tmp_path / "mydata" / "other").mkdir(parents=True)
    assert cli.main(["generate", "--out", "mydata"]) == 0
    for _ in range(2):  # the second time it has the images of the first
        assert cli.main(["generate"]) == 0


# --- train and compare: where they write --------------------------------------


def test_train_replaces_the_model_of_an_earlier_run_only_if_told(tmp_path, monkeypatch, capsys):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    calls = {}
    _install_fakes(monkeypatch, tmp_path, calls)
    trained_in = []

    def _train(data, weights, *, out_dir="data/models/retrained", epochs):
        trained_in.append(out_dir)
        best = Path(out_dir) / "minimap" / "weights" / "best.pt"
        best.parent.mkdir(parents=True, exist_ok=True)
        best.write_bytes(f"RUN {len(trained_in)}".encode())
        return best

    monkeypatch.setattr(sys.modules["leaguemap.training.train"], "train", _train)
    assert main(["train", "--data", "a/data.yaml"]) == 0
    capsys.readouterr()
    assert main(["train", "--data", "b/data.yaml"]) == 1
    best = Path("data/models/retrained/minimap/weights/best.pt")
    assert best.read_bytes() == b"RUN 1" and len(trained_in) == 1  # said before the training
    said = capsys.readouterr().out
    assert best.as_posix() in said.replace("\\", "/") and "--overwrite" in said

    assert main(["train", "--data", "b/data.yaml", "--overwrite"]) == 0
    assert best.read_bytes() == b"RUN 2"


def test_compare_makes_its_images_on_the_local_disk(tmp_path, monkeypatch):
    """And not where a `make` that is running has those of its checks."""
    import leaguemap.training.__main__ as cli

    checkout, work = tmp_path / "checkout", tmp_path / "localdisk"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(cli, "local_work_dir", lambda: work)
    _install_fakes(monkeypatch, tmp_path, {})
    evaluate = sys.modules["leaguemap.training.evaluate"]
    compare, used = evaluate.compare, []
    evaluate.compare = lambda *a, out_dir=None, **kw: used.append(out_dir) or compare(*a, **kw)
    assert cli.main(["compare"]) == 0
    assert cli.main(["make", "--name", "c"]) == 0
    by_compare, by_make = used
    assert by_compare is not None and work / "datasets" in Path(by_compare).parents
    assert by_compare != by_make


# --- names that exist already, and the model the app uses next ---------------


def _model(name, content=None):
    """The model file `make --name name` saves; with content, one is there already."""
    path = Path("data/models") / name / "weights" / "best.pt"
    if content is not None:
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
    return path


def test_make_refuses_a_name_that_is_taken(tmp_path, monkeypatch, capsys):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    calls = {}
    _install_fakes(monkeypatch, tmp_path, calls)
    old = _model("c", b"OLD")
    _model("c-2", b"OLD")
    assert main(["make", "--name", "c"]) == 1
    assert old.read_bytes() == b"OLD" and calls == {}  # said before hours of training
    out = capsys.readouterr().out
    assert "--overwrite" in out and "'c-3'" in out


def test_make_overwrite_replaces_the_model_of_that_name(tmp_path, monkeypatch):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {})
    old = _model("c", b"OLD")
    assert main(["make", "--name", "c", "--overwrite"]) == 0
    assert old.read_bytes() == b"NEWMODEL"


@pytest.mark.parametrize("fakes", [{"sane": False}, {"gate_pass": False}])
@pytest.mark.parametrize("options", [[], ["--set-default"]])
def test_a_model_that_fails_the_checks_replaces_nothing(tmp_path, monkeypatch, fakes, options):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {}, **fakes)
    old = _model("c", b"OLD")
    for kept_as in ("c-failed", "c-failed-2"):
        main(["make", "--name", "c", "--overwrite", *options])
        assert old.read_bytes() == b"OLD"
        assert _model(kept_as).read_bytes() == b"NEWMODEL"


def test_the_base_model_is_compared_before_it_is_replaced(tmp_path, monkeypatch):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {})
    base, compared = _model("c", b"OLD"), []
    evaluate = sys.modules["leaguemap.training.evaluate"]
    compare = evaluate.compare

    def _compare(old, new, **kw):
        compared.append((Path(old).read_bytes(), Path(new).read_bytes()))
        return compare(old, new, **kw)

    evaluate.compare = _compare
    assert main(["make", "--name", "c", "--weights", str(base), "--overwrite", "--set-default"]) == 0
    assert compared == [(b"OLD", b"NEWMODEL")]
    assert base.read_bytes() == b"NEWMODEL"


def test_a_model_saved_under_the_name_during_the_training_is_kept(tmp_path, monkeypatch):
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {})
    training = sys.modules["leaguemap.training.train"]
    train = training.train

    def _train(*a, **kw):
        _model("c", b"ANOTHER RUN")
        return train(*a, **kw)

    training.train = _train
    assert main(["make", "--name", "c"]) == 0
    assert _model("c").read_bytes() == b"ANOTHER RUN"
    assert _model("c-2").read_bytes() == b"NEWMODEL"


@pytest.mark.parametrize("fakes, options, next_model", [
    ({}, ["--set-default"], "data/models/c/weights/best.pt"),
    ({"gate_pass": False}, ["--set-default", "--force"], "data/models/c/weights/best.pt"),
    ({"gate_pass": False}, ["--set-default"], "data/models/picked/weights/best.pt"),
    ({}, [], "data/models/picked/weights/best.pt"),
])
def test_the_next_start_uses_the_model_that_was_set_active(
    tmp_path, monkeypatch, fakes, options, next_model
):
    """The user had picked another model in the dropdown, and the app is closed."""
    import leaguemap.__main__ as entry
    import leaguemap.app as app_mod
    from leaguemap.training.__main__ import main

    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {}, **fakes)
    picked = _model("picked", b"PICKED").as_posix()
    config = Path("data/config.json")
    config.write_text(json.dumps({"max_age": 25, "model_path": picked}))
    main(["make", "--name", "c", *options])

    started = []
    monkeypatch.setattr(
        app_mod, "build_live_app",
        lambda model, **kw: started.append(model) or types.SimpleNamespace(show=lambda: None),
    )
    monkeypatch.setattr(
        "PySide6.QtWidgets.QApplication", lambda argv: types.SimpleNamespace(exec=lambda: 0)
    )
    assert entry.main([]) == 0
    assert started == [next_model]
    assert json.loads(config.read_text())["max_age"] == 25  # the other settings stay


# --- the result outlives the console, in data/training.log -------------------


def _result_of(tmp_path, *argv):
    """Run the command and return (exit code or exception, the logged result)."""
    from leaguemap.training.__main__ import main

    try:
        ended = main(list(argv))
    except BaseException as exc:
        ended = exc
    log = (tmp_path / "data" / "training.log").read_text(encoding="utf-8")
    results = [line.split("Result: ")[1] for line in log.splitlines() if "Result: " in line]
    assert len(results) == 1, log
    return ended, results[0]


@pytest.mark.parametrize("fakes, options, code, said", [
    ({}, ["--set-default"], 0, ["from its next start", "passed the checks"]),
    ({"gate_pass": False}, ["--set-default"], 1,
     ["NOT made the active model", "regressed on shared champions", "as 'c-failed'"]),
    ({"sane": False}, ["--set-default"], 1, ["NOT made the active model", "sanity floor"]),
    ({"gate_pass": False}, ["--set-default", "--force"], 0, ["from its next start", "regressed"]),
    ({}, [], 0, ["passed the checks", "Pick 'c'"]),
    ({"sane": False}, [], 0, ["sanity floor", "as 'c-failed'"]),
])
def test_make_logs_its_result(tmp_path, monkeypatch, fakes, options, code, said):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {}, **fakes)
    ended, result = _result_of(tmp_path, "make", "--name", "c", *options)
    assert ended == code
    assert result.startswith("Training 'c' finished")
    assert all(text in result for text in said), result


@pytest.mark.parametrize("cmd, what", [(["make", "--name", "c"], "Training 'c'"), (["update"], "Update")])
def test_a_crash_is_logged_as_the_result(tmp_path, monkeypatch, cmd, what):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {})

    def _offline():
        raise ConnectionError("getaddrinfo failed\nno internet")

    sys.modules["leaguemap.training.champions"].current_champion_keys = _offline
    sys.modules["leaguemap.training.champions"].missing_champions = None
    sys.modules["leaguemap.training.champions"].model_champion_keys = None
    ended, result = _result_of(tmp_path, *cmd)
    assert isinstance(ended, ConnectionError)  # with its traceback on the console, as ever
    assert result == f"{what} failed: ConnectionError: getaddrinfo failed no internet"


def test_an_interrupted_run_is_logged_as_such(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {})

    def _ctrl_c(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(sys.modules["leaguemap.training.train"], "train", _ctrl_c)
    ended, result = _result_of(tmp_path, "make", "--name", "c")
    assert isinstance(ended, KeyboardInterrupt)
    assert result == "Training 'c' was interrupted."


@pytest.mark.parametrize("gate_pass, code, said", [
    (True, 0, "the retrained model is installed"),
    (False, 1, "NOT installed: the new model regressed"),
])
def test_update_logs_its_result(tmp_path, monkeypatch, gate_pass, code, said):
    import leaguemap.training.__main__ as cli

    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {}, gate_pass=gate_pass)
    champions = sys.modules["leaguemap.training.champions"]
    champions.model_champion_keys = lambda path: ["Ahri"]
    champions.missing_champions = lambda current, have: sorted(set(current) - set(have))
    monkeypatch.setattr(cli, "_hf_fetch", lambda repo, name: tmp_path / "upstream.pt")
    ended, result = _result_of(tmp_path, "update")
    assert ended == code
    assert said in result
    assert (PICK_IT in result) == gate_pass


def test_update_says_how_to_use_a_model_that_failed_the_checks(tmp_path, monkeypatch, capsys):
    """--force is no way to do that: it trains for hours again and replaces the file."""
    import leaguemap.training.__main__ as cli
    from leaguemap.app_config import available_models

    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {}, gate_pass=False)
    champions = sys.modules["leaguemap.training.champions"]
    champions.model_champion_keys = lambda path: ["Ahri"]
    champions.missing_champions = lambda current, have: sorted(set(current) - set(have))
    monkeypatch.setattr(cli, "_hf_fetch", lambda repo, name: tmp_path / "upstream.pt")
    _model("update-failed", b"AN EARLIER ONE")
    assert cli.main(["update"]) == 1
    said = capsys.readouterr().out.partition("The new model is kept: ")[2]
    assert Path(said.splitlines()[0]).read_bytes() == b"NEWMODEL"
    assert "install it anyway" not in said
    copy_to = Path(said.partition("copy it to ")[2].partition(", restart LeagueMap")[0])
    assert not copy_to.exists()
    copy_to.parent.mkdir(parents=True)
    copy_to.write_bytes(b"NEWMODEL")
    assert copy_to.as_posix() in available_models()  # what the Model dropdown lists


# --- a failure after the training keeps the trained model --------------------


def _train_into_runs(monkeypatch):
    """The fake training saves its model below the run's folder, as the real one does."""
    def _train(data, weights, *, out_dir, **kw):
        best = Path(out_dir) / "minimap" / "weights" / "best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(b"NEWMODEL")
        return best

    monkeypatch.setattr(sys.modules["leaguemap.training.train"], "train", _train)


def _raise(error):
    def _fail(*args, **kw):
        raise error

    return _fail


IN_USE = PermissionError(13, "in use by another process")


def _kept(result):
    """The file a failed run's result names as the trained model."""
    return Path(result.partition("the trained model is kept: ")[2].partition(")")[0])


@pytest.mark.parametrize("step, kept_in", [
    ("shutil.copy2", "runs"),  # into data/models/c, e.g. on a full disk
    ("_install_model", "models"),
    ("save_model_choice", "models"),
])
def test_an_error_after_the_training_keeps_the_trained_model(tmp_path, monkeypatch, step, kept_in):
    import leaguemap.training.__main__ as cli

    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {})
    _train_into_runs(monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(f"leaguemap.training.__main__.{step}", _raise(IN_USE))
        ended, result = _result_of(tmp_path, "make", "--name", "c", "--set-default")
    assert ended is IN_USE
    assert result.startswith("Training 'c' failed after the training") and "PermissionError" in result
    assert _kept(result).read_bytes() == b"NEWMODEL"
    assert kept_in in _kept(result).parts
    # Half a copy isn't left in the dropdown's folder.
    assert _model("c").parent.parent.exists() == (kept_in == "models")
    # Nothing in the journals can delete it later.
    assert not list((cli.local_work_dir() / "in_progress").glob("*.json"))


def test_ctrl_c_during_the_checks_keeps_the_trained_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {})
    _train_into_runs(monkeypatch)
    sys.modules["leaguemap.training.evaluate"].compare = _raise(KeyboardInterrupt())
    ended, result = _result_of(tmp_path, "make", "--name", "c")
    assert isinstance(ended, KeyboardInterrupt)
    assert result.startswith("Training 'c' was interrupted after the training")
    assert _kept(result).read_bytes() == b"NEWMODEL"


@pytest.mark.parametrize("options, code, name, said", [
    ([], 0, "c-unchecked", "kept as 'c-unchecked' and replaced nothing"),
    (["--set-default"], 1, "c-unchecked", "NOT made the active model"),
    (["--set-default", "--force"], 0, "c", "from its next start"),
])
def test_checks_that_cannot_run_are_not_a_failed_model(
    tmp_path, monkeypatch, capsys, options, code, name, said
):
    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {})
    _train_into_runs(monkeypatch)
    no_memory = RuntimeError("CUDA out of memory.\n" + "x" * 5000)
    sys.modules["leaguemap.training.evaluate"].independent_test = _raise(no_memory)
    ended, result = _result_of(tmp_path, "make", "--name", "c", *options)
    assert ended == code
    assert "the new model could not be checked (RuntimeError: CUDA out of memory." in result
    assert said in result  # a long error doesn't push it out of the line
    assert _model(name).read_bytes() == b"NEWMODEL"
    assert [p.name for p in Path("data/models").iterdir() if p.name != "boboyes"] == [name]
    assert "Traceback" in capsys.readouterr().err  # the console has the whole error


def test_an_error_after_the_training_of_update_keeps_the_trained_model(tmp_path, monkeypatch):
    import leaguemap.training.__main__ as cli

    monkeypatch.chdir(tmp_path)
    _install_fakes(monkeypatch, tmp_path, {})
    _train_into_runs(monkeypatch)
    champions = sys.modules["leaguemap.training.champions"]
    champions.model_champion_keys = lambda path: ["Ahri"]
    champions.missing_champions = lambda current, have: sorted(set(current) - set(have))
    monkeypatch.setattr(cli, "_hf_fetch", lambda repo, name: tmp_path / "upstream.pt")
    monkeypatch.setattr(cli, "_install_model", _raise(IN_USE))
    ended, result = _result_of(tmp_path, "update")
    assert ended is IN_USE and result.startswith("Update failed after the training")
    assert _kept(result).read_bytes() == b"NEWMODEL"


# `update` and `pull` replace the bundled file, but the app starts with the model selected
# last, which can be another one: picked by the user or set active by a training.
PICK_IT = "Pick boboyes/yolo11s-minimap.pt in the Model dropdown if another model is selected there."


def _fake_hf(monkeypatch, recorded):
    """Record where huggingface_hub is asked to download (and write a file there)."""
    hub = types.ModuleType("huggingface_hub")

    def _dl(repo, filename, *, local_dir, **kw):
        recorded.append(Path(local_dir).resolve())
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"UPSTREAM")
        return str(out)

    hub.hf_hub_download = _dl
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)


def test_make_latest_downloads_to_local_disk_not_the_checkout(tmp_path, monkeypatch):
    """On Windows the checkout is \\\\wsl.localhost, where huggingface_hub's file
    lock (msvcrt.locking) fails with EINVAL — so downloads must go to local_work_dir()."""
    import leaguemap.training.__main__ as cli

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    work = tmp_path / "localdisk"
    monkeypatch.setattr(cli, "local_work_dir", lambda: work)
    calls, recorded = {}, []
    _install_fakes(monkeypatch, tmp_path, calls)
    _fake_hf(monkeypatch, recorded)

    assert cli.main(["make", "--name", "x", "--weights", "latest"]) == 0
    assert recorded and all(work.resolve() in d.parents or d == work.resolve() for d in recorded)
    assert Path(calls["train"]["weights"]).read_bytes() == b"UPSTREAM"


def _pull_setup(tmp_path, monkeypatch, loads):
    """A checkout with an installed model; `loads(path)` stands in for YOLO's loading."""
    import leaguemap.training.__main__ as cli

    checkout = tmp_path / "checkout"
    models = checkout / "data" / "models" / "boboyes"
    models.mkdir(parents=True)
    (models / "yolo11s-minimap.pt").write_bytes(b"OLD")
    monkeypatch.chdir(checkout)
    work = tmp_path / "localdisk"
    monkeypatch.setattr(cli, "local_work_dir", lambda: work)
    monkeypatch.setattr(cli, "_coverage_report", lambda p: [])
    monkeypatch.setattr("leaguemap.training.champions.model_champion_keys", loads)
    recorded = []
    _fake_hf(monkeypatch, recorded)
    return cli, models, work, recorded


def test_pull_downloads_locally_then_copies_into_models_dir(tmp_path, monkeypatch):
    loaded = []
    cli, models, work, recorded = _pull_setup(tmp_path, monkeypatch, loaded.append)

    assert cli.main(["pull"]) == 0
    assert recorded and all(work.resolve() in d.parents or d == work.resolve() for d in recorded)
    assert [work in p.parents for p in loaded] == [True]  # checked before it is installed
    assert (models / "yolo11s-minimap.pt").read_bytes() == b"UPSTREAM"
    assert (models / "yolo11s-minimap.orig.pt").read_bytes() == b"OLD"  # the usual backup

    # The backup isn't a published file: a second pull must not ask for it.
    recorded.clear()
    assert cli.main(["pull"]) == 0
    assert len(recorded) == 1


def test_pull_says_which_model_to_pick(tmp_path, monkeypatch, capsys):
    cli, _models, _work, _recorded = _pull_setup(tmp_path, monkeypatch, lambda path: ["Ahri"])
    assert cli.main(["pull"]) == 0
    assert PICK_IT in capsys.readouterr().out


def test_update_says_which_model_to_pick_after_a_download(tmp_path, monkeypatch, capsys):
    def _classes(path):
        return ["Ahri"] if Path(path).read_bytes() == b"OLD" else ["Ahri", "Zed"]

    cli, models, _work, _recorded = _pull_setup(tmp_path, monkeypatch, _classes)
    monkeypatch.setattr(
        "leaguemap.training.champions.current_champion_keys", lambda: ["Ahri", "Zed"]
    )
    assert cli.main(["update"]) == 0
    assert (models / "yolo11s-minimap.pt").read_bytes() == b"UPSTREAM"
    assert PICK_IT in capsys.readouterr().out


def test_pull_keeps_the_installed_model_when_the_download_does_not_load(tmp_path, monkeypatch, capsys):
    def _broken(path):
        raise RuntimeError("invalid load key")

    cli, models, _work, _recorded = _pull_setup(tmp_path, monkeypatch, _broken)

    assert cli.main(["pull"]) != 0
    assert [p.name for p in models.iterdir()] == ["yolo11s-minimap.pt"]
    assert (models / "yolo11s-minimap.pt").read_bytes() == b"OLD"
    assert "invalid load key" in capsys.readouterr().out


def test_pull_reports_failure_when_one_of_two_files_does_not_load(tmp_path, monkeypatch):
    def _loads(path):
        if "yolo11n" in path.name:
            raise RuntimeError("invalid load key")

    cli, models, _work, _recorded = _pull_setup(tmp_path, monkeypatch, _loads)

    assert cli.main(["pull", "--files", "yolo11n-minimap.pt", "yolo11s-minimap.pt"]) != 0
    assert not (models / "yolo11n-minimap.pt").exists()
    assert (models / "yolo11s-minimap.pt").read_bytes() == b"UPSTREAM"


def test_messages_name_commands_that_exist(tmp_path, monkeypatch, capsys):
    cli, _models, _work, _recorded = _pull_setup(tmp_path, monkeypatch, lambda p: None)
    monkeypatch.setattr(cli, "_coverage_report", lambda p: ["Zaahen"])
    cli.main(["pull"])
    out = capsys.readouterr().out
    assert "python -m leaguemap.training update" in out and ".bat" not in out

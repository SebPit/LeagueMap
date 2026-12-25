"""The `leaguemap.training make` subcommand: argument parsing and that it drives
generate -> train -> gate -> save/install with the chosen parameters."""
import sys
import types
from pathlib import Path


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

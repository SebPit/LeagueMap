"""The perception worker's status text: what the user reads when ticks fail."""
from types import SimpleNamespace

from leaguemap.worker import PerceptionWorker

CUDA = RuntimeError("CUDA error: no kernel image is available\nfor execution on the device")


def _statuses(monkeypatch, outcomes, gui=None):
    """Run one tick per outcome (an exception, "tracking" or None) on this thread
    and return every status sent, with what `gui` shows for a tracked frame."""
    sent = []
    controller = SimpleNamespace(geometry=object(), on_world_state=None)

    def _tick():
        outcome = outcomes.pop(0)
        if not outcomes:
            worker.stop()
        if isinstance(outcome, Exception):
            raise outcome
        if outcome == "tracking":
            sent.append("tracking")
            controller.on_world_state(None, set(), 60.0)

    controller.tick = _tick
    worker = PerceptionWorker(controller, lambda: 8, lambda: True)
    worker.status.connect(sent.append)
    monkeypatch.setattr("leaguemap.worker.time.sleep", lambda s: None)
    worker.run()
    return sent


def test_a_failing_tick_is_shown_in_the_status(qapp, monkeypatch):
    sent = _statuses(monkeypatch, [CUDA])
    assert len(sent) == 1
    assert sent[0].startswith("Error: RuntimeError: CUDA error: no kernel image is available for")
    assert "Debug Console" in sent[0] and "\n" not in sent[0]


def test_a_huge_error_is_cut_short(qapp, monkeypatch):
    (text,) = _statuses(monkeypatch, [ValueError("x" * 5000)])
    assert len(text) < 200


def test_the_error_goes_away_once_ticks_work_again(qapp, monkeypatch):
    sent = _statuses(monkeypatch, [None, CUDA, None])
    assert [s.split(":")[0] for s in sent] == [
        "Ready — waiting for a game…", "Error", "Ready — waiting for a game…",
    ]


def test_an_error_coming_back_after_tracking_is_shown_again(qapp, monkeypatch):
    sent = _statuses(monkeypatch, [CUDA, "tracking", CUDA])
    assert [s.split(":")[0] for s in sent] == ["Error", "tracking", "Error"]

"""The perception worker's status text: what the user reads when ticks fail."""
from dataclasses import replace
from types import SimpleNamespace

from leaguemap.control_panel import status_level
from leaguemap.worker import PerceptionWorker

CUDA = RuntimeError("CUDA error: no kernel image is available\nfor execution on the device")


def _statuses(monkeypatch, outcomes, gui=None):
    """Run one tick per outcome (an exception, "tracking" or None) on this thread
    and return every status sent, with what `gui` shows for a tracked frame."""
    sent = []
    controller = SimpleNamespace(geometry=object(), on_world_state=None, no_own_player=False)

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


# --- in the game, but not in its window -------------------------------------


def _played(monkeypatch, steps, own_player=True):
    """Run the worker with the real Controller, one tick per (a game answers, its
    window is in front), and return what the panel then says after each tick."""
    from test_controller import CORNERS, FRAME, StubDetector, load_roster

    from leaguemap.calibration import MinimapGeometry
    from leaguemap.capture import ImageCaptureSource
    from leaguemap.controller import Controller

    roster, shown, now = load_roster(), [], {}
    if not own_player:
        roster = replace(roster, active_team=None)
    panel = {"text": None}

    def _read():
        now["game"], now["front"] = steps[len(shown)]
        return (300.0, roster) if now["game"] else None

    def _tick_is_over(_seconds):
        shown.append(panel["text"])
        if len(shown) == len(steps):
            worker.stop()

    controller = Controller(
        StubDetector(), MinimapGeometry(CORNERS), _read,
        lambda geom: ImageCaptureSource([FRAME], loop=True), on_world_state=None,
    )
    controller.capture_gate = lambda: now["front"]
    worker = PerceptionWorker(controller, lambda: 8, lambda: True, controller.capture_gate)
    worker.world_state.connect(lambda *_: panel.update(text="tracking"))  # as the app does
    worker.status.connect(lambda text: panel.update(text=text))
    monkeypatch.setattr("leaguemap.worker.time.sleep", _tick_is_over)
    worker.run()
    return [text.split(" — ")[0] for text in shown]


def test_every_pause_is_shown(qapp, monkeypatch):
    play, away = (True, True), (True, False)
    # The first time he is away while the game still loads.
    assert _played(monkeypatch, [away, play, away, away, play, play, away]) == [
        "Tab INTO League", "tracking", "Tab INTO League", "Tab INTO League",
        "tracking", "tracking", "Tab INTO League",
    ]


def test_without_a_game_nobody_is_sent_to_its_window(qapp, monkeypatch):
    # Only the client is open, then a game that ends: its window is gone at once.
    lobby = (False, False)
    assert _played(monkeypatch, [lobby, lobby, (True, True), lobby, lobby]) == [
        "Ready", "Ready", "tracking", "Ready", "Ready",
    ]


def test_a_replay_is_said_to_be_unsupported(qapp, monkeypatch):
    replay, elsewhere, closed = (True, True), (True, False), (False, False)
    shown = _played(monkeypatch, [replay, elsewhere, closed], own_player=False)
    assert shown == [shown[0], shown[0], "Ready"]
    assert "eplay" in shown[0] and "spectating" in shown[0] and "not supported" in shown[0]
    assert status_level(shown[0]) == "waiting"

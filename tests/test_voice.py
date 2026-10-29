"""Tests for the spoken-callout queue (VoiceAnnouncer).

QtTextToSpeech can't be imported in WSL (no libpulse), so a FakeTTS stands in:
the same say/stop/state/setVolume/setRate + stateChanged surface as
QTextToSpeech, with its state changes driven by hand (`finish()` = the engine
reports Ready). The clock is injected so staleness is deterministic.
"""
import enum
import logging
import sys
import types

import pytest
from PySide6.QtCore import QObject, Signal

from leaguemap.voice import (
    SAMPLE_LINE,
    SPEECH_RATE,
    VoiceAnnouncer,
    default_tts_factory,
    engine_candidates,
)


class State(enum.Enum):  # same member names as QTextToSpeech.State
    Ready = 0
    Speaking = 1
    Paused = 2
    Error = 3
    Synthesizing = 4


class FakeTTS(QObject):
    """Like Qt's engines: say() starts speaking at once; Ready when finished."""

    stateChanged = Signal(object)

    def __init__(self, speaks_synchronously=True) -> None:
        super().__init__()
        self._state = State.Ready
        self._sync = speaks_synchronously
        self.spoken = []
        self.stops = 0
        self.volume = None
        self.rate = None

    def say(self, text) -> None:
        self.spoken.append(text)
        if self._sync:
            self.set_state(State.Speaking)

    def stop(self) -> None:
        self.stops += 1
        self.set_state(State.Ready)

    def state(self):
        return self._state

    def setVolume(self, volume) -> None:
        self.volume = volume

    def setRate(self, rate) -> None:
        self.rate = rate

    def finish(self) -> None:
        self.set_state(State.Ready)

    def set_state(self, state) -> None:
        if state != self._state:
            self._state = state
            self.stateChanged.emit(state)


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def make(tts=None, **kwargs):
    tts = tts or FakeTTS()
    clock = Clock()
    return VoiceAnnouncer(tts_factory=lambda: tts, clock=clock, **kwargs), tts, clock


def test_sample_line_is_a_real_callout():
    assert SAMPLE_LINE == "Jungler, enemy top side jungle"


def test_speaks_immediately_when_idle(qapp):
    voice, tts, _ = make()

    voice.announce("Jungler, bot river", key="ENEMY:LeeSin")

    assert tts.spoken == ["Jungler, bot river"]


def test_queues_while_speaking_and_plays_in_order_on_ready(qapp):
    voice, tts, _ = make()

    voice.announce("Jungler, bot river")
    voice.announce("Mid laner, top river")
    voice.announce("Support, mid lane")
    assert tts.spoken == ["Jungler, bot river"]  # never cut the current line off

    tts.finish()
    assert tts.spoken == ["Jungler, bot river", "Mid laner, top river"]
    tts.finish()
    assert tts.spoken == ["Jungler, bot river", "Mid laner, top river", "Support, mid lane"]
    tts.finish()  # queue empty -> nothing more
    assert len(tts.spoken) == 3


def test_engine_that_starts_speaking_late_is_not_interrupted(qapp):
    # winrt synthesizes asynchronously: state() still says Ready right after
    # say(). A second line in the same tick must wait, not interrupt.
    voice, tts, _ = make(FakeTTS(speaks_synchronously=False))

    voice.announce("Jungler, bot river")
    voice.announce("Mid laner, top river")
    assert tts.spoken == ["Jungler, bot river"]

    tts.set_state(State.Speaking)
    tts.finish()
    assert tts.spoken == ["Jungler, bot river", "Mid laner, top river"]


def test_queued_line_with_same_key_is_replaced_and_keeps_its_turn(qapp):
    voice, tts, _ = make()
    voice.announce("Top laner, top river", key="ENEMY:Darius")  # speaking

    voice.announce("Jungler, bot river", key="ENEMY:LeeSin")
    voice.announce("Mid laner, bot river", key="ENEMY:Ahri")
    voice.announce("Jungler, bot side jungle", key="ENEMY:LeeSin")  # newer info wins

    tts.finish()
    tts.finish()
    tts.finish()
    assert tts.spoken == ["Top laner, top river", "Jungler, bot side jungle", "Mid laner, bot river"]


def test_lines_without_key_are_never_merged(qapp):
    voice, tts, _ = make()
    voice.announce("Jungler, bot river")

    voice.announce("Jungler, top river")
    voice.announce("Jungler, mid lane")
    tts.finish()
    tts.finish()

    assert tts.spoken == ["Jungler, bot river", "Jungler, top river", "Jungler, mid lane"]


def test_stale_lines_are_dropped_when_their_turn_comes(qapp, caplog):
    voice, tts, clock = make()
    voice.announce("Top laner, top river")  # speaking from t=100
    voice.announce("Jungler, bot river")  # queued t=100
    clock.t = 101.0
    voice.announce("Mid laner, bot river")  # queued t=101
    clock.t = 103.5  # first is 3.5 s old (> 3 s), second 2.5 s

    with caplog.at_level(logging.DEBUG, logger="leaguemap.voice"):
        tts.finish()

    assert tts.spoken == ["Top laner, top river", "Mid laner, bot river"]
    assert any("Jungler, bot river" in r.getMessage() for r in caplog.records)


def test_staleness_limit_is_inclusive_and_configurable(qapp):
    voice, tts, clock = make(max_staleness=1.0)
    voice.announce("Top laner, top river")
    voice.announce("Jungler, bot river")
    clock.t = 101.0  # exactly at the limit -> still spoken

    tts.finish()

    assert tts.spoken == ["Top laner, top river", "Jungler, bot river"]


def test_disabled_ignores_announce_but_force_speaks(qapp):
    voice, tts, _ = make()
    voice.set_enabled(False)

    voice.announce("Jungler, bot river")
    assert voice.enabled() is False
    assert tts.spoken == []

    voice.announce(SAMPLE_LINE, force=True)  # the Test button
    assert tts.spoken == [SAMPLE_LINE]


def test_enabled_by_default(qapp):
    voice, _, _ = make()
    assert voice.enabled() is True


def test_disabling_stops_speech_and_drops_the_queue(qapp):
    voice, tts, _ = make()
    voice.announce("Jungler, bot river")
    voice.announce("Mid laner, top river")

    voice.set_enabled(False)
    assert tts.stops == 1
    tts.finish()  # nothing queued any more
    assert tts.spoken == ["Jungler, bot river"]

    voice.set_enabled(True)
    voice.announce("Support, mid lane")
    assert tts.spoken == ["Jungler, bot river", "Support, mid lane"]


def test_stop_drops_the_queue_and_frees_the_engine(qapp):
    voice, tts, _ = make(FakeTTS(speaks_synchronously=False))
    voice.announce("Jungler, bot river")
    voice.announce("Mid laner, top river")

    voice.stop()
    voice.announce("Support, mid lane")  # speaks right away, not after a dead line

    assert tts.stops == 1
    assert tts.spoken == ["Jungler, bot river", "Support, mid lane"]


def test_engine_error_moves_on_to_the_next_line(qapp, caplog):
    voice, tts, _ = make()
    voice.announce("Jungler, bot river")
    voice.announce("Mid laner, top river")

    with caplog.at_level(logging.WARNING, logger="leaguemap.voice"):
        tts.set_state(State.Error)

    assert tts.spoken == ["Jungler, bot river", "Mid laner, top river"]
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_engine_that_never_reports_ready_does_not_silence_us_forever(qapp):
    voice, tts, clock = make(FakeTTS(speaks_synchronously=False))
    voice.announce("Jungler, bot river")  # engine never reports anything back

    clock.t = 101.0
    voice.announce("Mid laner, top river")
    assert tts.spoken == ["Jungler, bot river"]  # might still be speaking

    clock.t = 120.0
    voice.announce("Support, mid lane")
    assert tts.spoken == ["Jungler, bot river", "Support, mid lane"]  # stale one dropped


def test_engine_stuck_speaking_is_stopped_after_the_timeout(qapp):
    # Neither winrt nor sapi ever reports Error once created, and winrt can stay
    # in Speaking for good (an underrun suspends its audio sink). Trusting
    # state() after the timeout would let that one lost Ready silence us.
    voice, tts, clock = make()  # Speaking on say(); finish() never comes
    voice.announce("Jungler, bot river")

    clock.t = 108.0
    voice.announce("Mid laner, top river")
    assert tts.spoken == ["Jungler, bot river"] and tts.stops == 0  # might still be speaking

    clock.t = 110.0
    voice.announce("Support, mid lane")
    assert tts.stops == 1
    # stop() reported Ready, which started the next line; the one after it waits
    assert tts.spoken == ["Jungler, bot river", "Mid laner, top river"]

    clock.t = 125.0  # stuck again, the queued line is stale by now
    voice.announce(SAMPLE_LINE, force=True)  # the Test button
    assert tts.stops == 2
    assert tts.spoken == ["Jungler, bot river", "Mid laner, top river", SAMPLE_LINE]


class DeafTTS(FakeTTS):
    """Stuck in Speaking for good: stop() doesn't bring it back either."""

    def stop(self) -> None:
        self.stops += 1


def test_test_line_is_never_blocked_for_good_by_a_stuck_engine(qapp):
    voice, tts, clock = make(DeafTTS())
    voice.announce("Jungler, bot river")

    for n, t in enumerate([111.0, 122.0], start=1):
        clock.t = t
        voice.announce(SAMPLE_LINE, force=True)
        assert tts.stops == n
        assert tts.spoken == ["Jungler, bot river"] + [SAMPLE_LINE] * n


def test_disabling_again_does_not_cut_off_the_test_line(qapp):
    # The app re-applies every voice setting on each panel change (a volume
    # step), maybe while Test plays with callouts off.
    voice, tts, _ = make()
    voice.set_enabled(False)
    voice.announce(SAMPLE_LINE, force=True)

    voice.set_enabled(False)

    assert tts.stops == 0
    assert tts.state() == State.Speaking


def test_reset_engine_builds_a_fresh_engine_at_once(qapp):
    # A new game gets a new engine: winrt binds the audio output that is the
    # Windows default when it is created, and the user may have switched since.
    old, new = FakeTTS(), FakeTTS()
    built = [old, new]
    voice = VoiceAnnouncer(tts_factory=lambda: built.pop(0), clock=Clock())
    voice.set_volume(40)
    voice.announce("Jungler, bot river")
    voice.announce("Mid laner, top river")  # queued; it's about the old game

    voice.reset_engine()

    assert old.stops == 1
    assert built == []  # made now, not on the next game's first callout
    assert abs(new.volume - 0.4) < 1e-9
    voice.announce("Support, mid lane")
    voice.announce("Top laner, top river")
    old.set_state(State.Speaking)
    old.finish()  # a late Ready from the old engine doesn't start the next line
    assert old.spoken == ["Jungler, bot river"]
    assert new.spoken == ["Support, mid lane"]
    new.finish()
    assert new.spoken == ["Support, mid lane", "Top laner, top river"]


def test_reset_engine_never_builds_one_that_was_not_there(qapp):
    calls = []
    voice = VoiceAnnouncer(tts_factory=lambda: calls.append(1) or FakeTTS())
    voice.reset_engine()  # not made yet: the first use makes it
    assert calls == []

    def broken_factory():
        calls.append(1)
        raise RuntimeError("no engine")

    voice = VoiceAnnouncer(tts_factory=broken_factory)
    assert voice.available() is False
    voice.reset_engine()  # a failure stays final: no ImportError retry every game
    assert voice.available() is False
    assert calls == [1]


def test_volume_maps_percent_to_unit_range(qapp):
    voice, tts, _ = make()
    assert voice.available()

    for percent, expected in [(0, 0.0), (55, 0.55), (100, 1.0), (150, 1.0), (-5, 0.0)]:
        voice.set_volume(percent)
        assert abs(tts.volume - expected) < 1e-9


def test_volume_set_before_the_engine_exists_is_applied_on_creation(qapp):
    calls = []
    tts = FakeTTS()
    voice = VoiceAnnouncer(tts_factory=lambda: calls.append(1) or tts)

    voice.set_volume(40)
    assert calls == []  # setting the volume doesn't create the engine

    assert voice.available()
    assert abs(tts.volume - 0.4) < 1e-9


def test_engine_is_created_lazily_and_once(qapp):
    calls = []
    tts = FakeTTS()
    voice = VoiceAnnouncer(tts_factory=lambda: calls.append(1) or tts)
    assert calls == []

    voice.announce("Jungler, bot river")
    voice.announce("Mid laner, top river")
    assert voice.available()

    assert calls == [1]


def test_every_spoken_line_is_logged_at_info(qapp, caplog):
    voice, tts, _ = make()

    with caplog.at_level(logging.INFO, logger="leaguemap.voice"):
        voice.announce("Jungler, bot river")

    assert any(
        r.levelno == logging.INFO and "Jungler, bot river" in r.getMessage() for r in caplog.records
    )


def test_factory_that_raises_means_unavailable_and_never_raises(qapp, caplog):
    calls = []

    def broken_factory():
        calls.append(1)
        raise RuntimeError("no engine")

    voice = VoiceAnnouncer(tts_factory=broken_factory)
    with caplog.at_level(logging.DEBUG, logger="leaguemap.voice"):
        assert voice.available() is False
        voice.announce("Jungler, bot river")
        voice.announce(SAMPLE_LINE, force=True)
        voice.set_volume(30)
        voice.stop()
        voice.set_enabled(False)
        assert voice.available() is False

    assert calls == [1]  # tried once, not on every callout
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_default_factory_without_qttexttospeech_is_unavailable(qapp, monkeypatch, caplog):
    # What happens in WSL (and on a Windows box with a broken Qt install).
    monkeypatch.setitem(sys.modules, "PySide6.QtTextToSpeech", None)  # import -> ImportError
    voice = VoiceAnnouncer()

    with caplog.at_level(logging.WARNING, logger="leaguemap.voice"):
        assert voice.available() is False
        voice.announce("Jungler, bot river")

    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_engine_candidates_are_winrt_then_sapi_and_never_mock():
    assert engine_candidates(["mock", "winrt", "sapi"]) == ["winrt", "sapi"]
    assert engine_candidates(["sapi", "winrt"]) == ["winrt", "sapi"]
    assert engine_candidates(["mock", "sapi"]) == ["sapi"]
    assert engine_candidates(["mock", "flite"]) == [None]  # None = Qt's default engine
    assert engine_candidates([]) == [None]


def _fake_qt_tts(monkeypatch, available, broken=None, default="mock"):
    """Install a fake PySide6.QtTextToSpeech whose engines named in `broken`
    start in Error with that errorString; returns the engines it builds."""
    broken = broken or {}
    built = []

    class FakeQTextToSpeech(FakeTTS):
        def __init__(self, engine=None):
            super().__init__()
            self._engine = engine or default
            if self._engine in broken:
                self._state = State.Error
            built.append(self)

        @staticmethod
        def availableEngines():
            return list(available)

        def engine(self):
            return self._engine

        def errorString(self):
            return broken.get(self._engine, "")

    module = types.ModuleType("PySide6.QtTextToSpeech")
    module.QTextToSpeech = FakeQTextToSpeech
    monkeypatch.setitem(sys.modules, "PySide6.QtTextToSpeech", module)
    return built


def test_default_factory_takes_winrt_when_it_works(qapp, monkeypatch):
    built = _fake_qt_tts(monkeypatch, ["mock", "sapi", "winrt"])

    tts = default_tts_factory()

    assert tts.engine() == "winrt"
    assert tts.rate == SPEECH_RATE
    assert [t.engine() for t in built] == ["winrt"]  # sapi isn't even built


def test_default_factory_falls_back_to_sapi_when_winrt_is_broken(qapp, monkeypatch):
    # e.g. no OneCore voice installed, but SAPI desktop voices are
    built = _fake_qt_tts(
        monkeypatch, ["mock", "sapi", "winrt"], broken={"winrt": "Could not set default voice."}
    )

    tts = default_tts_factory()

    assert tts.engine() == "sapi"
    assert tts.rate == SPEECH_RATE
    assert [t.engine() for t in built] == ["winrt", "sapi"]


def test_default_factory_names_every_engine_that_failed(qapp, monkeypatch):
    _fake_qt_tts(
        monkeypatch,
        ["mock", "sapi", "winrt"],
        broken={"winrt": "Could not set default voice.", "sapi": "No voices found."},
    )

    with pytest.raises(RuntimeError) as raised:
        default_tts_factory()

    message = str(raised.value)
    for text in ("'winrt'", "Could not set default voice.", "'sapi'", "No voices found."):
        assert text in message


def test_default_factory_uses_qts_default_engine_but_never_mock(qapp, monkeypatch):
    _fake_qt_tts(monkeypatch, ["mock", "flite"], default="flite")
    assert default_tts_factory().engine() == "flite"

    _fake_qt_tts(monkeypatch, ["mock"], default="mock")
    with pytest.raises(RuntimeError, match="mock"):
        default_tts_factory()

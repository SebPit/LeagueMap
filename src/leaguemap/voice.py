"""Spoken callouts: a small text-to-speech queue that lives on the GUI thread.

Why a queue: QTextToSpeech.say() *interrupts* whatever is being spoken, so two
callouts produced in the same tick would cut each other off. We play them one
after the other instead; a queued line about the same enemy (same `key`) is
replaced by the newer one, and a line that waited longer than `max_staleness`
is dropped when its turn comes — "Jungler, bot river" four seconds late is
misinformation, not a warning.

Why our own "busy" flag on top of the engine's state(): winrt synthesizes
asynchronously, so state() still reads Ready right after say(). Trusting it
would let the second line of a tick interrupt the first. We count as busy from
say() until the engine reports Ready or Error, with a generous timeout after
which we stop() the engine, so one that never reports back (or hangs mid-line)
can't silence us for the rest of the game.

Why the engine is created lazily and its states compared by *name*: WSL's Qt
can't import QtTextToSpeech (no libpulse), and QTextToSpeech must be created
after the QApplication exists. So nothing here imports it at module import
time, and engine states are matched on their enum member name ("Ready",
"Speaking", "Error", ...) — the real QTextToSpeech.State and a test fake with
the same member names behave identically.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from PySide6.QtCore import QObject

from .logsetup import get_logger

SAMPLE_LINE = "Jungler, enemy top side jungle"  # the control panel's Test button

# winrt has the modern OneCore voices; sapi is the classic desktop fallback.
# 'mock' is Qt's silent test engine and must never be picked for the user.
PREFERRED_ENGINES = ("winrt", "sapi")
# QTextToSpeech rate is -1..1; Qt maps 0.15 to SpeakingRate 1.75x on winrt
# (rate * 5 + 1) and ~1.1x on sapi -> a callout lasts ~1 s. Not yet tuned by ear.
SPEECH_RATE = 0.15
# States in which the engine isn't speaking anything (Error = the last line failed).
_IDLE_STATES = frozenset({"Ready", "Error"})
# A callout takes ~1 s; an engine that hasn't reported back after this long
# never will (say() failed silently, or it hangs mid-line), so stop waiting for it.
STUCK_AFTER_SEC = 10.0


def engine_candidates(available) -> list[str | None]:
    """The engines to try in turn: winrt, then sapi; [None] = Qt's default engine."""
    return [name for name in PREFERRED_ENGINES if name in available] or [None]


def default_tts_factory():
    """Create the real QTextToSpeech, or raise if this machine can't speak.

    Tries each engine in turn: winrt starts in Error without a OneCore voice
    while sapi's desktop voices may still work."""
    from PySide6.QtTextToSpeech import QTextToSpeech  # lazy: not importable in WSL

    engines = list(QTextToSpeech.availableEngines())
    failed = []
    for name in engine_candidates(engines):
        tts = QTextToSpeech(name) if name else QTextToSpeech()
        tts.setRate(SPEECH_RATE)
        if tts.engine() != "mock" and _state_name(tts.state()) != "Error":
            return tts
        failed.append(f"{tts.engine()!r}: {tts.errorString() or 'mock engine'}")
    raise RuntimeError(
        f"no usable text-to-speech engine (available: {engines or 'none'}, "
        f"got {'; '.join(failed)})"
    )


def _state_name(state) -> str:
    return getattr(state, "name", None) or str(state)


@dataclass(frozen=True)
class _Line:
    text: str
    key: str | None
    queued_at: float


class VoiceAnnouncer(QObject):
    """Speaks callouts one at a time; call it on the GUI thread only."""

    def __init__(self, tts_factory=None, clock=time.monotonic, max_staleness: float = 3.0,
                 parent=None) -> None:
        super().__init__(parent)
        self._factory = tts_factory or default_tts_factory
        self._clock = clock
        self._max_staleness = max_staleness
        self._log = get_logger("voice")
        self._tts = None
        self._tried = False  # the factory runs once (again on reset_engine); a failure is final
        self._enabled = True
        self._volume = 1.0
        self._queue: list[_Line] = []
        self._busy_since: float | None = None  # clock() of our last say(), until Ready/Error

    # --- public API -------------------------------------------------------

    def available(self) -> bool:
        return self._ensure_tts() is not None

    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        was_enabled, self._enabled = self._enabled, bool(enabled)
        if was_enabled and not self._enabled:  # only then: the Test line may be playing
            self.stop()

    def set_volume(self, percent: int) -> None:
        self._volume = min(100, max(0, int(percent))) / 100.0
        if self._tts is not None:
            self._tts.setVolume(self._volume)

    def announce(self, text: str, key: str | None = None, force: bool = False) -> None:
        """Speak `text` now, or after the current line. `force` ignores enabled()."""
        if not (self._enabled or force):
            return
        tts = self._ensure_tts()
        if tts is None:
            return
        self._enqueue(_Line(text, key, self._clock()))
        if self._is_idle(tts):
            self._play_next()

    def stop(self) -> None:
        """Drop everything queued and cut off the current line."""
        self._queue.clear()
        self._busy_since = None
        if self._tts is not None:
            self._tts.stop()

    def reset_engine(self) -> None:
        """Replace the engine with a fresh one (call it when a game starts).

        winrt binds the Windows default audio output when the engine is created,
        so one made at startup keeps talking to a device the user may have
        switched away from. Built now, not on the game's first callout; a
        factory that failed stays failed."""
        if self._tts is None:
            return
        self.stop()
        self._tts.stateChanged.disconnect(self._on_state_changed)  # its late Ready isn't ours
        self._tts = None
        self._tried = False
        self._ensure_tts()

    # --- internals --------------------------------------------------------

    def _ensure_tts(self):
        if not self._tried:
            self._tried = True
            try:
                tts = self._factory()
                tts.setVolume(self._volume)
                tts.stateChanged.connect(self._on_state_changed)
                self._tts = tts
            except Exception as exc:  # ImportError in WSL, no engine/voices on Windows
                self._log.warning("voice callouts unavailable: %s", exc)
        return self._tts

    def _enqueue(self, line: _Line) -> None:
        if line.key is not None:
            for i, queued in enumerate(self._queue):
                if queued.key == line.key:
                    self._queue[i] = line  # newer info about the same enemy wins its turn
                    return
        self._queue.append(line)

    def _is_idle(self, tts) -> bool:
        if self._busy_since is not None:
            waited = self._clock() - self._busy_since
            if waited < STUCK_AFTER_SEC:
                return False
            self._busy_since = None
            state = _state_name(tts.state())
            if state in _IDLE_STATES:  # finished without telling us
                self._log.debug("speech engine silent for %.0f s — no longer waiting for it", waited)
                return True
            # Hung mid-line: winrt can stay Speaking for good (an underrun suspends
            # its audio sink), and neither winrt nor sapi reports Error once
            # created. Don't trust state() any longer; cut the line off.
            self._log.warning("speech engine still %s after %.0f s — stopping it", state, waited)
            tts.stop()
            # stop() may report Ready at once, which already started the next
            # line (_on_state_changed): then we're busy again, not idle.
            return self._busy_since is None
        return _state_name(tts.state()) in _IDLE_STATES

    def _play_next(self) -> None:
        now = self._clock()
        while self._queue:
            line = self._queue.pop(0)
            age = now - line.queued_at
            if age <= self._max_staleness:
                self._log.info("speaking: %s", line.text)
                # Busy *before* say(): an engine that fails synchronously reports
                # Error from inside say(), which must be able to clear it again.
                self._busy_since = now
                self._tts.say(line.text)
                return
            self._log.debug("dropped stale callout %r (%.1f s old)", line.text, age)

    def _on_state_changed(self, state) -> None:
        name = _state_name(state)
        if name == "Error":
            error = getattr(self._tts, "errorString", None)
            self._log.warning("speech engine error: %s", error() if callable(error) else "unknown")
        if name in _IDLE_STATES:
            self._busy_since = None
            self._play_next()

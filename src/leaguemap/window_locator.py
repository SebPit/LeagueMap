"""Locate the running League client window.

The live implementation uses pygetwindow (Windows); the dummy one reports a
fixed rect so the rest of the app can be driven in dev without a game.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

LEAGUE_TITLE = "League of Legends (TM) Client"
GAME_PROCESS = "League of Legends.exe"   # the in-match game client
CLIENT_PROCESS = "LeagueClient.exe"      # the launcher/lobby


def league_running() -> bool:
    """True if the League game OR launcher process is running (psutil)."""
    return _any_process({GAME_PROCESS, CLIENT_PROCESS})


def league_in_game() -> bool:
    """True if the in-match game process is running."""
    return _any_process({GAME_PROCESS})


def foreground_title() -> str:
    """Title of the currently focused window ('' if unknown)."""
    try:
        import pygetwindow as gw

        w = gw.getActiveWindow()
        return w.title if w else ""
    except Exception:
        return ""


def league_is_foreground() -> bool:
    """True only when the League game window is the active/front window."""
    return foreground_title() == LEAGUE_TITLE


def _any_process(names: set[str]) -> bool:
    try:
        import psutil
    except Exception:
        return False
    for proc in psutil.process_iter(["name"]):
        try:
            if proc.info.get("name") in names:
                return True
        except Exception:
            continue
    return False


@dataclass(frozen=True)
class WindowInfo:
    title: str
    rect: tuple[int, int, int, int]  # x, y, w, h


@runtime_checkable
class WindowLocator(Protocol):
    def find_league(self) -> Optional[WindowInfo]:
        ...


class DummyWindowLocator:
    """Always reports League present at a fixed rect (dev/testing)."""

    def __init__(self, rect: tuple[int, int, int, int] = (0, 0, 2560, 1440)) -> None:
        self._rect = rect

    def find_league(self) -> Optional[WindowInfo]:
        return WindowInfo(LEAGUE_TITLE, self._rect)


class WindowsWindowLocator:
    """Find the League client window via pygetwindow (Windows)."""

    def find_league(self) -> Optional[WindowInfo]:
        import pygetwindow as gw

        for w in gw.getAllWindows():
            if w.title == LEAGUE_TITLE and w.width > 0 and w.height > 0:
                return WindowInfo(w.title, (w.left, w.top, w.width, w.height))
        return None

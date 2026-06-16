"""Locate the running League client window.

The live implementation uses pygetwindow (Windows); the dummy one reports a
fixed rect so the rest of the app can be driven in dev without a game.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

LEAGUE_TITLE = "League of Legends (TM) Client"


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

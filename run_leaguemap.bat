@echo off
REM Launch LeagueMap (no console window). Double-click or use the desktop shortcut.
cd /d %~dp0
start "" ".venv-win\Scripts\pythonw.exe" -m leaguemap %*

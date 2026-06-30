@echo off
REM Launch LeagueMap with a console + verbose logging (for troubleshooting).
cd /d %~dp0
".venv-win\Scripts\python.exe" -m leaguemap --debug %*
pause

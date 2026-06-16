@echo off
REM Check for new champions and, if needed, retrain (warm-started). Console stays open.
cd /d %~dp0
".venv-win\Scripts\python.exe" -m leaguemap.training update %*
pause

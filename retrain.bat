@echo off
REM Add brand-new champions the PUBLISHED model doesn't know yet.
REM First it tries the author's latest published model (free, no training). If that
REM still lacks the new champions, it trains a fresh model LOCALLY on your GPU
REM (warm-started from the current weights) and installs it. This can take a while.
REM
REM If you only want to refresh to the newest published model and never train,
REM use update_model.bat instead.
cd /d %~dp0
".venv-win\Scripts\python.exe" -m leaguemap.training update %*
pause

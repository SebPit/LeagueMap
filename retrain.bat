@echo off
REM Add brand-new champions the PUBLISHED model doesn't know yet.
REM First it tries the author's latest published model (free, no training). If that
REM still lacks the new champions, it trains a fresh model LOCALLY on your GPU
REM (warm-started from the current weights) and installs it. This can take a while.
REM
REM If you only want to refresh to the newest published model and never train,
REM use update_model.bat instead.
setlocal
set "HERE=%~dp0"
set "VENV=%USERPROFILE%\.leaguemap\venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo LeagueMap venv not found at %VENV% - run setup_windows.bat first.
    pause
    exit /b 1
)
set "PYTHONPATH=%HERE%src"
"%VENV%\Scripts\python.exe" -c "import os, sys, runpy; os.chdir(sys.argv[1]); sys.argv = ['leaguemap.training'] + sys.argv[2:]; runpy.run_module('leaguemap.training', run_name='__main__')" "%HERE%." update %*
pause
endlocal

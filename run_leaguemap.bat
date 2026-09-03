@echo off
REM Launch LeagueMap (no console window). Double-click or use the desktop shortcut.
REM Runs straight from this checkout even on a UNC path (\\wsl.localhost\...):
REM cmd never needs a UNC working directory - Python chdir's itself first.
setlocal
set "HERE=%~dp0"
set "VENV=%USERPROFILE%\.leaguemap\venv"
if not exist "%VENV%\Scripts\pythonw.exe" (
    echo LeagueMap venv not found at %VENV% - run setup_windows.bat first.
    pause
    exit /b 1
)
set "PYTHONPATH=%HERE%src"
start "" "%VENV%\Scripts\pythonw.exe" -c "import os, sys, runpy; os.chdir(sys.argv[1]); sys.argv = ['leaguemap'] + sys.argv[2:]; runpy.run_module('leaguemap', run_name='__main__')" "%HERE%." %*
endlocal

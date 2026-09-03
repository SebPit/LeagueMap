@echo off
REM Launch LeagueMap with a console + verbose logging (for troubleshooting).
setlocal
set "HERE=%~dp0"
set "VENV=%USERPROFILE%\.leaguemap\venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo LeagueMap venv not found at %VENV% - run setup_windows.bat first.
    pause
    exit /b 1
)
set "PYTHONPATH=%HERE%src"
"%VENV%\Scripts\python.exe" -c "import os, sys, runpy; os.chdir(sys.argv[1]); sys.argv = ['leaguemap', '--debug'] + sys.argv[2:]; runpy.run_module('leaguemap', run_name='__main__')" "%HERE%." %*
pause
endlocal

@echo off
REM Pull the NEWEST published minimap model from the public image-recognition repo
REM (boboyes/leagueoflegends-minimap-detection on Hugging Face). No training happens.
REM It overwrites data\models\boboyes\*.pt, which the app loads by default.
setlocal
set "HERE=%~dp0"
set "VENV=%USERPROFILE%\.leaguemap\venv"
if not exist "%VENV%\Scripts\python.exe" (
    echo LeagueMap venv not found at %VENV% - run setup_windows.bat first.
    pause
    exit /b 1
)
set "PYTHONPATH=%HERE%src"
echo Pulling the newest published model (no training)...
echo.
"%VENV%\Scripts\python.exe" -c "import os, sys, runpy; os.chdir(sys.argv[1]); sys.argv = ['leaguemap.training'] + sys.argv[2:]; runpy.run_module('leaguemap.training', run_name='__main__')" "%HERE%." pull %*
echo.
pause
endlocal

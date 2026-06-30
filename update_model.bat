@echo off
REM Pull the NEWEST published minimap model from the public image-recognition repo
REM (boboyes/leagueoflegends-minimap-detection on Hugging Face). No training happens.
REM It overwrites data\models\boboyes\*.pt, which the app loads by default.
cd /d %~dp0
echo Pulling the newest published model (no training)...
echo.
".venv-win\Scripts\python.exe" -m leaguemap.training pull %*
echo.
pause

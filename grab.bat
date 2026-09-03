@echo off
REM Full-screen grab to data\screen_full.png. Wrapper needed because
REM RemoteSigned execution policy refuses unsigned .ps1 files on \\wsl.localhost.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0grab.ps1"
pause

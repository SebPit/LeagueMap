@echo off
REM Create/refresh the "LeagueMap" desktop shortcut pointing at THIS checkout's
REM run_leaguemap.bat (works when the checkout lives on \\wsl.localhost\...).
setlocal
set "HERE=%~dp0"
powershell -NoProfile -Command "$s = New-Object -ComObject WScript.Shell; $p = [Environment]::GetFolderPath('Desktop') + '\LeagueMap.lnk'; $lnk = $s.CreateShortcut($p); $lnk.TargetPath = '%HERE%run_leaguemap.bat'; $lnk.WorkingDirectory = '%HERE%.'; $lnk.Save(); Write-Output ('Shortcut created: ' + $p)"
pause
endlocal

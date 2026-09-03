@echo off
REM Create/refresh the "LeagueMap" desktop shortcut pointing at THIS checkout's
REM run_leaguemap.bat (works when the checkout lives on \\wsl.localhost\...).
setlocal
set "HERE=%~dp0"
REM Target cmd.exe (a local, trusted exe) rather than the UNC .bat directly:
REM ShellExecute on a UNC .bat can hang on an Open-File security prompt.
powershell -NoProfile -Command "$s = New-Object -ComObject WScript.Shell; $p = [Environment]::GetFolderPath('Desktop') + '\LeagueMap.lnk'; $lnk = $s.CreateShortcut($p); $lnk.TargetPath = 'C:\Windows\System32\cmd.exe'; $lnk.Arguments = '/c \"%HERE%run_leaguemap.bat\"'; $lnk.WorkingDirectory = 'C:\Windows\System32'; $lnk.WindowStyle = 7; $lnk.Save(); Write-Output ('Shortcut created: ' + $p)"
pause
endlocal

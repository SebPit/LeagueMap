@echo off
REM Creates a "LeagueMap" shortcut on your Desktop pointing at run_leaguemap.bat.
powershell -NoProfile -Command ^
  "$w=New-Object -ComObject WScript.Shell;" ^
  "$s=$w.CreateShortcut([System.IO.Path]::Combine($env:USERPROFILE,'Desktop','LeagueMap.lnk'));" ^
  "$s.TargetPath='%~dp0run_leaguemap.bat';" ^
  "$s.WorkingDirectory='%~dp0';" ^
  "$s.IconLocation='%SystemRoot%\System32\SHELL32.dll,18';" ^
  "$s.Save()"
echo Created "LeagueMap" on your Desktop.
pause

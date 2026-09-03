@echo off
REM One-time Windows setup. The venv is created OUTSIDE the checkout
REM (%USERPROFILE%\.leaguemap\venv) so the checkout itself stays disposable and
REM can live on a UNC path (\\wsl.localhost\...). Run by double-click.
setlocal
set "HERE=%~dp0"
set "VENV=%USERPROFILE%\.leaguemap\venv"

echo === Python version (must be 3.11-3.13) ===
python --version

echo === Creating venv at %VENV% ===
python -m venv "%VENV%"

"%VENV%\Scripts\python.exe" -m pip install --upgrade pip

echo === Installing PyTorch (CUDA 12.8, for RTX 50xx Blackwell) ===
"%VENV%\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo === Installing the rest ===
"%VENV%\Scripts\python.exe" -m pip install -r "%HERE%requirements-windows.txt"

echo.
echo === Done. Quick check: ===
"%VENV%\Scripts\python.exe" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo.
echo Now create the desktop shortcut:  create_desktop_shortcut.bat
echo Or try the UI without League:     run_leaguemap.bat --dev
pause
endlocal

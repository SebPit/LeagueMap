@echo off
REM One-time Windows setup. Run this from C:\LeagueMap by double-click
REM or:  setup_windows.bat
cd /d %~dp0

echo === Python version (must be 3.11-3.13) ===
python --version
echo === Creating Windows venv (.venv-win) ===
python -m venv .venv-win
call .venv-win\Scripts\activate.bat

python -m pip install --upgrade pip

echo === Installing PyTorch (CUDA 12.8, for RTX 50xx Blackwell) ===
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo === Installing the rest ===
pip install -r requirements-windows.txt

echo === Installing leaguemap (editable, no extra deps) ===
pip install -e . --no-deps

echo.
echo === Done. Quick check: ===
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo.
echo Try the UI now (no League needed):   .venv-win\Scripts\python -m leaguemap --dev
pause

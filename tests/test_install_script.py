"""install_windows.sh, with stand-ins for the Windows programs it calls from WSL."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "install_windows.sh"

pytestmark = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None, reason="the script runs in WSL"
)

# powershell.exe, wslpath, and python.exe, both Windows' own and the one of the venv.
# $C is drive C:, $FAILS the pip packages that can't be downloaded.
STAND_IN = r"""#!{python}
import os, sys
from pathlib import Path

me, args, c = Path(sys.argv[0]), sys.argv[1:], Path(os.environ["C"])
in_wsl = lambda path: c / path.removeprefix("C:\\").replace("\\", "/")

if me.name == "wslpath":
    print("\\\\wsl.localhost\\Ubuntu" + args[1].replace("/", "\\") if args[0] == "-w" else in_wsl(args[0]))
elif me.name == "powershell.exe":
    command = args[-1]
    if "USERPROFILE" in command:
        answer = "C:\\Users\\" + os.environ["WINDOWS_USER"]
    elif "Get-Command python" in command:
        answer = "C:\\Python\\python.exe"
    else:
        answer = "Desktop shortcut"
        (c / "shortcut.txt").write_text(command, encoding="utf-8", errors="replace")
    encoding = "utf-8" if "[Console]::OutputEncoding=[Text.Encoding]::UTF8" in command else "cp850"
    sys.stdout.buffer.write(answer.encode(encoding) + b"\r\n")
elif args[:2] == ["-m", "venv"]:
    scripts = in_wsl(args[2]) / "Scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    with open(c / "venvs.txt", "a") as made:
        made.write("made\n")
    if not (scripts / "python.exe").exists():
        (scripts / "python.exe").symlink_to(me.resolve())
    if "pip" in os.environ["FAILS"]:
        sys.exit("interrupted")
    (scripts / "pip").touch()
elif args[:2] == ["-m", "pip"]:
    if not (me.parent / "pip").exists():
        sys.exit("No module named pip")
    if args[2] == "install":
        what = "requirements" if "-r" in args else args[-1] if "--upgrade" in args else args[3]
        if what in os.environ["FAILS"]:
            sys.exit("no connection")
        (me.parent / what).touch()
elif args[0] == "-c" and not (me.parent / "torch").exists():
    sys.exit("No module named 'torch'")
"""


@pytest.fixture
def install(tmp_path):
    """`install(user, fails)` runs the script; `install.c` is drive C:."""
    c, programs = tmp_path / "c", tmp_path / "bin"
    stand_in = tmp_path / "stand_in"
    stand_in.write_text(STAND_IN.replace("{python}", sys.executable), encoding="utf-8")
    stand_in.chmod(0o755)
    for path in (programs / "powershell.exe", programs / "wslpath", c / "Python" / "python.exe"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(stand_in)

    def _install(user="me", fails=""):
        env = {
            **os.environ, "PATH": f"{programs}{os.pathsep}{os.environ['PATH']}", "C": str(c),
            "WSL_DISTRO_NAME": "Ubuntu", "WINDOWS_USER": user, "FAILS": fails, "PYTHONUTF8": "1",
        }
        return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, timeout=60)

    _install.c = c
    return _install


@pytest.mark.parametrize("interrupted_at", ["pip", "torch", "requirements"])
def test_a_second_run_installs_what_the_first_one_did_not(install, interrupted_at):
    assert install(fails=interrupted_at).returncode != 0
    done = install()
    assert done.returncode == 0, done.stderr
    assert b"Done." in done.stdout
    installed = {p.name for p in (install.c / "Users/me/.leaguemap/venv/Scripts").iterdir()}
    assert installed >= {"pip", "torch", "requirements"}


def test_a_second_run_keeps_the_environment(install):
    assert [install().returncode, install().returncode] == [0, 0]
    assert (install.c / "venvs.txt").read_text().splitlines() == ["made"]


@pytest.mark.parametrize("user", ["José", "Sean O'Brien"])
def test_a_user_folder_of_any_name(install, user):
    done = install(user)
    assert done.returncode == 0, done.stderr
    assert [p.name for p in (install.c / "Users").iterdir()] == [user]
    assert (install.c / "Users" / user / ".leaguemap" / "launch.py").exists()
    # What PowerShell reads in the strings of the command: '' in them is one '.
    command = (install.c / "shortcut.txt").read_text(encoding="utf-8")
    strings = [s.replace("''", "'") for s in re.findall(r"'((?:[^']|'')*)'", command)]
    assert rf"C:\Users\{user}\.leaguemap\venv\Scripts\pythonw.exe" in strings
    assert rf'"C:\Users\{user}\.leaguemap\launch.py"' in strings

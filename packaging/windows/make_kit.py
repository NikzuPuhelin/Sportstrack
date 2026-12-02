"""Pack the Windows installer's build kit: one .zip with every file a Windows computer needs to build
``Sportstrack-<version>-x64.msi``, and a double-click build.

    python packaging/windows/make_kit.py [--out DIR]    # -> dist/Sportstrack-<version>-windows-installer-kit.zip

The kit holds the files of this checkout that the build reads - the program's sources and metadata, the installer's
sources, art and scripts - and the Windows guide, as git lists them (tracked, or new and not ignored), under one
folder with ``Build-Installer.cmd`` and ``README.txt`` at its top.  The Windows scripts get Windows line endings.
Entries are sorted and dated from ``SOURCE_DATE_EPOCH`` or the last commit: the same sources give the same zip.
On Windows the kit's ``Build-Installer.cmd`` installs what is missing (Python, the .NET SDK, WiX Toolset, the
Visual C++ runtime) and runs ``build_msi.py``; the packages and the model files are downloaded by that build.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

from build_msi import project_version, sha256_of  # noqa: E402

# What the build reads - pyproject.toml and README.md (the wheel's metadata), src (the program), packaging/windows
# (the installer's sources, art and scripts) - and what the person building it reads.
INCLUDE = (
    "pyproject.toml",
    "README.md",
    "CHANGELOG.md",
    "src",
    "packaging/windows",
    "docs/windows.md",
)
REQUIRED = (  # without any of these the build fails: a kit without them is not made
    "pyproject.toml", "README.md", "src/sportstrack/__init__.py", "src/sportstrack/gui/static/sportstrack.ico",
    "packaging/windows/build_msi.py", "packaging/windows/wixgen.py", "packaging/windows/Sportstrack.wxs",
    "packaging/windows/license.rtf", "packaging/windows/banner.bmp", "packaging/windows/dialog.bmp",
    "packaging/windows/build-installer.ps1", "packaging/windows/Build-Installer.cmd",
    "packaging/windows/smoke-test.ps1", "packaging/windows/server_bundle.py",
    "packaging/windows/Install-SportstrackServer.cmd", "packaging/windows/Install-SportstrackServer.ps1",
)  # fmt: skip
CRLF = (
    ".cmd",
    ".bat",
    ".ps1",
)  # scripts Windows reads best with its own line endings (cmd.exe needs them)
ZIP_EPOCH = 315532800  # 1980-01-01, where zip dates start

README = """\
Sportstrack {version} - the Windows installer's build kit
{underline}

This folder builds the Windows installer, Sportstrack-{version}-x64.msi: one file that installs Sportstrack
on 64-bit Windows 10 or 11 with everything it needs - its own Python, PyTorch, OpenCV, the YOLO model files
and the Visual C++ runtime. Nothing else has to be installed on the computers it is installed on.


Build it
--------
1. Before extracting: right-click the .zip, Properties, tick "Unblock", OK. (Otherwise Windows marks every
   file as downloaded from the internet and warns before each script runs.)
2. Extract it into a short folder, for example C:\\st (Windows limits paths to 260 characters; from a long
   folder the build works in C:\\sportstrack-build instead).
3. Double-click Build-Installer.cmd.
   It checks what the build needs and offers to install what is missing with winget:
     - Python 3.13, 64-bit (python.org's: the installer contains the Python that builds it)
     - the .NET 8 SDK (WiX Toolset runs on it)
     - the Visual C++ Redistributable (x64), unless Visual Studio is installed
   WiX Toolset 5.0.2 and its extensions go into the build folder, not into your own tools.
4. Wait: the build downloads about 1 GB (the embeddable Python, the packages, the model files) and
   compresses it into one installer. That takes 10 to 30 minutes.
5. The installer is dist\\Sportstrack-{version}-x64.msi. Open it to install, or run:
       msiexec /i dist\\Sportstrack-{version}-x64.msi
   For Windows Server there is also dist\\Sportstrack-Server-{version}-x64.zip: copy it to the server,
   extract it and double-click Install-SportstrackServer.cmd - it installs the backend as a service the
   network uses (firewall, access token and all).

Needs: 64-bit Windows 10 (version 1809 or later, for winget) or 11, the internet, about 6 GB of free disk
space. Installing the prerequisites asks for administrator rights; the build itself does not.


Options (in a Command Prompt in this folder)
-------
  Build-Installer.cmd -NoModels   leave the model files out (a smaller installer; the program downloads
                                  them when it first needs them)
  Build-Installer.cmd -Yes        install what is missing without asking
  Build-Installer.cmd -Test       afterwards install the new installer, check the program and its
                                  background service, and remove it again (run the Command Prompt as
                                  administrator, on a computer where Sportstrack is not in use)

Without the double-click, with WiX Toolset 5.0.2 on the PATH:
  py -3.13 packaging\\windows\\build_msi.py --help


What is in here
---------------
  Build-Installer.cmd        the one-click build (runs packaging\\windows\\build-installer.ps1)
  packaging\\windows\\         the installer's sources: build_msi.py (the build), wixgen.py, Sportstrack.wxs,
                             the licence and the art, build-installer.ps1, smoke-test.ps1, and the
                             Windows Server installer (Install-SportstrackServer.cmd, server_bundle.py)
  src\\, pyproject.toml       Sportstrack itself, which the build puts into the installer
  docs\\windows.md            Sportstrack on Windows: installing, the background service, cameras, building
  README.md, CHANGELOG.md    the project's introduction and its changes


Good to know
------------
* The installer is not signed, so SmartScreen warns about it on computers it is downloaded to ("More info",
  "Run anyway"). To sign it with your code-signing certificate: py -3.13 packaging\\windows\\build_msi.py --sign
* The installer contains Ultralytics YOLO, which is licensed under the AGPL-3.0. THIRD-PARTY-NOTICES.txt in
  the installed program lists every component and its licence.
* If the build stops, the reason is in the window. Run it again: the downloads are kept.
"""


def kit_files(repo: Path = REPO) -> list[str]:
    """The checkout's files under ``INCLUDE`` as git lists them (tracked, or new and not ignored), still on disk."""
    try:
        listed = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard",
             "--", *INCLUDE],
            capture_output=True, check=True,
        ).stdout  # fmt: skip
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(
            f"git cannot list the files of {repo}: make the kit from a git checkout ({exc})"
        ) from exc
    names = sorted(
        {name for name in listed.decode("utf-8").split("\0") if name and (repo / name).is_file()}
    )
    missing = [name for name in REQUIRED if name not in names]
    if missing:
        raise SystemExit(f"the kit would lack {', '.join(missing)}: the build needs them")
    return names


def root_command(repo: Path = REPO) -> str:
    """The kit's top ``Build-Installer.cmd``: ``packaging\\windows\\Build-Installer.cmd``, pointed at that folder."""
    text = (repo / "packaging" / "windows" / "Build-Installer.cmd").read_text(encoding="ascii")
    here = '"%~dp0build-installer.ps1"'
    if text.count(here) != 1:
        raise SystemExit(f"packaging/windows/Build-Installer.cmd does not run {here} once")
    return text.replace(here, '"%~dp0packaging\\windows\\build-installer.ps1"')


def readme(version: str) -> str:
    title = f"Sportstrack {version} - the Windows installer's build kit"
    return README.format(version=version, underline="=" * len(title))


def crlf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def source_date(repo: Path = REPO) -> int:
    """``SOURCE_DATE_EPOCH`` (the reproducible-builds convention), else the last commit's time, else now."""
    if os.environ.get("SOURCE_DATE_EPOCH", "").strip().isdigit():
        return int(os.environ["SOURCE_DATE_EPOCH"])
    reply = subprocess.run(
        ["git", "-C", str(repo), "log", "-1", "--format=%ct"],
        capture_output=True,
        text=True,
        check=False,
    )
    stamp = reply.stdout.strip()
    return int(stamp) if reply.returncode == 0 and stamp.isdigit() else int(time.time())


def kit_entries(repo: Path = REPO) -> dict[str, bytes]:
    """The kit's files by their name in the zip (under one folder named after the version)."""
    version = project_version(repo)
    top = f"Sportstrack-{version}-windows-installer-kit"
    entries = {
        f"{top}/Build-Installer.cmd": crlf(root_command(repo).encode("ascii")),
        f"{top}/README.txt": crlf(readme(version).encode("ascii")),
    }
    for name in kit_files(repo):
        if f"{top}/{name}" in entries:
            raise SystemExit(f"{name} would replace the kit's own file of that name")
        data = (repo / name).read_bytes()
        entries[f"{top}/{name}"] = crlf(data) if name.lower().endswith(CRLF) else data
    return entries


def make_kit(out_dir: Path, repo: Path = REPO) -> Path:
    """Write the kit's zip into ``out_dir`` and return its path."""
    entries = kit_entries(repo)
    top = next(iter(entries)).split("/")[0]
    date = time.gmtime(max(source_date(repo), ZIP_EPOCH))[:6]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{top}.zip"
    part = path.with_name(path.name + ".part")
    with zipfile.ZipFile(part, "w") as zf:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16  # a plain file, readable by everyone
            zf.writestr(info, entries[name], compresslevel=9)
    part.replace(path)
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=str(REPO / "dist"), help="where the .zip goes (default: dist)")
    path = make_kit(Path(p.parse_args(argv).out))
    with zipfile.ZipFile(path) as zf:
        count = len(zf.infolist())
    print(f"{path}: {count} files, {path.stat().st_size / 2**20:.1f} MB, SHA-256 {sha256_of(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

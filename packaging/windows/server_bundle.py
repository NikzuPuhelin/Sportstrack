"""The Windows Server bundle: ``Sportstrack-Server-<version>-x64.zip`` - the installer (.msi), the one-click server
installer (``Install-SportstrackServer.cmd`` / ``.ps1``) and a README, under one folder.  Copied to a server and
extracted, a double-click on ``Install-SportstrackServer.cmd`` makes Sportstrack that server's backend.

``build_msi.py`` writes it next to the .msi; ``python packaging/windows/server_bundle.py MSI`` makes one from an .msi
built before.  The scripts get Windows line endings and every entry the date of the .msi, so the same .msi gives
the same zip.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ("Install-SportstrackServer.cmd", "Install-SportstrackServer.ps1")
ZIP_EPOCH = 315532800  # 1980-01-01, where zip dates start

README = """\
Sportstrack {version} for Windows Server
{underline}

This folder makes Sportstrack this server's backend: the tracking engine, the web interface and the API, as a
Windows service that the other computers on the network open in a browser.

Install
-------
1. Copy this folder (or the .zip, then: right-click, Properties, tick "Unblock", OK, Extract All) to the server.
2. Double-click Install-SportstrackServer.cmd and allow it administrator rights.
3. Wait a few minutes, then open one of the links it prints from another computer. The link carries the
   access token, which signs the browser in: keep it private.

What it does, in one run: checks the server (64-bit Windows Server 2016 or newer), installs
Sportstrack-{version}-x64.msi with every feature (the program with its own Python, packages and model
files; the sportstrack command; the background service, account LocalService, started at boot and
restarted when it fails), sets the service up for the network (C:\\ProgramData\\Sportstrack\\sportstrack.env:
every address, port 8765, this server's names), opens the port in Windows Firewall for the service's
program only, restarts the service, waits until it is ready, runs the readiness checks, and prints the links.

Unattended (an administrator PowerShell, or PowerShell remoting)
----------------------------------------------------------------
  powershell -NoProfile -ExecutionPolicy Bypass -File Install-SportstrackServer.ps1 -Yes [options]

  -Port 8765                         the port
  -Listen 127.0.0.1                  this server only (behind a reverse proxy) instead of every network
  -AllowHost replay.example.com      more names browsers use (DNS aliases, a proxy's public name)
  -SessionsDir D:\\Sportstrack\\sessions keep the sessions on another disk
  -Autostart                         track by itself on every camera and stream that is connected
  -FirewallProfile Domain,Private    the firewall profiles the port is opened for (Any: all)
  -RemoteAddress LocalSubnet         who may connect (default Any; addresses and ranges work too)
  -NoFirewall                        leave Windows Firewall alone (a Group Policy manages it)
  -InstallFolder D:\\Apps\\Sportstrack  where the program goes on a first install

Update: run Install-SportstrackServer.cmd from a newer bundle - settings, access token and sessions stay.
Remove: Install-SportstrackServer.cmd -Uninstall  (add -RemoveData to delete C:\\ProgramData\\Sportstrack too)

Good to know
------------
* The link again:   sportstrack token --url --env-file "C:\\ProgramData\\Sportstrack\\sportstrack.env"
* Settings:         C:\\ProgramData\\Sportstrack\\sportstrack.env  (change one, then: Restart-Service Sportstrack)
* Log:              C:\\ProgramData\\Sportstrack\\logs\\sportstrack.log
* The backend speaks plain HTTP. On a network you do not trust, or from the internet, put a reverse proxy
  with HTTPS in front of it (-Listen 127.0.0.1 -AllowHost its-public-name).
* Tracking runs on the CPU (the installer has PyTorch for the CPU).
* The installer contains Ultralytics YOLO (AGPL-3.0); THIRD-PARTY-NOTICES.txt in the program folder lists
  every component and its licence.
* Guide: https://github.com/NikzuPuhelin/Sportstrack/blob/main/docs/windows.md#windows-server
"""


def readme(version: str) -> str:
    title = f"Sportstrack {version} for Windows Server"
    return README.format(version=version, underline="=" * len(title))


def crlf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def version_of(msi: Path) -> str:
    match = re.fullmatch(r"Sportstrack-(.+)-x64\.msi", msi.name)
    if not match:
        raise SystemExit(f"{msi.name} is not named Sportstrack-<version>-x64.msi")
    return match.group(1)


def bundle(msi: Path, out_dir: Path | None = None, scripts_dir: Path = HERE) -> Path:
    """Write ``Sportstrack-Server-<version>-x64.zip`` (next to ``msi`` unless ``out_dir``) and return its path."""
    msi = Path(msi)
    if not msi.is_file():
        raise SystemExit(f"no installer at {msi}")
    version = version_of(msi)
    top = f"Sportstrack-Server-{version}-x64"
    out_dir = Path(out_dir) if out_dir is not None else msi.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    date = time.gmtime(max(int(msi.stat().st_mtime), ZIP_EPOCH))[:6]
    texts = {name: crlf((scripts_dir / name).read_bytes()) for name in SCRIPTS}
    texts["README.txt"] = crlf(readme(version).encode("ascii"))
    path = out_dir / f"{top}.zip"
    part = path.with_name(path.name + ".part")
    with zipfile.ZipFile(part, "w") as zf:
        for name in sorted(texts):
            info = zipfile.ZipInfo(f"{top}/{name}", date)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, texts[name], compresslevel=9)
        info = zipfile.ZipInfo(f"{top}/{msi.name}", date)
        info.compress_type = zipfile.ZIP_STORED  # (an .msi is compressed already)
        info.external_attr = 0o100644 << 16
        with msi.open("rb") as src, zf.open(info, "w", force_zip64=True) as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    part.replace(path)
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("msi", help="the built installer, dist\\Sportstrack-<version>-x64.msi")
    p.add_argument("--out", help="where the .zip goes (default: next to the .msi)")
    args = p.parse_args(argv)
    path = bundle(Path(args.msi), Path(args.out) if args.out else None)
    print(f"{path} ({path.stat().st_size / 2**20:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

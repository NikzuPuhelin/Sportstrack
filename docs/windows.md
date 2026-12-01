# Sportstrack on Windows

Sportstrack runs natively on 64-bit Windows 10 (1809) and Windows 11. The **Windows installer**
(`Sportstrack-<version>-x64.msi`) contains everything: the program, its own Python, every package it needs (PyTorch for
the CPU, OpenCV, Ultralytics ...), the model files and the Microsoft Visual C++ runtime - nothing else has to be
installed first, and nothing is downloaded while installing.

## Install

Download `Sportstrack-<version>-x64.msi` from the [releases](https://github.com/NikzuPuhelin/Sportstrack/releases) (or,
for a build of `main`, the `Sportstrack-windows-x64-msi` artifact of the latest CI run) and open it. It installs for every
user of the computer, so Windows asks for an administrator. The installed program takes about 1 GB (the installer is
compressed: a few hundred MB).

| Feature | Default | What it is |
|---|---|---|
| **Sportstrack** | always | the program in `C:\Program Files\Sportstrack`, and the Start menu entries *Sportstrack* (the interface in a window of its own), *Sportstrack readiness check* and *Sportstrack third-party licences* |
| **The sportstrack command** | on | `sportstrack` on the PATH of every user, for Command Prompt and PowerShell (open a new window after installing) |
| **Background service** | off | the backend as a Windows service from startup - for network cameras, recording without a window open, and access from other computers ([below](#the-background-service)) |

Then open **Sportstrack** in the Start menu. It starts the program and shows the interface in a window (Microsoft Edge's
app mode - every Windows 10 and 11 has it; Chrome or Brave if Edge is gone); closing the window ends the program unless a
session is running. Opened a second time, or with the service running, it shows the Sportstrack that is already there.

**Updating** is installing the newer `.msi`: it replaces the old version and keeps your settings, sessions and models.
**Removing**: Settings > Apps > Installed apps > Sportstrack > Uninstall. Your sessions and settings stay (see the table
below); delete those folders yourself if you want them gone.

### For administrators: silent installs

```powershell
msiexec /i Sportstrack-0.13.1-x64.msi /qn                                  # the default features
msiexec /i Sportstrack-0.13.1-x64.msi /qn ADDLOCAL=ALL                     # ... and the background service
msiexec /i Sportstrack-0.13.1-x64.msi /qn INSTALLFOLDER="D:\Apps\Sportstrack" /l*v install.log
msiexec /i Sportstrack-0.13.1-x64.msi /qn ADDLOCAL=Service                 # add the service later (REMOVE=Service: take it away)
msiexec /x Sportstrack-0.13.1-x64.msi /qn                                  # remove
```

The features are `Main`, `Path` and `Service`. The package is a standard per-machine MSI with a fixed UpgradeCode, so it
can be deployed with Group Policy, Intune or Configuration Manager like any other.

## Where things are

| | |
|---|---|
| the program | `C:\Program Files\Sportstrack` (`python\` its own Python, `models\` the model files, `bin\sportstrack.cmd` the command, `THIRD-PARTY-NOTICES.txt`) |
| your settings (interface, tracking parameters, saved sources, the access token) | `%APPDATA%\Sportstrack` |
| downloaded model files, logs | `%LOCALAPPDATA%\Sportstrack` (`logs\sportstrack.log`: what the program said when started from the Start menu) |
| cache (replay analysis; can be rebuilt) | `%LOCALAPPDATA%\Sportstrack\Cache` |
| sessions (tracking files, recordings) | `Videos\Sportstrack` (change it in Settings) |
| the background service | `C:\ProgramData\Sportstrack`: `sportstrack.env` (its settings), `config\`, `models\`, `sessions\`, `cache\`, `logs\` |

Every folder can be moved with the same `SPORTSTRACK_*` variables as on Linux ([docs/backend.md](backend.md#configuration)).
Model files you download (`sportstrack models fetch`) go to `%LOCALAPPDATA%\Sportstrack\models` and are used before the
ones the program came with.

## Cameras

USB cameras are found through DirectShow, the way Windows lists them - without being opened, so a camera another program
uses is listed too - and are called `video0`, `video1` ... in the order Windows has them (`sportstrack devices` shows the
list; on the command line `--source 0` or `video0`). Network cameras (`rtsp://`, `http://`) and video files work as on
Linux.

A camera that is listed but cannot be opened is usually in use by another program (a video call), or Windows does not let
desktop programs use cameras: **Settings > Privacy & security > Camera > Let desktop apps access your camera**.

## The background service

The *Background service* feature runs the backend from startup as the Windows service **Sportstrack** (account
LocalService), listening on `127.0.0.1:8765`. Open it in a browser at `http://localhost:8765/`. Its settings are in
`C:\ProgramData\Sportstrack\sportstrack.env` (made with the defaults on the first start, kept when the program is updated);
change a value there and restart the service, in an administrator PowerShell:

```powershell
notepad "$env:ProgramData\Sportstrack\sportstrack.env"
Restart-Service Sportstrack
sportstrack service status                                     # installed, running, starts at boot
sportstrack health --env-file "$env:ProgramData\Sportstrack\sportstrack.env" --ready
Get-Content "$env:ProgramData\Sportstrack\logs\sportstrack.log" -Tail 50 -Wait
```

* **From other computers**: set `SPORTSTRACK_HOST=0.0.0.0`, allow the port in Windows Firewall
  (`New-NetFirewallRule -DisplayName Sportstrack -Direction Inbound -Protocol TCP -LocalPort 8765 -Action Allow`), restart
  the service, and open the link `sportstrack token --url --env-file "$env:ProgramData\Sportstrack\sportstrack.env"`
  prints (it carries the access token).
* **Stopping it** finishes a running session properly first (its tracking files get their end records), as on Linux.
  Windows restarts the service if it fails (twice, then it stays stopped - `Get-EventLog`/the log above say why).
* The service's folder is readable by administrators and the service only - the access token is kept there.
* USB cameras from a service: Windows' camera privacy setting applies to services too; network cameras need nothing.

The service is a copy of the program's own `python.exe` (`sportstrack-service.exe`) that speaks Windows' service protocol
itself - no service wrapper, no .NET. `sportstrack service install` is the installer's job on Windows (the feature above).

## NVIDIA GPUs

The installer contains PyTorch for the CPU: tracking works on every computer, and an NVIDIA GPU is not used. PyTorch with
CUDA is several GB - too big for an installer of this kind. For GPU acceleration (faster tracking, AI video generation on
this machine) install Sportstrack with pip into a Python of your own instead:

```powershell
py -3.13 -m venv $env:USERPROFILE\sportstrack-gpu
& $env:USERPROFILE\sportstrack-gpu\Scripts\Activate.ps1
pip install "sportstrack[models,gpu] @ git+https://github.com/NikzuPuhelin/Sportstrack"
sportstrack gpu --install           # the PyTorch build with kernels for this GPU and driver
```

[docs/gpu.md](gpu.md) has the details.

## Building the installer yourself

**With a double-click.** On 64-bit Windows 10 (1809 or later) or 11, run `packaging\windows\Build-Installer.cmd` (in the
build kit: `Build-Installer.cmd` at its top). It checks what the build needs and offers to install what is missing with
winget - Python 3.13 (64-bit, python.org's), the .NET 8 SDK, the Visual C++ Redistributable - puts WiX Toolset 5.0.2 and
its extensions into the build folder (not into your own tools) and builds `dist\Sportstrack-<version>-x64.msi`. Options:
`-NoModels`, `-Yes` (install what is missing without asking), `-Test` (then install the new installer, check it, add the
service and remove everything again; as administrator). From a long folder with Windows' long paths off, the build
works in `C:\sportstrack-build`: the packages' deepest files lie some 160 characters below the work folder, and Windows
stops at 260.

**The build kit.** `python packaging/windows/make_kit.py` packs every file the build needs - the program's sources and
metadata, the installer's sources, art and scripts, this guide - into `dist/Sportstrack-<version>-windows-installer-kit.zip`
(under 1 MB), with `Build-Installer.cmd` and a `README.txt` at its top: everything a Windows computer without a checkout
needs. The build downloads the packages and the model files itself. The same sources make the same zip (its entries are
dated from `SOURCE_DATE_EPOCH` or the last commit).

**By hand**, with:

* [Python 3.13](https://www.python.org/downloads/windows/), 64-bit, from python.org (the installer contains exactly the
  Python that builds it);
* the Visual C++ runtime that goes in: Visual Studio 2022 or its Build Tools with *Desktop development with C++*, or else
  the Visual C++ Redistributable (x64), whose DLLs are then taken from System32;
* a .NET SDK (6 or newer) and WiX Toolset **5.0.2** - that version: the build checks it and asks for its extensions by it:

```powershell
dotnet tool install --global wix --version 5.0.2
wix extension add -g WixToolset.UI.wixext/5.0.2 WixToolset.Util.wixext/5.0.2
python packaging\windows\build_msi.py           # -> dist\Sportstrack-<version>-x64.msi
pwsh packaging\windows\smoke-test.ps1           # install it, use it, add the service, remove it (as administrator)
```

`build_msi.py` assembles the payload in `build\windows\` - the official embeddable Python (its Authenticode signature
checked), Sportstrack and its packages from wheels only, byte-compiled, the C++ runtime next to `python.exe`, the model
files checked against their SHA-256, `THIRD-PARTY-NOTICES.txt` - writes the WiX source for it (`wixgen.py`: one component
per file, identifiers made from the paths, so upgrades recognise the files) and builds `Sportstrack.wxs` with it. Options:
`--no-models`, `--models-from FOLDER`, `--python-sha256 HASH` (pin the Python download), `--vcredist FOLDER`,
`--skip-msi` (the payload only), `--sign`. `--cross --python-version 3.13` assembles the payload on Linux or macOS for a
check (Windows wheels, no Python runtime, no MSI). The installer's icon and pictures come from the program's
`favicon.svg` (`packaging/windows/art/`).

**Signing.** An unsigned installer makes Windows SmartScreen warn ("Windows protected your PC" - *More info* > *Run
anyway*). Signed with a code-signing certificate, it does not (and an EV certificate is trusted at once):
`build_msi.py --sign` signs the `.msi` with `signtool` and the certificate it finds in the machine's store
(`SIGNTOOL` names another `signtool.exe`; `--timestamp-url` another timestamp server). In CI, import the certificate from a
secret before the build.

CI builds the installer on every push to `main`, installs it on a Windows machine, uses it (the packages, a model on the
CPU, `doctor`, a tracking run), adds the service and checks that it answers, removes everything, and keeps the `.msi` as an
artifact; on a version tag (`v0.13.1`) it is attached to the release.

## Licences

The installer shows the licences of what it contains; `THIRD-PARTY-NOTICES.txt` in the program folder has every text.
Note that **Ultralytics YOLO and the YOLOv8 model files are AGPL-3.0**: distributing them - which handing this installer
to others does - comes with the AGPL's conditions (Ultralytics offers an enterprise licence otherwise).

## What was checked, and what was not

**Checked** (on Linux, where this was built): the Windows code paths with stand-ins - the folders, the camera list
(DirectShow enumeration through a stand-in; addresses, OpenCV backends), the browser search, a second start opening the
first, the service's folders and settings, its status from Windows' service manager, the command's guidance; the
installer's build - the WiX source of a real payload (11 743 files: every one a component, unique identifiers within
Windows Installer's limits), each build step on stand-ins, and that the product's source agrees with the program (its
shortcuts and service run commands that exist). The payload itself was assembled with Windows wheels (`--cross`): 50
packages for Python 3.13, PyTorch 2.15 for the CPU. The build kit: unpacked into an empty folder, its sources built the
same wheel as the checkout (every file identical) and assembled the payload with the model files (`--cross`); its
deepest path is 151 characters below the payload folder.

**Not checked here**: anything on Windows itself - the installer was not built (WiX runs on Windows) or installed, the
DirectShow and service code did not run on Windows, no camera was opened through DirectShow, and the one-click build
(`build-installer.ps1`, `Build-Installer.cmd`) was reviewed and its rules tested, but not run. CI does all of that on a
Windows machine (the `windows` and `msi` jobs); until it has passed there, treat the installer as untested.

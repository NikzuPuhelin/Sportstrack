"""Build the Windows installer: ``Sportstrack-<version>-x64.msi``.

Run on 64-bit Windows with the Python the installer is to contain (CI: ``actions/setup-python``) and WiX Toolset
v5 on the PATH::

    dotnet tool install --global wix --version 5.0.2
    wix extension add -g WixToolset.UI.wixext/5.0.2 WixToolset.Util.wixext/5.0.2
    python packaging\\windows\\build_msi.py                 # -> dist\\Sportstrack-<version>-x64.msi

Or double-click ``Build-Installer.cmd`` (``build-installer.ps1``): it installs what is missing - Python, a .NET SDK,
its own WiX Toolset, the Visual C++ runtime - and runs this.  ``make_kit.py`` packs every file the build needs into
one .zip for a Windows computer.

What goes in (the *payload*, assembled under ``build\\windows\\payload``):

* ``python\\`` - the official embeddable Python of exactly the version that runs this script (its Authenticode
  signature checked: Python Software Foundation), with Sportstrack and every package it needs installed from wheels
  (``--only-binary :all:``; PyTorch is the CPU build PyPI has for Windows), byte-compiled for read-only use, the
  Microsoft Visual C++ runtime next to ``python.exe`` (PyTorch and OpenCV need it; app-local deployment as the
  redistributable licence allows), and ``sportstrack-bundle.json``, which tells the program where it is;
* ``models\\`` - the model files, downloaded and checked against their SHA-256 (``sportstrack models fetch``);
* ``bin\\sportstrack.cmd`` - the ``sportstrack`` command (put on the PATH by the installer);
* ``THIRD-PARTY-NOTICES.txt`` - the licence of every component;
* and, beside the payload, ``sportstrack-service.exe`` (a copy of ``python.exe``) for the *Background service*.

``--cross`` assembles the payload on another system for a check - the Windows wheels are resolved and unpacked with
``pip --platform win_amd64``; Python itself, byte-compiling, the C++ runtime and WiX are left out.  Only the
standard library is used here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import server_bundle  # noqa: E402
import wixgen  # noqa: E402

PYTHON_URL = "https://www.python.org/ftp/python/{version}/python-{version}-embed-amd64.zip"
# The WiX Toolset the sources are written for: CI and build-installer.ps1 install this one.
WIX_VERSION = "5.0.2"
EXTRA_PACKAGES = (
    "lap>=0.5.12",
)  # Ultralytics' tracker would pip-install it at run time; a bundle has no pip
PRUNE = (  # what an installed program never needs: headers, CMake files, import libraries, debug symbols
    "torch/include", "torch/share", "**/*.lib", "**/*.pdb",
)  # fmt: skip
ROOTS = {
    "": "INSTALLFOLDER",
    "python": "PYTHONFOLDER",
    "bin": "BINFOLDER",
    "models": "MODELSFOLDER",
}
LAUNCHER = (
    "@echo off\r\n"
    "rem The sportstrack command, installed by the Windows installer: the program's own Python runs it.\r\n"
    '"%~dp0..\\python\\python.exe" -I -X utf8 -m sportstrack %*\r\n'
)
# For --cross only: pip evaluates environment markers for the machine it runs on even with --platform, so on Linux
# it would ask for PyTorch's Linux-only CUDA packages.  This runs pip with the markers of 64-bit Windows.
CROSS_PIP = """\
import runpy, sys
from pip._vendor.packaging import markers
_host = markers.default_environment
def _windows():
    env = _host()
    env.update(os_name="nt", sys_platform="win32", platform_system="Windows", platform_machine="AMD64",
               platform_release="10", platform_version="10.0.26100")
    return env
markers.default_environment = _windows
sys.argv[0] = "pip"
runpy.run_module("pip", run_name="__main__", alter_sys=True)
"""
SITECUSTOMIZE = '''\
"""Written by the Windows installer's build (packaging/windows/build_msi.py): defaults for the bundled program."""

import os

# Ultralytics would pip-install what it misses while running: nothing is installed into Program Files that way.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
'''


def say(message: str) -> None:
    print(message, flush=True)


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    say("  $ " + subprocess.list2cmdline([str(c) for c in cmd]))
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


# ----------------------------------------------------------------------------- the pieces


def project_version(repo: Path = REPO) -> str:
    """The version in ``pyproject.toml``."""
    m = re.search(
        r'^version\s*=\s*"([^"]+)"', (repo / "pyproject.toml").read_text(encoding="utf-8"), re.M
    )
    if not m:
        raise SystemExit("no version in pyproject.toml")
    return m.group(1)


def msi_version(version: str) -> str:
    """Windows Installer's form: three numbers, the first two at most 255 (``0.13.0.dev1`` -> ``0.13.0``)."""
    numbers = [int(n) for n in re.findall(r"\d+", version)[:3]] + [0, 0, 0]
    major, minor, build = numbers[:3]
    if major > 255 or minor > 255 or build > 65535:
        raise SystemExit(f"{version} cannot be a Windows Installer version")
    return f"{major}.{minor}.{build}"


def download(url: str, dest: Path, sha256: str | None = None, attempts: int = 4) -> Path:
    """``url`` into ``dest`` (kept between builds), checked against ``sha256`` when given."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, attempts + 1):
            try:
                say(f"  downloading {url}")
                with (
                    urllib.request.urlopen(url, timeout=60) as reply,
                    open(dest.with_suffix(".part"), "wb") as fh,
                ):
                    shutil.copyfileobj(reply, fh)
                dest.with_suffix(".part").replace(dest)
                break
            except OSError as exc:
                if attempt == attempts:
                    raise SystemExit(f"cannot download {url}: {exc}") from exc
                time.sleep(2**attempt)
    digest = sha256_of(dest)
    if sha256 and digest.lower() != sha256.lower():
        dest.unlink()
        raise SystemExit(f"{dest.name}: SHA-256 is {digest}, expected {sha256}")
    say(f"  {dest.name}: SHA-256 {digest}" + (" (as pinned)" if sha256 else ""))
    return dest


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def check_signature(path: Path, signer: str = "Python Software Foundation") -> None:
    """The file's Authenticode signature must be valid and ``signer``'s (Windows only)."""
    script = (
        "$s = Get-AuthenticodeSignature -LiteralPath $env:ST_FILE; "
        "'{0}|{1}' -f $s.Status, $s.SignerCertificate.Subject"
    )
    reply = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        env={**os.environ, "ST_FILE": str(path)}, capture_output=True, text=True, check=False,
    )  # fmt: skip
    status, _, subject = reply.stdout.strip().partition("|")
    if status != "Valid" or signer not in subject:
        raise SystemExit(
            f"{path.name}: the signature is {status or 'missing'} ({subject or reply.stderr.strip()})"
        )
    say(f"  {path.name}: signed by {signer}")


def embedded_python(version: str, work: Path, target: Path, sha256: str | None) -> None:
    """The official embeddable Python ``version`` into ``target``, with ``site-packages`` and ``site`` turned on."""
    archive = download(
        PYTHON_URL.format(version=version),
        work / "cache" / f"python-{version}-embed-amd64.zip",
        sha256,
    )
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    tag = "".join(version.split(".")[:2])
    if sys.platform == "win32":
        for name in ("python.exe", "pythonw.exe", f"python{tag}.dll"):
            check_signature(target / name)
    configure_paths(target, tag)


def configure_paths(python_dir: Path, tag: str) -> None:
    """The embeddable Python looks only where its ``._pth`` file says: add ``Lib\\site-packages`` and ``site``
    (which runs ``sitecustomize`` and the ``.pth`` files of the packages)."""
    pth = python_dir / f"python{tag}._pth"
    pth.write_text(  # (newline="": the line endings are written as they are, on Windows too)
        f"python{tag}.zip\r\n.\r\nLib\\site-packages\r\nimport site\r\n",
        encoding="utf-8",
        newline="",
    )


def pip_platform_args(python_version: str, cross: bool) -> list[str]:
    if not cross:
        return []
    tag = "".join(python_version.split(".")[:2])
    return [
        "--platform",
        "win_amd64",
        "--implementation",
        "cp",
        "--python-version",
        tag,
        "--abi",
        f"cp{tag}",
    ]


def install_packages(wheel: Path, site_packages: Path, python_version: str, cross: bool) -> None:
    """Sportstrack with the detection stack, from wheels only, into ``site_packages``."""
    pip = [sys.executable, "-c", CROSS_PIP] if cross else [sys.executable, "-m", "pip"]
    common = [
        *pip, "--disable-pip-version-check", "install", "--target", site_packages,
        "--only-binary", ":all:", "--no-compile", "--no-warn-script-location", "--upgrade",
        *pip_platform_args(python_version, cross),
    ]  # fmt: skip
    run([*common, f"{wheel}[models]", *EXTRA_PACKAGES])
    # Ultralytics asks for the full OpenCV next to our headless one; both write cv2\: keep the headless build only
    found = installed_distributions(site_packages)
    if "opencv-python" in found and "opencv-python-headless" in found:
        run(
            [
                *common,
                "--no-deps",
                "--force-reinstall",
                f"opencv-python-headless=={found['opencv-python-headless']}",
            ]
        )
        for meta in site_packages.glob("opencv_python-*.dist-info"):
            shutil.rmtree(meta)
    shutil.rmtree(
        site_packages / "bin", ignore_errors=True
    )  # console scripts that point at this machine's Python


def installed_distributions(site_packages: Path) -> dict[str, str]:
    """``{name: version}`` of the distributions in ``site_packages`` (from their ``METADATA``)."""
    found = {}
    for meta in site_packages.glob("*.dist-info/METADATA"):
        fields = _metadata(meta)
        if "Name" in fields:
            found[canonical(fields["Name"])] = fields.get("Version", "?")
    return found


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _metadata(path: Path) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            break  # the headers end at the first empty line; the description follows
        key, sep, value = line.partition(":")
        if not sep or key.startswith((" ", "\t")):
            continue  # a continuation line
        if key == "Classifier":
            if value.strip().startswith("License ::"):
                fields.setdefault("License-Classifier", value.strip())
            continue
        fields.setdefault(key, value.strip())
    return fields


def prune(site_packages: Path) -> int:
    """Remove what an installed program never needs (:data:`PRUNE`); returns the bytes saved."""
    saved = 0
    for pattern in PRUNE:
        for path in list(site_packages.glob(pattern)):
            if path.is_dir():
                saved += sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                shutil.rmtree(path)
            elif path.is_file():
                saved += path.stat().st_size
                path.unlink()
    return saved


def find_vc_redist() -> Path | None:
    """The newest Visual C++ redistributable folder of the Visual Studio on this machine (``...\\x64``)."""
    vswhere = (
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    if not vswhere.is_file():
        return None
    reply = subprocess.run(
        [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    root = reply.stdout.strip()
    return newest_redist(Path(root, "VC", "Redist", "MSVC")) if root else None


def newest_redist(msvc: Path) -> Path | None:
    """The ``x64`` folder of the newest redistributable version under ``msvc`` that has the C++ runtime (folders
    named like versions first: Visual Studio keeps others there too, such as ``v143``)."""
    candidates = [
        x64 for x64 in msvc.glob("*/x64") if any(x64.glob("Microsoft.VC14*.CRT/msvcp140.dll"))
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda x64: (
            re.fullmatch(r"\d+(\.\d+)+", x64.parent.name) is not None,
            [int(n) for n in re.findall(r"\d+", x64.parent.name)],
        ),
    )


# The runtime's DLLs as the Visual C++ Redistributable installs them into System32 (the same files as Visual Studio's
# redistributable folder): taken from there when Visual Studio is not on the build machine.
SYSTEM_VC_RUNTIME = (
    "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll",
    "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll", "vcomp140.dll",
)  # fmt: skip


def system_vc_runtime() -> Path | None:
    """System32, when the Visual C++ Redistributable (x64) is installed there."""
    system32 = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
    return system32 if (system32 / "msvcp140.dll").is_file() else None


def copy_system_vc_runtime(system32: Path, python_dir: Path) -> list[str]:
    """The runtime's DLLs from System32 next to ``python.exe``."""
    copied = []
    for name in SYSTEM_VC_RUNTIME:
        if (system32 / name).is_file():
            shutil.copy2(system32 / name, python_dir / name)
            copied.append(name)
    if "msvcp140.dll" not in copied:
        raise SystemExit(
            f"no msvcp140.dll in {system32}: install the Visual C++ Redistributable (x64)"
        )
    return copied


def copy_vc_runtime(redist: Path, python_dir: Path) -> list[str]:
    """The C++ runtime's DLLs (CRT, OpenMP) next to ``python.exe``: found there first by every DLL that needs them."""
    copied = []
    for folder in sorted(redist.glob("Microsoft.VC14*.CRT")) + sorted(
        redist.glob("Microsoft.VC14*.OpenMP*")
    ):
        for dll in sorted(folder.glob("*.dll")):
            shutil.copy2(dll, python_dir / dll.name)
            copied.append(dll.name)
    if not any(name.lower() == "msvcp140.dll" for name in copied):
        raise SystemExit(f"no msvcp140.dll under {redist}: not a Visual C++ redistributable folder")
    return copied


def fetch_models(models_dir: Path, source: str | None) -> list[str]:
    """The default model files into ``models_dir``, checked against their SHA-256."""
    sys.path.insert(0, str(REPO / "src"))
    from sportstrack.backend import weights

    names = list(weights.DEFAULTS)
    for name in names:
        weights.fetch(name, models_dir, source=source)
    return names


def write_bundle(payload: Path, python_dir: Path, version: str, python_version: str) -> None:
    """The launcher, the marker the program finds itself by, and ``sitecustomize``."""
    (payload / "bin").mkdir(parents=True, exist_ok=True)
    (payload / "bin" / "sportstrack.cmd").write_text(LAUNCHER, encoding="ascii", newline="")
    marker = {
        "kind": "windows-msi",
        "version": version,
        "python": python_version,
        "models": "../models",
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (python_dir / "sportstrack-bundle.json").write_text(
        json.dumps(marker, indent=2) + "\n", encoding="utf-8"
    )
    (python_dir / "Lib" / "site-packages" / "sitecustomize.py").write_text(
        SITECUSTOMIZE, encoding="utf-8"
    )


def write_notices(payload: Path, site_packages: Path, python_dir: Path) -> int:
    """``THIRD-PARTY-NOTICES.txt``: every bundled distribution with its licence and the texts it ships."""
    parts = [
        "Third-party software in this installation of Sportstrack",
        "=" * 58,
        "",
        "Python - Python Software Foundation License (the text follows the packages).",
        "Microsoft Visual C++ runtime (msvcp140.dll and its companions, next to python.exe) - redistributed under",
        "  the Microsoft Software License Terms for Visual Studio (redistributable code).",
        "The model files in models\\ (YOLOv8, Ultralytics) - AGPL-3.0; Ultralytics offers an enterprise licence for",
        "  uses the AGPL does not allow (https://www.ultralytics.com/license).",
        "",
    ]
    count = 0
    for info in sorted(site_packages.glob("*.dist-info"), key=lambda p: p.name.lower()):
        meta = info / "METADATA"
        if not meta.is_file():
            continue
        fields = _metadata(meta)
        licence = (
            fields.get("License-Expression")
            or ((fields.get("License") or "").splitlines() or [""])[0][:120]
            or fields.get("License-Classifier", "").split("::")[-1].strip()
            or "see the licence text"
        )
        parts += [
            "-" * 78,
            f"{fields.get('Name', info.name)} {fields.get('Version', '')} - {licence}",
            "",
        ]
        texts = sorted((info / "licenses").rglob("*")) if (info / "licenses").is_dir() else []
        texts += sorted(
            p
            for p in info.iterdir()
            if re.match(r"(LICEN[CS]E|COPYING|NOTICE|AUTHORS)", p.name, re.I)
        )
        for text in texts:
            if text.is_file():
                parts += [
                    f"[{text.name}]",
                    text.read_text(encoding="utf-8", errors="replace").strip(),
                    "",
                ]
        count += 1
    python_licence = python_dir / "LICENSE.txt"
    if python_licence.is_file():
        parts += [
            "-" * 78,
            "Python",
            "",
            python_licence.read_text(encoding="utf-8", errors="replace").strip(),
            "",
        ]
    (payload / "THIRD-PARTY-NOTICES.txt").write_text(
        "\r\n".join(parts) + "\r\n", encoding="utf-8", newline=""
    )
    return count


def compile_bytecode(site_packages: Path) -> None:
    """Byte-compile with this Python (the bundled version): ``unchecked-hash`` .pyc files are used as they are, as
    suits a folder nobody may write to (no timestamps compared, nothing rewritten)."""
    run(
        [
            sys.executable,
            "-m",
            "compileall",
            "-q",
            "-j",
            "0",
            "--invalidation-mode",
            "unchecked-hash",
            site_packages,
        ]
    )


def build_wheel(work: Path) -> Path:
    wheels = work / "wheel"
    shutil.rmtree(wheels, ignore_errors=True)
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "--disable-pip-version-check",
            "wheel",
            "--no-deps",
            "--wheel-dir",
            wheels,
            REPO,
        ]
    )
    (wheel,) = wheels.glob("sportstrack-*.whl")
    return wheel


WIX_INSTALL = (
    f"dotnet tool install --global wix --version {WIX_VERSION} && "
    f"wix extension add -g WixToolset.UI.wixext/{WIX_VERSION} WixToolset.Util.wixext/{WIX_VERSION}"
)


def find_wix() -> str:
    """The ``wix`` on the PATH, which must be WiX Toolset ``WIX_VERSION`` (another major version reads these sources
    differently, and WiX 6 also asks for its maintenance-fee EULA)."""
    wix = shutil.which("wix")
    if not wix:
        raise SystemExit(f"WiX Toolset is not on the PATH: {WIX_INSTALL}")
    reply = subprocess.run([wix, "--version"], capture_output=True, text=True, check=False)
    found = reply.stdout.strip()
    if found.split("+")[0] != WIX_VERSION:
        raise SystemExit(
            f"WiX Toolset {WIX_VERSION} is needed, the PATH has {found or wix}: {WIX_INSTALL} "
            "(or run packaging\\windows\\build-installer.ps1, which keeps its own copy)"
        )
    return wix


def wix_build(work: Path, payload: Path, service: Path, out: Path, version: str) -> None:
    wix = find_wix()
    out.parent.mkdir(parents=True, exist_ok=True)
    # the extensions by version: without one, wix takes the newest in its cache, even one of another WiX
    run([
        wix, "build", "-arch", "x64",
        "-ext", f"WixToolset.UI.wixext/{WIX_VERSION}", "-ext", f"WixToolset.Util.wixext/{WIX_VERSION}",
        "-d", f"Version={msi_version(version)}", "-d", f"DisplayVersion={version}",
        "-d", f"PayloadDir={payload}", "-d", f"ServiceDir={service}", "-d", f"AssetsDir={HERE}",
        "-d", f"StaticDir={REPO / 'src' / 'sportstrack' / 'gui' / 'static'}",
        "-o", out, HERE / "Sportstrack.wxs", work / "Payload.wxs",
    ])  # fmt: skip


def sign(path: Path, timestamp_url: str) -> None:
    """Authenticode-sign ``path`` with the certificate ``signtool /a`` picks (the build machine's)."""
    tool = os.environ.get("SIGNTOOL") or shutil.which("signtool")
    if not tool:
        raise SystemExit("signtool is not on the PATH (Windows SDK); set SIGNTOOL to its path")
    run([tool, "sign", "/fd", "SHA256", "/tr", timestamp_url, "/td", "SHA256", "/a", path])


# ----------------------------------------------------------------------------- the build


def build(args: argparse.Namespace) -> Path | None:
    version = args.version or project_version()
    python_version = args.python_version or platform.python_version()
    if not args.cross and (
        sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64")
    ):
        raise SystemExit("build on 64-bit Windows (or check a payload elsewhere with --cross)")
    if not args.cross and sys.implementation.name != "cpython":
        raise SystemExit("build with CPython: the installer contains the Python that builds it")
    if not args.cross and sys.maxsize <= 2**32:
        raise SystemExit("build with 64-bit Python: its packages go into a 64-bit installer")
    work = Path(args.work).resolve()
    payload, service = work / "payload", work / "service"
    shutil.rmtree(payload, ignore_errors=True)
    shutil.rmtree(service, ignore_errors=True)
    python_dir = payload / "python"
    site_packages = python_dir / "Lib" / "site-packages"
    site_packages.mkdir(parents=True)
    say(
        f"Sportstrack {version} for Windows x64, Python {python_version}{' (cross check)' if args.cross else ''}"
    )

    say("1. Python")
    if args.cross:
        say("  (cross check: the embeddable Python is left out)")
    else:
        embedded_python(python_version, work, python_dir, args.python_sha256)

    say("2. Sportstrack and its packages")
    install_packages(build_wheel(work), site_packages, python_version, args.cross)
    saved = prune(site_packages)
    say(
        f"  {len(installed_distributions(site_packages))} distributions; {saved / 2**20:.0f} MB of build-only files left out"
    )

    say("3. The Visual C++ runtime")
    if args.cross or args.no_vcredist:
        say("  left out")
    else:
        redist = Path(args.vcredist) if args.vcredist else find_vc_redist()
        if redist is not None:
            say(f"  {', '.join(copy_vc_runtime(redist, python_dir))} (from {redist})")
        elif (system32 := system_vc_runtime()) is not None:
            copied = copy_system_vc_runtime(system32, python_dir)
            say(f"  {', '.join(copied)} (the Visual C++ Redistributable installed in {system32})")
        else:
            raise SystemExit(
                "no Visual C++ runtime to bundle: install the Visual C++ Redistributable (x64) or Visual Studio Build "
                "Tools, give --vcredist, or leave it out with --no-vcredist"
            )

    say("4. Model files")
    if args.no_models:
        say("  left out (sportstrack models fetch gets them on the first run)")
    else:
        say(f"  {', '.join(fetch_models(payload / 'models', args.models_from))}")

    say("5. The command, the marker, the notices")
    write_bundle(payload, python_dir, version, python_version)
    say(
        f"  THIRD-PARTY-NOTICES.txt: {write_notices(payload, site_packages, python_dir)} distributions"
    )
    if not args.cross:
        compile_bytecode(site_packages)
        service.mkdir(parents=True)
        shutil.copy2(python_dir / "python.exe", service / "sportstrack-service.exe")

    say("6. The installer's sources")
    harvested = wixgen.harvest(payload, ROOTS)
    (work / "Payload.wxs").write_text(harvested.source, encoding="utf-8")
    say(
        f"  {harvested.files} files in {harvested.folders} folders, {harvested.bytes / 2**20:.0f} MB"
    )
    if args.cross or args.skip_msi:
        say(f"payload ready: {payload}")
        return None

    say("7. The MSI")
    out = Path(args.out).resolve() / f"Sportstrack-{version}-x64.msi"
    wix_build(work, payload, service, out, version)
    if args.sign:
        sign(out, args.timestamp_url)
    say(f"built {out} ({out.stat().st_size / 2**20:.0f} MB, SHA-256 {sha256_of(out)})")

    say("8. The Windows Server bundle")
    server = server_bundle.bundle(out)
    say(f"  {server} (the .msi and the one-click server installer: Install-SportstrackServer.cmd)")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--version", help="the product version (default: pyproject.toml's)")
    p.add_argument(
        "--python-version",
        help="the Python to bundle (default: the one running this; --cross: give it)",
    )
    p.add_argument("--python-sha256", help="pin the embeddable Python's SHA-256")
    p.add_argument(
        "--work", default=str(REPO / "build" / "windows"), help="where the payload is assembled"
    )
    p.add_argument("--out", default=str(REPO / "dist"), help="where the .msi goes")
    p.add_argument(
        "--vcredist",
        help="the Visual C++ redistributable folder (...\\VC\\Redist\\MSVC\\<version>\\x64)",
    )
    p.add_argument(
        "--no-vcredist",
        action="store_true",
        help="leave the C++ runtime out (it must be installed)",
    )
    p.add_argument("--no-models", action="store_true", help="leave the model files out")
    p.add_argument("--models-from", help="take the model files from this folder or mirror")
    p.add_argument(
        "--skip-msi", action="store_true", help="assemble the payload and the sources only"
    )
    p.add_argument(
        "--cross", action="store_true", help="assemble a payload for a check on another system"
    )
    p.add_argument(
        "--sign",
        action="store_true",
        help="Authenticode-sign the .msi (signtool, the machine's certificate)",
    )
    p.add_argument("--timestamp-url", default="http://timestamp.digicert.com")
    args = p.parse_args(argv)
    if args.cross and not args.python_version:
        p.error("--cross needs --python-version (e.g. 3.13)")
    return args


def main(argv: list[str] | None = None) -> int:
    with tempfile.TemporaryDirectory():
        build(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

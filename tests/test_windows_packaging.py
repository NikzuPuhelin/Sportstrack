"""The Windows installer's build: the payload's WiX source, the build's steps on stand-ins, and that the product's
source agrees with the build, the program and its command line.  (The MSI itself is built and installed in CI on
Windows: see .github/workflows/ci.yml.)"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = ROOT / "packaging" / "windows"
sys.path.insert(0, str(WINDOWS))

import build_msi  # noqa: E402
import make_kit  # noqa: E402
import server_bundle  # noqa: E402
import wixgen  # noqa: E402

NS = {"w": "http://wixtoolset.org/schemas/v4/wxs"}


def payload_tree(base: Path) -> Path:
    """A small payload: the folders the product defines, nested packages, an empty folder, a top-level file."""
    files = {
        "python/python.exe": b"MZ",
        "python/python313._pth": b"python313.zip\r\n",
        "python/Lib/site-packages/sportstrack/__init__.py": b"__version__ = '1'\n",
        "python/Lib/site-packages/sportstrack/gui/static/index.html": b"<html>",
        "python/Lib/site-packages/numpy/core/_multiarray.pyd": b"\0" * 64,
        "bin/sportstrack.cmd": b"@echo off\r\n",
        "models/yolov8s.pt": b"weights",
        "THIRD-PARTY-NOTICES.txt": b"licences",
    }
    for rel, data in files.items():
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_bytes(data)
    (base / "python" / "Lib" / "empty").mkdir()
    return base


# ------------------------------------------------------------------------------- the payload as WiX source


def test_every_file_is_a_component_of_its_own_in_a_mirrored_folder(tmp_path):
    payload = payload_tree(tmp_path / "payload")
    result = wixgen.harvest(payload, build_msi.ROOTS)
    assert (result.files, result.bytes) == (8, 2 + 15 + 18 + 6 + 64 + 11 + 7 + 8)
    root = ET.fromstring(result.source)
    components = root.findall(".//w:ComponentGroup[@Id='PayloadFiles']/w:Component", NS)
    sources = sorted(c.find("w:File", NS).get("Source") for c in components)
    assert sources == sorted(
        "$(var.PayloadDir)\\" + rel.replace("/", "\\")
        for rel in (
            "python/python.exe", "python/python313._pth", "python/Lib/site-packages/sportstrack/__init__.py",
            "python/Lib/site-packages/sportstrack/gui/static/index.html",
            "python/Lib/site-packages/numpy/core/_multiarray.pyd", "bin/sportstrack.cmd", "models/yolov8s.pt",
            "THIRD-PARTY-NOTICES.txt",
        )
    )  # fmt: skip
    assert all(
        c.find("w:File", NS).get("KeyPath") == "yes" and c.get("Guid") == "*" for c in components
    )
    # every component's folder exists: one the product defines, or one defined here
    defined = {d.get("Id") for d in root.iter(f"{{{NS['w']}}}Directory")} | set(
        build_msi.ROOTS.values()
    )
    assert {c.get("Directory") for c in components} <= defined
    refs = {r.get("Id") for r in root.findall(".//w:DirectoryRef", NS)}
    assert refs == {"PYTHONFOLDER"}  # (only python\ has folders below it here)
    names = [d.get("Name") for d in root.iter(f"{{{NS['w']}}}Directory")]
    assert "empty" not in names and {
        "Lib",
        "site-packages",
        "sportstrack",
        "gui",
        "static",
        "numpy",
        "core",
    } <= set(names)
    by_source = {
        c.find("w:File", NS).get("Source").rsplit("\\", 1)[-1]: c.get("Directory")
        for c in components
    }
    assert by_source["python.exe"] == "PYTHONFOLDER" and by_source["sportstrack.cmd"] == "BINFOLDER"
    assert (
        by_source["THIRD-PARTY-NOTICES.txt"] == "INSTALLFOLDER"
        and by_source["yolov8s.pt"] == "MODELSFOLDER"
    )


def test_the_same_payload_always_gives_the_same_source_and_identifiers(tmp_path):
    payload = payload_tree(tmp_path / "payload")
    first, second = (
        wixgen.harvest(payload, build_msi.ROOTS),
        wixgen.harvest(payload, build_msi.ROOTS),
    )
    assert first.source == second.source
    ids = re.findall(r'Id="([^"]+)"', first.source)
    generated = [i for i in ids if i[:2] in ("d_", "c_", "f_")]
    assert len(generated) == len(set(generated)) and all(len(i) <= 72 for i in ids)
    assert all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", i) for i in ids)
    # Windows does not tell Python\X from python\x: neither do the identifiers (an upgrade finds the same files)
    assert wixgen.identifier("f", "Python\\Lib\\X.py") == wixgen.identifier("f", "python/lib/x.py")


def test_files_can_be_left_out_and_the_roots_are_required(tmp_path):
    payload = payload_tree(tmp_path / "payload")
    result = wixgen.harvest(
        payload,
        build_msi.ROOTS,
        exclude=lambda rel: rel.startswith("python/Lib/site-packages/numpy"),
    )
    assert "_multiarray.pyd" not in result.source and 'Name="numpy"' not in result.source
    with pytest.raises(ValueError, match="installation folder"):
        wixgen.harvest(payload, {"python": "PYTHONFOLDER"})


# ------------------------------------------------------------------------------- the build's steps


def test_versions_become_windows_installer_versions():
    assert build_msi.msi_version("0.13.0") == "0.13.0"
    assert build_msi.msi_version("1.2.3.dev4") == "1.2.3"
    assert build_msi.msi_version("2") == "2.0.0"
    with pytest.raises(SystemExit):
        build_msi.msi_version("300.0.0")
    assert build_msi.project_version() == re.search(
        r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M
    ).group(1)


def test_the_embeddable_python_is_told_where_the_packages_are(tmp_path):
    build_msi.configure_paths(tmp_path, "313")
    text = (tmp_path / "python313._pth").read_bytes().decode()
    assert text == "python313.zip\r\n.\r\nLib\\site-packages\r\nimport site\r\n"
    assert build_msi.pip_platform_args("3.13.9", cross=False) == []
    assert build_msi.pip_platform_args("3.13", cross=True) == [
        "--platform", "win_amd64", "--implementation", "cp", "--python-version", "313", "--abi", "cp313",
    ]  # fmt: skip


def dist_info(site: Path, name: str, version: str, licence: str | None = None, files=()) -> Path:
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    head = f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n"
    if licence:
        head += f"License-Expression: {licence}\n"
    head += "Classifier: License :: OSI Approved :: MIT License\n\nThe long description: License: not a header\n"
    (info / "METADATA").write_text(head)
    for rel, text in files:
        (info / rel).parent.mkdir(parents=True, exist_ok=True)
        (info / rel).write_text(text)
    return info


def test_installed_distributions_are_read_from_their_metadata(tmp_path):
    site = tmp_path / "site"
    dist_info(site, "opencv-python-headless", "5.1.0.95", "Apache-2.0")
    dist_info(site, "PyYAML", "6.0.4")
    assert build_msi.installed_distributions(site) == {
        "opencv-python-headless": "5.1.0.95",
        "pyyaml": "6.0.4",
    }


def test_what_an_installed_program_never_needs_is_left_out(tmp_path):
    site = tmp_path / "site"
    for rel in ("torch/include/a.h", "torch/share/cmake/x.cmake", "torch/lib/dnnl.lib", "torch/lib/torch_cpu.dll",
                "cv2/cv2.pdb", "cv2/cv2.pyd"):  # fmt: skip
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_bytes(b"x" * 10)
    assert build_msi.prune(site) == 40
    left = sorted(
        str(p.relative_to(site)).replace("\\", "/") for p in site.rglob("*") if p.is_file()
    )
    assert left == ["cv2/cv2.pyd", "torch/lib/torch_cpu.dll"]


def test_the_command_the_marker_and_the_defaults_of_the_bundle(tmp_path):
    payload = tmp_path / "payload"
    python = payload / "python"
    (python / "Lib" / "site-packages").mkdir(parents=True)
    build_msi.write_bundle(payload, python, "0.13.0", "3.13.9")
    launcher = (payload / "bin" / "sportstrack.cmd").read_bytes()
    assert (
        launcher.count(b"\r\n") == 3
        and b'"%~dp0..\\python\\python.exe" -I -X utf8 -m sportstrack %*' in launcher
    )
    marker = json.loads((python / "sportstrack-bundle.json").read_text())
    assert (
        marker["kind"] == "windows-msi"
        and marker["models"] == "../models"
        and marker["python"] == "3.13.9"
    )
    custom = (python / "Lib" / "site-packages" / "sitecustomize.py").read_text()
    assert 'os.environ.setdefault("YOLO_AUTOINSTALL", "false")' in custom
    compile(custom, "sitecustomize.py", "exec")
    # the program finds its own models through the marker
    from sportstrack import system

    assert system.bundle_path("models", python) == (payload / "models").resolve()


def test_the_notices_name_every_component_with_its_licence_text(tmp_path):
    payload, python = tmp_path / "payload", tmp_path / "payload" / "python"
    site = python / "Lib" / "site-packages"
    dist_info(
        site, "numpy", "2.5.5", "BSD-3-Clause", files=[("licenses/LICENSE.txt", "Copyright NumPy")]
    )
    dist_info(site, "sahi", "0.11.0", files=[("LICENSE", "MIT text")])
    (python / "LICENSE.txt").write_text("PSF LICENSE AGREEMENT")
    assert build_msi.write_notices(payload, site, python) == 2
    text = (payload / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    assert "numpy 2.5.5 - BSD-3-Clause" in text and "Copyright NumPy" in text
    assert "sahi 0.11.0 - MIT License" in text and "MIT text" in text  # (from the classifier)
    assert "PSF LICENSE AGREEMENT" in text and "AGPL-3.0" in text and "Visual C++" in text


def test_the_cpp_runtime_goes_next_to_python(tmp_path):
    redist = tmp_path / "x64"
    for rel in ("Microsoft.VC143.CRT/msvcp140.dll", "Microsoft.VC143.CRT/vcruntime140_1.dll",
                "Microsoft.VC143.OpenMP/vcomp140.dll", "Microsoft.VC143.OpenMP.LLVM/libomp140.x86_64.dll"):  # fmt: skip
        (redist / rel).parent.mkdir(parents=True, exist_ok=True)
        (redist / rel).write_bytes(b"MZ")
    python = tmp_path / "python"
    python.mkdir()
    copied = build_msi.copy_vc_runtime(redist, python)
    assert sorted(copied) == [
        "libomp140.x86_64.dll",
        "msvcp140.dll",
        "vcomp140.dll",
        "vcruntime140_1.dll",
    ]
    assert all((python / name).is_file() for name in copied)
    with pytest.raises(SystemExit, match="msvcp140"):
        build_msi.copy_vc_runtime(tmp_path / "python", tmp_path / "nowhere")


def test_without_visual_studio_the_cpp_runtime_comes_from_system32(tmp_path, monkeypatch):
    system32 = tmp_path / "Windows" / "System32"
    system32.mkdir(parents=True)
    monkeypatch.setenv("SYSTEMROOT", str(tmp_path / "Windows"))
    assert build_msi.system_vc_runtime() is None  # (no Redistributable installed)
    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "kernel32.dll"):
        (system32 / name).write_bytes(b"MZ")
    python = tmp_path / "python"
    python.mkdir()
    with pytest.raises(SystemExit, match="msvcp140"):
        build_msi.copy_system_vc_runtime(system32, python)
    (system32 / "msvcp140.dll").write_bytes(b"MZ")
    assert build_msi.system_vc_runtime() == system32
    assert build_msi.copy_system_vc_runtime(system32, python) == [
        "msvcp140.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
    ]
    assert not (python / "kernel32.dll").exists()  # only the runtime's own DLLs


def test_the_newest_redistributable_version_with_the_runtime_is_chosen(tmp_path):
    msvc = tmp_path / "MSVC"
    assert build_msi.newest_redist(msvc) is None
    for version in (
        "14.38.33130",
        "14.40.33807",
        "v143",
    ):  # ("v143": more digits, but not a version)
        crt = msvc / version / "x64" / "Microsoft.VC143.CRT"
        crt.mkdir(parents=True)
        (crt / "msvcp140.dll").write_bytes(b"MZ")
    (msvc / "14.50.1" / "x64" / "Microsoft.VC143.OpenMP").mkdir(
        parents=True
    )  # (no C++ runtime in it)
    assert build_msi.newest_redist(msvc) == msvc / "14.40.33807" / "x64"
    for version in ("14.38.33130", "14.40.33807"):
        shutil.rmtree(msvc / version)
    assert build_msi.newest_redist(msvc) == msvc / "v143" / "x64"  # (rather than nothing)


def test_the_build_takes_wix_of_the_version_its_sources_are_written_for(monkeypatch, tmp_path):
    monkeypatch.setattr(build_msi.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="not on the PATH"):
        build_msi.find_wix()
    monkeypatch.setattr(build_msi.shutil, "which", lambda name: "C:/tools/wix.exe")
    for found in ("6.0.1+3bb7d1b", "5.0.20", ""):
        monkeypatch.setattr(
            build_msi.subprocess,
            "run",
            lambda cmd, found=found, **kw: subprocess.CompletedProcess(cmd, 0, found + "\n", ""),
        )
        with pytest.raises(
            SystemExit, match=re.escape(f"WiX Toolset {build_msi.WIX_VERSION} is needed")
        ):
            build_msi.find_wix()
    monkeypatch.setattr(
        build_msi.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, f"{build_msi.WIX_VERSION}+aa65968c\n", ""
        ),
    )
    assert build_msi.find_wix() == "C:/tools/wix.exe"
    # the extensions are named with that version too: wix would take the newest in its cache, even another WiX's
    commands = []
    monkeypatch.setattr(build_msi, "run", lambda cmd, **kw: commands.append([str(c) for c in cmd]))
    build_msi.wix_build(
        tmp_path, tmp_path / "payload", tmp_path / "service", tmp_path / "out" / "x.msi", "0.13.0"
    )
    (command,) = commands
    extensions = [command[i + 1] for i, arg in enumerate(command) if arg == "-ext"]
    assert extensions == [
        f"WixToolset.{name}.wixext/{build_msi.WIX_VERSION}" for name in ("UI", "Util")
    ]


def test_the_wix_version_is_the_same_in_the_build_the_kit_and_ci():
    script = (WINDOWS / "build-installer.ps1").read_text()
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert re.search(r'^\$WixVersion = "([^"]+)"', script, re.M).group(1) == build_msi.WIX_VERSION
    assert set(re.findall(r"wix(?:ext)?(?: --version |/)(\d+\.\d+\.\d+)", ci)) == {
        build_msi.WIX_VERSION
    }


def test_a_32_bit_python_cannot_build_the_installer(monkeypatch):
    monkeypatch.setattr(build_msi.sys, "platform", "win32")
    monkeypatch.setattr(build_msi.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(build_msi.sys, "maxsize", 2**31 - 1)
    with pytest.raises(SystemExit, match="64-bit Python"):
        build_msi.build(build_msi.parse_args(["--no-models"]))


def test_a_cross_check_needs_to_be_told_the_python():
    with pytest.raises(SystemExit):
        build_msi.parse_args(["--cross"])
    args = build_msi.parse_args(["--cross", "--python-version", "3.13", "--no-models"])
    assert args.cross and args.no_models and args.python_version == "3.13"


# ------------------------------------------------------------------------------- the product's source


@pytest.fixture(scope="module")
def product():
    return ET.parse(WINDOWS / "Sportstrack.wxs").getroot()


def test_the_product_source_defines_what_the_payload_refers_to(product):
    package = product.find("w:Package", NS)
    assert str(uuid.UUID(package.get("UpgradeCode"))).upper() == package.get("UpgradeCode")
    assert package.get("Scope") == "perMachine" and package.get("Version") == "$(var.Version)"
    defined = {d.get("Id") for d in product.iter(f"{{{NS['w']}}}Directory")}
    assert set(build_msi.ROOTS.values()) <= defined
    assert product.find(".//w:ComponentGroupRef[@Id='PayloadFiles']", NS) is not None
    # every hand-written component has a GUID of its own, and every feature's components exist
    components = {c.get("Id"): c for c in product.iter(f"{{{NS['w']}}}Component")}
    guids = [c.get("Guid") for c in components.values()]
    assert len(set(guids)) == len(guids) and all(uuid.UUID(g) for g in guids)
    assert {r.get("Id") for r in product.iter(f"{{{NS['w']}}}ComponentRef")} == set(components)
    service = product.find(".//w:Feature[@Id='Service']", NS)
    assert int(service.get("Level")) > 1  # (only when chosen)


def test_the_variables_and_assets_the_product_uses_exist(product):
    text = (WINDOWS / "Sportstrack.wxs").read_text()
    used = set(re.findall(r"\$\(var\.(\w+)\)", text)) | {
        "PayloadDir"
    }  # (PayloadDir: the generated source)
    passed = set(re.findall(r'"-d", f"(\w+)=', (WINDOWS / "build_msi.py").read_text()))
    assert (
        used
        == passed
        == {"Version", "DisplayVersion", "PayloadDir", "ServiceDir", "AssetsDir", "StaticDir"}
    )
    assert "bindpath" not in text
    for name in ("license.rtf", "banner.bmp", "dialog.bmp"):
        assert (WINDOWS / name).is_file(), name
    assert (ROOT / "src/sportstrack/gui/static/sportstrack.ico").is_file()
    assert (WINDOWS / "license.rtf").read_text().startswith("{\\rtf1")
    Image = pytest.importorskip("PIL.Image")  # (not in the plain test install)

    assert Image.open(WINDOWS / "banner.bmp").size == (493, 58)
    assert Image.open(WINDOWS / "dialog.bmp").size == (493, 312)
    assert sorted(Image.open(ROOT / "src/sportstrack/gui/static/sportstrack.ico").info["sizes"])[
        -1
    ] == (256, 256)


def test_the_shortcuts_and_the_service_run_commands_that_exist(product):
    from sportstrack import cli

    parser = cli.build_parser()
    commands = [
        s.get("Arguments") for s in product.iter(f"{{{NS['w']}}}Shortcut") if s.get("Arguments")
    ]
    commands.append(product.find(".//w:ServiceInstall", NS).get("Arguments"))
    for line in commands:
        if line.startswith("-I -X utf8 -m sportstrack "):
            parser.parse_args(line.removeprefix("-I -X utf8 -m sportstrack ").split())
    assert any("gui --app --quit-when-closed" in c for c in commands)
    assert product.find(".//w:ServiceInstall", NS).get("Arguments").endswith("service run")
    assert product.find(".//w:ServiceInstall", NS).get("Account") == "NT AUTHORITY\\LocalService"
    launcher = build_msi.LAUNCHER
    assert "-I -X utf8 -m sportstrack %*" in launcher


# ------------------------------------------------------------------------------- the build kit and its scripts

SCRIPTS = sorted(WINDOWS.glob("*.ps1")) + sorted(WINDOWS.glob("*.cmd"))


def test_the_windows_scripts_are_what_windows_powershell_and_cmd_read_correctly():
    assert {p.name for p in SCRIPTS} >= {
        "build-installer.ps1",
        "smoke-test.ps1",
        "Build-Installer.cmd",
    }
    for script in SCRIPTS:
        # Windows PowerShell 5.1 reads a script without a byte-order mark in the ANSI code page: ASCII only
        text = script.read_bytes().decode("ascii")
        if (
            script.suffix == ".cmd"
        ):  # cmd.exe misreads labels and blocks of a file with bare LF line endings
            assert "\n" not in text.replace("\r\n", ""), f"{script.name}: CRLF line endings"
            continue
        # "...$name: ..." does not parse ($name: reads as a drive or scope): it needs $($name) or ${name}
        for string in re.findall(r'"(?:[^"`]|`.)*"', text):
            bad = re.findall(r"\$(?!(?:env|script|global|local|private|using):)\w+:", string)
            assert not bad, f"{script.name}: {bad} in {string}"


def test_the_one_click_build_passes_only_options_the_build_has():
    script = (WINDOWS / "build-installer.ps1").read_text()
    assert re.search(r"param\(\[switch\] \$NoModels, \[switch\] \$Test, \[switch\] \$Yes\)", script)
    options = re.findall(r'"(--[a-z-]+)"', script)
    assert options == ["--work", "--no-models"]
    args = build_msi.parse_args(["--work", "C:/sportstrack-build", "--no-models"])
    assert args.work == "C:/sportstrack-build" and args.no_models
    command = (WINDOWS / "Build-Installer.cmd").read_text()
    assert '-File "%~dp0build-installer.ps1" %*' in command and "exit /b %code%" in command


def git_checkout():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("the kit is made from a git checkout")


def test_the_kit_holds_what_the_build_reads_under_one_folder(tmp_path):
    git_checkout()
    path = make_kit.make_kit(tmp_path)
    version = build_msi.project_version()
    top = f"Sportstrack-{version}-windows-installer-kit"
    assert path == tmp_path / f"{top}.zip"
    with zipfile.ZipFile(path) as zf:
        assert zf.testzip() is None
        files = {info.filename.removeprefix(top + "/"): zf.read(info) for info in zf.infolist()}
        assert all(info.filename.startswith(top + "/") for info in zf.infolist())
    assert set(make_kit.REQUIRED) <= set(files)
    tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "src", "packaging/windows"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert {name for name in tracked if (ROOT / name).is_file()} <= set(files)
    assert not [
        name
        for name in files
        if name.startswith(("tests/", ".github/", "configs/")) or name == "Dockerfile"
    ]
    for name, data in files.items():
        if name.endswith((".cmd", ".ps1")) or name == "README.txt":
            assert b"\n" not in data.replace(b"\r\n", b""), f"{name}: Windows line endings"
            data.decode("ascii")
        elif (ROOT / name).is_file():
            assert data == (ROOT / name).read_bytes(), (
                name
            )  # everything else exactly as checked out
    top_command = files["Build-Installer.cmd"].decode()
    assert '-File "%~dp0packaging\\windows\\build-installer.ps1" %*' in top_command
    readme = files["README.txt"].decode()
    assert f"Sportstrack-{version}-x64.msi" in readme
    assert all(option in readme for option in ("-NoModels", "-Yes", "-Test", "Unblock"))


def test_the_same_sources_give_the_same_kit(tmp_path, monkeypatch):
    git_checkout()
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1767225600")  # 2026-01-01
    first = make_kit.make_kit(tmp_path / "first").read_bytes()
    second = make_kit.make_kit(tmp_path / "second").read_bytes()
    assert first == second
    with zipfile.ZipFile(
        tmp_path / "first" / f"Sportstrack-{build_msi.project_version()}-windows-installer-kit.zip"
    ) as zf:
        names = [info.filename for info in zf.infolist()]
        assert names == sorted(names)
        assert {info.date_time for info in zf.infolist()} == {time.gmtime(1767225600)[:6]}


def test_a_kit_without_what_the_build_needs_is_not_made(tmp_path, monkeypatch):
    git_checkout()
    monkeypatch.setattr(make_kit, "INCLUDE", ("pyproject.toml", "README.md", "src"))
    with pytest.raises(SystemExit, match=re.escape("packaging/windows/build_msi.py")):
        make_kit.make_kit(tmp_path)
    assert not list(tmp_path.iterdir())


# ------------------------------------------------------------------------------- the Windows Server installer

SERVER = WINDOWS / "Install-SportstrackServer.ps1"


def server_script() -> str:
    return SERVER.read_text(encoding="ascii")


def ps_value(script: str, name: str) -> str:
    """The string a top-level ``$Name = "..."`` line of the script gives."""
    return re.search(rf'^\${name} = "([^"]*)"', script, re.M).group(1)


def test_the_server_bundle_holds_the_installer_the_one_click_scripts_and_a_readme(tmp_path):
    msi = tmp_path / "dist" / "Sportstrack-0.14.0-x64.msi"
    msi.parent.mkdir()
    msi.write_bytes(b"MSI-" * 5000)
    os.utime(msi, (1767225600, 1767225600))
    path = server_bundle.bundle(msi)
    assert path == tmp_path / "dist" / "Sportstrack-Server-0.14.0-x64.zip"
    top = "Sportstrack-Server-0.14.0-x64"
    with zipfile.ZipFile(path) as zf:
        assert zf.testzip() is None
        assert [i.filename for i in zf.infolist()] == [
            f"{top}/Install-SportstrackServer.cmd",
            f"{top}/Install-SportstrackServer.ps1",
            f"{top}/README.txt",
            f"{top}/Sportstrack-0.14.0-x64.msi",
        ]
        assert zf.getinfo(f"{top}/Sportstrack-0.14.0-x64.msi").compress_type == zipfile.ZIP_STORED
        assert zf.read(f"{top}/Sportstrack-0.14.0-x64.msi") == msi.read_bytes()
        texts = {
            i.filename.rsplit("/", 1)[1]: zf.read(i)
            for i in zf.infolist()
            if not i.filename.endswith(".msi")
        }
        assert {i.date_time for i in zf.infolist()} == {time.gmtime(1767225600)[:6]}
    for name, data in texts.items():
        assert b"\n" not in data.replace(b"\r\n", b""), f"{name}: Windows line endings"
        data.decode("ascii")
    readme = texts["README.txt"].decode()
    for needed in (
        "Sportstrack-0.14.0-x64.msi",
        "Install-SportstrackServer.cmd",
        "-Uninstall",
        "Unblock",
        "-Yes",
    ):
        assert needed in readme, needed
    # every option the README shows is one the script has
    params = set(re.findall(r"\[(?:switch|string|string\[\]|int)\] \$(\w+)", server_script()))
    shown = set(re.findall(r"^  -(\w+) ", readme, re.M))
    assert shown and shown <= params, shown - params
    # the same installer gives the same bundle; a misnamed or missing one gives none
    again = server_bundle.bundle(msi, tmp_path / "again")
    assert again.read_bytes() == path.read_bytes()
    misnamed = tmp_path / "installer.msi"
    misnamed.write_bytes(b"MSI")
    with pytest.raises(SystemExit, match=re.escape("Sportstrack-<version>-x64.msi")):
        server_bundle.bundle(misnamed, tmp_path)
    with pytest.raises(SystemExit, match="no installer"):
        server_bundle.bundle(tmp_path / "Sportstrack-1.0.0-x64.msi")


def test_the_build_ends_with_the_server_bundle():
    source = (WINDOWS / "build_msi.py").read_text()
    build = source[source.index("def build(") : source.index("def parse_args(")]
    assert build.index("wix_build(") < build.index("server_bundle.bundle(out)")
    assert "Sportstrack-Server-*.zip" in (ROOT / ".github" / "workflows" / "ci.yml").read_text()


def test_the_server_installer_names_the_services_and_the_programs_things_as_they_are(product):
    from sportstrack.backend import paths, service, winservice

    script = server_script()
    assert ps_value(script, "ServiceName") == service.WINDOWS_SERVICE
    assert ps_value(script, "ProductName") == product.find("w:Package", NS).get("Name")
    # the service's program: the .msi puts it in the python folder of the installation
    exe = product.find(".//w:File[@Id='ServiceExeFile']", NS)
    folder = product.find(".//w:Directory[@Id='PYTHONFOLDER']", NS).get("Name")
    assert ps_value(script, "ServiceExe") == f"{folder}\\{exe.get('Name')}"
    assert product.find(".//w:ServiceInstall", NS).get("Account") == "NT AUTHORITY\\LocalService"
    assert (
        ps_value(script, "LocalService") == "*S-1-5-19"
    )  # (LocalService's SID: "LS" in the folder's SDDL)
    # the settings file, and the token the service keeps beside it
    env = {"ProgramData": "C:\\ProgramData"}
    assert (
        service.windows_settings_file(env)
        == Path("C:\\ProgramData") / "Sportstrack" / "sportstrack.env"
    )
    assert 'Join-Path $env:ProgramData "Sportstrack"' in script and '"sportstrack.env"' in script
    folders = dict(env)
    home = winservice.service_folders(folders)
    assert home == Path("C:\\ProgramData") / "Sportstrack"
    assert Path(folders["SPORTSTRACK_CONFIG_DIR"]) == home / "config"
    assert paths.token_file({"SPORTSTRACK_CONFIG_DIR": "c"}) == Path("c") / "token"
    assert '"config\\token"' in script
    assert re.search(r"\[int\] \$Port = (\d+)", script).group(1) == str(
        paths.BackendSettings().port
    )
    assert (
        "ADDLOCAL=ALL" in script
        and product.find(".//w:Directory[@Id='INSTALLFOLDER']", NS) is not None
    )


def test_the_server_installer_runs_commands_the_program_has():
    from sportstrack import cli
    from sportstrack.backend import doctor

    script = server_script()
    checks = re.findall(r'"(\w+)"', re.search(r"^\$Checks = @\((.*)\)$", script, re.M).group(1))
    assert (
        set(checks) <= set(doctor.CHECKS) and "port" not in checks
    )  # (the running service holds the port)
    parser = cli.build_parser()
    calls = re.findall(r"-m sportstrack ([^\r\n]+)", script)
    assert {c.split()[0] for c in calls} == {"health", "doctor", "token"}
    for call in calls:
        args = (
            call.replace("2>$null", "")
            .replace("$ReadyWait", "180")
            .replace("$SettingsFile", "x.env")
        )
        args = args.replace("@checkArgs", " ".join(f"--check {c}" for c in checks))
        parser.parse_args(args.split())
    assert '-c "from sportstrack.backend import winservice; winservice.prepare()"' in script
    from sportstrack.backend import winservice

    assert callable(winservice.prepare)


def test_the_server_installer_sets_settings_the_backend_reads_where_the_defaults_show_them():
    from sportstrack.backend import winservice

    keys = set(re.findall(r'Set-Setting \$lines "(SPORTSTRACK_[A-Z_]+)"', server_script()))
    assert keys == {
        "SPORTSTRACK_HOST", "SPORTSTRACK_PORT", "SPORTSTRACK_ALLOW_HOSTS", "SPORTSTRACK_SESSIONS_DIR",
        "SPORTSTRACK_AUTOSTART",
    }  # fmt: skip
    documented = set(
        re.findall(r"`(SPORTSTRACK_[A-Z_]+)`", (ROOT / "docs" / "backend.md").read_text())
    )
    assert keys <= documented
    # the service's default settings have each as a line (or a commented-out example) to change in place
    for key in keys:
        assert re.search(rf"^(# )?{key}=", winservice.DEFAULT_SETTINGS, re.M), key


def test_the_server_installers_options_are_documented_and_reach_it_from_a_double_click():
    script = server_script()
    params = re.findall(
        r"\[(?:switch|string|string\[\]|int)\] \$(\w+)",
        script[: script.index("$ErrorActionPreference")],
    )
    helped = re.findall(r"^\.PARAMETER (\w+)$", script, re.M)
    assert params and sorted(params) == sorted(helped)
    command = (WINDOWS / "Install-SportstrackServer.cmd").read_text()
    assert '-File "%~dp0Install-SportstrackServer.ps1" %options%' in command
    assert 'if "%~1"=="" set "options=-Pause"' in command
    assert "-Verb RunAs" in script  # (it asks for administrator rights itself)

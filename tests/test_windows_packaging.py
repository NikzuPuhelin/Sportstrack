"""The Windows installer's build: the payload's WiX source, the build's steps on stand-ins, and that the product's
source agrees with the build, the program and its command line.  (The MSI itself is built and installed in CI on
Windows: see .github/workflows/ci.yml.)"""

import json
import re
import sys
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = ROOT / "packaging" / "windows"
sys.path.insert(0, str(WINDOWS))

import build_msi  # noqa: E402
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

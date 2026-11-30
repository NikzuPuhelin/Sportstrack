"""``sportstrack gpu``: what it prints for machines it is told about."""

import json
from types import SimpleNamespace

import pytest

from sportstrack.cli import main
from sportstrack.gpu import GpuInfo, GpuReport
from sportstrack.gpu import cli as gpu_cli


def machine(*gpus, driver="550.120", cuda=(12, 4), problem=""):
    return GpuReport(list(gpus), driver, cuda, problem, "nvidia-smi")


def gpu(index, name, cc, mem_gb, driver="550.120"):
    return GpuInfo(
        index,
        name,
        f"GPU-{index}",
        int(mem_gb * 1024),
        int(mem_gb * 1000),
        cc,
        "nvidia-smi",
        driver,
    )


def fake_torch(
    version="2.9.0+cu128",
    cuda="12.8",
    available=True,
    archs=("sm_70", "sm_75", "sm_80", "sm_86", "sm_90", "sm_120", "compute_120"),
):
    return SimpleNamespace(
        __version__=version,
        version=SimpleNamespace(cuda=cuda),
        cuda=SimpleNamespace(is_available=lambda: available, get_arch_list=lambda: list(archs)),
    )


@pytest.fixture
def pretend(monkeypatch):
    def go(report, torch):
        monkeypatch.setattr(gpu_cli, "detect_gpus", lambda **kw: report)
        monkeypatch.setattr(gpu_cli, "_torch", lambda: torch)

    return go


def test_a_machine_that_is_ready_says_so_and_exits_with_zero(pretend, capsys):
    pretend(machine(gpu(0, "NVIDIA GeForce RTX 3060", (8, 6), 12)), fake_torch())
    assert main(["gpu"]) == 0
    out = capsys.readouterr().out
    assert "NVIDIA GPUs (driver 550.120, supports CUDA up to 12.4)" in out
    assert (
        "GPU 0  NVIDIA GeForce RTX 3060   12.0 GB (11.7 GB free)   Ampere sm_86   bf16 yes, fp8 maths no, fp16 fast"
        in out
    )
    assert "ok" in out and "has kernels for it" in out
    assert "PyTorch build to install for these GPUs: cu128" in out


def test_the_pascal_cuda_13_trap_is_an_error_with_the_fix(pretend, capsys):
    pretend(
        machine(
            gpu(0, "NVIDIA GeForce GTX 1080 Ti", (6, 1), 11, "580.95"),
            driver="580.95",
            cuda=(13, 0),
        ),
        fake_torch(
            "2.15.0+cu130", "13.0", archs=("sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120")
        ),
    )
    assert main(["gpu"]) == 1
    out = capsys.readouterr().out
    assert (
        "ERROR" in out
        and "no kernel image is available" in out
        and "fix: python -m pip install torch torchvision --index-url" in out
    )
    assert "/whl/cu126" in out and "fp16 slow" in out


def test_no_gpu_is_explained(pretend, capsys):
    pretend(
        machine(
            problem="nvidia-smi not found: no NVIDIA driver is installed (or it is not on the PATH)"
        ),
        None,
    )
    assert main(["gpu"]) == 0
    out = capsys.readouterr().out
    assert (
        out.startswith("No NVIDIA GPU found: nvidia-smi not found")
        and "PyTorch: not installed" in out
        and "/whl/cpu" in out
    )


def test_the_install_command_is_just_the_command(pretend, capsys):
    pretend(
        machine(gpu(0, "NVIDIA GeForce RTX 5090", (12, 0), 32, "570.133"), driver="570.133"), None
    )
    assert main(["gpu", "--install"]) == 0
    assert (
        capsys.readouterr().out.strip()
        == "python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
    )
    assert main(["gpu", "--torch-index"]) == 0
    assert capsys.readouterr().out.strip() == "https://download.pytorch.org/whl/cu128"


def test_no_build_for_these_gpus_is_exit_code_one_on_stderr(pretend, capsys):
    pretend(machine(gpu(0, "Tesla K80", (3, 7), 12, "470.82"), driver="470.82"), None)
    assert main(["gpu", "--install"]) == 1
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err.startswith("error:") and "too old" in cap.err


def test_json_has_everything(pretend, capsys):
    pretend(machine(gpu(0, "NVIDIA GeForce RTX 3060", (8, 6), 12)), fake_torch())
    assert main(["gpu", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert (
        data["report"]["gpus"][0]["sm"] == "sm_86"
        and data["advice"]["build"] == "cu128"
        and data["torch"]["cuda"] == "12.8"
    )
    assert data["findings"][0]["level"] == "ok" and "probe" not in data


def test_one_gpu_can_be_chosen(pretend, capsys):
    two = machine(
        gpu(0, "NVIDIA GeForce RTX 5090", (12, 0), 32, "580.95"),
        gpu(1, "NVIDIA GeForce GTX 1080", (6, 1), 8, "580.95"),
        driver="580.95",
    )
    pretend(two, fake_torch())
    assert main(["gpu", "--install"]) == 1  # no single PyTorch build has kernels for both
    assert "CUDA_VISIBLE_DEVICES" in capsys.readouterr().err
    assert main(["gpu", "--gpu", "0", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert (
        data["advice"]["ok"]
        and data["advice"]["build"] == "cu130"
        and [f["level"] for f in data["findings"]] == ["ok"]
    )
    assert (
        main(["gpu", "--gpu", "1", "--json"]) == 1
    )  # the 1080 has no kernels in the PyTorch that is installed
    data = json.loads(capsys.readouterr().out)
    assert data["advice"]["build"] == "cu126" and data["findings"][0]["level"] == "error"


def test_the_probe_runs_on_the_gpu_and_says_when_it_cannot(pretend, capsys, monkeypatch):
    pretend(machine(gpu(0, "NVIDIA GeForce RTX 3060", (8, 6), 12)), fake_torch(available=False))
    assert main(["gpu", "--probe"]) == 1
    assert "Probe: not run - PyTorch cannot use the GPU" in capsys.readouterr().out
    pretend(machine(gpu(0, "NVIDIA GeForce RTX 3060", (8, 6), 12)), None)
    assert main(["gpu", "--probe"]) == 0  # PyTorch missing is a warning, not an error
    assert "Probe: not run - PyTorch is not installed" in capsys.readouterr().out

    from sportstrack.gpu.probe import Outcome, ProbeResult

    result = ProbeResult(
        "cuda:0",
        "NVIDIA GeForce RTX 3060",
        {"matmul_fp16": Outcome(True), "matmul_bf16": Outcome(False, 0, "RuntimeError: nope")},
        11.5,
        12.0,
        25.5,
    )
    asked = []
    monkeypatch.setattr(
        gpu_cli, "probe_device", lambda torch, device: asked.append(device) or result
    )
    pretend(machine(gpu(0, "NVIDIA GeForce RTX 3060", (8, 6), 12)), fake_torch())
    assert main(["gpu", "--probe"]) == 0
    out = capsys.readouterr().out
    assert (
        asked == ["cuda:0"]
        and "Probe of NVIDIA GeForce RTX 3060: 11.5 of 12.0 GB free, about 25.5 TFLOPS in fp16"
        in out
    )
    assert "failed: matmul_bf16: RuntimeError: nope" in out


def test_a_gpu_hidden_by_cuda_visible_devices_is_marked(pretend, capsys):
    g = gpu(0, "NVIDIA GeForce RTX 3060", (8, 6), 12)
    g.visible = False
    pretend(machine(g), fake_torch())
    main(["gpu"])
    out = capsys.readouterr().out
    assert "[hidden by CUDA_VISIBLE_DEVICES]" in out and "No PyTorch build" not in out

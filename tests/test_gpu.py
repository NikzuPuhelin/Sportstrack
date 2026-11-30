"""NVIDIA GPUs: the inventory, the architecture table, which PyTorch build to install and whether the one that is
installed has kernels for the card.  Machines are described, not needed."""

import subprocess
from types import SimpleNamespace

import pytest

from sportstrack.gpu import (
    GpuInfo,
    GpuReport,
    advise,
    arch_for,
    check_installed,
    detect_gpus,
    guess_cc,
    kernels_for,
)
from sportstrack.gpu.inventory import (
    apply_visible_devices,
    driver_major,
    parse_cuda_version,
    parse_smi_csv,
)
from sportstrack.gpu.torch_build import arch_driver_min, parse_arch_list, pip_command

# ------------------------------------------------------------------------------- what nvidia-smi says

RTX3060 = "0, NVIDIA GeForce RTX 3060, GPU-3b1d5c8a-1111-2222-3333-444455556666, 12288, 11776, 8.6, 550.120\n"
TWO = (
    "0, NVIDIA GeForce RTX 4090, GPU-aaaaaaaa-0000-0000-0000-000000000001, 24564, 24000, 8.9, 570.133.20\n"
    "1, NVIDIA GeForce GTX 1080 Ti, GPU-bbbbbbbb-0000-0000-0000-000000000002, 11264, 11000, 6.1, 570.133.20\n"
)
PLAIN = """\
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.120                Driver Version: 550.120        CUDA Version: 12.4     |
+-----------------------------------------------------------------------------------------+
"""


def completed(out="", err="", code=0):
    return subprocess.CompletedProcess([], code, out, err)


def fake_smi(csv_out, plain=PLAIN, query_error=None):
    """A stand-in for subprocess.run that answers the two nvidia-smi calls."""
    calls = []

    def run(args, **kw):
        calls.append(args)
        if len(args) == 1:
            return completed(plain)
        fields = args[1]
        if query_error and "compute_cap" in fields:
            return completed("", query_error, 2)
        return completed(csv_out)

    run.calls = calls
    return run


def machine(csv_out, **kw):
    return detect_gpus(
        run=fake_smi(csv_out, **kw),
        which=lambda name: "/usr/bin/nvidia-smi",
        environ={},
    )


def test_a_gpu_is_read_from_nvidia_smi_with_its_architecture():
    rep = machine(RTX3060)
    (g,) = rep.gpus
    assert (g.index, g.name, g.cc, g.cc_source) == (
        0,
        "NVIDIA GeForce RTX 3060",
        (8, 6),
        "nvidia-smi",
    )
    assert g.memory_mb == 12288 and g.free_mb == 11776 and round(g.memory_gb, 1) == 12.0
    assert g.arch.name == "Ampere" and g.arch.bf16 and not g.arch.fp8 and g.arch.sm == "sm_86"
    assert rep.driver == "550.120" and rep.cuda_driver == (12, 4) and rep.problem == ""
    assert rep.to_dict()["gpus"][0]["sm"] == "sm_86"


def test_several_gpus_are_listed_with_their_own_generations():
    rep = machine(TWO)
    assert [(g.index, g.arch.name) for g in rep.gpus] == [(0, "Ada Lovelace"), (1, "Pascal")]
    assert rep.gpus[1].arch.fp16 == "slow" and rep.gpus[0].arch.fp8


def test_an_old_driver_that_cannot_report_the_capability_gets_it_from_the_name():
    csv_no_cc = "0, NVIDIA GeForce GTX 1660 SUPER, GPU-cccccccc, 6144, 5900, 440.33\n"
    rep = detect_gpus(
        run=fake_smi(csv_no_cc, query_error='Field "compute_cap" is not a valid field to query.'),
        which=lambda n: "/usr/bin/nvidia-smi",
        environ={},
    )
    (g,) = rep.gpus
    assert g.cc == (7, 5) and g.cc_source == "name" and g.name.endswith("1660 SUPER")


def test_nvidia_smi_values_that_are_not_numbers_are_not_numbers():
    gpus = parse_smi_csv("0, Orin, GPU-x, [N/A], [N/A], 8.7, 540.1\n\n garbage line\n")
    (g,) = gpus
    assert g.memory_mb is None and g.free_mb is None and g.unified_memory and g.cc == (8, 7)


def test_a_gpu_that_shares_the_main_memory_has_that_memory():
    rep = detect_gpus(
        run=fake_smi("0, NVIDIA GB10, GPU-g, [N/A], [N/A], 12.1, 580.95\n"),
        which=lambda n: "/usr/bin/nvidia-smi",
        environ={},
        ram_bytes=128 * 2**30,
    )
    (g,) = rep.gpus
    assert g.unified_memory and g.memory_mb == 128 * 1024 and g.arch.name == "Blackwell"


def test_there_is_a_reason_when_there_is_no_gpu():
    none = detect_gpus(run=fake_smi(""), which=lambda n: None, exists=lambda p: False, environ={})
    assert none.gpus == [] and "nvidia-smi not found" in none.problem

    def broken(args, **kw):
        return completed(
            "", "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", 9
        )

    rep = detect_gpus(run=broken, which=lambda n: "/usr/bin/nvidia-smi", environ={})
    assert rep.gpus == [] and "couldn't communicate with the NVIDIA driver" in rep.problem

    def hangs(args, **kw):
        raise subprocess.TimeoutExpired(args, 20)

    assert (
        "could not be run"
        in detect_gpus(run=hangs, which=lambda n: "/x/nvidia-smi", environ={}).problem
    )


def test_nvidia_smi_is_found_where_wsl_and_windows_keep_it():
    from sportstrack.gpu.inventory import find_smi

    assert (
        find_smi(lambda n: None, lambda p: p == "/usr/lib/wsl/lib/nvidia-smi")
        == "/usr/lib/wsl/lib/nvidia-smi"
    )
    assert find_smi(lambda n: None, lambda p: False) is None
    assert find_smi(lambda n: "/opt/bin/nvidia-smi", lambda p: False) == "/opt/bin/nvidia-smi"


def test_pytorch_lists_the_gpus_when_there_is_no_nvidia_smi():
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda i: SimpleNamespace(
            name="NVIDIA Jetson Orin", major=8, minor=7, total_memory=16 * 2**30
        ),
        mem_get_info=lambda i: (10 * 2**30, 16 * 2**30),
    )
    rep = detect_gpus(
        run=fake_smi(""),
        which=lambda n: None,
        exists=lambda p: False,
        environ={},
        torch_module=SimpleNamespace(cuda=cuda),
    )
    (g,) = rep.gpus
    assert rep.source == "torch" and rep.problem == "" and g.cc == (8, 7) and g.cc_source == "torch"
    assert g.memory_mb == 16 * 1024 and g.free_mb == 10 * 1024


def test_cuda_visible_devices_hides_gpus_the_way_cuda_does():
    def ids(value):
        gpus = parse_smi_csv(TWO)
        apply_visible_devices(gpus, value)
        return [g.index for g in gpus if g.visible]

    assert ids(None) == [0, 1] and ids("") == [] and ids("1") == [1] and ids("1,0") == [0, 1]
    assert ids("GPU-bbbbbbbb-0000-0000-0000-000000000002") == [1] and ids("GPU-aaaaaaaa") == [0]
    assert ids("7") == []
    rep = detect_gpus(
        run=fake_smi(TWO), which=lambda n: "/x", environ={"CUDA_VISIBLE_DEVICES": "0"}
    )
    assert [g.index for g in rep.visible] == [0] and len(rep.gpus) == 2


def test_small_parsers():
    assert parse_cuda_version(PLAIN) == (12, 4) and parse_cuda_version("nothing") is None
    assert (
        driver_major("570.133.20") == 570
        and driver_major(None) is None
        and driver_major("n/a") is None
    )


# ------------------------------------------------------------------------------- generations and names


def test_the_generation_of_a_capability_and_of_one_that_is_newer_than_the_table():
    assert (
        arch_for((8, 6)).name == "Ampere"
        and arch_for((9, 0)).name == "Hopper"
        and arch_for((12, 0)).fp8
    )
    assert (
        arch_for((6, 1)).bf16 is False and arch_for((7, 5)).bf16 is False and arch_for((8, 0)).bf16
    )
    assert (
        arch_for((13, 0)).name == "Blackwell"
    )  # a future card is treated like the newest generation we know
    assert arch_for((8, 8)).name == "Ampere" and arch_for((2, 0)) is None and arch_for(None) is None


@pytest.mark.parametrize(
    "name, cc",
    [
        ("NVIDIA GeForce GTX 1050 Ti", (6, 1)),
        ("NVIDIA GeForce GTX 1650", (7, 5)),
        ("NVIDIA GeForce RTX 2080 Ti", (7, 5)),
        ("NVIDIA GeForce RTX 3090", (8, 6)),
        ("NVIDIA RTX A6000", (8, 6)),
        ("NVIDIA GeForce RTX 4060 Laptop GPU", (8, 9)),
        ("NVIDIA RTX 6000 Ada Generation", (8, 9)),
        ("NVIDIA RTX 5000 Ada Generation", (8, 9)),  # not an RTX 50 series card
        ("NVIDIA GeForce RTX 5090", (12, 0)),
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", (12, 0)),
        ("Tesla T4", (7, 5)),
        ("Tesla V100-SXM2-16GB", (7, 0)),
        ("Tesla P100-PCIE-16GB", (6, 0)),
        ("NVIDIA A100-SXM4-80GB", (8, 0)),
        ("NVIDIA A10G", (8, 6)),
        ("NVIDIA L40S", (8, 9)),
        ("NVIDIA H100 80GB HBM3", (9, 0)),
        ("NVIDIA B200", (10, 0)),
        ("NVIDIA GB10", (12, 1)),
    ],
)
def test_names_that_imply_a_compute_capability(name, cc):
    assert guess_cc(name) == cc


def test_a_name_that_is_not_known_gives_nothing():
    assert guess_cc("Some Future Accelerator X1") is None


# ------------------------------------------------------------------------------- which PyTorch to install


def report(name, cc, driver, mem_gb=12, index=0, system_cuda=None):
    g = GpuInfo(
        index,
        name,
        f"GPU-{index}",
        int(mem_gb * 1024),
        int(mem_gb * 1000),
        cc,
        "nvidia-smi",
        driver,
    )
    return GpuReport([g], driver, system_cuda, "", "nvidia-smi")


@pytest.mark.parametrize(
    "name, cc, driver, build",
    [
        ("RTX 3060", (8, 6), "550.120", "cu128"),  # a CUDA 13 build wants driver 580
        ("RTX 3060", (8, 6), "580.95", "cu130"),
        ("RTX 4090", (8, 9), "535.104", "cu128"),
        ("RTX 4090", (8, 9), "525.60", "cu128"),
        ("H100", (9, 0), "590.44", "cu130"),
        (
            "GTX 1080 Ti",
            (6, 1),
            "535.104",
            "cu126",
        ),  # Pascal: only the CUDA 12.6 build still has its kernels
        ("GTX 1080 Ti", (6, 1), "590.44", "cu126"),
        ("GTX 980", (5, 2), "550.1", "cu126"),
        ("Tesla V100", (7, 0), "580.95", "cu128"),  # Volta: not in the CUDA 13 build
        ("RTX 2060", (7, 5), "580.95", "cu130"),
        ("RTX 5090", (12, 0), "570.133", "cu128"),  # Blackwell: CUDA 12.8 at least, driver 570
        ("RTX 5090", (12, 0), "580.95", "cu130"),
        ("GB10", (12, 1), "580.95", "cu130"),
    ],
)
def test_the_build_to_install_for_a_gpu_and_a_driver(name, cc, driver, build):
    adv = advise(report(name, cc, driver))
    assert adv.ok and adv.tag == build, adv.reasons
    assert (
        adv.pip
        == f"python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/{build}"
    )
    assert adv.index_url == f"https://download.pytorch.org/whl/{build}"


def test_a_driver_that_is_too_old_says_which_to_update_to():
    adv = advise(report("RTX 5090", (12, 0), "560.35"))
    assert not adv.ok and adv.tag is None and "570" in adv.reasons[0] and "update" in adv.reasons[0]
    win = advise(report("RTX 3060", (8, 6), "527.41"), system="Windows")
    assert not win.ok and "528" in win.reasons[0]
    assert advise(report("RTX 3060", (8, 6), "528.02"), system="Windows").tag == "cu128"


def test_a_card_too_old_for_any_current_pytorch_is_said_so():
    adv = advise(report("Tesla K80", (3, 7), "470.82"))
    assert not adv.ok and "too old" in adv.reasons[0] and "sm_37" in adv.reasons[0]


def test_gpus_that_no_single_build_serves_are_told_to_choose():
    both = GpuReport(
        [
            GpuInfo(0, "RTX 5090", None, 32768, 32000, (12, 0), "nvidia-smi", "580.95"),
            GpuInfo(1, "GTX 1080", None, 8192, 8000, (6, 1), "nvidia-smi", "580.95"),
        ],
        "580.95",
    )
    adv = advise(both)
    assert not adv.ok and "CUDA_VISIBLE_DEVICES" in adv.reasons[0]
    both.gpus[1].visible = False  # ... and with the old card out of the way
    assert advise(both).tag == "cu130"


def test_without_a_gpu_the_cpu_build_is_the_advice():
    adv = advise(GpuReport(problem="nvidia-smi not found: no NVIDIA driver is installed"))
    assert (
        adv.ok
        and adv.tag == "cpu"
        and "nvidia-smi not found" in adv.reasons[0]
        and adv.pip.endswith("/whl/cpu")
    )


def test_unknowns_are_warned_about_not_guessed_away():
    g = GpuInfo(0, "Some Future X1", None, 8192, 8000, None, "", None)
    adv = advise(GpuReport([g], None))
    assert adv.ok and adv.tag == "cu130"
    assert any("compute capability is unknown" in w for w in adv.warnings) and any(
        "driver version is unknown" in w for w in adv.warnings
    )
    arm = advise(report("GH200", (9, 0), "580.95"), machine="aarch64")
    assert arm.ok and any("Jetson" in w for w in arm.warnings)


def test_the_driver_each_generation_needs():
    assert (
        arch_driver_min((8, 6)) == 0
        and arch_driver_min((10, 0)) == 570
        and arch_driver_min((12, 0)) == 570
    )
    assert (
        arch_driver_min((12, 1)) == 580
        and arch_driver_min((10, 3)) == 580
        and arch_driver_min((11, 0)) == 580
    )
    assert pip_command("cu126").endswith("/whl/cu126")


# ------------------------------------------------------------------------------- the build that is installed

ARCHS_CU128 = ["sm_70", "sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120"]
ARCHS_CU130 = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120", "compute_120"]


def fake_torch(version="2.9.0+cu128", cuda="12.8", available=True, archs=ARCHS_CU128):
    return SimpleNamespace(
        __version__=version,
        version=SimpleNamespace(cuda=cuda),
        cuda=SimpleNamespace(is_available=lambda: available, get_arch_list=lambda: list(archs)),
    )


def levels(findings):
    return [(f.level, f.topic) for f in findings]


def test_kernels_are_native_when_a_binary_of_the_same_generation_is_not_newer():
    assert (
        kernels_for((8, 9), ["sm_80", "sm_86", "sm_90"]) == "native"
    )  # sm_86 code runs on an Ada card
    assert kernels_for((8, 6), ["sm_89"]) == "none"  # but not the other way round
    assert kernels_for((8, 6), ["sm_89", "compute_80"]) == "ptx"
    assert (
        kernels_for((6, 1), ARCHS_CU130) == "none"
        and kernels_for((12, 0), ["sm_90", "compute_90"]) == "ptx"
    )
    assert parse_arch_list(ARCHS_CU128) == (
        {(7, 0), (7, 5), (8, 0), (8, 6), (9, 0), (10, 0), (12, 0)},
        {(12, 0)},
    )
    assert parse_arch_list(["sm_90a", "weird", "compute_100f"]) == ({(9, 0)}, {(10, 0)})


def test_an_installed_pytorch_that_has_kernels_for_the_card_is_fine():
    f = check_installed(report("RTX 3060", (8, 6), "550.120"), fake_torch())
    assert levels(f) == [("ok", "kernels")] and "has kernels" in f[0].message


def test_a_cuda_13_pytorch_on_a_pascal_card_is_the_trap_this_module_exists_for():
    rep = report("GTX 1080 Ti", (6, 1), "580.95")
    f = check_installed(rep, fake_torch("2.15.0+cu130", "13.0", archs=ARCHS_CU130))
    assert levels(f) == [("error", "kernels")]
    assert "no kernel image is available" in f[0].message and f[0].fix.endswith("/whl/cu126")


def test_a_cpu_only_pytorch_cannot_use_the_gpu():
    f = check_installed(
        report("RTX 3060", (8, 6), "550.120"),
        fake_torch("2.9.0+cpu", cuda=None, available=False, archs=[]),
    )
    assert (
        levels(f) == [("error", "pytorch")] and "CPU-only" in f[0].message and "cu128" in f[0].fix
    )


def test_pytorch_that_cannot_reach_the_gpu_says_why():
    rep = report("RTX 3060", (8, 6), "535.104", system_cuda=(12, 2))
    f = check_installed(rep, fake_torch("2.15.0+cu130", "13.0", available=False, archs=ARCHS_CU130))
    assert levels(f) == [("error", "pytorch")]
    assert (
        "driver supports CUDA 12.2 but this PyTorch is built for CUDA 13.0" in f[0].message
        and "older than this build needs" in f[0].message
    )


def test_ptx_only_support_is_a_warning_and_a_missing_pytorch_is_a_hint():
    f = check_installed(
        report("RTX 5090", (12, 0), "570.133"),
        fake_torch("2.6.0+cu124", "12.4", archs=["sm_80", "sm_90", "compute_90"]),
    )
    assert levels(f) == [("warn", "kernels")] and "compiled at first use" in f[0].message
    none = check_installed(report("RTX 3060", (8, 6), "550.120"), None)
    assert levels(none) == [("warn", "pytorch")] and "pip install torch" in none[0].fix
    quiet = check_installed(
        GpuReport(problem="no driver"), fake_torch("2.9.0+cpu", None, False, [])
    )
    assert levels(quiet) == [("ok", "pytorch")]


# ------------------------------------------------------------------------------- asking the card itself


def test_the_probe_reads_the_tests_it_has_as_what_a_card_can_do():
    from sportstrack.gpu.probe import Outcome, ProbeResult

    ok, bad = Outcome(True, 1.0), Outcome(False, 1.0, "RuntimeError: no kernel image")
    p = ProbeResult(
        "cuda:0",
        tests=dict.fromkeys(
            (
                "matmul_fp16",
                "sdpa_fp16",
                "conv2d_fp16",
                "fp16_matches_fp32",
                "conv3d_fp16",
                "fp8_storage",
            ),
            ok,
        ),
    )
    p.tests.update(dict.fromkeys(("matmul_bf16", "sdpa_bf16", "conv3d_bf16"), bad))
    assert p.fp16 and p.video_fp16 and p.fp8_storage and not p.bf16 and not p.video_bf16
    p.tests["fp16_matches_fp32"] = Outcome(
        False, 1.0, "ValueError: fp16 attention differs from fp32 by 90%"
    )
    assert (
        not p.fp16 and not p.video_fp16
    )  # a card whose fp16 gives other numbers than fp32 does not get fp16
    assert p.to_dict()["tests"]["matmul_bf16"]["message"].startswith("RuntimeError")
    assert not ProbeResult("cuda:0").fp16  # nothing tested, nothing known


def test_the_probe_runs_for_real_when_pytorch_is_there():
    torch = pytest.importorskip("torch")
    from sportstrack.gpu import probe_device

    p = probe_device(torch, "cpu")  # the same tests on the CPU: they are tests of the tests
    assert set(p.tests) >= {
        "matmul_fp32",
        "matmul_fp16",
        "matmul_bf16",
        "sdpa_fp16",
        "conv2d_fp16",
        "conv3d_bf16",
        "fp16_matches_fp32",
        "fp8_storage",
    }
    assert p.tests["matmul_fp32"].ok and p.tests["sdpa_bf16"].ok and p.fp8_storage
    assert p.device == "cpu" and p.free_gb is None


def test_a_test_that_raises_is_a_failed_test_not_a_crash():
    torch = pytest.importorskip("torch")
    from sportstrack.gpu import probe_device

    real = torch.nn.functional.conv3d

    def broken(*a, **k):
        raise RuntimeError("no kernel image is available for execution on the device")

    torch.nn.functional.conv3d = broken
    try:
        p = probe_device(torch, "cpu")
    finally:
        torch.nn.functional.conv3d = real
    assert not p.tests["conv3d_fp16"].ok and "no kernel image" in p.tests["conv3d_fp16"].message
    assert p.tests["matmul_fp32"].ok and not p.video_fp16

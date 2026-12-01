"""``sportstrack aivideo plan | comfy-check | pack --for-gpu | run --engine`` through the main command line."""

import json

import cv2
import pytest

from sportstrack.aivideo.engines import local
from sportstrack.cli import main
from sportstrack.gpu import GpuInfo, GpuReport

from .aivideo_helpers import two_people, write_2d_log, write_footage
from .test_aivideo_comfy import WORKFLOW, FakeComfy


def n_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


@pytest.fixture
def rtx3060(monkeypatch):
    g = GpuInfo(
        0, "NVIDIA GeForce RTX 3060", "GPU-0", 12288, 11500, (8, 6), "nvidia-smi", "550.120"
    )
    monkeypatch.setattr(
        local, "detect_gpus", lambda **kw: GpuReport([g], "550.120", (12, 4), "", "nvidia-smi")
    )
    monkeypatch.setattr(local, "available_ram_gb", lambda: 32.0)


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(
        local,
        "detect_gpus",
        lambda **kw: GpuReport(problem="nvidia-smi not found: no NVIDIA driver is installed"),
    )


@pytest.fixture
def pack(tmp_path):
    specs = two_people()
    log, video = write_2d_log(tmp_path / "t.jsonl", specs), write_footage(tmp_path / "v.mp4", specs)
    from sportstrack.aivideo.pack import PackOptions, build_pack

    build_pack(
        log, tmp_path / "pack",
        PackOptions(model="generic", view="source", sport="football", frames=9, fps=8.0, size=(160, 96), overlap=0, video=video, max_clips=2, controls=("pose", "proxy")),
    )  # fmt: skip
    return tmp_path / "pack"


# ------------------------------------------------------------------------------- plan


def test_plan_for_a_gpu_you_describe(capsys):
    assert main(["aivideo", "plan", "--vram-gb", "11.5", "--cc", "8.6", "--ram-gb", "32"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(
        "a 11.5 GB GPU (compute capability 8.6): 11.5 GB free of 11.5 GB; 32 GB of main memory free"
    )
    assert (
        "animatediff    ok  fp16" in out
        and "wan-vace-1.3b  ok  bf16, all on the GPU, text encoder on the CPU" in out
    )
    # the 14B model's files are loaded into the main memory first: 32 GB are not enough for it, whatever the card
    line = next(x for x in out.splitlines() if x.strip().startswith("wan-vace-14b"))
    assert (
        " no " in line
        and "49 GB of main memory and 32 GB are free" in line
        and "--ram-gb 49" in line
    )
    assert "Chosen by `--family auto`: wan-vace-1.3b" in out and "estimates" in out


def test_plan_gives_the_14b_model_to_a_machine_with_the_memory_for_it(capsys):
    assert main(["aivideo", "plan", "--vram-gb", "23.6", "--cc", "8.9", "--ram-gb", "64"]) == 0
    out = capsys.readouterr().out
    assert "wan-vace-14b   ok" in out


def test_plan_says_what_to_make_the_pack_with_when_the_geometry_does_not_fit(capsys):
    assert (
        main(
            [
                "aivideo",
                "plan",
                "--vram-gb",
                "5.7",
                "--cc",
                "7.5",
                "--ram-gb",
                "16",
                "--frames",
                "81",
                "--size",
                "832x480",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert (
        "wan-vace-1.3b  no" in out
        and "has no bfloat16" in out
        and "this GPU can run: animatediff" in out
    )
    line = next(
        x
        for x in out.splitlines()
        if "sportstrack aivideo pack LOG --out PACK --model animatediff-sd15" in x
    )
    assert (
        "--frames 64 --size" in line
    )  # a profile that takes that many frames: the pack command is one that works
    assert "Chosen by `--family auto`: animatediff" in out


def test_plan_as_json_and_for_one_family(capsys):
    assert (
        main(["aivideo", "plan", "--vram-gb", "24", "--cc", "8.9", "--ram-gb", "64", "--json"]) == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert (
        set(data["plans"]) == {"animatediff", "wan-vace-1.3b", "wan-vace-14b", "ltx-2.5"}
        and data["picked"] == "wan-vace-1.3b"
    )
    assert data["plans"]["wan-vace-14b"]["offload"] == "group" and data["hardware"]["cc"] == [8, 9]
    assert (
        main(
            [
                "aivideo",
                "plan",
                "--family",
                "wan-vace-14b",
                "--vram-gb",
                "8",
                "--cc",
                "8.6",
                "--ram-gb",
                "16",
            ]
        )
        == 1
    )  # nothing fits
    assert "wan-vace-14b   no" in capsys.readouterr().out
    assert (
        main(
            [
                "aivideo",
                "plan",
                "--family",
                "animatediff",
                "--vram-gb",
                "8",
                "--ram-gb",
                "32",  # (the machine's own free memory would make the plan depend on the machine)
                "--offload",
                "sequential",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["plans"]["animatediff"]["offload"] == "sequential"


def test_plan_for_a_pack_uses_its_clips(pack, capsys):
    assert (
        main(["aivideo", "plan", str(pack), "--vram-gb", "11.5", "--cc", "8.6", "--ram-gb", "32"])
        == 0
    )
    out = capsys.readouterr().out
    assert (
        f"Clips of 9 frames at 160x96 (pack {pack})" in out and "Chosen by `--family auto`" in out
    )
    assert main(["aivideo", "plan", str(pack.parent), "--vram-gb", "8"]) == 1  # not a pack
    assert "is not a pack" in capsys.readouterr().err


def test_plan_for_this_machine_needs_a_gpu_or_a_description(no_gpu, capsys):
    assert main(["aivideo", "plan"]) == 1
    err = capsys.readouterr().err
    assert "no NVIDIA GPU to generate on" in err and "give --vram-gb" in err


def test_plan_for_the_gpu_in_this_machine(rtx3060, capsys):
    assert main(["aivideo", "plan"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(
        "NVIDIA GeForce RTX 3060 (compute capability 8.6): 11.2 GB free of 12.0 GB; 32 GB of main memory free"
    )
    assert main(["aivideo", "plan", "--gpu", "3"]) == 1


# ------------------------------------------------------------------------------- pack --for-gpu


def test_a_pack_can_be_made_to_fit_the_gpu(tmp_path, capsys):
    assert (
        main(
            [
                "aivideo",
                "pack",
                str(write_2d_log(tmp_path / "t.jsonl", two_people())),
                "--out",
                str(tmp_path / "p"),
                "--for-gpu",
                "--family",
                "animatediff",
                "--vram-gb",
                "3.6",
                "--cc",
                "6.1",
                "--ram-gb",
                "16",
                "--max-clips",
                "1",
                "--controls",
                "pose",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "a 3.6 GB GPU (compute capability 6.1)" in out and "AnimateDiff + ControlNet" in out
    manifest = json.loads((tmp_path / "p" / "manifest.json").read_text())
    w, h = manifest["output"]["size"]
    assert (
        manifest["model"]["name"] == "animatediff-sd15"
        and manifest["output"]["frames_per_clip"] == 16
        and w < 768
        and w % 8 == 0
        and h % 8 == 0
    )
    assert n_frames(tmp_path / "p" / "clips" / "clip_000" / "pose.mp4") == 16


def test_for_gpu_refuses_what_cannot_be_made(tmp_path, capsys):
    log = str(write_2d_log(tmp_path / "t.jsonl", two_people()))
    assert (
        main(
            [
                "aivideo",
                "pack",
                log,
                "--out",
                str(tmp_path / "a"),
                "--for-gpu",
                "--family",
                "wan-vace-14b",
                "--vram-gb",
                "8",
                "--cc",
                "8.6",
                "--ram-gb",
                "16",
            ]
        )
        == 2
    )
    assert "wan-vace-14b does not fit" in capsys.readouterr().err
    assert (
        main(
            [
                "aivideo",
                "pack",
                log,
                "--out",
                str(tmp_path / "b"),
                "--for-gpu",
                "--vram-gb",
                "2.4",
                "--cc",
                "3.7",
            ]
        )
        == 2
    )
    assert "no video model fits" in capsys.readouterr().err
    assert (
        main(
            [
                "aivideo",
                "pack",
                log,
                "--out",
                str(tmp_path / "c"),
                "--for-gpu",
                "--vram-gb",
                "8",
                "--cc",
                "eight",
            ]
        )
        == 2
    )
    assert "compute capability" in capsys.readouterr().err
    assert not (tmp_path / "a").exists()


# ------------------------------------------------------------------------------- run


def test_run_needs_a_command_or_an_engine_not_both(pack, capsys):
    assert main(["aivideo", "run", str(pack)]) == 2
    assert "give either --cmd" in capsys.readouterr().err
    assert main(["aivideo", "run", str(pack), "--cmd", "gen {out}", "--engine", "local"]) == 2
    assert "--engine local|comfyui" in capsys.readouterr().err


def test_a_dry_run_shows_the_plan_and_loads_nothing(pack, rtx3060, capsys):
    assert (
        main(
            [
                "aivideo",
                "run",
                str(pack),
                "--engine",
                "local",
                "--dry-run",
                "--family",
                "animatediff",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert (
        "AnimateDiff + ControlNet (Stable Diffusion 1.5) with the pose control on NVIDIA GeForce RTX 3060"
        in out
        and "nothing was loaded" in out
    )
    assert not (pack / "generated").exists() or not list((pack / "generated").glob("*.mp4"))
    assert (
        main(
            [
                "aivideo",
                "run",
                str(pack),
                "--engine",
                "comfyui",
                "--dry-run",
                "--workflow",
                "x.json",
            ]
        )
        == 2
    )


def test_the_main_memory_a_run_plans_with_can_be_given(pack, rtx3060, monkeypatch, capsys):
    # 12 GB free: Wan 1.3B cannot even be loaded; with a swap file you may say there is more
    monkeypatch.setattr(local, "available_ram_gb", lambda: 12.0)
    args = [
        "aivideo",
        "run",
        str(pack),
        "--engine",
        "local",
        "--dry-run",
        "--family",
        "wan-vace-1.3b",
    ]
    assert main(args) == 1
    assert "main memory" in capsys.readouterr().err
    assert main([*args, "--ram-gb", "24"]) == 0
    assert "nothing was loaded" in capsys.readouterr().out


def test_a_run_without_a_gpu_says_so(pack, no_gpu, capsys):
    assert main(["aivideo", "run", str(pack), "--engine", "local"]) == 1
    assert "no NVIDIA GPU to generate on" in capsys.readouterr().err


def test_a_user_choice_that_cannot_work_is_an_error_not_a_crash(pack, rtx3060, capsys):
    assert (
        main(["aivideo", "run", str(pack), "--engine", "local", "--dry-run", "--control", "depth"])
        == 1
    )
    assert "the pack has no depth control" in capsys.readouterr().err
    with pytest.raises(SystemExit) as stop:
        main(["aivideo", "run", str(pack), "--engine", "local", "--family", "sora"])
    assert stop.value.code == 2


# ------------------------------------------------------------------------------- ComfyUI


@pytest.fixture
def comfy(tmp_path):
    server = FakeComfy(tmp_path)
    (tmp_path / "wf.json").write_text(json.dumps(WORKFLOW))
    yield server
    server.close()


def test_a_workflow_is_checked_against_the_file_and_the_server(comfy, tmp_path, capsys):
    wf = str(tmp_path / "wf.json")
    assert main(["aivideo", "comfy-check", wf, "--server", comfy.url]) == 0
    out = capsys.readouterr().out
    assert (
        "6 nodes" in out
        and "{pose} x1" in out
        and "server GPU: cuda:0 NVIDIA GeForce RTX 3060" in out
        and "ok: the server has every node" in out
    )
    assert main(["aivideo", "comfy-check", wf, "--offline"]) == 0
    assert "the server was not asked" in capsys.readouterr().out
    comfy.known.discard("KSampler")
    assert main(["aivideo", "comfy-check", wf, "--server", comfy.url, "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["missing_nodes"] == ["KSampler"]
    assert (
        main(["aivideo", "comfy-check", wf, "--server", "http://127.0.0.1:1"]) == 1
    )  # the file is fine, the server is not there
    assert "PROBLEM: cannot reach the ComfyUI server" in capsys.readouterr().out
    (tmp_path / "ui.json").write_text(json.dumps({"nodes": []}))
    assert main(["aivideo", "comfy-check", str(tmp_path / "ui.json")]) == 1
    assert "not a workflow in API format" in capsys.readouterr().err


def test_a_pack_is_run_through_comfyui_from_the_command_line(comfy, pack, tmp_path, capsys):
    assert (
        main(
            [
                "aivideo",
                "run",
                str(pack),
                "--engine",
                "comfyui",
                "--workflow",
                str(tmp_path / "wf.json"),
                "--server",
                comfy.url,
                "--poll",
                "0.01",
                "--no-badge",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "ComfyUI server GPU" in out and "replay:" in out and len(comfy.prompts) == 2
    assert n_frames(pack / "replay_ai.mp4") > 0
    assert main(["aivideo", "run", str(pack), "--engine", "comfyui"]) == 1
    assert "needs --workflow" in capsys.readouterr().err
    comfy.fail = "boom"
    assert (
        main(
            [
                "aivideo",
                "run",
                str(pack),
                "--engine",
                "comfyui",
                "--workflow",
                str(tmp_path / "wf.json"),
                "--server",
                comfy.url,
                "--poll",
                "0.01",
                "--force",
            ]
        )
        == 1
    )
    assert "ComfyUI failed: KSampler (node 4): boom" in capsys.readouterr().err

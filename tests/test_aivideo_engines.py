"""The local engine with stand-ins for the GPU and the model: planning for a pack, loading, the way down on
out-of-memory, blank pictures, error messages - and ``run_pack`` driving an engine."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from sportstrack.aivideo.engines.base import (
    ClipJob,
    EngineError,
    frames_look_blank,
    read_frames,
    read_image,
    write_frames,
)
from sportstrack.aivideo.engines.local import LocalEngine, choose_family, pick_control
from sportstrack.aivideo.engines.plan import Hardware
from sportstrack.aivideo.engines.runtime import TorchRuntime, choose_gpu
from sportstrack.aivideo.pack import PackOptions, build_pack
from sportstrack.aivideo.runner import RunError, run_pack
from sportstrack.gpu import GpuInfo, GpuReport

from .aivideo_helpers import two_people, write_2d_log, write_footage

WAN_MANIFEST = {
    "output": {
        "frames_per_clip": 81,
        "size": [832, 480],
        "controls": ["pose", "depth", "boxes", "proxy", "trail"],
    }
}
AD_MANIFEST = {
    "output": {"frames_per_clip": 16, "size": [768, 512], "controls": ["pose", "depth", "boxes"]}
}


def report(*gpus, driver="550.120"):
    return GpuReport(list(gpus), driver, (12, 4), "", "nvidia-smi")


def card(name, cc, gb, index=0, uuid=None):
    return GpuInfo(
        index,
        name,
        uuid or f"GPU-{index}",
        int(gb * 1024),
        int(gb * 1024 * 0.96),
        cc,
        "nvidia-smi",
        "550.120",
    )


RTX3060 = card("NVIDIA GeForce RTX 3060", (8, 6), 12)
RTX2060 = card("NVIDIA GeForce RTX 2060", (7, 5), 6)
A100 = card("NVIDIA A100-SXM4-80GB", (8, 0), 80)


class FakeOOM(RuntimeError):
    pass


class FakeRuntime:
    """What the engine asks of PyTorch, with no PyTorch."""

    def __init__(self, free=100.0):
        self.torch = SimpleNamespace()
        self.device, self.index = "cuda:0", 0
        self.freed, self.tuned, self._free = 0, None, free

    def tune(self, cc):
        self.tuned = cc

    def free_gb(self):
        return self._free

    def peak_gb(self):
        return 7.5

    def reset_peak(self):
        pass

    def free(self):
        self.freed += 1

    def is_oom(self, exc):
        return isinstance(exc, FakeOOM)


class Script:
    """What the stand-in model does, call by call (an exception to raise, or None to work)."""

    def __init__(self, load=(), generate=(), blank=0):
        self.load_steps, self.generate_steps, self.blank = list(load), list(generate), blank
        self.loads, self.calls, self.adapters = [], [], []


def fake_adapter(script):
    class FakeAdapter:
        def __init__(self, rt, family, **kw):
            self.rt, self.family, self.kw, self.unloaded = rt, family, kw, False
            script.adapters.append(self)

        def load(self, plan):
            script.loads.append(plan)
            step = script.load_steps.pop(0) if script.load_steps else None
            if step is not None:
                raise step

        def generate(self, job, plan, control_frames):
            script.calls.append((plan, len(control_frames), control_frames[0].shape))
            step = script.generate_steps.pop(0) if script.generate_steps else None
            if step is not None:
                raise step
            h, w = plan.size[1], plan.size[0]
            if script.blank > 0:
                script.blank -= 1
                return [np.zeros((h, w, 3), np.uint8) for _ in range(plan.frames)]
            ramp = np.linspace(0, 255, w, dtype=np.uint8)[None, :, None].repeat(h, 0).repeat(3, 2)
            return [np.roll(ramp, i * 3, axis=1) for i in range(plan.frames)]

        def unload(self):
            self.unloaded = True

    return dict.fromkeys(("animatediff", "wan-vace-1.3b", "wan-vace-14b"), FakeAdapter)


def engine(script, gpu=RTX3060, rt=None, **kw):
    rt = rt or FakeRuntime()
    kw.setdefault("ram_gb", 64.0)
    e = LocalEngine(
        detect=lambda: report(gpu),
        runtime_factory=lambda g: rt,
        adapters=fake_adapter(script),
        progress=kw.pop("progress", None),
        **kw,
    )
    e.rt_for_test = rt
    return e


def control_video(path, size, n, value=60):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, size)
    for i in range(n):
        vw.write(np.full((size[1], size[0], 3), value + i, np.uint8))
    vw.release()
    return path


def job_for(tmp_path, n=9, size=(160, 96), name="clip_000", controls=("pose", "depth")):
    clip = tmp_path / "pack" / "clips" / name
    clip.mkdir(parents=True, exist_ok=True)
    vids = {c: control_video(clip / f"{c}.mp4", size, n) for c in controls}
    (clip / "reference").mkdir(exist_ok=True)
    cv2.imwrite(str(clip / "reference" / "player_1.png"), np.full((20, 10, 3), 200, np.uint8))
    values = {
        "clip_dir": str(clip), "index": "0", "seed": "7", "frames": str(n), "fps": "8", "width": str(size[0]), "height": str(size[1]),
        "prompt": "players", "negative": "blurry", "out": str(tmp_path / "gen_000.mp4"), "first_frame": "", **{k: str(v) for k, v in vids.items()},
    }  # fmt: skip
    return ClipJob.from_values(values)


# ------------------------------------------------------------------------------- the clip and its frames


def test_a_job_is_made_of_the_values_a_command_template_gets(tmp_path):
    job = job_for(tmp_path, 9, (160, 96))
    assert (job.index, job.seed, job.frames, job.fps, job.size, job.name) == (
        0,
        7,
        9,
        8.0,
        (160, 96),
        "clip_000",
    )
    assert (
        set(job.controls) == {"pose", "depth"}
        and job.first_frame is None
        and [p.name for p in job.references] == ["player_1.png"]
    )
    assert job.prompt == "players" and job.negative == "blurry" and job.out.name == "gen_000.mp4"


def test_the_control_frames_have_the_size_and_the_length_the_model_is_given(tmp_path):
    path = control_video(tmp_path / "c.mp4", (160, 96), 9)
    frames = read_frames(path, (80, 48))
    assert len(frames) == 9 and frames[0].shape == (48, 80, 3) and frames[0].dtype == np.uint8
    assert (
        len(read_frames(path, (160, 96), 12)) == 12 and len(read_frames(path, (160, 96), 5)) == 5
    )  # padded with the last, or cut
    assert np.array_equal(read_frames(path, (160, 96), 12)[-1], read_frames(path, (160, 96))[-1])
    # the order of the colours: a video of (B, G, R) = (10, 100, 200) is read as (R, G, B) = (200, 100, 10), codec noise aside
    vw = cv2.VideoWriter(str(tmp_path / "c2.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (32, 32))
    for _ in range(3):
        vw.write(np.full((32, 32, 3), (10, 100, 200), np.uint8))
    vw.release()
    assert (
        np.abs(
            read_frames(tmp_path / "c2.mp4", (32, 32))[0][8, 8].astype(int) - [200, 100, 10]
        ).max()
        <= 12
    )
    with pytest.raises(EngineError, match="cannot open"):
        read_frames(tmp_path / "missing.mp4", (16, 16))
    empty = tmp_path / "e.mp4"
    empty.write_bytes(b"")
    with pytest.raises(EngineError):
        read_frames(empty, (16, 16))


def test_a_reference_picture_sits_on_a_white_ground(tmp_path):
    img = np.zeros((20, 10, 3), np.uint8)
    cv2.imwrite(str(tmp_path / "r.png"), img)
    canvas = read_image(tmp_path / "r.png", (40, 40))
    assert (
        canvas.shape == (40, 40, 3)
        and canvas[0, 0].tolist() == [255, 255, 255]
        and canvas[20, 20].tolist() == [0, 0, 0]
    )
    with pytest.raises(EngineError):
        read_image(tmp_path / "nope.png")


def test_blank_pictures_are_recognised_and_written_as_a_video_of_the_asked_size(tmp_path):
    assert (
        frames_look_blank([np.zeros((8, 8, 3), np.uint8)] * 4)
        and frames_look_blank([np.full((8, 8, 3), 90, np.uint8)] * 4)
        and frames_look_blank([])
    )
    noisy = [np.random.default_rng(i).integers(0, 255, (8, 8, 3), dtype=np.uint8) for i in range(4)]
    assert not frames_look_blank(noisy)
    write_frames(noisy, tmp_path / "o.mp4", (16, 16), 8.0, comment="test", codec="mp4v")
    cap = cv2.VideoCapture(str(tmp_path / "o.mp4"))
    assert (int(cap.get(3)), int(cap.get(4)), int(cap.get(7))) == (16, 16, 4)
    cap.release()


# ------------------------------------------------------------------------------- the GPU and PyTorch


def test_the_gpu_with_the_most_free_memory_is_the_one_used_unless_one_is_asked_for():
    rep = report(card("A", (8, 6), 12, 0), card("B", (8, 9), 24, 1), card("C", (8, 6), 8, 2))
    assert choose_gpu(rep).index == 1 and choose_gpu(rep, 2).index == 2
    rep.gpus[1].visible = False
    assert choose_gpu(rep).index == 0
    with pytest.raises(EngineError, match="hidden by CUDA_VISIBLE_DEVICES"):
        choose_gpu(rep, 1)
    with pytest.raises(EngineError, match="there is no GPU 9"):
        choose_gpu(rep, 9)
    with pytest.raises(EngineError, match="no NVIDIA GPU"):
        choose_gpu(GpuReport(problem="nvidia-smi not found"))


class OOMError(RuntimeError):
    pass


def fake_torch(devices, available=True):
    props = [SimpleNamespace(name=n, total_memory=gb * 2**30, uuid=u) for n, gb, u in devices]
    cuda = SimpleNamespace(
        is_available=lambda: available, device_count=lambda: len(props), get_device_properties=lambda i: props[i],
        set_device=lambda i: setattr(cuda, "chosen", i), OutOfMemoryError=OOMError, empty_cache=lambda: None,
        mem_get_info=lambda i: (3 * 2**30, 8 * 2**30),
    )  # fmt: skip
    return SimpleNamespace(
        cuda=cuda, bfloat16="bf16", float16="fp16", float32="fp32", Generator=None
    )


def test_the_card_is_found_in_pytorch_by_its_uuid_not_by_its_number():
    # nvidia-smi calls the 4090 GPU 0, CUDA ("fastest first") calls it 1
    torch = fake_torch(
        [("NVIDIA GeForce RTX 3060", 12, "GPU-3333"), ("NVIDIA GeForce RTX 4090", 24, "GPU-4444")]
    )
    rt = TorchRuntime(
        card("NVIDIA GeForce RTX 4090", (8, 9), 24, index=0, uuid="GPU-4444"), torch_module=torch
    )
    assert rt.index == 1 and rt.device == "cuda:1" and torch.cuda.chosen == 1
    # no uuid from PyTorch: the name and the size
    torch = fake_torch([("NVIDIA GeForce RTX 3060", 12, ""), ("NVIDIA GeForce RTX 4090", 24, "")])
    assert (
        TorchRuntime(card("NVIDIA GeForce RTX 4090", (8, 9), 24, index=0), torch_module=torch).index
        == 1
    )
    assert rt.dtype("bf16") == "bf16" and rt.dtype("fp32") == "fp32" and rt.free_gb() == 3.0


def test_what_counts_as_out_of_memory():
    rt = TorchRuntime(None, torch_module=fake_torch([("x", 8, "")]))
    assert rt.is_oom(OOMError("boom")) and rt.is_oom(
        RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    )
    assert rt.is_oom(RuntimeError("CUDA error: out of memory")) and not rt.is_oom(
        RuntimeError("no kernel image is available")
    )
    assert not rt.is_oom(ValueError("out of memory"))  # only a RuntimeError says it
    with pytest.raises(EngineError, match="cannot use the GPU"):
        TorchRuntime(None, torch_module=fake_torch([], available=False))


# ------------------------------------------------------------------------------- choosing the model


def test_the_family_follows_the_packs_geometry_and_the_gpu():
    hw = Hardware.hypothetical(11.6, (8, 6), 64)
    fam, plan = choose_family(hw, 81, (832, 480), ["pose", "depth"])
    assert (
        fam.key == "wan-vace-1.3b" and not plan.resized
    )  # a pack made for Wan, a card that runs it
    fam, plan = choose_family(hw, 16, (768, 512), ["pose", "depth", "boxes"])
    assert (
        fam.key == "animatediff" and not plan.resized
    )  # a pack made for AnimateDiff stays with it
    turing = Hardware.hypothetical(15.6, (7, 5), 64)
    assert (
        choose_family(turing, 81, (832, 480), ["pose"])[0].key == "animatediff"
    )  # no bfloat16: the only one that runs
    big = Hardware.hypothetical(79.6, (9, 0), 256)
    assert (
        choose_family(big, 81, (832, 480), ["pose"])[0].key == "wan-vace-14b"
    )  # as good as it gets when it is fast
    mid = Hardware.hypothetical(23.6, (8, 9), 64)
    assert (
        choose_family(mid, 81, (832, 480), ["pose"])[0].key == "wan-vace-1.3b"
    )  # the 14B model would be slower here
    assert (
        choose_family(hw, 81, (832, 480), ["trail"])[0].key == "wan-vace-1.3b"
    )  # only Wan takes a trail control
    assert choose_family(hw, 81, (832, 480), ["topdown"]) is None


def test_the_control_is_the_one_asked_for_or_the_best_the_family_and_the_pack_share():
    from sportstrack.aivideo.engines.families import ANIMATEDIFF, WAN_VACE_1_3B

    assert (
        pick_control(WAN_VACE_1_3B, ["proxy", "pose"], None) == "pose"
        and pick_control(WAN_VACE_1_3B, ["proxy", "boxes"], None) == "proxy"
    )
    assert pick_control(ANIMATEDIFF, ["pose", "depth"], "depth") == "depth"
    with pytest.raises(EngineError, match="takes pose, depth as control, not 'proxy'"):
        pick_control(ANIMATEDIFF, ["proxy"], "proxy")
    with pytest.raises(EngineError, match="the pack has no depth control"):
        pick_control(ANIMATEDIFF, ["pose"], "depth")
    with pytest.raises(EngineError, match="the pack has only topdown"):
        pick_control(WAN_VACE_1_3B, ["topdown"], None)


def test_prepare_plans_without_loading_anything():
    script = Script()
    e = engine(script)
    hw, fam, plan, control = e.prepare(WAN_MANIFEST)
    assert (
        (fam.key, control, plan.offload) == ("wan-vace-1.3b", "pose", "none")
        and plan.ok
        and hw.name.endswith("RTX 3060")
    )
    assert script.loads == [] and e.plan is None and e.describe() == "local engine, family auto"
    with pytest.raises(EngineError) as err:
        engine(script, gpu=RTX2060, family="wan-vace-14b").prepare(WAN_MANIFEST)
    assert "bfloat16" in str(err.value) and "this GPU can run: animatediff" in str(err.value)
    with pytest.raises(EngineError) as err:
        engine(script, gpu=card("Tesla K80", (3, 7), 12)).prepare(WAN_MANIFEST)
    assert "no video model fits" in str(err.value) and "too old" in str(err.value)


def test_what_the_user_chose_is_kept(tmp_path):
    e = engine(Script(), offload="sequential", fp8=True, steps=12, guidance=3.0)
    _, _, plan, _ = e.prepare(WAN_MANIFEST)
    assert (plan.offload, plan.fp8, plan.steps, plan.guidance) == ("sequential", True, 12, 3.0)


# ------------------------------------------------------------------------------- a clip


def test_start_loads_the_planned_model_and_a_clip_is_written(tmp_path):
    lines, script = [], Script()
    e = engine(script, progress=lines.append, family="animatediff")
    e.start(AD_MANIFEST)
    assert (
        len(script.loads) == 1
        and script.loads[0].family == "animatediff"
        and e.rt_for_test.tuned == (8, 6)
    )
    assert any("model: AttnDiff" in x or "model: AnimateDiff" in x for x in lines) and any(
        "RTX 3060" in x for x in lines
    )
    assert e.describe().startswith("local: AnimateDiff") and "RTX 3060" in e.describe()
    job = job_for(tmp_path, 16, (768, 512))
    e.generate(job)
    cap = cv2.VideoCapture(str(job.out))
    assert (int(cap.get(3)), int(cap.get(4)), int(cap.get(7))) == (768, 512, 16)
    cap.release()
    plan, n_controls, shape = script.calls[0]
    assert (n_controls, shape) == (16, (plan.size[1], plan.size[0], 3)) and any(
        "peak GPU memory 7.5 GB" in x for x in lines
    )
    e.close()
    assert script.adapters[0].unloaded and e.rt_for_test.freed >= 1


def test_the_picture_is_generated_at_the_size_the_plan_says_and_delivered_at_the_packs(tmp_path):
    script = Script()
    e = engine(script, gpu=card("tiny", (8, 6), 2.4), family="animatediff")
    e.start(
        AD_MANIFEST
    )  # 2 GB cannot hold 768x512 x 16 frames: a smaller picture, scaled up afterwards
    assert script.loads[0].resized and script.loads[0].size[0] < 768
    job = job_for(tmp_path, 16, (768, 512))
    e.generate(job)
    cap = cv2.VideoCapture(str(job.out))
    assert (int(cap.get(3)), int(cap.get(4))) == (768, 512)
    cap.release()
    assert script.calls[0][2][1] < 768  # the model saw the small control frames


def test_out_of_memory_in_a_clip_takes_the_next_plan_and_tries_again(tmp_path):
    lines, script = (
        [],
        Script(generate=[FakeOOM("CUDA out of memory"), FakeOOM("CUDA out of memory")]),
    )
    e = engine(script, progress=lines.append, family="wan-vace-1.3b")
    e.start(WAN_MANIFEST)
    first = script.loads[0]
    job = job_for(tmp_path, 81, (832, 480))
    e.generate(job)
    assert (
        len(script.loads) == 3
        and [p.index for p in script.loads] == sorted({p.index for p in script.loads})
        and script.loads[2].index > first.index
    )
    assert (
        script.adapters[0].unloaded
        and script.adapters[1].unloaded
        and not script.adapters[2].unloaded
    )
    assert sum("out of memory in clip_000: trying" in x for x in lines) == 2 and job.out.is_file()
    assert (
        e.plan.index == script.loads[2].index
    )  # the clips that follow start from the plan that worked


def test_out_of_memory_while_loading_takes_the_next_plan_too():
    lines, script = [], Script(load=[FakeOOM("CUDA out of memory"), None])
    e = engine(script, progress=lines.append, family="animatediff")
    e.start(AD_MANIFEST)
    assert (
        len(script.loads) == 2
        and script.loads[1].index > script.loads[0].index
        and any("while loading the model" in x for x in lines)
    )


def test_an_engine_that_runs_out_of_ways_says_what_to_change(tmp_path):
    script = Script(generate=[FakeOOM("CUDA out of memory")] * 30)
    e = engine(script, family="animatediff")
    e.start(AD_MANIFEST)
    with pytest.raises(EngineError, match=r"no plan produced a picture|no more frugal way"):
        e.generate(job_for(tmp_path, 16, (768, 512)))


def test_blank_pictures_make_the_engine_raise_the_precision_one_step_at_a_time(tmp_path):
    lines, script = [], Script(blank=2)
    e = engine(
        script, progress=lines.append, family="animatediff"
    )  # an RTX 3060: a 16-bit model and decoder
    e.start(AD_MANIFEST)
    assert script.loads[0].dtype == "fp16" and script.loads[0].vae_dtype == "fp16"
    e.generate(job_for(tmp_path, 16, (768, 512)))
    assert sum("blank pictures" in x for x in lines) == 2
    assert [(p.dtype, p.vae_dtype) for p in script.loads] == [
        ("fp16", "fp16"),
        ("fp16", "fp32"),
        ("fp32", "fp32"),
    ]
    assert e.plan.dtype == "fp32"  # and the clips that follow stay there


def test_a_gtx_16_card_already_decodes_in_fp32_so_it_has_one_step_left(tmp_path):
    lines, script = [], Script(blank=1)
    e = engine(
        script,
        gpu=card("NVIDIA GeForce GTX 1660", (7, 5), 6),
        progress=lines.append,
        family="animatediff",
    )
    e.start(AD_MANIFEST)
    assert script.loads[0].vae_dtype == "fp32" and any("GTX 16-series" in x for x in lines)
    e.generate(job_for(tmp_path, 16, (768, 512)))
    assert script.loads[-1].dtype == "fp32" and sum("blank pictures" in x for x in lines) == 1
    nothing_left = engine(
        Script(blank=99), family="animatediff", dtype="fp16"
    )  # the user insisted on fp16
    nothing_left.start(AD_MANIFEST)
    with pytest.raises(EngineError, match="blank pictures"):
        nothing_left.generate(job_for(tmp_path, 16, (768, 512), name="clip_001"))


def test_a_model_that_cannot_run_here_is_explained_not_dumped():
    for exc, hint in (
        (
            RuntimeError("CUDA error: no kernel image is available for execution on the device"),
            "sportstrack gpu",
        ),
        (ImportError("No module named 'ftfy'"), "pip install 'sportstrack[gpu]'"),
        (
            OSError("We couldn't connect to 'https://huggingface.co' to load this file"),
            "could not be downloaded",
        ),
    ):
        script = Script(load=[exc])
        with pytest.raises(EngineError) as err:
            engine(script, family="animatediff").start(AD_MANIFEST)
        assert hint in str(err.value)
    script = Script(load=[ValueError("something else")])
    with pytest.raises(EngineError, match="ValueError: something else"):
        engine(script, family="animatediff").start(AD_MANIFEST)


def test_a_pack_without_the_control_is_refused_before_the_model_is_asked(tmp_path):
    script = Script()
    e = engine(script, family="animatediff", control="depth")
    with pytest.raises(EngineError, match="the pack has no depth control"):
        e.start({"output": {**AD_MANIFEST["output"], "controls": ["pose"]}})
    e2 = engine(script, family="animatediff")
    e2.start(AD_MANIFEST)
    with pytest.raises(EngineError, match="the clip has no pose control video"):
        e2.generate(job_for(tmp_path, 16, (768, 512), controls=("depth",)))
    with pytest.raises(EngineError, match="has not been started"):
        engine(script).generate(job_for(tmp_path, 16, (768, 512), name="clip_009"))


# ------------------------------------------------------------------------------- run_pack with an engine


@pytest.fixture
def pack(tmp_path):
    specs = two_people()
    log, video = write_2d_log(tmp_path / "t.jsonl", specs), write_footage(tmp_path / "v.mp4", specs)
    build_pack(
        log, tmp_path / "pack",
        PackOptions(model="generic", view="source", sport="football", frames=9, fps=8.0, size=(160, 96), overlap=0, video=video, max_clips=2, controls=("pose", "proxy")),
    )  # fmt: skip
    return tmp_path / "pack"


def n_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def test_run_pack_gives_each_clip_to_the_engine_and_stitches_what_comes_back(pack):
    lines, script = [], Script()
    e = engine(script, family="animatediff")
    summary = run_pack(pack, engine=e, badge=None, progress=lines.append)
    assert (
        len(script.calls) == 2
        and summary["frames"] == n_frames(pack / "replay_ai.mp4") == 16
        and len(script.loads) == 1
    )
    assert "AnimateDiff" in summary["command"] and any("generating" in x for x in lines)
    assert script.adapters[0].unloaded  # closed
    assert [n_frames(pack / "generated" / f"gen_{i:03d}.mp4") for i in range(2)] == [9, 9]


def test_a_clip_that_is_already_there_is_not_made_again(pack):
    script = Script()
    run_pack(pack, engine=engine(script, family="animatediff"), badge=None)
    again = Script()
    run_pack(pack, engine=engine(again, family="animatediff"), badge=None)
    assert (
        again.calls == []
    )  # both clips were kept (and the model was still loaded: it is the engine's start)


def test_an_engine_that_fails_stops_the_run_with_its_message_and_is_closed(pack):
    script = Script(generate=[RuntimeError("something broke")])
    with pytest.raises(RunError, match=r"clip_000: RuntimeError: something broke"):
        run_pack(pack, engine=engine(script, family="animatediff"), badge=None)
    assert script.adapters[0].unloaded
    with pytest.raises(RunError, match="no video model fits"):
        run_pack(pack, engine=engine(Script(), gpu=card("Tesla K80", (3, 7), 12)), badge=None)


def test_a_command_or_an_engine_not_both_and_not_neither(pack):
    with pytest.raises(RunError, match="either a command"):
        run_pack(pack)
    with pytest.raises(RunError, match="either a command"):
        run_pack(pack, "gen {out}", engine=engine(Script()))

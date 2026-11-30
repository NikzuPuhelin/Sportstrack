"""The adapters for the pipelines of ``diffusers``.

Two kinds of test.  The *contract* tests read the source of ``diffusers`` (the installed one, or the tree named by the
environment variable ``DIFFUSERS_SOURCE``) with ``ast`` - nothing of it is imported or run - and check that every
argument the adapters pass exists there.  The others give the adapters stand-ins for PyTorch and ``diffusers`` and
check what they ask of them.  No pipeline is run on a GPU here."""

import ast
import contextlib
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from sportstrack.aivideo.engines import adapters
from sportstrack.aivideo.engines.adapters import (
    ANIMATEDIFF_CALL,
    WAN_CALL,
    WAN_ENCODE,
    AnimateDiffAdapter,
    WanVaceAdapter,
    animatediff_kwargs,
    apply_memory_plan,
    to_uint8,
    wan_encode_kwargs,
    wan_kwargs,
)
from sportstrack.aivideo.engines.base import ClipJob, EngineError
from sportstrack.aivideo.engines.families import ANIMATEDIFF, WAN_VACE_1_3B
from sportstrack.aivideo.engines.plan import Hardware, plan

# ------------------------------------------------------------------------------- the source of diffusers


def diffusers_root() -> Path | None:
    env = os.environ.get("DIFFUSERS_SOURCE")
    if env and (Path(env) / "pipelines").is_dir():
        return Path(env)
    spec = importlib.util.find_spec("diffusers")  # finds the package; does not import it
    if spec and spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations)))
    return None


def parameters(root: Path, rel: str, cls: str, method: str) -> set[str]:
    tree = ast.parse((root / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method:
                    a = item.args
                    return {x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)} - {"self"}
    raise AssertionError(f"{cls}.{method} not found in {rel}")


needs_source = pytest.mark.skipif(
    diffusers_root() is None, reason="diffusers is not installed and DIFFUSERS_SOURCE is not set"
)


def dummy_plan(**kw):
    p = plan("animatediff", Hardware.hypothetical(24, (8, 9), 64))
    from dataclasses import replace

    return replace(p, **kw)


@needs_source
def test_the_arguments_the_wan_adapter_passes_exist_in_the_pipeline_of_diffusers():
    root = diffusers_root()
    call = parameters(root, "pipelines/wan/pipeline_wan_vace.py", "WanVACEPipeline", "__call__")
    assert set(WAN_CALL) <= call, set(WAN_CALL) - call
    assert set(WAN_ENCODE) <= parameters(
        root, "pipelines/wan/pipeline_wan_vace.py", "WanVACEPipeline", "encode_prompt"
    )
    p = plan("wan-vace-1.3b", Hardware.hypothetical(24, (8, 9), 64))
    assert set(wan_kwargs(p, None, 1, 2, [], None, 1.0)) == set(
        WAN_CALL
    )  # nothing more, nothing less than it is checked for
    assert set(wan_encode_kwargs("a", "b", "cpu", "bf16")) == set(WAN_ENCODE)


@needs_source
def test_the_arguments_the_animatediff_adapter_passes_exist_in_the_pipeline_of_diffusers():
    root = diffusers_root()
    call = parameters(
        root,
        "pipelines/animatediff/pipeline_animatediff_controlnet.py",
        "AnimateDiffControlNetPipeline",
        "__call__",
    )
    assert set(ANIMATEDIFF_CALL) <= call, set(ANIMATEDIFF_CALL) - call
    job = ClipJob(0, "c", 1, 16, 8.0, (64, 64), "p", "n", Path("o.mp4"), Path("."))
    assert set(animatediff_kwargs(job, dummy_plan(), None, [], 1.0)) == set(ANIMATEDIFF_CALL)


@needs_source
def test_the_memory_calls_exist_in_diffusers_with_the_arguments_the_adapters_use():
    root = diffusers_root()
    pipe = "pipelines/pipeline_utils.py"
    assert "device" in parameters(root, pipe, "DiffusionPipeline", "enable_model_cpu_offload")
    assert "device" in parameters(root, pipe, "DiffusionPipeline", "enable_sequential_cpu_offload")
    assert {"onload_device", "offload_device", "offload_type", "use_stream"} <= parameters(
        root, pipe, "DiffusionPipeline", "enable_group_offload"
    )
    parameters(root, pipe, "DiffusionPipeline", "register_modules")
    assert {"storage_dtype", "compute_dtype"} <= parameters(
        root, "models/modeling_utils.py", "ModelMixin", "enable_layerwise_casting"
    )
    parameters(root, "models/autoencoders/vae.py", "AutoencoderMixin", "enable_tiling")
    parameters(root, "models/autoencoders/vae.py", "AutoencoderMixin", "enable_slicing")
    assert {"context_length", "context_stride"} <= parameters(
        root, "pipelines/free_noise_utils.py", "AnimateDiffFreeNoiseMixin", "enable_free_noise"
    )


@needs_source
def test_the_classes_the_adapters_load_are_exported_by_diffusers():
    text = (diffusers_root() / "__init__.py").read_text(encoding="utf-8")
    for name in (
        "WanVACEPipeline",
        "AutoencoderKLWan",
        "UniPCMultistepScheduler",
        "AnimateDiffControlNetPipeline",
        "ControlNetModel",
        "MotionAdapter",
        "AutoencoderKL",
        "DDIMScheduler",
    ):
        assert f'"{name}"' in text, name


# ------------------------------------------------------------------------------- stand-ins


class FakeModule:
    def __init__(self, name="m"):
        self.name, self.calls = name, []

    def to(self, device):
        self.calls.append(("to", device))
        return self

    def enable_layerwise_casting(self, **kw):
        self.calls.append(("fp8", kw))

    def enable_tiling(self):
        self.calls.append(("tiling",))

    def enable_slicing(self):
        self.calls.append(("slicing",))

    def decode(self, z, *a, **k):
        self.calls.append(("decode", z))
        return "decoded"


FAKE_TORCH = SimpleNamespace(
    nn=SimpleNamespace(Module=FakeModule),
    float8_e4m3fn="float8_e4m3fn",
    device=lambda s: f"device({s})",
    no_grad=contextlib.nullcontext,
)


class FakeRT:
    torch = FAKE_TORCH
    device, index = "cuda:0", 0

    def __init__(self):
        self.freed = 0

    def dtype(self, name):
        return name

    def generator(self, seed):
        return ("generator", seed)

    def inference(self):
        return contextlib.nullcontext()

    def free(self):
        self.freed += 1


class FakePipe:
    """What the memory plan touches on a pipeline."""

    def __init__(self, **modules):
        self.components = {"scheduler": object(), "feature_extractor": None, **modules}
        self.calls = []
        for k, v in modules.items():
            setattr(self, k, v)

    def enable_model_cpu_offload(self, **kw):
        self.calls.append(("model_offload", kw))

    def enable_sequential_cpu_offload(self, **kw):
        self.calls.append(("sequential_offload", kw))

    def enable_group_offload(self, **kw):
        self.calls.append(("group_offload", kw))


def plan_with(**kw):
    return dummy_plan(**kw)


def test_the_memory_plan_is_applied_the_way_it_says():
    rt = FakeRT()

    def pipe():
        return FakePipe(
            unet=FakeModule("unet"), vae=FakeModule("vae"), text_encoder=FakeModule("te")
        )

    resident = pipe()
    apply_memory_plan(resident, plan_with(offload="none", fp8=False, tiling=False), rt, "unet")
    assert (
        all(
            ("to", "cuda:0") in m.calls
            for m in (resident.unet, resident.vae, resident.text_encoder)
        )
        and resident.calls == []
    )
    fp8 = pipe()
    apply_memory_plan(
        fp8, plan_with(offload="none", fp8=True, dtype="fp16", tiling=True), rt, "unet"
    )
    assert (
        "fp8",
        {"storage_dtype": "float8_e4m3fn", "compute_dtype": "fp16"},
    ) in fp8.unet.calls  # only the denoiser's weights
    assert (
        not any(c[0] == "fp8" for c in fp8.vae.calls)
        and ("tiling",) in fp8.vae.calls
        and ("slicing",) in fp8.vae.calls
    )
    model = pipe()
    apply_memory_plan(model, plan_with(offload="model", fp8=False, tiling=False), rt, "unet")
    assert model.calls == [("model_offload", {"device": "cuda:0"})] and model.vae.calls == []
    group = pipe()
    apply_memory_plan(group, plan_with(offload="group", fp8=False, tiling=False), rt, "unet")
    assert group.calls == [
        (
            "group_offload",
            {
                "onload_device": "device(cuda:0)",
                "offload_device": "device(cpu)",
                "offload_type": "leaf_level",
                "use_stream": True,
            },
        )
    ]
    seq = pipe()
    apply_memory_plan(seq, plan_with(offload="sequential", fp8=False, tiling=False), rt, "unet")
    assert seq.calls == [("sequential_offload", {"device": "cuda:0"})]


def test_a_decoder_that_cannot_be_tiled_is_decoded_in_one_piece():
    class Stubborn(FakeModule):
        def enable_tiling(self):
            raise NotImplementedError("no tiling")

    pipe = FakePipe(unet=FakeModule(), vae=Stubborn())
    apply_memory_plan(
        pipe, plan_with(offload="none", tiling=True, fp8=False), FakeRT(), "unet"
    )  # does not raise
    assert ("slicing",) in pipe.vae.calls


def test_a_pipelines_output_becomes_8_bit_frames():
    f = np.array(
        [[[[0.0, 0.5, 1.0]]], [[[np.nan, 2.0, -1.0]]]], np.float32
    )  # two frames of one pixel
    out = to_uint8(f)
    assert [x.tolist() for x in out] == [[[[0, 128, 255]]], [[[0, 255, 0]]]] and out[
        0
    ].dtype == np.uint8
    ints = np.full((2, 4, 4, 3), 7, np.uint8)
    assert all(np.array_equal(a, b) for a, b in zip(to_uint8(ints), ints, strict=True))


# ------------------------------------------------------------------------------- AnimateDiff

needs_pil = pytest.mark.skipif(
    importlib.util.find_spec("PIL") is None, reason="Pillow is not installed (diffusers brings it)"
)


class FakeFromPretrained:
    registry: ClassVar[list] = []

    def __init__(self, **kw):
        self.kw = kw
        self.config = SimpleNamespace(name="config")

    @classmethod
    def from_pretrained(cls, repo, **kw):
        obj = cls(repo=repo, **kw)
        cls.registry.append((cls.__name__, repo, kw))
        return obj

    @classmethod
    def from_config(cls, config, **kw):
        obj = cls(config=config, **kw)
        cls.registry.append((cls.__name__ + ".from_config", config, kw))
        return obj


def fake_diffusers(call_params=None):
    registry = []

    class Base(FakeFromPretrained):
        pass

    def klass(name, **extra):
        return type(name, (Base,), {"registry": registry, **extra})

    class Pipe(Base):
        called: ClassVar[list] = []

        def __init__(self, **kw):
            super().__init__(**kw)
            self.unet, self.vae = FakeModule("unet"), FakeModule("vae")
            self.controlnet = FakeModule("controlnet")
            self.components = {
                "unet": self.unet,
                "vae": self.vae,
                "controlnet": self.controlnet,
                "scheduler": object(),
            }
            self.scheduler = SimpleNamespace(config=SimpleNamespace(name="sched"))
            self.tokenizer = lambda text: SimpleNamespace(input_ids=text.split())
            self.free_noise = None
            self.calls = []

        def enable_free_noise(self, **kw):
            self.free_noise = kw

        def enable_model_cpu_offload(self, **kw):
            self.calls.append(("model_offload", kw))

        def __call__(self, prompt=None, negative_prompt=None, num_frames=16, height=None, width=None, num_inference_steps=50, guidance_scale=7.5, generator=None, conditioning_frames=None, controlnet_conditioning_scale=1.0, decode_chunk_size=16, output_type="pil"):  # fmt: skip
            Pipe.called.append(locals())
            return SimpleNamespace(
                frames=[
                    np.random.default_rng(0)
                    .random((num_frames, height, width, 3))
                    .astype(np.float32)
                ]
            )

    ns = SimpleNamespace(
        __version__="0.0-fake", registry=registry, AnimateDiffControlNetPipeline=Pipe, ControlNetModel=klass("ControlNetModel"),
        MotionAdapter=klass("MotionAdapter"), AutoencoderKL=klass("AutoencoderKL"), DDIMScheduler=klass("DDIMScheduler"),
    )  # fmt: skip
    Pipe.called = []
    Pipe.registry = registry
    return ns


def job(tmp_path, n=16, size=(64, 64)):
    import cv2

    clip = tmp_path / "clip_000"
    (clip / "reference").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(clip / "reference" / "player_1.png"), np.full((20, 10, 3), 90, np.uint8))
    cv2.imwrite(str(clip / "first_frame.png"), np.full((24, 24, 3), 120, np.uint8))
    return ClipJob(
        0,
        "clip_000",
        11,
        n,
        8.0,
        size,
        "a long prompt " * 30,
        "blurry",
        tmp_path / "o.mp4",
        clip,
        first_frame=clip / "first_frame.png",
        references=[clip / "reference" / "player_1.png"],
    )


def test_the_animatediff_adapter_loads_the_documented_models_the_way_the_plan_says(monkeypatch):
    fake = fake_diffusers()
    monkeypatch.setattr(adapters, "_diffusers", lambda: fake)
    rt, say = FakeRT(), []
    a = AnimateDiffAdapter(
        rt, ANIMATEDIFF, control="pose", models_dir="/models", offline=True, progress=say.append
    )
    a.load(
        plan_with(
            dtype="fp16", vae_dtype="fp32", offload="none", fp8=False, tiling=False, frames=16
        )
    )
    loaded = {(n, r) for n, r, _ in fake.registry if not n.endswith("from_config")}
    assert ("MotionAdapter", "guoyww/animatediff-motion-adapter-v1-5-3") in loaded and (
        "ControlNetModel",
        "lllyasviel/control_v11p_sd15_openpose",
    ) in loaded
    assert ("AutoencoderKL", "stabilityai/sd-vae-ft-mse") in loaded and (
        "Pipe",
        "SG161222/Realistic_Vision_V5.1_noVAE",
    ) in loaded
    kinds = {n: kw for n, _, kw in fake.registry}
    assert kinds["MotionAdapter"] == {
        "torch_dtype": "fp16",
        "cache_dir": "/models",
        "local_files_only": True,
    }
    assert (
        kinds["AutoencoderKL"]["torch_dtype"] == "fp32" and kinds["Pipe"]["torch_dtype"] == "fp16"
    )
    assert (
        kinds["Pipe"]["motion_adapter"].kw["repo"]
        and kinds["Pipe"]["vae"].kw["repo"] == "stabilityai/sd-vae-ft-mse"
    )
    sched = next(kw for n, _, kw in fake.registry if n == "DDIMScheduler.from_config")
    assert sched == {
        "clip_sample": False,
        "timestep_spacing": "linspace",
        "beta_schedule": "linear",
        "steps_offset": 1,
    }
    assert a.pipe.free_noise is None  # 16 frames: one window
    assert ("to", "cuda:0") in a.pipe.unet.calls  # offload "none": on the GPU
    a.unload()
    assert a.pipe is None and rt.freed == 1


def test_a_clip_longer_than_a_window_uses_freenoise_and_a_depth_pack_a_depth_controlnet(
    monkeypatch,
):
    fake = fake_diffusers()
    monkeypatch.setattr(adapters, "_diffusers", lambda: fake)
    a = AnimateDiffAdapter(FakeRT(), ANIMATEDIFF, control="depth")
    a.load(
        plan_with(
            dtype="fp16", vae_dtype="fp16", offload="model", fp8=False, tiling=False, frames=32
        )
    )
    assert a.pipe.free_noise == {"context_length": 16, "context_stride": 4}
    assert ("ControlNetModel", "lllyasviel/control_v11f1p_sd15_depth") in {
        (n, r) for n, r, _ in fake.registry if not n.endswith("from_config")
    }
    assert a.pipe.calls == [("model_offload", {"device": "cuda:0"})]
    with pytest.raises(EngineError, match=r"has a ControlNet for pose, depth, not for 'boxes'"):
        AnimateDiffAdapter(FakeRT(), ANIMATEDIFF, control="boxes").load(plan_with(frames=16))


def test_a_decoder_in_32_bits_is_given_latents_in_32_bits(monkeypatch):
    fake = fake_diffusers()
    monkeypatch.setattr(adapters, "_diffusers", lambda: fake)
    a = AnimateDiffAdapter(FakeRT(), ANIMATEDIFF)
    a.load(
        plan_with(
            dtype="fp16", vae_dtype="fp32", offload="none", tiling=False, fp8=False, frames=16
        )
    )
    latents = SimpleNamespace(to=lambda dt: ("cast to", dt))
    assert (
        a.pipe.vae.decode(latents) == "decoded"
    )  # the original decode ran, on latents cast to the decoder's dtype
    assert ("decode", ("cast to", "fp32")) in a.pipe.vae.calls
    same = AnimateDiffAdapter(FakeRT(), ANIMATEDIFF)
    same.load(
        plan_with(
            dtype="fp16", vae_dtype="fp16", offload="none", tiling=False, fp8=False, frames=16
        )
    )
    assert (
        same.pipe.vae.decode(latents) == "decoded" and ("decode", latents) in same.pipe.vae.calls
    )  # nothing to cast


@needs_pil
def test_a_clip_is_generated_with_the_arguments_of_the_plan(monkeypatch, tmp_path):
    fake = fake_diffusers()
    monkeypatch.setattr(adapters, "_diffusers", lambda: fake)
    say = []
    a = AnimateDiffAdapter(FakeRT(), ANIMATEDIFF, conditioning_scale=0.8, progress=say.append)
    p = plan_with(
        dtype="fp16",
        vae_dtype="fp16",
        offload="none",
        tiling=True,
        fp8=False,
        frames=16,
        size=(64, 48),
        vae_chunk=4,
        steps=12,
        guidance=6.0,
    )
    a.load(p)
    j = job(tmp_path, 16, (64, 48))
    frames = a.generate(j, p, [np.zeros((48, 64, 3), np.uint8)] * 16)
    sent = fake.AnimateDiffControlNetPipeline.called[0]
    assert (
        sent["num_frames"],
        sent["height"],
        sent["width"],
        sent["num_inference_steps"],
        sent["guidance_scale"],
    ) == (16, 48, 64, 12, 6.0)
    assert (
        sent["generator"] == ("generator", 11)
        and sent["decode_chunk_size"] == 4
        and sent["controlnet_conditioning_scale"] == 0.8
    )
    assert (
        sent["output_type"] == "np"
        and len(sent["conditioning_frames"]) == 16
        and sent["conditioning_frames"][0].size == (64, 48)
    )
    assert (
        sent["negative_prompt"] == "blurry"
        and len(frames) == 16
        and frames[0].shape == (48, 64, 3)
        and frames[0].dtype == np.uint8
    )
    assert any(
        "tokens and Stable Diffusion reads 77" in x and "--short-prompt" in x for x in say
    )  # the long prompt is cut: said once
    a.generate(j, p, [np.zeros((48, 64, 3), np.uint8)] * 16)
    assert sum("reads 77" in x for x in say) == 1


def test_a_pipeline_of_another_version_is_told_what_to_upgrade(monkeypatch):
    fake = fake_diffusers()

    class OldPipe(fake.AnimateDiffControlNetPipeline):
        def __call__(self, prompt=None, num_frames=16):  # no conditioning_frames here
            return None

    fake.AnimateDiffControlNetPipeline = OldPipe
    monkeypatch.setattr(adapters, "_diffusers", lambda: fake)
    with pytest.raises(
        EngineError,
        match=r"OldPipe of the installed diffusers takes no .*conditioning_frames.*pip install -U diffusers",
    ):
        AnimateDiffAdapter(FakeRT(), ANIMATEDIFF).load(plan_with(frames=16))
    del fake.MotionAdapter
    with pytest.raises(EngineError, match=r"has no MotionAdapter: pip install -U diffusers"):
        AnimateDiffAdapter(FakeRT(), ANIMATEDIFF).load(plan_with(frames=16))


# ------------------------------------------------------------------------------- Wan VACE


class WanPipe(FakeFromPretrained):
    registry: ClassVar[list] = []
    called: ClassVar[list] = []

    def __init__(self, **kw):
        super().__init__(**kw)
        self.transformer, self.vae = FakeModule("transformer"), kw.get("vae", FakeModule("vae"))
        self.text_encoder, self.tokenizer = FakeModule("text_encoder"), object()
        self.scheduler = SimpleNamespace(config=SimpleNamespace(name="sched"))
        self.components = {
            "transformer": self.transformer,
            "vae": self.vae,
            "text_encoder": self.text_encoder,
            "scheduler": object(),
        }
        self.registered, self.encoded, self.moves, self.calls = [], [], [], []

    def register_modules(self, **kw):
        self.registered.append(dict(kw))
        for k, v in kw.items():
            setattr(self, k, v)
            if k in self.components or v is not None:
                self.components[k] = v

    def encode_prompt(self, prompt=None, negative_prompt=None, do_classifier_free_guidance=True, num_videos_per_prompt=1, prompt_embeds=None, negative_prompt_embeds=None, max_sequence_length=226, device=None, dtype=None):  # fmt: skip
        assert self.text_encoder is not None, (
            "the text encoder must be in the pipeline while it encodes"
        )
        self.encoded.append(
            {
                "prompt": prompt,
                "negative": negative_prompt,
                "device": device,
                "dtype": dtype,
                "max": max_sequence_length,
            }
        )
        return Emb("pe", self.moves), Emb("ne", self.moves)

    def enable_model_cpu_offload(self, **kw):
        self.calls.append(("model_offload", kw))

    def __call__(self, prompt=None, negative_prompt=None, video=None, mask=None, reference_images=None, conditioning_scale=1.0, height=480, width=832, num_frames=81, num_inference_steps=50, guidance_scale=5.0, generator=None, prompt_embeds=None, negative_prompt_embeds=None, output_type="np"):  # fmt: skip
        assert self.text_encoder is None, (
            "the text encoder is kept out of the pipeline while it denoises"
        )
        WanPipe.called.append(locals())
        return SimpleNamespace(frames=[np.full((num_frames, height, width, 3), 0.5, np.float32)])


class Emb:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def to(self, device):
        self.log.append(("embedding", self.name, device))
        return self


def fake_wan_diffusers():
    registry = WanPipe.registry = []
    WanPipe.called = []

    class AutoencoderKLWan(FakeFromPretrained):
        pass

    class Scheduler(FakeFromPretrained):
        pass

    AutoencoderKLWan.registry = Scheduler.registry = registry

    return SimpleNamespace(
        __version__="0.0-fake",
        registry=registry,
        WanVACEPipeline=WanPipe,
        AutoencoderKLWan=AutoencoderKLWan,
        UniPCMultistepScheduler=Scheduler,
    )


def wan_plan(**kw):
    p = plan("wan-vace-1.3b", Hardware.hypothetical(24, (8, 9), 64))
    from dataclasses import replace

    return replace(p, **kw)


def test_the_wan_adapter_loads_the_documented_checkpoint_and_keeps_the_text_encoder_apart(
    monkeypatch,
):
    fake = fake_wan_diffusers()
    monkeypatch.setattr(adapters, "_diffusers", lambda: fake)
    a = WanVaceAdapter(FakeRT(), WAN_VACE_1_3B)
    a.load(wan_plan(dtype="bf16", vae_dtype="fp32", offload="none", fp8=False, size=(832, 480)))
    repo = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
    vae_call = next(kw for n, r, kw in fake.registry if n == "AutoencoderKLWan")
    assert vae_call == {"subfolder": "vae", "torch_dtype": "fp32"}
    pipe_call = next(kw for n, r, kw in fake.registry if n == "WanPipe" and r == repo)
    assert pipe_call["torch_dtype"] == "bf16" and pipe_call["vae"] is a.pipe.vae
    sched = next(kw for n, _, kw in fake.registry if n.endswith("from_config"))
    assert sched == {"flow_shift": 3.0}  # 480p
    assert (
        a.pipe.registered[0] == {"text_encoder": None, "tokenizer": None}
        and a.pipe.text_encoder is None
    )
    assert (
        a.text_encoder is not None
        and ("to", "cuda:0") in a.pipe.transformer.calls
        and ("to", "cuda:0") not in a.text_encoder.calls
    )
    big = WanVaceAdapter(FakeRT(), WAN_VACE_1_3B)
    big.load(wan_plan(dtype="bf16", vae_dtype="bf16", offload="model", fp8=True, size=(1280, 720)))
    assert [kw for n, _, kw in fake.registry if n.endswith("from_config")][-1] == {
        "flow_shift": 5.0
    }  # 720p
    assert big.pipe.calls == [("model_offload", {"device": "cuda:0"})] and any(
        c[0] == "fp8" for c in big.pipe.transformer.calls
    )


def test_the_prompt_is_encoded_where_the_plan_says_once_and_the_encoder_goes_back_out(monkeypatch):
    fake = fake_wan_diffusers()
    monkeypatch.setattr(adapters, "_diffusers", lambda: fake)
    rt = FakeRT()
    a = WanVaceAdapter(rt, WAN_VACE_1_3B)
    a.load(wan_plan(dtype="bf16", vae_dtype="fp32", offload="none", text_on="cpu"))
    a.embeddings("two players", "blurry", wan_plan(dtype="bf16", text_on="cpu"))
    a.embeddings("two players", "blurry", wan_plan(dtype="bf16", text_on="cpu"))  # cached
    enc = a.pipe.encoded
    assert (
        len(enc) == 1
        and enc[0]["device"] == "device(cpu)"
        and enc[0]["dtype"] == "bf16"
        and enc[0]["max"] == 512
    )
    assert (
        a.pipe.text_encoder is None
        and a.pipe.registered[-1] == {"text_encoder": None, "tokenizer": None}
        and ("to", "cuda:0") not in a.text_encoder.calls
    )
    g = WanVaceAdapter(rt, WAN_VACE_1_3B)
    g.load(wan_plan(dtype="bf16", vae_dtype="fp32", offload="none", text_on="gpu"))
    g.embeddings("x", "y", wan_plan(dtype="bf16", text_on="gpu"))
    assert (
        ("to", "device(cuda:0)") in g.text_encoder.calls
        and g.text_encoder.calls[-1] == ("to", "cpu")
        and rt.freed >= 1
    )  # up for the encoding, out again after


@needs_pil
def test_a_wan_clip_is_generated_from_embeddings_the_control_video_and_reference_crops(
    monkeypatch, tmp_path
):
    fake = fake_wan_diffusers()
    monkeypatch.setattr(adapters, "_diffusers", lambda: fake)
    a = WanVaceAdapter(FakeRT(), WAN_VACE_1_3B, references="players")
    p = wan_plan(
        dtype="bf16",
        vae_dtype="fp32",
        offload="none",
        text_on="cpu",
        frames=9,
        size=(64, 48),
        steps=7,
        guidance=4.0,
    )
    a.load(p)
    j = job(tmp_path, 9, (64, 48))
    frames = a.generate(j, p, [np.zeros((48, 64, 3), np.uint8)] * 9)
    sent = WanPipe.called[0]
    assert (
        sent["num_frames"],
        sent["height"],
        sent["width"],
        sent["num_inference_steps"],
        sent["guidance_scale"],
    ) == (9, 48, 64, 7, 4.0)
    assert (
        sent["mask"] is None
        and sent["generator"] == ("generator", 11)
        and sent["conditioning_scale"] == 1.0
        and sent["output_type"] == "np"
    )
    assert (
        len(sent["video"]) == 9
        and sent["video"][0].size == (64, 48)
        and len(sent["reference_images"]) == 1
    )  # the player's crop
    assert (
        sent["prompt"] is None
        and sent["negative_prompt"] is None
        and sent["prompt_embeds"].name == "pe"
    )
    assert (
        "embedding",
        "pe",
        "cuda:0",
    ) in a.pipe.moves  # the embeddings were put on the GPU by hand: the pipeline does not
    assert (
        a.pipe.encoded[0]["negative"].startswith("blurry, overexposed")
        and "many people" not in a.pipe.encoded[0]["negative"]
    )
    assert (
        len(frames) == 9
        and frames[0].shape == (48, 64, 3)
        and frames[0].dtype == np.uint8
        and frames[0][0, 0, 0] == 128
    )
    both = WanVaceAdapter(FakeRT(), WAN_VACE_1_3B, references="both")
    assert (
        len(both.reference_images(j)) == 2
        and len(WanVaceAdapter(FakeRT(), WAN_VACE_1_3B, references="first").reference_images(j))
        == 1
    )
    assert WanVaceAdapter(FakeRT(), WAN_VACE_1_3B, references="none").reference_images(j) == []


def test_a_wan_pipeline_of_another_version_is_told_what_to_upgrade(monkeypatch):
    fake = fake_wan_diffusers()

    class Old(WanPipe):
        def __call__(self, prompt=None, video=None):  # no prompt_embeds, no reference_images ...
            return None

    fake.WanVACEPipeline = Old
    monkeypatch.setattr(adapters, "_diffusers", lambda: fake)
    with pytest.raises(
        EngineError,
        match=r"Old of the installed diffusers takes no .*prompt_embeds.*pip install -U diffusers",
    ):
        WanVaceAdapter(FakeRT(), WAN_VACE_1_3B).load(
            wan_plan(dtype="bf16", vae_dtype="fp32", offload="none")
        )
    fake2 = fake_wan_diffusers()
    del fake2.WanVACEPipeline
    monkeypatch.setattr(adapters, "_diffusers", lambda: fake2)
    with pytest.raises(EngineError, match=r"has no WanVACEPipeline"):
        WanVaceAdapter(FakeRT(), WAN_VACE_1_3B).load(
            wan_plan(dtype="bf16", vae_dtype="fp32", offload="none")
        )


def test_without_diffusers_the_adapters_say_what_to_install(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "diffusers", None)  # an import of it fails
    with pytest.raises(
        EngineError, match=r"diffusers is not installed: pip install 'sportstrack\[gpu\]'"
    ):
        AnimateDiffAdapter(FakeRT(), ANIMATEDIFF).load(plan_with(frames=16))

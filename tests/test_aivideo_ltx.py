"""LTX-2.5 driven by the tracking: the adapter for diffusers' IC-LoRA pipeline, its helpers, and the engine around it.

As for the other adapters, two kinds of test: *contract* tests read the source of ``diffusers`` with ``ast`` (the
installed package, or the tree named by ``DIFFUSERS_SOURCE``) and check every argument, condition field and constant
the adapter relies on; the others give the adapter stand-ins for PyTorch, ``diffusers`` and the Hub and check what it
asks of them.  Nothing here loads LTX-2.5 or runs on a GPU."""

import ast
import json
import sys
import types
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import cv2
import numpy as np
import pytest

from sportstrack.aivideo.engines import adapters
from sportstrack.aivideo.engines.adapters import (
    LTX2_CALL,
    LTX2_CONDITIONS,
    LTX2_ENCODE,
    LtxAdapter,
    latent_index,
    reference_downscale_factor,
)
from sportstrack.aivideo.engines.base import ClipJob, EngineError
from sportstrack.aivideo.engines.families import LTX_2_5, LTX_CONTROL_LORA, LTX_REPO
from sportstrack.aivideo.engines.local import LocalEngine
from sportstrack.aivideo.engines.plan import Hardware, plan
from sportstrack.aivideo.motion import reference_strength

from .test_aivideo_adapters import (
    Emb,
    FakeFromPretrained,
    FakeModule,
    FakeRT,
    diffusers_root,
    needs_source,
    parameters,
)
from .test_aivideo_engines import A100, FakeRuntime, report

LTX_DIR = "pipelines/ltx2"
DISTILLED = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875]

# ------------------------------------------------------------------------------- contracts with diffusers 0.43


def class_fields(root: Path, rel: str, cls: str) -> list[str]:
    tree = ast.parse((root / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return [
                s.target.id
                for s in node.body
                if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
            ]
    raise AssertionError(f"{cls} not found in {rel}")


@needs_source
def test_the_arguments_the_ltx_adapter_passes_exist_in_the_ic_lora_pipeline():
    root = diffusers_root()
    call = parameters(
        root, f"{LTX_DIR}/pipeline_ltx2_ic_lora.py", "LTX2InContextPipeline", "__call__"
    )
    assert set(LTX2_CALL) <= call, set(LTX2_CALL) - call
    encode = parameters(
        root, f"{LTX_DIR}/pipeline_ltx2_ic_lora.py", "LTX2InContextPipeline", "encode_prompt"
    )
    assert set(LTX2_ENCODE) <= encode, set(LTX2_ENCODE) - encode
    init = parameters(
        root, f"{LTX_DIR}/pipeline_ltx2_ic_lora.py", "LTX2InContextPipeline", "__init__"
    )
    assert "prompt_enhancer" in init  # passed as None so it is never loaded


@needs_source
def test_the_conditions_have_the_fields_the_adapter_fills():
    root = diffusers_root()
    assert class_fields(root, f"{LTX_DIR}/pipeline_ltx2_ic_lora.py", "LTX2ReferenceCondition")[
        :2
    ] == list(LTX2_CONDITIONS["LTX2ReferenceCondition"])
    fields = class_fields(root, f"{LTX_DIR}/pipeline_ltx2_condition.py", "LTX2VideoCondition")
    assert set(LTX2_CONDITIONS["LTX2VideoCondition"]) <= set(fields)
    init = (root / LTX_DIR / "__init__.py").read_text(encoding="utf-8")
    assert (
        '"LTX2InContextPipeline", "LTX2ReferenceCondition"' in init
        and '"LTX2VideoCondition"' in init
    )


@needs_source
def test_the_facts_the_adapter_is_built_on_still_hold_in_the_source():
    root = diffusers_root()
    utils = (root / LTX_DIR / "utils.py").read_text(encoding="utf-8")
    tree = ast.parse(utils)
    values = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", "") == "DISTILLED_SIGMA_VALUES" for t in n.targets)
    )
    assert values == DISTILLED  # the 8-step schedule of the distilled model
    assert (
        "def resolve_default_image_crf(" in utils and '"gemma4"' in utils
    )  # CRF follows the text encoder
    src = (root / LTX_DIR / "pipeline_ltx2_ic_lora.py").read_text(encoding="utf-8")
    # a frame condition's index is a latent index, starting at pixel frame 8 (k - 1) + 1 (what `latent_index` mirrors)
    assert "latent_start_idx = condition.index" in src
    assert "start_idx = max((latent_start_idx - 1) * frame_scale_factor + 1, 0)" in src
    # guidance is switched on by the audio scales as well as by the video ones: why all six are set to "off"
    assert "return (self._guidance_scale > 1.0) or (self._audio_guidance_scale > 1.0)" in src
    assert "return (self._stg_scale > 0.0) or (self._audio_stg_scale > 0.0)" in src
    assert "return (self._modality_scale > 1.0) or (self._audio_modality_scale > 1.0)" in src
    # the reference video is read at height // factor: the factor is not taken from the LoRA by itself
    assert "ref_height = height // reference_downscale_factor" in src
    assert '_optional_components = ["audio_scheduler", "processor", "prompt_enhancer"]' in src
    lora = (root / "loaders" / "lora_pipeline.py").read_text(encoding="utf-8")
    block = lora[lora.index("class LTX2LoraLoaderMixin") :]
    block = block[: block.index("\nclass ", 10)]
    assert "def load_lora_weights(" in block and "def fuse_lora(" in block
    assert "def unload_lora_weights(" in (root / "loaders" / "lora_base.py").read_text(
        encoding="utf-8"
    )


# ------------------------------------------------------------------------------- the helpers


def test_a_frame_is_put_on_the_latent_frame_that_starts_nearest_to_it():
    assert [latent_index(f) for f in (0, 1, 9, 17, 49)] == [0, 1, 2, 3, 7]  # exact
    assert latent_index(8) == 2 and latent_index(10) == 2 and latent_index(-3) == 0  # nearest


def test_the_reference_size_comes_from_the_loras_metadata_else_its_name(tmp_path, monkeypatch):
    union = tmp_path / LTX_CONTROL_LORA[1]
    union.write_bytes(b"\0")
    assert (
        reference_downscale_factor(union) == 2
    )  # "ref0.5" in the name (no metadata can be read here)
    assert reference_downscale_factor(tmp_path / "control.safetensors") == 1

    class SafeOpen:
        def __init__(self, path, framework):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def metadata(self):
            return {"reference_downscale_factor": "4"}

    monkeypatch.setitem(sys.modules, "safetensors", SimpleNamespace(safe_open=SafeOpen))
    assert reference_downscale_factor(union) == 4  # the metadata wins over the name


# ------------------------------------------------------------------------------- the adapter with stand-ins


@dataclass
class RefCond:
    frames: Any
    strength: float = 1.0


@dataclass
class VidCond:
    frames: Any
    index: int = 0
    strength: float = 1.0
    crf: int | None = None


class LtxPipe(FakeFromPretrained):
    registry: ClassVar[list] = []
    called: ClassVar[list] = []

    def __init__(self, **kw):
        super().__init__(**kw)
        self.transformer, self.vae = FakeModule("transformer"), FakeModule("vae")
        self.text_encoder = FakeModule("text_encoder")
        self.text_encoder.config = SimpleNamespace(model_type="gemma4")
        self.tokenizer = object()
        self.components = {
            "transformer": self.transformer,
            "vae": self.vae,
            "text_encoder": self.text_encoder,
        }
        self.registered, self.encoded, self.moves, self.calls, self.lora = [], [], [], [], []

    def register_modules(self, **kw):
        self.registered.append(dict(kw))
        for k, v in kw.items():
            setattr(self, k, v)
            self.components[k] = v

    def load_lora_weights(self, path, adapter_name=None, **kw):
        self.lora.append(("load", path, adapter_name))

    def fuse_lora(
        self, components=None, lora_scale=1.0, safe_fusing=False, adapter_names=None, **kw
    ):
        self.lora.append(("fuse", adapter_names, lora_scale))

    def unload_lora_weights(self):
        self.lora.append(("unload",))

    def encode_prompt(self, prompt=None, negative_prompt=None, do_classifier_free_guidance=True, num_videos_per_prompt=1, prompt_embeds=None, negative_prompt_embeds=None, prompt_attention_mask=None, negative_prompt_attention_mask=None, max_sequence_length=1024, scale_factor=8, device=None, dtype=None):  # fmt: skip
        assert self.text_encoder is not None, (
            "the text encoder must be in the pipeline while it encodes"
        )
        self.encoded.append({"prompt": prompt, "negative": negative_prompt, "cfg": do_classifier_free_guidance, "device": device, "dtype": dtype})  # fmt: skip
        if do_classifier_free_guidance:
            return (
                Emb("pe", self.moves),
                Emb("pm", self.moves),
                Emb("ne", self.moves),
                Emb("nm", self.moves),
            )
        return Emb("pe", self.moves), Emb("pm", self.moves), None, None

    def enable_model_cpu_offload(self, **kw):
        self.calls.append(("model_offload", kw))

    def __call__(self, prompt=None, negative_prompt=None, prompt_embeds=None, prompt_attention_mask=None, negative_prompt_embeds=None, negative_prompt_attention_mask=None, reference_conditions=None, conditions=None, reference_downscale_factor=1, height=512, width=768, num_frames=121, frame_rate=24.0, num_inference_steps=30, sigmas=None, guidance_scale=3.0, stg_scale=1.0, modality_scale=3.0, audio_guidance_scale=7.0, audio_stg_scale=1.0, audio_modality_scale=3.0, generator=None, output_type="pil", return_dict=True):  # fmt: skip
        assert self.text_encoder is None, (
            "the text encoder is kept out of the pipeline while it denoises"
        )
        LtxPipe.called.append(dict(locals()))
        return np.full((1, num_frames, height, width, 3), 0.25, np.float32), "audio"


@pytest.fixture
def fake_ltx(monkeypatch, tmp_path):
    """diffusers (LTX2InContextPipeline, pipelines.ltx2, its utils) and huggingface_hub, as stand-ins."""
    LtxPipe.registry, LtxPipe.called = [], []
    downloads = []

    def hf_hub_download(repo, filename, cache_dir=None, local_files_only=False):
        downloads.append((repo, filename, cache_dir, local_files_only))
        path = tmp_path / "hub" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0")
        return str(path)

    diffusers = types.ModuleType("diffusers")
    diffusers.__version__ = "0.43-fake"
    diffusers.LTX2InContextPipeline = LtxPipe
    pipelines = types.ModuleType("diffusers.pipelines")
    ltx2 = types.ModuleType("diffusers.pipelines.ltx2")
    ltx2.LTX2ReferenceCondition, ltx2.LTX2VideoCondition = RefCond, VidCond
    utils = types.ModuleType("diffusers.pipelines.ltx2.utils")
    utils.DISTILLED_SIGMA_VALUES = list(DISTILLED)
    utils.resolve_default_image_crf = lambda te: (
        18 if getattr(getattr(te, "config", None), "model_type", "") == "gemma4" else 33
    )
    diffusers.pipelines, pipelines.ltx2, ltx2.utils = pipelines, ltx2, utils
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = hf_hub_download
    for name, mod in {"diffusers": diffusers, "diffusers.pipelines": pipelines, "diffusers.pipelines.ltx2": ltx2,
                      "diffusers.pipelines.ltx2.utils": utils, "huggingface_hub": hub}.items():  # fmt: skip
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "safetensors", raising=False)
    return SimpleNamespace(downloads=downloads)


def ltx_plan(**kw):
    return replace(plan("ltx-2.5", Hardware.hypothetical(47.6, (8, 9), 128)), **kw)


MOVEMENT = "Two players in red jerseys run from left to right. The camera slowly circles around the players."


def ltx_job(
    tmp_path, *, first_frame_index=0, quality=0.5, frames=17, size=(256, 128), movement=MOVEMENT
):
    clip = tmp_path / "pack" / "clips" / "clip_001"
    clip.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(clip / "first_frame.png"), np.full((size[1], size[0], 3), 120, np.uint8))
    return ClipJob(
        1, "clip_001", 7, frames, 24.0, size, "A wide shot of a football play.", "blurry", tmp_path / "gen_001.mp4", clip,
        first_frame=clip / "first_frame.png", first_frame_index=first_frame_index, movement=movement, quality=quality,
    )  # fmt: skip


def adapter(**kw):
    return LtxAdapter(FakeRT(), LTX_2_5, **kw)


def test_the_adapter_loads_ltx_2_5_with_the_union_control_lora_fused_and_the_text_encoder_apart(
    fake_ltx,
):
    a = adapter(models_dir="/models")
    p = ltx_plan()
    assert (
        p.fp8 and p.text_on == "cpu" and p.offload == "none" and p.steps == 8 and p.guidance == 1.0
    )
    a.load(p)
    name, repo, kw = LtxPipe.registry[0]
    assert (
        name == "LtxPipe"
        and repo == LTX_REPO
        and kw["prompt_enhancer"] is None
        and kw["torch_dtype"] == "bf16"
    )
    assert kw["cache_dir"] == "/models"
    assert fake_ltx.downloads == [(*LTX_CONTROL_LORA, "/models", False)]
    pipe = a.pipe
    assert [c[0] for c in pipe.lora] == [
        "load",
        "fuse",
        "unload",
    ]  # fused into the weights, then the layers go
    assert pipe.lora[1] == ("fuse", ["control"], 1.0) and pipe.lora[0][1].endswith(
        LTX_CONTROL_LORA[1]
    )
    assert a.reference_factor == 2  # "ref0.5": the skeleton video is read at half the size
    assert (
        a.image_crf == 18
    )  # LTX-2.5's Gemma 4: CRF 18, decided while the encoder is still in the pipeline
    assert (
        pipe.registered[0] == {"text_encoder": None, "tokenizer": None}
        and pipe.text_encoder is None
    )
    assert ("to", "cpu") in a.text_encoder.calls
    assert (
        "fp8",
        {"storage_dtype": "float8_e4m3fn", "compute_dtype": "bf16"},
    ) in pipe.transformer.calls
    assert ("to", "cuda:0") in pipe.transformer.calls  # all on the GPU, as planned


def test_the_model_repo_and_the_control_lora_can_be_chosen(fake_ltx, tmp_path):
    own = tmp_path / "pose-ref0.5.safetensors"
    own.write_bytes(b"\0")
    a = adapter(model_repo="me/LTX-2.5-finetune", control_lora=str(own), offline=True)
    a.load(ltx_plan())
    assert (
        LtxPipe.registry[0][1] == "me/LTX-2.5-finetune"
        and LtxPipe.registry[0][2]["local_files_only"] is True
    )
    assert fake_ltx.downloads == [] and a.pipe.lora[0][1] == str(own)
    b = adapter(control_lora="Someone/Some-IC-LoRA/weights/pose.safetensors")
    assert b.control_lora_file().name == "pose.safetensors"
    assert fake_ltx.downloads[-1][:2] == ("Someone/Some-IC-LoRA", "weights/pose.safetensors")
    with pytest.raises(EngineError, match=r"OWNER/REPO/FILE\.safetensors"):
        adapter(control_lora="not-a-lora").control_lora_file()


def test_a_clip_follows_the_skeletons_from_its_first_frame_with_the_distilled_recipe(
    fake_ltx, tmp_path
):
    a = adapter()
    p = ltx_plan(size=(256, 128), frames=17)
    a.load(p)
    control = [np.full((128, 256, 3), 40 + i, np.uint8) for i in range(17)]
    out = a.generate(ltx_job(tmp_path), p, control)
    assert (
        len(out) == 17
        and out[0].shape == (128, 256, 3)
        and out[0].dtype == np.uint8
        and int(out[0][0, 0, 0]) == 64
    )
    kw = LtxPipe.called[0]
    ref = kw["reference_conditions"][0]
    assert isinstance(ref, RefCond) and len(ref.frames) == 17 and ref.frames[3].size == (256, 128)
    assert ref.strength == pytest.approx(0.85)  # suitability 0.5 -> between 0.7 and 1.0
    (cond,) = kw["conditions"]
    assert isinstance(cond, VidCond) and cond.index == 0 and cond.strength == 1.0 and cond.crf == 18
    assert (
        np.asarray(cond.frames).dtype == np.uint8
    )  # re-compressed at the CRF by the pipeline: must be 8-bit
    assert kw["reference_downscale_factor"] == 2 and (
        kw["height"],
        kw["width"],
        kw["num_frames"],
    ) == (128, 256, 17)
    assert kw["frame_rate"] == 24.0 and kw["sigmas"] == DISTILLED and kw["num_inference_steps"] == 8
    # one forward pass per step: every guidance the pipeline has is off, the audio ones included
    assert (kw["guidance_scale"], kw["stg_scale"], kw["modality_scale"]) == (1.0, 0.0, 1.0)
    assert (kw["audio_guidance_scale"], kw["audio_stg_scale"], kw["audio_modality_scale"]) == (
        1.0,
        0.0,
        1.0,
    )
    assert (
        kw["negative_prompt_embeds"] is None
        and kw["output_type"] == "np"
        and kw["return_dict"] is False
    )
    assert kw["generator"] == ("generator", 7) and kw["prompt_embeds"].name == "pe"
    # the prompt: the pack's, then the movement measured from the tracking, then the camera
    (enc,) = a.pipe.encoded
    assert enc["prompt"] == (
        "A wide shot of a football play. Two players in red jerseys run from left to right. "
        "The camera slowly circles around the players."
    )
    assert enc["cfg"] is False and enc["negative"] is None and enc["device"] == "device(cpu)"


def test_a_chained_clip_puts_the_previous_clips_last_frame_on_the_frame_it_shows(
    fake_ltx, tmp_path
):
    a = adapter()
    p = ltx_plan(size=(256, 128), frames=17)
    a.load(p)
    control = [np.zeros((128, 256, 3), np.uint8)] * 17
    a.generate(ltx_job(tmp_path, first_frame_index=9), p, control)
    assert LtxPipe.called[-1]["conditions"][0].index == 2  # latent 2 starts at frame 9
    a.generate(
        ltx_job(tmp_path, first_frame_index=40), p, control
    )  # beyond the clip: no frame condition
    assert LtxPipe.called[-1]["conditions"] is None
    job = replace(ltx_job(tmp_path), first_frame=None)
    a.generate(job, p, control)
    assert LtxPipe.called[-1]["conditions"] is None


def test_the_prompt_is_encoded_once_where_the_plan_says_and_conditioning_scale_wins(
    fake_ltx, tmp_path
):
    a = adapter(conditioning_scale=0.95)
    p = ltx_plan(size=(256, 128), frames=17, text_on="gpu")
    a.load(p)
    control = [np.zeros((128, 256, 3), np.uint8)] * 17
    a.generate(ltx_job(tmp_path, quality=0.1), p, control)
    a.generate(ltx_job(tmp_path, quality=0.1), p, control)
    assert len(a.pipe.encoded) == 1 and a.pipe.encoded[0]["device"] == "device(cuda:0)"
    assert ("to", "device(cuda:0)") in a.text_encoder.calls and a.text_encoder.calls[-1] == (
        "to",
        "cpu",
    )
    assert LtxPipe.called[-1]["reference_conditions"][0].strength == 0.95


def test_guidance_asked_for_encodes_the_negative_too(fake_ltx, tmp_path):
    a = adapter()
    p = ltx_plan(size=(256, 128), frames=17, guidance=3.0)
    a.load(p)
    a.generate(ltx_job(tmp_path, movement=""), p, [np.zeros((128, 256, 3), np.uint8)] * 17)
    assert a.pipe.encoded[0]["cfg"] is True and a.pipe.encoded[0]["negative"] == "blurry"
    assert (
        a.pipe.encoded[0]["prompt"] == "A wide shot of a football play."
    )  # nothing measured: the pack's prompt
    kw = LtxPipe.called[-1]
    assert kw["guidance_scale"] == 3.0 and kw["negative_prompt_embeds"].name == "ne"
    assert (
        kw["audio_guidance_scale"] == 1.0
    )  # the sound is never guided: the replay keeps only the picture


def test_an_older_diffusers_is_told_what_to_upgrade(fake_ltx, monkeypatch):
    monkeypatch.delattr(sys.modules["diffusers.pipelines.ltx2.utils"], "DISTILLED_SIGMA_VALUES")
    with pytest.raises(EngineError, match=r"DISTILLED_SIGMA_VALUES.*diffusers>=0\.43"):
        adapter().load(ltx_plan())
    monkeypatch.delattr(sys.modules["diffusers"], "LTX2InContextPipeline")
    with pytest.raises(EngineError, match="LTX2InContextPipeline"):
        adapter().load(ltx_plan())


# ------------------------------------------------------------------------------- the engine


LTX_MANIFEST = {
    "output": {"frames_per_clip": 121, "size": [1024, 576], "controls": ["pose", "depth"]}
}


def test_auto_takes_ltx_2_5_for_a_pack_of_its_geometry_and_passes_the_options_on():
    made = []

    class Capture:
        def __init__(self, rt, family, **kw):
            self.family, self.kw = family, kw
            made.append(self)

        def load(self, plan):
            self.plan = plan

        def unload(self):
            pass

    e = LocalEngine(
        detect=lambda: report(A100), runtime_factory=lambda g: FakeRuntime(), ram_gb=256.0,
        adapters={"ltx-2.5": Capture}, model_repo="me/ltx", control_lora="/loras/pose.safetensors",
        conditioning_scale=0.9,
    )  # fmt: skip
    e.start(LTX_MANIFEST)
    assert (
        e.family.key == "ltx-2.5"
        and e.control == "pose"
        and e.plan.frames == 121
        and not e.plan.resized
    )
    kw = made[0].kw
    assert kw["model_repo"] == "me/ltx" and kw["control_lora"] == "/loras/pose.safetensors"
    assert kw["conditioning_scale"] == 0.9 and kw["control"] == "pose"


def test_without_the_main_memory_for_it_ltx_2_5_says_so():
    p = plan("ltx-2.5", Hardware.hypothetical(23.6, (8, 9), 64))
    assert not p.ok and "72 GB of main memory" in p.reason and "wan-vace-1.3b" in p.alternatives
    assert plan("ltx-2.5", Hardware.hypothetical(23.6, (8, 9), 96)).ok
    old = plan("ltx-2.5", Hardware.hypothetical(10.6, (7, 5), 128))
    assert not old.ok and "bfloat16" in old.reason


def test_the_frames_and_sizes_of_ltx_2_5():
    assert LTX_2_5.valid_frames(121) and LTX_2_5.valid_frames(17) and not LTX_2_5.valid_frames(120)
    assert LTX_2_5.nearest_frames(120) == 113 and LTX_2_5.nearest_frames(999) == 241
    p = plan("ltx-2.5", Hardware.hypothetical(79.6, (9, 0), 256), 81, (832, 480))
    assert (
        p.ok and p.size == (832, 448) and p.size[1] // 2 % 32 == 0
    )  # half of it must still suit the decoder
    assert p.vae_dtype == "bf16"  # a 32-bit decoder is not tried for LTX's 6 GB of decoders


def test_a_gated_model_is_explained():
    class GatedRepoError(Exception):
        pass

    e = LocalEngine(detect=lambda: report(A100), runtime_factory=lambda g: FakeRuntime())
    msg = str(e._explain(GatedRepoError("401 Client Error: Cannot access gated repo for url ...")))
    assert "gated" in msg and "huggingface-cli login" in msg and "HF_TOKEN" in msg


def test_the_adapter_module_exports_the_ltx_pieces():
    assert adapters.ADAPTERS["ltx-2.5"] is LtxAdapter
    assert {"LtxAdapter", "latent_index", "reference_downscale_factor", "LTX2_CALL"} <= set(
        adapters.__all__
    )


# ------------------------------------------------------------------------------- a pack run through the engine


def test_each_clip_of_an_ltx_pack_reaches_the_engine_with_its_movement_quality_and_first_frame(
    tmp_path,
):
    from sportstrack.aivideo.engines.base import write_frames
    from sportstrack.aivideo.pack import PackOptions, build_pack
    from sportstrack.aivideo.runner import run_pack

    from .aivideo_helpers import two_people, write_2d_log, write_footage

    specs = two_people(80)
    log, video = write_2d_log(tmp_path / "t.jsonl", specs), write_footage(tmp_path / "v.mp4", specs)
    opts = PackOptions(
        model="ltx-2.5",
        view="source",
        frames=17,
        size=(256, 128),
        overlap=10,
        video=video,
        max_clips=2,
    )
    pack = tmp_path / "pack"
    build_pack(log, pack, opts)
    manifest = json.loads((pack / "manifest.json").read_text())
    clips = manifest["clips"]
    assert len(clips) == 2 and all(c["frames"] == 17 and "motion" in c["files"] for c in clips)
    motion = json.loads((pack / "clips" / clips[0]["name"] / "motion.json").read_text())
    assert motion["format"] == "sportstrack-motion" and motion["parameters"]["players"]

    jobs = []

    class Recorder:
        name = "recorder"

        def describe(self):
            return "recorder"

        def start(self, manifest):
            pass

        def generate(self, job):
            jobs.append(job)
            frames = [np.full((job.size[1], job.size[0], 3), 90, np.uint8)] * job.frames
            write_frames(frames, job.out, job.size, job.fps, comment="test")

        def close(self):
            pass

    run_pack(pack, engine=Recorder(), badge=None)
    first, second = jobs
    assert (
        first.first_frame is not None
        and first.first_frame.name == "first_frame.png"
        and first.first_frame_index == 0
    )
    # the second clip starts from the first one's last frame, which shows its frame overlap - 1
    assert (
        second.first_frame.name == "last_000.png"
        and second.first_frame_index == clips[1]["overlap_frames"] - 1 == 9
    )
    score = clips[0]["suitability"]["score"]
    assert first.quality == pytest.approx(score, abs=1e-3)
    # the movement the tracking measured, from motion.json: the text a command or a workflow gets as {movement}
    assert motion["sentences"] and first.movement == first.values["movement"] == " ".join(
        motion["sentences"]
    )
    assert first.values["strength"] == f"{reference_strength(score):g}"
    assert (
        first.values["view"] == "source"
        and Path(first.values["skeletons"]).name == "skeletons.json"
    )
    assert Path(first.values["motion"]).is_file()
    assert first.values["overlap"] == "0" and second.values["overlap"] == "10"

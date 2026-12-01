"""The pipelines of ``diffusers``, one adapter per family of model: load it the way a plan says, generate a clip.

Everything about ``diffusers`` and ``transformers`` is in this file and imported only when a model is loaded.  The
calls follow the documentation and source of ``diffusers`` 0.43 (checked against it, not run on a GPU here); at load
time the adapter checks that the pipeline of the installed version takes the arguments it is about to be given and
says what to upgrade when it does not.
"""

from __future__ import annotations

import contextlib
import inspect
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..motion import reference_strength
from .base import ClipJob, EngineError, Progress, read_image
from .families import LTX_CONTROL_LORA, Family
from .plan import Plan
from .runtime import TorchRuntime

# what the Wan model card advises against, without the lines that fight a scene full of players
WAN_NEGATIVE = (
    "overexposed, static, blurred details, subtitles, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers"
)

MOTION_ADAPTER = "guoyww/animatediff-motion-adapter-v1-5-3"
ANIMATEDIFF_BASE = "SG161222/Realistic_Vision_V5.1_noVAE"
ANIMATEDIFF_VAE = "stabilityai/sd-vae-ft-mse"
CONTROLNETS = {
    "pose": "lllyasviel/control_v11p_sd15_openpose",
    "depth": "lllyasviel/control_v11f1p_sd15_depth",
}
CLIP_TOKENS = 77

# the keyword arguments each pipeline of diffusers is called with (`tests/test_aivideo_adapters.py` checks them against
# the source of diffusers, and the adapters check them against the installed version when a model is loaded)
ANIMATEDIFF_CALL = (
    "prompt", "negative_prompt", "num_frames", "height", "width", "num_inference_steps", "guidance_scale", "generator",
    "conditioning_frames", "controlnet_conditioning_scale", "decode_chunk_size", "output_type",
)  # fmt: skip
WAN_CALL = (
    "prompt_embeds", "negative_prompt_embeds", "video", "mask", "reference_images", "conditioning_scale", "height", "width",
    "num_frames", "num_inference_steps", "guidance_scale", "generator", "output_type",
)  # fmt: skip
WAN_ENCODE = (
    "prompt",
    "negative_prompt",
    "do_classifier_free_guidance",
    "num_videos_per_prompt",
    "max_sequence_length",
    "device",
    "dtype",
)


# LTX-2.5: the IC-LoRA pipeline, its frame and reference conditions (`diffusers.pipelines.ltx2`)
LTX2_CALL = (
    "prompt_embeds", "prompt_attention_mask", "negative_prompt_embeds", "negative_prompt_attention_mask",
    "reference_conditions", "conditions", "reference_downscale_factor", "height", "width", "num_frames", "frame_rate",
    "num_inference_steps", "sigmas", "guidance_scale", "stg_scale", "modality_scale", "audio_guidance_scale",
    "audio_stg_scale", "audio_modality_scale", "generator", "output_type", "return_dict",
)  # fmt: skip
LTX2_ENCODE = (
    "prompt",
    "negative_prompt",
    "do_classifier_free_guidance",
    "num_videos_per_prompt",
    "max_sequence_length",
    "device",
    "dtype",
)
LTX2_CONDITIONS = {
    "LTX2ReferenceCondition": ("frames", "strength"),
    "LTX2VideoCondition": ("frames", "index", "strength", "crf"),
}
LTX_IMAGE_CRF = 18  # the H.264 quality LTX-2.5's single-frame conditions were trained at (diffusers' LTX2_5_IMAGE_CRF)
LTX_TEMPORAL = 8  # pixel frames per latent frame


def animatediff_kwargs(
    job: ClipJob, plan: Plan, generator: Any, frames: list[Any], scale: float
) -> dict[str, Any]:
    return {
        "prompt": job.prompt, "negative_prompt": job.negative or None, "num_frames": plan.frames, "height": plan.size[1],
        "width": plan.size[0], "num_inference_steps": plan.steps, "guidance_scale": plan.guidance, "generator": generator,
        "conditioning_frames": frames, "controlnet_conditioning_scale": scale, "decode_chunk_size": plan.vae_chunk,
        "output_type": "np",
    }  # fmt: skip


def wan_kwargs(
    plan: Plan,
    generator: Any,
    pe: Any,
    ne: Any,
    video: list[Any],
    refs: list[Any] | None,
    scale: float,
) -> dict[str, Any]:
    return {
        "prompt_embeds": pe, "negative_prompt_embeds": ne, "video": video, "mask": None, "reference_images": refs,
        "conditioning_scale": scale, "height": plan.size[1], "width": plan.size[0], "num_frames": plan.frames,
        "num_inference_steps": plan.steps, "guidance_scale": plan.guidance, "generator": generator, "output_type": "np",
    }  # fmt: skip


def wan_encode_kwargs(prompt: str, negative: str, device: Any, dtype: Any) -> dict[str, Any]:
    return {
        "prompt": prompt, "negative_prompt": negative, "do_classifier_free_guidance": True, "num_videos_per_prompt": 1,
        "max_sequence_length": 512, "device": device, "dtype": dtype,
    }  # fmt: skip


def ltx2_kwargs(
    plan: Plan,
    generator: Any,
    embeds: tuple[Any, Any, Any, Any],
    reference: Any,
    conditions: list[Any] | None,
    reference_factor: int,
    frame_rate: float,
    sigmas: list[float],
) -> dict[str, Any]:
    """The distilled recipe: one forward pass per step.  The pipeline turns on classifier-free, spatio-temporal and
    modality guidance when *either* its video or its audio scale asks for it (and its defaults ask for all three), so
    every one of the six is set to "off" - unless ``plan.guidance`` asks for classifier-free guidance on the video."""
    pe, pm, ne, nm = embeds
    return {
        "prompt_embeds": pe, "prompt_attention_mask": pm, "negative_prompt_embeds": ne, "negative_prompt_attention_mask": nm,
        "reference_conditions": [reference], "conditions": conditions, "reference_downscale_factor": reference_factor,
        "height": plan.size[1], "width": plan.size[0], "num_frames": plan.frames, "frame_rate": frame_rate,
        "num_inference_steps": len(sigmas), "sigmas": list(sigmas), "guidance_scale": plan.guidance, "stg_scale": 0.0,
        "modality_scale": 1.0, "audio_guidance_scale": 1.0, "audio_stg_scale": 0.0, "audio_modality_scale": 1.0,
        "generator": generator, "output_type": "np", "return_dict": False,
    }  # fmt: skip


def ltx2_encode_kwargs(
    prompt: str, negative: str, guided: bool, device: Any, dtype: Any
) -> dict[str, Any]:
    return {
        "prompt": prompt, "negative_prompt": negative if guided else None, "do_classifier_free_guidance": guided,
        "num_videos_per_prompt": 1, "max_sequence_length": 1024, "device": device, "dtype": dtype,
    }  # fmt: skip


def latent_index(frame: int, temporal: int = LTX_TEMPORAL) -> int:
    """The latent frame an LTX-2 frame condition goes on, for pixel frame ``frame``.  diffusers reads a condition's
    ``index`` as a *latent* index: latent 0 is frame 0 and latent k >= 1 starts at frame 8 (k - 1) + 1, so frames 0, 1,
    9, 17 ... are exact and any other goes to the nearest of them."""
    return 0 if frame <= 0 else round((frame - 1) / temporal) + 1


def reference_downscale_factor(lora_file: str | Path) -> int:
    """How many times smaller than the output an IC-LoRA wants its reference video.  diffusers does not read this by
    itself: it is the ``reference_downscale_factor`` of the file's safetensors metadata, or "refX" in its name
    ("ref0.5" -> 2), or 1."""
    name = Path(lora_file).name
    try:
        from safetensors import safe_open

        with safe_open(str(lora_file), framework="pt") as f:
            meta = f.metadata() or {}
        if "reference_downscale_factor" in meta:
            return max(1, round(float(meta["reference_downscale_factor"])))
    except (
        Exception
    ):  # an unreadable header: fall back on the name (the loader reports a damaged file itself)
        pass
    m = re.search(r"ref(\d*\.\d+|\d+)", name)
    if m and float(m.group(1)) > 0:
        return max(1, round(1.0 / float(m.group(1))))
    return 1


def _diffusers() -> Any:
    try:
        import diffusers
    except ImportError as exc:
        raise EngineError(
            "diffusers is not installed: pip install 'sportstrack[gpu]' (after the PyTorch build `sportstrack gpu --install` names)"
        ) from exc
    return diffusers


def _need(module: Any, *names: str) -> None:
    missing = [n for n in names if not hasattr(module, n)]
    if missing:
        raise EngineError(
            f"the installed diffusers {getattr(module, '__version__', '?')} has no {', '.join(missing)}: pip install -U diffusers transformers accelerate"
        )


def _check_call(pipe: Any, names: tuple[str, ...] | list[str]) -> None:
    """The arguments this adapter passes must exist in the pipeline's ``__call__`` of this version of diffusers."""
    params = set(inspect.signature(pipe.__call__).parameters)
    missing = [n for n in names if n not in params]
    if missing:
        raise EngineError(
            f"{type(pipe).__name__} of the installed diffusers takes no {', '.join(missing)}: this adapter was written for diffusers 0.43 - pip install -U diffusers"
        )


def to_uint8(frames: Any) -> list[np.ndarray]:
    """A pipeline's output (frames x height x width x 3, floats 0..1 or integers) -> RGB ``uint8`` frames."""
    arr = np.asarray(frames)
    if arr.dtype != np.uint8:
        arr = np.clip(np.nan_to_num(arr.astype(np.float32), nan=0.0) * 255.0 + 0.5, 0, 255).astype(
            np.uint8
        )
    return [np.ascontiguousarray(f) for f in arr]


def apply_memory_plan(pipe: Any, plan: Plan, rt: TorchRuntime, main_attr: str) -> None:
    """Put the pipeline on the GPU the way ``plan`` says: 8-bit weights, tiled decoding, and where the weights live."""
    torch = rt.torch
    main = getattr(pipe, main_attr)
    if plan.fp8:
        main.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn, compute_dtype=rt.dtype(plan.dtype)
        )
    vae = getattr(pipe, "vae", None)
    if plan.tiling and vae is not None:
        for method in ("enable_tiling", "enable_slicing"):
            # a decoder that cannot be tiled is decoded in one piece (the plan allowed for the chunking)
            with contextlib.suppress(NotImplementedError, AttributeError):
                getattr(vae, method)()
    if plan.offload == "none":
        for comp in pipe.components.values():
            if isinstance(comp, torch.nn.Module):
                comp.to(rt.device)
    elif plan.offload == "model":
        pipe.enable_model_cpu_offload(device=rt.device)
    elif plan.offload == "group":
        pipe.enable_group_offload(
            onload_device=torch.device(rt.device),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=True,
        )
    else:
        pipe.enable_sequential_cpu_offload(device=rt.device)


class Adapter:
    """What every family's adapter is: ``load(plan)``, ``generate(job, plan, control_frames)``, ``unload()``."""

    def __init__(
        self,
        rt: TorchRuntime,
        family: Family,
        *,
        control: str = "pose",
        models_dir: str | None = None,
        offline: bool = False,
        conditioning_scale: float | None = None,
        references: str = "players",
        progress: Progress | None = None,
        model_repo: str | None = None,
        control_lora: str | None = None,
    ) -> None:
        self.rt, self.family, self.control = rt, family, control
        self.model_repo, self.control_lora = model_repo, control_lora
        self.models_dir, self.offline = models_dir, offline
        self.conditioning_scale = conditioning_scale
        self.references = references
        self.say = progress or (lambda _m: None)
        self.pipe: Any = None
        self.text_encoder: Any = (
            None  # (Wan) the text encoder and its tokenizer live outside the pipeline
        )
        self.tokenizer: Any = None
        self.cache: dict[tuple[str, str], tuple[Any, Any]] = {}
        self._warned = False

    def hub(self) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if self.models_dir:
            kw["cache_dir"] = self.models_dir
        if self.offline:
            kw["local_files_only"] = True
        return kw

    def load(self, plan: Plan) -> None:
        raise NotImplementedError

    def generate(
        self, job: ClipJob, plan: Plan, control_frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        raise NotImplementedError

    def unload(self) -> None:
        self.pipe = None
        self.rt.free()


class AnimateDiffAdapter(Adapter):
    """Stable Diffusion 1.5 with AnimateDiff's motion modules and the OpenPose (or depth) ControlNet."""

    def load(self, plan: Plan) -> None:
        d = _diffusers()
        _need(
            d,
            "AnimateDiffControlNetPipeline",
            "ControlNetModel",
            "MotionAdapter",
            "AutoencoderKL",
            "DDIMScheduler",
        )
        if self.control not in CONTROLNETS:
            raise EngineError(
                f"AnimateDiff has a ControlNet for {', '.join(CONTROLNETS)}, not for {self.control!r}"
            )
        dtype, vae_dtype = self.rt.dtype(plan.dtype), self.rt.dtype(plan.vae_dtype)
        self.say(f"loading AnimateDiff + ControlNet ({self.control}) ...")
        adapter = d.MotionAdapter.from_pretrained(MOTION_ADAPTER, torch_dtype=dtype, **self.hub())
        controlnet = d.ControlNetModel.from_pretrained(
            CONTROLNETS[self.control], torch_dtype=dtype, **self.hub()
        )
        vae = d.AutoencoderKL.from_pretrained(ANIMATEDIFF_VAE, torch_dtype=vae_dtype, **self.hub())
        pipe = d.AnimateDiffControlNetPipeline.from_pretrained(
            ANIMATEDIFF_BASE,
            motion_adapter=adapter,
            controlnet=controlnet,
            vae=vae,
            torch_dtype=dtype,
            **self.hub(),
        )
        pipe.scheduler = d.DDIMScheduler.from_config(
            pipe.scheduler.config,
            clip_sample=False,
            timestep_spacing="linspace",
            beta_schedule="linear",
            steps_offset=1,
        )
        if (
            vae_dtype != dtype
        ):  # the pipeline hands the decoder the denoiser's dtype: a 32-bit decoder needs it cast
            decode = pipe.vae.decode
            pipe.vae.decode = lambda z, *a, **k: decode(z.to(vae_dtype), *a, **k)
        if plan.frames > self.family.frames:
            pipe.enable_free_noise(
                context_length=self.family.frames, context_stride=4
            )  # long clips in 16-frame windows
        _check_call(pipe, ANIMATEDIFF_CALL)
        apply_memory_plan(pipe, plan, self.rt, "unet")
        self.pipe = pipe
        self._warned = False

    def generate(
        self, job: ClipJob, plan: Plan, control_frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        from PIL import Image

        pipe = self.pipe
        if not self._warned:
            try:
                n = len(pipe.tokenizer(job.prompt).input_ids)
                if n > CLIP_TOKENS:
                    self.say(
                        f"note: the prompt has {n} tokens and Stable Diffusion reads {CLIP_TOKENS}: the rest is cut - make the pack with --short-prompt"
                    )
            except Exception:
                pass
            self._warned = True
        with self.rt.inference():
            out = pipe(
                **animatediff_kwargs(
                    job, plan, self.rt.generator(job.seed), [Image.fromarray(f) for f in control_frames],
                    1.0 if self.conditioning_scale is None else self.conditioning_scale,
                )
            )  # fmt: skip
        return to_uint8(out.frames[0])


class WanVaceAdapter(Adapter):
    """Wan 2.1 VACE (1.3B or 14B): the control video goes in as the source video, the first frame and the players'
    crops as reference images.  The text encoder is held apart and runs where the plan says, once per prompt."""

    def load(self, plan: Plan) -> None:
        d = _diffusers()
        _need(d, "WanVACEPipeline", "AutoencoderKLWan", "UniPCMultistepScheduler")
        repo = self.family.component("main").repo  # type: ignore[union-attr]
        dtype, vae_dtype = self.rt.dtype(plan.dtype), self.rt.dtype(plan.vae_dtype)
        self.say(f"loading {self.family.title} ({repo}) ...")
        vae = d.AutoencoderKLWan.from_pretrained(
            repo, subfolder="vae", torch_dtype=vae_dtype, **self.hub()
        )
        pipe = d.WanVACEPipeline.from_pretrained(repo, vae=vae, torch_dtype=dtype, **self.hub())
        flow_shift = 5.0 if max(plan.size) >= 1024 else 3.0  # 5.0 for 720p, 3.0 for 480p
        pipe.scheduler = d.UniPCMultistepScheduler.from_config(
            pipe.scheduler.config, flow_shift=flow_shift
        )
        _check_call(pipe, WAN_CALL)
        self.text_encoder, self.tokenizer = pipe.text_encoder, pipe.tokenizer
        pipe.register_modules(
            text_encoder=None, tokenizer=None
        )  # the text encoder lives outside the pipeline: its 11 GB are never on the GPU with the denoiser
        self.text_encoder.to("cpu")
        apply_memory_plan(pipe, plan, self.rt, "transformer")
        self.pipe = pipe
        self.cache = {}

    def embeddings(self, prompt: str, negative: str, plan: Plan) -> tuple[Any, Any]:
        """The prompt's embeddings (cached): on the GPU if the plan says it holds the encoder, else on the CPU."""
        key = (prompt, negative)
        if key in self.cache:
            return self.cache[key]
        torch, pipe = self.rt.torch, self.pipe
        on_gpu = plan.text_on == "gpu"
        device = torch.device(self.rt.device if on_gpu else "cpu")
        pipe.register_modules(text_encoder=self.text_encoder, tokenizer=self.tokenizer)
        try:
            if on_gpu:
                self.text_encoder.to(device)
            with torch.no_grad():
                pe, ne = pipe.encode_prompt(
                    **wan_encode_kwargs(prompt, negative, device, self.rt.dtype(plan.dtype))
                )
        finally:
            pipe.register_modules(text_encoder=None, tokenizer=None)
            if on_gpu:
                self.text_encoder.to("cpu")
                self.rt.free()
        self.cache[key] = (pe.to("cpu"), ne.to("cpu"))
        return self.cache[key]

    def generate(
        self, job: ClipJob, plan: Plan, control_frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        from PIL import Image

        negative = ", ".join(x for x in (job.negative, WAN_NEGATIVE) if x)
        pe, ne = self.embeddings(job.prompt, negative, plan)
        refs = self.reference_images(job)
        with self.rt.inference():
            out = self.pipe(
                **wan_kwargs(
                    plan, self.rt.generator(job.seed), pe.to(self.rt.device), ne.to(self.rt.device),
                    [Image.fromarray(f) for f in control_frames], refs or None,
                    1.0 if self.conditioning_scale is None else self.conditioning_scale,
                )
            )  # fmt: skip
        return to_uint8(out.frames[0])

    def reference_images(self, job: ClipJob) -> list[Any]:
        from PIL import Image

        paths: list[Any] = []
        if self.references in ("first", "both") and job.first_frame is not None:
            paths.append(job.first_frame)
        if self.references in ("players", "both"):
            paths += list(job.references[:3])
        return [Image.fromarray(read_image(p)) for p in paths]

    def unload(self) -> None:
        self.text_encoder = self.tokenizer = None
        self.cache = {}
        super().unload()


class LtxAdapter(Adapter):
    """LTX-2.5 (distilled) with an IC-LoRA for control.  The pack's skeleton video - the YOLO tracking drawn in the
    OpenPose style - is the IC-LoRA's reference; the footage's first frame (or the previous clip's last frame, put on the
    frame it shows) is a frame condition; the prompt is the pack's plus the movement measured from the tracking; how
    closely the skeletons are followed comes from how well the clip was tracked.  The text encoder (Gemma 4, ~24 GB) is
    held apart and runs where the plan says, once per prompt."""

    reference_factor = 1
    image_crf = LTX_IMAGE_CRF

    def load(self, plan: Plan) -> None:
        d = _diffusers()
        _need(d, "LTX2InContextPipeline")
        ltx = _ltx2()
        repo = self.model_repo or self.family.component("main").repo  # type: ignore[union-attr]
        self.say(f"loading {self.family.title} ({repo}) ...")
        pipe = d.LTX2InContextPipeline.from_pretrained(
            repo, torch_dtype=self.rt.dtype(plan.dtype), prompt_enhancer=None, **self.hub()
        )  # (the prompt enhancer is an optional second Gemma: never used here, never loaded)
        lora = self.control_lora_file()
        self.reference_factor = reference_downscale_factor(lora)
        self.say(f"control: {lora.name} (reference at 1/{self.reference_factor} of the size)")
        pipe.load_lora_weights(str(lora), adapter_name="control")
        # into the weights: no LoRA cost at every step, and the 8-bit storage of the plan applies to it as well
        pipe.fuse_lora(adapter_names=["control"], lora_scale=1.0)
        pipe.unload_lora_weights()
        _check_call(pipe, LTX2_CALL)
        if plan.steps != len(ltx.DISTILLED_SIGMA_VALUES):
            self.say(
                f"note: distilled LTX-2.5 runs its own {len(ltx.DISTILLED_SIGMA_VALUES)}-step schedule; --steps is not used"
            )
        self.text_encoder, self.tokenizer = pipe.text_encoder, pipe.tokenizer
        # the CRF of image conditions follows the text encoder's generation; with the encoder held apart the pipeline
        # could not tell, so it is decided here, the way diffusers does
        self.image_crf = ltx.resolve_default_image_crf(self.text_encoder)
        pipe.register_modules(text_encoder=None, tokenizer=None)
        self.text_encoder.to("cpu")
        apply_memory_plan(pipe, plan, self.rt, "transformer")
        self.pipe, self.ltx = pipe, ltx
        self.cache = {}

    def control_lora_file(self) -> Path:
        """The IC-LoRA: a local ``.safetensors`` file, or ``OWNER/REPO/FILE.safetensors`` on Hugging Face (downloaded
        once, then taken from the cache)."""
        spec = self.control_lora or "/".join(LTX_CONTROL_LORA)
        local = Path(spec).expanduser()
        if local.is_file():
            return local
        parts = spec.split("/")
        if len(parts) < 3 or not spec.endswith(".safetensors"):
            raise EngineError(
                f"--control-lora wants a .safetensors file or OWNER/REPO/FILE.safetensors on Hugging Face, not {spec!r}"
            )
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                "/".join(parts[:2]),
                "/".join(parts[2:]),
                cache_dir=self.models_dir,
                local_files_only=self.offline,
            )
        )

    def embeddings(self, prompt: str, negative: str, plan: Plan) -> tuple[Any, Any, Any, Any]:
        """The prompt's embeddings and attention mask (and the negative's when guided), cached: encoded on the GPU if
        the plan says it holds the encoder, else on the CPU."""
        guided = plan.guidance > 1.0
        key = (prompt, negative if guided else "")
        if key in self.cache:
            return self.cache[key]
        torch, pipe = self.rt.torch, self.pipe
        on_gpu = plan.text_on == "gpu"
        device = torch.device(self.rt.device if on_gpu else "cpu")
        pipe.register_modules(text_encoder=self.text_encoder, tokenizer=self.tokenizer)
        try:
            if on_gpu:
                self.text_encoder.to(device)
            with torch.no_grad():
                out = pipe.encode_prompt(
                    **ltx2_encode_kwargs(
                        prompt, negative, guided, device, self.rt.dtype(plan.dtype)
                    )
                )
        finally:
            pipe.register_modules(text_encoder=None, tokenizer=None)
            if on_gpu:
                self.text_encoder.to("cpu")
                self.rt.free()
        self.cache[key] = tuple(None if x is None else x.to("cpu") for x in out)
        return self.cache[key]

    def generate(
        self, job: ClipJob, plan: Plan, control_frames: list[np.ndarray]
    ) -> list[np.ndarray]:
        from PIL import Image

        ltx, device = self.ltx, self.rt.device
        # the pack's prompt, then the movement the tracking measured (the runner's {movement})
        prompt = " ".join(s for s in (job.prompt.strip(), job.movement) if s)
        embeds = tuple(
            None if x is None else x.to(device) for x in self.embeddings(prompt, job.negative, plan)
        )
        reference = ltx.LTX2ReferenceCondition(
            frames=[Image.fromarray(f) for f in control_frames],
            strength=reference_strength(job.quality, self.conditioning_scale),
        )
        conditions = None
        if job.first_frame is not None and job.first_frame_index < plan.frames:
            conditions = [
                ltx.LTX2VideoCondition(
                    frames=Image.fromarray(
                        read_image(job.first_frame)
                    ),  # uint8: it is re-compressed at the CRF
                    index=latent_index(job.first_frame_index),
                    strength=1.0,
                    crf=self.image_crf,
                )
            ]
        with self.rt.inference():
            video, _audio = self.pipe(
                **ltx2_kwargs(
                    plan,
                    self.rt.generator(job.seed),
                    embeds,
                    reference,
                    conditions,
                    self.reference_factor,
                    job.fps,
                    ltx.DISTILLED_SIGMA_VALUES,
                )
            )  # fmt: skip  (LTX-2.5 makes sound with the picture; the replay keeps the picture)
        return to_uint8(video[0])

    def unload(self) -> None:
        self.text_encoder = self.tokenizer = None
        self.cache = {}
        super().unload()


def _ltx2() -> Any:
    """What the LTX-2.5 adapter needs of ``diffusers.pipelines.ltx2`` (there since diffusers 0.43)."""
    try:
        from diffusers.pipelines import ltx2
        from diffusers.pipelines.ltx2 import utils
    except ImportError as exc:
        raise EngineError(
            f"this diffusers has no LTX-2 pipelines ({exc}): pip install -U 'diffusers>=0.43'"
        ) from exc
    missing = [n for n in ("LTX2ReferenceCondition", "LTX2VideoCondition") if not hasattr(ltx2, n)]
    missing += [
        n for n in ("DISTILLED_SIGMA_VALUES", "resolve_default_image_crf") if not hasattr(utils, n)
    ]
    if missing:
        raise EngineError(
            f"the installed diffusers has no {', '.join(missing)}: pip install -U 'diffusers>=0.43'"
        )

    return SimpleNamespace(
        LTX2ReferenceCondition=ltx2.LTX2ReferenceCondition,
        LTX2VideoCondition=ltx2.LTX2VideoCondition,
        DISTILLED_SIGMA_VALUES=tuple(utils.DISTILLED_SIGMA_VALUES),
        resolve_default_image_crf=utils.resolve_default_image_crf,
    )


ADAPTERS: dict[str, type[Adapter]] = {
    "animatediff": AnimateDiffAdapter,
    "wan-vace-1.3b": WanVaceAdapter,
    "wan-vace-14b": WanVaceAdapter,
    "ltx-2.5": LtxAdapter,
}

__all__ = [
    "ADAPTERS",
    "LTX2_CALL",
    "LTX2_CONDITIONS",
    "LTX2_ENCODE",
    "Adapter",
    "AnimateDiffAdapter",
    "LtxAdapter",
    "WanVaceAdapter",
    "apply_memory_plan",
    "latent_index",
    "ltx2_kwargs",
    "reference_downscale_factor",
    "to_uint8",
]

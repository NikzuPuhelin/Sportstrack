"""The pipelines of ``diffusers``, one adapter per family of model: load it the way a plan says, generate a clip.

Everything about ``diffusers`` and ``transformers`` is in this file and imported only when a model is loaded.  The
calls follow the documentation and source of ``diffusers`` 0.43 (checked against it, not run on a GPU here); at load
time the adapter checks that the pipeline of the installed version takes the arguments it is about to be given and
says what to upgrade when it does not.
"""

from __future__ import annotations

import contextlib
import inspect
from typing import Any

import numpy as np

from .base import ClipJob, EngineError, Progress, read_image
from .families import Family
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


def apply_memory_plan(
    pipe: Any, plan: Plan, rt: TorchRuntime, main_attr: str, *, text_stays_out: bool = False
) -> None:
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
    ) -> None:
        self.rt, self.family, self.control = rt, family, control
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


ADAPTERS: dict[str, type[Adapter]] = {
    "animatediff": AnimateDiffAdapter,
    "wan-vace-1.3b": WanVaceAdapter,
    "wan-vace-14b": WanVaceAdapter,
}

__all__ = [
    "ADAPTERS",
    "Adapter",
    "AnimateDiffAdapter",
    "WanVaceAdapter",
    "apply_memory_plan",
    "to_uint8",
]

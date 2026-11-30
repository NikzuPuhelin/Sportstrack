"""The video models the local engine can run, and how much memory each one takes.

A *family* is a model and the pipeline of ``diffusers`` that runs it.  For the planner a family is a list of
components with their size in memory in 16 bits and two activation costs (what the main model and the picture
decoder need per megapixel of picture per frame).  The numbers are estimates from the models' public descriptions
(parameter counts, the memory their model cards quote) and are good to about 30 %: the engine does not trust them -
it steps down to a more frugal plan when the GPU runs out of memory anyway.

The repositories are the ones the ``diffusers`` documentation names for these pipelines.  A model's licence is the
licence of the model: read it before generating anything you publish.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Component:
    name: str  # the attribute of the pipeline: "transformer", "text_encoder" ...
    role: str  # "main" (the denoiser), "text", "vae", "control" or "other"
    gb: float  # size in memory in 16 bits
    repo: str
    subfolder: str = ""
    cls: str = ""  # the diffusers / transformers class that loads it, for the engine


@dataclass(frozen=True)
class Family:
    key: str
    title: str
    kind: str  # "unet" (Stable Diffusion with motion modules) or "dit" (a diffusion transformer)
    controls: tuple[str, ...]  # the control videos of a pack it takes
    components: tuple[Component, ...]
    frame_rule: str  # "any" or "4n+1"
    frames: int  # what it is trained on
    max_frames: int
    size: tuple[int, int]  # native picture size (width, height)
    multiple: int  # width and height must be multiples of this
    act_gb_per_mpf: float  # the denoiser's activations: GB per megapixel per frame, in 16 bits
    vae_gb_per_mpf: float  # the picture decoder's peak: the same, for the frames it decodes at once
    vae_chunk: int  # frames the decoder takes at once when memory is not a worry
    steps: int
    guidance: float
    needs_bf16: bool  # trained in bfloat16 and overflows in float16
    license: str
    download_gb: float
    notes: str

    def component(self, role: str) -> Component | None:
        return next((c for c in self.components if c.role == role), None)

    def gb(self, *roles: str) -> float:
        return sum(c.gb for c in self.components if c.role in roles)

    @property
    def weights_gb(self) -> float:
        return sum(c.gb for c in self.components)

    def valid_frames(self, n: int) -> bool:
        return n >= 1 and (self.frame_rule == "any" or (n - 1) % 4 == 0)

    def nearest_frames(self, n: int) -> int:
        n = max(1, min(int(n), self.max_frames))
        return n if self.frame_rule == "any" else max(1, (n - 1) // 4 * 4 + 1)


ANIMATEDIFF = Family(
    key="animatediff",
    title="AnimateDiff + ControlNet (Stable Diffusion 1.5)",
    kind="unet",
    controls=("pose", "depth"),
    components=(
        Component(
            "unet",
            "main",
            2.6,
            "SG161222/Realistic_Vision_V5.1_noVAE",
            "unet",
            "UNet2DConditionModel",
        ),
        Component(
            "motion_adapter",
            "other",
            0.0,
            "guoyww/animatediff-motion-adapter-v1-5-3",
            "",
            "MotionAdapter",
        ),  # inside the 2.6
        Component(
            "controlnet",
            "control",
            0.72,
            "lllyasviel/control_v11p_sd15_openpose",
            "",
            "ControlNetModel",
        ),
        Component(
            "text_encoder",
            "text",
            0.25,
            "SG161222/Realistic_Vision_V5.1_noVAE",
            "text_encoder",
            "CLIPTextModel",
        ),
        Component("vae", "vae", 0.17, "stabilityai/sd-vae-ft-mse", "", "AutoencoderKL"),
    ),
    frame_rule="any",
    frames=16,
    max_frames=64,
    size=(512, 512),
    multiple=8,
    act_gb_per_mpf=0.6,
    vae_gb_per_mpf=1.3,
    vae_chunk=16,
    steps=25,
    guidance=7.5,
    needs_bf16=False,
    license="CreativeML OpenRAIL-M (Stable Diffusion 1.5 and Realistic Vision), AnimateDiff and ControlNet: Apache-2.0 / CreativeML OpenRAIL-M",
    download_gb=8.0,
    notes="Runs on small GPUs (about 8 GB for 16 frames at 512x512, less with offloading). 16-frame windows: longer clips use "
    "FreeNoise. Pictures have SD 1.5's detail - use a follow view so few players fill the frame.",
)

_WAN_VAE = Component("vae", "vae", 0.25, "", "vae", "AutoencoderKLWan")


def _wan(
    key: str,
    title: str,
    transformer_gb: float,
    repo: str,
    act: float,
    size: tuple[int, int],
    dl: float,
) -> Family:
    return Family(
        key=key,
        title=title,
        kind="dit",
        controls=("pose", "depth", "boxes", "proxy", "trail"),
        components=(
            Component(
                "transformer",
                "main",
                transformer_gb,
                repo,
                "transformer",
                "WanVACETransformer3DModel",
            ),
            Component("text_encoder", "text", 11.4, repo, "text_encoder", "UMT5EncoderModel"),
            Component("vae", "vae", _WAN_VAE.gb, repo, "vae", "AutoencoderKLWan"),
        ),
        frame_rule="4n+1",
        frames=81,
        max_frames=81,
        size=size,
        multiple=16,
        act_gb_per_mpf=act,
        vae_gb_per_mpf=0.1,
        vae_chunk=81,
        steps=30,
        guidance=5.0,
        needs_bf16=True,
        license="Apache-2.0 (Wan 2.1)",
        download_gb=dl,
        notes="The control video goes in as VACE's source video; a first frame and the players' reference crops as reference "
        "images. The 11 GB text encoder runs on the CPU on cards that cannot hold it.",
    )


WAN_VACE_1_3B = _wan(
    "wan-vace-1.3b",
    "Wan 2.1 VACE 1.3B",
    3.4,
    "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
    0.12,
    (832, 480),
    16.0,
)
WAN_VACE_14B = _wan(
    "wan-vace-14b",
    "Wan 2.1 VACE 14B",
    33.6,
    "Wan-AI/Wan2.1-VACE-14B-diffusers",
    0.20,
    (832, 480),  # 1280x720 also works (and wants much more memory)
    46.0,
)

FAMILIES: dict[str, Family] = {f.key: f for f in (ANIMATEDIFF, WAN_VACE_1_3B, WAN_VACE_14B)}

# what `pack --model` should be for a family (the clip geometry of the pack)
PACK_PROFILE = {
    "animatediff": "animatediff-sd15",
    "wan-vace-1.3b": "wan-vace",
    "wan-vace-14b": "wan-vace",
}


def get_family(key: str) -> Family:
    if key not in FAMILIES:
        raise ValueError(f"unknown model family {key!r}; known: {', '.join(FAMILIES)}")
    return FAMILIES[key]


__all__ = [
    "ANIMATEDIFF",
    "FAMILIES",
    "PACK_PROFILE",
    "WAN_VACE_1_3B",
    "WAN_VACE_14B",
    "Component",
    "Family",
    "get_family",
]

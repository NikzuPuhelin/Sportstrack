"""What each family of video models wants: clip length, frame rate, picture size - and which control it takes.

Video models are trained on clips of one length and one frame rate, and their autoencoders need the picture to
be a multiple of some number of pixels, so a replay has to be cut to measure.  The numbers below are the
defaults of each model's public release (verify against the model card you use - checkpoints and wrappers
differ); every one can be overridden on the command line (``--frames``, ``--fps``, ``--size``).

``controls`` are the kinds of :mod:`.render` pictures the family can be conditioned on.  A model that takes
none (``proxy`` only) is used as a video-to-video restyle: the previs picture goes in, a photoreal one comes out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Size = tuple[int, int]


@dataclass(frozen=True)
class Profile:
    name: str
    title: str
    fps: float
    frames: int  # clip length in frames
    frame_rule: str  # "4n+1" | "8n+1" | "fixed" | "any"
    sizes: tuple[Size, ...]  # preferred (width, height), landscape; portrait is the same swapped
    multiple: int  # width and height must be multiples of this
    controls: tuple[str, ...]  # the control pictures it can use, best first
    overlap: int  # frames shared with the previous clip when clips are chained
    notes: str

    # ------------------------------------------------------------------ frames
    def valid_frames(self, n: int) -> bool:
        if self.frame_rule == "4n+1":
            return n >= 1 and (n - 1) % 4 == 0
        if self.frame_rule == "8n+1":
            return n >= 1 and (n - 1) % 8 == 0
        if self.frame_rule == "fixed":
            return n == self.frames
        return n >= 1

    def nearest_frames(self, n: int) -> int:
        """The largest valid clip length that is at most ``n`` (at least the smallest valid one)."""
        n = max(int(n), 1)
        if self.frame_rule == "4n+1":
            return max(1, ((n - 1) // 4) * 4 + 1)
        if self.frame_rule == "8n+1":
            return max(1, ((n - 1) // 8) * 8 + 1)
        if self.frame_rule == "fixed":
            return self.frames
        return n

    # ------------------------------------------------------------------ size
    def fit_size(self, source: Size) -> Size:
        """The model's size that has about the shape of ``source`` and is nearest to its size (portrait sources get
        portrait sizes)."""
        w, h = source
        if not self.sizes:
            m = self.multiple
            scale = min(1.0, 1280.0 / max(w, h))
            return max(m, int(w * scale) // m * m), max(m, int(h * scale) // m * m)
        landscape = w >= h
        cands = list(self.sizes) if landscape else [(b, a) for a, b in self.sizes]
        target = math.log(w / h)
        near = [
            s for s in cands if abs(math.log(s[0] / s[1]) - target) < 0.08
        ]  # about the source's shape
        pool = near or [min(cands, key=lambda s: abs(math.log(s[0] / s[1]) - target))]
        return min(
            pool, key=lambda s: abs(math.log(s[0] * s[1] / (w * h)))
        )  # the one nearest its size

    def check_size(self, size: Size) -> Size:
        w, h = size
        if w % self.multiple or h % self.multiple:
            raise ValueError(
                f"{self.name}: width and height must be multiples of {self.multiple}, not {w}x{h}"
            )
        return w, h

    def to_dict(self) -> dict:
        return {
            "name": self.name, "title": self.title, "fps": self.fps, "frames": self.frames,
            "frame_rule": self.frame_rule, "sizes": [list(s) for s in self.sizes], "multiple": self.multiple,
            "controls": list(self.controls), "overlap": self.overlap, "notes": self.notes,
        }  # fmt: skip


_ALL = ("pose", "depth", "boxes", "trail", "proxy", "topdown")

PROFILES: dict[str, Profile] = {
    p.name: p
    for p in (
        Profile(
            "wan-vace", "Wan 2.1 VACE (all-in-one video creation and editing)", 16.0, 81, "4n+1",
            ((832, 480), (1280, 720)), 16, ("pose", "depth", "boxes", "proxy", "trail"), 8,
            "One model for pose, depth, layout and video-to-video: the control video goes in as the source video "
            "(with a mask), reference images fix the look of players and place. Extend a replay by feeding the last "
            "frames of the previous clip.",
        ),
        Profile(
            "cogvideox-fun-control", "CogVideoX-Fun control (pose / depth)", 8.0, 49, "4n+1", ((720, 480),), 16,
            ("pose", "depth"), 0,
            "CogVideoX-5B geometry (49 frames at 8 fps, 720x480). The Fun control variants take a pose or depth "
            "video next to the prompt.",
        ),
        Profile(
            "ltx-video", "LTX-Video (control LoRAs)", 24.0, 121, "8n+1", ((768, 512), (704, 480)), 32,
            ("pose", "depth", "proxy"), 9,
            "Fast, 24 fps, frames in steps of 8 (+1). Pose and depth control come as control LoRAs; a previs also "
            "works for video-to-video.",
        ),
        Profile(
            "ltx-2.5", "LTX-2.5 (distilled) + Union Control IC-LoRA", 24.0, 121, "8n+1",
            ((1024, 576), (1216, 704), (768, 512)), 64, ("pose", "depth"), 10,
            "What `aivideo run --engine local --family ltx-2.5` generates: 24 fps, frames in steps of 8 (+1), sizes in "
            "multiples of 64 (the control LoRA reads the skeleton video at half size). An overlap of 10 frames puts the "
            "previous clip's last frame exactly on a frame LTX can be conditioned on.",
        ),
        Profile(
            "hunyuanvideo", "HunyuanVideo (video-to-video)", 24.0, 129, "4n+1", ((1280, 720), (960, 544)), 16,
            ("proxy",), 5,
            "No pose control in the base model: use the previs picture as a video-to-video input and let the prompt "
            "paint it. Check the licence for your region before use.",
        ),
        Profile(
            "animatediff-sd15", "AnimateDiff + ControlNet (Stable Diffusion 1.5)", 8.0, 16, "any",
            ((768, 512), (512, 512)), 8, ("pose", "depth", "boxes"), 4,
            "16-frame windows at 8 fps with the OpenPose / depth ControlNets of SD 1.5; a longer clip is made of "
            "overlapping windows (FreeNoise in diffusers, the context windows of the ComfyUI wrappers), so any length "
            "is valid. Small pictures: crop to a few players.",
        ),
        Profile(
            "restyle", "Hosted video-to-video restyle tools", 24.0, 121, "any", ((1280, 720),), 2,
            ("proxy",), 0,
            "Services that take a video and a prompt and return a restyled video: give them the previs picture and "
            "describe the real thing. They take no pose control; clip length and size limits are theirs.",
        ),
        Profile(
            "generic", "Any model (set --frames / --fps / --size)", 24.0, 97, "any", (), 16, _ALL, 0,
            "Neutral defaults: 24 fps, 97 frames, the source's size rounded to a multiple of 16 (at most 1280).",
        ),
    )
}  # fmt: skip


def get_profile(name: str) -> Profile:
    key = (name or "generic").lower()
    if key not in PROFILES:
        raise ValueError(f"unknown model profile {name!r}; known: {', '.join(PROFILES)}")
    return PROFILES[key]


def custom_profile(
    base: Profile, frames: int | None = None, fps: float | None = None, overlap: int | None = None
) -> Profile:
    """``base`` with the clip length, frame rate or overlap changed (the frame rule still applies)."""
    from dataclasses import replace

    out = replace(
        base,
        frames=frames or base.frames,
        fps=fps or base.fps,
        overlap=base.overlap if overlap is None else overlap,
    )
    if not out.valid_frames(out.frames):
        raise ValueError(
            f"{base.name}: {out.frames} frames is not valid ({base.frame_rule}); try {base.nearest_frames(out.frames)}"
        )
    if out.overlap >= out.frames:
        raise ValueError("the overlap must be shorter than the clip")
    return out


# ----------------------------------------------------------------------------- cutting a replay into clips


@dataclass(frozen=True)
class ClipPlan:
    index: int
    t0: float  # tracking time of the clip's first frame (seconds on the log's timeline)
    t1: float  # tracking time covered (one frame past the last)
    frames: int
    valid_frames: int  # frames with tracking behind them (the rest hold the last picture)
    overlap: int  # frames shared with the previous clip


def plan_clips(
    t_start: float, t_end: float, profile: Profile, speed: float = 1.0, max_clips: int | None = None
) -> list[ClipPlan]:
    """Cut ``[t_start, t_end)`` of tracking time into clips of the profile's length.

    Clip ``k`` starts ``(frames - overlap)`` output frames after clip ``k - 1`` and shows ``speed`` seconds of
    tracking per second of video (0.5 = half speed).  The last clip is moved back so that it is full (it then
    shares more with the one before); a span shorter than one clip gives one clip whose tail holds the final
    picture (``valid_frames`` says how much is real)."""
    if t_end <= t_start:
        raise ValueError("the window is empty")
    if speed <= 0:
        raise ValueError("speed must be positive")
    n, fps = profile.frames, profile.fps
    span_frames = (t_end - t_start) / speed * fps  # output frames the whole span makes
    if span_frames <= n:
        valid = max(1, min(n, round(span_frames)))
        return [ClipPlan(0, t_start, t_start + n * speed / fps, n, valid, 0)]
    step = n - profile.overlap
    # enough clips to reach the end of the span; an uncovered tail of half a frame or less (or float noise) is no clip
    count = 1 + max(0, math.ceil((span_frames - 0.5 - n) / step))
    starts = [
        min(k * step, span_frames - n) for k in range(count)
    ]  # the last is moved back to end with the span
    clips: list[ClipPlan] = []
    for k, s in enumerate(starts):
        t0 = t_start + s * speed / fps
        shared = 0 if k == 0 else max(0, round(starts[k - 1] + n - s))
        clips.append(ClipPlan(k, t0, t0 + n * speed / fps, n, n, shared))
    return clips[:max_clips] if max_clips is not None else clips


__all__ = ["PROFILES", "ClipPlan", "Profile", "custom_profile", "get_profile", "plan_clips"]

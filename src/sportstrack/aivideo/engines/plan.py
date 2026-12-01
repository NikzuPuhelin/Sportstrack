"""Fit a video model to a GPU: which precision, which offloading, where the text encoder runs - and what to do when
the memory is still not enough.

Memory use is estimated per *phase* (the text encoder, the denoiser, the picture decoder) from the sizes in
:mod:`.families`; offloading changes which phases' weights are on the GPU at once.  The candidates of a model on a
GPU are listed from the most capable (everything on the GPU, full-size picture) to the most frugal (one layer on
the GPU at a time, a smaller picture); the plan is the first one that fits the free memory, and when the engine runs
out of memory anyway (the estimates are good to about 30 %) it takes the next candidate.  Pure functions: no GPU,
no PyTorch.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

from ...gpu.arch import CC, is_gtx16
from ...gpu.inventory import GpuInfo
from ...gpu.probe import ProbeResult
from .families import FAMILIES, Family, get_family

OVERHEAD_GB = 0.6  # the CUDA context, the allocator's fragmentation, what the estimates miss
SAFETY = 0.88  # use at most this much of the free memory: the estimates are good to about 30 %
MIN_VRAM_GB = 2.0
SCALES = (1.0, 0.85, 0.7, 0.5)  # the picture sizes tried, as a share of the requested one

# model offload moves the denoiser to the GPU once per clip, not once per step: about as fast as keeping it there
SPEED = {"none": "fast", "model": "fast", "group": "medium", "sequential": "very slow"}


@dataclass(frozen=True)
class Hardware:
    """The GPU (and the memory next to it) a plan is for."""

    name: str
    vram_gb: float  # free
    total_gb: float
    cc: CC | None
    ram_gb: float | None  # free main memory; None: not known, not a constraint
    bf16: bool
    fp16: bool = True
    fp8_storage: bool = True
    gtx16: bool = False
    unified: bool = False
    index: int = 0

    @classmethod
    def from_gpu(
        cls, g: GpuInfo, ram_gb: float | None = None, probe: ProbeResult | None = None
    ) -> Hardware:
        a = g.arch
        total = g.memory_gb or 0.0
        free = g.free_gb if g.free_gb is not None else total
        bf16 = bool(a and a.bf16)
        fp16 = bool(g.cc is None or g.cc >= (5, 3))
        fp8 = True
        if probe is not None:  # what the card did when asked beats what its generation should do
            bf16, fp16, fp8 = probe.bf16, probe.fp16, probe.fp8_storage
        return cls(
            g.name,
            free,
            total,
            g.cc,
            ram_gb,
            bf16,
            fp16,
            fp8,
            is_gtx16(g.name),
            g.unified_memory,
            g.index,
        )

    @classmethod
    def hypothetical(
        cls, vram_gb: float, cc: CC = (8, 6), ram_gb: float | None = None, name: str = ""
    ) -> Hardware:
        return cls(
            name or f"a {vram_gb:g} GB GPU",
            vram_gb,
            vram_gb,
            cc,
            ram_gb,
            cc >= (8, 0),
            cc >= (5, 3),
        )


@dataclass(frozen=True)
class Level:
    offload: str  # "none", "model", "group", "sequential"
    fp8: bool  # the denoiser's weights stored in 8 bits (computed in 16)

    @property
    def name(self) -> str:
        base = {
            "none": "all on the GPU",
            "model": "model offload",
            "group": "group offload",
            "sequential": "sequential offload",
        }[self.offload]
        return base + (" + 8-bit weights" if self.fp8 else "")


LEVELS: tuple[Level, ...] = (  # the most capable first: lossless before lossy, then slower
    Level("none", False),
    Level("model", False),
    Level("none", True),
    Level("model", True),
    Level("group", False),
    Level("group", True),
    Level("sequential", False),
    Level("sequential", True),
)


@dataclass(frozen=True)
class Plan:
    family: str
    ok: bool
    reason: str = ""
    dtype: str = "bf16"  # the denoiser and the text encoder
    vae_dtype: str = "fp32"
    offload: str = "none"
    fp8: bool = False
    text_on: str = (
        "gpu"  # "cpu": the prompt is encoded on the CPU and the encoder never goes to the GPU
    )
    tiling: bool = False  # the picture decoder works in tiles
    vae_chunk: int = 16  # frames the decoder takes at once (AnimateDiff)
    frames: int = 0
    size: tuple[int, int] = (0, 0)
    requested_frames: int = 0
    requested_size: tuple[int, int] = (0, 0)
    est_vram_gb: float = 0.0
    est_ram_gb: float = 0.0
    free_vram_gb: float = 0.0
    steps: int = 0
    guidance: float = 0.0
    index: int = (
        -1
    )  # position among the candidates: the engine steps from here to the next on an out-of-memory
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    alternatives: tuple[str, ...] = field(
        default=()
    )  # other families that would do, when this one cannot

    @property
    def level(self) -> Level:
        return Level(self.offload, self.fp8)

    @property
    def speed(self) -> str:
        return SPEED[self.offload] if self.ok else "-"

    @property
    def resized(self) -> bool:
        return self.ok and (
            self.size != self.requested_size or self.frames != self.requested_frames
        )

    def pack_options(self) -> str:
        """The options for ``sportstrack aivideo pack`` that make clips of the geometry this plan generates."""
        return f"--frames {self.frames} --size {self.size[0]}x{self.size[1]}"

    def describe(self) -> str:
        if not self.ok:
            return f"does not fit: {self.reason}"
        bits = [self.dtype, self.level.name]
        if self.text_on == "cpu":
            bits.append("text encoder on the CPU")
        if self.tiling:
            bits.append("tiled picture decoding")
        return f"{', '.join(bits)}; about {self.est_vram_gb:.1f} of {self.free_vram_gb:.1f} GB, {self.speed}"

    def to_dict(self) -> dict[str, Any]:
        d = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}
        d["speed"], d["pack_options"] = self.speed, self.pack_options() if self.ok else ""
        return d


@dataclass(frozen=True)
class Estimate:
    vram_gb: float
    ram_gb: float


def estimate(
    fam: Family,
    level: Level,
    frames: int,
    size: tuple[int, int],
    *,
    dtype_bytes: int = 2,
    text_on: str = "gpu",
    tiling: bool = False,
    vae_fp32: bool = False,
) -> Estimate:
    """GPU memory (the peak over the phases) and main memory a family needs for this geometry and these choices."""
    k = dtype_bytes / 2.0
    mp = size[0] * size[1] / 1e6
    main_w = (fam.gb("main") * (0.5 if level.fp8 else 1.0) + fam.gb("control")) * k
    text_gb = fam.gb("text") * k
    vae_gb = fam.gb("vae") * (2.0 if vae_fp32 else 1.0) * k
    window = (
        min(frames, fam.frames) if fam.kind == "unet" else frames
    )  # a UNet family works in windows
    act = fam.act_gb_per_mpf * mp * window * k
    if fam.kind == "unet":
        decoded = min(frames, 4 if tiling else fam.vae_chunk)
        vae_dec = fam.vae_gb_per_mpf * mp * decoded * k
    else:
        vae_dec = fam.vae_gb_per_mpf * mp * frames * k / (3.0 if tiling else 1.0)
    text_resident = text_gb if text_on == "gpu" else 0.0
    if level.offload == "none":
        peak = main_w + text_resident + vae_gb + max(act, vae_dec)
    elif level.offload == "model":
        peak = max(text_resident, main_w + act, vae_gb + vae_dec)
    elif level.offload == "group":  # a couple of groups of layers of each model at a time
        peak = max(
            max(0.3, 0.2 * text_resident),
            max(0.6, 0.15 * main_w) + act,
            max(0.3, 0.5 * vae_gb) + vae_dec,
        )
    else:  # sequential: one layer at a time
        peak = max(0.3 if text_resident else 0.0, 0.3 + act, 0.3 + vae_dec)
    # the whole pipeline is loaded into the main memory first - in 16 bits: the 8-bit storage is applied afterwards, so it does
    # not lower this peak - and the text encoder stays there (it is kept apart and runs where the plan says); with
    # offloading every model does
    main_ram = (fam.gb("main") + fam.gb("control")) * k
    ram = main_ram + text_gb + vae_gb + (2.0 if level.offload == "none" else 3.0)
    return Estimate(peak * 1.08 + OVERHEAD_GB, ram)


def _snap(value: float, multiple: int) -> int:
    return max(multiple, int(value) // multiple * multiple)


def scaled_size(size: tuple[int, int], scale: float, multiple: int) -> tuple[int, int]:
    if scale >= 1.0:
        return size
    return _snap(size[0] * scale, multiple), _snap(size[1] * scale, multiple)


def candidates(
    fam: Family,
    hw: Hardware,
    frames: int,
    size: tuple[int, int],
    *,
    offload: str | None = None,
    fp8: bool | None = None,
    dtype: str | None = None,
) -> Iterator[Plan]:
    """Every way of running ``fam`` on ``hw`` at this geometry, the most capable first (not all of them fit)."""
    requested_frames, requested_size = frames, size
    frames = fam.nearest_frames(frames)
    size = (_snap(size[0], fam.multiple), _snap(size[1], fam.multiple))
    if dtype:
        main_dtype = dtype
    elif fam.needs_bf16:
        main_dtype = "bf16"
    elif hw.fp16:
        main_dtype = "fp16"
    else:
        main_dtype = "bf16" if hw.bf16 else "fp32"
    dtype_bytes = 4 if main_dtype == "fp32" else 2
    levels = [
        lv
        for lv in LEVELS
        if (offload in (None, "auto") or lv.offload == offload)
        and (fp8 is None or lv.fp8 == fp8)
        and (hw.fp8_storage or not lv.fp8)
    ]
    has_text = (
        fam.gb("text") >= 1.0
    )  # a big text encoder is worth placing on the CPU; a small one is not
    text_options = ("gpu", "cpu") if has_text else ("gpu",)
    vae32_options = (True, False) if fam.decoder_fp32 else ((True,) if hw.gtx16 else (False,))
    n = 0
    base_notes = []
    if hw.gtx16:
        base_notes.append(
            "GTX 16-series: the picture decoder runs in fp32 (fp16 gives black pictures on these cards)"
        )
    for si, scale in enumerate(SCALES):
        w, h = scaled_size(size, scale, fam.multiple)
        for lv in levels:
            for text_on in text_options:
                for tiling in (False, True):
                    for vae32 in vae32_options:
                        est = estimate(
                            fam,
                            lv,
                            frames,
                            (w, h),
                            dtype_bytes=dtype_bytes,
                            text_on=text_on,
                            tiling=tiling,
                            vae_fp32=vae32,
                        )
                        notes = list(base_notes)
                        if si:
                            notes.append(
                                f"the picture is generated at {w}x{h} (requested {requested_size[0]}x{requested_size[1]}) and scaled up afterwards"
                            )
                        yield Plan(
                            family=fam.key, ok=True, dtype=main_dtype, vae_dtype="fp32" if vae32 else main_dtype, offload=lv.offload, fp8=lv.fp8,
                            text_on=text_on, tiling=tiling, vae_chunk=4 if tiling else fam.vae_chunk, frames=frames, size=(w, h),
                            requested_frames=requested_frames, requested_size=requested_size, est_vram_gb=round(est.vram_gb, 2), est_ram_gb=round(est.ram_gb, 2),
                            free_vram_gb=round(hw.vram_gb, 2), steps=fam.steps, guidance=fam.guidance, index=n, notes=tuple(notes),
                        )  # fmt: skip
                        n += 1


def _fits(p: Plan, hw: Hardware) -> bool:
    if p.est_vram_gb > hw.vram_gb * SAFETY:
        return False
    # every plan loads the whole pipeline into the main memory first (the GPU gets it from there), so the main memory
    # is a limit for all of them - a plan that keeps nothing there afterwards still needs it while loading
    return not (hw.ram_gb is not None and not hw.unified and p.est_ram_gb > hw.ram_gb)


def _refusal(fam: Family, hw: Hardware, dtype: str | None = None) -> str | None:
    if hw.cc is not None and hw.cc < (5, 0):
        return (
            f"{hw.name} (compute capability {hw.cc[0]}.{hw.cc[1]}) is too old for current PyTorch"
        )
    if hw.vram_gb < MIN_VRAM_GB:
        return f"{hw.vram_gb:.1f} GB of free GPU memory is too little (at least {MIN_VRAM_GB:g} GB are needed)"
    if fam.needs_bf16 and not hw.bf16 and dtype is None:
        cc = "" if hw.cc is None else f" (compute capability {hw.cc[0]}.{hw.cc[1]})"
        return (
            f"{fam.title} is trained in bfloat16 and overflows in float16, and {hw.name}{cc} has no bfloat16: it needs an Ampere "
            "(RTX 30) or newer GPU (--dtype bf16 tries bfloat16 emulated, which is slow)"
        )
    return None


def plan(
    fam: Family | str,
    hw: Hardware,
    frames: int | None = None,
    size: tuple[int, int] | None = None,
    *,
    offload: str | None = None,
    fp8: bool | None = None,
    dtype: str | None = None,
    with_alternatives: bool = True,
) -> Plan:
    """The plan for ``fam`` on ``hw``: the first candidate that fits (``ok=False`` with the reason when none does)."""
    fam = get_family(fam) if isinstance(fam, str) else fam
    frames = frames or fam.frames
    size = size or fam.size
    snapped = (
        fam.nearest_frames(frames),
        (_snap(size[0], fam.multiple), _snap(size[1], fam.multiple)),
    )
    base = Plan(
        family=fam.key, ok=False, frames=snapped[0], size=snapped[1], requested_frames=frames, requested_size=size,
        free_vram_gb=round(hw.vram_gb, 2),
    )  # fmt: skip
    alternatives = (lambda: _alternatives(fam, hw)) if with_alternatives else (lambda: ())
    why = _refusal(fam, hw, dtype)
    if why:
        return replace(base, reason=why, alternatives=alternatives())
    tried: list[Plan] = []
    for p in candidates(fam, hw, frames, size, offload=offload, fp8=fp8, dtype=dtype):
        if _fits(p, hw):
            return _with_warnings(p, fam, hw)
        tried.append(p)
    # the card could take some of them: then the main memory is what is short
    card_fits = [p.est_ram_gb for p in tried if p.est_vram_gb <= hw.vram_gb * SAFETY]
    if card_fits and hw.ram_gb is not None:
        least = math.ceil(min(card_fits))
        reason = (
            f"even the most frugal way needs {least} GB of main memory and {hw.ram_gb:.0f} GB are free"
            f" (a swap file makes up for it, slowly: --ram-gb {least})"
        )
    else:
        need = f"about {tried[-1].est_vram_gb:.1f} GB" if tried else "more"
        reason = (
            f"{fam.title} at {size[0]}x{size[1]} needs {need} of GPU memory even when almost everything is offloaded,"
            f" and {hw.vram_gb:.1f} GB are free"
        )
    return replace(base, reason=reason, alternatives=alternatives())


def _alternatives(fam: Family, hw: Hardware) -> tuple[str, ...]:
    out = []
    for other in FAMILIES.values():
        if other.key == fam.key or _refusal(other, hw):
            continue
        if plan(other, hw, with_alternatives=False).ok:
            out.append(other.key)
    return tuple(out)


def _with_warnings(p: Plan, fam: Family, hw: Hardware) -> Plan:
    warn = []
    if p.resized:
        warn.append(
            f"smaller than requested: {p.frames} frames at {p.size[0]}x{p.size[1]} - make the pack with {p.pack_options()}"
        )
    if p.offload in ("group", "sequential"):
        warn.append(
            f"{p.level.name}: the weights move over the PCIe bus at every denoising step ({SPEED[p.offload]} speed)"
        )
    if p.text_on == "cpu":
        warn.append(
            "the prompt is encoded on the CPU (about a minute for the first clip, then cached per prompt)"
        )
    if p.fp8:
        warn.append("8-bit weight storage costs a little picture quality")
    if p.dtype == "fp32":
        warn.append(
            "this GPU has no usable 16-bit maths: everything runs in 32 bits, which takes twice the memory"
        )
    if p.dtype == "bf16" and not hw.bf16:
        warn.append(
            f"{hw.name} has no native bfloat16: it is emulated, which is several times slower, and not every operation supports it"
        )
    if p.dtype == "fp16" and fam.needs_bf16:
        warn.append(
            f"{fam.title} was trained in bfloat16: float16 can overflow and give black or noisy pictures"
        )
    if hw.cc is not None and hw.cc < (7, 0) and fam.kind == "unet":
        warn.append(
            f"{hw.name} is a pre-Volta GPU without tensor cores: expect it to be several times slower than a recent card"
        )
    return replace(p, warnings=tuple(warn))


def after_out_of_memory(fam: Family | str, hw: Hardware, current: Plan, **kw: Any) -> Plan | None:
    """The next, more frugal, plan after ``current`` ran out of memory (``None`` when it was the last one)."""
    fam = get_family(fam) if isinstance(fam, str) else fam
    for p in candidates(fam, hw, current.requested_frames, current.requested_size, **kw):
        if p.index > current.index:
            return _with_warnings(p, fam, hw)
    return None


def plan_all(
    hw: Hardware, frames: int | None = None, size: tuple[int, int] | None = None
) -> dict[str, Plan]:
    """Every family on this GPU (``frames`` / ``size`` apply to a family only if it can take them)."""
    return {k: plan(f, hw, frames, size) for k, f in FAMILIES.items()}


__all__ = [
    "LEVELS",
    "SCALES",
    "Estimate",
    "Hardware",
    "Level",
    "Plan",
    "after_out_of_memory",
    "candidates",
    "estimate",
    "plan",
    "plan_all",
    "scaled_size",
]

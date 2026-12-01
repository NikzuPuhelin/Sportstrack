"""The local engine: a video model on this machine's NVIDIA GPU, fitted to its memory.

``start`` looks at the GPU (``nvidia-smi``, then PyTorch), picks the model family that suits the pack and the card
(or the one you ask for), plans how to fit it (precision, offloading, where the text encoder runs) and loads it.
``generate`` makes a clip; when the GPU runs out of memory it takes the next, more frugal, plan and tries again, and
when the model writes blank pictures (a card whose 16-bit maths overflows) it raises the precision.  What it does is
written to ``progress`` as it goes - a plan that is not the one you hoped for says why.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from ...gpu.inventory import GpuReport, detect_gpus
from ...gpu.probe import ProbeResult, probe_device
from .adapters import ADAPTERS, Adapter
from .base import ClipJob, EngineError, Progress, frames_look_blank, read_frames, write_frames
from .families import FAMILIES, QUALITY_ORDER, Family, get_family
from .plan import Hardware, Plan, after_out_of_memory
from .plan import plan as make_plan
from .runtime import TorchRuntime, choose_gpu

SPEED_RANK = {"fast": 0, "medium": 1, "very slow": 3, "-": 9}
CONTROL_PREFERENCE = ("pose", "depth", "proxy", "boxes", "trail")
MAX_ATTEMPTS = 14


def available_ram_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except (OSError, ValueError):
        pass
    return None


def _total_ram_bytes() -> int | None:
    gb = available_ram_gb()
    return None if gb is None else int(gb * 2**30)


def detect_hardware(
    gpu: int | None = None, *, vram_gb: float | None = None, cc: tuple[int, int] | None = None, ram_gb: float | None = None,
    detect: Callable[[], GpuReport] | None = None,
) -> Hardware:  # fmt: skip
    """The GPU a plan is for: the one in this machine (``gpu``: which), or a GPU you do not have (``vram_gb``)."""
    ram = ram_gb if ram_gb is not None else available_ram_gb()
    if vram_gb is not None:
        return Hardware.hypothetical(vram_gb, cc or (8, 6), ram)
    report = (detect or (lambda: detect_gpus(ram_bytes=_total_ram_bytes())))()
    try:
        chosen = choose_gpu(report, gpu)
    except EngineError as exc:
        raise EngineError(
            f"{exc}; to plan for a GPU you do not have, give --vram-gb (and --cc)"
        ) from exc
    return Hardware.from_gpu(chosen, ram_gb=ram)


def choose_family(
    hw: Hardware,
    frames: int,
    size: tuple[int, int],
    controls: list[str],
    *,
    control: str | None = None,
    **filters: Any,
) -> tuple[Family, Plan] | None:
    """The family to run: of those that take a control of the pack, the one that makes clips of the pack's geometry
    without resizing, runs fast, and is the best model (in that order)."""
    options: list[tuple[Family, Plan]] = []
    for key in QUALITY_ORDER:
        fam = FAMILIES[key]
        usable = [c for c in fam.controls if c in controls and (control is None or c == control)]
        if not usable:
            continue
        p = make_plan(fam, hw, frames, size, with_alternatives=False, **filters)
        if p.ok:
            options.append((fam, p))
    if not options:
        return None
    return min(
        options,
        key=lambda o: (o[1].resized, SPEED_RANK.get(o[1].speed, 9), QUALITY_ORDER.index(o[0].key)),
    )


def pick_control(fam: Family, available: list[str], wanted: str | None) -> str:
    if wanted:
        if wanted not in fam.controls:
            raise EngineError(
                f"{fam.title} takes {', '.join(fam.controls)} as control, not {wanted!r}"
            )
        if wanted not in available:
            raise EngineError(f"the pack has no {wanted} control (it has: {', '.join(available)})")
        return wanted
    for c in CONTROL_PREFERENCE:
        if c in fam.controls and c in available:
            return c
    raise EngineError(
        f"{fam.title} takes {', '.join(fam.controls)} as control and the pack has only {', '.join(available) or 'none'}"
    )


class LocalEngine:
    """Generate the clips of a pack with a model of ``diffusers`` on a local NVIDIA GPU."""

    name = "local"

    def __init__(
        self,
        *,
        family: str = "auto",
        control: str | None = None,
        gpu: int | None = None,
        offload: str | None = None,
        fp8: bool | None = None,
        dtype: str | None = None,
        steps: int | None = None,
        guidance: float | None = None,
        models_dir: str | None = None,
        offline: bool = False,
        probe: bool = False,
        references: str = "players",
        conditioning_scale: float | None = None,
        progress: Progress | None = None,
        detect: Callable[[], GpuReport] | None = None,
        runtime_factory: Callable[..., Any] = TorchRuntime,
        adapters: dict[str, type[Adapter]] | None = None,
        ram_gb: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        model_repo: str | None = None,
        control_lora: str | None = None,
    ) -> None:
        self.family_key, self.control_wanted, self.gpu_index = family, control, gpu
        self.filters: dict[str, Any] = {
            k: v for k, v in (("offload", offload), ("fp8", fp8), ("dtype", dtype)) if v is not None
        }
        self.steps, self.guidance = steps, guidance
        self.models_dir, self.offline, self.probe_wanted = models_dir, offline, probe
        self.references, self.conditioning_scale = references, conditioning_scale
        self.model_repo, self.control_lora = model_repo, control_lora
        self.say: Progress = progress or (lambda _m: None)
        self.detect = detect or (lambda: detect_gpus(ram_bytes=_total_ram_bytes()))
        self.runtime_factory = runtime_factory
        self.adapters = adapters or ADAPTERS
        self.ram_gb = ram_gb
        self.clock = clock
        # set by start()
        self.rt: Any = None
        self.hw: Hardware | None = None
        self.family: Family | None = None
        self.plan: Plan | None = None
        self.control: str = ""
        self.adapter: Adapter | None = None
        self.probe: ProbeResult | None = None
        self.sticky: dict[
            str, Any
        ] = {}  # what a failure taught: applied to every plan from then on

    # ------------------------------------------------------------------ planning (no PyTorch needed)
    def prepare(
        self,
        manifest: dict[str, Any],
        *,
        report: GpuReport | None = None,
        free_vram_gb: float | None = None,
        probe: ProbeResult | None = None,
    ) -> tuple[Hardware, Family, Plan, str]:
        """The GPU, the family, the plan and the control for this pack - without loading anything."""
        out = manifest["output"]
        frames, size = int(out["frames_per_clip"]), (int(out["size"][0]), int(out["size"][1]))
        available = list(out["controls"])
        if self.control_wanted and self.control_wanted not in available:
            raise EngineError(
                f"the pack has no {self.control_wanted} control (it has: {', '.join(available) or 'none'})"
            )
        report = report if report is not None else self.detect()
        gpu = choose_gpu(report, self.gpu_index)
        hw = Hardware.from_gpu(
            gpu, ram_gb=self.ram_gb if self.ram_gb is not None else available_ram_gb(), probe=probe
        )
        if free_vram_gb is not None:
            hw = replace(hw, vram_gb=min(hw.vram_gb, free_vram_gb) if hw.vram_gb else free_vram_gb)
        if self.family_key == "auto":
            picked = choose_family(
                hw, frames, size, available, control=self.control_wanted, **self.filters
            )
            if picked is None:
                raise EngineError(self._nothing_fits(hw, frames, size, available))
            fam, plan = picked
        else:
            fam = get_family(self.family_key)
            plan = make_plan(fam, hw, frames, size, **self.filters)
            if not plan.ok:
                raise EngineError(self._explain_plan(fam, plan, hw))
        control = pick_control(fam, available, self.control_wanted)
        if self.steps or self.guidance:
            plan = replace(
                plan,
                steps=self.steps or plan.steps,
                guidance=self.guidance if self.guidance is not None else plan.guidance,
            )
        return hw, fam, plan, control

    def _explain_plan(self, fam: Family, plan: Plan, hw: Hardware) -> str:
        msg = f"{fam.title} does not fit {hw.name}: {plan.reason}"
        if plan.alternatives:
            msg += f" - this GPU can run: {', '.join(plan.alternatives)}"
        return msg

    def _nothing_fits(
        self, hw: Hardware, frames: int, size: tuple[int, int], available: list[str]
    ) -> str:
        lines = [
            f"no video model fits {hw.name} for clips of {frames} frames at {size[0]}x{size[1]} with the controls {', '.join(available)}:"
        ]
        for fam in FAMILIES.values():
            p = make_plan(fam, hw, frames, size, with_alternatives=False, **self.filters)
            lines.append(f"  {fam.key}: {p.reason or 'no control of this pack'}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ the engine
    def describe(self) -> str:
        if self.plan is None or self.family is None:
            return f"local engine, family {self.family_key}"
        return f"local: {self.family.title} on {self.hw.name if self.hw else 'GPU'} - {self.plan.describe()}"

    def start(self, manifest: dict[str, Any]) -> None:
        report = self.detect()
        gpu = choose_gpu(report, self.gpu_index)
        self.rt = self.runtime_factory(gpu)
        self.rt.tune(gpu.cc)
        if self.probe_wanted:
            self.probe = probe_device(self.rt.torch, self.rt.device)
            self.say(
                f"probe: fp16 {'ok' if self.probe.fp16 else 'FAILS'}, bf16 {'ok' if self.probe.bf16 else 'FAILS'}, 8-bit storage {'ok' if self.probe.fp8_storage else 'FAILS'}"
            )
        hw, fam, plan, control = self.prepare(
            manifest, report=report, free_vram_gb=self.rt.free_gb(), probe=self.probe
        )
        self.hw, self.family, self.control = hw, fam, control
        self.say(
            f"{hw.name}: {hw.vram_gb:.1f} GB free of {hw.total_gb:.1f} GB"
            + ("" if hw.ram_gb is None else f", {hw.ram_gb:.0f} GB of main memory free")
        )
        self.say(f"model: {fam.title} with the {control} control - {plan.describe()}")
        for n in plan.notes:
            self.say(f"note: {n}")
        for w in plan.warnings:
            self.say(f"warning: {w}")
        self._load(plan)

    def _make_adapter(self) -> Adapter:
        assert self.family is not None
        cls = self.adapters[self.family.key]
        return cls(
            self.rt, self.family, control=self.control, models_dir=self.models_dir, offline=self.offline,
            conditioning_scale=self.conditioning_scale, references=self.references, progress=self.say,
            model_repo=self.model_repo, control_lora=self.control_lora,
        )  # fmt: skip

    def _load(self, plan: Plan) -> None:
        """Load the model the way ``plan`` says; on out-of-memory take the next plan."""
        assert self.family is not None and self.hw is not None
        for _ in range(MAX_ATTEMPTS):
            adapter = self._make_adapter()
            try:
                adapter.load(plan)
            except EngineError:
                raise
            except Exception as exc:
                self._discard(adapter)
                if self.rt.is_oom(exc):
                    plan = self._step_down(plan, "while loading the model")
                    continue
                raise self._explain(exc) from exc
            self.adapter, self.plan = adapter, plan
            return
        raise EngineError("the model could not be loaded: the GPU ran out of memory in every plan")

    def _discard(self, adapter: Adapter) -> None:
        try:
            adapter.unload()
        except Exception:
            self.rt.free()

    def _step_down(self, plan: Plan, when: str) -> Plan:
        assert self.family is not None and self.hw is not None
        nxt = after_out_of_memory(self.family, self.hw, plan, **self.filters)
        if nxt is None:
            raise EngineError(
                f"the GPU ran out of memory {when}, and there is no more frugal way left for {self.family.title} "
                f"({plan.describe()}): make the pack with a smaller picture or fewer frames, or use another model family"
            )
        if self.steps or self.guidance:
            nxt = replace(
                nxt,
                steps=self.steps or nxt.steps,
                guidance=self.guidance if self.guidance is not None else nxt.guidance,
            )
        if self.sticky:
            nxt = replace(nxt, **self.sticky)
        self.say(
            f"out of memory {when}: trying {nxt.describe()}"
            + (f" at {nxt.size[0]}x{nxt.size[1]}" if nxt.size != plan.size else "")
        )
        return nxt

    def _explain(self, exc: BaseException) -> EngineError:
        text = f"{type(exc).__name__}: {exc}"
        low = str(exc).lower()
        if "no kernel image" in low:
            return EngineError(
                f"PyTorch has no kernels for this GPU ({text}) - run `sportstrack gpu` for the build to install"
            )
        if isinstance(exc, ImportError) or "no module named" in low:
            return EngineError(f"a package is missing ({text}): pip install 'sportstrack[gpu]'")
        if "gatedrepo" in type(exc).__name__.lower() or "gated repo" in low:
            return EngineError(
                f"the model's files are gated ({text}): accept its licence on its Hugging Face page, log in "
                "(`huggingface-cli login`, or set HF_TOKEN) and run again"
            )
        if (
            "localentrynotfound" in type(exc).__name__.lower()
            or "offline" in low
            or "couldn't connect" in low
            or "connection" in low
        ):
            return EngineError(
                f"the model files are not here and could not be downloaded ({text}); they are fetched from huggingface.co the first time "
                "(set HF_HOME or --models-dir to choose where they are kept; copy them there to work offline)"
            )
        return EngineError(text)

    def generate(self, job: ClipJob) -> None:
        if self.adapter is None or self.plan is None or self.family is None:
            raise EngineError("the engine has not been started")
        if self.control not in job.controls:
            raise EngineError(
                f"the clip has no {self.control} control video (it has: {', '.join(job.controls) or 'none'})"
            )
        t0 = self.clock()
        self.rt.reset_peak()
        frames: list[Any] = []
        for _ in range(MAX_ATTEMPTS):
            plan = self.plan
            control = read_frames(job.controls[self.control], plan.size, plan.frames)
            try:
                frames = self.adapter.generate(job, plan, control)
            except EngineError:
                raise
            except Exception as exc:
                if self.rt.is_oom(exc):
                    self._discard(self.adapter)
                    self.adapter = None
                    self._load(self._step_down(plan, f"in {job.name}"))
                    continue
                raise self._explain(exc) from exc
            if frames_look_blank(frames):
                nxt = self._more_precise(plan)
                if nxt is None:
                    raise EngineError(
                        f"{job.name}: the model wrote blank pictures - its 16-bit numbers overflowed on this GPU. "
                        "Try --dtype fp32 (twice the memory), another family, or another seed"
                    )
                self.say(
                    f"{job.name}: blank pictures - trying {nxt.dtype} maths with a {nxt.vae_dtype} picture decoder"
                )
                self._discard(self.adapter)
                self.adapter = None
                self._load(nxt)
                continue
            break
        else:
            raise EngineError(f"{job.name}: no plan produced a picture")
        plan = self.plan
        write_frames(
            frames,
            job.out,
            job.size,
            job.fps,
            comment=f"AI-generated; {self.family.title}; sportstrack local engine",
            codec="auto",
        )
        self.say(
            f"{job.name}: {len(frames)} frames in {self.clock() - t0:.0f} s, peak GPU memory {self.rt.peak_gb():.1f} GB (planned {plan.est_vram_gb:.1f} GB)"
        )

    def _more_precise(self, plan: Plan) -> Plan | None:
        """The same plan with a more careful number format, for a model that wrote blank pictures."""
        assert self.family is not None and self.hw is not None
        if plan.vae_dtype != "fp32":
            self.sticky["vae_dtype"] = "fp32"
            return replace(plan, vae_dtype="fp32")
        if plan.dtype != "fp32" and "dtype" not in self.filters and not self.family.needs_bf16:
            self.filters = {**self.filters, "dtype": "fp32"}
            fp32 = make_plan(
                self.family,
                self.hw,
                plan.requested_frames,
                plan.requested_size,
                with_alternatives=False,
                dtype="fp32",
                **{k: v for k, v in self.filters.items() if k != "dtype"},
            )
            return replace(fp32, **self.sticky) if fp32.ok else None
        return None

    def close(self) -> None:
        if self.adapter is not None:
            self._discard(self.adapter)
            self.adapter = None
        if self.rt is not None:
            self.rt.free()


__all__ = ["LocalEngine", "available_ram_gb", "choose_family", "pick_control"]

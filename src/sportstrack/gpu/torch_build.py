"""Which PyTorch build runs on which GPU - and does the one that is installed?

A PyTorch build carries kernels for a list of GPU generations and a CUDA runtime that needs a minimum driver.  The
default wheel moves on with CUDA: the current one is built for CUDA 13, which has no kernels for Maxwell, Pascal and
Volta cards (GTX 9xx / 10xx, Titan V, V100), and Blackwell cards (RTX 50xx, B200) need a build with CUDA 12.8 or
newer.  So ``pip install torch`` works on most machines and silently does not on some - ``no kernel image is
available for execution on the device`` - and this module tells which build to install for the GPUs that are there
and checks that the installed one has what they need.

The table of builds is the PyTorch project's policy as of writing (it changes with every release - look at
https://pytorch.org/get-started/locally/ when in doubt); the checks of an *installed* build read what that build says
about itself, and are exact.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .arch import CC
from .inventory import GpuReport, driver_major

INDEX = "https://download.pytorch.org/whl/"


@dataclass(frozen=True)
class Build:
    tag: str  # the name of the package index: cu130
    cuda: tuple[int, int]
    cc_min: CC  # the oldest GPU generation it has kernels for
    cc_max: CC  # the newest
    driver_linux: int  # the oldest driver branch it runs on at all (CUDA 12.x runs on 525+ through minor-version
    driver_windows: int  # compatibility; CUDA 13 needs 580+)
    note: str


BUILDS: tuple[Build, ...] = (  # the newest first
    Build(
        "cu130",
        (13, 0),
        (7, 5),
        (12, 1),
        580,
        580,
        "CUDA 13: no kernels for Maxwell, Pascal and Volta",
    ),
    Build("cu128", (12, 8), (7, 0), (12, 0), 525, 528, "CUDA 12.8: the first with Blackwell"),
    Build(
        "cu126",
        (12, 6),
        (5, 0),
        (9, 0),
        525,
        528,
        "CUDA 12.6: the last with Maxwell and Pascal, none with Blackwell",
    ),
)

OLDEST_SUPPORTED: CC = (5, 0)  # below this (Kepler and older) no current PyTorch has kernels


def arch_driver_min(cc: CC) -> int:
    """The oldest driver branch that knows a GPU of this generation at all."""
    if cc >= (12, 1) or (10, 3) <= cc < (12, 0) or cc[0] == 11:
        return 580
    if cc >= (10, 0):
        return 570
    return 0


def pip_command(tag: str) -> str:
    return f"python -m pip install torch torchvision --index-url {INDEX}{tag}"


@dataclass
class TorchAdvice:
    ok: bool  # a build exists that runs on every GPU asked about
    tag: str | None  # "cu128", or "cpu" when there is no GPU to build for
    pip: str  # the command that installs it
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)  # other builds that would also do

    @property
    def index_url(self) -> str | None:
        return None if self.tag is None else INDEX + self.tag

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "build": self.tag,
            "index_url": self.index_url,
            "pip": self.pip,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "alternatives": self.alternatives,
        }


def _fmt_cc(cc: CC) -> str:
    return f"{cc[0]}.{cc[1]}"


def advise(report: GpuReport, *, system: str = "Linux", machine: str = "x86_64") -> TorchAdvice:
    """The PyTorch build to install for the GPUs in ``report`` (the visible ones), on this driver."""
    gpus = report.visible
    windows = system.lower().startswith("win")
    if not gpus:
        why = report.problem or "no NVIDIA GPU is visible"
        return TorchAdvice(
            True,
            "cpu",
            pip_command("cpu"),
            reasons=[f"{why}: the CPU build is all there is to use"],
        )
    warnings: list[str] = []
    if machine.lower() in ("aarch64", "arm64") and system.lower() == "linux":
        warnings.append(
            "on an ARM machine with an integrated GPU (Jetson) use NVIDIA's own PyTorch wheels for JetPack; "
            "on a server with Grace (GH200, GB200) or DGX Spark the wheels below work"
        )
    unknown = [g for g in gpus if g.cc is None]
    for g in unknown:
        warnings.append(
            f"GPU {g.index} ({g.name}): its compute capability is unknown - treated as a current generation"
        )
    known = [g for g in gpus if g.cc is not None]
    ccs = sorted({g.cc for g in known if g.cc is not None})
    drv = driver_major(report.driver)
    if drv is None:
        warnings.append("the driver version is unknown: the choice of build assumes a recent one")

    too_old = [g for g in known if g.cc is not None and g.cc < OLDEST_SUPPORTED]
    if too_old:
        names = ", ".join(
            f"GPU {g.index} {g.name} (sm_{g.cc[0]}{g.cc[1]})" for g in too_old if g.cc
        )
        return TorchAdvice(
            False, None, "", reasons=[f"{names}: too old - no current PyTorch has kernels for it (Maxwell, sm_50, is the oldest)"],
            warnings=warnings,
        )  # fmt: skip

    fitting: list[Build] = []
    blocked_by_driver: list[tuple[Build, int]] = []
    for b in BUILDS:
        if any(not (b.cc_min <= cc <= b.cc_max) for cc in ccs):
            continue
        need = max(
            [b.driver_windows if windows else b.driver_linux, *(arch_driver_min(cc) for cc in ccs)]
        )
        if drv is not None and drv < need:
            blocked_by_driver.append((b, need))
            continue
        fitting.append(b)
    if not fitting:
        if blocked_by_driver:
            b, need = blocked_by_driver[-1]  # the oldest build: the lowest demand on the driver
            return TorchAdvice(
                False, None, "",
                reasons=[f"the driver ({report.driver}) is too old for every PyTorch build that has kernels for these GPUs: "
                         f"update the NVIDIA driver to {need} or newer (then {b.tag}: {b.note})"],
                warnings=warnings,
            )  # fmt: skip
        spread = ", ".join(f"sm_{c[0]}{c[1]}" for c in ccs)
        return TorchAdvice(
            False, None, "",
            reasons=[f"no single PyTorch build has kernels for all of {spread}: use CUDA_VISIBLE_DEVICES to keep to one kind"],
            warnings=warnings,
        )  # fmt: skip
    best = fitting[0]
    reasons = [f"{best.tag}: {best.note}"]
    for g in known:
        if g.cc is not None and g.arch is not None:
            reasons.append(
                f"GPU {g.index} {g.name}: {g.arch.name}, sm_{g.cc[0]}{g.cc[1]} (compute capability {_fmt_cc(g.cc)})"
            )
    if drv is not None:
        reasons.append(f"driver {report.driver}")
    return TorchAdvice(
        True, best.tag, pip_command(best.tag), reasons=reasons, warnings=warnings,
        alternatives=[pip_command(b.tag) for b in fitting[1:]],
    )  # fmt: skip


# ----------------------------------------------------------------------------- the installed build


@dataclass
class Finding:
    level: str  # "ok", "warn", "error"
    topic: str
    message: str
    fix: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "topic": self.topic,
            "message": self.message,
            **({"fix": self.fix} if self.fix else {}),
        }


def parse_arch_list(archs: Iterable[str]) -> tuple[set[CC], set[CC]]:
    """(``sm_XY`` binaries, ``compute_XY`` PTX) of a PyTorch build as sets of capabilities."""
    binaries: set[CC] = set()
    ptx: set[CC] = set()
    for a in archs:
        m = re.fullmatch(r"(sm|compute)_(\d+?)(\d)[a-z]?", a)
        if not m:
            continue
        cc = (int(m.group(2)), int(m.group(3)))
        (binaries if m.group(1) == "sm" else ptx).add(cc)
    return binaries, ptx


def kernels_for(cc: CC, archs: Iterable[str]) -> str:
    """How a build with ``archs`` serves a GPU of capability ``cc``: ``"native"`` (a binary for its generation),
    ``"ptx"`` (only code that is compiled when first used - works, slowly at first) or ``"none"``."""
    binaries, ptx = parse_arch_list(archs)
    if any(b[0] == cc[0] and b[1] <= cc[1] for b in binaries):
        return "native"
    if any(p <= cc for p in ptx):
        return "ptx"
    return "none"


def _cuda_tuple(text: str | None) -> tuple[int, int] | None:
    m = re.match(r"\s*(\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def check_installed(
    report: GpuReport, torch: Any, *, system: str = "Linux", machine: str = "x86_64"
) -> list[Finding]:
    """What is wrong (and what to do) with the PyTorch that is installed, for the GPUs that are there."""
    gpus = report.visible
    advice = advise(report, system=system, machine=machine)
    fix = advice.pip if advice.ok and advice.tag not in (None, "cpu") else ""
    if torch is None:
        return [Finding("warn", "pytorch", "PyTorch is not installed", fix or advice.pip)]
    version = str(getattr(torch, "__version__", "?"))
    cuda = _cuda_tuple(getattr(getattr(torch, "version", None), "cuda", None))
    if not gpus:
        return [Finding("ok", "pytorch", f"PyTorch {version} (no NVIDIA GPU to use it on)")]
    if cuda is None:
        return [
            Finding(
                "error",
                "pytorch",
                f"PyTorch {version} is a CPU-only build: it cannot use the GPU",
                fix,
            )
        ]
    out: list[Finding] = []
    available = bool(torch.cuda.is_available())
    if not available:
        why = []
        driver_cuda = report.cuda_driver
        if driver_cuda is not None and cuda[0] > driver_cuda[0]:
            why.append(
                f"the driver supports CUDA {driver_cuda[0]}.{driver_cuda[1]} but this PyTorch is built for CUDA {cuda[0]}.{cuda[1]}"
            )
        drv = driver_major(report.driver)
        if drv is not None and drv < (580 if cuda[0] >= 13 else 525):
            why.append(f"driver {report.driver} is older than this build needs")
        why_text = "; ".join(why) or "the driver or the container does not give PyTorch the GPU"
        return [
            Finding(
                "error", "pytorch", f"PyTorch {version} (CUDA {cuda[0]}.{cuda[1]}) cannot use the GPU: {why_text}",
                "update the NVIDIA driver, or install a build for an older CUDA: " + (fix or pip_command("cu126")),
            )
        ]  # fmt: skip
    try:
        archs = list(torch.cuda.get_arch_list())
    except Exception:
        archs = []
    for g in gpus:
        if g.cc is None:
            out.append(
                Finding(
                    "warn",
                    "kernels",
                    f"GPU {g.index} {g.name}: compute capability unknown, kernels not checked",
                )
            )
            continue
        how = kernels_for(g.cc, archs) if archs else "native"
        sm = f"sm_{g.cc[0]}{g.cc[1]}"
        if how == "native":
            out.append(
                Finding(
                    "ok",
                    "kernels",
                    f"GPU {g.index} {g.name} ({sm}): PyTorch {version} has kernels for it",
                )
            )
        elif how == "ptx":
            out.append(
                Finding(
                    "warn", "kernels",
                    f"GPU {g.index} {g.name} ({sm}): PyTorch {version} has no binary kernels for it, only code compiled at first use "
                    "(works, but the first run is slow and some operations may be missing)",
                    fix,
                )
            )  # fmt: skip
        else:
            out.append(
                Finding(
                    "error", "kernels",
                    f"GPU {g.index} {g.name} ({sm}): PyTorch {version} has no kernels for it ({' '.join(archs) or 'none listed'}): "
                    "programs stop with 'no kernel image is available for execution on the device'",
                    fix or advice.pip,
                )
            )  # fmt: skip
    return out


__all__ = [
    "BUILDS",
    "INDEX",
    "Build",
    "Finding",
    "TorchAdvice",
    "advise",
    "arch_driver_min",
    "check_installed",
    "kernels_for",
    "parse_arch_list",
    "pip_command",
]

"""Which NVIDIA GPUs does this machine have, and what does the driver say about them?

``nvidia-smi`` is asked first (it needs neither Python packages nor PyTorch, and it tells about a GPU that the
installed PyTorch cannot use - which is the interesting case); PyTorch is the fallback for machines where it is
not there (a Jetson, some containers).  Nothing here imports PyTorch unless it has to, and everything that reads
the machine is a parameter, so a test can describe any machine.
"""

from __future__ import annotations

import csv
import io
import os
import platform
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .arch import CC, Arch, arch_for, guess_cc

MIB = 1 << 20
GIB = 1 << 30

SMI_FIELDS = (
    "index",
    "name",
    "uuid",
    "memory.total",
    "memory.free",
    "compute_cap",
    "driver_version",
)

# where nvidia-smi lives when it is not on the PATH (WSL2, Windows services)
SMI_FALLBACKS = (
    "/usr/lib/wsl/lib/nvidia-smi",
    "/usr/bin/nvidia-smi",
    "/usr/local/nvidia/bin/nvidia-smi",
    r"C:\Windows\System32\nvidia-smi.exe",
    r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
)


@dataclass
class GpuInfo:
    index: int
    name: str
    uuid: str | None = None
    memory_mb: int | None = None  # total
    free_mb: int | None = None
    cc: CC | None = None  # compute capability
    cc_source: str = ""  # "nvidia-smi", "torch" or "name" (a guess from the card's name)
    driver: str | None = None
    unified_memory: bool = False  # shares the main memory (Jetson, GB10): the RAM is the VRAM
    visible: bool = True  # not hidden by CUDA_VISIBLE_DEVICES
    source: str = "nvidia-smi"

    @property
    def arch(self) -> Arch | None:
        return arch_for(self.cc)

    @property
    def memory_gb(self) -> float | None:
        return None if self.memory_mb is None else self.memory_mb * MIB / GIB

    @property
    def free_gb(self) -> float | None:
        return None if self.free_mb is None else self.free_mb * MIB / GIB

    def to_dict(self) -> dict[str, Any]:
        a = self.arch
        return {
            "index": self.index,
            "name": self.name,
            "uuid": self.uuid,
            "memory_gb": None if self.memory_gb is None else round(self.memory_gb, 2),
            "free_gb": None if self.free_gb is None else round(self.free_gb, 2),
            "compute_capability": None if self.cc is None else f"{self.cc[0]}.{self.cc[1]}",
            "compute_capability_source": self.cc_source,
            "architecture": None if a is None else a.name,
            "sm": None if a is None else a.sm,
            "driver": self.driver,
            "unified_memory": self.unified_memory,
            "visible": self.visible,
            "source": self.source,
        }


@dataclass
class GpuReport:
    gpus: list[GpuInfo] = field(default_factory=list)
    driver: str | None = None
    cuda_driver: tuple[int, int] | None = (
        None  # the newest CUDA the driver supports ("CUDA Version" of nvidia-smi)
    )
    problem: str = ""  # why there are none (no driver, nvidia-smi failed ...)
    source: str = ""

    @property
    def visible(self) -> list[GpuInfo]:
        return [g for g in self.gpus if g.visible]

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpus": [g.to_dict() for g in self.gpus],
            "driver": self.driver,
            "cuda_driver": None
            if self.cuda_driver is None
            else f"{self.cuda_driver[0]}.{self.cuda_driver[1]}",
            "problem": self.problem,
            "source": self.source,
        }


# ----------------------------------------------------------------------------- parsing


def _num(text: str) -> float | None:
    """A number from nvidia-smi, or ``None`` for ``[N/A]``, ``[Not Supported]`` and the like."""
    text = text.strip()
    if not text or text.startswith("[") or text.upper() in ("N/A", "NONE"):
        return None
    try:
        return float(text.split()[0])
    except ValueError:
        return None


def _cc(text: str) -> CC | None:
    m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def parse_smi_csv(text: str, fields: tuple[str, ...] = SMI_FIELDS) -> list[GpuInfo]:
    """The output of ``nvidia-smi --query-gpu=<fields> --format=csv,noheader,nounits``."""
    gpus: list[GpuInfo] = []
    for row in csv.reader(io.StringIO(text), skipinitialspace=True):
        if not row or not "".join(row).strip():
            continue
        values = dict(zip(fields, (c.strip() for c in row), strict=False))
        idx = _num(values.get("index", ""))
        name = values.get("name", "").strip()
        if idx is None or not name:
            continue
        total, free = _num(values.get("memory.total", "")), _num(values.get("memory.free", ""))
        cc = _cc(values.get("compute_cap", ""))
        gpus.append(
            GpuInfo(
                index=int(idx),
                name=name,
                uuid=values.get("uuid") or None,
                memory_mb=None if total is None else int(total),
                free_mb=None if free is None else int(free),
                cc=cc,
                cc_source="nvidia-smi" if cc else "",
                driver=values.get("driver_version") or None,
                unified_memory=total is None,  # a Jetson / GB10 reports no memory of its own
            )
        )
    return gpus


def parse_cuda_version(smi_output: str) -> tuple[int, int] | None:
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", smi_output)
    return (int(m.group(1)), int(m.group(2))) if m else None


def driver_major(driver: str | None) -> int | None:
    """``"570.133.20"`` -> 570."""
    m = re.match(r"\s*(\d+)", driver or "")
    return int(m.group(1)) if m else None


def apply_visible_devices(gpus: list[GpuInfo], value: str | None) -> None:
    """Mark the GPUs that ``CUDA_VISIBLE_DEVICES`` (indices or ``GPU-<uuid>``) leaves visible to CUDA programs."""
    if value is None:
        return
    wanted = [v.strip() for v in value.split(",") if v.strip()]
    for g in gpus:
        g.visible = any(
            w == str(g.index)
            or (
                g.uuid is not None
                and (w == g.uuid or (g.uuid.startswith(w) and w.startswith("GPU-")))
            )
            for w in wanted
        )


# ----------------------------------------------------------------------------- reading the machine


def _run(args: list[str], timeout: float = 20.0) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)


def find_smi(
    which: Callable[[str], str | None] = shutil.which,
    exists: Callable[[str], bool] = os.path.isfile,
) -> str | None:
    found = which("nvidia-smi")
    if found:
        return found
    return next((p for p in SMI_FALLBACKS if exists(p)), None)


def _from_smi(smi: str, run: Callable[..., Any]) -> tuple[list[GpuInfo], str | None, str]:
    """(gpus, cuda driver text, problem)."""
    fields = list(SMI_FIELDS)
    for _ in range(2):  # drivers older than R510 do not know compute_cap: ask again without it
        try:
            out = run([smi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])
        except (OSError, subprocess.TimeoutExpired) as exc:
            return [], None, f"nvidia-smi could not be run: {exc}"
        if out.returncode == 0:
            gpus = parse_smi_csv(out.stdout, tuple(fields))
            return gpus, None, "" if gpus else "nvidia-smi lists no GPU"
        err = (out.stderr or out.stdout or "").strip()
        if "compute_cap" in fields and "not a valid field" in err.lower():
            fields.remove("compute_cap")
            continue
        first = err.splitlines()[0] if err else f"exit code {out.returncode}"
        return [], None, f"nvidia-smi failed: {first}"
    return [], None, "nvidia-smi failed"


def _from_torch(torch: Any) -> list[GpuInfo]:
    gpus = []
    for i in range(int(torch.cuda.device_count())):
        props = torch.cuda.get_device_properties(i)
        try:
            free, total = torch.cuda.mem_get_info(i)
        except Exception:
            free, total = None, getattr(props, "total_memory", None)
        gpus.append(
            GpuInfo(
                index=i,
                name=str(props.name),
                memory_mb=None if total is None else int(total // MIB),
                free_mb=None if free is None else int(free // MIB),
                cc=(int(props.major), int(props.minor)),
                cc_source="torch",
                source="torch",
            )
        )
    return gpus


def detect_gpus(
    *,
    run: Callable[..., Any] = _run,
    which: Callable[[str], str | None] = shutil.which,
    exists: Callable[[str], bool] = os.path.isfile,
    environ: Mapping[str, str] | None = None,
    torch_module: Any = None,
    ram_bytes: int | None = None,
) -> GpuReport:
    """The NVIDIA GPUs of this machine (``nvidia-smi``; PyTorch when that is not there).

    ``torch_module`` is PyTorch if the caller has it (it is only used when ``nvidia-smi`` finds nothing, and to tell
    a machine whose GPU shares the main memory how much it has).  The report says why when there is no GPU."""
    environ = os.environ if environ is None else environ
    report = GpuReport()
    smi = find_smi(which, exists)
    if smi is None:
        report.problem = (
            "nvidia-smi not found: no NVIDIA driver is installed (or it is not on the PATH)"
        )
    else:
        report.gpus, _, report.problem = _from_smi(smi, run)
        report.source = "nvidia-smi"
        if report.gpus:
            report.driver = next((g.driver for g in report.gpus if g.driver), None)
            try:
                plain = run([smi])
                report.cuda_driver = parse_cuda_version(plain.stdout or "")
            except (OSError, subprocess.TimeoutExpired):
                pass
    if not report.gpus and torch_module is not None:
        try:
            if torch_module.cuda.is_available():
                report.gpus = _from_torch(torch_module)
                report.source = "torch"
                report.problem = ""
        except Exception as exc:
            report.problem = f"{report.problem}; PyTorch could not list the GPUs: {exc}".strip("; ")
    for g in report.gpus:
        if g.cc is None:
            g.cc = guess_cc(g.name)
            g.cc_source = "name" if g.cc else ""
        if g.unified_memory and ram_bytes:
            g.memory_mb = int(ram_bytes // MIB)  # the GPU can use (most of) the main memory
            g.free_mb = g.memory_mb
    apply_visible_devices(report.gpus, environ.get("CUDA_VISIBLE_DEVICES"))
    return report


def system_name() -> str:
    return platform.system()


__all__ = [
    "GIB",
    "MIB",
    "GpuInfo",
    "GpuReport",
    "apply_visible_devices",
    "detect_gpus",
    "driver_major",
    "find_smi",
    "parse_cuda_version",
    "parse_smi_csv",
    "system_name",
]

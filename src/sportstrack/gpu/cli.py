"""``sportstrack gpu``: which NVIDIA GPUs are here, and is PyTorch ready to use them?

    sportstrack gpu                 the GPUs, their generation, and what the installed PyTorch makes of them
    sportstrack gpu --install       the pip command that installs the PyTorch build that runs on these GPUs
    sportstrack gpu --probe         also run small tests on the GPU (16-bit maths, attention, 3D convolution, 8-bit)
    sportstrack gpu --json          all of it for a program

Exit code 0: nothing wrong; 1: a finding that stops PyTorch using a GPU; 2: bad usage.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from typing import Any

from .inventory import GpuInfo, GpuReport, detect_gpus
from .probe import probe_device
from .torch_build import Finding, advise, check_installed


def _torch() -> Any:
    try:
        import torch

        return torch
    except Exception:  # not installed, or a broken install: either way there is none to ask
        return None


def _ram_bytes() -> int | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def describe(g: GpuInfo) -> str:
    a = g.arch
    mem = (
        "memory unknown"
        if g.memory_gb is None
        else f"{g.memory_gb:.1f} GB" + ("" if g.free_gb is None else f" ({g.free_gb:.1f} GB free)")
    )
    if g.unified_memory:
        mem += ", shared with the main memory"
    if a is None:
        gen = "generation unknown"
    else:
        gen = f"{a.name} {a.sm}" + ("" if g.cc_source != "name" else " (guessed from the name)")
    feats = ""
    if a is not None:
        feats = f"   bf16 {'yes' if a.bf16 else 'no'}, fp8 maths {'yes' if a.fp8 else 'no'}, fp16 {a.fp16}"
    hidden = "" if g.visible else "   [hidden by CUDA_VISIBLE_DEVICES]"
    return f"  GPU {g.index}  {g.name}   {mem}   {gen}{feats}{hidden}"


def _mark(level: str) -> str:
    return {"ok": "ok   ", "warn": "warn ", "error": "ERROR"}.get(level, level)


def build(report: GpuReport, torch: Any, *, probe: bool, gpu: int | None) -> dict[str, Any]:
    system, machine = platform.system(), platform.machine()
    scoped = report
    if gpu is not None:
        scoped = GpuReport(
            [GpuInfo(**{**g.__dict__, "visible": g.visible and g.index == gpu}) for g in report.gpus],
            report.driver, report.cuda_driver, report.problem, report.source,
        )  # fmt: skip
    advice = advise(scoped, system=system, machine=machine)
    findings: list[Finding] = check_installed(scoped, torch, system=system, machine=machine)
    data: dict[str, Any] = {
        "report": report.to_dict(),
        "torch": None if torch is None else {"version": str(getattr(torch, "__version__", "?")), "cuda": getattr(getattr(torch, "version", None), "cuda", None)},
        "advice": advice.to_dict(),
        "findings": [f.to_dict() for f in findings],
    }  # fmt: skip
    if probe:
        data["probe"] = None
        target = next((g for g in scoped.visible), None)
        if torch is None:
            data["probe_error"] = "PyTorch is not installed"
        elif target is None:
            data["probe_error"] = "there is no GPU to test"
        elif not torch.cuda.is_available():
            data["probe_error"] = "PyTorch cannot use the GPU (see above)"
        else:
            data["probe"] = probe_device(torch, f"cuda:{target.index}").to_dict()
    return data


def render(data: dict[str, Any], report: GpuReport) -> str:
    lines: list[str] = []
    if report.gpus:
        drv = f"driver {report.driver}" if report.driver else "driver unknown"
        cuda = (
            ""
            if report.cuda_driver is None
            else f", supports CUDA up to {report.cuda_driver[0]}.{report.cuda_driver[1]}"
        )
        lines.append(f"NVIDIA GPUs ({drv}{cuda})")
        lines += [describe(g) for g in report.gpus]
    else:
        lines.append(f"No NVIDIA GPU found: {report.problem or 'none is visible'}")
        lines.append(
            "  tracking and video generation run on the CPU (slowly); `sportstrack gpu --install` shows the CPU build"
        )
    lines.append("")
    t = data["torch"]
    lines.append(
        "PyTorch: "
        + (
            "not installed"
            if t is None
            else f"{t['version']}" + (f" (CUDA {t['cuda']})" if t["cuda"] else " (CPU only)")
        )
    )
    for f in data["findings"]:
        lines.append(f"  {_mark(f['level'])} {f['message']}")
        if f.get("fix") and f["level"] != "ok":
            lines.append(f"        fix: {f['fix']}")
    adv = data["advice"]
    lines.append("")
    if adv["ok"]:
        lines.append(f"PyTorch build to install for these GPUs: {adv['build']}   {adv['pip']}")
    else:
        lines.append("No PyTorch build for these GPUs: " + "; ".join(adv["reasons"]))
    for w in adv["warnings"]:
        lines.append(f"  note: {w}")
    if "probe" in data:
        lines.append("")
        p = data["probe"]
        if p is None:
            lines.append(f"Probe: not run - {data.get('probe_error', '')}")
        else:
            lines.append(
                f"Probe of {p['name'] or p['device']}: {p['free_gb']} of {p['total_gb']} GB free"
                + ("" if p["tflops_fp16"] is None else f", about {p['tflops_fp16']} TFLOPS in fp16")
            )
            lines.append(
                f"  fp16 {'works' if p['fp16'] else 'does NOT work'}, bf16 {'works' if p['bf16'] else 'does NOT work'}, "
                f"video (3D convolution) fp16 {'works' if p['video_fp16'] else 'no'} / bf16 {'works' if p['video_bf16'] else 'no'}, "
                f"8-bit weight storage {'works' if p['fp8_storage'] else 'does NOT work'}"
            )
            for name, r in p["tests"].items():
                if not r["ok"]:
                    lines.append(f"  failed: {name}: {r.get('message', '')}")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    torch = _torch()
    report = detect_gpus(torch_module=torch, ram_bytes=_ram_bytes())
    if args.install or args.torch_index:
        advice = advise(report, system=platform.system(), machine=platform.machine())
        if not advice.ok:
            print("error: " + "; ".join(advice.reasons), file=sys.stderr)
            return 1
        print(advice.index_url if args.torch_index else advice.pip)
        return 0
    data = build(report, torch, probe=args.probe, gpu=args.gpu)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(render(data, report))
    return 1 if any(f["level"] == "error" for f in data["findings"]) else 0


def add_parsers(sub: Any) -> None:
    p = sub.add_parser(
        "gpu",
        help="NVIDIA GPUs: which are here, which PyTorch build runs on them, what they can do",
        description=(__doc__ or "").replace("``", ""),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--install",
        action="store_true",
        help="print the pip command that installs the PyTorch build for these GPUs",
    )
    p.add_argument(
        "--torch-index",
        action="store_true",
        help="print only the package index URL of that build (for scripts)",
    )
    p.add_argument(
        "--probe",
        action="store_true",
        help="also run small tests on the GPU (needs PyTorch with CUDA)",
    )
    p.add_argument("--gpu", type=int, help="look at this GPU only (its index in nvidia-smi)")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=run)


__all__ = ["add_parsers", "build", "describe", "render", "run"]

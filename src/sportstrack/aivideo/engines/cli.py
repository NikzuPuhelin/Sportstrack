"""The command line of the engines: ``run --engine``, ``plan``, ``comfy-check`` and ``pack --for-gpu``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from ..argtypes import capability_arg, positive_float, positive_int, size_arg
from ..render import CONTROL_KINDS
from .base import Engine, EngineError
from .families import FAMILIES, PACK_PROFILE, QUALITY_ORDER, get_family
from .plan import SPEED, Hardware, Plan
from .plan import plan as make_plan

SPEED_RANK = {"fast": 0, "medium": 1, "very slow": 3, "-": 9}


# ----------------------------------------------------------------------------- the options


def add_engine_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("--engine local: a video model on an NVIDIA GPU of this machine")
    g.add_argument(
        "--family",
        default="auto",
        choices=("auto", *FAMILIES),
        help="the model (default auto: the best that runs fast on this GPU at the pack's picture size)",
    )
    g.add_argument(
        "--control",
        choices=CONTROL_KINDS,
        help="which control video of the pack to follow (default pose)",
    )
    g.add_argument(
        "--gpu",
        type=int,
        help="the GPU (its index in nvidia-smi; default: the one with the most free memory)",
    )
    g.add_argument(
        "--ram-gb",
        type=positive_float,
        help="main memory to plan with, in GB (default: what is free here; every model is loaded into it first - "
        "with a swap file a larger number lets a load through, slowly)",
    )
    g.add_argument(
        "--offload",
        default="auto",
        choices=("auto", "none", "model", "group", "sequential"),
        help="where the weights live (default: what the GPU's memory needs)",
    )
    g.add_argument(
        "--fp8",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="keep the denoiser's weights in 8 bits (default: when that is what makes it fit)",
    )
    g.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "bf16", "fp16", "fp32"),
        help="the number format (default: the best the GPU does)",
    )
    g.add_argument("--steps", type=positive_int, help="denoising steps (default: the model's)")
    g.add_argument("--guidance", type=positive_float, help="guidance scale (default: the model's)")
    g.add_argument(
        "--conditioning-scale",
        type=positive_float,
        help="how strictly the control video is followed (default 1.0; LTX-2.5: 0.7 to 1.0, from how well the clip is "
        "tracked)",
    )
    g.add_argument(
        "--model-repo",
        help="(LTX-2.5) another diffusers-format repository or folder of the model (default Lightricks/LTX-2.5-Diffusers)",
    )
    g.add_argument(
        "--control-lora",
        help="(LTX-2.5) the IC-LoRA that follows the control video: a .safetensors file or OWNER/REPO/FILE.safetensors "
        "(default: Lightricks' Union Control, pose + depth + canny)",
    )
    g.add_argument(
        "--references",
        default="players",
        choices=("players", "first", "both", "none"),
        help="(Wan) reference images: the players' crops, the first frame (clip 0: the footage; later clips: the last frame "
        "of the clip before, which carries the look over), both or none",
    )
    g.add_argument(
        "--models-dir", help="where the model files are kept (default: the Hugging Face cache)"
    )
    g.add_argument(
        "--offline", action="store_true", help="use only model files that are already downloaded"
    )
    g.add_argument(
        "--probe",
        action="store_true",
        help="first test what the GPU really does in 16 bits (and plan from that)",
    )
    g.add_argument(
        "--dry-run", action="store_true", help="show the plan for this GPU and stop (loads nothing)"
    )
    c = p.add_argument_group(
        "--engine comfyui: a workflow on a ComfyUI server (it runs on every NVIDIA GPU ComfyUI does)"
    )
    c.add_argument(
        "--workflow",
        help="the workflow in API format, with {pose} {prompt} {seed} ... where the clip's values go",
    )
    c.add_argument(
        "--server",
        default="http://127.0.0.1:8188",
        help="the server (default http://127.0.0.1:8188)",
    )
    c.add_argument(
        "--token",
        help="a bearer token for a server behind a proxy (or the environment variable COMFYUI_TOKEN)",
    )
    c.add_argument(
        "--output-node", help="the node that writes the video (default: the last one that does)"
    )
    c.add_argument(
        "--poll",
        type=positive_float,
        default=2.0,
        help="seconds between asking the server how far it is",
    )


def make_engine(args: argparse.Namespace, progress: Any = print) -> Engine:
    if args.engine == "local":
        from .local import LocalEngine

        return LocalEngine(
            family=args.family, control=args.control, gpu=args.gpu, offload=None if args.offload == "auto" else args.offload, fp8=args.fp8,
            dtype=None if args.dtype == "auto" else args.dtype, steps=args.steps, guidance=args.guidance, models_dir=args.models_dir,
            offline=args.offline, probe=args.probe, references=args.references, conditioning_scale=args.conditioning_scale, progress=progress,
            model_repo=args.model_repo, control_lora=args.control_lora, ram_gb=args.ram_gb,
        )  # fmt: skip
    from .comfy import ComfyEngine

    if not args.workflow:
        raise EngineError(
            "--engine comfyui needs --workflow (a workflow saved in API format: see `sportstrack aivideo comfy-check --help`)"
        )
    return ComfyEngine(
        args.workflow, server=args.server, token=args.token or os.environ.get("COMFYUI_TOKEN"), output_node=args.output_node,
        timeout_s=args.timeout or 3600.0, poll_s=args.poll, progress=progress,
    )  # fmt: skip


# ----------------------------------------------------------------------------- plans


def _hardware(args: argparse.Namespace) -> Hardware:
    from .local import detect_hardware

    return detect_hardware(args.gpu, vram_gb=args.vram_gb, cc=args.cc, ram_gb=args.ram_gb)


def _filters(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if getattr(args, "offload", "auto") != "auto":
        out["offload"] = args.offload
    if getattr(args, "dtype", "auto") != "auto":
        out["dtype"] = args.dtype
    if getattr(args, "fp8", None) is not None:
        out["fp8"] = args.fp8
    return out


def describe_hardware(hw: Hardware) -> str:
    cc = "" if hw.cc is None or "sm_" in hw.name else f" (compute capability {hw.cc[0]}.{hw.cc[1]})"
    ram = "" if hw.ram_gb is None else f"; {hw.ram_gb:.0f} GB of main memory free"
    return f"{hw.name}{cc}: {hw.vram_gb:.1f} GB free of {hw.total_gb:.1f} GB{ram}"


def pack_command(key: str, p: Plan) -> str:
    return f"sportstrack aivideo pack LOG --out PACK --model {PACK_PROFILE[key]} {p.pack_options()}"


def choose_for_native_geometry(
    hw: Hardware, controls: list[str] | None = None, **filters: Any
) -> tuple[str, Plan] | None:
    """When there is no pack yet: the family that runs fast at its own picture size on this GPU, the best first."""
    options = []
    for key in QUALITY_ORDER:
        fam = FAMILIES[key]
        if controls and not set(fam.controls) & set(controls):
            continue
        p = make_plan(fam, hw, with_alternatives=False, **filters)
        if p.ok:
            options.append((key, p))
    if not options:
        return None
    return min(
        options,
        key=lambda o: (o[1].resized, SPEED_RANK.get(o[1].speed, 9), QUALITY_ORDER.index(o[0])),
    )


def cmd_plan(args: argparse.Namespace) -> int:
    from .local import choose_family

    try:
        hw = _hardware(args)
        manifest = None
        if args.pack:
            mf = Path(args.pack) / "manifest.json"
            if not mf.is_file():
                raise EngineError(f"{args.pack} is not a pack (no manifest.json)")
            manifest = json.loads(mf.read_text(encoding="utf-8"))
    except EngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    filters = _filters(args)
    frames = size = None
    controls: list[str] | None = None
    if manifest:
        frames, size = int(manifest["output"]["frames_per_clip"]), tuple(manifest["output"]["size"])
        controls = list(manifest["output"]["controls"])
    else:
        frames, size = args.frames, args.size
    keys = [args.family] if args.family != "auto" else list(FAMILIES)
    plans = {k: make_plan(get_family(k), hw, frames, size, **filters) for k in keys}
    picked: str | None = None
    if args.family == "auto":
        if frames is not None or size is not None or controls:
            fam = choose_family(
                hw,
                frames or 81,
                tuple(size) if size else (832, 480),
                controls or list(CONTROL_KINDS),
                **filters,
            )
            picked = fam[0].key if fam else None
        else:
            native = choose_for_native_geometry(hw, **filters)
            picked = native[0] if native else None
    if args.json:
        print(
            json.dumps(
                {
                    "hardware": hw.__dict__ | {"cc": list(hw.cc) if hw.cc else None},
                    "plans": {k: v.to_dict() for k, v in plans.items()},
                    "picked": picked,
                },
                indent=2,
            )
        )
        return 0 if any(p.ok for p in plans.values()) else 1
    print(describe_hardware(hw))
    if not (frames or size):
        geo = "each model's own picture size"
    else:
        geo = f"{frames or 'the model s'} frames at " + (
            f"{size[0]}x{size[1]}" if size else "the model's picture size"
        )
        geo += f" (pack {args.pack})" if args.pack else ""
    print(f"Clips of {geo}:\n")
    for key, p in plans.items():
        mark = "ok" if p.ok else "no"
        print(f"  {key:<14} {mark:<3} {p.describe()}")
        if p.ok and p.resized:
            print(
                f"  {'':<18} resized to {p.frames} frames at {p.size[0]}x{p.size[1]}: {pack_command(key, p)}"
            )
        for w in p.warnings:
            if not w.startswith("smaller than requested"):
                print(f"  {'':<18} note: {w}")
        if not p.ok and p.alternatives:
            print(f"  {'':<18} this GPU can run: {', '.join(p.alternatives)}")
    print()
    if picked:
        print(
            f"Chosen by `--family auto`: {picked}   ({SPEED[plans[picked].offload] if picked in plans else ''})"
        )
        print("  sportstrack aivideo run PACK --engine local")
    elif args.family == "auto":
        print(
            "No model fits this GPU for these clips: make the pack smaller (see above), or use `--engine comfyui` with a workflow made for a small card."
        )
    print(
        "\n(These are estimates: the engine steps down to a more frugal plan if the GPU runs out of memory anyway.)"
    )
    return 0 if any(p.ok for p in plans.values()) else 1


def fit_pack_to_gpu(args: argparse.Namespace) -> tuple[str, int, tuple[int, int], str]:
    """For ``pack --for-gpu``: the profile, frames and size of clips that this GPU can generate."""
    hw = _hardware(args)
    if args.family != "auto":
        key = args.family
        p = make_plan(get_family(key), hw, args.frames, args.size)
        if not p.ok:
            raise EngineError(f"{key} does not fit {hw.name}: {p.reason}")
    else:
        picked = choose_for_native_geometry(hw)
        if picked is None:
            raise EngineError(f"no video model fits {hw.name}: see `sportstrack aivideo plan`")
        key, p = picked
        if args.frames or args.size:
            p = make_plan(get_family(key), hw, args.frames, args.size)
    note = f"{describe_hardware(hw)} -> {get_family(key).title}: {p.describe()}"
    return PACK_PROFILE[key], p.frames, p.size, note


# ----------------------------------------------------------------------------- comfy-check


def cmd_comfy_check(args: argparse.Namespace) -> int:
    from .comfy import ComfyClient, ComfyError, check_workflow, load_workflow

    try:
        wf = load_workflow(args.workflow)
        client = (
            None
            if args.offline
            else ComfyClient(
                args.server, token=args.token or os.environ.get("COMFYUI_TOKEN"), timeout=10.0
            )
        )
        try:
            report = check_workflow(wf, client)
        except ComfyError as exc:
            report = check_workflow(wf, None)
            report["problems"].append(f"{exc} (checked the file only)")
    except ComfyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"{args.workflow}: {report['nodes']} nodes, node types: {', '.join(report['class_types'])}"
        )
        used = ", ".join(f"{{{k}}} x{v}" for k, v in report["placeholders"].items()) or "none"
        print(f"placeholders: {used}")
        for n in report["unknown_placeholders"]:
            print(f"  note: {{{n}}} is not one of the placeholders; it stays as it is")
        for d in report.get("devices", []):
            print(f"server GPU: {d['name']}, {d['vram_gb']} GB ({d['vram_free_gb']} GB free)")
        for problem in report["problems"]:
            print(f"PROBLEM: {problem}")
        if not report["problems"]:
            print(
                "ok: "
                + (
                    "the server has every node of the workflow"
                    if "devices" in report
                    else "the file is a usable workflow (the server was not asked)"
                )
            )
    return 1 if report["problems"] else 0


# ----------------------------------------------------------------------------- parsers


def add_plan_parsers(act: Any) -> None:
    pl = act.add_parser(
        "plan",
        help="which video model fits this GPU, and how (precision, offloading, picture size)",
        description="Plans each model family on a GPU: how its weights are kept (all on the GPU, offloaded, 8-bit), where the text "
        "encoder runs, and the clip geometry that fits - from the pack's manifest, or the models' own sizes. "
        "Estimates (good to about 30 %); the engine steps down if the GPU still runs out.",
    )
    pl.add_argument(
        "pack",
        nargs="?",
        type=Path,
        help="a pack: plan for its clips (otherwise the models' own picture sizes)",
    )
    pl.add_argument("--family", default="auto", choices=("auto", *FAMILIES))
    pl.add_argument("--frames", type=positive_int, help="clip length in frames (without a pack)")
    pl.add_argument("--size", type=size_arg, help="picture size WxH (without a pack)")
    pl.add_argument("--gpu", type=int, help="the GPU (its index in nvidia-smi)")
    pl.add_argument(
        "--vram-gb", type=positive_float, help="plan for a GPU you do not have: its memory in GB"
    )
    pl.add_argument(
        "--cc",
        type=capability_arg,
        help="its compute capability, e.g. 8.6 (with --vram-gb; default 8.6)",
    )
    pl.add_argument(
        "--ram-gb",
        type=positive_float,
        help="main memory available, in GB (default: what is free here)",
    )
    pl.add_argument(
        "--offload", default="auto", choices=("auto", "none", "model", "group", "sequential")
    )
    pl.add_argument("--fp8", action=argparse.BooleanOptionalAction, default=None)
    pl.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=cmd_plan)

    cc = act.add_parser(
        "comfy-check",
        help="is a ComfyUI workflow usable for a pack? (placeholders, node types, the server's GPU)",
        description="Reads a workflow saved in API format (in ComfyUI: enable the dev mode options in the settings, then 'Save (API Format)'), "
        "lists the placeholders it uses ({pose} {proxy} {first_frame} {prompt} {negative} {seed} {frames} {fps} {width} {height}), "
        "and asks the server which GPU it has and whether it knows every node type.",
    )
    cc.add_argument("workflow")
    cc.add_argument("--server", default="http://127.0.0.1:8188")
    cc.add_argument("--token")
    cc.add_argument(
        "--offline", action="store_true", help="only read the file, do not ask the server"
    )
    cc.add_argument("--json", action="store_true")
    cc.set_defaults(func=cmd_comfy_check)


__all__ = [
    "add_engine_args",
    "add_plan_parsers",
    "choose_for_native_geometry",
    "cmd_comfy_check",
    "cmd_plan",
    "fit_pack_to_gpu",
    "make_engine",
]

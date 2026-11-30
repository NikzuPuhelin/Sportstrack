"""``sportstrack aivideo``: tracking data for video-generating AI models, and replays made from it.

``models``   the model families it knows: clip length, frame rate, size, which controls they take
``scan``     which stretches of a tracking log are well enough tracked to condition a model on
``pack``     cut the tracking into model-length clips and write the control videos, prompts and manifest
``preview``  a replay straight from the tracking, without AI (also: what a pack's pictures look like)
``demo``     a pack from the simulated play - nothing to track first
``run``      make the clips of a pack - with a model on an NVIDIA GPU of this machine (``--engine local``), a ComfyUI server
            (``--engine comfyui``) or a command of your own (``--cmd``) - and stitch the replay
``plan``     which video model fits this GPU, and how (precision, offloading, the picture size)
``comfy-check``  is a ComfyUI workflow usable for a pack?
``verify``   did a generated video follow the tracking?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .argtypes import positive_float, positive_int, size_arg
from .captions import STYLES
from .engines.base import EngineError
from .engines.cli import add_engine_args, add_plan_parsers, fit_pack_to_gpu, make_engine
from .pack import PackError, PackOptions, build_pack
from .profiles import PROFILES, get_profile
from .render import CONTROL_KINDS
from .runner import BADGE_TEXT, KNOWN, RunError, run_pack
from .scene import SceneError, best_windows, clean_scene, load_scene, score_windows
from .sports import SPORTS
from .videoio import VideoError

_size = size_arg
_positive_int = positive_int
_positive_float = positive_float


def _xy(text: str) -> tuple[float, float]:
    try:
        a, b = text.split(",")
        return float(a), float(b)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: expected X,Y in metres, e.g. 52.9,0") from None


def _controls(text: str) -> tuple[str, ...]:
    kinds = tuple(k.strip() for k in text.split(",") if k.strip())
    bad = [k for k in kinds if k not in CONTROL_KINDS]
    if bad:
        raise argparse.ArgumentTypeError(
            f"unknown control {bad}; known: {', '.join(CONTROL_KINDS)}"
        )
    return kinds


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _rigs(path: str | None):
    if not path:
        return None
    from ..rig import load_rig

    return load_rig(path).load_cameras()


# ----------------------------------------------------------------------------- commands


def _cmd_models(args: argparse.Namespace) -> int:
    if args.json:
        print(json.dumps([p.to_dict() for p in PROFILES.values()], indent=2))
        return 0
    print(f"  {'name':<22} {'clip':>16}  {'size':<18} {'controls'}")
    for p in PROFILES.values():
        sizes = ", ".join(f"{w}x{h}" for w, h in p.sizes) or "any"
        print(
            f"  {p.name:<22} {f'{p.frames} f @ {p.fps:g} fps':>16}  {sizes:<18} {', '.join(p.controls)}"
        )
    print(
        "\nDefaults of each model's public release - check the model card; override with --frames / --fps / --size.\n"
        "Controls: " + "; ".join(f"{k}" for k in CONTROL_KINDS)
    )
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    profile = get_profile(args.model)
    length = args.length or profile.frames * args.speed / profile.fps
    try:
        scene = load_scene(
            args.log,
            start_s=args.start,
            end_s=args.end,
            camera=args.camera,
            sport=args.sport,
            rigs=_rigs(args.rig),
        )
        clean_scene(scene)
    except SceneError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    wins = best_windows(score_windows(scene, length), args.top)
    info = {
        "log": str(args.log),
        "mode": scene.mode,
        "duration_s": round(scene.duration, 2),
        "picture": list(scene.size),
        "people_tracks": len(scene.people),
        "cleaning": scene.source["cleaned"],
        "window_s": round(length, 2),
        "best": [w.to_dict() for w in wins],
    }
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    print(
        f"{args.log}: {scene.mode.upper()} tracking, {scene.duration:.1f} s, picture {scene.size[0]}x{scene.size[1]}, {len(scene.people)} people tracks"
    )
    print(
        f"best {length:.1f} s windows for {profile.name} (clip length at speed {args.speed:g}):\n"
    )
    print(
        f"  {'from':>7} {'to':>7}  {'score':>5}  {'covered':>7} {'people':>6} {'ball':>5} {'unbroken':>8} {'size':>6}"
    )
    for w in wins:
        print(
            f"  {w.t0:7.2f} {w.t1:7.2f}  {w.score:5.2f}  {w.coverage:7.0%} {w.people:6.1f} {w.ball:5.0%} {w.continuity:8.0%} {w.scale:6.0%}"
        )
    print(
        "\nscore is a heuristic (0..1): complete skeletons, how many, how big in the picture, the ball seen, unbroken tracks."
        "\nUse a window with  --start T --end T+length  (or --auto N to let `pack` choose)."
    )
    return 0


def _options(args: argparse.Namespace) -> PackOptions:
    return PackOptions(
        model=args.model, frames=args.frames, fps=args.fps, size=args.size, overlap=args.overlap, view=args.view,
        controls=args.controls, start_s=args.start, end_s=args.end, auto=args.auto, speed=args.speed, sport=args.sport,
        style=args.style, video=args.video, video_start_s=args.video_start, source_clips=args.source_clips or bool(args.dataset),
        dataset=args.dataset, png=args.png, codec=args.codec, teams=args.teams, field_origin=args.field_origin,
        orbit_radius=args.orbit_radius, elevation=args.elevation, orbit_speed=args.orbit_speed, fov=args.fov,
        max_clips=args.max_clips, camera=args.camera, clean=not args.no_clean, ball=not args.no_ball, seed=args.seed,
        prompt_style_dense=not args.short_prompt, rig=args.rig,
    )  # fmt: skip


def _cmd_pack(args: argparse.Namespace) -> int:
    if args.for_gpu:
        from .argtypes import capability_arg

        try:
            args.cc = capability_arg(args.cc) if args.cc else None
            args.model, args.frames, args.size, note = fit_pack_to_gpu(args)
        except (EngineError, argparse.ArgumentTypeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(note)
    try:
        res = build_pack(args.log, args.out, _options(args), progress=print)
    except (PackError, SceneError, VideoError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"\npack written: {res.out_dir}  ({len(res.clips)} clip(s))\n  start with {res.out_dir / 'README.md'} and {res.out_dir / 'RECIPE.md'}"
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from .demo import football_scene, write_football_log

    try:
        if args.log_out:
            path = write_football_log(args.log_out, duration_s=args.duration)
            print(f"3D tracking log of the simulated play: {path}")
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    scene = football_scene(duration_s=args.duration)
    opts = PackOptions(
        model=args.model,
        view=args.view,
        sport="football",
        max_clips=args.clips,
        style=args.style,
        codec=args.codec,
    )
    try:
        res = build_pack("football simulator", args.out, opts, progress=print, scene=scene)
    except (PackError, SceneError, VideoError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"\ndemo pack written: {res.out_dir}")
    return 0


def _cmd_preview(args: argparse.Namespace) -> int:
    from .preview import make_preview

    try:
        info = make_preview(
            args.log, args.out, kind=args.kind, view=args.view, size=args.size, fps=args.fps, speed=args.speed,
            start_s=args.start, end_s=args.end, sport=args.sport, video=args.video, video_start_s=args.video_start,
            camera=args.camera, rigs=_rigs(args.rig), teams=args.teams, field_origin=args.field_origin,
            orbit_radius=args.orbit_radius, elevation=args.elevation, orbit_speed=args.orbit_speed, fov=args.fov,
            badge=None if args.no_badge else args.badge, codec=args.codec, clean=not args.no_clean, ball=not args.no_ball,
            max_seconds=args.max_seconds, progress=print,
        )  # fmt: skip
    except (PackError, SceneError, VideoError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"replay written: {info['output']}  ({info['frames']} frames, {info['seconds']:.1f} s, {info['size'][0]}x{info['size'][1]} at {info['fps']:g} fps)"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if (args.cmd is None) == (args.engine is None):
        print("error: give either --cmd 'COMMAND' or --engine local|comfyui", file=sys.stderr)
        return 2
    engine = None
    try:
        if args.engine is not None:
            engine = make_engine(args, progress=print)
            if args.dry_run:
                return _dry_run(engine, args)
        res = run_pack(
            args.pack,
            args.cmd,
            engine=engine,
            out=args.out,
            resume=not args.force,
            badge=None if args.no_badge else args.badge,
            timeout_s=args.timeout,
            progress=print,
        )
    except (RunError, EngineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"\nreplay: {res['output']}  ({res['frames']} frames, {res['seconds']:.1f} s)")
    return 0


def _dry_run(engine, args: argparse.Namespace) -> int:
    if args.engine != "local":
        print("--dry-run plans a model on a GPU of this machine: it goes with --engine local")
        return 2
    manifest = json.loads((Path(args.pack) / "manifest.json").read_text(encoding="utf-8"))
    hw, fam, plan, control = engine.prepare(manifest)
    print(f"{fam.title} with the {control} control on {hw.name}:\n  {plan.describe()}")
    for line in (*plan.notes, *plan.warnings):
        print(f"  note: {line}")
    print("nothing was loaded (--dry-run)")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from .verify import VerifyError, verify_clip, yolo_detector

    def progress(message: str) -> None:  # stdout stays clean for --json
        print(message, file=sys.stderr if args.json else sys.stdout)

    try:
        detect = yolo_detector(args.weights, args.imgsz)
        res = verify_clip(
            args.clip,
            args.generated,
            detect=detect,
            min_px=args.min_px,
            stride=args.stride,
            progress=progress,
        )
    except VerifyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        for n in res["notes"]:
            print(f"note: {n}")
        print(
            f"followed the tracking?  score {res['score']:.2f}\n"
            f"  people the tracking has that the video has too (recall):   {_pct(res['recall'])}\n"
            f"  people in the video that the tracking has (precision):     {_pct(res['precision'])}\n"
            f"  joints within 10 % / 20 % of the body height:              {_pct(res['pck_0.1'])} / {_pct(res['pck_0.2'])}\n"
            f"  ({res['frames']} frames compared; generate several seeds and keep the highest score)"
        )
    return 0


# ----------------------------------------------------------------------------- parsers


def _source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("log", help="a tracking.jsonl written by `track-video`, `live` or `run`")
    p.add_argument("--start", type=float, help="first second of the log to use")
    p.add_argument("--end", type=float, help="last second of the log to use")
    p.add_argument(
        "--camera",
        help="the camera whose picture the pixel coordinates are from (default: the first)",
    )
    p.add_argument(
        "--rig", help="rig file with camera calibrations, for a 3D log whose header has none"
    )
    p.add_argument(
        "--sport",
        choices=sorted(SPORTS),
        default="generic",
        help="ball, field and wording (default: generic)",
    )


def _look_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--view", default="source",
        help="source | follow[:ball|group|auto|player:ID] | orbit[:ball|group|action|player:ID] | chase[:...] | camera:<id> (default: source)",
    )  # fmt: skip
    p.add_argument(
        "--video",
        help="the footage the tracking was made on: jersey colours, first frames, source clips",
    )
    p.add_argument(
        "--video-start",
        type=float,
        default=0.0,
        help="the log's time 0 is this many seconds into the video (a live session's raw recording)",
    )
    p.add_argument(
        "--teams",
        type=_positive_int,
        default=2,
        help="teams to group the jersey colours into (default 2)",
    )
    p.add_argument(
        "--no-clean",
        action="store_true",
        help="use the tracking as it is: no gating, stitching, gap filling or smoothing",
    )
    p.add_argument(
        "--no-ball",
        action="store_true",
        help="leave the ball out of the pictures and the prompt (ball detections on broadcast footage are often wrong)",
    )
    p.add_argument(
        "--field-origin",
        type=_xy,
        default=(0.0, 0.0),
        help="where the field's centre is in the world frame, X,Y metres (3D; default 0,0)",
    )
    p.add_argument(
        "--orbit-radius",
        type=_positive_float,
        default=16.0,
        help="virtual camera distance in metres",
    )
    p.add_argument(
        "--elevation", type=float, default=25.0, help="virtual camera height angle in degrees"
    )
    p.add_argument(
        "--orbit-speed",
        type=float,
        default=10.0,
        help="degrees per second the orbit camera circles at",
    )
    p.add_argument(
        "--fov",
        type=_positive_float,
        default=38.0,
        help="virtual camera vertical field of view in degrees",
    )
    p.add_argument("--codec", choices=("auto", "h264", "mp4v"), default="auto")


def add_parsers(sub) -> None:
    """Add ``aivideo`` to the main parser's sub-parsers."""
    ai = sub.add_parser(
        "aivideo",
        help="tracking data for video-generating AI models, and replays made from it (models | scan | pack | preview | demo | run | verify)",
        description=(__doc__ or "").replace("``", ""),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    act = ai.add_subparsers(dest="aivideo_cmd", required=True)

    m = act.add_parser("models", help="the model families: clip length, frame rate, size, controls")
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=_cmd_models)

    s = act.add_parser("scan", help="which stretches of a tracking log can condition a model")
    _source_args(s)
    s.add_argument(
        "--model",
        default="wan-vace",
        choices=sorted(PROFILES),
        help="clip length of this model (default wan-vace)",
    )
    s.add_argument(
        "--length",
        type=_positive_float,
        help="window length in seconds (default: the model's clip length)",
    )
    s.add_argument("--speed", type=_positive_float, default=1.0)
    s.add_argument("--top", type=_positive_int, default=5, help="how many windows to show")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=_cmd_scan)

    pk = act.add_parser(
        "pack", help="cut the tracking into model-length clips: control videos, prompts, manifest"
    )
    _source_args(pk)
    _look_args(pk)
    pk.add_argument("--out", required=True, help="folder for the pack")
    pk.add_argument(
        "--model",
        default="generic",
        choices=sorted(PROFILES),
        help="clip length, frame rate, size and controls of this model family",
    )
    pk.add_argument(
        "--frames", type=_positive_int, help="clip length in frames (overrides the model's)"
    )
    pk.add_argument("--fps", type=_positive_float, help="frame rate (overrides the model's)")
    pk.add_argument("--size", type=_size, help="picture size WxH (a multiple of the model's step)")
    pk.add_argument(
        "--overlap", type=int, help="frames that neighbouring clips share (for stitching)"
    )
    pk.add_argument(
        "--controls",
        type=_controls,
        help=f"which pictures to write, comma separated of {', '.join(CONTROL_KINDS)} (default: what the model uses and the data allows)",
    )
    pk.add_argument(
        "--auto",
        type=_positive_int,
        help="make one clip of each of the N best-tracked windows instead of a continuous span",
    )
    pk.add_argument(
        "--speed",
        type=_positive_float,
        default=1.0,
        help="tracking seconds per video second (0.5 = slow motion)",
    )
    pk.add_argument("--max-clips", type=_positive_int, help="stop after this many clips")
    fit = pk.add_argument_group("fit the clips to a GPU")
    fit.add_argument(
        "--for-gpu",
        action="store_true",
        help="choose the model profile, --frames and --size that this machine's NVIDIA GPU can generate",
    )
    fit.add_argument(
        "--family", default="auto", help="with --for-gpu: the model family (default auto)"
    )
    fit.add_argument(
        "--gpu", type=_positive_int, help="with --for-gpu: the GPU (its index in nvidia-smi)"
    )
    fit.add_argument(
        "--vram-gb",
        type=_positive_float,
        help="with --for-gpu: plan for a GPU you do not have: its memory in GB",
    )
    fit.add_argument("--cc", help="with --vram-gb: its compute capability, e.g. 8.6")
    fit.add_argument(
        "--ram-gb", type=_positive_float, help="with --for-gpu: main memory available, in GB"
    )
    pk.add_argument(
        "--style", choices=sorted(STYLES), default="broadcast", help="the look the prompts ask for"
    )
    pk.add_argument(
        "--short-prompt",
        action="store_true",
        help="the one-sentence prompt instead of the dense one",
    )
    pk.add_argument(
        "--source-clips",
        action="store_true",
        help="also cut the real footage of every clip (needs --video)",
    )
    pk.add_argument(
        "--dataset",
        choices=("folder", "csv", "jsonl"),
        help="arrange the clips as a training set (needs --video; implies --source-clips)",
    )
    pk.add_argument("--png", action="store_true", help="also write every control as a PNG sequence")
    pk.add_argument(
        "--seed", type=int, default=1234, help="seed of the first clip (clip k gets seed + k)"
    )
    pk.set_defaults(func=_cmd_pack)

    pv = act.add_parser("preview", help="a replay straight from the tracking, without AI")
    _source_args(pv)
    _look_args(pv)
    pv.add_argument("--out", required=True, help="the video to write (.mp4)")
    pv.add_argument(
        "--kind",
        choices=CONTROL_KINDS,
        default="proxy",
        help="what to draw (default proxy: the previs)",
    )
    pv.add_argument(
        "--size", type=_size, help="picture size WxH (default: the source's, at most 1280 wide)"
    )
    pv.add_argument(
        "--fps", type=_positive_float, help="frame rate (default: the tracking's, at most 30)"
    )
    pv.add_argument("--speed", type=_positive_float, default=1.0, help="0.25 = four times slower")
    pv.add_argument(
        "--max-seconds",
        type=_positive_float,
        default=60.0,
        help="refuse to render more than this much video",
    )
    pv.add_argument("--badge", default="Replay from tracking data", help="the label in the corner")
    pv.add_argument("--no-badge", action="store_true", help="no label")
    pv.set_defaults(func=_cmd_preview)

    de = act.add_parser(
        "demo", help="a pack from the simulated football play: nothing to track first"
    )
    de.add_argument("--out", required=True)
    de.add_argument("--model", default="wan-vace", choices=sorted(PROFILES))
    de.add_argument("--view", default="orbit", help="see `pack --help` (default orbit)")
    de.add_argument("--duration", type=_positive_float, default=8.0, help="seconds of play")
    de.add_argument("--clips", type=_positive_int, default=1)
    de.add_argument("--style", choices=sorted(STYLES), default="broadcast")
    de.add_argument("--codec", choices=("auto", "h264", "mp4v"), default="auto")
    de.add_argument(
        "--log-out", help="also write the play as a 3D tracking.jsonl to experiment with"
    )
    de.set_defaults(func=_cmd_demo)

    ru = act.add_parser(
        "run",
        help="make the clips of a pack (--engine local | comfyui, or --cmd of your own) and stitch the replay",
        description="--engine local runs a video model on an NVIDIA GPU of this machine, fitted to its memory; --engine comfyui runs a "
        "workflow on a ComfyUI server; --cmd calls a command of your own once per clip. The command gets the clip's files and numbers filled in ("
        + " ".join("{" + k + "}" for k in KNOWN)
        + ") and must write the clip to {out}. It is split into arguments first and never run through a shell; "
        "a backslash at the end of a line continues the command.",
    )
    ru.add_argument("pack", type=Path)
    ru.add_argument(
        "--cmd",
        help="the command, e.g. 'python gen.py --control {pose} --prompt-file {prompt_file} --out {out}'",
    )
    ru.add_argument(
        "--engine",
        choices=("local", "comfyui"),
        help="a model on this machine's NVIDIA GPU, or a ComfyUI server",
    )
    add_engine_args(ru)
    ru.add_argument("--out", help="the stitched video (default <pack>/replay_ai.mp4)")
    ru.add_argument(
        "--force",
        action="store_true",
        help="generate every clip again (default: keep the ones already there)",
    )
    ru.add_argument(
        "--timeout",
        type=_positive_float,
        help="seconds one clip may take (--cmd, and ComfyUI's wait)",
    )
    ru.add_argument("--badge", default=BADGE_TEXT, help="the label on the stitched video")
    ru.add_argument(
        "--no-badge",
        action="store_true",
        help="no label (label it as AI-generated where you show it)",
    )
    ru.set_defaults(func=_cmd_run)

    add_plan_parsers(act)

    ve = act.add_parser(
        "verify", help="did a generated video follow the tracking? (needs the detection stack)"
    )
    ve.add_argument("clip", type=Path, help="a clip folder of a pack")
    ve.add_argument("generated", type=Path, help="the video a model made for it")
    ve.add_argument("--weights", help="pose model (default: the tracking's)")
    ve.add_argument("--imgsz", type=_positive_int, help="detector input size")
    ve.add_argument(
        "--min-px",
        type=_positive_float,
        default=24.0,
        help="ignore people smaller than this (pixels)",
    )
    ve.add_argument("--stride", type=_positive_int, default=1, help="look at every Nth frame")
    ve.add_argument("--json", action="store_true")
    ve.set_defaults(func=_cmd_verify)

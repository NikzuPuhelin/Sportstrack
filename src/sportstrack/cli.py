"""Command-line entry point: ``sportstrack <command> ...``

demo                 run the whole pipeline on a synthetic scene (no video/weights needed)
run                  process a calibrated multi-camera rig (needs the [models] extra)
calibrate-intrinsics checkerboard images -> camera intrinsics JSON
calibrate-extrinsics intrinsics + surveyed landmarks + clicked pixels -> full camera JSON
sync-offsets         flash / clap detection -> sync_offset_s values for the rig file
init-config          write the default (spec) configuration as YAML
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

import yaml

from .config import dump_config, load_config


def _cmd_demo(args: argparse.Namespace) -> int:
    from .pipeline import build_synthetic_pipeline
    from .synthetic import SyntheticScene, SyntheticScorer

    cfg = load_config(args.config)
    cfg.export.overlays = not args.no_overlays
    if args.viewer:
        cfg.export.viewer = args.viewer
    scene = SyntheticScene(
        n_players=args.players,
        n_cameras=args.cameras,
        n_frames=args.frames,
        keypoint_dropout=0.05,
        ball_miss_prob=0.1,
        # Simulate a local-tracker ID swap in cam1 right when the two players cross.
        swap_ids_at={"cam1": args.frames // 2},
        seed=args.seed,
    )
    scorer = SyntheticScorer(scene)
    pipe = build_synthetic_pipeline(cfg, scene, args.out)
    summary = pipe.run(on_frame=scorer.update)
    out = Path(args.out)
    (out / "summary.json").write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")

    print(
        f"synthetic demo: {summary.frames} frames, {args.cameras} cameras, {args.players} players"
    )
    print(f"  throughput           {summary.fps:7.1f} FPS (fusion + I/O only; no neural nets)")
    print(f"  unique player IDs    {summary.unique_player_ids}  (ground truth: {args.players})")
    for k, v in scorer.report().items():
        print(f"  {k:<20} {v:7.3f}")
    print(f"  outputs in           {out.resolve()}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from .pipeline import build_pipeline_from_rig

    cfg = load_config(args.config)
    pipe = build_pipeline_from_rig(cfg, args.rig, args.out)
    summary = pipe.run(max_frames=args.max_frames)
    (Path(args.out) / "summary.json").write_text(
        json.dumps(summary.to_dict(), indent=2), encoding="utf-8"
    )
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


def _cmd_cal_intrinsics(args: argparse.Namespace) -> int:
    from .calibration import calibrate_from_charuco, calibrate_from_images

    paths = sorted(p for pattern in args.images for p in glob.glob(pattern))
    cols, rows = (int(v) for v in args.pattern.lower().split("x"))
    if args.board == "charuco":
        if args.marker_size is None:
            raise SystemExit("--marker-size is required for --board charuco")
        intr, rms, used = calibrate_from_charuco(
            paths, (cols, rows), args.square_size, args.marker_size, args.dictionary
        )
    else:
        intr, rms, used = calibrate_from_images(paths, (cols, rows), args.square_size)
    intr.save(args.out)
    print(f"used {len(used)}/{len(paths)} images, RMS reprojection error {rms:.3f}px -> {args.out}")
    if rms > 1.0:
        print(
            "warning: RMS > 1 px; recapture with more varied board poses / sharper images",
            file=sys.stderr,
        )
    return 0


def _cmd_cal_extrinsics(args: argparse.Namespace) -> int:
    from .calibration import Intrinsics, load_points_json, match_landmarks, solve_extrinsics

    names, xyz, uv = match_landmarks(
        load_points_json(args.landmarks), load_points_json(args.pixels)
    )
    cam, rep = solve_extrinsics(args.camera_id, Intrinsics.load(args.intrinsics), xyz, uv, names)
    cam.save(args.out)
    worst, err = rep.worst()
    print(
        f"{args.camera_id}: {len(names)} landmarks, RMSE {rep.rmse_px:.2f}px (worst: {worst} {err:.2f}px) -> {args.out}"
    )
    if rep.rmse_px > 3.0:
        print(
            "warning: RMSE > 3 px; check the worst landmark's pixel / survey coordinates",
            file=sys.stderr,
        )
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    from .ingest import detect_clap_time, detect_flash_time, offsets_from_event_times

    detect = detect_flash_time if args.mode == "flash" else detect_clap_time
    times = {Path(v).stem: detect(v) for v in args.videos}
    offsets = offsets_from_event_times(times, reference=args.reference)
    print(
        yaml.safe_dump(
            {"sync_offset_s": {k: round(v, 4) for k, v in offsets.items()}}, sort_keys=False
        )
    )
    return 0


def _cmd_init_config(args: argparse.Namespace) -> int:
    text = dump_config(load_config(None))
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sportstrack",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-v", "--verbose", action="count", default=0, help="-v info, -vv debug")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run on a synthetic scene")
    d.add_argument("--out", default="out/demo")
    d.add_argument("--config")
    d.add_argument("--frames", type=int, default=90)
    d.add_argument("--cameras", type=int, default=4)
    d.add_argument("--players", type=int, default=2)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--no-overlays", action="store_true", help="skip the 2D debug videos")
    d.add_argument("--viewer", choices=["none", "rerun"], help="also write a Rerun .rrd recording")
    d.set_defaults(func=_cmd_demo)

    r = sub.add_parser("run", help="process a calibrated multi-camera rig")
    r.add_argument("--rig", required=True, help="rig YAML (see configs/rig.example.yaml)")
    r.add_argument("--config", help="pipeline YAML (default: spec values)")
    r.add_argument("--out", default="out/run")
    r.add_argument("--max-frames", type=int)
    r.set_defaults(func=_cmd_run)

    ci = sub.add_parser("calibrate-intrinsics")
    ci.add_argument("--images", nargs="+", required=True, help="image paths or glob patterns")
    ci.add_argument("--board", choices=["checkerboard", "charuco"], default="checkerboard")
    ci.add_argument(
        "--pattern",
        default="9x6",
        help="checkerboard: inner corners COLSxROWS; charuco: squares COLSxROWS",
    )
    ci.add_argument("--marker-size", type=float, help="ChArUco marker edge in metres")
    ci.add_argument("--dictionary", default="DICT_5X5_100", help="ChArUco ArUco dictionary")
    ci.add_argument("--square-size", type=float, required=True, help="square edge in metres")
    ci.add_argument("--out", required=True)
    ci.set_defaults(func=_cmd_cal_intrinsics)

    ce = sub.add_parser("calibrate-extrinsics")
    ce.add_argument("--camera-id", required=True)
    ce.add_argument("--intrinsics", required=True)
    ce.add_argument("--landmarks", required=True, help="JSON name -> [X, Y, Z] metres")
    ce.add_argument("--pixels", required=True, help="JSON name -> [u, v] pixels in this camera")
    ce.add_argument("--out", required=True)
    ce.set_defaults(func=_cmd_cal_extrinsics)

    s = sub.add_parser("sync-offsets")
    s.add_argument("--videos", nargs="+", required=True)
    s.add_argument("--mode", choices=["flash", "audio"], default="flash")
    s.add_argument("--reference", help="video stem to use as the reference camera")
    s.set_defaults(func=_cmd_sync)

    c = sub.add_parser("init-config")
    c.add_argument("--out")
    c.set_defaults(func=_cmd_init_config)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=(logging.WARNING, logging.INFO, logging.DEBUG)[min(args.verbose, 2)],
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

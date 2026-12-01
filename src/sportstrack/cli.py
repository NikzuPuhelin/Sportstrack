"""Command-line entry point: ``sportstrack <command> ...``

demo                 run the whole pipeline on a synthetic scene (no video/weights needed)
run                  process a calibrated multi-camera rig (needs the [models] extra)
calibrate-intrinsics checkerboard images -> camera intrinsics JSON
calibrate-extrinsics intrinsics + surveyed landmarks + clicked pixels -> full camera JSON
sync-offsets         flash / clap detection -> sync_offset_s values for the rig file
init-config          write the default (spec) configuration as YAML
devices              list the video capture devices (webcams, capture cards) connected to this Linux box
sources              list everything connected right now: cameras, and the streams / files saved in the GUI
track-video          track people and the ball in a video file (every frame) into text / CSV / video
live                 track on live cameras: overlay on screen / in a browser, record, write a text log
log                  read a tracking log written by `live` (info | show | csv)
gui                  the graphical interface: live view, session replay, cameras, settings
aivideo              tracking data for video-generating AI models, and replays made from it (models | scan | pack | preview | demo | run | verify)
gpu                  NVIDIA GPUs: which are here, which PyTorch build runs on them, what they can do
serve                run the backend headless (a service): the server without a browser, SPORTSTRACK_* settings
doctor               check that this machine is ready to run the backend, and how to fix what is not
health               ask a running backend whether it is alive / ready (for installers, Docker, monitoring)
models               the model weights: list, fetch (checked against checksums), verify, path
service              install the backend as a systemd service (install | uninstall | status | print)
token                show the access token / the link that signs a browser in to a backend on the network
evaluate             score a tracking result against ground truth - or check it without any
benchmark            run the simulated NFL-style play (22 players in contact, a ball) and score it
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

import yaml

from . import __version__, system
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


def _cmd_track_video(args: argparse.Namespace) -> int:
    from .clip import ClipError, ClipOptions, track_clip
    from .filtering import BallTrackerConfig

    cfg = load_config(args.config)
    if args.pose_model:
        cfg.pose.weights = args.pose_model
    if args.pose_imgsz:
        cfg.pose.imgsz = args.pose_imgsz
    if args.person_conf is not None:
        cfg.pose.person_conf_min = args.person_conf
    if args.tracker:
        cfg.pose.tracker = args.tracker
    if args.ball_model:
        cfg.equipment.weights = args.ball_model
    if args.ball_imgsz:
        cfg.equipment.imgsz = args.ball_imgsz
    if args.ball_conf is not None:
        cfg.equipment.conf_min = args.ball_conf
    if args.device:
        cfg.pose.device = cfg.equipment.device = args.device
    cfg.equipment.labels = ["sports ball"]  # this command follows people and the ball only

    ball = BallTrackerConfig()
    for field_name, value in (
        ("min_score", args.ball_min_score),
        ("gate_px", args.ball_gate),
        ("max_gap_s", args.ball_max_gap),
        ("confirm_hits", args.ball_confirm),
    ):
        if value is not None:
            setattr(ball, field_name, value)

    if args.ball_conf is not None and args.ball_min_score is None:
        ball.min_score = min(
            ball.min_score, args.ball_conf
        )  # the tracker may use what the detector keeps

    opts = ClipOptions(
        video=args.video,
        out_dir=args.out,
        camera_id=args.camera_id,
        start_s=args.start,
        end_s=args.end,
        max_frames=args.max_frames,
        track_ball=not args.no_ball,
        ball=ball,
        overlay=not args.no_overlay,
        cut_threshold=None if args.no_cuts else args.cut_threshold,
        detections_from=args.detections,
        notes=list(args.note),
        argv=["sportstrack", *sys.argv[1:]],
    )
    try:
        result = track_clip(cfg, opts)
    except ClipError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print((result.out_dir / "report.txt").read_text(encoding="utf-8"))
    print(f"outputs in {result.out_dir.resolve()}")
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


def _cmd_devices(args: argparse.Namespace) -> int:
    from .live import CaptureSettings, SourceSpec, list_capture_devices, probe_source

    devices = list_capture_devices(include_unusable=args.all)
    if args.json:
        print(json.dumps([d.to_dict() for d in devices], indent=2))
        return 0 if devices else 1
    if not devices:
        hidden = list_capture_devices(include_unusable=True)
        if any(d.error for d in hidden):
            print("Video devices exist but cannot be opened:", file=sys.stderr)
            for d in hidden:
                print(f"  {d.path}: {d.error}", file=sys.stderr)
        else:
            where = (
                "DirectShow lists no video input"
                if system.IS_WINDOWS
                else "nothing under /dev/video*"
            )
            print(f"No video capture devices found ({where}).", file=sys.stderr)
        return 1
    print(f"{'DEVICE':<14}{'NAME':<34}{'DRIVER':<12}{'BUS':<24}STATUS")
    for d in devices:
        status = d.error or ("capture" if d.can_capture else "not a capture node")
        if args.probe and d.can_capture:
            r = probe_source(SourceSpec(d.path, True), CaptureSettings.as_delivered())
            status = (
                f"OK {r.size[0]}x{r.size[1]} @ {r.fps_measured:.1f} fps"
                if r.ok
                else f"FAILED: {r.error}"
            )
        print(f"{d.path:<14}{d.name[:32]:<34}{d.driver:<12}{d.bus_info[:22]:<24}{status}")
    capture = [d.path for d in devices if d.can_capture]
    if capture:
        print(f"\nTrack on them:  sportstrack live --devices {' '.join(capture)}")
    return 0


def _cmd_sources(args: argparse.Namespace) -> int:
    from .gui.prefs import PrefsStore
    from .live import SourceRegistry

    registry = SourceRegistry(
        PrefsStore().saved_sources(), connected_every_s=0.0, disconnected_every_s=0.0
    )
    registry.refresh(wait=True)
    rows = [(s, True) for s in registry.connected()]
    if args.all:  # saved ones that nothing answers for right now
        shown = {s.id for s, _ in rows}
        rows += [
            (info, False)
            for saved in registry.saved()
            if saved.id not in shown and (info := registry.get_saved(saved.id)) is not None
        ]
    registry.close()
    if args.json:
        print(json.dumps([{**s.to_dict(), "connected": ok} for s, ok in rows], indent=2))
        return 0 if rows else 1
    if not rows:
        print(
            "Nothing is connected. Plug in a camera, or add a stream / file in the GUI.",
            file=sys.stderr,
        )
        return 1
    print(f"{'ID':<18}{'KIND':<8}{'NAME':<28}{'TARGET':<44}STATUS")
    for s, ok in rows:
        status = "connected" if ok and s.usable else (s.error or "not connected")
        print(f"{s.id[:16]:<18}{s.kind:<8}{s.name[:26]:<28}{s.display_target[:42]:<44}{status}")
    return 0


def _apply_live_overrides(cfg, args: argparse.Namespace) -> None:
    live = cfg.live
    for attr, key in (
        ("display", "display"),
        ("host", "http_host"),
        ("port", "http_port"),
        ("fps", "target_fps"),
        ("width", "capture_width"),
        ("height", "capture_height"),
        ("capture_fps", "capture_fps"),
        ("fourcc", "fourcc"),
        ("codec", "overlay_codec"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            setattr(live, key, value)
    if args.record:
        live.record_overlay = True
    if args.record_raw:
        live.record_raw = True
    if args.no_source_logs:
        live.source_logs = False
    if args.equipment_every is not None:
        cfg.equipment.every_n_frames = args.equipment_every
    if args.files_like_cameras:
        live.files_every_frame = False
    if args.workers is not None:
        cfg.runtime.workers = args.workers
    if args.pose_model:
        cfg.pose.weights = args.pose_model
    if args.equipment_model:
        cfg.equipment.weights = args.equipment_model


def _cmd_live(args: argparse.Namespace) -> int:
    from .config import ConfigError, validate_config
    from .live import LiveOptions, LiveSession, LiveStartError, SourceRegistry

    try:
        cfg = load_config(args.config)
        _apply_live_overrides(cfg, args)
        validate_config(cfg)
    except (ConfigError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    registry = None
    if args.saved:  # also the streams and files saved in the GUI, while they are connected
        from .gui.prefs import PrefsStore

        registry = SourceRegistry(PrefsStore().saved_sources())
        registry.start()
        registry.refresh(wait=True)
    opts = LiveOptions(
        out_dir=args.out,
        timestamped=not args.no_subdir,
        rig=args.rig,
        devices=args.devices or [],
        demo=args.demo,
        demo_cameras=args.demo_cameras or (6 if args.demo_scene == "football" else 4),
        demo_players=args.demo_players,
        demo_scene=args.demo_scene,
        mode=args.mode,
        duration_s=args.duration,
        max_frames=args.max_frames,
        equipment=not args.no_equipment,
        csv=args.csv,
        announce=print,
        follow=False if args.no_follow else None,
        discover=registry.connected if registry is not None else None,
    )
    try:
        summary = LiveSession(cfg, opts).run()
    except LiveStartError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if registry is not None:
            registry.close()
    print(f"done: {summary.frames} frames in {summary.wall_s:.1f}s ({summary.fps:.1f} fps average)")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from .gui import install_launcher, run_gui

    if args.install_launcher:
        if system.bundle_info() is not None:
            print("Sportstrack is in the Start menu already: the installer put it there.")
            return 0
        for path in install_launcher():
            print(f"wrote {path}")
        print("Sportstrack now appears in your application menu.")
        return 0
    errors: list[str] = []

    def announce(message: str) -> None:
        print(message)
        if message.startswith("error:"):
            errors.append(message.removeprefix("error:").strip())

    try:
        code = run_gui(
            args.host,
            args.port,
            sessions_dir=args.sessions,
            open_browser=not args.no_browser,
            app_mode=args.app,
            quit_when_closed=args.quit_when_closed,
            token=args.token,
            extra_hosts=tuple(args.allow_host or ()),
            announce=announce,
        )
    except Exception as exc:
        if WINDOWLESS_LOG is None:
            raise
        logging.getLogger(__name__).exception("the interface stopped")
        errors.append(f"{type(exc).__name__}: {exc}")
        code = 1
    if code and WINDOWLESS_LOG is not None:  # started from the Start menu: nobody sees a console
        system.show_error(
            "Sportstrack",
            f"Sportstrack could not start: {errors[-1] if errors else 'see the log'}\n\nLog: {WINDOWLESS_LOG}",
        )
    return code


def _fmt3(v) -> str:
    return "(" + ", ".join("  n/a " if x is None else f"{x:6.2f}" for x in v) + ")"


def _show_frame(rec: dict, player: int | None, camera: str | None) -> None:
    print(f"frame {rec['frame_index']}  t={rec['timestamp_s']:.3f} s")
    if rec["type"] == "frame":
        for p in rec["players"]:
            if player is not None and p["global_id"] != player:
                continue
            speed = p.get("root_speed_mps")
            print(
                f"  player {p['global_id']}  root={_fmt3(p['root_xyz'] or [None] * 3)} m"
                f"  speed={'n/a' if speed is None else f'{speed:.2f}'} m/s"
                f"  views(max)={max(p['n_views'] or [0])}"
            )
            angles = {k: v for k, v in p["joint_angles_deg"].items() if v is not None}
            if angles:
                print("     angles: " + "  ".join(f"{k}={v:.0f}" for k, v in angles.items()))
        for e in rec["equipment"]:
            state = "" if e["observed"] else "  [predicted]"
            print(
                f"  {e['label']} #{e['track_id']}  pos={_fmt3(e['xyz'])} m"
                f"  speed={e['speed_mps']:.2f} m/s{state}"
            )
        for ev in rec["events"]:
            print(
                f"  EVENT {ev['type']}: player {ev['player_id']} / object {ev['equipment_id']}"
                f" ({ev['keypoint']}, {ev['distance_m']} m)"
            )
    else:
        for cid, obs in rec["cameras"].items():
            if camera is not None and cid != camera:
                continue
            print(f"  camera {cid}: {len(obs['people'])} people, {len(obs['equipment'])} objects")
            for p in obs["people"]:
                x1, y1, x2, y2 = p["bbox_xyxy"]
                angles = {k: v for k, v in p["joint_angles_deg_2d"].items() if v is not None}
                print(
                    f"    track {p['local_track_id']}  score={p['score']:.2f}"
                    f"  bbox=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})"
                )
                if angles:
                    print(
                        "       2D angles: " + "  ".join(f"{k}={v:.0f}" for k, v in angles.items())
                    )
            for e in obs["equipment"]:
                print(f"    {e['label']} score={e['score']:.2f} center={e['center_xy']}")


def _cmd_log(args: argparse.Namespace) -> int:
    from .export import LogFormatError, TrackingLog

    try:
        log = TrackingLog(args.file)
    except LogFormatError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.action == "info":
        meta = log.metadata
        print(f"file        {log.path}")
        print(f"mode        {log.mode.upper()}")
        print(f"started     {meta.get('created_utc', '?')}")
        print(f"cameras     {', '.join(log.camera_ids)}")
        for cid, info in log.cameras.items():
            print(f"              {cid}: {info.get('device', '')}")
        info = log.summary()
        print(f"frames      {info['frames']}  ({info['duration_s']} s)")
        if log.mode == "3d":
            print(f"players     {info['unique_player_ids']}")
            print(f"objects     {info['unique_equipment_tracks']}")
            print(f"events      {info['events'] or 'none'}")
        else:
            print(f"people      {info['people_detections_per_camera']} (detections per camera)")
        print(
            f"finished    {'cleanly' if info['closed_cleanly'] else 'NO - session was interrupted'}"
        )
        if info["corrupt_lines"]:
            print(f"warning     {info['corrupt_lines']} unreadable line(s) skipped")
        if args.config:
            print("\ntracking parameters (config):")
            print(yaml.safe_dump(log.config, sort_keys=False))
        return 0
    if args.action == "show":
        shown = 0
        for rec in log.raw_frames():
            fi = rec["frame_index"]
            if args.frame is not None and fi != args.frame:
                continue
            if args.start is not None and fi < args.start:
                continue
            if args.end is not None and fi > args.end:
                break
            _show_frame(rec, args.player, args.camera)
            shown += 1
            if args.limit and shown >= args.limit:
                break
        if not shown:
            print("no matching frames", file=sys.stderr)
            return 1
        return 0
    if args.action == "csv":
        for path in log.to_csv(args.out):
            print(f"wrote {path}")
        return 0
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sportstrack",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-v", "--verbose", action="count", default=0, help="-v info, -vv debug")
    p.add_argument("-V", "--version", action="version", version=f"sportstrack {__version__}")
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

    tv = sub.add_parser(
        "track-video",
        help="track people and the ball in a video file, every frame, and write the data to text",
        description="Track people (pose + persistent IDs) and the ball in a video file - every "
        "frame, none dropped - and write tracking.txt (all parameters + tables), tracking.jsonl, "
        "CSV tables, MOT text, an annotated video and a report.  Positions are in pixels.",
    )
    tv.add_argument("video", help="video file")
    tv.add_argument("--out", default="out/clip", help="output folder")
    tv.add_argument("--config", help="pipeline YAML (see `init-config`)")
    tv.add_argument("--camera-id", default="cam1")
    tv.add_argument("--start", type=float, default=0.0, help="first second to track")
    tv.add_argument("--end", type=float, help="stop at this second")
    tv.add_argument("--max-frames", type=int, help="track at most this many frames")
    tv.add_argument("--pose-model", help="pose weights (default yolov8m-pose.pt)")
    tv.add_argument("--pose-imgsz", type=int, help="pose network input size (default 640)")
    tv.add_argument("--person-conf", type=float, help="minimum person confidence (default 0.25)")
    tv.add_argument("--tracker", help="botsort.yaml (default) or bytetrack.yaml, or a YAML path")
    tv.add_argument("--ball-model", help="ball detector weights (default yolov8s.pt)")
    tv.add_argument("--ball-imgsz", type=int, help="ball detector input size (default 1280)")
    tv.add_argument(
        "--ball-conf",
        type=float,
        help="ball detector threshold; the ball is tiny and scores low on broadcast video, so "
        "0.05 is a sensible value for a large model (default 0.15)",
    )
    tv.add_argument(
        "--ball-min-score", type=float, help="ball tracker: ignore detections below this"
    )
    tv.add_argument("--ball-gate", type=float, help="ball tracker: base gate in pixels")
    tv.add_argument(
        "--ball-max-gap", type=float, help="ball tracker: seconds a track survives unseen"
    )
    tv.add_argument("--ball-confirm", type=int, help="ball tracker: sightings before reporting")
    tv.add_argument("--no-ball", action="store_true", help="people only (faster)")
    tv.add_argument("--no-overlay", action="store_true", help="do not write overlay.mp4")
    tv.add_argument(
        "--cut-threshold",
        type=float,
        default=0.5,
        help="a frame-to-frame colour-histogram distance above this is a shot cut (default 0.5)",
    )
    tv.add_argument("--no-cuts", action="store_true", help="do not look for shot cuts")
    tv.add_argument("--device", help="cpu, cuda, cuda:0, mps (default: best available)")
    tv.add_argument(
        "--detections",
        metavar="TRACKING.JSONL",
        help="re-use the detections of an earlier run instead of running the networks again "
        "(re-tune the ball tracker or re-render in seconds)",
    )
    tv.add_argument(
        "--note",
        action="append",
        default=[],
        metavar="TEXT",
        help="a remark to record in the header of tracking.txt (repeatable): what you saw when "
        "you reviewed the result",
    )
    tv.set_defaults(func=_cmd_track_video)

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

    dv = sub.add_parser("devices", help="list connected video capture devices")
    dv.add_argument(
        "--probe", action="store_true", help="open each device and measure resolution / fps"
    )
    dv.add_argument("--all", action="store_true", help="also show nodes that cannot capture / open")
    dv.add_argument("--json", action="store_true")
    dv.set_defaults(func=_cmd_devices)

    so = sub.add_parser(
        "sources",
        help="list what is connected: cameras, and the streams / files saved in the GUI",
    )
    so.add_argument("--all", action="store_true", help="also saved sources that are not connected")
    so.add_argument("--json", action="store_true")
    so.set_defaults(func=_cmd_sources)

    lv = sub.add_parser(
        "live",
        help="track on live cameras",
        description="Track on live cameras: overlay on screen or in a browser, record, write a text log.",
    )
    src = lv.add_mutually_exclusive_group()
    src.add_argument(
        "--rig", help="live rig YAML: devices + calibrations (see configs/live_rig.example.yaml)"
    )
    src.add_argument(
        "--devices",
        nargs="+",
        metavar="DEV",
        help="cameras: 2 (or video2; /dev/video2 on Linux), rtsp://..., clip.mp4 (2D tracking)",
    )
    src.add_argument(
        "--demo",
        action="store_true",
        help="virtual cameras + synthetic scene (no hardware or models)",
    )
    lv.add_argument(
        "--demo-scene",
        choices=["walk", "football"],
        default="walk",
        help="demo content: walking players with a bouncing ball, or an NFL-style play "
        "(22 players + 2 officials in contact, a thrown ball lost in a pile)",
    )
    lv.add_argument(
        "--demo-cameras", type=int, default=None, help="virtual cameras (default 4, football 6)"
    )
    lv.add_argument("--demo-players", type=int, default=2, help="players in the walking demo")
    lv.add_argument("--mode", choices=["auto", "3d", "2d"], default="auto")
    lv.add_argument("--config", help="pipeline YAML (see `init-config`)")
    lv.add_argument(
        "--out", default="out/live", help="output folder; each session gets its own sub-folder"
    )
    lv.add_argument("--no-subdir", action="store_true", help="write straight into --out")
    lv.add_argument(
        "--display",
        choices=["auto", "window", "http", "none"],
        help="where to show the live picture",
    )
    lv.add_argument("--host", help="HTTP stream bind address (default 127.0.0.1)")
    lv.add_argument("--port", type=int, help="HTTP stream port (default 8080; 0 = any free port)")
    lv.add_argument(
        "--record", action="store_true", help="record the annotated picture from the start"
    )
    lv.add_argument(
        "--record-raw",
        action="store_true",
        help="also record each camera's raw stream + timestamps",
    )
    lv.add_argument(
        "--no-source-logs",
        action="store_true",
        help="do not write a tracking file (tracking_<source>.jsonl) for every source "
        "(tracking.jsonl always holds all of them)",
    )
    lv.add_argument("--codec", help="overlay video FOURCC (default mp4v)")
    lv.add_argument("--csv", action="store_true", help="also write CSV tables (3D mode)")
    lv.add_argument("--fps", type=float, help="max tracked frames per second")
    lv.add_argument("--width", type=int, help="requested camera width (uncalibrated cameras)")
    lv.add_argument("--height", type=int, help="requested camera height (uncalibrated cameras)")
    lv.add_argument("--capture-fps", type=float, help="requested camera frame rate")
    lv.add_argument("--fourcc", help="requested camera pixel format (default MJPG)")
    lv.add_argument("--workers", type=int, help="threads for per-camera inference")
    lv.add_argument("--pose-model", help="pose weights, e.g. yolov8n-pose.pt for speed")
    lv.add_argument("--equipment-model", help="equipment detector weights")
    lv.add_argument("--no-equipment", action="store_true", help="pose only (faster)")
    lv.add_argument(
        "--files-like-cameras",
        action="store_true",
        help="video files stand in for cameras (paced at their frame rate, frames dropped when "
        "tracking is slower, looped) instead of being tracked frame by frame, once through",
    )
    lv.add_argument(
        "--equipment-every",
        type=int,
        metavar="N",
        help="look for objects (balls, rackets) on every Nth picture of a source only: more "
        "tracked frames, no entry for the pictures skipped (default 1 = every picture)",
    )
    lv.add_argument("--duration", type=float, help="stop after this many seconds")
    lv.add_argument("--max-frames", type=int, help="stop after this many tracked frames")
    lv.add_argument(
        "--saved",
        action="store_true",
        help="with no --devices / --rig: also use the streams and files saved in the GUI",
    )
    lv.add_argument(
        "--no-follow",
        action="store_true",
        help="with no --devices / --rig: do not take in cameras that connect while tracking runs",
    )
    lv.set_defaults(func=_cmd_live)

    gu = sub.add_parser(
        "gui",
        help="open the graphical interface",
        description="Open the Sportstrack interface: live view, session replay, cameras and settings.",
    )
    gu.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    gu.add_argument("--port", type=int, default=8765, help="port (default 8765; 0 = any free port)")
    gu.add_argument(
        "--sessions", help="sessions folder for this run (default: saved setting, else ./out/live)"
    )
    gu.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    gu.add_argument(
        "--app", action="store_true", help="open as a standalone window (Chromium-based browsers)"
    )
    gu.add_argument(
        "--quit-when-closed", action="store_true", help="exit when the window is closed"
    )
    gu.add_argument(
        "--token", help="require this access token (generated automatically for non-local hosts)"
    )
    gu.add_argument("--allow-host", action="append", help="extra Host name to accept (repeatable)")
    gu.add_argument(
        "--install-launcher",
        action="store_true",
        help="add Sportstrack to the application menu and exit",
    )
    gu.set_defaults(func=_cmd_gui)

    from .aivideo.cli import add_parsers as add_aivideo_parsers
    from .backend.cli import add_parsers as add_backend_parsers
    from .evaluation.cli import add_parsers as add_evaluation_parsers
    from .gpu.cli import add_parsers as add_gpu_parsers

    add_aivideo_parsers(sub)
    add_backend_parsers(sub)
    add_evaluation_parsers(sub)
    add_gpu_parsers(sub)

    lg = sub.add_parser("log", help="read a tracking log written by `live`")
    lgs = lg.add_subparsers(dest="action", required=True)
    li = lgs.add_parser("info", help="summarise a log")
    li.add_argument("file")
    li.add_argument("--config", action="store_true", help="also print the tracking parameters")
    ls = lgs.add_parser("show", help="print frames in readable form")
    ls.add_argument("file")
    ls.add_argument("--frame", type=int, help="only this frame index")
    ls.add_argument("--from", dest="start", type=int, help="first frame index")
    ls.add_argument("--to", dest="end", type=int, help="last frame index")
    ls.add_argument("--player", type=int, help="only this Global ID (3D logs)")
    ls.add_argument("--camera", help="only this camera (2D logs)")
    ls.add_argument("--limit", type=int, default=20, help="max frames to print (0 = all)")
    lc = lgs.add_parser("csv", help="convert a log to CSV tables")
    lc.add_argument("file")
    lc.add_argument("--out", required=True, help="output folder")
    for sp in (li, ls, lc):
        sp.set_defaults(func=_cmd_log)
    return p


# where a program started without a console (pythonw.exe, the Start menu) writes what it says; None with a console
WINDOWLESS_LOG: Path | None = None


def main(argv: list[str] | None = None) -> int:
    global WINDOWLESS_LOG
    words = sys.argv[1:] if argv is None else list(argv)
    if system.IS_WINDOWS and words[:2] == ["service", "run"]:
        from .backend import winservice

        winservice.prepare()  # the service's own folders, before it writes a line
    if sys.stdout is None or sys.stderr is None:
        from .backend import paths

        WINDOWLESS_LOG = system.redirect_windowless_output(
            paths.data_dir() / "logs" / "sportstrack.log"
        )
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=(logging.WARNING, logging.INFO, logging.DEBUG)[min(args.verbose, 2)],
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

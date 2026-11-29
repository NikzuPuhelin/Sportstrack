"""Track a video file offline: people (pose + persistent IDs) and the ball, every single frame.

``sportstrack live --devices clip.mp4`` treats a file like a camera - paced in real time, frames
dropped when the tracker is slow, looped at the end - which is right for a live session and wrong for
analysing a clip.  This module reads every frame in order, runs the detectors, links the ball
detections into a track, and writes everything down so it can be used later:

``tracking.jsonl``   full-fidelity log (header with all parameters, one line per frame, keypoints)
``tracking.txt``     the same data as tidy text: all parameters, then players / ball tables
``players.csv`` ``ball.csv`` ``ball_candidates.csv`` ``mot_players.txt``   flat tables
``config.yaml``      the pipeline configuration (reusable with ``--config``)
``parameters.yaml``  every parameter and software version of the run
``summary.json`` ``report.txt``   what was found, how well the tracks hold together, timings
``overlay.mp4``      the annotated video (ID tags, ball)
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from . import __version__
from .backend.weights import resolve_weights
from .clipio import (
    BALL_COLUMNS,
    CANDIDATE_COLUMNS,
    PLAYER_COLUMNS,
    ball_rows,
    candidate_rows,
    player_rows,
    write_clip_text,
    write_players_csv,
    write_table_csv,
)
from .config import Config, dump_config
from .detection.base import NullEquipmentDetector
from .evaluation import diagnose, format_diagnosis, write_mot_txt
from .export import JsonlExporter, TrackingLog, build_metadata, to_jsonable
from .filtering.ball_tracker2d import BallTracker2D, BallTrackerConfig
from .types import (
    CameraFrame,
    CameraObservations2D,
    EquipmentDetection2D,
    FrameResult2D,
    PersonDetection2D,
)
from .viz.overlay2d import render_overlay_2d

BALL_LABEL = "sports ball"


class ClipError(RuntimeError):
    """The clip cannot be read or tracked (the message says why)."""


@dataclass
class ClipOptions:
    video: str | Path
    out_dir: str | Path = "out/clip"
    camera_id: str = "cam1"
    start_s: float = 0.0
    end_s: float | None = None
    max_frames: int | None = None
    track_ball: bool = True
    ball: BallTrackerConfig = field(default_factory=BallTrackerConfig)
    overlay: bool = True
    cut_threshold: float | None = 0.5  # shot-cut detection: HSV-histogram distance; None = off
    announce: Callable[[str], None] = print
    argv: list[str] = field(default_factory=list)  # the command line, for the record
    # Re-use the people and ball detections of an earlier run's tracking.jsonl instead of running
    # the neural networks again: re-tune the ball tracker, or re-render, in seconds.
    detections_from: str | Path | None = None
    # Free-text remarks recorded in the header of tracking.txt: what a person saw when reviewing
    # the result (e.g. "frames 101-149: the tracked 'ball' is a penalty flag").
    notes: list[str] = field(default_factory=list)


@dataclass
class ClipResult:
    out_dir: Path
    files: dict[str, Path]
    summary: dict[str, Any]


class ReplayDetections:
    """Stands in for both detectors, answering from the frames of an earlier ``tracking.jsonl``."""

    def __init__(self, path: str | Path, camera_id: str):
        log = TrackingLog(path)
        if log.mode != "2d":
            raise ClipError(f"{path}: a {log.mode} log has no per-frame detections to replay")
        self.path = Path(path)
        self.sha256 = _sha256(path)
        self.recorded: dict[str, Any] = dict(log.metadata.get("clip") or {})
        self._frames: dict[int, CameraObservations2D] = {}
        for fr in log.frames2d():
            obs = fr.cameras.get(camera_id)
            if obs is None and len(fr.cameras) == 1:
                obs = next(iter(fr.cameras.values()))
            if obs is not None:
                self._frames[fr.frame_index] = obs
        if not self._frames:
            raise ClipError(f"{path}: no frames for camera {camera_id!r}")
        self.missing = 0

    def _get(self, frame: CameraFrame) -> CameraObservations2D | None:
        obs = self._frames.get(frame.index)
        if obs is None:
            self.missing += 1
        return obs

    def track(self, frame: CameraFrame) -> list[PersonDetection2D]:
        obs = self._get(frame)
        return list(obs.people) if obs else []

    def detect(self, frame: CameraFrame) -> list[EquipmentDetection2D]:
        obs = self._frames.get(frame.index)
        return list(obs.equipment) if obs else []


# ----------------------------------------------------------------------------- helpers


def _sha256(path: str | Path, limit: int | None = None) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def _hist(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.resize(img, (214, 120)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def tracker_parameters(name: str) -> dict[str, Any]:
    """The resolved parameters of an Ultralytics tracker config (``botsort.yaml``), if available."""
    candidates = [Path(name)]
    try:
        import ultralytics

        candidates.append(Path(ultralytics.__file__).parent / "cfg" / "trackers" / Path(name).name)
    except ImportError:
        pass
    for p in candidates:
        try:
            if p.is_file():
                return dict(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
        except (OSError, yaml.YAMLError):
            continue
    return {}


def _device_name(cfg: Config) -> str:
    try:
        from .detection.device import resolve_device

        return str(resolve_device(cfg.pose.device))
    except Exception:
        return "unknown"


def _header(cfg: Config, opts: ClipOptions, info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every parameter of the run, grouped for the text file, ``parameters.yaml`` and the log."""
    pose_w = Path(
        resolve_weights(cfg.pose.weights, fetch_missing=False)
    )  # (the file is hashed below)
    eq_w = Path(resolve_weights(cfg.equipment.weights, fetch_missing=False))
    notes = {f"note{i}": text for i, text in enumerate(opts.notes, start=1)}
    return {
        "run": {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "command": " ".join(opts.argv) if opts.argv else None,
            "sportstrack": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "device": _device_name(cfg),
        },
        **({"notes": notes} if notes else {}),
        "software": {
            "ultralytics": _version("ultralytics"),
            "torch": _version("torch"),
            "torchvision": _version("torchvision"),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "scipy": _version("scipy"),
        },
        "video": info,
        "players.detector": {
            "model": "YOLOv8-Pose (COCO person + 17 keypoints)",
            "weights": pose_w.name,
            "weights_sha256": _sha256(pose_w) if pose_w.is_file() else None,
            "imgsz": cfg.pose.imgsz,
            "person_conf_min": cfg.pose.person_conf_min,
            "keypoint_conf_min": cfg.pose.keypoint_conf_min,
        },
        "players.tracker": {
            "tracker": cfg.pose.tracker,
            "scope": "IDs are persistent within this clip and shot only (no re-identification "
            "across shots)",
            **{f"param.{k}": v for k, v in tracker_parameters(cfg.pose.tracker).items()},
        },
        "ball.detector": {
            "enabled": opts.track_ball,
            "model": "YOLOv8 (COCO class 'sports ball')",
            "weights": eq_w.name,
            "weights_sha256": _sha256(eq_w) if eq_w.is_file() else None,
            "imgsz": cfg.equipment.imgsz,
            "conf_min": cfg.equipment.conf_min,
            "labels": cfg.equipment.labels,
            "use_sahi": cfg.equipment.use_sahi,
            "sahi_slice_size": cfg.equipment.sahi_slice_size,
            "sahi_overlap_ratio": cfg.equipment.sahi_overlap_ratio,
        },
        "ball.tracker": {
            "model": "constant-velocity Kalman filter + Hungarian assignment, image space",
            **opts.ball.to_dict(),
        },
        "shots": {"cut_threshold": opts.cut_threshold},
        "coordinates": {
            "units": "pixels",
            "origin": "top-left corner of the frame; x to the right, y down",
            "note": "the camera pans and zooms: positions are in the image, not on the field",
        },
    }


def _compress_overlay(path: Path, say: Callable[[str], None]) -> None:
    """OpenCV writes MPEG-4 part 2 (large, and browsers will not play it): re-encode as H.264
    when the ``ffmpeg`` binary is available, otherwise leave the file as it is."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return
    tmp = path.with_name(path.stem + ".h264.mp4")
    cmd = [ffmpeg, "-y", "-v", "error", "-i", str(path), "-an", "-c:v", "libx264", "-preset", "medium",
           "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]  # fmt: skip
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=900)
        tmp.replace(path)
    except (OSError, subprocess.SubprocessError) as e:
        tmp.unlink(missing_ok=True)
        say(f"note: overlay.mp4 stays MPEG-4 part 2 (ffmpeg could not re-encode it: {e})")


def _replayed_header(
    header: dict[str, dict[str, Any]], replay: ReplayDetections
) -> dict[str, dict[str, Any]]:
    """The detectors did not run this time: carry over what the earlier run recorded about them."""
    out = dict(header)
    for section in ("players.detector", "players.tracker", "ball.detector"):
        out.pop(section, None)
    for section in ("players.detector", "players.tracker", "ball.detector"):
        if section in replay.recorded:
            out[section] = dict(replay.recorded[section])
    original = replay.recorded.get("run", {})
    out["detections"] = {
        "replayed_from": replay.path.name,
        "sha256": replay.sha256,
        "note": "people and ball detections (and the player IDs) were read from that log; only the "
        "ball tracker, the exports and the overlay were run again",
        **{
            f"original_{k}": original[k]
            for k in ("created_utc", "command", "sportstrack", "device")
            if k in original
        },
    }
    return out


# ----------------------------------------------------------------------------- the run


def track_clip(
    cfg: Config,
    opts: ClipOptions,
    pose: Any = None,
    equipment: Any = None,
) -> ClipResult:
    """Track ``opts.video``; ``pose`` / ``equipment`` default to the YOLO wrappers (tests pass fakes)."""
    video = Path(opts.video)
    cap = cv2.VideoCapture(str(video))
    if not video.is_file() or not cap.isOpened():
        raise ClipError(f"cannot open video {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = max(0, round(opts.start_s * fps))
    last = total if opts.end_s is None else min(total, round(opts.end_s * fps))
    if opts.max_frames is not None:
        last = min(last, first + opts.max_frames)
    if last <= first:
        raise ClipError("nothing to track: the selected range contains no frames")
    out = Path(opts.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cid = opts.camera_id
    say = opts.announce

    replay: ReplayDetections | None = None
    if opts.detections_from is not None:
        replay = ReplayDetections(opts.detections_from, cid)
        pose = equipment = replay
    if pose is None:
        from .detection import YoloPoseTracker

        pose = YoloPoseTracker(cfg.pose, cid)
    if equipment is None:
        if opts.track_ball:
            from .detection import YoloEquipmentDetector

            equipment = YoloEquipmentDetector(cfg.equipment, cid)
        else:
            equipment = NullEquipmentDetector()

    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("latin-1").strip("\0")
    info = {
        "file": video.name,
        "sha256": _sha256(video),
        "bytes": video.stat().st_size,
        "size_px": f"{width} x {height}",
        "fps": round(fps, 4),
        "codec": fourcc,
        "frames_in_file": total,
        "first_frame": first,
        "last_frame": last - 1,
        "frames_to_process": last - first,
        "duration_s": round((last - first) / fps, 4),
    }
    header = _header(cfg, opts, info)
    if replay is not None:
        header = _replayed_header(header, replay)
    metadata = build_metadata(cfg, [cid], fps)
    metadata["clip"] = to_jsonable(header)
    log = JsonlExporter(
        out / "tracking.jsonl",
        metadata,
        mode="2d",
        cameras={cid: {"device": video.name, "image_size": [width, height], "fps": fps}},
    )
    writer: cv2.VideoWriter | None = None
    if opts.overlay:
        writer = cv2.VideoWriter(
            str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            writer = None
            say("warning: OpenCV has no usable mp4v encoder; no overlay video is written")

    ball_tracker = BallTracker2D(opts.ball, (width, height))
    players: list[dict[str, Any]] = []
    balls: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    foot_table: list[dict[int, np.ndarray]] = []
    box_table: list[dict[int, np.ndarray]] = []
    cuts: list[int] = []
    trail: deque[tuple[float, float]] = deque(maxlen=45)
    trail_id = -1
    stage = dict.fromkeys(("read", "pose", "ball_detect", "ball_track", "write"), 0.0)
    prev_hist: np.ndarray | None = None
    done = 0
    t_start = time.perf_counter()

    # frames before the selected start are decoded and dropped (seeking in H.264 is inexact)
    for _ in range(first):
        if not cap.grab():
            break
    try:
        for idx in range(first, last):
            t0 = time.perf_counter()
            ok, img = cap.read()
            if not ok:
                say(f"the video ended at frame {idx} (it reported {total})")
                break
            stage["read"] += time.perf_counter() - t0
            t = idx / fps

            if opts.cut_threshold is not None:
                h = _hist(img)
                if prev_hist is not None and (
                    cv2.compareHist(prev_hist, h, cv2.HISTCMP_BHATTACHARYYA) > opts.cut_threshold
                ):
                    cuts.append(idx)
                    if hasattr(pose, "reset"):
                        pose.reset()
                    ball_tracker.reset()
                    trail.clear()
                prev_hist = h

            frame = CameraFrame(cid, idx, t, img, idx, 0.0)
            t0 = time.perf_counter()
            people: list[PersonDetection2D] = pose.track(frame)
            stage["pose"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            dets: list[EquipmentDetection2D] = equipment.detect(frame)
            stage["ball_detect"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            tracked = (
                ball_tracker.update([d for d in dets if d.label == BALL_LABEL], t, people)
                if opts.track_ball
                else []
            )
            stage["ball_track"] += time.perf_counter() - t0
            primary = next((b for b in tracked if b.primary), None)
            if primary is None:
                trail.clear()
            else:
                if primary.track_id != trail_id:  # another ball: a line to it would be a lie
                    trail.clear()
                    trail_id = primary.track_id
                trail.append((float(primary.center[0]), float(primary.center[1])))

            t0 = time.perf_counter()
            log.write(FrameResult2D(idx, t, {cid: CameraObservations2D(people, dets, tracked)}))
            prow = player_rows(idx, t, people)
            players.extend(prow)
            balls.extend(ball_rows(idx, t, tracked))
            candidates.extend(candidate_rows(idx, t, dets))
            foot_table.append(
                {r["id"]: np.array([r["foot_x"], r["foot_y"]]) for r in prow if r["id"] >= 0}
            )
            box_table.append(
                {
                    r["id"]: np.array([r["x1"], r["y1"], r["x2"], r["y2"]])
                    for r in prow
                    if r["id"] >= 0
                }
            )
            if writer is not None:
                vis = render_overlay_2d(
                    img,
                    cid,
                    people,
                    dets,
                    t,
                    balls=tracked,
                    ball_trail=list(trail),
                    ball_label="ball?",
                )
                state = (
                    "none" if primary is None else ("detected" if primary.observed else "predicted")
                )
                cv2.putText(
                    vis, f"frame {idx}  players {len(people)}  ball {state}", (8, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
                )  # fmt: skip
                writer.write(vis)
            stage["write"] += time.perf_counter() - t0
            done += 1
            if done % 25 == 0 or idx == last - 1:
                say(
                    f"frame {idx + 1 - first}/{last - first}  "
                    f"{done / (time.perf_counter() - t_start):.1f} fps  players {len(people)}"
                )
    finally:
        cap.release()
        log.close()
        if writer is not None:
            writer.release()
    wall = time.perf_counter() - t_start
    if done == 0:
        raise ClipError("no frame could be read")
    if writer is not None:
        _compress_overlay(out / "overlay.mp4", say)

    info["frames_processed"] = done
    info["shot_cuts"] = cuts or "none"
    files = _write_outputs(
        cfg, opts, header, info, out, fps, players, balls, candidates, foot_table, box_table
    )
    summary = _summarise(
        info,
        done,
        wall,
        stage,
        players,
        balls,
        candidates,
        foot_table,
        box_table,
        cuts,
        fps,
        header,
    )
    files.update(_write_reports(out, summary))
    files["tracking.jsonl"] = out / "tracking.jsonl"
    if writer is not None:
        files["overlay.mp4"] = out / "overlay.mp4"
    return ClipResult(out, files, summary)


# ----------------------------------------------------------------------------- outputs


def _write_outputs(
    cfg, opts, header, info, out, fps, players, balls, candidates, foot_table, box_table
):
    header = {**header, "video": info}
    write_clip_text(
        out / "tracking.txt",
        header,
        {
            "players": (PLAYER_COLUMNS, players),
            "ball": (BALL_COLUMNS, balls),
            "ball_candidates": (CANDIDATE_COLUMNS, candidates),
        },
    )
    write_players_csv(out / "players.csv", players)
    write_table_csv(out / "ball.csv", BALL_COLUMNS, balls)
    write_table_csv(out / "ball_candidates.csv", CANDIDATE_COLUMNS, candidates)
    write_mot_txt(out / "mot_players.txt", box_table)
    (out / "config.yaml").write_text(dump_config(cfg), encoding="utf-8")
    (out / "parameters.yaml").write_text(
        "# Every parameter and software version of this run (same content as the header of\n"
        "# tracking.txt). config.yaml is the pipeline part, reusable with --config.\n"
        + yaml.safe_dump(json.loads(json.dumps(to_jsonable(header))), sort_keys=False),
        encoding="utf-8",
    )
    return {
        "tracking.txt": out / "tracking.txt",
        "players.csv": out / "players.csv",
        "ball.csv": out / "ball.csv",
        "ball_candidates.csv": out / "ball_candidates.csv",
        "mot_players.txt": out / "mot_players.txt",
        "config.yaml": out / "config.yaml",
        "parameters.yaml": out / "parameters.yaml",
    }


def _summarise(
    info, done, wall, stage, players, balls, candidates, foot_table, box_table, cuts, fps, header
):
    ids = sorted({r["id"] for r in players if r["id"] >= 0})
    per_id: dict[int, list[int]] = {}
    for r in players:
        per_id.setdefault(r["id"], []).append(r["frame"])
    lengths = {i: len(f) for i, f in per_id.items()}
    heights = [r["y2"] - r["y1"] for r in players] or [100.0]
    med_h = float(np.median(heights))
    diag = diagnose(
        foot_table, fps=fps, ndim=2, unit="px", max_speed=None,
        contact_dist=0.3 * med_h, link_dist=0.6 * med_h,
    )  # fmt: skip
    per_frame = np.bincount([r["frame"] - info["first_frame"] for r in players], minlength=done)
    prim = [b for b in balls if b["primary"]]
    prim_frames = sorted({b["frame"] for b in prim})
    det_frames = sorted({b["frame"] for b in prim if b["state"] == "detected"})
    pred_frames = sorted({b["frame"] for b in prim if b["state"] == "predicted"})
    cand_frames = sorted({c["frame"] for c in candidates})

    def longest_gap(frames: list[int]) -> int:
        if not frames:
            return done
        gaps = [b - a - 1 for a, b in pairwise(frames)]
        return max(
            [frames[0] - info["first_frame"], info["first_frame"] + done - 1 - frames[-1], *gaps]
        )

    ball_ids = sorted({b["track_id"] for b in balls})
    return {
        "video": info,
        "frames": done,
        "wall_s": round(wall, 2),
        "fps": round(done / wall, 2),
        "stage_ms_mean": {k: round(1000 * v / done, 2) for k, v in stage.items()},
        "shot_cuts": cuts,
        "players": {
            "unique_ids": len(ids),
            "detections": len(players),
            "per_frame_mean": round(float(per_frame.mean()), 2),
            "per_frame_min": int(per_frame.min()),
            "per_frame_max": int(per_frame.max()),
            "frames_without_players": int((per_frame == 0).sum()),
            "track_length_frames_median": int(np.median(list(lengths.values()))) if lengths else 0,
            "track_length_frames_longest": max(lengths.values(), default=0),
            "median_box_height_px": round(med_h, 1),
            "longest_tracks": dict(sorted(lengths.items(), key=lambda kv: -kv[1])[:10]),
            "diagnostics": diag.to_dict()["summary"],
            "suspects": [s.to_dict() for s in diag.suspects],
        },
        "ball": {
            "candidate_detections": len(candidates),
            "frames_with_candidates": len(cand_frames),
            "tracks": len(ball_ids),
            "frames_with_primary_ball": len(prim_frames),
            "frames_detected": len(det_frames),
            "frames_predicted": len(pred_frames),
            "share_of_frames_with_ball": round(len(prim_frames) / done, 3),
            "first_frame": prim_frames[0] if prim_frames else None,
            "last_frame": prim_frames[-1] if prim_frames else None,
            "longest_gap_frames": longest_gap(prim_frames),
        },
        "_diagnosis_text": format_diagnosis(diag, title="players (image space)"),
        "parameters": header,
    }


def _write_reports(out: Path, summary: dict[str, Any]) -> dict[str, Path]:
    text = summary.pop("_diagnosis_text")
    (out / "summary.json").write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    v, p, b = summary["video"], summary["players"], summary["ball"]
    lines = [
        f"sportstrack clip tracking report - {v['file']}",
        f"{v['size_px']} px, {v['fps']} fps, {summary['frames']} frames ({v['duration_s']} s) tracked in "
        f"{summary['wall_s']} s ({summary['fps']} fps)",
        f"shot cuts detected: {summary['shot_cuts'] or 'none'}",
        "",
        "PLAYERS",
        f"  {p['unique_ids']} distinct IDs, {p['per_frame_mean']} people per frame on average "
        f"(min {p['per_frame_min']}, max {p['per_frame_max']}); median box height {p['median_box_height_px']} px",
        f"  longest tracks (id: frames): {p['longest_tracks']}",
        text,
        "",
        "BALL",
        f"  raw detections: {b['candidate_detections']} in {b['frames_with_candidates']} frames",
        f"  ball tracks: {b['tracks']}; frames with a primary ball: {b['frames_with_primary_ball']} "
        f"({b['share_of_frames_with_ball']:.0%}) - {b['frames_detected']} detected, "
        f"{b['frames_predicted']} predicted; longest stretch without: {b['longest_gap_frames']} frames",
        "",
        "TIMING (mean ms per frame): "
        + ", ".join(f"{k} {v}" for k, v in summary["stage_ms_mean"].items()),
        "",
        "Files: tracking.jsonl (full log), tracking.txt (parameters + tables), players.csv, ball.csv,",
        "ball_candidates.csv, mot_players.txt, config.yaml, parameters.yaml, summary.json, overlay.mp4",
    ]
    notes = summary["parameters"].get("notes")
    if notes:
        lines[3:3] = ["", "NOTES (recorded by the reviewer)", *[f"  - {n}" for n in notes.values()]]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"summary.json": out / "summary.json", "report.txt": out / "report.txt"}

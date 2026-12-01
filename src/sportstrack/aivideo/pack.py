"""The AI video pack: tracking data cut and drawn to fit a video model.

``build_pack`` takes a tracking log and writes, for every clip of the model's length::

    clip_000/
      pose.mp4  depth.mp4  boxes.mp4  proxy.mp4  trail.mp4  topdown.mp4   the control pictures (as chosen)
      trajectories.json     ball and player point tracks (pixels and 0..1) for trajectory-conditioned models
      motion.json           the movement measured from the tracking (speeds, directions, gaits) and its sentences
      prompt.txt negative.txt caption.json                               what the clip is about, from the data
      first_frame.png  reference/  source.mp4                            from the footage, when it is given
      clip.json                                                          timing, size, how well tracked

plus ``manifest.json`` (everything above in one machine-readable place, with the provenance), ``README.md`` and
``RECIPE.md``, and - with ``dataset`` - the clips arranged as a training set.  Every control video has exactly the
model's frame count, frame rate and size, so it can be handed to the model as it is.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import __version__
from ..backend.weights import sha256_file
from .appearance import apply_appearance
from .captions import NEGATIVE, Caption, describe
from .motion import motion_record
from .profiles import ClipPlan, Profile, custom_profile, get_profile, plan_clips
from .recipes import readme_text, recipe_text
from .render import CONTROL_KINDS, Renderer, RenderError
from .scene import (
    ReplayScene,
    SceneError,
    best_windows,
    clean_scene,
    load_scene,
    score_window,
    score_windows,
)
from .sports import get_sport
from .videoio import SourceVideo, VideoSink, crop_resize, read_frames, write_png_sequence
from .views import View, make_view

logger = logging.getLogger(__name__)

PACK_FORMAT = "sportstrack-ai-pack"
PACK_VERSION = 1
PROVENANCE = "AI replay material made from tracking data - not real footage"
MAX_UNATTENDED_S = 180.0  # without an explicit window, a log longer than this is refused


class PackError(ValueError):
    """The pack cannot be made as asked (the message says why and what to do)."""


@dataclass
class PackOptions:
    model: str = "generic"
    frames: int | None = None
    fps: float | None = None
    size: tuple[int, int] | None = None
    overlap: int | None = None
    view: str = "source"
    controls: tuple[str, ...] | None = None  # None: what the model can use and the data allows
    start_s: float | None = None
    end_s: float | None = None
    auto: int | None = None  # the N best-tracked windows instead of one continuous span
    speed: float = 1.0  # tracking seconds per video second (0.5 = slow motion)
    sport: str = "generic"
    style: str = "broadcast"
    video: str | Path | None = None  # the real footage: jersey colours, first frames, source clips
    video_start_s: float = 0.0
    source_clips: bool = False
    dataset: str | None = None  # "folder" | "csv" | "jsonl"
    png: bool = False
    codec: str = "auto"
    teams: int = 2
    field_origin: tuple[float, float] = (0.0, 0.0)
    orbit_radius: float = 16.0
    elevation: float = 25.0
    orbit_speed: float = 10.0
    fov: float = 38.0
    max_clips: int | None = None
    camera: str | None = None
    rig: str | None = None  # camera calibrations for a 3D log whose header has none
    clean: bool = True
    ball: bool = (
        True  # False: leave the ball out (its detections on broadcast footage are often wrong)
    )
    seed: int = 1234
    prompt_style_dense: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PackResult:
    out_dir: Path
    manifest: dict[str, Any]
    clips: list[dict[str, Any]]


# ----------------------------------------------------------------------------- choosing controls


def available_controls(scene: ReplayScene, view: View) -> dict[str, str | None]:
    """``{kind: None if it can be made, else why not}`` for this scene and view."""
    out: dict[str, str | None] = dict.fromkeys(CONTROL_KINDS)
    probe = view.frame(scene, scene.t_start)
    if probe.camera is None:
        out["depth"] = (
            "depth needs a 3D view: 3D tracking, seen through a calibrated or virtual camera"
        )
    if scene.mode != "3d":
        out["topdown"] = "the top-down map needs 3D tracking (world positions)"
    return out


def choose_controls(
    profile: Profile, requested: tuple[str, ...] | None, can: dict[str, str | None]
) -> list[str]:
    if requested:
        bad = [k for k in requested if k not in CONTROL_KINDS]
        if bad:
            raise PackError(f"unknown control {bad}; known: {', '.join(CONTROL_KINDS)}")
        no = {k: can[k] for k in requested if can.get(k)}
        if no:
            raise PackError("; ".join(f"{k}: {why}" for k, why in no.items()))
        return list(requested)
    chosen = [k for k in profile.controls if not can.get(k)]
    if "pose" not in chosen and not can.get("pose"):
        chosen.insert(0, "pose")
    return chosen


# ----------------------------------------------------------------------------- one clip


def _clip_times(plan: ClipPlan, profile: Profile, speed: float, t_last: float) -> np.ndarray:
    """The tracking time of each output frame; past the end of the tracking the last picture is held."""
    t = plan.t0 + np.arange(plan.frames) * speed / profile.fps
    return np.minimum(t, t_last)


def _trajectories(
    scene: ReplayScene,
    view: View,
    times: np.ndarray,
    size: tuple[int, int],
    fps: float,
    max_players: int = 6,
) -> dict:
    w, h = size
    frames = [view.frame(scene, float(t)) for t in times]
    ball = []
    for fr in frames:
        if fr.ball is not None and np.isfinite(fr.ball.xy).all():
            ball.append([float(fr.ball.xy[0]), float(fr.ball.xy[1]), 1])
        else:
            ball.append([None, None, 0])
    seen: dict[int, int] = {}
    team_of: dict[int, int | None] = {}
    for fr in frames:
        for p in fr.people:
            if np.isfinite(p.height_px) and p.height_px >= 20:
                seen[p.id] = seen.get(p.id, 0) + 1
                team_of[p.id] = p.team
    keep = sorted(seen, key=lambda i: -seen[i])[:max_players]
    tracks: list[dict[str, Any]] = [{"id": "ball", "label": "ball", "points_px": ball}]
    for pid in keep:
        pts = []
        for fr in frames:
            hit = next((p for p in fr.people if p.id == pid), None)
            r = None
            if hit is not None:
                hips = hit.kp[[11, 12]]
                hips = hips[np.isfinite(hips[:, 0])]
                if len(hips):
                    r = hips.mean(axis=0)
            pts.append([float(r[0]), float(r[1]), 1] if r is not None else [None, None, 0])
        tracks.append({"id": pid, "label": "player", "team": team_of.get(pid), "points_px": pts})
    for tr in tracks:
        tr["points_norm"] = [
            [None if x is None else round(x / w, 5), None if y is None else round(y / h, 5), v]
            for x, y, v in tr["points_px"]
        ]
        tr["points_px"] = [
            [None if x is None else round(x, 2), None if y is None else round(y, 2), v]
            for x, y, v in tr["points_px"]
        ]
    return {
        "format": "sportstrack-trajectories",
        "version": 1,
        "size": [w, h],
        "fps": fps,
        "frames": len(times),
        "tracks": tracks,
    }


def _skeleton_frames(frames: list, size: tuple[int, int], fps: float, min_px: float = 12.0) -> dict:
    """The tracking in the clip's own frames and pixels: every person's 17 joints (``null`` = unknown), box, team
    and id, and the ball - the data behind the control videos, for models and tools that draw their own."""
    from ..skeleton import COCO_KEYPOINTS

    def num(v: float, nd: int = 1):
        return None if not np.isfinite(v) else round(float(v), nd)

    w, h = size

    def inside(box: np.ndarray) -> float:
        """The share of a person's box that is in the picture."""
        x1, y1, x2, y2 = (float(v) for v in box)
        area = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
        if not np.isfinite(area) or area <= 0:
            return 0.0
        return max(0.0, min(x2, w) - max(x1, 0.0)) * max(0.0, min(y2, h) - max(y1, 0.0)) / area

    data = []
    for k, fr in enumerate(frames):
        people = []
        for p in fr.people:
            if not (np.isfinite(p.height_px) and p.height_px >= min_px) or inside(p.bbox) < 0.5:
                continue  # too small, or mostly outside the picture (nobody could find them there)
            kp = [
                [num(p.kp[j, 0]), num(p.kp[j, 1]), num(p.conf[j], 2)]
                if np.isfinite(p.kp[j, 0])
                else None
                for j in range(17)
            ]
            people.append({"id": p.id, "team": p.team, "kp": kp, "bbox": [num(v) for v in p.bbox]})
        ball = None
        if fr.ball is not None:
            ball = {
                "xy": [num(fr.ball.xy[0]), num(fr.ball.xy[1])],
                "radius": num(fr.ball.radius),
                "observed": bool(fr.ball.observed),
            }
        data.append({"frame": k, "t": round(k / fps, 5), "people": people, "ball": ball})
    return {
        "format": "sportstrack-skeletons",
        "version": 1,
        "size": list(size),
        "fps": fps,
        "keypoint_names": list(COCO_KEYPOINTS),
        "frames": data,
    }


def _first_frame_assets(
    clip_dir: Path,
    video: SourceVideo,
    view: View,
    scene: ReplayScene,
    times: np.ndarray,
    size: tuple[int, int],
    source_clip: bool,
    codec: str,
    fps: float,
) -> dict[str, str]:
    """From the footage: the first frame of the clip as the view shows it (for image-to-video and references)
    and, if asked, the whole clip's real footage at the model's size."""
    files: dict[str, str] = {}
    idx = [video.index_at(float(t)) for t in times]
    frames = read_frames(video.path, idx if source_clip else [idx[0]])
    first = frames.get(idx[0])
    if first is None:
        return files
    sx, sy = first.shape[1] / scene.size[0], first.shape[0] / scene.size[1]

    def cropped(img: np.ndarray, t: float) -> np.ndarray:
        win = view.window(scene, t)
        if win is not None:
            win = (win[0] * sx, win[1] * sy, win[2] * sx, win[3] * sy)
        return crop_resize(img, win, size)

    cv2.imwrite(str(clip_dir / "first_frame.png"), cropped(first, float(times[0])))
    files["first_frame"] = "first_frame.png"
    if source_clip:
        with VideoSink(
            clip_dir / "source.mp4",
            size,
            fps,
            codec=codec,
            comment="real footage, resized and cropped like the control videos",
        ) as v:
            for t, i in zip(times, idx, strict=True):
                img = frames.get(i)
                v.write(cropped(img if img is not None else first, float(t)))
        files["source"] = "source.mp4"
    return files


def _reference_crops(
    clip_dir: Path, video: SourceVideo, scene: ReplayScene, t_mid: float, top: int = 3
) -> list[str]:
    """The best picture of the biggest few people at the middle of the clip: appearance references."""
    row = int(np.argmin(np.abs(scene.times - t_mid)))
    cands = []
    for p in scene.people:
        h = p.height_px()[row]
        if np.isfinite(h) and p.complete(10)[row]:
            cands.append((float(h), p))
    if not cands:
        return []
    frame = read_frames(video.path, [video.index_at(float(scene.times[row]))])
    img = next(iter(frame.values()), None)
    if img is None:
        return []
    sx, sy = img.shape[1] / scene.size[0], img.shape[0] / scene.size[1]
    out = []
    (clip_dir / "reference").mkdir(exist_ok=True)
    for _, p in sorted(cands, key=lambda c: -c[0])[:top]:
        b = p.bbox[row]
        if not np.isfinite(b).all():
            continue
        bw, bh = b[2] - b[0], b[3] - b[1]
        x0, y0, x1, y1 = b[0] - 0.15 * bw, b[1] - 0.1 * bh, b[2] + 0.15 * bw, b[3] + 0.1 * bh
        crop = img[max(0, int(y0 * sy)) : int(y1 * sy), max(0, int(x0 * sx)) : int(x1 * sx)]
        if crop.size == 0:
            continue
        name = f"reference/player_{p.id}.png"
        cv2.imwrite(str(clip_dir / name), crop)
        out.append(name)
    return out


def _write_clip(
    out: Path, plan: ClipPlan, scene: ReplayScene, view: View, profile: Profile, kinds: list[str], opts: PackOptions,
    size: tuple[int, int], sport, video: SourceVideo | None, seed: int, progress: Callable[[str], None] | None,
) -> dict[str, Any]:  # fmt: skip
    name = f"clip_{plan.index:03d}"
    clip_dir = out / "clips" / name
    clip_dir.mkdir(parents=True, exist_ok=True)
    t_last = scene.t_end
    times = _clip_times(plan, profile, opts.speed, t_last)
    renderer = Renderer(
        scene, view, kinds, sport=sport, times=times, field_origin=opts.field_origin
    )
    comment = f"{PROVENANCE}; sportstrack {__version__}"
    sinks = {
        k: VideoSink(
            clip_dir / f"{k}.mp4",
            size,
            profile.fps,
            codec=opts.codec,
            comment=f"{comment}; control: {k}",
        )
        for k in kinds
    }
    png: dict[str, list[np.ndarray]] = {k: [] for k in kinds} if opts.png else {}
    drawn = []
    try:
        for t in times:
            pics = renderer.render(float(t))
            drawn.append(renderer.last_frame)
            for k, img in pics.items():
                sinks[k].write(img)
                if opts.png:
                    png[k].append(img)
    finally:
        for s in sinks.values():
            s.close()
    files = {k: f"{k}.mp4" for k in kinds}
    if opts.png:
        for k, imgs in png.items():
            write_png_sequence(imgs, clip_dir / f"{k}_png", k)
            files[f"{k}_png"] = f"{k}_png/"
    skeletons = _skeleton_frames(drawn, size, profile.fps)
    (clip_dir / "skeletons.json").write_text(
        json.dumps(skeletons, separators=(",", ":")), encoding="utf-8"
    )
    files["skeletons"] = "skeletons.json"
    traj = _trajectories(scene, view, times, size, profile.fps)
    (clip_dir / "trajectories.json").write_text(
        json.dumps(traj, separators=(",", ":")), encoding="utf-8"
    )
    files["trajectories"] = "trajectories.json"
    cap: Caption = describe(
        scene,
        view,
        float(times[0]),
        float(times[min(plan.valid_frames, len(times)) - 1]) + 1.0 / profile.fps,
        sport,
    )
    prompt = cap.prompt(opts.style, sport, opts.prompt_style_dense)
    (clip_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    (clip_dir / "negative.txt").write_text(NEGATIVE + "\n", encoding="utf-8")
    (clip_dir / "caption.json").write_text(json.dumps(cap.to_dict(), indent=2), encoding="utf-8")
    files.update(prompt="prompt.txt", negative="negative.txt", caption="caption.json")
    # the movement parameters of the tracking (speeds, directions, gaits, the ball, how complete the skeletons are)
    # and the sentences they make - what `run --engine local --family ltx-2.5` adds to the prompt
    (clip_dir / "motion.json").write_text(
        json.dumps(motion_record(skeletons, cap.to_dict(), opts.view), indent=2), encoding="utf-8"
    )
    files["motion"] = "motion.json"
    refs: list[str] = []
    if video is not None:
        files.update(
            _first_frame_assets(
                clip_dir,
                video,
                view,
                scene,
                times,
                size,
                opts.source_clips,
                opts.codec,
                profile.fps,
            )
        )
        refs = _reference_crops(clip_dir, video, scene, float(times[len(times) // 2]))
    score = score_window(scene, float(times[0]), float(times[-1]) + 1.0 / profile.fps)
    meta = {
        "name": name, "index": plan.index, "seed": seed,
        "tracking_time_s": [round(float(times[0]), 4), round(float(times[-1]), 4)],
        "frames": plan.frames, "valid_frames": plan.valid_frames, "overlap_frames": plan.overlap,
        "fps": profile.fps, "size": list(size), "speed": opts.speed, "view": view.name,
        "window": None if view.window(scene, float(times[0])) is None else [round(float(v), 1) for v in view.window(scene, float(times[0]))],
        "files": files, "references": refs, "suitability": score.to_dict(), "prompt": prompt,
    }  # fmt: skip
    (clip_dir / "clip.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if progress:
        progress(
            f"{name}: {plan.frames} frames, {', '.join(kinds)}  (suitability {score.score:.2f})"
        )
    return meta


# ----------------------------------------------------------------------------- datasets


def write_dataset(out: Path, clips: list[dict[str, Any]], flavor: str) -> list[str]:
    """Arrange the clips as a training set: the real footage clip, its caption, and its control videos.

    ``folder``  ``<stem>.mp4`` + ``<stem>.txt`` (+ ``<stem>_pose.mp4`` ...): what most LoRA trainers read
    ``jsonl``   ``metadata.jsonl`` with ``file_name``, ``prompt`` and ``control_*``: Hugging Face ``videofolder``
    ``csv``     the same as ``metadata.csv``"""
    import csv
    import shutil

    if flavor not in ("folder", "csv", "jsonl"):
        raise PackError("dataset must be folder, csv or jsonl")
    root = out / "dataset"
    root.mkdir(exist_ok=True)
    rows = []
    for c in clips:
        src = out / "clips" / c["name"]
        if "source" not in c["files"]:
            raise PackError(
                "a dataset needs the real footage of each clip: give --video and --source-clips"
            )
        stem = f"{out.name}_{c['name']}"
        shutil.copy2(src / c["files"]["source"], root / f"{stem}.mp4")
        (root / f"{stem}.txt").write_text(c["prompt"] + "\n", encoding="utf-8")
        row: dict[str, str] = {"file_name": f"{stem}.mp4", "prompt": c["prompt"]}
        for k in CONTROL_KINDS:
            if k in c["files"] and c["files"][k].endswith(".mp4"):
                shutil.copy2(src / c["files"][k], root / f"{stem}_{k}.mp4")
                row[f"control_{k}"] = f"{stem}_{k}.mp4"
        rows.append(row)
    written = [r["file_name"] for r in rows]
    if flavor == "jsonl":
        (root / "metadata.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    elif flavor == "csv":
        cols = sorted(
            {k for r in rows for k in r}, key=lambda k: (k != "file_name", k != "prompt", k)
        )
        with open(root / "metadata.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols)
            wr.writeheader()
            wr.writerows(rows)
    return written


# ----------------------------------------------------------------------------- the pack


def build_pack(
    log_path: str | Path,
    out_dir: str | Path,
    opts: PackOptions | None = None,
    *,
    progress: Callable[[str], None] | None = None,
    scene: ReplayScene | None = None,
) -> PackResult:
    """Cut the tracking in ``log_path`` into model-length clips and write the pack into ``out_dir``.

    ``scene`` supplies an already loaded scene (the demo); otherwise the log is read."""
    opts = opts or PackOptions()
    out = Path(out_dir)
    try:
        sport = get_sport(opts.sport)
        profile = custom_profile(get_profile(opts.model), opts.frames, opts.fps, opts.overlap)
    except ValueError as exc:
        raise PackError(str(exc)) from exc
    if opts.dataset:
        opts = replace(
            opts, source_clips=True
        )  # a training set is made of the real footage of each clip
    if opts.speed <= 0:
        raise PackError("speed must be positive")
    if opts.dataset and not opts.video:
        raise PackError(
            "--dataset needs the real footage: give --video (and the clips are cut from it)"
        )
    say = progress or (lambda _m: None)

    if scene is None:
        try:
            rigs = None
            if opts.rig:
                from ..rig import load_rig

                rigs = load_rig(opts.rig).load_cameras()
            scene = load_scene(
                log_path,
                start_s=opts.start_s,
                end_s=opts.end_s,
                camera=opts.camera,
                sport=opts.sport,
                rigs=rigs,
            )
        except SceneError as exc:
            raise PackError(str(exc)) from exc
        if (
            opts.start_s is None
            and opts.end_s is None
            and opts.auto is None
            and scene.duration > MAX_UNATTENDED_S
        ):
            raise PackError(
                f"the log is {scene.duration:.0f} s long: choose a stretch with --start/--end, or let --auto N pick the best N windows"
            )
    else:
        scene = copy.deepcopy(
            scene
        )  # cleaning, jerseys and the ball switch change the scene: not the caller's
    scene.sport = opts.sport
    if opts.clean:
        clean_scene(scene)
    if not opts.ball:
        scene.ball = None
        scene.source.setdefault("cleaned", []).append("ball left out")
    video = SourceVideo.open(opts.video, opts.video_start_s) if opts.video else None
    if video is not None and scene.mode == "2d":
        say("sampling jersey colours from the footage ...")
        apply_appearance(scene, video, opts.teams)

    # the picture size: the model's size nearest the source's (or the model's first for a virtual camera)
    kind = opts.view.split(":", 1)[0]
    shape_src = (
        scene.size
        if kind in ("source", "follow")
        else (profile.sizes[0] if profile.sizes else (1280, 720))
    )
    try:
        size = profile.check_size(opts.size or profile.fit_size(shape_src))
    except ValueError as exc:
        raise PackError(str(exc)) from exc

    # which windows
    clip_scene_view: list[tuple[ClipPlan, ReplayScene, View]] = []
    clip_len_s = profile.frames * opts.speed / profile.fps
    try:
        if opts.auto:
            wins = best_windows(score_windows(scene, clip_len_s), opts.auto)
            for k, w in enumerate(wins):
                plan = ClipPlan(k, w.t0, w.t0 + clip_len_s, profile.frames, profile.frames, 0)
                sub = scene.slice(w.t0 - 1.0, w.t0 + clip_len_s + 1.0)
                clip_scene_view.append(
                    (
                        plan,
                        sub,
                        make_view(
                            opts.view,
                            sub,
                            size,
                            sport=sport,
                            orbit_radius=opts.orbit_radius,
                            elevation=opts.elevation,
                            orbit_speed=opts.orbit_speed,
                            fov=opts.fov,
                        ),
                    )
                )
        else:
            plans = plan_clips(
                scene.t_start, scene.t_end + 1.0 / scene.fps, profile, opts.speed, opts.max_clips
            )
            view = make_view(
                opts.view,
                scene,
                size,
                sport=sport,
                orbit_radius=opts.orbit_radius,
                elevation=opts.elevation,
                orbit_speed=opts.orbit_speed,
                fov=opts.fov,
            )
            clip_scene_view = [(p, scene, view) for p in plans]
    except (SceneError, ValueError) as exc:
        raise PackError(str(exc)) from exc
    if opts.max_clips is not None:
        clip_scene_view = clip_scene_view[: opts.max_clips]
    if not clip_scene_view:
        raise PackError("no clip to make: the window has no tracking")

    first_scene, first_view = clip_scene_view[0][1], clip_scene_view[0][2]
    try:
        kinds = choose_controls(profile, opts.controls, available_controls(first_scene, first_view))
    except PackError:
        raise
    out.mkdir(parents=True, exist_ok=True)
    say(
        f"{len(clip_scene_view)} clip(s) of {profile.frames} frames at {profile.fps:g} fps, {size[0]}x{size[1]}, view {opts.view}; controls: {', '.join(kinds)}"
    )

    clips = []
    for plan, sub, view in clip_scene_view:
        try:
            clips.append(
                _write_clip(
                    out,
                    plan,
                    sub,
                    view,
                    profile,
                    kinds,
                    opts,
                    size,
                    sport,
                    video,
                    opts.seed + plan.index,
                    progress,
                )
            )
        except RenderError as exc:
            raise PackError(str(exc)) from exc
    if opts.dataset:
        write_dataset(out, clips, opts.dataset)
        say(f"dataset written ({opts.dataset}) in {out / 'dataset'}")

    source_log = Path(log_path) if not str(log_path).startswith("football simulator") else None
    manifest = {
        "format": PACK_FORMAT,
        "version": PACK_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": f"sportstrack {__version__}",
        "provenance": {
            "synthetic": True,
            "note": PROVENANCE + ". Anything a video model makes from it is AI-generated: label it as such.",
            "tracking_log": scene.source.get("log"),
            "tracking_log_sha256": sha256_file(source_log) if source_log and source_log.is_file() else None,
            "footage": None if video is None else {"file": video.path.name, "fps": video.fps, "size": list(video.size)},
        },
        "model": profile.to_dict(),
        "output": {"size": list(size), "fps": profile.fps, "frames_per_clip": profile.frames, "speed": opts.speed, "controls": kinds, "codec": "h264" if opts.codec != "mp4v" else "mpeg4"},
        "view": {"spec": opts.view, "sport": sport.name},
        "scene": {k: scene.source.get(k) for k in ("mode", "window_s", "frames", "camera", "cleaned", "appearance")},
        "prompt_style": opts.style,
        "seed_base": opts.seed,
        "clips": clips,
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "README.md").write_text(readme_text(manifest), encoding="utf-8")
    (out / "RECIPE.md").write_text(recipe_text(profile.name), encoding="utf-8")
    return PackResult(out, manifest, clips)


__all__ = [
    "PACK_FORMAT",
    "PackError",
    "PackOptions",
    "PackResult",
    "available_controls",
    "build_pack",
    "choose_controls",
    "write_dataset",
]
